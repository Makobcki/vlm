"""Atomic resumable checkpointing, rotation, EMA-only export, and async cloud backup."""

from __future__ import annotations

import gc
import logging
import os
import queue
import random
import re
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .ema import DualCPUEMA
from .fp8_linear import refresh_fp8_weights
from .optimizers import HybridOptimizer
from .schedules import WSDSchedule

logger = logging.getLogger(__name__)


def _fsync_directory(dir_path: Path) -> None:
    """Best-effort fsync of a directory to persist atomic renames across power loss."""
    if not hasattr(os, "O_RDONLY"):
        return
    try:
        dir_fd = os.open(str(dir_path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _atomic_torch_save(obj: Any, dst_path: Path) -> Path:
    """Write a torch checkpoint atomically via temp file + `fsync` + `os.replace` + dir `fsync`."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.parent / f".{dst_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_path.unlink(missing_ok=True)
    try:
        with open(tmp_path, "wb") as fh:
            torch.save(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dst_path)
        _fsync_directory(dst_path.parent)
    finally:
        tmp_path.unlink(missing_ok=True)
    return dst_path


def _checkpoint_sort_key(path: Path, prefix: str) -> tuple[int, int, str]:
    """Sort `<prefix><step>.pt` numerically by step so step >= 1_000_000 orders after 999_999."""
    m = re.fullmatch(rf"{re.escape(prefix)}(\d+)\.pt", path.name)
    if m is not None:
        return (0, int(m.group(1)), path.name)
    return (1, 0, path.name)


def rotate_checkpoints(
    ckpt_dir: Path,
    prefix: str,
    keep_last_k: int,
    *,
    cloud_backup: AsyncCloudBackup | None = None,
) -> None:
    """Keep only the newest `keep_last_k` files matching `<prefix>*.pt`.

    When `cloud_backup` is provided, any file still queued or actively uploading is not unlinked
    immediately; instead its deletion is deferred until the upload completes.
    """
    if keep_last_k <= 0 or not ckpt_dir.is_dir():
        return
    files = sorted(ckpt_dir.glob(f"{prefix}*.pt"), key=lambda p: _checkpoint_sort_key(p, prefix))
    excess = len(files) - keep_last_k
    for old in files[: max(0, excess)]:
        if cloud_backup is not None and cloud_backup.defer_delete_if_pending(old):
            logger.info("Deferring deletion of %s until active cloud upload finishes.", old)
            continue
        try:
            old.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to delete old checkpoint %s: %s", old, exc)


def find_latest_checkpoint(ckpt_dir: str | Path) -> Path | None:
    """Return the latest resumable `ckpt_step_*.pt` inside `ckpt_dir`, if any."""
    d = Path(ckpt_dir)
    if not d.is_dir():
        return None
    files = sorted(d.glob("ckpt_step_*.pt"), key=lambda p: _checkpoint_sort_key(p, "ckpt_step_"))
    return files[-1] if files else None


def _capture_rng_state() -> dict[str, Any]:
    """Capture Python, PyTorch CPU, and (if available) PyTorch CUDA RNG states."""
    cuda_states: list[torch.Tensor] | None = None
    if torch.cuda.is_available():
        try:
            cuda_states = [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
        except RuntimeError:
            cuda_states = None
    return {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state().cpu().clone(),
        "torch_cuda": cuda_states,
    }


def _restore_rng_state(rng_state: Any) -> None:
    """Restore saved RNG states cleanly while tolerating older checkpoints or device changes."""
    if not isinstance(rng_state, dict):
        return
    py_state = rng_state.get("python")
    if py_state is not None:
        try:
            random.setstate(py_state)
        except Exception as exc:
            logger.warning("Failed to restore Python RNG state: %s", exc)
    cpu_state = rng_state.get("torch_cpu")
    if isinstance(cpu_state, torch.Tensor):
        try:
            torch.set_rng_state(cpu_state.to(device="cpu", dtype=torch.uint8, copy=True))
        except Exception as exc:
            logger.warning("Failed to restore PyTorch CPU RNG state: %s", exc)
    cuda_states = rng_state.get("torch_cuda")
    if isinstance(cuda_states, list) and cuda_states and torch.cuda.is_available():
        try:
            n_dev = torch.cuda.device_count()
            if len(cuda_states) == n_dev:
                torch.cuda.set_rng_state_all(
                    [s.to(device="cpu", dtype=torch.uint8, copy=True) for s in cuda_states]
                )
            elif n_dev > 0:
                torch.cuda.set_rng_state(
                    cuda_states[0].to(device="cpu", dtype=torch.uint8, copy=True),
                    device=0,
                )
        except Exception as exc:
            logger.warning("Failed to restore PyTorch CUDA RNG state: %s", exc)


def _torch_load_cpu_mmap(ckpt_path: str | Path) -> Any:
    """Load a checkpoint on CPU with `mmap=True` when supported to avoid anonymous RAM spikes."""
    try:
        return torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    except (TypeError, RuntimeError) as exc:
        logger.debug("Falling back from mmap torch.load for %s: %s", ckpt_path, exc)
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)


def save_training_checkpoint(
    ckpt_dir: str | Path,
    model: nn.Module,
    optimizer: HybridOptimizer,
    ema: DualCPUEMA,
    wsd: WSDSchedule,
    *,
    step: int,
    seen_images: int,
    config: dict[str, Any],
    keep_last_k: int = 3,
    save_ema_export: bool = True,
    cloud_backup: AsyncCloudBackup | None = None,
) -> tuple[Path, Path | None]:
    """Atomically save a full resumable checkpoint and an optional compact EMA-only file."""
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_model = getattr(model, "_orig_mod", model)
    ema_state = ema.state_dict()
    payload = {
        "step": int(step),
        "seen_images": int(seen_images),
        "config": config,
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "ema": ema_state,
        "wsd": wsd.state_dict(),
        "rng_state": _capture_rng_state(),
    }
    full_path = out_dir / f"ckpt_step_{step:06d}.pt"
    _atomic_torch_save(payload, full_path)
    # Free CPU model & optimizer copies before exporting the EMA-only file.
    del payload, ema_state
    gc.collect()
    rotate_checkpoints(out_dir, "ckpt_step_", keep_last_k, cloud_backup=cloud_backup)

    ema_path: Path | None = None
    if save_ema_export:
        ema_payload = {
            "step": int(step),
            "seen_images": int(seen_images),
            "decay": ema.fast_decay,
            "model": ema.export_ema_state_dict(which="fast", dtype=torch.bfloat16, copy=False),
        }
        ema_path = out_dir / f"ema_step_{step:06d}.pt"
        _atomic_torch_save(ema_payload, ema_path)
        del ema_payload
        rotate_checkpoints(out_dir, "ema_step_", keep_last_k, cloud_backup=cloud_backup)

    logger.info(
        "Saved checkpoint %s%s (step=%d, seen_images=%d)",
        full_path,
        f" + {ema_path.name}" if ema_path else "",
        step,
        seen_images,
    )
    return full_path, ema_path


def load_training_checkpoint(
    ckpt_path: str | Path,
    model: nn.Module,
    optimizer: HybridOptimizer | None = None,
    ema: DualCPUEMA | None = None,
    wsd: WSDSchedule | None = None,
    *,
    init_from_only: bool = False,
) -> dict[str, Any]:
    """Load either a full resumable checkpoint or weights+EMA only (`--init-from`)."""
    raw_model = getattr(model, "_orig_mod", model)
    if ema is not None:
        # Finish any active background EMA copy from `raw_model` before mutating weights.
        ema.wait()
    data = _torch_load_cpu_mmap(ckpt_path)

    is_full_ckpt = isinstance(data, dict) and "model" in data
    model_sd = data.pop("model") if is_full_ckpt else data
    missing, unexpected = raw_model.load_state_dict(model_sd, strict=False)
    del model_sd
    refresh_fp8_weights(raw_model)
    if missing:
        logger.info("Checkpoint load missing keys (%d): %s", len(missing), missing[:6])
    if unexpected:
        logger.info("Checkpoint load unexpected keys (%d): %s", len(unexpected), unexpected[:6])

    ema_state = data.pop("ema", None) if isinstance(data, dict) and is_full_ckpt else None
    if ema is not None:
        if isinstance(ema_state, dict):
            ema.load_state_dict(ema_state)
        else:
            ema.copy_from_model(raw_model)
    del ema_state

    if init_from_only:
        del data
        gc.collect()
        logger.info("Initialized model+EMA weights from %s (fresh step & optimizer)", ckpt_path)
        return {"step": 0, "seen_images": 0, "wsd": None}

    opt_state = data.pop("optimizer", None) if isinstance(data, dict) and is_full_ckpt else None
    if optimizer is not None and opt_state is not None:
        optimizer.load_state_dict(opt_state)
    del opt_state

    restored_wsd: WSDSchedule | None = None
    wsd_state = data.pop("wsd", None) if isinstance(data, dict) and is_full_ckpt else None
    if isinstance(wsd_state, dict):
        restored_wsd = WSDSchedule.from_state_dict(wsd_state)
        if wsd is not None:
            wsd.warmup_steps = restored_wsd.warmup_steps
            wsd.decay_steps = restored_wsd.decay_steps
            wsd.decay_start_step = restored_wsd.decay_start_step
            wsd.min_lr_ratio = restored_wsd.min_lr_ratio

    rng_state = data.pop("rng_state", None) if isinstance(data, dict) and is_full_ckpt else None
    _restore_rng_state(rng_state)
    del rng_state

    step = int(data.get("step", 0)) if isinstance(data, dict) and is_full_ckpt else 0
    seen_images = int(data.get("seen_images", 0)) if isinstance(data, dict) and is_full_ckpt else 0
    del data
    gc.collect()
    logger.info("Resumed from %s (step=%d, seen_images=%d)", ckpt_path, step, seen_images)
    return {"step": step, "seen_images": seen_images, "wsd": restored_wsd}


class AsyncCloudBackup:
    """Background daemon uploader reusing `scripts/fp8_pipeline/uploader.py:create_uploader`.

    Tracks queued and actively-uploading file paths so checkpoint rotation never unlinks a file
    before its upload finishes (deferring unlink until completion).
    """

    def __init__(self, pipeline_config_path: str | Path = "config.yaml", enabled: bool = True):
        self.enabled = bool(enabled)
        self._uploader: Any | None = None
        self._pipeline_config_path = Path(pipeline_config_path)
        self._queue: queue.Queue[tuple[Path, str] | None] = queue.Queue(maxsize=16)
        self._state_lock = threading.Lock()
        self._pending_counts: dict[Path, int] = {}
        self._deferred_deletes: set[Path] = set()
        self._closing = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        if self.enabled:
            self._thread = threading.Thread(
                target=self._worker, daemon=True, name="udit-cloud-backup"
            )
            self._thread.start()

    @staticmethod
    def _norm_path(path: str | Path) -> Path:
        return Path(path).resolve()

    def _get_uploader(self) -> Any:
        if self._uploader is None:
            from fp8_pipeline.config import load_config
            from fp8_pipeline.uploader import create_uploader

            cfg = load_config(self._pipeline_config_path)
            self._uploader = create_uploader(cfg)
        return self._uploader

    def _release_path(self, norm_path: Path) -> None:
        should_unlink = False
        with self._state_lock:
            cnt = self._pending_counts.get(norm_path, 0) - 1
            if cnt > 0:
                self._pending_counts[norm_path] = cnt
            else:
                self._pending_counts.pop(norm_path, None)
                if norm_path in self._deferred_deletes:
                    self._deferred_deletes.discard(norm_path)
                    should_unlink = True
        if should_unlink:
            try:
                norm_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Failed deferred deletion of %s: %s", norm_path, exc)

    def is_pending(self, local_path: str | Path) -> bool:
        """Return True if `local_path` is queued or currently being uploaded."""
        norm = self._norm_path(local_path)
        with self._state_lock:
            return self._pending_counts.get(norm, 0) > 0

    def defer_delete_if_pending(self, local_path: str | Path) -> bool:
        """If `local_path` is pending upload, mark it for unlink after upload and return True."""
        norm = self._norm_path(local_path)
        with self._state_lock:
            if self._pending_counts.get(norm, 0) > 0:
                self._deferred_deletes.add(norm)
                return True
            return False

    def _worker(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                if self._stop_event.is_set():
                    return
                continue
            try:
                if item is None:
                    return
                local_path, remote_subpath = item
                norm = self._norm_path(local_path)
                try:
                    if not local_path.is_file():
                        logger.warning("Skipping missing backup file: %s", local_path)
                        continue
                    t0 = time.perf_counter()
                    uploader = self._get_uploader()
                    dst = uploader.remote_path(remote_subpath)
                    uploader.upload_file(local_path, dst)
                    logger.info(
                        "Cloud backup uploaded %s -> %s (%.2fs)",
                        norm,
                        dst,
                        time.perf_counter() - t0,
                    )
                except Exception as exc:
                    logger.warning(
                        "Cloud backup failed for %s -> %s: %s", local_path, remote_subpath, exc
                    )
                finally:
                    self._release_path(norm)
            finally:
                self._queue.task_done()

    def submit(self, local_path: str | Path, remote_subpath: str) -> bool:
        """Queue a non-blocking upload to `<RCLONE_REMOTE>/<remote_subpath>`."""
        if not self.enabled:
            return False
        path_obj = Path(local_path)
        norm = self._norm_path(path_obj)
        with self._state_lock:
            if self._closing:
                return False
            self._pending_counts[norm] = self._pending_counts.get(norm, 0) + 1
            # Cancel any prior deferred delete if the same path is re-submitted.
            was_deferred = norm in self._deferred_deletes
            self._deferred_deletes.discard(norm)
        try:
            self._queue.put_nowait((path_obj, remote_subpath))
            return True
        except queue.Full:
            if was_deferred:
                with self._state_lock:
                    self._deferred_deletes.add(norm)
            self._release_path(norm)
            logger.warning("Cloud backup queue full; dropping %s", local_path)
            return False

    def close(self, timeout_sec: float = 2.0) -> None:
        """Stop accepting new uploads, wait up to `timeout_sec` for pending work, and join."""
        thread = self._thread
        if thread is None:
            return
        with self._state_lock:
            self._closing = True
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            # Worker polls `_stop_event` once queued items drain, so never deadlock on full queue.
            pass
        thread.join(timeout=timeout_sec)
        if not thread.is_alive():
            self._thread = None
