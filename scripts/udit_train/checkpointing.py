"""Atomic resumable checkpointing, rotation, EMA-only export, and async cloud backup."""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .ema import DualCPUEMA
from .optimizers import HybridOptimizer
from .schedules import WSDSchedule

logger = logging.getLogger(__name__)


def _atomic_torch_save(obj: Any, dst_path: Path) -> Path:
    """Write a torch checkpoint atomically via `*.tmp` -> `os.replace`."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, dst_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return dst_path


def rotate_checkpoints(ckpt_dir: Path, prefix: str, keep_last_k: int) -> None:
    """Keep only the newest `keep_last_k` files matching `<prefix>*.pt`."""
    if keep_last_k <= 0 or not ckpt_dir.is_dir():
        return
    files = sorted(ckpt_dir.glob(f"{prefix}*.pt"))
    excess = len(files) - keep_last_k
    for old in files[: max(0, excess)]:
        try:
            old.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to delete old checkpoint %s: %s", old, exc)


def find_latest_checkpoint(ckpt_dir: str | Path) -> Path | None:
    """Return the latest resumable `ckpt_step_*.pt` inside `ckpt_dir`, if any."""
    d = Path(ckpt_dir)
    if not d.is_dir():
        return None
    files = sorted(d.glob("ckpt_step_*.pt"))
    return files[-1] if files else None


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
) -> tuple[Path, Path | None]:
    """Atomically save a full resumable checkpoint and an optional compact EMA-only file."""
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_model = getattr(model, "_orig_mod", model)
    payload = {
        "step": int(step),
        "seen_images": int(seen_images),
        "config": config,
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "ema": ema.state_dict(),
        "wsd": wsd.state_dict(),
    }
    full_path = out_dir / f"ckpt_step_{step:06d}.pt"
    _atomic_torch_save(payload, full_path)
    rotate_checkpoints(out_dir, "ckpt_step_", keep_last_k)

    ema_path: Path | None = None
    if save_ema_export:
        ema_payload = {
            "step": int(step),
            "seen_images": int(seen_images),
            "decay": ema.fast_decay,
            "model": ema.export_ema_state_dict(which="fast", dtype=torch.bfloat16),
        }
        ema_path = out_dir / f"ema_step_{step:06d}.pt"
        _atomic_torch_save(ema_payload, ema_path)
        rotate_checkpoints(out_dir, "ema_step_", keep_last_k)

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
    data = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model_sd = data.get("model", data)
    missing, unexpected = raw_model.load_state_dict(model_sd, strict=False)
    if missing:
        logger.info("Checkpoint load missing keys (%d): %s", len(missing), missing[:6])
    if unexpected:
        logger.info("Checkpoint load unexpected keys (%d): %s", len(unexpected), unexpected[:6])

    if ema is not None:
        if "ema" in data and isinstance(data["ema"], dict):
            ema.load_state_dict(data["ema"])
        else:
            ema.copy_from_model(raw_model)

    if init_from_only:
        logger.info("Initialized model+EMA weights from %s (fresh step & optimizer)", ckpt_path)
        return {"step": 0, "seen_images": 0, "wsd": None}

    if optimizer is not None and "optimizer" in data:
        optimizer.load_state_dict(data["optimizer"])
    restored_wsd: WSDSchedule | None = None
    if "wsd" in data and isinstance(data["wsd"], dict):
        restored_wsd = WSDSchedule.from_state_dict(data["wsd"])
        if wsd is not None:
            wsd.warmup_steps = restored_wsd.warmup_steps
            wsd.decay_steps = restored_wsd.decay_steps
            wsd.decay_start_step = restored_wsd.decay_start_step
            wsd.min_lr_ratio = restored_wsd.min_lr_ratio

    step = int(data.get("step", 0))
    seen_images = int(data.get("seen_images", 0))
    logger.info("Resumed from %s (step=%d, seen_images=%d)", ckpt_path, step, seen_images)
    return {"step": step, "seen_images": seen_images, "wsd": restored_wsd}


class AsyncCloudBackup:
    """Background daemon uploader reusing `scripts/fp8_pipeline/uploader.py:create_uploader`."""

    def __init__(self, pipeline_config_path: str | Path = "config.yaml", enabled: bool = True):
        self.enabled = bool(enabled)
        self._uploader: Any | None = None
        self._pipeline_config_path = Path(pipeline_config_path)
        self._queue: queue.Queue[tuple[Path, str] | None] = queue.Queue(maxsize=16)
        self._thread: threading.Thread | None = None
        if self.enabled:
            self._thread = threading.Thread(
                target=self._worker, daemon=True, name="udit-cloud-backup"
            )
            self._thread.start()

    def _get_uploader(self) -> Any:
        if self._uploader is None:
            from fp8_pipeline.config import load_config
            from fp8_pipeline.uploader import create_uploader

            cfg = load_config(self._pipeline_config_path)
            self._uploader = create_uploader(cfg)
        return self._uploader

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            local_path, remote_subpath = item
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
                    local_path.resolve(),
                    dst,
                    time.perf_counter() - t0,
                )
            except Exception as exc:
                logger.warning(
                    "Cloud backup failed for %s -> %s: %s", local_path, remote_subpath, exc
                )

    def submit(self, local_path: str | Path, remote_subpath: str) -> bool:
        """Queue a non-blocking upload to `<RCLONE_REMOTE>/<remote_subpath>`."""
        if not self.enabled:
            return False
        try:
            self._queue.put_nowait((Path(local_path), remote_subpath))
            return True
        except queue.Full:
            logger.warning("Cloud backup queue full; dropping %s", local_path)
            return False

    def close(self, timeout_sec: float = 2.0) -> None:
        """Stop the background upload thread cleanly."""
        if self._thread is None:
            return
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=timeout_sec)
        self._thread = None
