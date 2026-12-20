"""Streaming FP8 dataset client for LAN RAM server, local `.tar`, Drive API, and synthetic."""

from __future__ import annotations

import logging
import queue
import random
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
from torch.utils.data import IterableDataset

from .wire import (
    BucketShufflePool,
    CompactFP8Sample,
    iter_tar_fp8_samples,
    pack_fp8_batch_frame,
    unpack_fp8_batch_frame,
)

logger = logging.getLogger(__name__)


def _safe_join(thread: threading.Thread, timeout: float = 3.0) -> None:
    """Join a daemon worker thread unless the Python interpreter is finalizing."""
    if sys.is_finalizing():
        return
    try:
        thread.join(timeout=timeout)
    except RuntimeError:
        if not sys.is_finalizing():
            raise


def _u8_tensor_from_mv(
    mv: memoryview, shape: tuple[int, ...], *, pin_memory: bool = False
) -> torch.Tensor:
    """Copy raw bytes directly into a (optionally pinned) `uint8` tensor in a single memcpy."""
    dst = torch.empty(shape, dtype=torch.uint8, pin_memory=pin_memory)
    np.copyto(dst.view(-1).numpy(), np.frombuffer(mv, dtype=np.uint8))
    return dst


def decode_fp8_batch_frame(
    payload: bytes | bytearray | memoryview,
    *,
    pin_memory: bool = False,
) -> dict[str, Any]:
    """Decode a binary `UDITFP8B` frame into compact CPU `uint8` tensors (zero BF16 inflation)."""
    header, lat_mv, dino_mv, txt_mv, mask_mv = unpack_fp8_batch_frame(payload)
    bs = int(header["batch_size"])
    lat_shape = tuple(int(d) for d in header["latent_shape"])
    has_dino = bool(header["has_dino"])
    max_text_len = int(header["max_text_len"])
    text_dim = int(header["text_dim"])

    latent_u8 = _u8_tensor_from_mv(lat_mv, (bs, *lat_shape), pin_memory=pin_memory)
    latent_scales = torch.tensor(header["latent_scales"], dtype=torch.float32)
    if pin_memory:
        latent_scales = latent_scales.pin_memory()

    dino_u8: torch.Tensor | None = None
    dino_scales: torch.Tensor | None = None
    if has_dino and dino_mv is not None and header.get("dino_shape") is not None:
        dino_shape = tuple(int(d) for d in header["dino_shape"])
        dino_u8 = _u8_tensor_from_mv(dino_mv, (bs, *dino_shape), pin_memory=pin_memory)
        dino_scales = torch.tensor(header["dino_scales"], dtype=torch.float32)
        if pin_memory:
            dino_scales = dino_scales.pin_memory()

    text_u8 = _u8_tensor_from_mv(txt_mv, (bs, max_text_len, text_dim), pin_memory=pin_memory)
    text_scales = torch.tensor(header["text_scales"], dtype=torch.float32)
    text_mask = _u8_tensor_from_mv(mask_mv, (bs, max_text_len), pin_memory=pin_memory)
    if pin_memory:
        text_scales = text_scales.pin_memory()

    return {
        "latent_u8": latent_u8,
        "latent_scales": latent_scales,
        "dino_u8": dino_u8,
        "dino_scales": dino_scales,
        "text_u8": text_u8,
        "text_scales": text_scales,
        "text_mask": text_mask,
        "has_dino": has_dino,
        "bucket_hw": (int(header["bucket_hw"][0]), int(header["bucket_hw"][1])),
        "text_lengths": list(header.get("text_lengths", [])),
        "orig_ids": list(header.get("orig_ids", [])),
        "sources": list(header.get("sources", [])),
        "ratings": list(header.get("ratings", [])),
        "quality_tags": list(header.get("quality_tags", [])),
    }


def dequantize_fp8_tensor(
    u8_tensor: torch.Tensor,
    scales: torch.Tensor,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a batched `uint8`-viewed FP8 E4M3FN tensor directly on GPU before forward.

    Matches the contract: `x = u8_tensor.view(torch.float8_e4m3fn).to(torch.bfloat16) * scale`.
    """
    dev = torch.device(device)
    t_u8 = u8_tensor.to(device=dev, non_blocking=(dev.type == "cuda"))
    t_fp8 = t_u8.view(torch.float8_e4m3fn).to(dtype)
    view_shape = (int(t_u8.shape[0]),) + (1,) * (t_u8.ndim - 1)
    s = scales.to(device=dev, dtype=dtype, non_blocking=(dev.type == "cuda")).view(view_shape)
    return t_fp8 * s


def dequantize_batch_on_gpu(
    batch: dict[str, Any],
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Transfer and dequantize one compact FP8 micro-batch onto `device`."""
    dev = torch.device(device)
    latent = dequantize_fp8_tensor(batch["latent_u8"], batch["latent_scales"], dev, dtype=dtype)
    dino: torch.Tensor | None = None
    if batch["has_dino"] and batch["dino_u8"] is not None:
        dino = dequantize_fp8_tensor(batch["dino_u8"], batch["dino_scales"], dev, dtype=dtype)
    text_emb = dequantize_fp8_tensor(batch["text_u8"], batch["text_scales"], dev, dtype=dtype)
    text_mask = batch["text_mask"].to(device=dev, non_blocking=(dev.type == "cuda"))
    return {
        "latent": latent,
        "dino": dino,
        "text_emb": text_emb,
        "text_mask": text_mask,
        "has_dino": bool(batch["has_dino"]),
        "bucket_hw": batch["bucket_hw"],
        "orig_ids": batch.get("orig_ids", []),
    }


def make_synthetic_fp8_batch(
    batch_size: int,
    bucket_hw: tuple[int, int] = (512, 512),
    *,
    text_len: int = 32,
    text_dim: int = 1024,
    dino_dim: int = 64,
    has_dino: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Generate a unit-variance synthetic FP8 micro-batch matching the real shard contract."""
    bh, bw = int(bucket_hw[0]), int(bucket_hw[1])
    h8, w8 = bh // 8, bw // 8
    h16, w16 = bh // 16, bw // 16
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    def _quant(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        amax = t.abs().amax(dim=tuple(range(1, t.ndim)), keepdim=True)
        scales = torch.clamp(amax / 448.0, min=1e-12)
        q = torch.clamp(t / scales, -448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        return q.contiguous(), scales.reshape(batch_size).to(torch.float32)

    lat = torch.randn((batch_size, 32, h8, w8), generator=g, dtype=torch.float32)
    lat_u8, lat_scales = _quant(lat)

    dino_u8: torch.Tensor | None = None
    dino_scales: torch.Tensor | None = None
    if has_dino:
        dino = torch.randn((batch_size, h16, w16, dino_dim), generator=g, dtype=torch.float32)
        dino_u8, dino_scales = _quant(dino)

    txt = torch.randn((batch_size, text_len, text_dim), generator=g, dtype=torch.float32)
    txt_u8, txt_scales = _quant(txt)
    txt_mask = torch.ones((batch_size, text_len), dtype=torch.uint8)

    return {
        "latent_u8": lat_u8,
        "latent_scales": lat_scales,
        "dino_u8": dino_u8,
        "dino_scales": dino_scales,
        "text_u8": txt_u8,
        "text_scales": txt_scales,
        "text_mask": txt_mask,
        "has_dino": has_dino,
        "bucket_hw": (bh, bw),
        "text_lengths": [text_len] * batch_size,
        "orig_ids": [f"syn_{seed}_{i}" for i in range(batch_size)],
        "sources": ["synthetic"] * batch_size,
        "ratings": ["g"] * batch_size,
        "quality_tags": ["masterpiece"] * batch_size,
    }


class FP8BatchIterableDataset(IterableDataset[dict[str, Any]]):
    """Background-prefetched FP8 micro-batch stream for PyTorch `DataLoader(batch_size=None)`.

    Modes:
      - `lan`: pulls ready FP8 frames from `http://<server_ip>:<port>/batch?bs=N&res=R`
      - `local_tar`: streams local WebDataset `.tar` shards into an in-process RAM bucket pool
      - `gdrive_api`: streams remote shards directly via `GDriveAPIUploader` (Colab A100/L4)
      - `synthetic`: generates unit-variance synthetic FP8 batches for smoke tests
    """

    def __init__(
        self,
        source: str = "lan",
        micro_batch_size: int = 4,
        resolution: int = 512,
        *,
        lan_url: str = "http://127.0.0.1:8080",
        local_tar_dir: str | Path | None = None,
        remote: str = "gdrive:udit_fp8_dataset",
        pipeline_config: str | Path = "config.yaml",
        prefetch_batches: int = 6,
        pin_memory: bool = True,
        max_ram_gb: float = 2.0,
        min_warmup_samples: int = 64,
        request_timeout_sec: float = 15.0,
        lan_wait_timeout_sec: float = 600.0,
        external_stop_event: threading.Event | None = None,
        seed: int = 42,
        synthetic_hw: tuple[int, int] | None = None,
        synthetic_has_dino: bool = True,
        synthetic_text_len: int = 32,
        _lan_backoff_steps: tuple[float, ...] = (1.0, 2.0, 5.0),
        _lan_log_interval_sec: float = 30.0,
        _clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__()
        if source not in ("lan", "local_tar", "gdrive_api", "synthetic"):
            raise ValueError(
                f"Unsupported data source {source!r}; "
                "expected 'lan', 'local_tar', 'gdrive_api', or 'synthetic'."
            )
        self.source = source
        self.micro_batch_size = int(micro_batch_size)
        self.resolution = int(resolution)
        self.lan_url = lan_url.rstrip("/")
        self.local_tar_dir = Path(local_tar_dir) if local_tar_dir is not None else None
        self.remote = remote
        self.pipeline_config = Path(pipeline_config)
        self.prefetch_batches = max(1, int(prefetch_batches))
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self.max_ram_gb = float(max_ram_gb)
        self.min_warmup_samples = int(min_warmup_samples)
        self.request_timeout_sec = float(request_timeout_sec)
        self.lan_wait_timeout_sec = max(0.0, float(lan_wait_timeout_sec))
        self.external_stop_event = external_stop_event
        self.seed = int(seed)
        self.synthetic_hw = (
            synthetic_hw if synthetic_hw is not None else (self.resolution, self.resolution)
        )
        self.synthetic_has_dino = bool(synthetic_has_dino)
        self.synthetic_text_len = int(synthetic_text_len)
        self._lan_backoff_steps = tuple(max(0.0, float(s)) for s in _lan_backoff_steps) or (
            1.0,
            2.0,
            5.0,
        )
        self._lan_log_interval_sec = max(0.1, float(_lan_log_interval_sec))
        self._clock_fn = _clock_fn

    def _pin_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        if not self.pin_memory:
            return batch
        for key in (
            "latent_u8",
            "latent_scales",
            "dino_u8",
            "dino_scales",
            "text_u8",
            "text_scales",
            "text_mask",
        ):
            val = batch.get(key)
            if isinstance(val, torch.Tensor):
                batch[key] = val.pin_memory()
        return batch

    def _is_stopped(self, stop_event: threading.Event) -> bool:
        return stop_event.is_set() or (
            self.external_stop_event is not None and self.external_stop_event.is_set()
        )

    def _wait_interruptible(self, delay: float, stop_event: threading.Event) -> bool:
        """Sleep up to `delay` seconds while waking promptly on local or external stop."""
        remaining = max(0.0, float(delay))
        while remaining > 0.0:
            if self._is_stopped(stop_event):
                return False
            slice_s = min(0.25, remaining)
            if stop_event.wait(slice_s):
                return False
            remaining -= slice_s
        return not self._is_stopped(stop_event)

    def _iter_lan_batches(self, stop_event: threading.Event) -> Iterator[dict[str, Any]]:
        session = requests.Session()
        url = f"{self.lan_url}/batch"
        params = {"bs": self.micro_batch_size, "res": self.resolution}
        wait_start: float | None = None
        last_log_t = 0.0
        backoff_idx = 0
        try:
            while not self._is_stopped(stop_event):
                reason: str | None = None
                try:
                    resp = session.get(url, params=params, timeout=self.request_timeout_sec)
                    if resp.status_code == 200:
                        if wait_start is not None:
                            logger.info(
                                "LAN server %s recovered after %.1fs; resuming training stream.",
                                self.lan_url,
                                self._clock_fn() - wait_start,
                            )
                        wait_start = None
                        backoff_idx = 0
                        yield decode_fp8_batch_frame(resp.content, pin_memory=self.pin_memory)
                        continue
                    if resp.status_code == 503:
                        reason = "HTTP 503 (warming up)"
                    else:
                        reason = f"HTTP {resp.status_code}: {resp.text[:200]}"
                except (
                    ConnectionRefusedError,
                    requests.RequestException,
                    ValueError,
                    OSError,
                ) as exc:
                    if self._is_stopped(stop_event):
                        return
                    reason = f"{type(exc).__name__}: {exc}"

                if self._is_stopped(stop_event):
                    return

                now = self._clock_fn()
                if wait_start is None:
                    wait_start = now
                    last_log_t = now
                    logger.warning(
                        "LAN server %s unavailable (%s); waiting up to %.0fs...",
                        self.lan_url,
                        reason,
                        self.lan_wait_timeout_sec,
                    )
                else:
                    elapsed = now - wait_start
                    if (now - last_log_t) >= self._lan_log_interval_sec:
                        logger.warning(
                            "Still waiting for LAN server %s (%.1f/%.0fs elapsed, last=%s)...",
                            self.lan_url,
                            elapsed,
                            self.lan_wait_timeout_sec,
                            reason,
                        )
                        last_log_t = now
                    if self.lan_wait_timeout_sec > 0.0 and elapsed >= self.lan_wait_timeout_sec:
                        raise TimeoutError(
                            f"Timed out waiting for LAN server {self.lan_url} after "
                            f"{elapsed:.1f}s (limit={self.lan_wait_timeout_sec:.0f}s, "
                            f"last={reason})"
                        )

                delay = self._lan_backoff_steps[min(backoff_idx, len(self._lan_backoff_steps) - 1)]
                backoff_idx += 1
                if not self._wait_interruptible(delay, stop_event):
                    return
        finally:
            session.close()

    def _iter_pool_batches(self, stop_event: threading.Event) -> Iterator[dict[str, Any]]:
        pool = BucketShufflePool(
            max_ram_gb=self.max_ram_gb,
            min_warmup_samples=self.min_warmup_samples,
        )
        subdir = "shards_1024" if self.resolution == 1024 else "shards_512"

        uploader: Any | None = None
        if self.source == "gdrive_api":
            from fp8_pipeline.config import load_config
            from fp8_pipeline.uploader import GDriveAPIUploader

            cfg = load_config(self.pipeline_config)
            cfg.env.rclone_remote = self.remote
            uploader = GDriveAPIUploader(cfg)

        def _producer() -> None:
            epoch = 0
            while not stop_event.is_set():
                try:
                    if self.source == "local_tar":
                        if self.local_tar_dir is None:
                            raise ValueError("local_tar_dir is required for source='local_tar'")
                        cand = self.local_tar_dir / subdir
                        search_dir = cand if cand.is_dir() else self.local_tar_dir
                        shards = [str(p) for p in sorted(search_dir.glob("*.tar")) if p.is_file()]
                    else:
                        assert uploader is not None
                        remote_dir = uploader.remote_path(subdir)
                        files = uploader.list_remote_files(remote_dir, suffix=".tar")
                        shards = [str(f["remote_path"]) for f in files]
                except Exception as exc:
                    logger.warning("Failed listing shards (%s); retrying in 5s", exc)
                    stop_event.wait(5.0)
                    continue

                if not shards:
                    logger.warning(
                        "No .tar shards found for source=%s; retrying in 5s", self.source
                    )
                    stop_event.wait(5.0)
                    continue

                rng = random.Random(self.seed + epoch)
                rng.shuffle(shards)
                for shard_ref in shards:
                    if stop_event.is_set():
                        return
                    try:
                        if self.source == "local_tar":
                            with open(shard_ref, "rb") as fh:
                                for s in iter_tar_fp8_samples(fh):
                                    if not pool.put(s, stop_event=stop_event):
                                        return
                        else:
                            assert uploader is not None
                            with uploader.open_remote_stream(shard_ref) as stream:
                                for s in iter_tar_fp8_samples(stream):
                                    if not pool.put(s, stop_event=stop_event):
                                        return
                    except Exception as exc:
                        if stop_event.is_set():
                            return
                        logger.warning("Error reading shard %s: %s", shard_ref, exc)
                pool.mark_warmed_up()
                epoch += 1

        prod_thread = threading.Thread(target=_producer, daemon=True, name="fp8-pool-producer")
        prod_thread.start()
        pop_rng = random.Random(self.seed + 7919)
        try:
            while not stop_event.is_set():
                samples: list[CompactFP8Sample] | None = pool.pop_batch(
                    self.micro_batch_size, pop_rng
                )
                if samples is None:
                    stop_event.wait(0.05)
                    continue
                frame = pack_fp8_batch_frame(samples)
                yield decode_fp8_batch_frame(frame, pin_memory=self.pin_memory)
        finally:
            pool.close()
            _safe_join(prod_thread, timeout=3.0)

    def _iter_synthetic_batches(self, stop_event: threading.Event) -> Iterator[dict[str, Any]]:
        idx = 0
        while not stop_event.is_set():
            batch = make_synthetic_fp8_batch(
                batch_size=self.micro_batch_size,
                bucket_hw=self.synthetic_hw,
                text_len=self.synthetic_text_len,
                has_dino=self.synthetic_has_dino,
                seed=self.seed + idx,
            )
            idx += 1
            yield self._pin_batch(batch)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        stop_event = threading.Event()
        buf: queue.Queue[dict[str, Any] | BaseException | None] = queue.Queue(
            maxsize=self.prefetch_batches
        )

        def _prefetch_worker() -> None:
            try:
                if self.source == "lan":
                    gen = self._iter_lan_batches(stop_event)
                elif self.source == "synthetic":
                    gen = self._iter_synthetic_batches(stop_event)
                else:
                    gen = self._iter_pool_batches(stop_event)

                for item in gen:
                    while not self._is_stopped(stop_event):
                        try:
                            buf.put(item, timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                if not self._is_stopped(stop_event):
                    try:
                        buf.put(exc, timeout=0.5)
                    except queue.Full:
                        pass
            finally:
                try:
                    buf.put(None, timeout=0.5)
                except queue.Full:
                    pass

        worker = threading.Thread(target=_prefetch_worker, daemon=True, name="fp8-prefetch")
        worker.start()
        try:
            while True:
                try:
                    item = buf.get(timeout=0.25)
                except queue.Empty:
                    if self._is_stopped(stop_event):
                        break
                    continue
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_event.set()
            _safe_join(worker, timeout=3.0)
