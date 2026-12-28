"""Streaming FP8 dataset client for LAN RAM server, local `.tar`, Drive API, and synthetic."""

from __future__ import annotations

import collections
import contextlib
import http.client
import logging
import os
import queue
import random
import socket
import sys
import threading
import time
import urllib.parse
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
from torch.utils.data import IterableDataset

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from .wire import (
    _WIRE_PREFIX_STRUCT,
    MAX_WIRE_FRAME_BYTES,
    MAX_WIRE_HEADER_BYTES,
    WIRE_MAGIC,
    WIRE_VERSION,
    BucketShufflePool,
    CompactFP8Sample,
    iter_tar_fp8_samples,
    pack_fp8_batch_frame,
    parse_fp8_batch_header,
    unpack_fp8_batch_frame,
)

logger = logging.getLogger(__name__)

_ORIG_REQUESTS_GET = requests.Session.get
_SLAB_ALIGN_SMALL = 64 * 1024
_SLAB_ALIGN_LARGE = 256 * 1024
_SLAB_POOL_MAX_SLABS = 16
_SLAB_POOL_MAX_BYTES = 128 * 1024 * 1024


def _safe_join(thread: threading.Thread, timeout: float = 3.0) -> None:
    """Join a daemon worker thread unless the Python interpreter is finalizing."""
    if sys.is_finalizing():
        return
    try:
        thread.join(timeout=timeout)
    except RuntimeError:
        if not sys.is_finalizing():
            raise


class _OwnedSlabArray(np.ndarray):
    """NumPy array view that keeps its `_PinnedSlabLease` alive for all derived views."""

    _lease: _PinnedSlabLease | None

    def __array_finalize__(self, obj: Any) -> None:
        self._lease = getattr(obj, "_lease", None)


class _PinnedSlabLease:
    """RAII lease for a reusable pinned host `uint8` tensor returned to pool on final ref drop."""

    __slots__ = ("tensor", "_pool", "_h2d_event", "_event_device", "_has_h2d", "_released")

    def __init__(
        self,
        tensor: torch.Tensor,
        event: Any | None,
        pool: _PinnedSlabPool,
        event_device: int | None = None,
    ) -> None:
        self.tensor = tensor
        self._pool = pool
        self._h2d_event = event
        self._event_device = event_device
        self._has_h2d = False
        self._released = False

    def make_owned_array(self) -> _OwnedSlabArray:
        """Return a NumPy view referencing `self` without creating a reference cycle."""
        arr: _OwnedSlabArray = self.tensor.numpy().view(_OwnedSlabArray)
        arr._lease = self
        return arr

    def record_h2d_on_stream(
        self, stream: Any | None = None, device_index: int | None = None
    ) -> None:
        """Record the slab's reusable CUDA event on `stream` after async H2D."""
        if stream is None:
            stream = torch.cuda.current_stream(device_index)
        dev_idx = int(
            device_index
            if device_index is not None
            else getattr(stream.device, "index", torch.cuda.current_device())
        )
        ev = self._h2d_event
        if ev is None or (self._event_device is not None and self._event_device != dev_idx):
            if ev is not None and self._has_h2d:
                ev.synchronize()
            with torch.cuda.device(dev_idx):
                ev = torch.cuda.Event()
            self._h2d_event = ev
            self._event_device = dev_idx
        elif self._event_device is None:
            self._event_device = dev_idx
        ev.record(stream)
        self._has_h2d = True

    def record_h2d_on_current_stream(self) -> None:
        """Record the slab's reusable CUDA event on the current CUDA stream."""
        self.record_h2d_on_stream()

    def __del__(self) -> None:
        if self._released or sys.is_finalizing():
            return
        self._released = True
        try:
            self._pool.release(self.tensor, self._h2d_event, self._has_h2d, self._event_device)
        except Exception:
            pass


class _PinnedSlabPool:
    """Thread-safe bounded pool of reusable pinned `uint8` slabs to avoid CUDA host alloc locks."""

    def __init__(
        self,
        max_slabs: int = _SLAB_POOL_MAX_SLABS,
        max_total_bytes: int = _SLAB_POOL_MAX_BYTES,
    ) -> None:
        self._max_slabs = max(1, int(max_slabs))
        self._max_total_bytes = max(1, int(max_total_bytes))
        self._lock = threading.Lock()
        self._free: collections.deque[tuple[torch.Tensor, Any | None, bool, int | None]] = (
            collections.deque()
        )
        self._total_bytes = 0

    @staticmethod
    def _quantize_size(min_bytes: int) -> int:
        n = max(1, int(min_bytes))
        align = _SLAB_ALIGN_SMALL if n <= _SLAB_ALIGN_LARGE else _SLAB_ALIGN_LARGE
        return ((n + align - 1) // align) * align

    def acquire(self, min_bytes: int) -> _PinnedSlabLease:
        """Acquire a pinned `uint8` slab with at least `min_bytes` capacity."""
        need = max(1, int(min_bytes))
        max_ok = max(need * 4, 4 * 1024 * 1024)
        pending: tuple[torch.Tensor, Any | None, int | None] | None = None

        with self._lock:
            # First pass: prefer oldest free slab whose previous H2D DMA is already complete.
            for idx, (t, ev, has_h2d, ev_dev) in enumerate(self._free):
                cap = int(t.numel())
                if need <= cap <= max_ok and (not has_h2d or ev is None or ev.query()):
                    del self._free[idx]
                    self._total_bytes -= cap
                    return _PinnedSlabLease(t, ev, self, event_device=ev_dev)
            # Second pass: take oldest size-matching slab and sync its H2D event outside lock.
            for idx, (t, ev, _has_h2d, ev_dev) in enumerate(self._free):
                cap = int(t.numel())
                if need <= cap <= max_ok:
                    del self._free[idx]
                    self._total_bytes -= cap
                    pending = (t, ev, ev_dev)
                    break

        if pending is not None:
            t, ev, ev_dev = pending
            if ev is not None:
                ev.synchronize()
            return _PinnedSlabLease(t, ev, self, event_device=ev_dev)

        alloc_bytes = self._quantize_size(need)
        tensor = torch.empty(alloc_bytes, dtype=torch.uint8, pin_memory=True)
        return _PinnedSlabLease(tensor, None, self, event_device=None)

    def release(
        self,
        tensor: torch.Tensor,
        ev: Any | None,
        has_h2d: bool,
        event_device: int | None = None,
    ) -> None:
        """Return a pinned slab to the pool, syncing any evicted slab's in-flight H2D DMA first."""
        if sys.is_finalizing():
            return
        cap = int(tensor.numel())
        if cap > self._max_total_bytes:
            # Sync before dropping oversized slab so non-zero-offset DMAs never alias freed memory.
            if has_h2d and ev is not None:
                ev.synchronize()
            return
        evicted_to_sync: list[tuple[torch.Tensor, Any]] = []
        with self._lock:
            while self._free and (
                len(self._free) >= self._max_slabs
                or self._total_bytes + cap > self._max_total_bytes
            ):
                old_t, old_ev, old_has_h2d, _ = self._free.popleft()
                self._total_bytes -= int(old_t.numel())
                if old_has_h2d and old_ev is not None:
                    evicted_to_sync.append((old_t, old_ev))
            self._free.append((tensor, ev, has_h2d, event_device))
            self._total_bytes += cap
        # Sync evicted slabs outside lock while holding `old_t` alive until DMA finishes.
        for _old_t, old_ev in evicted_to_sync:
            old_ev.synchronize()


_PINNED_SLAB_POOL = _PinnedSlabPool()


def _slab_total_bytes(payload_nbytes: int, bs: int, has_dino: bool) -> tuple[int, int]:
    """Return `(scale_base_offset, total_slab_bytes)` with 4-byte alignment for float32 scales."""
    scale_base = (payload_nbytes + 3) & ~3
    n_scale_vecs = 3 if has_dino else 2
    return scale_base, scale_base + n_scale_vecs * bs * 4


def _build_batch_from_slab(
    header: dict[str, Any],
    arr: np.ndarray,
    lease: _PinnedSlabLease | None,
    lat_nbytes: int,
    dino_nbytes: int,
    txt_nbytes: int,
    mask_nbytes: int,
) -> dict[str, Any]:
    """Slice a contiguous payload+scales slab into zero-copy tensor views matching public schema."""
    bs = int(header["batch_size"])
    lat_shape = (bs, *(int(d) for d in header["latent_shape"]))
    has_dino = bool(header["has_dino"])
    dino_shape: tuple[int, ...] | None = None
    if has_dino and header.get("dino_shape") is not None:
        dino_shape = (bs, *(int(d) for d in header["dino_shape"]))
    max_text_len = int(header["max_text_len"])
    text_dim = int(header["text_dim"])
    txt_shape = (bs, max_text_len, text_dim)
    mask_shape = (bs, max_text_len)

    lat_off = 0
    dino_off = lat_nbytes
    txt_off = dino_off + dino_nbytes
    mask_off = txt_off + txt_nbytes
    payload_nbytes = mask_off + mask_nbytes
    scale_base, used_bytes = _slab_total_bytes(payload_nbytes, bs, has_dino)
    scale_nbytes = bs * 4

    lat_s_off = scale_base
    if has_dino and dino_shape is not None:
        dino_s_off = lat_s_off + scale_nbytes
        txt_s_off = dino_s_off + scale_nbytes
    else:
        dino_s_off = -1
        txt_s_off = lat_s_off + scale_nbytes

    # Write compact float32 scales (typically 24-96 bytes total) into the aligned slab tail.
    scales_f32 = arr[scale_base:used_bytes].view(np.float32)
    scales_f32[0:bs] = header["latent_scales"]
    if has_dino and dino_shape is not None:
        scales_f32[bs : 2 * bs] = header["dino_scales"]
        scales_f32[2 * bs : 3 * bs] = header["text_scales"]
    else:
        scales_f32[bs : 2 * bs] = header["text_scales"]

    latent_u8 = torch.from_numpy(arr[lat_off : lat_off + lat_nbytes]).view(lat_shape)
    latent_scales = torch.from_numpy(arr[lat_s_off : lat_s_off + scale_nbytes].view(np.float32))

    dino_u8: torch.Tensor | None = None
    dino_scales: torch.Tensor | None = None
    if has_dino and dino_shape is not None:
        dino_u8 = torch.from_numpy(arr[dino_off : dino_off + dino_nbytes]).view(dino_shape)
        dino_scales = torch.from_numpy(arr[dino_s_off : dino_s_off + scale_nbytes].view(np.float32))

    text_u8 = torch.from_numpy(arr[txt_off : txt_off + txt_nbytes]).view(txt_shape)
    text_scales = torch.from_numpy(arr[txt_s_off : txt_s_off + scale_nbytes].view(np.float32))
    text_mask = torch.from_numpy(arr[mask_off : mask_off + mask_nbytes]).view(mask_shape)

    batch: dict[str, Any] = {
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
        "_slab_u8": torch.from_numpy(arr[:used_bytes]),
        "_slab_layout": (
            lat_off,
            lat_nbytes,
            lat_shape,
            dino_off,
            dino_nbytes,
            dino_shape,
            txt_off,
            txt_nbytes,
            txt_shape,
            mask_off,
            mask_nbytes,
            mask_shape,
            lat_s_off,
            dino_s_off,
            txt_s_off,
            bs,
        ),
    }
    if lease is not None:
        batch["_slab_lease"] = lease
    return batch


def decode_fp8_batch_frame(
    payload: bytes | bytearray | memoryview,
    *,
    pin_memory: bool = False,
) -> dict[str, Any]:
    """Decode a binary `UDITFP8B` frame into compact CPU `uint8` tensors (zero BF16 inflation)."""
    header, lat_mv, dino_mv, txt_mv, mask_mv = unpack_fp8_batch_frame(payload)
    bs = int(header["batch_size"])
    has_dino = (
        bool(header["has_dino"]) and dino_mv is not None and header.get("dino_shape") is not None
    )

    lat_n = len(lat_mv)
    dino_n = len(dino_mv) if (has_dino and dino_mv is not None) else 0
    txt_n = len(txt_mv)
    mask_n = len(mask_mv)
    payload_n = lat_n + dino_n + txt_n + mask_n
    _, used_bytes = _slab_total_bytes(payload_n, bs, has_dino)

    lease: _PinnedSlabLease | None = None
    if pin_memory:
        lease = _PINNED_SLAB_POOL.acquire(used_bytes)
        arr: np.ndarray = lease.make_owned_array()
    else:
        arr = torch.empty(used_bytes, dtype=torch.uint8).numpy()

    # Copy all 4 contiguous wire sections in one memcpy directly from payload.
    src_mv = memoryview(payload).cast("B")
    payload_start = len(src_mv) - payload_n
    memoryview(arr)[:payload_n] = src_mv[payload_start:]

    return _build_batch_from_slab(header, arr, lease, lat_n, dino_n, txt_n, mask_n)


def _read_exact_into(resp: http.client.HTTPResponse, dst_mv: memoryview) -> None:
    """Read exactly `len(dst_mv)` bytes from an `HTTPResponse` into `dst_mv` with zero copy."""
    total = len(dst_mv)
    n = 0
    while n < total:
        k = resp.readinto(dst_mv[n:total])
        if not k:
            raise ValueError(f"Truncated FP8 frame stream: got {n} of {total} bytes")
        n += k


def _decode_http_response_to_slab(
    resp: http.client.HTTPResponse,
    *,
    pin_memory: bool,
    prefix_buf: bytearray,
    header_buf: bytearray,
) -> tuple[dict[str, Any], bytearray]:
    """Stream an HTTP/1.1 `UDITFP8B` response directly from socket into a pinned slab."""
    clen_raw = resp.getheader("Content-Length")
    clen: int | None = None
    if clen_raw is not None:
        try:
            clen = int(clen_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length header: {clen_raw!r}") from exc
        if clen < _WIRE_PREFIX_STRUCT.size:
            raise ValueError(f"Truncated FP8 frame: {clen} bytes")
        if clen > MAX_WIRE_FRAME_BYTES:
            raise ValueError(
                f"Oversized FP8 frame: {clen} bytes exceeds limit {MAX_WIRE_FRAME_BYTES}"
            )

    _read_exact_into(resp, memoryview(prefix_buf))
    magic, version, header_len = _WIRE_PREFIX_STRUCT.unpack_from(prefix_buf, 0)
    if magic != WIRE_MAGIC:
        raise ValueError(f"Invalid FP8 frame magic: {magic!r}")
    if version != WIRE_VERSION:
        raise ValueError(f"Unsupported FP8 frame version: {version}")
    if header_len == 0 or header_len > MAX_WIRE_HEADER_BYTES:
        raise ValueError(
            f"Invalid FP8 frame header length: {header_len} (max={MAX_WIRE_HEADER_BYTES})"
        )
    if clen is not None and _WIRE_PREFIX_STRUCT.size + header_len > clen:
        raise ValueError("Truncated FP8 frame header.")

    if len(header_buf) < header_len:
        header_buf = bytearray(max(header_len, len(header_buf) * 2))
    hdr_mv = memoryview(header_buf)[:header_len]
    _read_exact_into(resp, hdr_mv)
    header, lat_n, dino_n, txt_n, mask_n = parse_fp8_batch_header(hdr_mv)

    payload_n = lat_n + dino_n + txt_n + mask_n
    expected_total = _WIRE_PREFIX_STRUCT.size + header_len + payload_n
    if expected_total > MAX_WIRE_FRAME_BYTES:
        raise ValueError(
            f"Oversized FP8 frame: {expected_total} bytes exceeds limit {MAX_WIRE_FRAME_BYTES}"
        )
    if clen is not None and clen != expected_total:
        raise ValueError(f"FP8 frame payload mismatch: got {clen} bytes, expected {expected_total}")

    bs = int(header["batch_size"])
    has_dino = bool(header["has_dino"]) and header.get("dino_shape") is not None
    _, used_bytes = _slab_total_bytes(payload_n, bs, has_dino)

    lease: _PinnedSlabLease | None = None
    if pin_memory:
        lease = _PINNED_SLAB_POOL.acquire(used_bytes)
        arr: np.ndarray = lease.make_owned_array()
    else:
        arr = torch.empty(used_bytes, dtype=torch.uint8).numpy()

    _read_exact_into(resp, memoryview(arr)[:payload_n])
    if clen is None:
        extra = resp.read(1)
        if extra:
            raise ValueError("FP8 frame payload mismatch: unexpected trailing bytes")

    return _build_batch_from_slab(header, arr, lease, lat_n, dino_n, txt_n, mask_n), header_buf


def _can_use_direct_http(lan_url: str) -> tuple[str, int, str] | None:
    """Return `(host, port, base_path)` when fast direct `http.client` streaming is safe."""
    if requests.Session.get is not _ORIG_REQUESTS_GET:
        return None
    if any(os.environ.get(k) for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")):
        return None
    parsed = urllib.parse.urlsplit(lan_url)
    if parsed.scheme != "http" or not parsed.hostname or parsed.username or parsed.password:
        return None
    port = parsed.port if parsed.port is not None else 80
    base_path = parsed.path.rstrip("/")
    return parsed.hostname, int(port), base_path


_DTYPE_TO_TRITON_CODE = {
    torch.bfloat16: 0,
    torch.float32: 1,
    torch.float16: 2,
}
_DEQUANT_TRITON_BLOCK = 2048

if _HAS_TRITON:

    @triton.jit
    def _fused_fp8_dequant_kernel(
        x_ptr,
        s_ptr,
        out_ptr,
        n_per_sample,
        OUT_DTYPE: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid_n = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs = pid_n * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_per_sample
        base = pid_b * n_per_sample
        x_fp8 = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        x_f32 = x_fp8.to(tl.float32)
        s_f32 = tl.load(s_ptr + pid_b)
        if OUT_DTYPE == 0:
            s_val = s_f32.to(tl.bfloat16).to(tl.float32)
            out = (x_f32 * s_val).to(tl.bfloat16)
        elif OUT_DTYPE == 1:
            out = x_f32 * s_f32
        else:
            s_val = s_f32.to(tl.float16).to(tl.float32)
            out = (x_f32 * s_val).to(tl.float16)
        tl.store(out_ptr + base + offs, out, mask=mask)

    @triton.jit
    def _fused_fp8_slab_dequant_kernel(
        slab_fp8_ptr,
        lat_s_ptr,
        dino_s_ptr,
        txt_s_ptr,
        lat_out_ptr,
        dino_out_ptr,
        txt_out_ptr,
        lat_off,
        lat_per_sample,
        lat_blks,
        dino_off,
        dino_per_sample,
        dino_blks,
        txt_off,
        txt_per_sample,
        HAS_DINO: tl.constexpr,
        OUT_DTYPE: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid_blk = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs = tl.arange(0, BLOCK)

        if pid_blk < lat_blks:
            elem_offs = pid_blk * BLOCK + offs
            mask = elem_offs < lat_per_sample
            base = pid_b * lat_per_sample
            x_fp8 = tl.load(slab_fp8_ptr + lat_off + base + elem_offs, mask=mask, other=0.0)
            s_f32 = tl.load(lat_s_ptr + pid_b)
            x_f32 = x_fp8.to(tl.float32)
            if OUT_DTYPE == 0:
                out = (x_f32 * s_f32.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            elif OUT_DTYPE == 1:
                out = x_f32 * s_f32
            else:
                out = (x_f32 * s_f32.to(tl.float16).to(tl.float32)).to(tl.float16)
            tl.store(lat_out_ptr + base + elem_offs, out, mask=mask)
        elif HAS_DINO and pid_blk < lat_blks + dino_blks:
            local_blk = pid_blk - lat_blks
            elem_offs = local_blk * BLOCK + offs
            mask = elem_offs < dino_per_sample
            base = pid_b * dino_per_sample
            x_fp8 = tl.load(slab_fp8_ptr + dino_off + base + elem_offs, mask=mask, other=0.0)
            s_f32 = tl.load(dino_s_ptr + pid_b)
            x_f32 = x_fp8.to(tl.float32)
            if OUT_DTYPE == 0:
                out = (x_f32 * s_f32.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            elif OUT_DTYPE == 1:
                out = x_f32 * s_f32
            else:
                out = (x_f32 * s_f32.to(tl.float16).to(tl.float32)).to(tl.float16)
            tl.store(dino_out_ptr + base + elem_offs, out, mask=mask)
        else:
            local_blk = pid_blk - lat_blks - (dino_blks if HAS_DINO else 0)
            elem_offs = local_blk * BLOCK + offs
            mask = elem_offs < txt_per_sample
            base = pid_b * txt_per_sample
            x_fp8 = tl.load(slab_fp8_ptr + txt_off + base + elem_offs, mask=mask, other=0.0)
            s_f32 = tl.load(txt_s_ptr + pid_b)
            x_f32 = x_fp8.to(tl.float32)
            if OUT_DTYPE == 0:
                out = (x_f32 * s_f32.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            elif OUT_DTYPE == 1:
                out = x_f32 * s_f32
            else:
                out = (x_f32 * s_f32.to(tl.float16).to(tl.float32)).to(tl.float16)
            tl.store(txt_out_ptr + base + elem_offs, out, mask=mask)


def _dequantize_gpu_views(
    u8_gpu: torch.Tensor,
    scales_gpu: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize already-on-device uint8 FP8 tensor and float32 per-sample scales."""
    out_code = _DTYPE_TO_TRITON_CODE.get(dtype)
    if (
        _HAS_TRITON
        and out_code is not None
        and u8_gpu.is_cuda
        and u8_gpu.is_contiguous()
        and scales_gpu.dtype == torch.float32
        and scales_gpu.is_contiguous()
    ):
        bs = int(u8_gpu.shape[0])
        n_per_sample = int(u8_gpu.numel()) // bs if bs > 0 else 0
        out = torch.empty(u8_gpu.shape, device=u8_gpu.device, dtype=dtype)
        if bs > 0 and n_per_sample > 0:
            grid = ((n_per_sample + _DEQUANT_TRITON_BLOCK - 1) // _DEQUANT_TRITON_BLOCK, bs)
            _fused_fp8_dequant_kernel[grid](
                u8_gpu.view(torch.float8_e4m3fn),
                scales_gpu,
                out,
                n_per_sample,
                OUT_DTYPE=out_code,
                BLOCK=_DEQUANT_TRITON_BLOCK,
                num_warps=4,
            )
        return out

    view_shape = (int(u8_gpu.shape[0]),) + (1,) * (u8_gpu.ndim - 1)
    return u8_gpu.view(torch.float8_e4m3fn).to(dtype) * scales_gpu.to(dtype=dtype).view(view_shape)


def dequantize_fp8_tensor(
    u8_tensor: torch.Tensor,
    scales: torch.Tensor,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a batched `uint8`-viewed FP8 E4M3FN tensor directly on GPU before forward.

    Matches the contract: `x = u8_tensor.view(torch.float8_e4m3fn).to(torch.bfloat16) * scale`.
    """
    if u8_tensor.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 tensor for FP8 dequant, got {u8_tensor.dtype}")
    if u8_tensor.ndim < 1:
        raise ValueError(
            f"Expected >=1D tensor for FP8 dequant, got shape {tuple(u8_tensor.shape)}"
        )
    if scales.ndim != 1 or int(scales.shape[0]) != int(u8_tensor.shape[0]):
        raise ValueError(
            f"Scale shape {tuple(scales.shape)} does not match batch size {u8_tensor.shape[0]}"
        )
    dev = torch.device(device)
    non_blocking = dev.type == "cuda"
    t_u8 = u8_tensor.contiguous().to(device=dev, non_blocking=non_blocking)
    s_gpu = scales.to(device=dev, non_blocking=non_blocking)
    return _dequantize_gpu_views(t_u8, s_gpu, dtype)


def _slab_pointers_valid(
    batch: dict[str, Any], slab_u8: torch.Tensor, layout: tuple[Any, ...]
) -> bool:
    """Verify public batch tensor entries still point into `slab_u8` at their expected offsets."""
    (
        lat_off,
        _lat_n,
        _lat_shape,
        dino_off,
        _dino_n,
        dino_shape,
        txt_off,
        _txt_n,
        _txt_shape,
        mask_off,
        _mask_n,
        _mask_shape,
        lat_s_off,
        dino_s_off,
        txt_s_off,
        _bs,
    ) = layout
    base_ptr = slab_u8.data_ptr()
    if (
        batch["latent_u8"].data_ptr() != base_ptr + lat_off
        or batch["latent_scales"].data_ptr() != base_ptr + lat_s_off
        or batch["text_u8"].data_ptr() != base_ptr + txt_off
        or batch["text_scales"].data_ptr() != base_ptr + txt_s_off
        or batch["text_mask"].data_ptr() != base_ptr + mask_off
    ):
        return False
    has_dino = bool(batch["has_dino"]) and batch["dino_u8"] is not None
    if has_dino:
        if (
            dino_shape is None
            or dino_s_off < 0
            or batch["dino_scales"] is None
            or batch["dino_u8"].data_ptr() != base_ptr + dino_off
            or batch["dino_scales"].data_ptr() != base_ptr + dino_s_off
        ):
            return False
    return True


def dequantize_batch_on_gpu(
    batch: dict[str, Any],
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Transfer and dequantize one compact FP8 micro-batch onto `device`."""
    dev = torch.device(device)
    slab_u8 = batch.get("_slab_u8")
    layout = batch.get("_slab_layout")

    if (
        dev.type == "cuda"
        and isinstance(slab_u8, torch.Tensor)
        and isinstance(layout, tuple)
        and _slab_pointers_valid(batch, slab_u8, layout)
    ):
        (
            lat_off,
            lat_n,
            lat_shape,
            dino_off,
            dino_n,
            dino_shape,
            txt_off,
            txt_n,
            txt_shape,
            mask_off,
            mask_n,
            mask_shape,
            lat_s_off,
            dino_s_off,
            txt_s_off,
            bs,
        ) = layout
        scale_n = bs * 4
        with torch.cuda.device(dev):
            cur_stream = torch.cuda.current_stream(dev)
            dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
            # Single contiguous async H2D transfer for all payloads + mask + scales.
            slab_gpu = slab_u8.to(device=dev, non_blocking=True)
            lease = batch.get("_slab_lease")
            if lease is not None:
                lease.record_h2d_on_stream(cur_stream, dev_idx)

            lat_s_g = slab_gpu[lat_s_off : lat_s_off + scale_n].view(torch.float32)
            txt_s_g = slab_gpu[txt_s_off : txt_s_off + scale_n].view(torch.float32)
            has_dino = (
                bool(batch["has_dino"]) and batch["dino_u8"] is not None and dino_shape is not None
            )
            dino_s_g = (
                slab_gpu[dino_s_off : dino_s_off + scale_n].view(torch.float32)
                if has_dino
                else lat_s_g
            )

            out_code = _DTYPE_TO_TRITON_CODE.get(dtype)
            if _HAS_TRITON and out_code is not None and bs > 0:
                latent = torch.empty(lat_shape, device=dev, dtype=dtype)
                text_emb = torch.empty(txt_shape, device=dev, dtype=dtype)
                dino: torch.Tensor | None = (
                    torch.empty(dino_shape, device=dev, dtype=dtype)
                    if (has_dino and dino_shape is not None)
                    else None
                )
                lat_per = lat_n // bs
                dino_per = (dino_n // bs) if has_dino else 0
                txt_per = txt_n // bs
                blk = _DEQUANT_TRITON_BLOCK
                lat_blks = (lat_per + blk - 1) // blk
                dino_blks = ((dino_per + blk - 1) // blk) if has_dino else 0
                txt_blks = (txt_per + blk - 1) // blk
                total_blks = lat_blks + dino_blks + txt_blks
                if total_blks > 0:
                    _fused_fp8_slab_dequant_kernel[(total_blks, bs)](
                        slab_gpu.view(torch.float8_e4m3fn),
                        lat_s_g,
                        dino_s_g,
                        txt_s_g,
                        latent,
                        dino if dino is not None else latent,
                        text_emb,
                        lat_off,
                        lat_per,
                        lat_blks,
                        dino_off,
                        dino_per,
                        dino_blks,
                        txt_off,
                        txt_per,
                        HAS_DINO=has_dino,
                        OUT_DTYPE=out_code,
                        BLOCK=blk,
                        num_warps=4,
                    )
            else:
                lat_u8_g = slab_gpu[lat_off : lat_off + lat_n].view(lat_shape)
                latent = _dequantize_gpu_views(lat_u8_g, lat_s_g, dtype)
                dino = None
                if has_dino and dino_shape is not None:
                    dino_u8_g = slab_gpu[dino_off : dino_off + dino_n].view(dino_shape)
                    dino = _dequantize_gpu_views(dino_u8_g, dino_s_g, dtype)
                txt_u8_g = slab_gpu[txt_off : txt_off + txt_n].view(txt_shape)
                text_emb = _dequantize_gpu_views(txt_u8_g, txt_s_g, dtype)
            text_mask = slab_gpu[mask_off : mask_off + mask_n].view(mask_shape)
        return {
            "latent": latent,
            "dino": dino,
            "text_emb": text_emb,
            "text_mask": text_mask,
            "has_dino": bool(has_dino and dino is not None),
            "bucket_hw": batch["bucket_hw"],
            "orig_ids": batch.get("orig_ids", []),
        }

    lease_fb = batch.get("_slab_lease") if dev.type == "cuda" else None
    ctx = torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()
    with ctx:
        try:
            latent = dequantize_fp8_tensor(
                batch["latent_u8"], batch["latent_scales"], dev, dtype=dtype
            )
            dino_fb: torch.Tensor | None = None
            if batch["has_dino"] and batch["dino_u8"] is not None:
                dino_fb = dequantize_fp8_tensor(
                    batch["dino_u8"], batch["dino_scales"], dev, dtype=dtype
                )
            text_emb = dequantize_fp8_tensor(
                batch["text_u8"], batch["text_scales"], dev, dtype=dtype
            )
            text_mask = batch["text_mask"].to(device=dev, non_blocking=(dev.type == "cuda"))
        finally:
            if lease_fb is not None:
                cur_stream = torch.cuda.current_stream(dev)
                dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                lease_fb.record_h2d_on_stream(cur_stream, dev_idx)
    return {
        "latent": latent,
        "dino": dino_fb,
        "text_emb": text_emb,
        "text_mask": text_mask,
        "has_dino": bool(batch["has_dino"] and dino_fb is not None),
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
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if text_len < 1 or text_dim < 1:
        raise ValueError(f"text_len ({text_len}) and text_dim ({text_dim}) must be >= 1")
    bh, bw = int(bucket_hw[0]), int(bucket_hw[1])
    if bh <= 0 or bw <= 0 or bh % 32 != 0 or bw % 32 != 0:
        raise ValueError(f"bucket_hw must be positive and divisible by 32, got {(bh, bw)}")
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
        _lan_backoff_steps: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 15.0),
        _lan_log_interval_sec: float = 30.0,
        _clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__()
        if source not in ("lan", "local_tar", "gdrive_api", "synthetic"):
            raise ValueError(
                f"Unsupported data source {source!r}; "
                "expected 'lan', 'local_tar', 'gdrive_api', or 'synthetic'."
            )
        if int(micro_batch_size) < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {micro_batch_size}")
        if int(resolution) <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if float(request_timeout_sec) <= 0.0:
            raise ValueError(f"request_timeout_sec must be positive, got {request_timeout_sec}")
        if float(max_ram_gb) <= 0.0:
            raise ValueError(f"max_ram_gb must be positive, got {max_ram_gb}")
        if source == "local_tar" and (local_tar_dir is None or str(local_tar_dir).strip() == ""):
            raise ValueError("local_tar_dir is required when source='local_tar'")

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
        self.min_warmup_samples = max(1, int(min_warmup_samples))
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
            4.0,
            8.0,
            15.0,
        )
        self._lan_log_interval_sec = max(0.1, float(_lan_log_interval_sec))
        self._clock_fn = _clock_fn
        self._active_lock = threading.Lock()
        self._active_cleanups: set[Callable[[], None]] = set()

    def close(self) -> None:
        """Stop all active prefetch iterators and release their threads and HTTP sessions."""
        with self._active_lock:
            cleanups = list(self._active_cleanups)
        for cleanup in cleanups:
            cleanup()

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
            slice_s = min(0.05, remaining)
            if stop_event.wait(slice_s):
                return False
            remaining -= slice_s
        return not self._is_stopped(stop_event)

    def _iter_lan_batches(self, stop_event: threading.Event) -> Iterator[dict[str, Any]]:
        direct_target = _can_use_direct_http(self.lan_url)
        if direct_target is not None:
            yield from self._iter_lan_batches_direct(stop_event, *direct_target)
            return
        yield from self._iter_lan_batches_requests(stop_event)

    def _iter_lan_batches_direct(
        self,
        stop_event: threading.Event,
        host: str,
        port: int,
        base_path: str,
    ) -> Iterator[dict[str, Any]]:
        req_path = f"{base_path}/batch?bs={self.micro_batch_size}&res={self.resolution}"
        connect_timeout = min(5.0, self.request_timeout_sec)
        jitter_rng = random.Random(self.seed + 31337)
        wait_start: float | None = None
        last_log_t = 0.0
        backoff_idx = 0
        prefix_buf = bytearray(_WIRE_PREFIX_STRUCT.size)
        header_buf = bytearray(4096)
        conn: http.client.HTTPConnection | None = None

        def _close_conn() -> None:
            nonlocal conn
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
                conn = None

        try:
            while not self._is_stopped(stop_event):
                reason: str | None = None
                try:
                    if conn is None or conn.sock is None:
                        _close_conn()
                        conn = http.client.HTTPConnection(host, port, timeout=connect_timeout)
                        conn.connect()
                        if conn.sock is not None:
                            conn.sock.settimeout(self.request_timeout_sec)
                            try:
                                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                            except OSError:
                                pass
                    conn.request("GET", req_path, headers={"Connection": "keep-alive"})
                    resp = conn.getresponse()
                    status = int(resp.status)
                    if status == 200:
                        decoded, header_buf = _decode_http_response_to_slab(
                            resp,
                            pin_memory=self.pin_memory,
                            prefix_buf=prefix_buf,
                            header_buf=header_buf,
                        )
                        if resp.will_close:
                            _close_conn()
                        if wait_start is not None:
                            logger.info(
                                "LAN server %s recovered after %.1fs; resuming training stream.",
                                self.lan_url,
                                self._clock_fn() - wait_start,
                            )
                        wait_start = None
                        backoff_idx = 0
                        yield decoded
                        continue

                    snippet = resp.read(256).decode("utf-8", errors="replace")[:200]
                    if not resp.isclosed():
                        # Drain small error body so connection can be reused or cleanly closed.
                        if resp.will_close:
                            _close_conn()
                        else:
                            resp.read()
                    if status == 503:
                        reason = "HTTP 503 (warming up)"
                    elif 400 <= status < 500 and status not in (408, 429):
                        raise RuntimeError(
                            f"LAN server {self.lan_url} rejected request with HTTP {status}: "
                            f"{snippet}"
                        )
                    else:
                        reason = f"HTTP {status}: {snippet}"
                except (
                    ConnectionRefusedError,
                    http.client.HTTPException,
                    ValueError,
                    OSError,
                ) as exc:
                    _close_conn()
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

                base_delay = self._lan_backoff_steps[
                    min(backoff_idx, len(self._lan_backoff_steps) - 1)
                ]
                delay = base_delay * jitter_rng.uniform(0.75, 1.25) if base_delay > 0.0 else 0.0
                backoff_idx += 1
                if not self._wait_interruptible(delay, stop_event):
                    return
        finally:
            _close_conn()

    def _iter_lan_batches_requests(self, stop_event: threading.Event) -> Iterator[dict[str, Any]]:
        session = requests.Session()
        url = f"{self.lan_url}/batch"
        params = {"bs": self.micro_batch_size, "res": self.resolution}
        req_timeout = (min(5.0, self.request_timeout_sec), self.request_timeout_sec)
        jitter_rng = random.Random(self.seed + 31337)
        wait_start: float | None = None
        last_log_t = 0.0
        backoff_idx = 0
        try:
            while not self._is_stopped(stop_event):
                reason: str | None = None
                resp: Any | None = None
                try:
                    resp = session.get(url, params=params, timeout=req_timeout)
                    status = int(resp.status_code)
                    if status == 200:
                        # Decode before resetting backoff/wait timers so corrupt 200 frames
                        # still trigger exponential backoff and timeout enforcement.
                        decoded = decode_fp8_batch_frame(resp.content, pin_memory=self.pin_memory)
                        if wait_start is not None:
                            logger.info(
                                "LAN server %s recovered after %.1fs; resuming training stream.",
                                self.lan_url,
                                self._clock_fn() - wait_start,
                            )
                        wait_start = None
                        backoff_idx = 0
                        yield decoded
                        continue
                    if status == 503:
                        reason = "HTTP 503 (warming up)"
                    elif 400 <= status < 500 and status not in (408, 429):
                        snippet = str(getattr(resp, "text", ""))[:200]
                        raise RuntimeError(
                            f"LAN server {self.lan_url} rejected request with HTTP {status}: "
                            f"{snippet}"
                        )
                    else:
                        snippet = str(getattr(resp, "text", ""))[:200]
                        reason = f"HTTP {status}: {snippet}"
                except (
                    ConnectionRefusedError,
                    requests.RequestException,
                    ValueError,
                    OSError,
                ) as exc:
                    if self._is_stopped(stop_event):
                        return
                    reason = f"{type(exc).__name__}: {exc}"
                finally:
                    if resp is not None:
                        close_fn = getattr(resp, "close", None)
                        if callable(close_fn):
                            try:
                                close_fn()
                            except Exception:
                                pass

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

                base_delay = self._lan_backoff_steps[
                    min(backoff_idx, len(self._lan_backoff_steps) - 1)
                ]
                delay = base_delay * jitter_rng.uniform(0.75, 1.25) if base_delay > 0.0 else 0.0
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
            while not self._is_stopped(stop_event):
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
                    if self._is_stopped(stop_event):
                        return
                    logger.warning("Failed listing shards (%s); retrying in 5s", exc)
                    if not self._wait_interruptible(5.0, stop_event):
                        return
                    continue

                if not shards:
                    logger.warning(
                        "No .tar shards found for source=%s; retrying in 5s", self.source
                    )
                    if not self._wait_interruptible(5.0, stop_event):
                        return
                    continue

                rng = random.Random(self.seed + epoch)
                rng.shuffle(shards)
                for shard_ref in shards:
                    if self._is_stopped(stop_event):
                        return
                    try:
                        if self.source == "local_tar":
                            with open(shard_ref, "rb") as fh:
                                for s in iter_tar_fp8_samples(fh):
                                    if self._is_stopped(stop_event) or not pool.put(
                                        s, stop_event=stop_event
                                    ):
                                        return
                        else:
                            assert uploader is not None
                            with uploader.open_remote_stream(shard_ref) as stream:
                                for s in iter_tar_fp8_samples(stream):
                                    if self._is_stopped(stop_event) or not pool.put(
                                        s, stop_event=stop_event
                                    ):
                                        return
                    except Exception as exc:
                        if self._is_stopped(stop_event):
                            return
                        logger.warning("Error reading shard %s: %s", shard_ref, exc)
                pool.mark_warmed_up()
                epoch += 1

        prod_thread = threading.Thread(target=_producer, daemon=True, name="fp8-pool-producer")
        prod_thread.start()
        pop_rng = random.Random(self.seed + 7919)
        try:
            while not self._is_stopped(stop_event):
                samples: list[CompactFP8Sample] | None = pool.pop_batch(
                    self.micro_batch_size, pop_rng
                )
                if samples is None:
                    if not self._wait_interruptible(0.05, stop_event):
                        return
                    continue
                frame = pack_fp8_batch_frame(samples)
                yield decode_fp8_batch_frame(frame, pin_memory=self.pin_memory)
        finally:
            stop_event.set()
            pool.close()
            _safe_join(prod_thread, timeout=3.0)

    def _iter_synthetic_batches(self, stop_event: threading.Event) -> Iterator[dict[str, Any]]:
        idx = 0
        while not self._is_stopped(stop_event):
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
        return _PrefetchBatchIterator(self)


class _PrefetchBatchIterator(Iterator[dict[str, Any]]):
    """Closeable, GC-safe prefetch iterator ensuring zero leaked threads or sockets."""

    def __init__(self, dataset: FP8BatchIterableDataset) -> None:
        self._dataset = dataset
        self._stop_event = threading.Event()
        self._buf: queue.Queue[dict[str, Any] | BaseException | None] = queue.Queue(
            maxsize=dataset.prefetch_batches
        )
        self._worker: threading.Thread | None = None
        self._closed = False
        self._state_lock = threading.Lock()
        self._cleanup_ref: Callable[[], None] | None = None
        self._finalizer: weakref.finalize | None = None

    def _ensure_started(self) -> None:
        with self._state_lock:
            if self._worker is not None or self._closed:
                return

            dataset = self._dataset
            stop_event = self._stop_event
            buf = self._buf

            def _prefetch_worker() -> None:
                gen: Iterator[dict[str, Any]] | None = None
                try:
                    if dataset.source == "lan":
                        gen = dataset._iter_lan_batches(stop_event)
                    elif dataset.source == "synthetic":
                        gen = dataset._iter_synthetic_batches(stop_event)
                    else:
                        gen = dataset._iter_pool_batches(stop_event)

                    for item in gen:
                        if dataset._is_stopped(stop_event):
                            stop_event.set()
                            break
                        placed = False
                        while not dataset._is_stopped(stop_event):
                            try:
                                buf.put(item, timeout=0.1)
                                placed = True
                                break
                            except queue.Full:
                                continue
                        if not placed:
                            stop_event.set()
                            break
                except BaseException as exc:
                    if not dataset._is_stopped(stop_event):
                        while not dataset._is_stopped(stop_event):
                            try:
                                buf.put(exc, timeout=0.1)
                                break
                            except queue.Full:
                                continue
                finally:
                    stop_event.set()
                    if gen is not None:
                        close_gen = getattr(gen, "close", None)
                        if callable(close_gen):
                            try:
                                close_gen()
                            except Exception:
                                pass
                    try:
                        buf.put_nowait(None)
                    except queue.Full:
                        pass

            worker = threading.Thread(target=_prefetch_worker, daemon=True, name="fp8-prefetch")
            self._worker = worker

            # Closure intentionally avoids capturing `self` so weakref.finalize runs on GC.
            cleanup_lock = threading.Lock()
            cleaned = [False]
            ds_ref = weakref.ref(dataset)

            def _cleanup() -> None:
                with cleanup_lock:
                    if cleaned[0]:
                        return
                    cleaned[0] = True
                stop_event.set()
                # Drain buffered items to wake a worker blocked on `buf.put` immediately.
                while True:
                    try:
                        buf.get_nowait()
                    except queue.Empty:
                        break
                _safe_join(worker, timeout=3.0)
                ds = ds_ref()
                if ds is not None:
                    with ds._active_lock:
                        ds._active_cleanups.discard(_cleanup)

            self._cleanup_ref = _cleanup
            with dataset._active_lock:
                dataset._active_cleanups.add(_cleanup)
            self._finalizer = weakref.finalize(self, _cleanup)
            worker.start()

    def __iter__(self) -> _PrefetchBatchIterator:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._closed or self._dataset._is_stopped(self._stop_event):
            self.close()
            raise StopIteration
        self._ensure_started()
        while True:
            try:
                item = self._buf.get(timeout=0.1)
            except queue.Empty:
                if self._closed or self._dataset._is_stopped(self._stop_event):
                    self.close()
                    raise StopIteration from None
                continue
            if item is None:
                self.close()
                raise StopIteration
            if isinstance(item, BaseException):
                self.close()
                raise item
            return item

    def close(self) -> None:
        """Stop the background prefetch thread and release queues/sessions immediately."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            finalizer = self._finalizer
            cleanup_ref = self._cleanup_ref
            self._finalizer = None
            self._cleanup_ref = None
        self._stop_event.set()
        if finalizer is not None:
            finalizer()
        elif cleanup_ref is not None:
            cleanup_ref()
