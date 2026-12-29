#!/usr/bin/env python3
"""Zero-disk LAN RAM-streaming shard server for U-DiT-0.4B (designed for Linux i3-12100 16GB RAM).

Streams FP8 `.tar` shards straight into a bounded RAM shuffle pool (~10 GB), groups samples by
`bucket_hw`, and serves dynamically padded FP8 micro-batches over HTTP/1.1 keep-alive with zero
PyTorch dependency and zero SSD writes.

Sources:
  - `rclone`: streams `rclone cat --no-traverse <remote>/<shards_subdir>/<name>.tar --bwlimit ...`
  - `gdrive_api`: streams directly via existing `GDriveAPIUploader`
  - `local_dir`: streams `.tar` files from a local directory (e.g. attached HDD)
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import http.server
import io
import json
import logging
import math
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from udit_train.wire import (  # noqa: E402
    BucketShufflePool,
    iter_tar_fp8_samples,
    pack_fp8_batch_frame_parts,
)

logger = logging.getLogger(__name__)


BYTES_PER_MB = 1024.0 * 1024.0
_PACED_READ_CHUNK_BYTES = 65_536


class _SpeedCountingReader(io.RawIOBase):
    """Wraps a readable stream to count ingested bytes for rolling `download_mbps` telemetry."""

    def __init__(self, inner: Any, on_bytes: Any) -> None:
        self._inner = inner
        self._on_bytes = on_bytes

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        chunk = self._inner.read(size)
        if chunk:
            self._on_bytes(len(chunk))
        return chunk

    def readinto(self, b: Any) -> int:
        view = memoryview(b).cast("B")
        chunk = self._inner.read(len(view))
        if not chunk:
            return 0
        n = len(chunk)
        view[:n] = chunk
        self._on_bytes(n)
        return n


class _ServedRateEMA:
    """Thread-safe continuous-time EMA of client consumption speed in MiB/s."""

    def __init__(
        self,
        tau_sec: float = 30.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._tau = max(1.0, float(tau_sec))
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._start_t: float | None = None
        self._last_t: float | None = None
        self._decayed_bytes = 0.0

    def record(self, nbytes: int) -> None:
        """Record `nbytes` served to a training client."""
        if nbytes <= 0:
            return
        now = self._clock()
        with self._lock:
            if self._start_t is None or self._last_t is None:
                self._start_t = now
                self._last_t = now
                self._decayed_bytes = float(nbytes)
                return
            dt = max(0.0, now - self._last_t)
            self._decayed_bytes = self._decayed_bytes * math.exp(-dt / self._tau) + float(nbytes)
            self._last_t = now

    def mb_s(self) -> float:
        """Return smoothed client served throughput in MiB/s."""
        now = self._clock()
        with self._lock:
            if self._start_t is None or self._last_t is None:
                return 0.0
            dt = max(0.0, now - self._last_t)
            decayed = self._decayed_bytes * math.exp(-dt / self._tau)
            elapsed = max(1.0, now - self._start_t)
            denom = self._tau * (1.0 - math.exp(-elapsed / self._tau))
            if denom <= 0.0:
                return 0.0
            return (decayed / denom) / BYTES_PER_MB


class AdaptiveStreamPacer:
    """Token-bucket read pacer applying TCP backpressure based on RAM fill and served EMA.

    Target speed curve (`max_net_mbps > 0`, units MiB/s):
      - `fill < pace_low_fill` (default 0.65): `max_net_mbps`.
      - `pace_low_fill <= fill <= pace_mid_fill` (default 0.88): linear interpolation from
        `max_net_mbps` down to `clamp(served_mb_s * 1.1, 1.0, max_net_mbps)`.
      - `pace_mid_fill < fill < pace_high_fill` (default 0.95): linear ramp down to `0.5` MiB/s.
      - `fill >= pace_high_fill`: pauses reads until buffer drains below `pace_high_fill`.
    """

    def __init__(
        self,
        max_net_mbps: float = 9.5,
        pace_low_fill: float = 0.65,
        pace_high_fill: float = 0.95,
        pace_mid_fill: float | None = None,
        fill_fn: Callable[[], float] | None = None,
        served_mb_s_fn: Callable[[], float] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if not (0.0 <= pace_low_fill < pace_high_fill <= 1.0):
            raise ValueError(
                f"Expected 0 <= pace_low_fill < pace_high_fill <= 1, got "
                f"low={pace_low_fill}, high={pace_high_fill}"
            )
        self.max_net_mbps = max(0.0, float(max_net_mbps))
        self.pace_low_fill = float(pace_low_fill)
        self.pace_high_fill = float(pace_high_fill)
        if pace_mid_fill is not None:
            if not (self.pace_low_fill < pace_mid_fill < self.pace_high_fill):
                raise ValueError(
                    f"Expected pace_low_fill < pace_mid_fill < pace_high_fill, got "
                    f"low={self.pace_low_fill}, mid={pace_mid_fill}, high={self.pace_high_fill}"
                )
            self.pace_mid_fill = float(pace_mid_fill)
        elif self.pace_low_fill < 0.88 < self.pace_high_fill:
            self.pace_mid_fill = 0.88
        else:
            self.pace_mid_fill = self.pace_low_fill + (0.23 / 0.30) * (
                self.pace_high_fill - self.pace_low_fill
            )

        self._fill_fn = fill_fn or (lambda: 0.0)
        self._served_mb_s_fn = served_mb_s_fn or (lambda: 0.0)
        self._clock = clock_fn
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._tokens = 0.0
        self._last_refill = self._clock()

    def compute_target_mb_s(self, fill: float, served_mb_s: float) -> float:
        """Compute target download rate in MiB/s for the given `(fill, served_mb_s)` point."""
        if self.max_net_mbps <= 0.0:
            return 0.0
        f = max(0.0, float(fill))
        served = max(0.0, float(served_mb_s))
        mid_floor = min(1.0, self.max_net_mbps)
        mid_target = min(self.max_net_mbps, max(mid_floor, served * 1.1))
        high_floor = min(0.5, mid_target)

        if f < self.pace_low_fill:
            return self.max_net_mbps
        if f <= self.pace_mid_fill:
            frac = (f - self.pace_low_fill) / max(1e-9, self.pace_mid_fill - self.pace_low_fill)
            return self.max_net_mbps + frac * (mid_target - self.max_net_mbps)
        if f < self.pace_high_fill:
            frac = (f - self.pace_mid_fill) / max(1e-9, self.pace_high_fill - self.pace_mid_fill)
            return mid_target + frac * (high_floor - mid_target)
        return 0.0

    def current_target_mb_s(self) -> float:
        """Evaluate current target download rate from live RAM fill and client EMA callbacks."""
        return self.compute_target_mb_s(self._fill_fn(), self._served_mb_s_fn())

    def _wait(self, sec: float, stop_event: threading.Event | None) -> bool:
        if sec <= 0.0:
            return not (stop_event is not None and stop_event.is_set())
        if stop_event is not None and stop_event.is_set():
            return False
        if self._sleep_fn is not None:
            self._sleep_fn(sec)
            return not (stop_event is not None and stop_event.is_set())
        if stop_event is not None:
            return not stop_event.wait(sec)
        time.sleep(sec)
        return True

    def wait_for_capacity(self, stop_event: threading.Event | None = None) -> bool:
        """Block while pool occupancy is at or above `pace_high_fill`."""
        if self.max_net_mbps <= 0.0:
            return not (stop_event is not None and stop_event.is_set())
        while self._fill_fn() >= self.pace_high_fill:
            if stop_event is not None and stop_event.is_set():
                return False
            if not self._wait(0.1, stop_event):
                return False
        return True

    def acquire(self, nbytes: int, stop_event: threading.Event | None = None) -> bool:
        """Consume `nbytes` tokens, sleeping until the adaptive token bucket permits them."""
        if self.max_net_mbps <= 0.0 or nbytes <= 0:
            return not (stop_event is not None and stop_event.is_set())

        target_mb_s = self.current_target_mb_s()
        with self._lock:
            now = self._clock()
            if target_mb_s > 0.0:
                target_bps = target_mb_s * BYTES_PER_MB
                dt = max(0.0, now - self._last_refill)
                cap = max(131_072.0, 0.25 * target_bps)
                self._tokens = min(cap, self._tokens + dt * target_bps)
            self._last_refill = now
            self._tokens -= float(nbytes)

        while True:
            if stop_event is not None and stop_event.is_set():
                return False
            if not self.wait_for_capacity(stop_event):
                return False
            target_mb_s = self.current_target_mb_s()
            with self._lock:
                now = self._clock()
                if target_mb_s <= 0.0:
                    self._last_refill = now
                    need_sec = 0.1
                else:
                    target_bps = target_mb_s * BYTES_PER_MB
                    dt = max(0.0, now - self._last_refill)
                    cap = max(131_072.0, 0.25 * target_bps)
                    self._tokens = min(cap, self._tokens + dt * target_bps)
                    self._last_refill = now
                    if self._tokens >= 0.0:
                        return True
                    need_sec = min(0.25, (-self._tokens) / max(target_bps, 1.0))
            if not self._wait(need_sec, stop_event):
                return False

    def wrap_stream(
        self,
        inner: Any,
        on_bytes: Callable[[int], None],
        stop_event: threading.Event | None = None,
    ) -> io.RawIOBase:
        """Wrap a readable stream with adaptive chunk pacing and byte-rate accounting."""
        if self.max_net_mbps <= 0.0:
            return _SpeedCountingReader(inner, on_bytes)
        return _PacedCountingReader(inner, self, on_bytes, stop_event=stop_event)


class _PacedCountingReader(io.RawIOBase):
    """Readable wrapper that caps reads to 64 KiB and enforces `AdaptiveStreamPacer`."""

    def __init__(
        self,
        inner: Any,
        pacer: AdaptiveStreamPacer,
        on_bytes: Callable[[int], None],
        stop_event: threading.Event | None = None,
        chunk_limit: int = _PACED_READ_CHUNK_BYTES,
    ) -> None:
        self._inner = inner
        self._pacer = pacer
        self._on_bytes = on_bytes
        self._stop_event = stop_event
        self._chunk_limit = max(4096, int(chunk_limit))

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if not self._pacer.wait_for_capacity(self._stop_event):
            return b""
        req = self._chunk_limit if size is None or size < 0 else min(int(size), self._chunk_limit)
        if req <= 0:
            return b""
        chunk = self._inner.read(req)
        if not chunk:
            return b""
        n = len(chunk)
        self._on_bytes(n)
        if not self._pacer.acquire(n, self._stop_event):
            return b""
        return chunk

    def readinto(self, b: Any) -> int:
        view = memoryview(b).cast("B")
        if len(view) == 0:
            return 0
        chunk = self.read(len(view))
        if not chunk:
            return 0
        n = len(chunk)
        view[:n] = chunk
        return n


class _RollingBandwidth:
    """Thread-safe rolling throughput estimator returning Mbit/s over the last window."""

    def __init__(self, window_sec: float = 15.0) -> None:
        self._window = max(1.0, float(window_sec))
        self._lock = threading.Lock()
        self._samples: collections.deque[tuple[float, int]] = collections.deque()
        self._total_bytes = 0

    def record(self, nbytes: int) -> None:
        if nbytes <= 0:
            return
        n = int(nbytes)
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            self._samples.append((now, n))
            self._total_bytes += n
            while self._samples and self._samples[0][0] < cutoff:
                _, old_n = self._samples.popleft()
                self._total_bytes -= old_n
            if self._total_bytes < 0:
                self._total_bytes = 0

    def mbps(self) -> float:
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            while self._samples and self._samples[0][0] < cutoff:
                _, old_n = self._samples.popleft()
                self._total_bytes -= old_n
            if not self._samples or self._total_bytes <= 0:
                self._total_bytes = 0
                return 0.0
            span = max(0.5, now - self._samples[0][0])
            return (self._total_bytes * 8.0) / (span * 1_000_000.0)


def _drain_pipe_bounded(pipe: Any, out: bytearray, max_bytes: int = 65_536) -> None:
    """Drain a subprocess pipe into `out` (capped at `max_bytes`) to prevent pipe deadlocks."""
    try:
        while True:
            chunk = pipe.read(4096)
            if not chunk:
                break
            if len(out) < max_bytes:
                out.extend(chunk[: max_bytes - len(out)])
    except Exception:
        pass
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def _terminate_proc(proc: subprocess.Popen[Any], timeout_sec: float = 2.0) -> None:
    """Terminate a subprocess cleanly, escalating to SIGKILL if it does not exit in time."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            return
        try:
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            pass


def _normalize_remote_dir(remote_root: str, subdir: str) -> str:
    root = remote_root.rstrip("/")
    if ":" not in root:
        root = f"{root}:"
    sub = subdir.strip("/")
    if not sub:
        return root
    return f"{root}{sub}" if root.endswith(":") else f"{root}/{sub}"


def _shard_basename(shard_ref: str) -> str:
    """Return canonical filename portion of a local path or remote shard URI."""
    return str(shard_ref).rsplit("/", 1)[-1]


def _build_rclone_cat_cmd(shard_ref: str, bwlimit: str | None = None) -> list[str]:
    """Construct `rclone cat --no-traverse` command to stream a single shard without dir listing."""
    cmd = ["rclone", "cat", "--no-traverse", shard_ref]
    if bwlimit:
        cmd.extend(["--bwlimit", bwlimit])
    return cmd


def _send_buffers(sock: Any, bufs: list[bytes | memoryview]) -> None:
    """Send scatter-gather buffers directly on `sock` via `sendmsg` without concatenating."""
    if not hasattr(sock, "sendmsg"):
        for b in bufs:
            if b:
                sock.sendall(b)
        return
    idx = 0
    n_bufs = len(bufs)
    cur_mv: memoryview | None = None
    max_iov = 512  # stay comfortably below Linux IOV_MAX (1024)
    while idx < n_bufs:
        if cur_mv is None and len(bufs[idx]) == 0:
            idx += 1
            continue
        end_idx = min(n_bufs, idx + max_iov)
        if cur_mv is not None:
            chunk: list[bytes | memoryview] = [cur_mv]
            if idx + 1 < end_idx:
                chunk.extend(bufs[idx + 1 : end_idx])
        else:
            chunk = bufs[idx:end_idx]
        sent = sock.sendmsg(chunk)
        if sent <= 0:
            raise BrokenPipeError("Socket sendmsg returned 0 bytes")
        rem = sent
        while rem > 0 and idx < n_bufs:
            b = cur_mv if cur_mv is not None else bufs[idx]
            blen = len(b)
            if rem >= blen:
                rem -= blen
                idx += 1
                cur_mv = None
            else:
                mv = b if isinstance(b, memoryview) else memoryview(b)
                cur_mv = mv[rem:]
                rem = 0


class RAMShardServer:
    """HTTP/1.1 keep-alive LAN server backed by a streaming FP8 `BucketShufflePool`."""

    def __init__(
        self,
        source: str = "rclone",
        remote: str = "gdrive:udit_fp8_dataset",
        local_dir: str | Path | None = None,
        pipeline_config: str | Path = "config.yaml",
        resolution: int = 512,
        host: str = "0.0.0.0",
        port: int = 8080,
        max_ram_gb: float = 10.0,
        min_warmup_samples: int = 4000,
        bwlimit: str | None = None,
        seed: int | None = None,
        reuse_factor: int = 1,
        state_file: str | Path | None = None,
        refresh_shards_sec: float = 600.0,
        max_net_mbps: float = 9.5,
        pace_low_fill: float = 0.65,
        pace_high_fill: float = 0.95,
        max_connections: int = 64,
        client_timeout_sec: float = 60.0,
        rclone_list_timeout_sec: float = 60.0,
        max_shard_retries: int = 3,
    ) -> None:
        if source not in ("rclone", "gdrive_api", "local_dir"):
            raise ValueError(f"Unsupported source {source!r}; use rclone, gdrive_api, or local_dir")
        if resolution not in (512, 1024):
            raise ValueError(f"Unsupported resolution {resolution}; expected 512 or 1024")
        if source == "local_dir" and (local_dir is None or str(local_dir).strip() == ""):
            raise ValueError("--local-dir is required when source='local_dir'")
        if source == "rclone" and shutil.which("rclone") is None:
            raise RuntimeError("`rclone` executable not found on PATH.")
        if int(max_connections) < 1:
            raise ValueError(f"max_connections must be >= 1, got {max_connections}")
        if float(client_timeout_sec) <= 0.0:
            raise ValueError(f"client_timeout_sec must be positive, got {client_timeout_sec}")
        if float(rclone_list_timeout_sec) <= 0.0:
            raise ValueError(
                f"rclone_list_timeout_sec must be positive, got {rclone_list_timeout_sec}"
            )
        if int(max_shard_retries) < 1:
            raise ValueError(f"max_shard_retries must be >= 1, got {max_shard_retries}")

        self.source = source
        self.remote = remote
        self.local_dir = Path(local_dir) if local_dir is not None else None
        self.pipeline_config = Path(pipeline_config)
        self.resolution = int(resolution)
        self.shards_subdir = "shards_1024" if self.resolution == 1024 else "shards_512"
        self.host = host
        self.port = int(port)
        self.bwlimit = bwlimit.strip() if bwlimit else None
        self.seed = random.SystemRandom().randrange(0, 2**31) if seed is None else int(seed)
        self.state_file = (
            Path(state_file) if state_file is not None and str(state_file).strip() != "" else None
        )
        self.refresh_shards_sec = max(0.0, float(refresh_shards_sec))
        self.max_connections = int(max_connections)
        self.client_timeout_sec = float(client_timeout_sec)
        self.rclone_list_timeout_sec = float(rclone_list_timeout_sec)
        self.max_shard_retries = int(max_shard_retries)

        self.pool = BucketShufflePool(
            max_ram_gb=max_ram_gb,
            min_warmup_samples=min_warmup_samples,
            reuse_factor=reuse_factor,
        )
        self._bw = _RollingBandwidth(window_sec=15.0)
        self._served_rate = _ServedRateEMA(tau_sec=30.0)
        self._pacer = AdaptiveStreamPacer(
            max_net_mbps=max_net_mbps,
            pace_low_fill=pace_low_fill,
            pace_high_fill=pace_high_fill,
            fill_fn=self.pool.fill_ratio,
            served_mb_s_fn=self._served_rate.mb_s,
        )

        self._rng_lock = threading.Lock()
        self._pop_rng = random.Random(self.seed + 100_003)
        self._queue_rng = random.Random(self.seed)

        # Lock ordering invariant whenever multiple locks are held:
        #   _state_io_lock -> _queue_lock -> _stats_lock
        self._state_io_lock = threading.Lock()
        self._queue_lock = threading.Lock()
        self._shard_queue: list[str] = []
        self._shard_sizes: dict[str, int] = {}
        self._completed_shards: set[str] = set()
        self._failed_shard_counts: dict[str, int] = {}
        self._quarantined_shards: set[str] = set()
        self._in_flight_shard: str | None = None
        self._prefetched_shard: str | None = None
        self._prefetched_rclone: (
            tuple[str, subprocess.Popen[Any], bytearray, threading.Thread] | None
        ) = None

        self._stats_lock = threading.Lock()
        self._epoch = 0
        self._served_batches = 0
        self._shards_total = 0
        self._shards_read = 0
        self._last_error: str | None = None

        self._stop_event = threading.Event()
        self._producer_thread: threading.Thread | None = None
        self._refresh_thread: threading.Thread | None = None
        self._http_server: Any | None = None
        self._http_thread: threading.Thread | None = None
        self._gdrive_uploader: Any | None = None
        self._active_proc_lock = threading.Lock()
        self._active_procs: set[subprocess.Popen[Any]] = set()
        self._active_streams: set[Any] = set()

        self._load_state()

    @property
    def url(self) -> str:
        """Client-connectable loopback/host HTTP URL of the running server."""
        host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{host}:{self.port}"

    @property
    def bind_url(self) -> str:
        """Actual bound HTTP URL (preserves `0.0.0.0` when listening on all interfaces)."""
        return f"http://{self.host}:{self.port}"

    def _load_state(self) -> None:
        if self.state_file is None or not self.state_file.is_file():
            return
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(
                "Failed to read state file %s (%s); starting fresh.", self.state_file, exc
            )
            return
        if not isinstance(raw, dict):
            logger.warning("Invalid state file format in %s; starting fresh.", self.state_file)
            return
        try:
            saved_res = raw.get("res")
            if saved_res is not None:
                if isinstance(saved_res, bool) or int(saved_res) != self.resolution:
                    logger.warning(
                        "Ignoring state file %s (res=%s != configured res=%d); starting fresh.",
                        self.state_file,
                        saved_res,
                        self.resolution,
                    )
                    return
            raw_epoch = raw.get("epoch", 0)
            if isinstance(raw_epoch, bool):
                raise TypeError(f"Invalid boolean epoch: {raw_epoch!r}")
            epoch = max(0, int(raw_epoch))
            completed = raw.get("completed_shards")
            if completed is None:
                completed = []
            if not isinstance(completed, list):
                raise TypeError(
                    f"Expected list for completed_shards, got {type(completed).__name__}"
                )
            completed_set = {_shard_basename(str(name)) for name in completed if str(name).strip()}
        except (ValueError, TypeError) as exc:
            logger.warning(
                "Malformed fields in state file %s (%s); starting fresh.", self.state_file, exc
            )
            return

        with self._queue_lock:
            self._completed_shards = completed_set
            with self._stats_lock:
                self._epoch = epoch
        logger.info(
            "Loaded server state from %s (epoch=%d, completed_shards=%d, res=%d)",
            self.state_file,
            epoch,
            len(completed_set),
            self.resolution,
        )

    def _save_state(self) -> None:
        if self.state_file is None:
            return
        with self._state_io_lock:
            with self._queue_lock:
                completed = sorted(self._completed_shards)
                with self._stats_lock:
                    epoch = self._epoch
            payload = {
                "epoch": epoch,
                "completed_shards": completed,
                "res": self.resolution,
            }
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.state_file.with_suffix(self.state_file.suffix + ".tmp")
            try:
                data = json.dumps(payload, indent=2).encode("utf-8")
                with open(tmp_path, "wb") as fh:
                    fh.write(data)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, self.state_file)
            finally:
                tmp_path.unlink(missing_ok=True)

    def _get_gdrive_uploader(self) -> Any:
        if self._gdrive_uploader is None:
            from fp8_pipeline.config import load_config
            from fp8_pipeline.uploader import GDriveAPIUploader

            cfg = load_config(self.pipeline_config)
            cfg.env.rclone_remote = self.remote
            self._gdrive_uploader = GDriveAPIUploader(cfg)
        return self._gdrive_uploader

    def _run_rclone_lsjson(self, remote_dir: str) -> str:
        cmd = ["rclone", "lsjson", "--files-only", remote_dir]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        with self._active_proc_lock:
            self._active_procs.add(proc)

        stdout_chunks: list[bytes] = []
        stderr_buf = bytearray()

        def _drain_stdout() -> None:
            assert proc.stdout is not None
            try:
                while True:
                    chunk = proc.stdout.read(65_536)
                    if not chunk:
                        break
                    stdout_chunks.append(chunk)
            except Exception:
                pass
            finally:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

        t_out = threading.Thread(target=_drain_stdout, daemon=True, name="rclone-lsjson-out")
        t_err = threading.Thread(
            target=_drain_pipe_bounded,
            args=(proc.stderr, stderr_buf),
            daemon=True,
            name="rclone-lsjson-err",
        )
        t_out.start()
        t_err.start()

        deadline = time.monotonic() + self.rclone_list_timeout_sec
        timed_out = False
        stopped = False
        try:
            while proc.poll() is None:
                if self._stop_event.is_set():
                    stopped = True
                    _terminate_proc(proc, timeout_sec=2.0)
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    _terminate_proc(proc, timeout_sec=2.0)
                    break
                self._stop_event.wait(0.1)
        finally:
            with self._active_proc_lock:
                self._active_procs.discard(proc)
            if proc.poll() is None:
                _terminate_proc(proc, timeout_sec=2.0)
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)

        if stopped:
            raise RuntimeError(f"rclone lsjson aborted during server shutdown for {remote_dir}")
        if timed_out:
            raise TimeoutError(
                f"rclone lsjson timed out after {self.rclone_list_timeout_sec:.1f}s "
                f"for {remote_dir}"
            )
        stderr_txt = stderr_buf.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            raise RuntimeError(
                f"rclone lsjson failed (rc={proc.returncode}) for {remote_dir}: {stderr_txt}"
            )
        return b"".join(stdout_chunks).decode("utf-8", errors="replace")

    def _list_shards(self) -> list[str]:
        if self.source == "local_dir":
            assert self.local_dir is not None
            candidate = self.local_dir / self.shards_subdir
            search_dir = candidate if candidate.is_dir() else self.local_dir
            return [str(p) for p in sorted(search_dir.glob("*.tar")) if p.is_file()]

        remote_dir = _normalize_remote_dir(self.remote, self.shards_subdir)
        if self.source == "rclone":
            stdout_txt = self._run_rclone_lsjson(remote_dir)
            entries = json.loads(stdout_txt or "[]")
            if not isinstance(entries, list):
                raise RuntimeError(f"Unexpected rclone lsjson output type for {remote_dir}")
            base = remote_dir.rstrip("/")
            out: list[str] = []
            sizes: dict[str, int] = {}
            for entry in entries:
                if not isinstance(entry, dict) or entry.get("IsDir"):
                    continue
                name = str(entry.get("Name") or entry.get("Path") or "")
                if name.endswith(".tar"):
                    ref = f"{base}{name}" if base.endswith(":") else f"{base}/{name}"
                    out.append(ref)
                    raw_size = entry.get("Size")
                    if (
                        isinstance(raw_size, int)
                        and not isinstance(raw_size, bool)
                        and raw_size > 0
                    ):
                        sizes[_shard_basename(ref)] = raw_size
            if sizes:
                with self._queue_lock:
                    self._shard_sizes.update(sizes)
            return sorted(out)

        uploader = self._get_gdrive_uploader()
        files = uploader.list_remote_files(remote_dir, suffix=".tar")
        return [str(f["remote_path"]) for f in files]

    def _start_rclone_cat_proc(
        self, shard_ref: str
    ) -> tuple[subprocess.Popen[Any], bytearray, threading.Thread]:
        """Spawn `rclone cat --no-traverse` for `shard_ref` with bounded stderr draining."""
        cmd = _build_rclone_cat_cmd(shard_ref, bwlimit=self.bwlimit)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=1024 * 1024,
        )
        with self._active_proc_lock:
            self._active_procs.add(proc)
            stopped_early = self._stop_event.is_set()
        if stopped_early:
            with self._active_proc_lock:
                self._active_procs.discard(proc)
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            _terminate_proc(proc, timeout_sec=2.0)
            raise RuntimeError(f"Server stopping before reading {shard_ref}")
        stderr_buf = bytearray()
        stderr_thread = threading.Thread(
            target=_drain_pipe_bounded,
            args=(proc.stderr, stderr_buf),
            daemon=True,
            name="rclone-cat-stderr",
        )
        try:
            stderr_thread.start()
        except BaseException:
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            _terminate_proc(proc, timeout_sec=2.0)
            with self._active_proc_lock:
                self._active_procs.discard(proc)
            raise
        return proc, stderr_buf, stderr_thread

    def _cleanup_rclone_cat_proc(
        self,
        proc: subprocess.Popen[Any],
        stderr_thread: threading.Thread,
        *,
        terminate: bool = True,
    ) -> None:
        """Close stdout, wait or terminate `proc`, join `stderr_thread`, and unregister `proc`."""
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        try:
            if terminate:
                _terminate_proc(proc, timeout_sec=2.0)
            else:
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    _terminate_proc(proc, timeout_sec=2.0)
        finally:
            with self._active_proc_lock:
                self._active_procs.discard(proc)
        stderr_thread.join(timeout=2.0)

    def _discard_prefetched_rclone(self) -> None:
        """Terminate and clean up any unconsumed pre-spawned `rclone cat` process."""
        prefetched = self._prefetched_rclone
        self._prefetched_rclone = None
        with self._queue_lock:
            self._prefetched_shard = None
        if prefetched is None:
            return
        _, proc, _, stderr_thread = prefetched
        self._cleanup_rclone_cat_proc(proc, stderr_thread, terminate=True)

    def _maybe_prefetch_next_rclone(self) -> None:
        """Pre-spawn `rclone cat --no-traverse` for the next queued shard to hide startup RTT."""
        if (
            self.source != "rclone"
            or self._prefetched_rclone is not None
            or self._stop_event.is_set()
        ):
            return
        with self._queue_lock:
            if not self._shard_queue or self._prefetched_shard is not None:
                return
            next_ref = self._shard_queue.pop(0)
            self._prefetched_shard = next_ref
        try:
            proc, stderr_buf, stderr_thread = self._start_rclone_cat_proc(next_ref)
        except Exception as exc:
            with self._queue_lock:
                if self._prefetched_shard == next_ref:
                    self._prefetched_shard = None
                if not self._stop_event.is_set():
                    self._shard_queue.insert(0, next_ref)
            if not self._stop_event.is_set():
                logger.debug("Prefetch spawn skipped for %s (%s)", next_ref, exc)
            return
        self._prefetched_rclone = (next_ref, proc, stderr_buf, stderr_thread)

    @contextlib.contextmanager
    def _open_shard_stream(self, shard_ref: str) -> Any:
        if self.source == "local_dir":
            with open(shard_ref, "rb") as fh:
                yield fh
            return

        if self.source == "rclone":
            adopted = False
            if self._prefetched_rclone is not None and self._prefetched_rclone[0] == shard_ref:
                _, proc, stderr_buf, stderr_thread = self._prefetched_rclone
                self._prefetched_rclone = None
                with self._queue_lock:
                    if self._prefetched_shard == shard_ref:
                        self._prefetched_shard = None
                if self._stop_event.is_set():
                    self._cleanup_rclone_cat_proc(proc, stderr_thread, terminate=True)
                    raise RuntimeError(f"Server stopping before reading {shard_ref}")
                rc = proc.poll()
                if rc not in (None, 0):
                    self._cleanup_rclone_cat_proc(proc, stderr_thread, terminate=True)
                    stderr_txt = stderr_buf.decode("utf-8", errors="replace").strip()
                    logger.warning(
                        "Prefetched rclone cat exited early (rc=%s) for %s: %s; respawning.",
                        rc,
                        shard_ref,
                        stderr_txt,
                    )
                else:
                    adopted = True
            if not adopted:
                proc, stderr_buf, stderr_thread = self._start_rclone_cat_proc(shard_ref)
            body_raised = False
            try:
                assert proc.stdout is not None
                yield proc.stdout
            except BaseException:
                body_raised = True
                raise
            finally:
                self._cleanup_rclone_cat_proc(
                    proc,
                    stderr_thread,
                    terminate=body_raised or self._stop_event.is_set(),
                )
                stderr_txt = stderr_buf.decode("utf-8", errors="replace").strip()
                if (
                    not body_raised
                    and not self._stop_event.is_set()
                    and proc.returncode not in (0, None)
                ):
                    raise RuntimeError(
                        f"rclone cat exited with rc={proc.returncode} for {shard_ref}: {stderr_txt}"
                    )
            return

        uploader = self._get_gdrive_uploader()
        with uploader.open_remote_stream(shard_ref) as stream:
            with self._active_proc_lock:
                self._active_streams.add(stream)
                stopped_early = self._stop_event.is_set()
            if stopped_early:
                with self._active_proc_lock:
                    self._active_streams.discard(stream)
                raise RuntimeError(f"Server stopping before reading {shard_ref}")
            try:
                yield stream
            finally:
                with self._active_proc_lock:
                    self._active_streams.discard(stream)

    def refresh_shards_once(self) -> int:
        """Query the shard source and splice any newly arrived `.tar` files into the live queue.

        Returns the number of new shards inserted into the current epoch queue.
        """
        shards = self._list_shards()
        with self._queue_lock:
            existing_names = set(self._completed_shards)
            existing_names.update(self._quarantined_shards)
            existing_names.update(_shard_basename(s) for s in self._shard_queue)
            if self._in_flight_shard is not None:
                existing_names.add(_shard_basename(self._in_flight_shard))
            if self._prefetched_shard is not None:
                existing_names.add(_shard_basename(self._prefetched_shard))

            new_shards = [s for s in shards if _shard_basename(s) not in existing_names]
            was_nonempty = bool(
                self._shard_queue
                or self._completed_shards
                or self._quarantined_shards
                or self._in_flight_shard
                or self._prefetched_shard
            )
            if new_shards:
                self._queue_rng.shuffle(new_shards)
                for s in new_shards:
                    insert_pos = self._queue_rng.randint(0, len(self._shard_queue))
                    self._shard_queue.insert(insert_pos, s)
            total_known = len(shards)

            with self._stats_lock:
                self._shards_total = total_known
                self._last_error = None
                epoch = self._epoch

        if new_shards:
            if was_nonempty:
                logger.info(
                    "Live shard refresh: inserted %d new shard(s) into epoch %d queue "
                    "(total remote=%d).",
                    len(new_shards),
                    epoch,
                    total_known,
                )
            else:
                logger.info(
                    "Epoch %d: queued %d shard(s) from source=%s (%s)",
                    epoch,
                    len(new_shards),
                    self.source,
                    self.shards_subdir,
                )
        return len(new_shards)

    def _refresh_loop(self) -> None:
        while not self._stop_event.wait(self.refresh_shards_sec):
            if self._stop_event.is_set():
                return
            try:
                self.refresh_shards_once()
            except Exception as exc:
                if self._stop_event.is_set():
                    return
                with self._stats_lock:
                    self._last_error = str(exc)
                logger.warning("Live shard refresh failed (%s); will retry next cycle.", exc)

    def _producer_loop(self) -> None:
        # Initial population of current epoch queue from state-file + remote listing.
        while not self._stop_event.is_set():
            try:
                self.refresh_shards_once()
                break
            except Exception as exc:
                if self._stop_event.is_set():
                    return
                with self._stats_lock:
                    self._last_error = str(exc)
                logger.warning("Failed to list shards (%s); retrying in 5s...", exc)
                self._stop_event.wait(5.0)

        try:
            while not self._stop_event.is_set():
                with self._queue_lock:
                    if self._prefetched_rclone is not None:
                        shard_ref = self._prefetched_rclone[0]
                        self._in_flight_shard = shard_ref
                        self._prefetched_shard = None
                    elif self._shard_queue:
                        shard_ref = self._shard_queue.pop(0)
                        self._in_flight_shard = shard_ref
                    else:
                        shard_ref = None
                        self._in_flight_shard = None

                if shard_ref is None:
                    # Extra check before advancing epoch so newly uploaded shards enter right away.
                    try:
                        added = self.refresh_shards_once()
                    except Exception as exc:
                        if self._stop_event.is_set():
                            return
                        with self._stats_lock:
                            self._last_error = str(exc)
                        logger.warning(
                            "Failed to refresh shards at epoch end (%s); retrying in 5s...", exc
                        )
                        self._stop_event.wait(5.0)
                        continue
                    if added > 0:
                        continue

                    advanced_epoch: int | None = None
                    cleared_only_quarantine = False
                    with self._queue_lock:
                        # Re-check queue atomically in case `_refresh_thread` spliced a shard.
                        if self._shard_queue:
                            continue
                        had_completed = bool(self._completed_shards)
                        had_quarantined = bool(self._quarantined_shards)
                        if had_completed:
                            with self._stats_lock:
                                self._epoch += 1
                                advanced_epoch = self._epoch
                            self._completed_shards.clear()
                            self._quarantined_shards.clear()
                            self._failed_shard_counts.clear()
                        elif had_quarantined:
                            # All shards failed in this pass (e.g., transient outage): back off and
                            # retry without falsely advancing the epoch counter.
                            self._quarantined_shards.clear()
                            self._failed_shard_counts.clear()
                            cleared_only_quarantine = True

                    if advanced_epoch is not None:
                        self._save_state()
                        logger.info("Epoch advanced -> %d; refreshing shard list.", advanced_epoch)
                        try:
                            added = self.refresh_shards_once()
                        except Exception as exc:
                            if self._stop_event.is_set():
                                return
                            with self._stats_lock:
                                self._last_error = str(exc)
                            logger.warning(
                                "Failed to list shards for new epoch (%s); retrying in 5s...", exc
                            )
                            self._stop_event.wait(5.0)
                            continue
                        if added > 0:
                            continue
                        with self._queue_lock:
                            if self._shard_queue:
                                continue

                    if cleared_only_quarantine:
                        logger.warning(
                            "All shards failed in current pass for source=%s subdir=%s; "
                            "clearing quarantine and retrying in 5s...",
                            self.source,
                            self.shards_subdir,
                        )
                        self._stop_event.wait(5.0)
                        continue

                    logger.warning(
                        "No .tar shards found for source=%s subdir=%s; retrying in 5s...",
                        self.source,
                        self.shards_subdir,
                    )
                    self._stop_event.wait(5.0)
                    continue

                shard_name = _shard_basename(shard_ref)
                with self._queue_lock:
                    shard_size = self._shard_sizes.get(shard_name, 0)
                # Trigger prefetch ~64 MiB (~5-6s at 11 MiB/s) before EOF, or at 50% for small
                # shards, so rclone startup (~3.5s) overlaps without long idle pipe waits.
                prefetch_at = (
                    max(shard_size // 2, shard_size - 64 * 1024 * 1024)
                    if (self.source == "rclone" and shard_size > 0)
                    else 0
                )
                streamed_bytes = 0
                next_prefetch_check = prefetch_at
                prefetch_started = False

                def _on_stream_bytes(
                    nbytes: int,
                    _prefetch_at: int = prefetch_at,
                    _shard_size: int = shard_size,
                ) -> None:
                    nonlocal streamed_bytes, next_prefetch_check, prefetch_started
                    self._bw.record(nbytes)
                    streamed_bytes += nbytes
                    if (
                        not prefetch_started
                        and _prefetch_at > 0
                        and streamed_bytes >= next_prefetch_check
                        and self._prefetched_rclone is None
                    ):
                        fill = self.pool.fill_ratio()
                        remaining_bytes = max(0, _shard_size - streamed_bytes)
                        free_to_high = (
                            max(0.0, self._pacer.pace_high_fill - fill) * self.pool.max_ram_bytes
                        )
                        if fill < self._pacer.pace_mid_fill and remaining_bytes <= free_to_high:
                            prefetch_started = True
                            self._maybe_prefetch_next_rclone()
                        else:
                            next_prefetch_check = streamed_bytes + (4 * 1024 * 1024)

                stream_ok = False
                try:
                    with self._open_shard_stream(shard_ref) as raw_stream:
                        if self.source == "local_dir":
                            reader: io.RawIOBase = _SpeedCountingReader(raw_stream, self._bw.record)
                        else:
                            reader = self._pacer.wrap_stream(
                                raw_stream, _on_stream_bytes, stop_event=self._stop_event
                            )
                        for sample in iter_tar_fp8_samples(reader):  # type: ignore[arg-type]
                            if not self.pool.put(sample, stop_event=self._stop_event):
                                return
                    stream_ok = not self._stop_event.is_set()
                except Exception as exc:
                    if self._stop_event.is_set():
                        return
                    with self._stats_lock:
                        self._last_error = str(exc)
                    logger.warning("Error streaming shard %s: %s (continuing)", shard_ref, exc)
                    self._stop_event.wait(1.0)
                finally:
                    if (
                        self._prefetched_rclone is not None
                        and self._prefetched_rclone[0] == shard_ref
                    ):
                        self._discard_prefetched_rclone()
                    quarantined_now = False
                    fail_count = 0
                    with self._queue_lock:
                        if self._in_flight_shard == shard_ref:
                            self._in_flight_shard = None
                        if stream_ok:
                            self._completed_shards.add(shard_name)
                            self._failed_shard_counts.pop(shard_name, None)
                        elif not self._stop_event.is_set():
                            fail_count = self._failed_shard_counts.get(shard_name, 0) + 1
                            self._failed_shard_counts[shard_name] = fail_count
                            if fail_count >= self.max_shard_retries:
                                self._quarantined_shards.add(shard_name)
                                quarantined_now = True
                    if quarantined_now:
                        logger.error(
                            "Quarantining shard %s for remainder of current epoch after %d "
                            "consecutive failures.",
                            shard_name,
                            fail_count,
                        )

                if stream_ok:
                    with self._stats_lock:
                        self._shards_read += 1
                        self._last_error = None
                    self._save_state()
        finally:
            self._discard_prefetched_rclone()

    def health_payload(self) -> dict[str, Any]:
        """Build JSON telemetry dict returned by `GET /health`."""
        pool_stats = self.pool.stats()
        target_mb_s = round(self._pacer.current_target_mb_s(), 3)
        served_mb_s = round(self._served_rate.mb_s(), 3)
        download_mbps = round(self._bw.mbps(), 3)
        with self._queue_lock:
            completed_in_epoch = len(self._completed_shards)
            quarantined_in_epoch = len(self._quarantined_shards)
            queued_remaining = len(self._shard_queue) + (
                1 if self._prefetched_shard is not None else 0
            )
            with self._stats_lock:
                pool_stats.update(
                    {
                        "epoch": self._epoch,
                        "download_mbps": download_mbps,
                        "served_batches": self._served_batches,
                        "resolution": self.resolution,
                        "source": self.source,
                        "shards_total": self._shards_total,
                        "shards_read": self._shards_read,
                        "completed_shards_in_epoch": completed_in_epoch,
                        "quarantined_shards_in_epoch": quarantined_in_epoch,
                        "queued_shards_remaining": queued_remaining,
                        "target_download_mb_s": target_mb_s,
                        "served_mb_s": served_mb_s,
                        "last_error": self._last_error,
                    }
                )
        return pool_stats

    def _build_http_server(self) -> http.server.ThreadingHTTPServer:
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = parent.client_timeout_sec
            disable_nagle_algorithm = True

            def log_message(self, format: str, *args: Any) -> None:
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("HTTP %s - " + format, self.address_string(), *args)

            def _send_batch_parts(self, total_len: int, parts: list[bytes | memoryview]) -> bool:
                """Write HTTP/1.1 200 header + scatter-gather FP8 frame directly to socket."""
                conn_hdr = "close" if self.close_connection else "keep-alive"
                hdr = (
                    f"HTTP/1.1 200 OK\r\n"
                    f"Content-Type: application/octet-stream\r\n"
                    f"Content-Length: {total_len}\r\n"
                    f"Connection: {conn_hdr}\r\n\r\n"
                ).encode("ascii")
                try:
                    _send_buffers(self.connection, [hdr, *parts])
                    return True
                except (
                    BrokenPipeError,
                    ConnectionResetError,
                    ConnectionAbortedError,
                    TimeoutError,
                    OSError,
                ) as exc:
                    self.close_connection = True
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "Client %s disconnected during response: %s",
                            self.address_string(),
                            exc,
                        )
                    return False

            def _send_bytes(
                self,
                status: int,
                body: bytes,
                content_type: str,
                extra_headers: dict[str, str] | None = None,
            ) -> bool:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(body)))
                    if extra_headers:
                        for k, v in extra_headers.items():
                            self.send_header(k, v)
                    self.end_headers()
                    if body:
                        self.wfile.write(body)
                    return True
                except (
                    BrokenPipeError,
                    ConnectionResetError,
                    ConnectionAbortedError,
                    TimeoutError,
                    OSError,
                ) as exc:
                    self.close_connection = True
                    logger.debug(
                        "Client %s disconnected during response: %s", self.address_string(), exc
                    )
                    return False

            def _send_json(
                self,
                status: int,
                payload: dict[str, Any],
                extra_headers: dict[str, str] | None = None,
            ) -> bool:
                body = json.dumps(payload).encode("utf-8")
                return self._send_bytes(
                    status, body, "application/json", extra_headers=extra_headers
                )

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/health":
                    self._send_json(200, parent.health_payload())
                    return

                if parsed.path == "/batch":
                    qs = urllib.parse.parse_qs(parsed.query)
                    try:
                        bs = int(qs.get("bs", ["1"])[0])
                    except ValueError:
                        self._send_json(400, {"error": "Invalid bs parameter"})
                        return
                    if bs < 1 or bs > 256:
                        self._send_json(400, {"error": "bs must be in [1, 256]"})
                        return

                    res_raw = qs.get("res", [str(parent.resolution)])[0]
                    try:
                        req_res = int(res_raw)
                    except ValueError:
                        self._send_json(400, {"error": "Invalid res parameter"})
                        return
                    if req_res != parent.resolution:
                        self._send_json(
                            400,
                            {
                                "error": (
                                    f"Server configured for res={parent.resolution}, "
                                    f"got res={req_res}"
                                )
                            },
                        )
                        return

                    with parent._rng_lock:
                        samples = parent.pool.pop_batch(bs, parent._pop_rng)
                    if samples is None:
                        self._send_json(
                            503,
                            {"status": "warming_up", "health": parent.health_payload()},
                            extra_headers={"Retry-After": "1"},
                        )
                        return

                    try:
                        frame_len, frame_parts = pack_fp8_batch_frame_parts(samples)
                    except Exception as exc:
                        logger.exception("Failed packing FP8 batch frame: %s", exc)
                        self._send_json(500, {"error": f"Failed packing batch: {exc}"})
                        return

                    if self._send_batch_parts(frame_len, frame_parts):
                        parent._served_rate.record(frame_len)
                        with parent._stats_lock:
                            parent._served_batches += 1
                    return

                self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})

        class _Server(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True
            request_queue_size = 64

            def __init__(self, server_address: tuple[str, int], handler_cls: type[Any]) -> None:
                self._conn_sem = threading.BoundedSemaphore(parent.max_connections)
                self._conn_lock = threading.Lock()
                self._active_sockets: set[socket.socket] = set()
                self._active_threads: set[threading.Thread] = set()
                self._closing = False
                super().__init__(server_address, handler_cls)

            def process_request(self, request: Any, client_address: Any) -> None:
                if not self._conn_sem.acquire(blocking=False):
                    try:
                        request.settimeout(1.0)
                        request.sendall(
                            b"HTTP/1.1 503 Service Unavailable\r\n"
                            b"Connection: close\r\n"
                            b"Retry-After: 1\r\n"
                            b"Content-Length: 0\r\n\r\n"
                        )
                    except OSError:
                        pass
                    self.shutdown_request(request)
                    return

                def _worker() -> None:
                    cur = threading.current_thread()
                    try:
                        self.process_request_thread(request, client_address)
                    finally:
                        with self._conn_lock:
                            self._active_sockets.discard(request)
                            self._active_threads.discard(cur)
                        self._conn_sem.release()

                t = threading.Thread(target=_worker, daemon=True, name="ram-server-conn")
                with self._conn_lock:
                    if self._closing:
                        self._conn_sem.release()
                        self.shutdown_request(request)
                        return
                    self._active_sockets.add(request)
                    self._active_threads.add(t)
                try:
                    t.start()
                except BaseException:
                    with self._conn_lock:
                        self._active_sockets.discard(request)
                        self._active_threads.discard(t)
                    self.shutdown_request(request)
                    self._conn_sem.release()
                    raise

            def handle_error(self, request: Any, client_address: Any) -> None:
                _, exc, _ = sys.exc_info()
                if isinstance(
                    exc,
                    (
                        BrokenPipeError,
                        ConnectionResetError,
                        ConnectionAbortedError,
                        TimeoutError,
                        OSError,
                    ),
                ):
                    logger.debug("HTTP connection error from %s: %s", client_address, exc)
                    return
                super().handle_error(request, client_address)

            def close_active_connections(self, join_timeout: float = 2.0) -> None:
                with self._conn_lock:
                    self._closing = True
                    sockets = list(self._active_sockets)
                    threads = list(self._active_threads)
                for sock in sockets:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        sock.close()
                    except OSError:
                        pass
                deadline = time.monotonic() + join_timeout
                for t in threads:
                    remaining = max(0.0, deadline - time.monotonic())
                    if remaining <= 0.0:
                        break
                    t.join(timeout=remaining)

        return _Server((self.host, self.port), _Handler)

    def start(self, background: bool = True) -> None:
        """Start the streaming producer thread and HTTP/1.1 LAN server."""
        self._stop_event.clear()
        self._http_server = self._build_http_server()
        self.port = int(self._http_server.server_address[1])

        self._producer_thread = threading.Thread(
            target=self._producer_loop,
            name="ram-server-producer",
            daemon=True,
        )
        self._producer_thread.start()

        if self.refresh_shards_sec > 0.0:
            self._refresh_thread = threading.Thread(
                target=self._refresh_loop,
                name="ram-server-refresh",
                daemon=True,
            )
            self._refresh_thread.start()

        if background:
            self._http_thread = threading.Thread(
                target=self._http_server.serve_forever,
                kwargs={"poll_interval": 0.25},
                name="ram-server-http",
                daemon=True,
            )
            self._http_thread.start()
            logger.info(
                "RAMShardServer listening on %s (source=%s, res=%d, max_ram_gb=%.2f, "
                "warmup=%d, reuse_factor=%d, max_net_mbps=%.2f, refresh_sec=%.0f, seed=%d)",
                self.bind_url,
                self.source,
                self.resolution,
                self.pool.max_ram_gb,
                self.pool.min_warmup_samples,
                self.pool.reuse_factor,
                self._pacer.max_net_mbps,
                self.refresh_shards_sec,
                self.seed,
            )
        else:
            logger.info(
                "RAMShardServer listening on %s (source=%s, res=%d, max_ram_gb=%.2f, "
                "warmup=%d, reuse_factor=%d, max_net_mbps=%.2f, refresh_sec=%.0f, seed=%d)",
                self.bind_url,
                self.source,
                self.resolution,
                self.pool.max_ram_gb,
                self.pool.min_warmup_samples,
                self.pool.reuse_factor,
                self._pacer.max_net_mbps,
                self.refresh_shards_sec,
                self.seed,
            )
            in_main = threading.current_thread() is threading.main_thread()
            prev_sigterm = None
            sigterm_received = False
            watchdog_done = threading.Event()
            watchdog_thread: threading.Thread | None = None
            if in_main:
                http_srv = self._http_server

                def _sigterm_watchdog() -> None:
                    while not watchdog_done.is_set():
                        if self._stop_event.wait(timeout=0.25):
                            if not watchdog_done.is_set():
                                http_srv.shutdown()
                            return

                watchdog_thread = threading.Thread(
                    target=_sigterm_watchdog, daemon=True, name="ram-server-sigterm"
                )
                watchdog_thread.start()

                def _on_sigterm(_signum: int, _frame: Any) -> None:
                    nonlocal sigterm_received
                    # Async-signal-safe: only set flag/event (no logging or thread creation).
                    sigterm_received = True
                    self._stop_event.set()

                prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
            try:
                self._http_server.serve_forever(poll_interval=0.25)
                if sigterm_received:
                    logger.info("SIGTERM received; shutting down RAMShardServer...")
            except KeyboardInterrupt:
                logger.info("Shutting down RAMShardServer...")
            finally:
                watchdog_done.set()
                if in_main and prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                self.stop()
                if watchdog_thread is not None:
                    watchdog_thread.join(timeout=2.0)

    def stop(self) -> None:
        """Stop HTTP server, terminate active rclone streams, and join background threads."""
        self._stop_event.set()
        self.pool.close()
        with self._active_proc_lock:
            procs = list(self._active_procs)
            streams = list(self._active_streams)
        for proc in procs:
            _terminate_proc(proc, timeout_sec=2.0)
        for stream in streams:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if self._http_server is not None:
            try:
                self._http_server.shutdown()
            except Exception:
                pass
            close_active = getattr(self._http_server, "close_active_connections", None)
            if callable(close_active):
                close_active()
            self._http_server.server_close()
            self._http_server = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=3.0)
            self._http_thread = None
        if self._refresh_thread is not None:
            self._refresh_thread.join(timeout=3.0)
            self._refresh_thread = None
        if self._producer_thread is not None:
            self._producer_thread.join(timeout=5.0)
            self._producer_thread = None


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `scripts/ram_server.py`."""
    parser = argparse.ArgumentParser(
        description="Zero-disk LAN RAM-streaming FP8 shard server for U-DiT-0.4B"
    )
    parser.add_argument(
        "--source",
        choices=("rclone", "gdrive_api", "local_dir"),
        default="rclone",
        help="Shard streaming source backend.",
    )
    parser.add_argument(
        "--remote",
        default="gdrive:udit_fp8_dataset",
        help="Remote root for rclone or gdrive_api (contains shards_512/ & shards_1024/).",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Local directory containing .tar shards (for --source local_dir).",
    )
    parser.add_argument(
        "--pipeline-config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to pipeline config.yaml (used when --source gdrive_api).",
    )
    parser.add_argument("--res", type=int, choices=(512, 1024), default=512, help="Shard tier.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address.")
    parser.add_argument("--port", type=int, default=8080, help="Bind port.")
    parser.add_argument(
        "--max-ram-gb",
        type=float,
        default=10.0,
        help="Hard ceiling for resident RAM shuffle pool in GiB.",
    )
    parser.add_argument(
        "--min-warmup-samples",
        type=int,
        default=4000,
        help="Minimum buffered samples before serving /batch (200 OK).",
    )
    parser.add_argument(
        "--reuse-factor",
        type=int,
        default=1,
        help="Number of times each buffered FP8 sample is served before eviction.",
    )
    parser.add_argument(
        "--state-file",
        default="ram_server_state.json",
        help="JSON state file for resumable epochs (pass '' to disable).",
    )
    parser.add_argument(
        "--refresh-shards-sec",
        type=float,
        default=600.0,
        help="Interval in seconds for live remote shard polling (0 disables).",
    )
    parser.add_argument(
        "--max-net-mbps",
        type=float,
        default=9.5,
        help="Adaptive pacer ceiling in MiB/s (~80%% of 100 Mbit/s; 0 disables).",
    )
    parser.add_argument(
        "--pace-low-fill",
        type=float,
        default=0.65,
        help="RAM fill threshold below which adaptive pacer runs at full --max-net-mbps.",
    )
    parser.add_argument(
        "--pace-high-fill",
        type=float,
        default=0.95,
        help="RAM fill threshold above which adaptive pacer pauses downloads.",
    )
    parser.add_argument(
        "--bwlimit",
        default="",
        help="Optional explicit rclone --bwlimit string (omitted unless set).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic shuffle seed (default: OS entropy per start).",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser


def main() -> int:
    """CLI entrypoint for `scripts/ram_server.py`."""
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    server = RAMShardServer(
        source=args.source,
        remote=args.remote,
        local_dir=args.local_dir,
        pipeline_config=args.pipeline_config,
        resolution=args.res,
        host=args.host,
        port=args.port,
        max_ram_gb=args.max_ram_gb,
        min_warmup_samples=args.min_warmup_samples,
        bwlimit=args.bwlimit or None,
        seed=args.seed,
        reuse_factor=args.reuse_factor,
        state_file=args.state_file or None,
        refresh_shards_sec=args.refresh_shards_sec,
        max_net_mbps=args.max_net_mbps,
        pace_low_fill=args.pace_low_fill,
        pace_high_fill=args.pace_high_fill,
    )
    server.start(background=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
