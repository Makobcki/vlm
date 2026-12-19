#!/usr/bin/env python3
"""Zero-disk LAN RAM-streaming shard server for U-DiT-0.4B (designed for Linux i3-12100 16GB RAM).

Streams FP8 `.tar` shards straight into a bounded RAM shuffle pool (~10 GB), groups samples by
`bucket_hw`, and serves dynamically padded FP8 micro-batches over HTTP/1.1 keep-alive with zero
PyTorch dependency and zero SSD writes.

Sources:
  - `rclone`: streams `rclone cat <remote>/<shards_subdir>/<name>.tar --bwlimit ...`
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
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from udit_train.wire import (  # noqa: E402
    BucketShufflePool,
    iter_tar_fp8_samples,
    pack_fp8_batch_frame,
)

logger = logging.getLogger(__name__)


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


class _RollingBandwidth:
    """Thread-safe rolling throughput estimator returning Mbit/s over the last window."""

    def __init__(self, window_sec: float = 15.0) -> None:
        self._window = max(1.0, float(window_sec))
        self._lock = threading.Lock()
        self._samples: collections.deque[tuple[float, int]] = collections.deque()

    def record(self, nbytes: int) -> None:
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            self._samples.append((now, int(nbytes)))
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()

    def mbps(self) -> float:
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()
            if not self._samples:
                return 0.0
            total_bytes = sum(n for _, n in self._samples)
            span = max(0.5, now - self._samples[0][0])
            return (total_bytes * 8.0) / (span * 1_000_000.0)


def _normalize_remote_dir(remote_root: str, subdir: str) -> str:
    root = remote_root.rstrip("/")
    if ":" not in root:
        root = f"{root}:"
    sub = subdir.strip("/")
    if not sub:
        return root
    return f"{root}{sub}" if root.endswith(":") else f"{root}/{sub}"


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
        bwlimit: str | None = "08:00,7.5M 01:00,11M",
        seed: int = 42,
    ) -> None:
        if source not in ("rclone", "gdrive_api", "local_dir"):
            raise ValueError(f"Unsupported source {source!r}; use rclone, gdrive_api, or local_dir")
        if resolution not in (512, 1024):
            raise ValueError(f"Unsupported resolution {resolution}; expected 512 or 1024")
        if source == "local_dir" and local_dir is None:
            raise ValueError("--local-dir is required when source='local_dir'")
        if source == "rclone" and shutil.which("rclone") is None:
            raise RuntimeError("`rclone` executable not found on PATH.")

        self.source = source
        self.remote = remote
        self.local_dir = Path(local_dir) if local_dir is not None else None
        self.pipeline_config = Path(pipeline_config)
        self.resolution = int(resolution)
        self.shards_subdir = "shards_1024" if self.resolution == 1024 else "shards_512"
        self.host = host
        self.port = int(port)
        self.bwlimit = bwlimit.strip() if bwlimit else None
        self.seed = int(seed)

        self.pool = BucketShufflePool(
            max_ram_gb=max_ram_gb,
            min_warmup_samples=min_warmup_samples,
        )
        self._bw = _RollingBandwidth(window_sec=15.0)
        self._rng_lock = threading.Lock()
        self._pop_rng = random.Random(self.seed + 100_003)

        self._stats_lock = threading.Lock()
        self._epoch = 0
        self._served_batches = 0
        self._shards_total = 0
        self._shards_read = 0
        self._last_error: str | None = None

        self._stop_event = threading.Event()
        self._producer_thread: threading.Thread | None = None
        self._http_server: http.server.ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._gdrive_uploader: Any | None = None
        self._active_proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen[bytes] | None = None

    @property
    def url(self) -> str:
        """Base HTTP URL of the running server."""
        host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{host}:{self.port}"

    def _get_gdrive_uploader(self) -> Any:
        if self._gdrive_uploader is None:
            from fp8_pipeline.config import load_config
            from fp8_pipeline.uploader import GDriveAPIUploader

            cfg = load_config(self.pipeline_config)
            cfg.env.rclone_remote = self.remote
            self._gdrive_uploader = GDriveAPIUploader(cfg)
        return self._gdrive_uploader

    def _list_shards(self) -> list[str]:
        if self.source == "local_dir":
            assert self.local_dir is not None
            candidate = self.local_dir / self.shards_subdir
            search_dir = candidate if candidate.is_dir() else self.local_dir
            return [str(p) for p in sorted(search_dir.glob("*.tar")) if p.is_file()]

        remote_dir = _normalize_remote_dir(self.remote, self.shards_subdir)
        if self.source == "rclone":
            cmd = ["rclone", "lsjson", "--files-only", remote_dir]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"rclone lsjson failed (rc={proc.returncode}) for {remote_dir}: "
                    f"{proc.stderr.strip()}"
                )
            entries = json.loads(proc.stdout or "[]")
            base = remote_dir.rstrip("/")
            out: list[str] = []
            for entry in entries:
                if not isinstance(entry, dict) or entry.get("IsDir"):
                    continue
                name = str(entry.get("Name") or entry.get("Path") or "")
                if name.endswith(".tar"):
                    out.append(f"{base}{name}" if base.endswith(":") else f"{base}/{name}")
            return sorted(out)

        uploader = self._get_gdrive_uploader()
        files = uploader.list_remote_files(remote_dir, suffix=".tar")
        return [str(f["remote_path"]) for f in files]

    @contextlib.contextmanager
    def _open_shard_stream(self, shard_ref: str) -> Any:
        if self.source == "local_dir":
            with open(shard_ref, "rb") as fh:
                yield fh
            return

        if self.source == "rclone":
            cmd = ["rclone", "cat", shard_ref]
            if self.bwlimit:
                cmd.extend(["--bwlimit", self.bwlimit])
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=1024 * 1024,
            )
            with self._active_proc_lock:
                self._active_proc = proc
            try:
                assert proc.stdout is not None
                yield proc.stdout
            finally:
                with self._active_proc_lock:
                    self._active_proc = None
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
                if proc.stdout is not None:
                    proc.stdout.close()
                stderr_txt = ""
                if proc.stderr is not None:
                    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace").strip()
                    proc.stderr.close()
                if proc.returncode not in (0, None, -15, -9) and not self._stop_event.is_set():
                    logger.warning(
                        "rclone cat exited with rc=%s for %s: %s",
                        proc.returncode,
                        shard_ref,
                        stderr_txt,
                    )
            return

        uploader = self._get_gdrive_uploader()
        with uploader.open_remote_stream(shard_ref) as stream:
            yield stream

    def _producer_loop(self) -> None:
        epoch = 0
        while not self._stop_event.is_set():
            with self._stats_lock:
                self._epoch = epoch
            try:
                shards = self._list_shards()
            except Exception as exc:
                with self._stats_lock:
                    self._last_error = str(exc)
                logger.warning("Failed to list shards (%s); retrying in 5s...", exc)
                self._stop_event.wait(5.0)
                continue

            if not shards:
                logger.warning(
                    "No .tar shards found for source=%s subdir=%s; retrying in 5s...",
                    self.source,
                    self.shards_subdir,
                )
                self._stop_event.wait(5.0)
                continue

            with self._stats_lock:
                self._shards_total = len(shards)

            rng = random.Random(self.seed + epoch)
            rng.shuffle(shards)
            logger.info(
                "Epoch %d: streaming %d shards from source=%s (%s)",
                epoch,
                len(shards),
                self.source,
                self.shards_subdir,
            )

            for shard_ref in shards:
                if self._stop_event.is_set():
                    break
                try:
                    with self._open_shard_stream(shard_ref) as raw_stream:
                        counting = _SpeedCountingReader(raw_stream, self._bw.record)
                        for sample in iter_tar_fp8_samples(counting):  # type: ignore[arg-type]
                            if not self.pool.put(sample, stop_event=self._stop_event):
                                return
                    with self._stats_lock:
                        self._shards_read += 1
                        self._last_error = None
                except Exception as exc:
                    if self._stop_event.is_set():
                        return
                    with self._stats_lock:
                        self._last_error = str(exc)
                    logger.warning("Error streaming shard %s: %s (continuing)", shard_ref, exc)
                    self._stop_event.wait(1.0)

            epoch += 1

    def health_payload(self) -> dict[str, Any]:
        """Build JSON telemetry dict returned by `GET /health`."""
        pool_stats = self.pool.stats()
        with self._stats_lock:
            pool_stats.update(
                {
                    "epoch": self._epoch,
                    "download_mbps": round(self._bw.mbps(), 3),
                    "served_batches": self._served_batches,
                    "resolution": self.resolution,
                    "source": self.source,
                    "shards_total": self._shards_total,
                    "shards_read": self._shards_read,
                    "last_error": self._last_error,
                }
            )
        return pool_stats

    def _build_http_server(self) -> http.server.ThreadingHTTPServer:
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("HTTP %s - " + format, self.address_string(), *args)

            def _send_bytes(
                self,
                status: int,
                body: bytes,
                content_type: str,
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _send_json(
                self,
                status: int,
                payload: dict[str, Any],
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                body = json.dumps(payload).encode("utf-8")
                self._send_bytes(status, body, "application/json", extra_headers=extra_headers)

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

                    frame = pack_fp8_batch_frame(samples)
                    with parent._stats_lock:
                        parent._served_batches += 1
                    self._send_bytes(200, frame, "application/octet-stream")
                    return

                self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})

        class _Server(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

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

        if background:
            self._http_thread = threading.Thread(
                target=self._http_server.serve_forever,
                kwargs={"poll_interval": 0.25},
                name="ram-server-http",
                daemon=True,
            )
            self._http_thread.start()
            logger.info(
                "RAMShardServer listening on %s (source=%s, res=%d, max_ram_gb=%.2f, warmup=%d)",
                self.url,
                self.source,
                self.resolution,
                self.pool.max_ram_gb,
                self.pool.min_warmup_samples,
            )
        else:
            logger.info(
                "RAMShardServer listening on %s (source=%s, res=%d, max_ram_gb=%.2f, warmup=%d)",
                self.url,
                self.source,
                self.resolution,
                self.pool.max_ram_gb,
                self.pool.min_warmup_samples,
            )
            try:
                self._http_server.serve_forever(poll_interval=0.25)
            except KeyboardInterrupt:
                logger.info("Shutting down RAMShardServer...")
            finally:
                self.stop()

    def stop(self) -> None:
        """Stop HTTP server, terminate active rclone stream, and join background threads."""
        self._stop_event.set()
        self.pool.close()
        with self._active_proc_lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
        if self._http_server is not None:
            try:
                self._http_server.shutdown()
            except Exception:
                pass
            self._http_server.server_close()
            self._http_server = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=3.0)
            self._http_thread = None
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
        "--bwlimit",
        default="08:00,7.5M 01:00,11M",
        help="rclone --bwlimit schedule string (pass '' to disable).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base deterministic shuffle seed.")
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
    )
    server.start(background=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
