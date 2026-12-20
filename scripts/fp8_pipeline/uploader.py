"""Zero-Disk cloud uploader backends: `rclone rcat` and pure-Python Google Drive API v3."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from .config import PipelineConfig
from .state import PipelineStateDB

logger = logging.getLogger(__name__)

GDRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
GDRIVE_UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3"
GDRIVE_SCOPES: tuple[str, ...] = ("https://www.googleapis.com/auth/drive",)
GDRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
RESUMABLE_GRANULARITY = 256 * 1024
DEFAULT_GDRIVE_CHUNK_SIZE = 16 * 1024 * 1024  # 16 MiB (multiple of 256 KiB)
_STREAM_IO_CHUNK_SIZE = 1024 * 1024
_RETRYABLE_STATUS_CODES = frozenset({401, 429, 500, 502, 503, 504})
_RETRYABLE_STATUS_CODES_WITH_403 = frozenset({401, 403, 429, 500, 502, 503, 504})
_SESSION_EXPIRED_STATUS_CODES = frozenset({404, 410})


class DailyUploadLimitReachedError(RuntimeError):
    """Raised when uploading the next shard would exceed the 700 GB/day Google Drive guard."""


class _HttpStatusError(RuntimeError):
    """Internal HTTP error preserving status code and optional Retry-After header."""

    def __init__(
        self,
        status_code: int,
        message: str,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


def normalize_rclone_target(remote_root: str, subpath: str = "") -> str:
    """Join an rclone remote root (e.g. 'gdrive:udit_fp8_dataset') with a relative subpath."""
    root = remote_root.rstrip("/")
    if ":" not in root:
        root = f"{root}:"
    sub = subpath.strip("/")
    if not sub:
        return root
    if root.endswith(":"):
        return f"{root}{sub}"
    return f"{root}/{sub}"


def extract_remote_relpath(remote_path: str) -> str:
    """Strip an optional rclone `<remote>:` prefix and surrounding slashes."""
    text = str(remote_path).strip()
    if ":" in text:
        _, text = text.split(":", 1)
    return text.strip("/")


def _escape_drive_query_value(value: str) -> str:
    """Escape backslashes and single quotes for Google Drive API v3 `q` literals."""
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _parse_range_end(range_header: str | None) -> int:
    """Parse HTTP `Range: bytes=0-<end>` header and return the next byte offset (`end + 1`)."""
    if not range_header:
        return 0
    text = range_header.strip()
    if "=" in text:
        _, text = text.split("=", 1)
    if "-" not in text:
        return 0
    _, end_str = text.split("-", 1)
    end_str = end_str.strip()
    if not end_str:
        return 0
    return int(end_str) + 1


def _parse_retry_after(headers: Any) -> float | None:
    """Extract numeric `Retry-After` seconds from HTTP headers, if present."""
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        val = float(raw)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def _pick_latest_file(files: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the newest Drive file entry by `modifiedTime` when duplicate names exist."""
    return max(files, key=lambda entry: str(entry.get("modifiedTime") or ""))


def _is_rate_limit_403(status_code: int, body: str) -> bool:
    """Return True if a 403 response looks like a Google Drive rate/quota throttling error."""
    if status_code != 403:
        return False
    lowered = body.lower()
    return (
        "ratelimitexceeded" in lowered
        or "userratelimitexceeded" in lowered
        or "rate limit" in lowered
        or "quota" in lowered
    )


def _response_text_snippet(resp: Any, limit: int = 500) -> str:
    """Safely extract a short error snippet from a requests-like response object."""
    try:
        text = getattr(resp, "text", "") or ""
    except Exception:
        text = ""
    text = str(text).strip()
    if len(text) > limit:
        return text[:limit] + "..."
    return text


def _compute_file_md5_and_size(local_path: Path) -> tuple[str, int]:
    """Stream-compute `(md5_hex, size_bytes)` for a local file without loading it into RAM."""
    md5 = hashlib.md5()
    total = 0
    with local_path.open("rb") as fh:
        while True:
            chunk = fh.read(_STREAM_IO_CHUNK_SIZE)
            if not chunk:
                break
            md5.update(chunk)
            total += len(chunk)
    return md5.hexdigest(), total


def _default_credentials_factory(scopes: list[str]) -> Any:
    """Acquire Application Default Credentials (Colab `auth.authenticate_user()` or ADC JSON)."""
    import google.auth

    creds, _ = google.auth.default(scopes=scopes)
    return creds


def build_rclone_rcat_cmd(
    dst_remote: str,
    size_bytes: int,
    cfg: PipelineConfig,
    dry_run: bool = False,
) -> list[str]:
    """Construct exact `rclone rcat` command with `--size` and retry flags."""
    cmd = [
        "rclone",
        "rcat",
        dst_remote,
        "--size",
        str(int(size_bytes)),
        "--retries",
        str(cfg.rclone.retries),
        "--low-level-retries",
        str(cfg.rclone.low_level_retries),
    ]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def build_rclone_lsjson_cmd(remote_path: str, with_hash: bool = True) -> list[str]:
    """Construct `rclone lsjson --files-only [--hash]` command for remote integrity checks."""
    cmd = ["rclone", "lsjson", "--files-only"]
    if with_hash:
        cmd.append("--hash")
    cmd.append(remote_path)
    return cmd


def build_rclone_copyto_cmd(
    src: str,
    dst: str,
    cfg: PipelineConfig,
    checksum: bool = True,
    dry_run: bool = False,
) -> list[str]:
    """Construct `rclone copyto` command with optional `--checksum` and retry flags."""
    cmd = ["rclone", "copyto", src, dst]
    if checksum:
        cmd.append("--checksum")
    cmd.extend(
        [
            "--retries",
            str(cfg.rclone.retries),
            "--low-level-retries",
            str(cfg.rclone.low_level_retries),
        ]
    )
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def build_rclone_moveto_cmd(
    src: str,
    dst: str,
    cfg: PipelineConfig,
    dry_run: bool = False,
) -> list[str]:
    """Construct `rclone moveto` command for server-side atomic state rotation."""
    cmd = [
        "rclone",
        "moveto",
        src,
        dst,
        "--retries",
        str(cfg.rclone.retries),
        "--low-level-retries",
        str(cfg.rclone.low_level_retries),
    ]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def build_rclone_cat_cmd(remote_path: str) -> list[str]:
    """Construct `rclone cat` command to stream a remote file to stdout."""
    return ["rclone", "cat", remote_path]


def build_rclone_deletefile_cmd(remote_path: str, dry_run: bool = False) -> list[str]:
    """Construct `rclone deletefile` command to remove a single remote file."""
    cmd = ["rclone", "deletefile", remote_path]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


class _BaseUploader:
    """Shared path resolution, quota checks, state restore, and upload helpers."""

    cfg: PipelineConfig
    dry_run: bool
    local_only: bool

    def remote_path(self, subpath: str = "") -> str:
        """Join the configured remote root with a relative subpath."""
        raise NotImplementedError

    def remote_shard_path(self, shard_name: str, resolution_tier: int) -> str:
        """Return full remote path `<remote_root>/shards_{512|1024}/<shard_name>`."""
        subdir = (
            self.cfg.rclone.shards_1024_subdir
            if resolution_tier == 1024
            else self.cfg.rclone.shards_512_subdir
        )
        return self.remote_path(f"{subdir}/{shard_name}")

    def remote_metadata_part_path(self, part_name: str) -> str:
        """Return full remote path `<remote_root>/metadata/<part_name>`."""
        return self.remote_path(f"{self.cfg.rclone.metadata_subdir}/{part_name}")

    def remote_state_path(self, filename: str) -> str:
        """Return full remote path `<remote_root>/state/<filename>`."""
        return self.remote_path(f"{self.cfg.state_sync.remote_state_subdir}/{filename}")

    def remote_pca_path(self) -> str:
        """Return full remote path `<remote_root>/<pca.remote_subpath>`."""
        subpath = str(self.cfg.raw.get("pca", {}).get("remote_subpath", "dino_pca.pt"))
        return self.remote_path(subpath)

    def remote_exists(self, remote_path: str) -> bool:
        raise NotImplementedError

    def upload_bytes(
        self,
        data: bytes | io.BytesIO,
        remote_path: str,
        *,
        expected_md5: str | None = None,
        use_folder_cache: bool = False,
    ) -> int:
        raise NotImplementedError

    def upload_file(self, local_path: str | Path, remote_path: str) -> int:
        raise NotImplementedError

    def download_file(self, remote_path: str, local_path: str | Path) -> Path:
        raise NotImplementedError

    def cat_bytes(self, remote_path: str) -> bytes:
        raise NotImplementedError

    def copyto(self, src: str, dst: str, checksum: bool = True) -> None:
        raise NotImplementedError

    def moveto(self, src: str, dst: str) -> None:
        raise NotImplementedError

    def deletefile(self, remote_path: str) -> None:
        raise NotImplementedError

    def list_remote_files(self, remote_dir: str, suffix: str = "") -> list[dict[str, Any]]:
        """List files inside a remote directory, optionally filtered by filename suffix."""
        raise NotImplementedError

    def push_remote_state(self, state_db: PipelineStateDB) -> bool:
        raise NotImplementedError

    def pull_remote_state(self, force: bool = False) -> dict[str, Any]:
        """Restore `state.db` (fallback `state.db.bak`) and `dino_pca.pt` from remote if needed.

        Must be called BEFORE opening `PipelineStateDB` so WAL sidecars are cleanly replaced.

        Args:
            force: When True (e.g. CLI `--sync-state`), overwrite local files if remote exists.

        Returns:
            Dict describing restored artifacts (`state_db_source`, `dino_pca_restored`).
        """
        result: dict[str, Any] = {"state_db_source": None, "dino_pca_restored": False}
        if self.local_only or self.dry_run:
            logger.info(
                "Skipping pull_remote_state (local_only=%s, dry_run=%s).",
                self.local_only,
                self.dry_run,
            )
            return result

        self.cfg.env.state_dir.mkdir(parents=True, exist_ok=True)

        # 1. Restore state.db (prefer state.db.gz -> .gz.bak, fallback legacy state.db -> .bak)
        local_db = self.cfg.state_db_path
        if force or not local_db.is_file():
            candidates = (
                ("state.db.gz", True),
                ("state.db.gz.bak", True),
                ("state.db", False),
                ("state.db.bak", False),
            )
            chosen_remote: str | None = None
            chosen_label: str | None = None
            chosen_is_gzip = False
            for fname, is_gz in candidates:
                cand_remote = self.remote_state_path(fname)
                if self.remote_exists(cand_remote):
                    chosen_remote = cand_remote
                    chosen_label = fname
                    chosen_is_gzip = is_gz
                    break

            if chosen_remote is not None:
                tmp_pull = local_db.with_suffix(".db.pull.tmp")
                tmp_gz = local_db.with_suffix(".db.gz.pull.tmp")
                tmp_pull.unlink(missing_ok=True)
                tmp_gz.unlink(missing_ok=True)
                try:
                    if chosen_is_gzip:
                        self.download_file(chosen_remote, tmp_gz)
                        with gzip.open(tmp_gz, "rb") as src_fh, tmp_pull.open("wb") as dst_fh:
                            shutil.copyfileobj(src_fh, dst_fh, length=_STREAM_IO_CHUNK_SIZE)
                    else:
                        self.download_file(chosen_remote, tmp_pull)
                    # Remove any stale WAL/SHM sidecars before swapping in the fresh snapshot
                    for suffix in ("-wal", "-shm"):
                        Path(f"{local_db}{suffix}").unlink(missing_ok=True)
                    os.replace(tmp_pull, local_db)
                    result["state_db_source"] = chosen_label
                    if chosen_is_gzip:
                        logger.info(
                            "Restored and decompressed %s from %s -> %s",
                            chosen_label,
                            chosen_remote,
                            local_db,
                        )
                    else:
                        logger.info(
                            "Migrated legacy uncompressed %s from %s -> %s "
                            "(next backup will push state.db.gz)",
                            chosen_label,
                            chosen_remote,
                            local_db,
                        )
                finally:
                    tmp_pull.unlink(missing_ok=True)
                    tmp_gz.unlink(missing_ok=True)
            else:
                logger.info(
                    "No remote state.db(.gz) or .bak found under %s; starting fresh.",
                    self.remote_state_path(""),
                )

        # 2. Restore dino_pca.pt if missing locally (or forced)
        local_pca = self.cfg.pca_path
        if force or not local_pca.is_file():
            remote_pca = self.remote_pca_path()
            if self.remote_exists(remote_pca):
                tmp_pca = local_pca.with_suffix(".pt.pull.tmp")
                tmp_pca.unlink(missing_ok=True)
                try:
                    self.download_file(remote_pca, tmp_pca)
                    os.replace(tmp_pca, local_pca)
                    result["dino_pca_restored"] = True
                    logger.info("Restored dino_pca.pt from %s -> %s", remote_pca, local_pca)
                finally:
                    tmp_pca.unlink(missing_ok=True)
            else:
                logger.info("No remote dino_pca.pt found at %s.", remote_pca)

        return result

    def pull_state_artifact(
        self,
        remote_filename: str,
        local_path: Path,
        *,
        gunzip: bool = False,
        force: bool = False,
    ) -> bool:
        """Download an optional auxiliary artifact from remote `state/` into `local_path`."""
        if self.local_only or self.dry_run:
            return False
        if not force and local_path.is_file() and local_path.stat().st_size > 0:
            return True

        remote_path = self.remote_state_path(remote_filename)
        if not self.remote_exists(remote_path):
            return False

        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = local_path.with_name(f"{local_path.name}.pull.tmp")
        tmp_gz = local_path.with_name(f"{local_path.name}.gz.pull.tmp")
        tmp_dst.unlink(missing_ok=True)
        tmp_gz.unlink(missing_ok=True)
        try:
            if gunzip:
                self.download_file(remote_path, tmp_gz)
                with gzip.open(tmp_gz, "rb") as src_fh, tmp_dst.open("wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh, length=_STREAM_IO_CHUNK_SIZE)
            else:
                self.download_file(remote_path, tmp_dst)
            os.replace(tmp_dst, local_path)
            logger.info(
                "Restored cached state artifact %s -> %s (%.2f MB)",
                remote_path,
                local_path,
                local_path.stat().st_size / (1024**2),
            )
            return True
        except Exception as exc:
            logger.warning("Failed to pull cached state artifact %s: %s", remote_path, exc)
            return False
        finally:
            tmp_dst.unlink(missing_ok=True)
            tmp_gz.unlink(missing_ok=True)

    def push_state_artifact(
        self,
        local_path: Path,
        remote_filename: str,
        *,
        gzip_compress: bool = False,
    ) -> bool:
        """Upload an optional auxiliary artifact from `local_path` into remote `state/`."""
        if self.local_only or self.dry_run or not local_path.is_file():
            return False
        remote_path = self.remote_state_path(remote_filename)
        buf = io.BytesIO()
        try:
            if gzip_compress:
                with local_path.open("rb") as src_fh, gzip.GzipFile(
                    fileobj=buf,
                    mode="wb",
                    compresslevel=self.cfg.state_sync.gzip_level,
                ) as gz_fh:
                    shutil.copyfileobj(src_fh, gz_fh, length=_STREAM_IO_CHUNK_SIZE)
            else:
                with local_path.open("rb") as src_fh:
                    shutil.copyfileobj(src_fh, buf, length=_STREAM_IO_CHUNK_SIZE)
            size_mb = buf.tell() / (1024**2)
            buf.seek(0)
            self.upload_bytes(buf, remote_path)
            logger.info(
                "Uploaded cached state artifact %s -> %s (%.2f MB)",
                local_path,
                remote_path,
                size_mb,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to push cached state artifact %s: %s", remote_path, exc)
            return False
        finally:
            buf.close()

    def upload_shard_and_metadata(
        self,
        shard_name: str,
        resolution_tier: int,
        tar_buffer: io.BytesIO,
        metadata_part_name: str,
        metadata_parquet_bytes: bytes,
        state_db: PipelineStateDB,
        *,
        tar_md5: str | None = None,
    ) -> tuple[str, str]:
        """Verify 700 GB/day quota and upload both `.tar` shard and `metadata/part_*.parquet`.

        Returns:
            Tuple of `(remote_tar_path, remote_metadata_path)`.
        """
        tar_size = len(tar_buffer.getbuffer())
        meta_size = len(metadata_parquet_bytes)
        total_bytes = tar_size + meta_size

        quota_lock = getattr(self, "_quota_lock", None)
        if quota_lock is not None:
            with quota_lock:
                reserved = int(getattr(self, "_reserved_upload_bytes", 0))
                if not state_db.can_upload_today(
                    reserved + total_bytes, self.cfg.rclone.daily_upload_limit_bytes
                ):
                    used_gb = (state_db.get_daily_uploaded_bytes() + reserved) / (1024**3)
                    raise DailyUploadLimitReachedError(
                        f"Daily upload limit reached ({used_gb:.2f} GB used/in-flight / "
                        f"{self.cfg.rclone.daily_upload_limit_gb:.1f} GB cap). "
                        "Resume tomorrow — state.db holds the exact committed state."
                    )
                self._reserved_upload_bytes = reserved + total_bytes
        else:
            if not state_db.can_upload_today(total_bytes, self.cfg.rclone.daily_upload_limit_bytes):
                used_gb = state_db.get_daily_uploaded_bytes() / (1024**3)
                raise DailyUploadLimitReachedError(
                    f"Daily upload limit reached ({used_gb:.2f} GB used / "
                    f"{self.cfg.rclone.daily_upload_limit_gb:.1f} GB cap). "
                    "Resume tomorrow — state.db holds the exact committed state."
                )

        remote_tar = self.remote_shard_path(shard_name, resolution_tier)
        remote_meta = self.remote_metadata_part_path(metadata_part_name)

        try:
            self.upload_bytes(
                tar_buffer,
                remote_tar,
                expected_md5=tar_md5,
                use_folder_cache=True,
            )
            self.upload_bytes(
                metadata_parquet_bytes,
                remote_meta,
                use_folder_cache=True,
            )
            return remote_tar, remote_meta
        finally:
            if quota_lock is not None:
                with quota_lock:
                    self._reserved_upload_bytes = max(
                        0, int(getattr(self, "_reserved_upload_bytes", 0)) - total_bytes
                    )

    def upload_local_file_via_rcat(self, local_path: Path, remote_subpath: str) -> str:
        """Stream a small persistent file (e.g. `dino_pca.pt`) to cloud storage."""
        dst = self.remote_path(remote_subpath)
        self.upload_file(local_path, dst)
        return dst


class RcloneRcatUploader(_BaseUploader):
    """Streams in-memory `BytesIO` shards & metadata directly to Google Drive via `rclone rcat`."""

    def __init__(
        self,
        cfg: PipelineConfig,
        dry_run: bool = False,
        local_only: bool = False,
        runner: Callable[..., Any] = subprocess.run,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.dry_run = dry_run
        self.local_only = local_only
        self._run = runner
        self._sleep = sleep_fn
        self._state_push_lock = threading.Lock()
        self._quota_lock = threading.Lock()
        self._reserved_upload_bytes = 0
        if not local_only and runner is subprocess.run and shutil.which("rclone") is None:
            raise RuntimeError("`rclone` executable not found on PATH.")

    def remote_path(self, subpath: str = "") -> str:
        """Join `<RCLONE_REMOTE>` with a relative subpath using rclone notation."""
        return normalize_rclone_target(self.cfg.env.rclone_remote, subpath)

    def _run_with_retries(
        self,
        cmd: list[str],
        op_label: str,
        *,
        text: bool = True,
    ) -> Any:
        """Run an rclone subcommand with exponential backoff up to `cfg.rclone.retries`."""
        max_attempts = max(1, int(self.cfg.rclone.retries))
        last_err: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                proc = self._run(cmd, capture_output=True, text=text, check=False)
                if proc.returncode != 0:
                    stderr_raw = proc.stderr
                    stderr_txt = (
                        stderr_raw.decode("utf-8", errors="replace")
                        if isinstance(stderr_raw, (bytes, bytearray))
                        else str(stderr_raw)
                    )
                    raise RuntimeError(f"{op_label} failed (rc={proc.returncode}): {stderr_txt}")
                return proc
            except Exception as exc:
                last_err = exc
                if attempt >= max_attempts:
                    break
                delay = self.cfg.rclone.rcat_backoff_base_sec * (2 ** (attempt - 1))
                logger.warning(
                    "%s attempt %d/%d failed (%s); retrying in %.1fs...",
                    op_label,
                    attempt,
                    max_attempts,
                    exc,
                    delay,
                )
                self._sleep(delay)
        raise RuntimeError(
            f"{op_label} exhausted {max_attempts} attempts: {last_err}"
        ) from last_err

    def remote_exists(self, remote_path: str) -> bool:
        """Return True if a single remote file exists according to `rclone lsjson --files-only`.

        Distinguishes explicit "not found" (`rc in (3, 4)` or empty JSON list on `rc == 0`)
        from transient rclone/network/auth errors: retries errors with exponential backoff
        and raises `RuntimeError` instead of silently returning `False`.
        """
        if self.local_only:
            return False
        cmd = build_rclone_lsjson_cmd(remote_path, with_hash=False)
        max_attempts = max(1, int(self.cfg.rclone.retries))
        last_err: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                proc = self._run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode in (3, 4):
                    return False
                if proc.returncode != 0:
                    stderr_raw = proc.stderr
                    stderr_txt = (
                        stderr_raw.decode("utf-8", errors="replace")
                        if isinstance(stderr_raw, (bytes, bytearray))
                        else str(stderr_raw)
                    )
                    raise RuntimeError(
                        f"rclone lsjson failed (rc={proc.returncode}) for {remote_path}: "
                        f"{stderr_txt}"
                    )
                entries = json.loads(proc.stdout or "[]")
                if not isinstance(entries, list):
                    raise RuntimeError(
                        f"Unexpected rclone lsjson payload for {remote_path}: "
                        f"{type(entries).__name__}"
                    )
                return len(entries) > 0
            except Exception as exc:
                last_err = exc
                if attempt >= max_attempts:
                    break
                delay = self.cfg.rclone.rcat_backoff_base_sec * (2 ** (attempt - 1))
                logger.warning(
                    "rclone lsjson attempt %d/%d failed for %s (%s); retrying in %.1fs...",
                    attempt,
                    max_attempts,
                    remote_path,
                    exc,
                    delay,
                )
                self._sleep(delay)
        raise RuntimeError(
            f"rclone lsjson exhausted {max_attempts} attempts for {remote_path}: {last_err}"
        ) from last_err

    def copyto(self, src: str, dst: str, checksum: bool = True) -> None:
        """Copy a single file via `rclone copyto [--checksum]` with retries."""
        if self.local_only:
            logger.info("[local-only] Skipping rclone copyto %s -> %s", src, dst)
            return
        cmd = build_rclone_copyto_cmd(src, dst, self.cfg, checksum=checksum, dry_run=self.dry_run)
        self._run_with_retries(cmd, f"rclone copyto {src} -> {dst}", text=True)

    def moveto(self, src: str, dst: str) -> None:
        """Atomically rename/move a remote file via `rclone moveto` with retries."""
        if self.local_only:
            logger.info("[local-only] Skipping rclone moveto %s -> %s", src, dst)
            return
        cmd = build_rclone_moveto_cmd(src, dst, self.cfg, dry_run=self.dry_run)
        self._run_with_retries(cmd, f"rclone moveto {src} -> {dst}", text=True)

    def cat_bytes(self, remote_path: str) -> bytes:
        """Read a remote file completely into memory via `rclone cat`."""
        cmd = build_rclone_cat_cmd(remote_path)
        proc = self._run_with_retries(cmd, f"rclone cat {remote_path}", text=False)
        out = proc.stdout
        return out if isinstance(out, bytes) else str(out).encode("utf-8")

    def download_file(self, remote_path: str, local_path: str | Path) -> Path:
        """Download a remote file to `local_path` atomically via `rclone copyto --checksum`."""
        dst = Path(local_path)
        if self.local_only:
            raise RuntimeError(f"Cannot download {remote_path} in local_only mode.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_path.unlink(missing_ok=True)
        try:
            self.copyto(remote_path, str(tmp_path), checksum=True)
            if not self.dry_run:
                os.replace(tmp_path, dst)
        finally:
            tmp_path.unlink(missing_ok=True)
        return dst

    def upload_file(self, local_path: str | Path, remote_path: str) -> int:
        """Upload a local file via `rclone rcat --size` with retries and verification."""
        src = Path(local_path)
        return self.upload_bytes(src.read_bytes(), remote_path)

    def deletefile(self, remote_path: str) -> None:
        """Delete a single remote file via `rclone deletefile`."""
        if self.local_only:
            logger.info("[local-only] Skipping rclone deletefile %s", remote_path)
            return
        cmd = build_rclone_deletefile_cmd(remote_path, dry_run=self.dry_run)
        self._run_with_retries(cmd, f"rclone deletefile {remote_path}", text=True)

    def list_remote_files(self, remote_dir: str, suffix: str = "") -> list[dict[str, Any]]:
        """List files inside `remote_dir` via `rclone lsjson --files-only`."""
        if self.local_only:
            return []
        cmd = build_rclone_lsjson_cmd(remote_dir, with_hash=False)
        proc = self._run_with_retries(cmd, f"rclone lsjson {remote_dir}", text=True)
        entries = json.loads(proc.stdout or "[]")
        if not isinstance(entries, list):
            raise RuntimeError(
                f"Unexpected rclone lsjson payload for {remote_dir}: {type(entries).__name__}"
            )
        results: list[dict[str, Any]] = []
        base = remote_dir.rstrip("/")
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("IsDir"):
                continue
            name = str(entry.get("Name") or entry.get("Path") or "")
            if not name or (suffix and not name.endswith(suffix)):
                continue
            full = f"{base}{name}" if base.endswith(":") else f"{base}/{name}"
            results.append(
                {
                    "name": name,
                    "size": int(entry.get("Size", 0) or 0),
                    "remote_path": full,
                }
            )
        results.sort(key=lambda item: item["name"])
        return results

    def push_remote_state(self, state_db: PipelineStateDB) -> bool:
        """Create a gzipped SQLite snapshot and atomically rotate it on remote storage.

        Sequence:
          1. `state_db.create_gzipped_snapshot(state.snapshot.db, state.snapshot.db.gz, level=6)`.
          2. `rclone copyto --checksum state.snapshot.db.gz <remote>/state/state.db.gz.tmp`.
          3. If `<remote>/state/state.db.gz` exists: `rclone moveto state.db.gz -> state.db.gz.bak`.
          4. `rclone moveto state.db.gz.tmp -> state.db.gz`.
          5. Always delete local temporary snapshot files.
        """
        if self.local_only or self.dry_run:
            logger.info(
                "Skipping push_remote_state (local_only=%s, dry_run=%s).",
                self.local_only,
                self.dry_run,
            )
            return False

        snapshot_path = self.cfg.state_snapshot_path
        gz_path = self.cfg.state_snapshot_gz_path
        remote_tmp = self.remote_state_path("state.db.gz.tmp")
        remote_cur = self.remote_state_path("state.db.gz")
        remote_bak = self.remote_state_path("state.db.gz.bak")

        with self._state_push_lock:
            try:
                state_db.create_gzipped_snapshot(
                    snapshot_path,
                    gz_path,
                    compresslevel=self.cfg.state_sync.gzip_level,
                )
                gz_mb = gz_path.stat().st_size / (1024**2)
                self.copyto(str(gz_path), remote_tmp, checksum=True)
                if self.remote_exists(remote_cur):
                    self.moveto(remote_cur, remote_bak)
                self.moveto(remote_tmp, remote_cur)
                logger.info(
                    "Atomically backed up state.db.gz (%.2f MB) -> %s "
                    "(previous -> state.db.gz.bak)",
                    gz_mb,
                    remote_cur,
                )
                return True
            finally:
                snapshot_path.unlink(missing_ok=True)
                gz_path.unlink(missing_ok=True)

    def _verify_remote_integrity(
        self,
        remote_path: str,
        expected_size: int,
        expected_sha256: str,
        expected_md5: str,
    ) -> None:
        """Confirm remote file exists and matches exact size and sha256/md5 via `rclone lsjson`."""
        if self.dry_run or self.local_only:
            return
        if not self.cfg.rclone.verify_remote_size and not self.cfg.rclone.verify_remote_hash:
            return

        want_hash = self.cfg.rclone.verify_remote_hash
        cmd = build_rclone_lsjson_cmd(remote_path, with_hash=want_hash)
        proc = self._run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"rclone lsjson verification failed (rc={proc.returncode}) for {remote_path}: "
                f"{proc.stderr}"
            )
        entries = json.loads(proc.stdout or "[]")
        if not isinstance(entries, list) or len(entries) == 0:
            raise RuntimeError(f"Remote file not found after rclone rcat: {remote_path}")
        entry = entries[0]

        if self.cfg.rclone.verify_remote_size:
            actual_size = int(entry.get("Size", -1))
            if actual_size != int(expected_size):
                raise RuntimeError(
                    f"Remote size mismatch for {remote_path}: "
                    f"expected {expected_size}, got {actual_size}"
                )

        if want_hash:
            hashes = {
                str(k).lower(): str(v).lower() for k, v in (entry.get("Hashes") or {}).items()
            }
            if "sha256" in hashes and hashes["sha256"]:
                if hashes["sha256"] != expected_sha256.lower():
                    raise RuntimeError(
                        f"Remote SHA-256 mismatch for {remote_path}: "
                        f"expected {expected_sha256}, got {hashes['sha256']}"
                    )
            elif "md5" in hashes and hashes["md5"]:
                if hashes["md5"] != expected_md5.lower():
                    raise RuntimeError(
                        f"Remote MD5 mismatch for {remote_path}: "
                        f"expected {expected_md5}, got {hashes['md5']}"
                    )
            else:
                logger.warning(
                    "Remote %s returned no sha256/md5 hash in lsjson; size verified only.",
                    remote_path,
                )

    def upload_bytes(
        self,
        data: bytes | io.BytesIO,
        remote_path: str,
        *,
        expected_md5: str | None = None,
        use_folder_cache: bool = False,
    ) -> int:
        """Stream in-memory bytes directly to `remote_path` via `rclone rcat --size` with retries.

        Retries up to `cfg.rclone.retries` (default 5) times with exponential backoff using the
        exact same in-memory buffer, then verifies remote size + SHA-256 via `rclone lsjson`.
        """
        _ = use_folder_cache
        payload = data.getvalue() if isinstance(data, io.BytesIO) else bytes(data)
        size_bytes = len(payload)
        expected_sha256 = hashlib.sha256(payload).hexdigest()
        expected_md5 = expected_md5 if expected_md5 else hashlib.md5(payload).hexdigest()

        if self.local_only:
            logger.info(
                "[local-only] Skipping rclone rcat (%.2f MB -> %s)",
                size_bytes / (1024**2),
                remote_path,
            )
            return size_bytes

        cmd = build_rclone_rcat_cmd(remote_path, size_bytes, self.cfg, dry_run=self.dry_run)
        max_attempts = max(1, int(self.cfg.rclone.retries))
        last_err: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                logger.info(
                    "Streaming %.2f MB via `%s` (attempt %d/%d)",
                    size_bytes / (1024**2),
                    " ".join(cmd),
                    attempt,
                    max_attempts,
                )
                proc = self._run(
                    cmd,
                    input=payload,
                    capture_output=True,
                    check=False,
                )
                if proc.returncode != 0:
                    stderr_txt = (
                        proc.stderr.decode("utf-8", errors="replace")
                        if isinstance(proc.stderr, (bytes, bytearray))
                        else str(proc.stderr)
                    )
                    raise RuntimeError(
                        f"rclone rcat failed (rc={proc.returncode}) for {remote_path}: {stderr_txt}"
                    )
                self._verify_remote_integrity(
                    remote_path,
                    expected_size=size_bytes,
                    expected_sha256=expected_sha256,
                    expected_md5=expected_md5,
                )
                return size_bytes
            except Exception as exc:
                last_err = exc
                if attempt >= max_attempts:
                    break
                delay = self.cfg.rclone.rcat_backoff_base_sec * (2 ** (attempt - 1))
                logger.warning(
                    "rclone rcat attempt %d/%d failed for %s (%s); retrying in %.1fs...",
                    attempt,
                    max_attempts,
                    remote_path,
                    exc,
                    delay,
                )
                self._sleep(delay)

        raise RuntimeError(
            f"rclone rcat exhausted {max_attempts} attempts for {remote_path}: {last_err}"
        ) from last_err


class GDriveAPIUploader(_BaseUploader):
    """Pure-Python Google Drive REST API v3 uploader using `AuthorizedSession`.

    Avoids the `rclone` binary completely: resolves/caches folders from `'root'`, performs
    chunked resumable uploads (16 MiB default) with Range-based resume on transient errors,
    verifies `size` and `md5Checksum`, and rotates `state.db` -> `state.db.bak` atomically.
    """

    def __init__(
        self,
        cfg: PipelineConfig,
        dry_run: bool = False,
        local_only: bool = False,
        session_factory: Callable[[], Any] | None = None,
        credentials_factory: Callable[[list[str]], Any] = _default_credentials_factory,
        request_factory: Callable[[], Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        chunk_size: int | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        resolved_chunk_size = (
            int(cfg.rclone.gdrive_chunk_mb) * 1024 * 1024 if chunk_size is None else int(chunk_size)
        )
        if resolved_chunk_size <= 0 or resolved_chunk_size % RESUMABLE_GRANULARITY != 0:
            raise ValueError(
                f"chunk_size must be a positive multiple of {RESUMABLE_GRANULARITY} bytes, "
                f"got {resolved_chunk_size}."
            )
        self.cfg = cfg
        self.dry_run = dry_run
        self.local_only = local_only
        self._session_factory = session_factory
        self._credentials_factory = credentials_factory
        self._request_factory = request_factory
        self._sleep = sleep_fn
        self.chunk_size = resolved_chunk_size
        self.timeout_sec = float(timeout_sec)
        self._root_relpath = extract_remote_relpath(cfg.env.rclone_remote)

        self._creds_lock = threading.Lock()
        self._creds: Any | None = None
        self._local = threading.local()

        self._folder_lock = threading.Lock()
        self._folder_create_lock = threading.Lock()
        self._state_push_lock = threading.Lock()
        self._quota_lock = threading.Lock()
        self._reserved_upload_bytes = 0
        self._folder_cache: dict[tuple[str, str], str] = {}
        self._known_files_lock = threading.Lock()
        self._known_files_by_folder: dict[str, set[str]] = {}
        self._enable_folder_cache = session_factory is None

    def remote_path(self, subpath: str = "") -> str:
        """Join the configured remote root with a relative subpath."""
        sub = subpath.strip("/")
        if ":" in self.cfg.env.rclone_remote:
            return normalize_rclone_target(self.cfg.env.rclone_remote, sub)
        if not sub:
            return self._root_relpath
        return f"{self._root_relpath}/{sub}" if self._root_relpath else sub

    def _split_remote_path(self, remote_path: str) -> tuple[list[str], str]:
        """Split a remote path into `(folder_segments, filename)` relative to Drive `'root'`."""
        rel = extract_remote_relpath(remote_path)
        parts = [seg for seg in rel.split("/") if seg]
        if not parts:
            return [], ""
        return parts[:-1], parts[-1]

    def _get_session(self) -> Any:
        """Return a thread-local `AuthorizedSession` (lazily initialized on first use)."""
        sess = getattr(self._local, "session", None)
        if sess is None:
            if self._session_factory is not None:
                sess = self._session_factory()
            else:
                from google.auth.transport.requests import AuthorizedSession

                with self._creds_lock:
                    if self._creds is None:
                        self._creds = self._credentials_factory(list(GDRIVE_SCOPES))
                    creds = self._creds
                sess = AuthorizedSession(creds)
            self._local.session = sess
        return sess

    def _make_auth_request(self) -> Any:
        if self._request_factory is not None:
            return self._request_factory()
        from google.auth.transport.requests import Request

        return Request()

    def _ensure_valid_credentials(self, session: Any) -> None:
        """Refresh expired credentials once under lock before sending a request."""
        creds = getattr(session, "credentials", None)
        if creds is None or getattr(creds, "valid", True):
            return
        with self._creds_lock:
            if not getattr(creds, "valid", True) and hasattr(creds, "refresh"):
                creds.refresh(self._make_auth_request())

    def _force_refresh_credentials(self, session: Any) -> None:
        """Force-refresh credentials under lock after a 401 Unauthorized response."""
        with self._creds_lock:
            creds = getattr(session, "credentials", None) or self._creds
            if creds is not None and hasattr(creds, "refresh"):
                creds.refresh(self._make_auth_request())

    def _backoff_delay(self, attempt: int, retry_after: float | None = None) -> float:
        base = self.cfg.rclone.rcat_backoff_base_sec * (2 ** (attempt - 1))
        if retry_after is not None and retry_after > base:
            return retry_after
        return base

    def _close_response(self, resp: Any) -> None:
        if resp is not None and hasattr(resp, "close"):
            try:
                resp.close()
            except Exception:
                pass

    def _request_with_retries(
        self,
        method: str,
        url: str,
        *,
        op_label: str,
        expected_statuses: frozenset[int] = frozenset({200}),
        retry_403: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Execute a Drive API HTTP request with thread-safe refresh and exponential backoff."""
        max_attempts = max(1, int(self.cfg.rclone.retries))
        kwargs.setdefault("timeout", self.timeout_sec)
        retry_codes = _RETRYABLE_STATUS_CODES_WITH_403 if retry_403 else _RETRYABLE_STATUS_CODES
        last_err: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            resp: Any = None
            try:
                session = self._get_session()
                self._ensure_valid_credentials(session)
                resp = session.request(method, url, **kwargs)
                status = int(resp.status_code)
                if status in expected_statuses:
                    return resp

                snippet = _response_text_snippet(resp)
                retry_after = _parse_retry_after(getattr(resp, "headers", None))
                self._close_response(resp)
                resp = None

                if status == 401 and attempt < max_attempts:
                    self._force_refresh_credentials(session)

                err = _HttpStatusError(
                    status,
                    f"{op_label} failed with HTTP {status}: {snippet}",
                    retry_after=retry_after,
                )
                is_retryable = status in retry_codes or _is_rate_limit_403(status, snippet)
                if not is_retryable:
                    raise err
                last_err = err
            except _HttpStatusError as exc:
                self._close_response(resp)
                last_err = exc
                if exc.status_code not in retry_codes and not _is_rate_limit_403(
                    exc.status_code, str(exc)
                ):
                    raise RuntimeError(str(exc)) from exc
            except (requests.RequestException, OSError, ValueError) as exc:
                self._close_response(resp)
                last_err = exc

            if attempt >= max_attempts:
                break
            ra = last_err.retry_after if isinstance(last_err, _HttpStatusError) else None
            delay = self._backoff_delay(attempt, retry_after=ra)
            logger.warning(
                "%s attempt %d/%d failed (%s); retrying in %.1fs...",
                op_label,
                attempt,
                max_attempts,
                last_err,
                delay,
            )
            self._sleep(delay)

        raise RuntimeError(
            f"{op_label} exhausted {max_attempts} attempts: {last_err}"
        ) from last_err

    def _list_files_in_folder(
        self,
        parent_id: str,
        name: str,
        *,
        folders_only: bool = False,
        exclude_folders: bool = False,
        retry_403: bool = False,
    ) -> list[dict[str, Any]]:
        """Query Google Drive API v3 for non-trashed items matching `(parent_id, name)`."""
        clauses = [
            f"name='{_escape_drive_query_value(name)}'",
            f"'{_escape_drive_query_value(parent_id)}' in parents",
        ]
        if folders_only:
            clauses.append(f"mimeType='{GDRIVE_FOLDER_MIME}'")
        elif exclude_folders:
            clauses.append(f"mimeType!='{GDRIVE_FOLDER_MIME}'")
        clauses.append("trashed=false")
        query = " and ".join(clauses)

        fields = (
            "files(id,name,modifiedTime)"
            if folders_only
            else ("files(id,name,size,md5Checksum,modifiedTime)")
        )
        params = {
            "q": query,
            "fields": fields,
            "orderBy": "modifiedTime desc",
            "pageSize": 20,
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        max_attempts = max(1, int(self.cfg.rclone.retries))
        retry_codes = _RETRYABLE_STATUS_CODES_WITH_403 if retry_403 else _RETRYABLE_STATUS_CODES
        last_err: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            resp: Any = None
            try:
                session = self._get_session()
                self._ensure_valid_credentials(session)
                resp = session.request(
                    "GET",
                    f"{GDRIVE_API_BASE}/files",
                    params=params,
                    timeout=self.timeout_sec,
                )
                status = int(resp.status_code)
                if status != 200:
                    snippet = _response_text_snippet(resp)
                    retry_after = _parse_retry_after(getattr(resp, "headers", None))
                    if status == 401 and attempt < max_attempts:
                        self._force_refresh_credentials(session)
                    err = _HttpStatusError(
                        status,
                        f"Drive files.list failed with HTTP {status} for {name!r}: {snippet}",
                        retry_after=retry_after,
                    )
                    if status not in retry_codes and not _is_rate_limit_403(status, snippet):
                        raise err
                    last_err = err
                else:
                    payload = resp.json()
                    if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
                        raise RuntimeError(
                            f"Unexpected Drive API files.list payload for {name!r}: {payload!r}"
                        )
                    return list(payload["files"])
            except _HttpStatusError as exc:
                last_err = exc
                if exc.status_code not in retry_codes and not _is_rate_limit_403(
                    exc.status_code, str(exc)
                ):
                    raise RuntimeError(str(exc)) from exc
            except (requests.RequestException, OSError, ValueError, RuntimeError) as exc:
                last_err = exc
            finally:
                self._close_response(resp)

            if attempt >= max_attempts:
                break
            ra = last_err.retry_after if isinstance(last_err, _HttpStatusError) else None
            delay = self._backoff_delay(attempt, retry_after=ra)
            logger.warning(
                "Drive files.list attempt %d/%d failed for %r (%s); retrying in %.1fs...",
                attempt,
                max_attempts,
                name,
                last_err,
                delay,
            )
            self._sleep(delay)

        raise RuntimeError(
            f"Drive files.list exhausted {max_attempts} attempts for {name!r}: {last_err}"
        ) from last_err

    def _create_folder(self, parent_id: str, name: str) -> str:
        """Create a single subfolder under `parent_id` and return its Drive file ID."""
        resp = self._request_with_retries(
            "POST",
            f"{GDRIVE_API_BASE}/files",
            op_label=f"Drive create folder {name!r}",
            params={"fields": "id,name", "supportsAllDrives": "true"},
            json={
                "name": name,
                "mimeType": GDRIVE_FOLDER_MIME,
                "parents": [parent_id],
            },
            expected_statuses=frozenset({200, 201}),
        )
        try:
            payload = resp.json()
        finally:
            self._close_response(resp)
        folder_id = str(payload.get("id") or "")
        if not folder_id:
            raise RuntimeError(f"Drive create folder returned no id for {name!r}: {payload!r}")
        return folder_id

    def _resolve_folder(
        self,
        parts: list[str],
        *,
        create: bool,
        retry_403: bool = False,
    ) -> str | None:
        """Resolve folder segments starting at `'root'` with thread-safe caching."""
        parent_id = "root"
        for part in parts:
            if not part:
                continue
            key = (parent_id, part)
            with self._folder_lock:
                cached = self._folder_cache.get(key)
            if cached is not None:
                parent_id = cached
                continue

            folders = self._list_files_in_folder(
                parent_id,
                part,
                folders_only=True,
                retry_403=retry_403,
            )
            if folders:
                folder_id = str(_pick_latest_file(folders)["id"])
                with self._folder_lock:
                    self._folder_cache[key] = folder_id
                parent_id = folder_id
                continue

            if not create:
                return None

            with self._folder_create_lock:
                with self._folder_lock:
                    cached = self._folder_cache.get(key)
                if cached is not None:
                    parent_id = cached
                    continue
                folders = self._list_files_in_folder(
                    parent_id,
                    part,
                    folders_only=True,
                    retry_403=retry_403,
                )
                if folders:
                    folder_id = str(_pick_latest_file(folders)["id"])
                else:
                    folder_id = self._create_folder(parent_id, part)
                with self._folder_lock:
                    self._folder_cache[key] = folder_id
                parent_id = folder_id
        return parent_id

    def _resolve_existing_file(
        self,
        remote_path: str,
        *,
        retry_403: bool = False,
    ) -> dict[str, Any] | None:
        """Return metadata dict for the newest file at `remote_path`, or None on clean 200 miss."""
        folder_parts, filename = self._split_remote_path(remote_path)
        if not filename:
            return None
        parent_id = self._resolve_folder(folder_parts, create=False, retry_403=retry_403)
        if parent_id is None:
            return None
        files = self._list_files_in_folder(
            parent_id,
            filename,
            exclude_folders=True,
            retry_403=retry_403,
        )
        if not files:
            return None
        return _pick_latest_file(files)

    def remote_exists(self, remote_path: str) -> bool:
        """Return True if a file exists at `remote_path`.

        Returns False ONLY on a clean HTTP 200 OK with empty `files: []` (or a missing parent
        folder confirmed by clean HTTP 200 OK). Retries 401/403/429/5xx/network errors with
        exponential backoff and raises `RuntimeError` when exhausted.
        """
        if self.local_only:
            return False
        entry = self._resolve_existing_file(remote_path, retry_403=True)
        return entry is not None

    def _verify_upload_response(
        self,
        meta: dict[str, Any],
        remote_path: str,
        expected_size: int,
        expected_md5: str,
    ) -> None:
        """Validate returned Drive file `size` and `md5Checksum` against local expectations."""
        if self.cfg.rclone.verify_remote_size:
            raw_size = meta.get("size")
            if raw_size is None:
                raise RuntimeError(
                    f"Drive API upload response missing 'size' for {remote_path}: {meta!r}"
                )
            actual_size = int(raw_size)
            if actual_size != int(expected_size):
                raise RuntimeError(
                    f"Remote size mismatch for {remote_path}: "
                    f"expected {expected_size}, got {actual_size}"
                )
        if self.cfg.rclone.verify_remote_hash:
            actual_md5 = str(meta.get("md5Checksum") or "").lower()
            if not actual_md5:
                raise RuntimeError(
                    f"Drive API upload response missing 'md5Checksum' for {remote_path}: {meta!r}"
                )
            if actual_md5 != expected_md5.lower():
                raise RuntimeError(
                    f"Remote MD5 mismatch for {remote_path}: "
                    f"expected {expected_md5}, got {actual_md5}"
                )

    def _initiate_resumable_upload(
        self,
        parent_id: str,
        filename: str,
        total_size: int,
        content_type: str = "application/octet-stream",
        existing_file_id: str | None = None,
    ) -> str:
        """Start a Drive API v3 resumable upload session (POST new or PATCH existing)."""
        params = {
            "uploadType": "resumable",
            "fields": "id,name,size,md5Checksum",
            "supportsAllDrives": "true",
        }
        headers = {
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": content_type,
            "X-Upload-Content-Length": str(int(total_size)),
        }
        if existing_file_id:
            method = "PATCH"
            url = f"{GDRIVE_UPLOAD_BASE}/files/{existing_file_id}"
            body: dict[str, Any] = {"name": filename}
        else:
            method = "POST"
            url = f"{GDRIVE_UPLOAD_BASE}/files"
            body = {"name": filename, "parents": [parent_id]}

        resp = self._request_with_retries(
            method,
            url,
            op_label=f"Drive initiate resumable upload ({method} {filename})",
            params=params,
            headers=headers,
            json=body,
            expected_statuses=frozenset({200, 201}),
        )
        try:
            session_uri = resp.headers.get("Location") or resp.headers.get("location")
        finally:
            self._close_response(resp)
        if not session_uri:
            raise RuntimeError(
                f"Drive API resumable initiation missing Location header for {filename!r}"
            )
        return str(session_uri)

    def _query_resumable_status(
        self,
        session_uri: str,
        total_size: int,
        session: Any,
    ) -> tuple[str, Any]:
        """Probe resumable upload status with `Content-Range: bytes */<total_size>`.

        Returns:
            Tuple of `(state, value)`:
              - `("complete", meta_dict)` on 200/201
              - `("resume", next_offset)` on 308
              - `("expired", status_code)` on 404/410
        """
        self._ensure_valid_credentials(session)
        resp = session.request(
            "PUT",
            session_uri,
            data=b"",
            headers={
                "Content-Length": "0",
                "Content-Range": f"bytes */{int(total_size)}",
            },
            timeout=self.timeout_sec,
        )
        try:
            status = int(resp.status_code)
            if status in (200, 201):
                return "complete", resp.json()
            if status == 308:
                return "resume", _parse_range_end(resp.headers.get("Range"))
            if status in _SESSION_EXPIRED_STATUS_CODES:
                return "expired", status
            snippet = _response_text_snippet(resp)
            retry_after = _parse_retry_after(getattr(resp, "headers", None))
            if status == 401:
                self._force_refresh_credentials(session)
            raise _HttpStatusError(
                status,
                f"Drive resumable status check failed with HTTP {status}: {snippet}",
                retry_after=retry_after,
            )
        finally:
            self._close_response(resp)

    def _folder_may_contain(self, parent_id: str, filename: str) -> bool:
        """Return True if `filename` might already exist in `parent_id` (populates once lazily)."""
        with self._known_files_lock:
            known = self._known_files_by_folder.get(parent_id)
            if known is not None:
                return filename in known

        # Lazily fetch existing filenames in this folder once (avoids 2 API calls per shard).
        query = (
            f"'{_escape_drive_query_value(parent_id)}' in parents "
            f"and mimeType!='{GDRIVE_FOLDER_MIME}' and trashed=false"
        )
        names: set[str] = set()
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "q": query,
                "fields": "nextPageToken,files(name)",
                "pageSize": 1000,
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if page_token:
                params["pageToken"] = page_token
            resp = self._request_with_retries(
                "GET",
                f"{GDRIVE_API_BASE}/files",
                op_label=f"Drive preload folder listing {parent_id}",
                params=params,
                expected_statuses=frozenset({200}),
                retry_403=True,
            )
            try:
                payload = resp.json()
            finally:
                self._close_response(resp)
            if isinstance(payload, dict) and isinstance(payload.get("files"), list):
                for entry in payload["files"]:
                    nm = str(entry.get("name") or "")
                    if nm:
                        names.add(nm)
            page_token = payload.get("nextPageToken") if isinstance(payload, dict) else None
            if not page_token:
                break

        with self._known_files_lock:
            existing_set = self._known_files_by_folder.setdefault(parent_id, set())
            existing_set.update(names)
            return filename in existing_set

    def _record_known_file(self, parent_id: str, filename: str) -> None:
        with self._known_files_lock:
            known = self._known_files_by_folder.get(parent_id)
            if known is not None:
                known.add(filename)

    def _upload_resumable(
        self,
        remote_path: str,
        total_size: int,
        expected_md5: str,
        read_chunk: Callable[[int, int], bytes | memoryview],
        content_type: str = "application/octet-stream",
        *,
        use_folder_cache: bool = False,
    ) -> dict[str, Any]:
        """Upload arbitrary bytes via Drive API v3 resumable protocol with Range recovery."""
        folder_parts, filename = self._split_remote_path(remote_path)
        if not filename:
            raise ValueError(f"Invalid remote file path (missing filename): {remote_path!r}")

        max_attempts = max(1, int(self.cfg.rclone.retries))
        max_rate_limit_hits = max(8, max_attempts * 2)
        attempts_used = 0
        rate_limit_hits = 0
        last_err: Exception | None = None

        parent_id = self._resolve_folder(folder_parts, create=True)
        if parent_id is None:
            raise RuntimeError(f"Failed to resolve parent folder for {remote_path!r}")

        while attempts_used < max_attempts:
            try:
                if (
                    use_folder_cache
                    and self._enable_folder_cache
                    and attempts_used == 0
                    and not self._folder_may_contain(parent_id, filename)
                ):
                    existing_id = None
                else:
                    existing = self._list_files_in_folder(
                        parent_id, filename, exclude_folders=True
                    )
                    existing_id = str(_pick_latest_file(existing)["id"]) if existing else None
                session_uri = self._initiate_resumable_upload(
                    parent_id=parent_id,
                    filename=filename,
                    total_size=total_size,
                    content_type=content_type,
                    existing_file_id=existing_id,
                )
                logger.info(
                    "Uploading %.2f MB via Drive API resumable (%s %s)",
                    total_size / (1024**2),
                    "PATCH" if existing_id else "POST",
                    remote_path,
                )

                offset = 0
                restart_session = False

                while not restart_session:
                    if total_size == 0:
                        chunk = b""
                        headers = {
                            "Content-Length": "0",
                            "Content-Range": "bytes */0",
                        }
                    else:
                        chunk_len = min(self.chunk_size, total_size - offset)
                        chunk = read_chunk(offset, chunk_len)
                        if not chunk:
                            raise RuntimeError(
                                "Unexpected EOF reading upload chunk "
                                f"at offset {offset}/{total_size}"
                            )
                        end = offset + len(chunk) - 1
                        headers = {
                            "Content-Length": str(len(chunk)),
                            "Content-Range": f"bytes {offset}-{end}/{total_size}",
                            "Content-Type": content_type,
                        }

                    resp: Any = None
                    try:
                        session = self._get_session()
                        self._ensure_valid_credentials(session)
                        resp = session.request(
                            "PUT",
                            session_uri,
                            data=chunk,
                            headers=headers,
                            timeout=self.timeout_sec,
                        )
                        status = int(resp.status_code)
                        if status in (200, 201):
                            meta = resp.json()
                            self._verify_upload_response(
                                meta, remote_path, total_size, expected_md5
                            )
                            self._record_known_file(parent_id, filename)
                            return dict(meta)
                        if status == 308:
                            new_offset = _parse_range_end(resp.headers.get("Range"))
                            if total_size > 0 and new_offset >= total_size:
                                raise RuntimeError(
                                    f"Drive returned 308 at EOF ({new_offset}/{total_size}) "
                                    f"for {remote_path}"
                                )
                            offset = new_offset
                            continue
                        if status in _SESSION_EXPIRED_STATUS_CODES:
                            raise _HttpStatusError(
                                status,
                                f"Drive resumable session expired (HTTP {status}) "
                                f"for {remote_path}",
                            )

                        snippet = _response_text_snippet(resp)
                        retry_after = _parse_retry_after(getattr(resp, "headers", None))
                        if status == 401:
                            self._force_refresh_credentials(session)
                        err = _HttpStatusError(
                            status,
                            f"Drive chunk PUT failed (HTTP {status}) for {remote_path}: {snippet}",
                            retry_after=retry_after,
                        )
                        if status not in _RETRYABLE_STATUS_CODES and not _is_rate_limit_403(
                            status, snippet
                        ):
                            raise RuntimeError(str(err))
                        raise err
                    except _HttpStatusError as exc:
                        if exc.status_code in _SESSION_EXPIRED_STATUS_CODES:
                            last_err = exc
                            attempts_used += 1
                            if attempts_used >= max_attempts:
                                raise RuntimeError(
                                    f"Drive upload exhausted {max_attempts} attempts "
                                    f"for {remote_path}: {last_err}"
                                ) from last_err
                            delay = self._backoff_delay(attempts_used, retry_after=exc.retry_after)
                            logger.warning(
                                "%s; restarting resumable session in %.1fs (attempt %d/%d)...",
                                exc,
                                delay,
                                attempts_used,
                                max_attempts,
                            )
                            self._sleep(delay)
                            restart_session = True
                            break
                        if exc.status_code not in _RETRYABLE_STATUS_CODES and not (
                            _is_rate_limit_403(exc.status_code, str(exc))
                        ):
                            raise
                        last_err = exc
                    except (requests.RequestException, OSError) as exc:
                        last_err = exc
                    finally:
                        self._close_response(resp)
                        if isinstance(chunk, memoryview):
                            chunk.release()

                    # Handle Drive API rate-limit (HTTP 429 or 403 rateLimitExceeded) without
                    # burning extra quota on a Range status probe (rejected pre-body at gateway).
                    is_rate_limit = isinstance(last_err, _HttpStatusError) and (
                        last_err.status_code == 429
                        or _is_rate_limit_403(last_err.status_code, str(last_err))
                    )
                    if is_rate_limit:
                        rate_limit_hits += 1
                        if rate_limit_hits > max_rate_limit_hits:
                            raise RuntimeError(
                                f"Drive upload exhausted {max_rate_limit_hits} rate-limit retries "
                                f"for {remote_path}: {last_err}"
                            ) from last_err
                        ra = (
                            last_err.retry_after if isinstance(last_err, _HttpStatusError) else None
                        )
                        delay = self._backoff_delay(rate_limit_hits, retry_after=ra)
                        if float(self.cfg.rclone.rcat_backoff_base_sec) >= 0.5:
                            delay = max(delay, min(60.0, 5.0 * (2 ** min(rate_limit_hits - 1, 3))))
                        logger.warning(
                            "Drive API rate-limited on %s (%s); sleeping %.1fs and retrying "
                            "offset %d (rate-limit retry %d/%d)...",
                            remote_path,
                            last_err,
                            delay,
                            offset,
                            rate_limit_hits,
                            max_rate_limit_hits,
                        )
                        self._sleep(delay)
                        continue

                    # Recover chunk failure by querying actual received byte offset
                    attempts_used += 1
                    if attempts_used >= max_attempts:
                        raise RuntimeError(
                            f"Drive upload exhausted {max_attempts} attempts "
                            f"for {remote_path}: {last_err}"
                        ) from last_err

                    ra = last_err.retry_after if isinstance(last_err, _HttpStatusError) else None
                    delay = self._backoff_delay(attempts_used, retry_after=ra)
                    logger.warning(
                        "Drive upload error on %s (%s); querying Range status in %.1fs "
                        "(retry %d/%d)...",
                        remote_path,
                        last_err,
                        delay,
                        attempts_used,
                        max_attempts,
                    )
                    self._sleep(delay)

                    try:
                        session = self._get_session()
                        state, value = self._query_resumable_status(
                            session_uri, total_size, session
                        )
                        if state == "complete":
                            self._verify_upload_response(
                                value, remote_path, total_size, expected_md5
                            )
                            self._record_known_file(parent_id, filename)
                            return dict(value)
                        if state == "resume":
                            offset = int(value)
                            logger.info(
                                "Resuming Drive upload %s from byte offset %d/%d",
                                remote_path,
                                offset,
                                total_size,
                            )
                            continue
                        # expired session -> restart outer loop
                        restart_session = True
                        break
                    except (_HttpStatusError, requests.RequestException, OSError) as status_exc:
                        last_err = status_exc
                        logger.warning(
                            "Drive status probe failed for %s (%s); will retry from offset %d",
                            remote_path,
                            status_exc,
                            offset,
                        )
            except RuntimeError as exc:
                last_err = exc
                attempts_used += 1
                if attempts_used >= max_attempts:
                    break
                delay = self._backoff_delay(attempts_used)
                logger.warning(
                    "Drive upload session failed for %s (%s); retrying in %.1fs (%d/%d)...",
                    remote_path,
                    exc,
                    delay,
                    attempts_used,
                    max_attempts,
                )
                self._sleep(delay)

        raise RuntimeError(
            f"Drive upload exhausted {max_attempts} attempts for {remote_path}: {last_err}"
        ) from last_err

    def upload_bytes(
        self,
        data: bytes | io.BytesIO,
        remote_path: str,
        *,
        expected_md5: str | None = None,
        use_folder_cache: bool = False,
    ) -> int:
        """Upload in-memory bytes to Drive via resumable upload with size and MD5 verification."""
        if isinstance(data, io.BytesIO):
            view = data.getbuffer()
            try:
                size_bytes = len(view)
                resolved_md5 = expected_md5 if expected_md5 else hashlib.md5(view).hexdigest()

                if self.local_only:
                    logger.info(
                        "[local-only] Skipping Drive API upload (%.2f MB -> %s)",
                        size_bytes / (1024**2),
                        remote_path,
                    )
                    return size_bytes
                if self.dry_run:
                    logger.info(
                        "[dry-run] Skipping Drive API upload (%.2f MB -> %s)",
                        size_bytes / (1024**2),
                        remote_path,
                    )
                    return size_bytes

                self._upload_resumable(
                    remote_path=remote_path,
                    total_size=size_bytes,
                    expected_md5=resolved_md5,
                    read_chunk=lambda off, length: view[off : off + length],
                    use_folder_cache=use_folder_cache,
                )
                return size_bytes
            finally:
                view.release()

        payload = bytes(data)
        size_bytes = len(payload)
        resolved_md5 = expected_md5 if expected_md5 else hashlib.md5(payload).hexdigest()

        if self.local_only:
            logger.info(
                "[local-only] Skipping Drive API upload (%.2f MB -> %s)",
                size_bytes / (1024**2),
                remote_path,
            )
            return size_bytes
        if self.dry_run:
            logger.info(
                "[dry-run] Skipping Drive API upload (%.2f MB -> %s)",
                size_bytes / (1024**2),
                remote_path,
            )
            return size_bytes

        self._upload_resumable(
            remote_path=remote_path,
            total_size=size_bytes,
            expected_md5=resolved_md5,
            read_chunk=lambda off, length: payload[off : off + length],
            use_folder_cache=use_folder_cache,
        )
        return size_bytes

    def _upload_file_with_meta(self, local_path: str | Path, remote_path: str) -> dict[str, Any]:
        """Stream a local file via resumable upload and return the verified Drive metadata dict."""
        src = Path(local_path)
        expected_md5, size_bytes = _compute_file_md5_and_size(src)
        with src.open("rb") as fh:

            def _read_chunk(offset: int, length: int) -> bytes:
                fh.seek(offset)
                return fh.read(length)

            return self._upload_resumable(
                remote_path=remote_path,
                total_size=size_bytes,
                expected_md5=expected_md5,
                read_chunk=_read_chunk,
            )

    def upload_file(self, local_path: str | Path, remote_path: str) -> int:
        """Stream a local file to Drive via resumable upload without loading it into RAM."""
        src = Path(local_path)
        size_bytes = src.stat().st_size
        if self.local_only:
            logger.info("[local-only] Skipping Drive API upload_file %s -> %s", src, remote_path)
            return size_bytes
        if self.dry_run:
            logger.info("[dry-run] Skipping Drive API upload_file %s -> %s", src, remote_path)
            return size_bytes
        self._upload_file_with_meta(src, remote_path)
        return size_bytes

    def _verify_download_integrity(
        self,
        meta: dict[str, Any],
        remote_path: str,
        actual_size: int,
        actual_md5: str,
    ) -> None:
        """Verify downloaded bytes against Drive metadata size and MD5 (when present)."""
        if self.cfg.rclone.verify_remote_size and meta.get("size") is not None:
            expected_size = int(meta["size"])
            if actual_size != expected_size:
                raise RuntimeError(
                    f"Download size mismatch for {remote_path}: "
                    f"expected {expected_size}, got {actual_size}"
                )
        if self.cfg.rclone.verify_remote_hash and meta.get("md5Checksum"):
            expected_md5 = str(meta["md5Checksum"]).lower()
            if actual_md5.lower() != expected_md5:
                raise RuntimeError(
                    f"Download MD5 mismatch for {remote_path}: "
                    f"expected {expected_md5}, got {actual_md5}"
                )

    def download_file(self, remote_path: str, local_path: str | Path) -> Path:
        """Stream `GET /files/{id}?alt=media` to a temp file, verify MD5/size, atomically swap."""
        dst = Path(local_path)
        if self.local_only:
            raise RuntimeError(f"Cannot download {remote_path} in local_only mode.")

        meta = self._resolve_existing_file(remote_path)
        if meta is None:
            raise FileNotFoundError(f"Remote file not found on Google Drive: {remote_path}")
        file_id = str(meta["id"])

        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        max_attempts = max(1, int(self.cfg.rclone.retries))
        last_err: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            resp: Any = None
            tmp_path.unlink(missing_ok=True)
            try:
                session = self._get_session()
                self._ensure_valid_credentials(session)
                resp = session.request(
                    "GET",
                    f"{GDRIVE_API_BASE}/files/{file_id}",
                    params={"alt": "media", "supportsAllDrives": "true"},
                    stream=True,
                    timeout=self.timeout_sec,
                )
                status = int(resp.status_code)
                if status != 200:
                    snippet = _response_text_snippet(resp)
                    retry_after = _parse_retry_after(getattr(resp, "headers", None))
                    if status == 401:
                        self._force_refresh_credentials(session)
                    err = _HttpStatusError(
                        status,
                        f"Drive download failed with HTTP {status} for {remote_path}: {snippet}",
                        retry_after=retry_after,
                    )
                    if status not in _RETRYABLE_STATUS_CODES and not _is_rate_limit_403(
                        status, snippet
                    ):
                        raise RuntimeError(str(err))
                    raise err

                md5 = hashlib.md5()
                written = 0
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=_STREAM_IO_CHUNK_SIZE):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        md5.update(chunk)
                        written += len(chunk)

                self._verify_download_integrity(meta, remote_path, written, md5.hexdigest())
                os.replace(tmp_path, dst)
                return dst
            except (_HttpStatusError, requests.RequestException, OSError, RuntimeError) as exc:
                tmp_path.unlink(missing_ok=True)
                last_err = exc
                if isinstance(exc, _HttpStatusError) and (
                    exc.status_code not in _RETRYABLE_STATUS_CODES
                    and not _is_rate_limit_403(exc.status_code, str(exc))
                ):
                    raise RuntimeError(str(exc)) from exc
                if attempt >= max_attempts:
                    break
                ra = exc.retry_after if isinstance(exc, _HttpStatusError) else None
                delay = self._backoff_delay(attempt, retry_after=ra)
                logger.warning(
                    "Drive download attempt %d/%d failed for %s (%s); retrying in %.1fs...",
                    attempt,
                    max_attempts,
                    remote_path,
                    exc,
                    delay,
                )
                self._sleep(delay)
            finally:
                self._close_response(resp)

        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Drive download exhausted {max_attempts} attempts for {remote_path}: {last_err}"
        ) from last_err

    def cat_bytes(self, remote_path: str) -> bytes:
        """Download a remote file into memory via `alt=media` with retries and MD5 verification."""
        if self.local_only:
            raise RuntimeError(f"Cannot read {remote_path} in local_only mode.")

        meta = self._resolve_existing_file(remote_path)
        if meta is None:
            raise FileNotFoundError(f"Remote file not found on Google Drive: {remote_path}")
        file_id = str(meta["id"])

        max_attempts = max(1, int(self.cfg.rclone.retries))
        last_err: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            resp: Any = None
            try:
                session = self._get_session()
                self._ensure_valid_credentials(session)
                resp = session.request(
                    "GET",
                    f"{GDRIVE_API_BASE}/files/{file_id}",
                    params={"alt": "media", "supportsAllDrives": "true"},
                    stream=True,
                    timeout=self.timeout_sec,
                )
                status = int(resp.status_code)
                if status != 200:
                    snippet = _response_text_snippet(resp)
                    retry_after = _parse_retry_after(getattr(resp, "headers", None))
                    if status == 401:
                        self._force_refresh_credentials(session)
                    err = _HttpStatusError(
                        status,
                        f"Drive cat failed with HTTP {status} for {remote_path}: {snippet}",
                        retry_after=retry_after,
                    )
                    if status not in _RETRYABLE_STATUS_CODES and not _is_rate_limit_403(
                        status, snippet
                    ):
                        raise RuntimeError(str(err))
                    raise err

                buf = io.BytesIO()
                md5 = hashlib.md5()
                written = 0
                for chunk in resp.iter_content(chunk_size=_STREAM_IO_CHUNK_SIZE):
                    if not chunk:
                        continue
                    buf.write(chunk)
                    md5.update(chunk)
                    written += len(chunk)

                self._verify_download_integrity(meta, remote_path, written, md5.hexdigest())
                return buf.getvalue()
            except (_HttpStatusError, requests.RequestException, OSError, RuntimeError) as exc:
                last_err = exc
                if attempt >= max_attempts:
                    break
                ra = exc.retry_after if isinstance(exc, _HttpStatusError) else None
                delay = self._backoff_delay(attempt, retry_after=ra)
                logger.warning(
                    "Drive cat attempt %d/%d failed for %s (%s); retrying in %.1fs...",
                    attempt,
                    max_attempts,
                    remote_path,
                    exc,
                    delay,
                )
                self._sleep(delay)
            finally:
                self._close_response(resp)

        raise RuntimeError(
            f"Drive cat exhausted {max_attempts} attempts for {remote_path}: {last_err}"
        ) from last_err

    def _patch_file(
        self,
        file_id: str,
        new_name: str,
        *,
        add_parents: str | None = None,
        remove_parents: str | None = None,
    ) -> dict[str, Any]:
        """Rename (and optionally move across folders) a Drive file by ID."""
        params: dict[str, str] = {"fields": "id,name,parents", "supportsAllDrives": "true"}
        if add_parents:
            params["addParents"] = add_parents
        if remove_parents:
            params["removeParents"] = remove_parents
        resp = self._request_with_retries(
            "PATCH",
            f"{GDRIVE_API_BASE}/files/{file_id}",
            op_label=f"Drive PATCH file {file_id} -> {new_name!r}",
            params=params,
            json={"name": new_name},
            expected_statuses=frozenset({200}),
        )
        try:
            return dict(resp.json())
        finally:
            self._close_response(resp)

    def _delete_file_by_id(self, file_id: str, label: str = "") -> None:
        """Permanently delete a Drive file by ID (treats 404 as already removed)."""
        resp = self._request_with_retries(
            "DELETE",
            f"{GDRIVE_API_BASE}/files/{file_id}",
            op_label=f"Drive DELETE {label or file_id}",
            params={"supportsAllDrives": "true"},
            expected_statuses=frozenset({200, 204, 404}),
        )
        self._close_response(resp)

    def copyto(self, src: str, dst: str, checksum: bool = True) -> None:
        """Copy between a local file and a Drive path (direction inferred automatically)."""
        if self.local_only:
            logger.info("[local-only] Skipping Drive API copyto %s -> %s", src, dst)
            return
        if self.dry_run:
            logger.info("[dry-run] Skipping Drive API copyto %s -> %s", src, dst)
            return
        if ":" not in src and Path(src).is_file():
            self.upload_file(src, dst)
        else:
            self.download_file(src, dst)

    def moveto(self, src: str, dst: str) -> None:
        """Rename/move a file inside Google Drive via `PATCH /drive/v3/files/{id}`."""
        if self.local_only or self.dry_run:
            logger.info("Skipping Drive API moveto %s -> %s", src, dst)
            return
        src_parts, src_name = self._split_remote_path(src)
        dst_parts, dst_name = self._split_remote_path(dst)
        if not src_name or not dst_name:
            raise ValueError(f"Invalid moveto paths: src={src!r}, dst={dst!r}")

        src_parent = self._resolve_folder(src_parts, create=False)
        if src_parent is None:
            raise FileNotFoundError(f"Source parent folder missing for {src!r}")
        src_files = self._list_files_in_folder(src_parent, src_name, exclude_folders=True)
        if not src_files:
            raise FileNotFoundError(f"Source file not found on Google Drive: {src!r}")
        src_id = str(_pick_latest_file(src_files)["id"])

        dst_parent = self._resolve_folder(dst_parts, create=True)
        if dst_parent is None:
            raise RuntimeError(f"Failed to resolve destination folder for {dst!r}")

        dst_existing = self._list_files_in_folder(dst_parent, dst_name, exclude_folders=True)
        for entry in dst_existing:
            entry_id = str(entry["id"])
            if entry_id != src_id:
                self._delete_file_by_id(entry_id, label=dst)

        if src_parent != dst_parent:
            self._patch_file(
                src_id,
                dst_name,
                add_parents=dst_parent,
                remove_parents=src_parent,
            )
        else:
            self._patch_file(src_id, dst_name)

    def deletefile(self, remote_path: str) -> None:
        """Delete all non-trashed files matching `remote_path` (handles duplicate names)."""
        if self.local_only or self.dry_run:
            logger.info("Skipping Drive API deletefile %s", remote_path)
            return
        folder_parts, filename = self._split_remote_path(remote_path)
        if not filename:
            return
        parent_id = self._resolve_folder(folder_parts, create=False)
        if parent_id is None:
            return
        files = self._list_files_in_folder(parent_id, filename, exclude_folders=True)
        for entry in files:
            self._delete_file_by_id(str(entry["id"]), label=remote_path)

    def list_remote_files(self, remote_dir: str, suffix: str = "") -> list[dict[str, Any]]:
        """List all non-trashed files in `remote_dir` via paginated Drive API v3 `files.list`."""
        if self.local_only:
            return []
        rel = extract_remote_relpath(remote_dir)
        parts = [seg for seg in rel.split("/") if seg]
        parent_id = self._resolve_folder(parts, create=False, retry_403=True)
        if parent_id is None:
            return []

        query = (
            f"'{_escape_drive_query_value(parent_id)}' in parents "
            f"and mimeType!='{GDRIVE_FOLDER_MIME}' and trashed=false"
        )
        results: list[dict[str, Any]] = []
        base = remote_dir.rstrip("/")
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "q": query,
                "fields": "nextPageToken,files(id,name,size,md5Checksum,modifiedTime)",
                "pageSize": 1000,
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if page_token:
                params["pageToken"] = page_token
            resp = self._request_with_retries(
                "GET",
                f"{GDRIVE_API_BASE}/files",
                op_label=f"Drive list_remote_files {remote_dir}",
                params=params,
                expected_statuses=frozenset({200}),
                retry_403=True,
            )
            try:
                payload = resp.json()
            finally:
                self._close_response(resp)
            if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
                raise RuntimeError(
                    f"Unexpected Drive API files.list payload for {remote_dir}: {payload!r}"
                )
            for entry in payload["files"]:
                name = str(entry.get("name") or "")
                if not name or (suffix and not name.endswith(suffix)):
                    continue
                full = f"{base}{name}" if base.endswith(":") else f"{base}/{name}"
                results.append(
                    {
                        "id": str(entry.get("id") or ""),
                        "name": name,
                        "size": int(entry.get("size", 0) or 0),
                        "remote_path": full,
                    }
                )
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        results.sort(key=lambda item: item["name"])
        return results

    @contextlib.contextmanager
    def open_remote_stream(self, remote_path: str) -> Any:
        """Yield a buffered file-like stream reading `GET /files/{id}?alt=media` zero-disk."""
        if self.local_only:
            raise RuntimeError(f"Cannot stream {remote_path} in local_only mode.")

        meta = self._resolve_existing_file(remote_path, retry_403=True)
        if meta is None:
            raise FileNotFoundError(f"Remote file not found on Google Drive: {remote_path}")
        file_id = str(meta["id"])

        session = self._get_session()
        self._ensure_valid_credentials(session)
        resp = session.request(
            "GET",
            f"{GDRIVE_API_BASE}/files/{file_id}",
            params={"alt": "media", "supportsAllDrives": "true"},
            stream=True,
            timeout=self.timeout_sec,
        )
        status = int(resp.status_code)
        if status != 200:
            snippet = _response_text_snippet(resp)
            self._close_response(resp)
            if status == 401:
                self._force_refresh_credentials(session)
            raise RuntimeError(
                f"Drive open_remote_stream failed with HTTP {status} for {remote_path}: {snippet}"
            )

        class _ChunkedRawReader(io.RawIOBase):
            def __init__(self, chunk_iter: Any) -> None:
                self._iter = iter(chunk_iter)
                self._buf = bytearray()

            def readable(self) -> bool:
                return True

            def readinto(self, b: Any) -> int:
                view = memoryview(b).cast("B")
                need = len(view)
                if need == 0:
                    return 0
                while len(self._buf) == 0:
                    try:
                        chunk = next(self._iter)
                    except StopIteration:
                        return 0
                    if chunk:
                        self._buf.extend(chunk)
                take = min(need, len(self._buf))
                view[:take] = self._buf[:take]
                del self._buf[:take]
                return take

        raw_reader = _ChunkedRawReader(resp.iter_content(chunk_size=_STREAM_IO_CHUNK_SIZE))
        buffered = io.BufferedReader(raw_reader, buffer_size=_STREAM_IO_CHUNK_SIZE)
        try:
            yield buffered
        finally:
            try:
                buffered.close()
            finally:
                self._close_response(resp)

    def push_remote_state(self, state_db: PipelineStateDB) -> bool:
        """Atomically back up gzipped `state.db.gz` to Drive (`.tmp` -> rotate `.bak` -> `.gz`).

        Sequence:
          1. `state_db.create_gzipped_snapshot(state.snapshot.db, state.snapshot.db.gz, level=6)`.
          2. Upload gzipped snapshot to `<state_dir>/state.db.gz.tmp` (with size/MD5 check).
          3. If `<state_dir>/state.db.gz` exists (newest `modifiedTime` if duplicates):
             delete any existing `state.db.gz.bak` file(s) and
             `PATCH state.db.gz -> state.db.gz.bak`.
          4. `PATCH state.db.gz.tmp -> state.db.gz`.
          5. Always delete local temporary snapshot files.
        """
        if self.local_only or self.dry_run:
            logger.info(
                "Skipping push_remote_state (local_only=%s, dry_run=%s).",
                self.local_only,
                self.dry_run,
            )
            return False

        snapshot_path = self.cfg.state_snapshot_path
        gz_path = self.cfg.state_snapshot_gz_path
        remote_tmp = self.remote_state_path("state.db.gz.tmp")
        remote_cur = self.remote_state_path("state.db.gz")

        with self._state_push_lock:
            try:
                state_db.create_gzipped_snapshot(
                    snapshot_path,
                    gz_path,
                    compresslevel=self.cfg.state_sync.gzip_level,
                )
                gz_mb = gz_path.stat().st_size / (1024**2)
                tmp_meta = self._upload_file_with_meta(gz_path, remote_tmp)
                tmp_id = str(tmp_meta["id"])

                state_parts, _ = self._split_remote_path(remote_cur)
                state_folder_id = self._resolve_folder(state_parts, create=True)
                if state_folder_id is None:
                    raise RuntimeError(f"Failed to resolve remote state folder for {remote_cur!r}")

                cur_files = self._list_files_in_folder(
                    state_folder_id, "state.db.gz", exclude_folders=True
                )
                if cur_files:
                    cur_entry = _pick_latest_file(cur_files)
                    cur_id = str(cur_entry["id"])
                    bak_files = self._list_files_in_folder(
                        state_folder_id, "state.db.gz.bak", exclude_folders=True
                    )
                    for bak_entry in bak_files:
                        bak_id = str(bak_entry["id"])
                        if bak_id != cur_id:
                            self._delete_file_by_id(bak_id, label="state.db.gz.bak")
                    self._patch_file(cur_id, "state.db.gz.bak")

                self._patch_file(tmp_id, "state.db.gz")
                logger.info(
                    "Atomically backed up state.db.gz (%.2f MB) via Drive API -> %s "
                    "(previous -> state.db.gz.bak)",
                    gz_mb,
                    remote_cur,
                )
                return True
            finally:
                snapshot_path.unlink(missing_ok=True)
                gz_path.unlink(missing_ok=True)


def create_uploader(
    cfg: PipelineConfig,
    dry_run: bool = False,
    local_only: bool = False,
    **kwargs: Any,
) -> RcloneRcatUploader | GDriveAPIUploader:
    """Instantiate the configured upload backend (`rclone` or `gdrive_api`)."""
    backend = str(cfg.rclone.backend).strip().lower()
    if backend == "rclone":
        return RcloneRcatUploader(cfg, dry_run=dry_run, local_only=local_only, **kwargs)
    if backend == "gdrive_api":
        return GDriveAPIUploader(cfg, dry_run=dry_run, local_only=local_only, **kwargs)
    raise ValueError(
        f"Unsupported upload backend '{cfg.rclone.backend}'; expected 'rclone' or 'gdrive_api'."
    )
