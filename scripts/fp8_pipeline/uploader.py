"""Zero-Disk `rclone rcat --size` uploader with remote size verification and 700 GB/day guard."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import PipelineConfig
from .state import PipelineStateDB

logger = logging.getLogger(__name__)


class DailyUploadLimitReachedError(RuntimeError):
    """Raised when uploading the next shard would exceed the 700 GB/day Google Drive guard."""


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


class RcloneRcatUploader:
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
        if not local_only and runner is subprocess.run and shutil.which("rclone") is None:
            raise RuntimeError("`rclone` executable not found on PATH.")

    def remote_shard_path(self, shard_name: str, resolution_tier: int) -> str:
        """Return full remote path `<RCLONE_REMOTE>/shards_{512|1024}/<shard_name>`."""
        subdir = (
            self.cfg.rclone.shards_1024_subdir
            if resolution_tier == 1024
            else self.cfg.rclone.shards_512_subdir
        )
        return normalize_rclone_target(self.cfg.env.rclone_remote, f"{subdir}/{shard_name}")

    def remote_metadata_part_path(self, part_name: str) -> str:
        """Return full remote path `<RCLONE_REMOTE>/metadata/<part_name>`."""
        return normalize_rclone_target(
            self.cfg.env.rclone_remote, f"{self.cfg.rclone.metadata_subdir}/{part_name}"
        )

    def remote_state_path(self, filename: str) -> str:
        """Return full remote path `<RCLONE_REMOTE>/state/<filename>`."""
        return normalize_rclone_target(
            self.cfg.env.rclone_remote, f"{self.cfg.state_sync.remote_state_subdir}/{filename}"
        )

    def remote_pca_path(self) -> str:
        """Return full remote path `<RCLONE_REMOTE>/<pca.remote_subpath>`."""
        subpath = str(self.cfg.raw.get("pca", {}).get("remote_subpath", "dino_pca.pt"))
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

    def deletefile(self, remote_path: str) -> None:
        """Delete a single remote file via `rclone deletefile`."""
        if self.local_only:
            logger.info("[local-only] Skipping rclone deletefile %s", remote_path)
            return
        cmd = build_rclone_deletefile_cmd(remote_path, dry_run=self.dry_run)
        self._run_with_retries(cmd, f"rclone deletefile {remote_path}", text=True)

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

        # 1. Restore state.db (primary -> fallback state.db.bak)
        local_db = self.cfg.state_db_path
        if force or not local_db.is_file():
            remote_primary = self.remote_state_path("state.db")
            remote_bak = self.remote_state_path("state.db.bak")
            chosen_remote: str | None = None
            chosen_label: str | None = None
            if self.remote_exists(remote_primary):
                chosen_remote = remote_primary
                chosen_label = "state.db"
            elif self.remote_exists(remote_bak):
                chosen_remote = remote_bak
                chosen_label = "state.db.bak"

            if chosen_remote is not None:
                tmp_pull = local_db.with_suffix(".db.pull.tmp")
                tmp_pull.unlink(missing_ok=True)
                try:
                    self.copyto(chosen_remote, str(tmp_pull), checksum=True)
                    # Remove any stale WAL/SHM sidecars before swapping in the fresh snapshot
                    for suffix in ("-wal", "-shm"):
                        Path(f"{local_db}{suffix}").unlink(missing_ok=True)
                    tmp_pull.replace(local_db)
                    result["state_db_source"] = chosen_label
                    logger.info("Restored %s from %s -> %s", chosen_label, chosen_remote, local_db)
                finally:
                    tmp_pull.unlink(missing_ok=True)
            else:
                logger.info(
                    "No remote state.db or state.db.bak found under %s; starting fresh.",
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
                    self.copyto(remote_pca, str(tmp_pca), checksum=True)
                    tmp_pca.replace(local_pca)
                    result["dino_pca_restored"] = True
                    logger.info("Restored dino_pca.pt from %s -> %s", remote_pca, local_pca)
                finally:
                    tmp_pca.unlink(missing_ok=True)
            else:
                logger.info("No remote dino_pca.pt found at %s.", remote_pca)

        return result

    def push_remote_state(self, state_db: PipelineStateDB) -> bool:
        """Create a consistent SQLite snapshot and atomically rotate it on remote storage.

        Sequence:
          1. `state_db.create_snapshot(pipeline_state/state.snapshot.db)` via `sqlite3.backup()`.
          2. `rclone copyto --checksum state.snapshot.db <remote>/state/state.db.new`.
          3. If `<remote>/state/state.db` exists: `rclone moveto state.db -> state.db.bak`.
          4. `rclone moveto state.db.new -> state.db`.
          5. Always delete local `state.snapshot.db`.
        """
        if self.local_only or self.dry_run:
            logger.info(
                "Skipping push_remote_state (local_only=%s, dry_run=%s).",
                self.local_only,
                self.dry_run,
            )
            return False

        snapshot_path = self.cfg.state_snapshot_path
        remote_new = self.remote_state_path("state.db.new")
        remote_cur = self.remote_state_path("state.db")
        remote_bak = self.remote_state_path("state.db.bak")

        try:
            state_db.create_snapshot(snapshot_path)
            self.copyto(str(snapshot_path), remote_new, checksum=True)
            if self.remote_exists(remote_cur):
                self.moveto(remote_cur, remote_bak)
            self.moveto(remote_new, remote_cur)
            logger.info(
                "Atomically backed up state.db -> %s (previous -> state.db.bak)", remote_cur
            )
            return True
        finally:
            snapshot_path.unlink(missing_ok=True)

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

    def upload_bytes(self, data: bytes | io.BytesIO, remote_path: str) -> int:
        """Stream in-memory bytes directly to `remote_path` via `rclone rcat --size` with retries.

        Retries up to `cfg.rclone.retries` (default 5) times with exponential backoff using the
        exact same in-memory buffer, then verifies remote size + SHA-256 via `rclone lsjson`.
        """
        payload = data.getvalue() if isinstance(data, io.BytesIO) else bytes(data)
        size_bytes = len(payload)
        expected_sha256 = hashlib.sha256(payload).hexdigest()
        expected_md5 = hashlib.md5(payload).hexdigest()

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

    def upload_shard_and_metadata(
        self,
        shard_name: str,
        resolution_tier: int,
        tar_buffer: io.BytesIO,
        metadata_part_name: str,
        metadata_parquet_bytes: bytes,
        state_db: PipelineStateDB,
    ) -> tuple[str, str]:
        """Verify 700 GB/day quota and upload both `.tar` shard and `metadata/part_*.parquet`.

        Returns:
            Tuple of `(remote_tar_path, remote_metadata_path)`.
        """
        tar_size = len(tar_buffer.getbuffer())
        meta_size = len(metadata_parquet_bytes)
        total_bytes = tar_size + meta_size

        if not state_db.can_upload_today(total_bytes, self.cfg.rclone.daily_upload_limit_bytes):
            used_gb = state_db.get_daily_uploaded_bytes() / (1024**3)
            raise DailyUploadLimitReachedError(
                f"Daily upload limit reached ({used_gb:.2f} GB used / "
                f"{self.cfg.rclone.daily_upload_limit_gb:.1f} GB cap). "
                "Resume tomorrow — state.db holds the exact committed state."
            )

        remote_tar = self.remote_shard_path(shard_name, resolution_tier)
        remote_meta = self.remote_metadata_part_path(metadata_part_name)

        self.upload_bytes(tar_buffer, remote_tar)
        self.upload_bytes(metadata_parquet_bytes, remote_meta)
        return remote_tar, remote_meta

    def upload_local_file_via_rcat(self, local_path: Path, remote_subpath: str) -> str:
        """Stream a small persistent file (e.g. `dino_pca.pt`) to cloud via `rclone rcat --size`."""
        dst = normalize_rclone_target(self.cfg.env.rclone_remote, remote_subpath)
        self.upload_bytes(local_path.read_bytes(), dst)
        return dst
