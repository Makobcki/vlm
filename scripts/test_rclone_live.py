#!/usr/bin/env python3
"""Live Google Drive round-trip smoke test using the configured uploader backend."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fp8_pipeline.config import PipelineConfig, load_config  # noqa: E402
from fp8_pipeline.uploader import (  # noqa: E402
    GDriveAPIUploader,
    RcloneRcatUploader,
    create_uploader,
)

logger = logging.getLogger(__name__)
DEFAULT_SMOKE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MiB (exercises multi-chunk 16 MiB upload)


def _hash_file(path: Path) -> tuple[int, str, str]:
    """Stream-compute `(size_bytes, md5_hex, sha256_hex)` for a local file."""
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            md5.update(chunk)
            sha256.update(chunk)
            total += len(chunk)
    return total, md5.hexdigest(), sha256.hexdigest()


def run_live_rclone_smoke_test(
    cfg: PipelineConfig,
    size_bytes: int = DEFAULT_SMOKE_SIZE_BYTES,
    remote_filename: str = "_smoke_test.bin",
    uploader: RcloneRcatUploader | GDriveAPIUploader | None = None,
) -> dict[str, Any]:
    """Upload random bytes via configured uploader, check exists/download/MD5, delete, check gone.

    Args:
        cfg: Loaded pipeline configuration specifying `rclone.backend` and `rclone_remote`.
        size_bytes: Payload size in bytes (default: 20 MiB to exercise multi-chunk upload).
        remote_filename: Target temporary filename under the configured remote root.
        uploader: Optional injected uploader instance (for unit tests).

    Returns:
        Dict with verified remote path, backend, size, MD5/SHA-256, existence & deletion flags.
    """
    t0 = time.monotonic()
    if int(size_bytes) <= 0:
        raise ValueError(f"size_bytes must be > 0, got {size_bytes}")
    size_bytes = int(size_bytes)
    up = uploader or create_uploader(cfg, dry_run=False, local_only=False)
    remote_path = up.remote_path(remote_filename)

    payload = os.urandom(size_bytes)
    buf = io.BytesIO(payload)
    expected_md5 = hashlib.md5(payload).hexdigest()
    expected_sha256 = hashlib.sha256(payload).hexdigest()
    del payload

    upload_attempted = False
    uploaded = False
    deleted = False
    exists_before_delete = False
    exists_after_delete = True
    download_size = -1
    download_md5 = ""
    download_sha256 = ""

    try:
        logger.info(
            "Uploading %d random bytes (backend=%s) -> %s",
            size_bytes,
            cfg.rclone.backend,
            remote_path,
        )
        upload_attempted = True
        up.upload_bytes(buf, remote_path)
        uploaded = True
        buf.close()

        exists_before_delete = up.remote_exists(remote_path)
        if not exists_before_delete:
            raise RuntimeError(
                f"remote_exists returned False immediately after upload: {remote_path}"
            )

        with tempfile.TemporaryDirectory(prefix="udit_smoke_") as tmpdir:
            local_dl = Path(tmpdir) / Path(remote_filename).name
            logger.info("Downloading %s -> %s to verify MD5/SHA-256...", remote_path, local_dl)
            up.download_file(remote_path, local_dl)
            download_size, download_md5, download_sha256 = _hash_file(local_dl)

        if download_size != size_bytes:
            raise RuntimeError(
                f"Downloaded size mismatch for {remote_path}: "
                f"expected {size_bytes}, got {download_size}"
            )
        if download_md5 != expected_md5:
            raise RuntimeError(
                f"Round-trip MD5 mismatch for {remote_path}: "
                f"expected {expected_md5}, got {download_md5}"
            )
        if download_sha256 != expected_sha256:
            raise RuntimeError(
                f"Round-trip SHA-256 mismatch for {remote_path}: "
                f"expected {expected_sha256}, got {download_sha256}"
            )
    finally:
        if not buf.closed:
            buf.close()
        if uploaded:
            logger.info("Deleting remote smoke test file %s...", remote_path)
            try:
                up.deletefile(remote_path)
                exists_after_delete = up.remote_exists(remote_path)
                if exists_after_delete:
                    raise RuntimeError(
                        f"remote_exists returned True after deletefile for {remote_path}"
                    )
                deleted = True
            except Exception as del_exc:
                logger.error("Failed to delete/verify deletion of %s: %s", remote_path, del_exc)
                if download_md5 == expected_md5 and download_sha256 == expected_sha256:
                    raise
        elif upload_attempted:
            try:
                if up.remote_exists(remote_path):
                    logger.warning(
                        "Cleaning up orphaned remote smoke test file %s after upload failure...",
                        remote_path,
                    )
                    up.deletefile(remote_path)
            except Exception as cleanup_exc:
                logger.warning(
                    "Best-effort cleanup of %s after failed upload also failed: %s",
                    remote_path,
                    cleanup_exc,
                )

    return {
        "backend": cfg.rclone.backend,
        "remote_path": remote_path,
        "size_bytes": size_bytes,
        "remote_size": download_size,
        "expected_md5": expected_md5,
        "download_md5": download_md5,
        "expected_sha256": expected_sha256,
        "cat_sha256": download_sha256,
        "exists_before_delete": exists_before_delete,
        "roundtrip_match": (
            download_size == size_bytes
            and download_md5 == expected_md5
            and download_sha256 == expected_sha256
        ),
        "deleted": deleted,
        "exists_after_delete": exists_after_delete,
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }


def main() -> int:
    """CLI entrypoint for live Google Drive uploader round-trip verification."""
    parser = argparse.ArgumentParser(
        description=(
            "Live Google Drive smoke test using the configured uploader backend: "
            "upload -> remote_exists -> download + MD5 -> delete -> not exists."
        )
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"), help="Path to pipeline config YAML."
    )
    parser.add_argument(
        "--size-bytes",
        type=int,
        default=DEFAULT_SMOKE_SIZE_BYTES,
        help="Random test payload size in bytes (default: 20971520 = 20 MiB).",
    )
    parser.add_argument(
        "--remote-filename",
        default="_smoke_test.bin",
        help="Temporary remote filename under the configured remote root.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    if args.size_bytes <= 0:
        logger.error("--size-bytes must be > 0, got %d", args.size_bytes)
        return 1
    cfg = load_config(args.config)
    try:
        report = run_live_rclone_smoke_test(
            cfg=cfg,
            size_bytes=args.size_bytes,
            remote_filename=args.remote_filename,
        )
    except (RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        logger.error("Live uploader smoke test FAILED: %s", exc)
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
