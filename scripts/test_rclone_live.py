#!/usr/bin/env python3
"""Live Google Drive smoke test for Zero-Disk `rclone rcat --size`, `lsjson`, `cat`, and delete."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fp8_pipeline.config import PipelineConfig, load_config  # noqa: E402
from fp8_pipeline.uploader import (  # noqa: E402
    RcloneRcatUploader,
    build_rclone_lsjson_cmd,
    normalize_rclone_target,
)

logger = logging.getLogger(__name__)


def run_live_rclone_smoke_test(
    cfg: PipelineConfig,
    size_bytes: int = 1024 * 1024,
    remote_filename: str = "_smoke_test.bin",
    uploader: RcloneRcatUploader | None = None,
) -> dict[str, Any]:
    """Upload random in-memory bytes via `rclone rcat`, verify size & SHA-256 via `cat`, delete.

    Args:
        cfg: Loaded pipeline configuration containing `rclone_remote`.
        size_bytes: Payload size in bytes (default: 1 MiB).
        remote_filename: Target temporary filename under `<RCLONE_REMOTE>`.
        uploader: Optional injected `RcloneRcatUploader` (for unit tests).

    Returns:
        Dict with verified remote path, size, SHA-256, round-trip status, deletion flag & elapsed.
    """
    t0 = time.monotonic()
    up = uploader or RcloneRcatUploader(cfg, dry_run=False, local_only=False)
    remote_path = normalize_rclone_target(cfg.env.rclone_remote, remote_filename)

    payload = os.urandom(size_bytes)
    buf = io.BytesIO(payload)
    expected_sha256 = hashlib.sha256(payload).hexdigest()

    uploaded = False
    deleted = False
    remote_size = -1
    cat_sha256 = ""

    try:
        logger.info("Uploading %d random bytes via rclone rcat -> %s", size_bytes, remote_path)
        up.upload_bytes(buf, remote_path)
        uploaded = True

        # Explicit `rclone lsjson --files-only` size verification
        ls_cmd = build_rclone_lsjson_cmd(remote_path, with_hash=False)
        proc = up._run(ls_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"rclone lsjson failed (rc={proc.returncode}): {proc.stderr}")
        entries = json.loads(proc.stdout or "[]")
        if not isinstance(entries, list) or not entries:
            raise RuntimeError(f"Remote smoke test file missing in lsjson: {remote_path}")
        remote_size = int(entries[0].get("Size", -1))
        if remote_size != size_bytes:
            raise RuntimeError(
                f"Remote size mismatch for {remote_path}: expected {size_bytes}, got {remote_size}"
            )

        # Download back into memory via `rclone cat` and compare SHA-256
        logger.info("Reading back %s via rclone cat to verify SHA-256...", remote_path)
        downloaded = up.cat_bytes(remote_path)
        cat_sha256 = hashlib.sha256(downloaded).hexdigest()
        if cat_sha256 != expected_sha256:
            raise RuntimeError(
                f"Round-trip SHA-256 mismatch for {remote_path}: "
                f"expected {expected_sha256}, got {cat_sha256}"
            )
    finally:
        buf.close()
        if uploaded:
            logger.info("Deleting remote smoke test file %s via rclone deletefile...", remote_path)
            try:
                up.deletefile(remote_path)
                deleted = True
            except Exception as del_exc:
                logger.error("Failed to delete %s: %s", remote_path, del_exc)
                if cat_sha256 == expected_sha256:
                    raise

    return {
        "remote_path": remote_path,
        "size_bytes": size_bytes,
        "remote_size": remote_size,
        "expected_sha256": expected_sha256,
        "cat_sha256": cat_sha256,
        "roundtrip_match": cat_sha256 == expected_sha256,
        "deleted": deleted,
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }


def main() -> int:
    """CLI entrypoint for live Google Drive `rclone rcat` round-trip verification."""
    parser = argparse.ArgumentParser(
        description="Live Google Drive smoke test: 1 MB rclone rcat -> lsjson -> cat SHA-256 -> rm."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"), help="Path to pipeline config YAML."
    )
    parser.add_argument(
        "--size-bytes",
        type=int,
        default=1024 * 1024,
        help="Random test payload size in bytes (default: 1048576 = 1 MiB).",
    )
    parser.add_argument(
        "--remote-filename",
        default="_smoke_test.bin",
        help="Temporary remote filename under <RCLONE_REMOTE>.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cfg = load_config(args.config)
    try:
        report = run_live_rclone_smoke_test(
            cfg=cfg,
            size_bytes=args.size_bytes,
            remote_filename=args.remote_filename,
        )
    except (RuntimeError, subprocess.SubprocessError) as exc:
        logger.error("Live rclone smoke test FAILED: %s", exc)
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
