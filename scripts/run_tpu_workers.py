#!/usr/bin/env python3
"""Multi-chip PyTorch/XLA (`xmp.spawn`) launcher for Kaggle TPU v5e-8 (8 chips x 16 GiB HBM)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

# Configure PJRT & HF Xet before importing torch_xla (never touch XLA device in parent process!)
os.environ.setdefault("PJRT_DEVICE", "TPU")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fp8_pipeline.config import PipelineConfig, load_config  # noqa: E402
from fp8_pipeline.orchestrator import merge_worker_states, run_streaming_pipeline  # noqa: E402
from fp8_pipeline.sources import (  # noqa: E402
    build_danbooru_index_parquet,
    compute_danbooru_global_stats,
)
from fp8_pipeline.uploader import DailyUploadLimitReachedError, create_uploader  # noqa: E402

logger = logging.getLogger(__name__)


def _prewarm_shared_artifacts(
    cfg: PipelineConfig,
    *,
    pool: str,
    sync_state: bool,
    dry_run: bool,
    local_only: bool,
) -> None:
    """Download/build shared read-only caches ONCE before forking N TPU worker processes.

    Prevents 8 forked TPU processes from redundantly downloading `dino_pca.pt`, `state.db.gz`,
    `posts-snapshot.parquet` (4 GB), or rebuilding `danbooru_index_<pool>.parquet` simultaneously.
    """
    cfg.env.state_dir.mkdir(parents=True, exist_ok=True)
    uploader = create_uploader(cfg, dry_run=dry_run, local_only=local_only)
    try:
        if sync_state and not local_only and not dry_run:
            uploader.pull_remote_state(force=True)

        pools = ["base", "golden"] if pool == "both" else [pool]
        mix = cfg.raw.get("dataset_mix") or {}
        for cur_pool in pools:
            pool_cfg = mix.get(f"{cur_pool}_pool") or {}
            srcs = pool_cfg.get("sources") or {}
            danbooru_key = "danbooru2026" if cur_pool == "base" else "danbooru2026_top"
            dc = srcs.get(danbooru_key)
            if not dc:
                continue
            index_path = cfg.env.state_dir / f"danbooru_index_{cur_pool}.parquet"
            if not (index_path.is_file() and index_path.stat().st_size > 0):
                from huggingface_hub import hf_hub_download

                meta_local = Path(
                    hf_hub_download(
                        repo_id=dc["repo_id"],
                        filename=dc["metadata_file"],
                        repo_type="dataset",
                        token=cfg.env.hf_token,
                    )
                )
                logger.info(
                    "Pre-building shared %s index %s before spawning TPU workers...",
                    danbooru_key,
                    index_path,
                )
                build_danbooru_index_parquet(
                    parquet_path=meta_local,
                    index_output_path=index_path,
                    min_short_side=int(pool_cfg["resolution"]),
                    min_file_bytes=cfg.filters.min_file_bytes,
                    max_aspect_ratio=cfg.filters.max_aspect_ratio,
                    target_buckets=None,
                )
            stats_path = index_path.with_name(f"{index_path.stem}_global_stats.json")
            remote_stats = f"{stats_path.name}.gz"
            if sync_state and not stats_path.is_file() and hasattr(uploader, "pull_state_artifact"):
                uploader.pull_state_artifact(remote_stats, stats_path, gunzip=True)
            compute_danbooru_global_stats(
                index_parquet_path=index_path,
                filter_cfg=cfg.filters,
                cache_path=stats_path,
            )
    finally:
        if hasattr(uploader, "close"):
            uploader.close()


def _tpu_worker_fn(index: int, params: dict[str, Any]) -> None:
    """Entrypoint executed inside each `xmp.spawn` child process mapped to 1 TPU core."""
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s | [tpu-w{int(params['worker_offset']) + index:02d}] "
        "%(levelname)s | %(name)s | %(message)s",
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(Path(params["config"]))
    global_worker_id = int(params["worker_offset"]) + int(index)
    total_workers = int(params["total_workers"])
    try:
        summary = run_streaming_pipeline(
            cfg=cfg,
            pool=str(params["pool"]),
            max_samples=params["max_samples"],
            synthetic_samples=params["synthetic_samples"],
            device="xla",
            dry_run=bool(params["dry_run"]),
            local_only=bool(params["local_only"]),
            flush_tail_on_shutdown=params["flush_tail_on_shutdown"],
            sync_state=params["sync_state"],
            worker_id=global_worker_id,
            num_workers=total_workers,
        )
        logger.info(
            "TPU worker %d/%d finished: 512px=%d, 1024px=%d, shards=%d, elapsed=%.1fs",
            global_worker_id,
            total_workers,
            summary.samples_encoded_512,
            summary.samples_encoded_1024,
            len(summary.uploaded_shards),
            summary.elapsed_sec,
        )
    except DailyUploadLimitReachedError as exc:
        logger.warning(
            "TPU worker %d/%d hit its daily upload cap cleanly (%s).",
            global_worker_id,
            total_workers,
            exc,
        )


def main() -> int:
    """CLI entrypoint for launching N parallel TPU v5e-8 workers via `xmp.spawn`."""
    parser = argparse.ArgumentParser(
        description="Run N parallel Zero-Disk FP8 dataset workers on Kaggle TPU v5e-8."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config_kaggle_tpu_v5e8_10m.yaml"),
        help="Path to TPU pipeline config YAML.",
    )
    parser.add_argument(
        "--pool",
        choices=("base", "golden", "both"),
        default="base",
        help="Target pool (recommended: base for 16 GiB HBM TPU v5e-8).",
    )
    parser.add_argument(
        "--local-chips",
        type=int,
        default=8,
        help="Number of TPU chips to spawn locally on this VM (default: 8 for TPU v5e-8).",
    )
    parser.add_argument(
        "--worker-offset",
        type=int,
        default=0,
        help="Starting global worker ID for this TPU VM (default: 0).",
    )
    parser.add_argument(
        "--total-workers",
        type=int,
        default=None,
        help="Total global workers across all machines (defaults to worker-offset + local-chips).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional per-chip cap on ingested images.",
    )
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=None,
        help="Optional per-chip synthetic smoke test count.",
    )
    parser.add_argument(
        "--sync-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable remote state sync before start and during/after run (default: enabled).",
    )
    parser.add_argument(
        "--flush-tail-on-shutdown",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Flush or discard partial tail shards on graceful shutdown.",
    )
    parser.add_argument(
        "--merge-on-exit",
        action="store_true",
        help="Consolidate all remote state_w*.db.gz into shared state.db.gz after workers exit.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Dry-run without uploading.")
    parser.add_argument("--local-only", action="store_true", help="Skip remote uploads.")
    args = parser.parse_args()

    if args.local_chips < 1:
        parser.error("--local-chips must be >= 1.")
    if args.worker_offset < 0:
        parser.error("--worker-offset must be >= 0.")
    total_workers = (
        int(args.total_workers)
        if args.total_workers is not None
        else int(args.worker_offset) + int(args.local_chips)
    )
    if args.worker_offset + args.local_chips > total_workers:
        parser.error("--worker-offset + --local-chips cannot exceed --total-workers.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | [tpu-main] %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)

    if args.synthetic_samples is None:
        _prewarm_shared_artifacts(
            cfg,
            pool=args.pool,
            sync_state=bool(args.sync_state),
            dry_run=bool(args.dry_run),
            local_only=bool(args.local_only),
        )

    import torch_xla.distributed.xla_multiprocessing as xmp

    params = {
        "config": str(args.config),
        "pool": args.pool,
        "worker_offset": int(args.worker_offset),
        "total_workers": total_workers,
        "max_samples": args.max_samples,
        "synthetic_samples": args.synthetic_samples,
        "dry_run": bool(args.dry_run),
        "local_only": bool(args.local_only),
        "flush_tail_on_shutdown": args.flush_tail_on_shutdown,
        "sync_state": bool(args.sync_state),
    }
    logger.info(
        "Spawning %d TPU workers (global IDs %d..%d / %d) via xmp.spawn(start_method='fork')...",
        args.local_chips,
        args.worker_offset,
        args.worker_offset + args.local_chips - 1,
        total_workers,
    )
    xmp.spawn(_tpu_worker_fn, args=(params,), nprocs=int(args.local_chips), start_method="fork")

    if args.merge_on_exit:
        merged = merge_worker_states(
            cfg=cfg,
            sync_state=bool(args.sync_state),
            dry_run=bool(args.dry_run),
            local_only=bool(args.local_only),
        )
        logger.info(
            "Auto-merged worker states into %s: workers=%d, shards_added=%d, pushed=%s",
            merged["state_db_path"],
            len(merged["merged_workers"]),
            merged["shards_added"],
            merged["pushed_remote"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
