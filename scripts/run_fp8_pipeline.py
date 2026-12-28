#!/usr/bin/env python3
"""Main CLI entrypoint for the Zero-Disk streaming FP8 dataset preparation pipeline (2026)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Avoid multi-bucket CUDA caching allocator fragmentation across 8 AR shapes on 40 GB A100,
# maximize HF Xet download bandwidth, and persist TorchInductor FX graph cache across restarts.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fp8_pipeline.config import load_config  # noqa: E402
from fp8_pipeline.device import resolve_backend_name  # noqa: E402
from fp8_pipeline.orchestrator import run_streaming_pipeline  # noqa: E402
from fp8_pipeline.uploader import DailyUploadLimitReachedError  # noqa: E402


def main() -> int:
    """CLI entrypoint for running the Zero-Disk resumable FP8 dataset pipeline."""
    parser = argparse.ArgumentParser(
        description="Run Zero-Disk streaming FP8 dataset pipeline for U-DiT-0.4B (2026)."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml."
    )
    parser.add_argument(
        "--pool",
        choices=("base", "golden", "both"),
        default="base",
        help="Target pool: base (512px), golden (dual 512px+1024px), or both.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on total ingested images per pool.",
    )
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=None,
        help="Run end-to-end on N synthetic images in RAM (no HF stream; for smoke tests).",
    )
    parser.add_argument(
        "--sync-state",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable or disable remote state.db / dino_pca.pt sync before start and on exit "
            "(overrides state_sync.enabled)."
        ),
    )
    parser.add_argument(
        "--flush-tail-on-shutdown",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Flush or discard partial tail buffer as a mini-shard on Ctrl+C / SIGTERM.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Accelerator device (auto, cuda, xla, tpu, or cpu).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pass --dry-run to `rclone rcat` (no files written on Google Drive).",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Skip `rclone rcat` uploads completely (for local benchmarking/tests).",
    )
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be a positive integer (> 0).")
    if args.synthetic_samples is not None and args.synthetic_samples <= 0:
        parser.error("--synthetic-samples must be a positive integer (> 0).")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    resolved_backend = resolve_backend_name(
        requested_device=args.device,
        accelerator=cfg.runtime.accelerator,
    )
    if resolved_backend == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                if (
                    "RTX PRO 6000" in gpu_name or "Blackwell" in gpu_name
                ) and cfg.runtime.vram_ceiling_gb <= 40.0:
                    logging.warning(
                        "Detected %s while running %s (vram_ceiling_gb=%.1f, batch_size_512=%d). "
                        "Use `--config config_colab_g4_10m.yaml` for peak throughput on G4!",
                        gpu_name,
                        args.config,
                        cfg.runtime.vram_ceiling_gb,
                        cfg.runtime.batch_size_512,
                    )
                elif "A100" in gpu_name and cfg.runtime.vram_ceiling_gb <= 24.0:
                    logging.warning(
                        "Detected %s while running %s (vram_ceiling_gb=%.1f, batch_size_512=%d). "
                        "Use `--config config_colab_a100_10m.yaml` for 100+ img/s on A100!",
                        gpu_name,
                        args.config,
                        cfg.runtime.vram_ceiling_gb,
                        cfg.runtime.batch_size_512,
                    )
        except Exception as exc:
            logging.debug("Skipping GPU config compatibility check (%s).", exc)
    try:
        summary = run_streaming_pipeline(
            cfg=cfg,
            pool=args.pool,
            max_samples=args.max_samples,
            synthetic_samples=args.synthetic_samples,
            device=args.device,
            dry_run=args.dry_run,
            local_only=args.local_only,
            flush_tail_on_shutdown=args.flush_tail_on_shutdown,
            sync_state=args.sync_state,
        )
    except DailyUploadLimitReachedError as exc:
        logging.warning(
            "%s — Final state.db sync complete (if enabled). "
            "Safe to resume tomorrow with the same command (exit code 0).",
            exc,
        )
        return 0

    logging.info(
        "Zero-Disk pipeline finished (pool=%s, interrupted=%s): 512px=%d, 1024px=%d, "
        "shards=%d, peak VRAM=%.2f GB, elapsed=%.1fs",
        summary.pool,
        summary.interrupted,
        summary.samples_encoded_512,
        summary.samples_encoded_1024,
        len(summary.uploaded_shards),
        summary.peak_vram_gb,
        summary.elapsed_sec,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
