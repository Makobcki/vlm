#!/usr/bin/env python3
"""Discover, verify, cache, and validate FLUX.2 VAE (`vae.bn` + RF MSE) on Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fp8_pipeline.config import load_config  # noqa: E402
from fp8_pipeline.models import setup_and_cache_models, verify_flux2_vae_bn_roundtrip  # noqa: E402


def main() -> int:
    """CLI entrypoint for automatic model discovery, caching, and FLUX.2 VAE BN verification."""
    parser = argparse.ArgumentParser(
        description="Auto-discover, verify, and cache FLUX.2 VAE, Qwen3.5-0.8B, and DINOv3-Small."
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify Hugging Face Hub availability without downloading weights.",
    )
    parser.add_argument(
        "--verify-vae",
        action="store_true",
        help="Verify FLUX.2 VAE vae.bn mean/std, step-0 RF MSE (1.8-2.2), and PSNR on real images.",
    )
    parser.add_argument(
        "--verify-num-images",
        type=int,
        default=16,
        help="Number of real images to evaluate during --verify-vae (default: 16).",
    )
    parser.add_argument(
        "--images-parquet",
        type=Path,
        default=None,
        help="Optional local Parquet with `image` column for --verify-vae.",
    )
    parser.add_argument("--device", default="cuda", help="Device for --verify-vae (cuda or cpu).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    manifest = setup_and_cache_models(cfg, download=not args.check_only)
    print(json.dumps(manifest.to_dict(), indent=2))

    if args.verify_vae and not args.check_only:
        stats = verify_flux2_vae_bn_roundtrip(
            manifest=manifest,
            cfg=cfg,
            device=args.device,
            num_images=args.verify_num_images,
            images_parquet=args.images_parquet,
        )
        print("FLUX.2 VAE vae.bn verification PASSED:", json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
