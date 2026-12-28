#!/usr/bin/env python3
"""Discover, verify, cache, and validate FLUX.2 VAE (`vae.bn` + RF MSE) on Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any

# Enable high-performance Xet transfers before huggingface_hub initializes its client.
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fp8_pipeline.config import load_config  # noqa: E402
from fp8_pipeline.models import (  # noqa: E402
    load_real_verification_images,
    setup_and_cache_models,
    verify_flux2_vae_bn_roundtrip,
)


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
    parser.add_argument(
        "--device",
        default="auto",
        help="Device for --verify-vae (auto, cuda, cuda:<idx>, xla, tpu, or cpu; default: auto).",
    )
    args = parser.parse_args()

    if args.check_only and args.verify_vae:
        parser.error("--check-only cannot be combined with --verify-vae.")
    if args.verify_num_images < 1:
        parser.error("--verify-num-images must be >= 1.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    if args.verify_vae:
        # Overlap 16-image HTTP stream prefetch with parallel 3-model HF snapshot downloads.
        # Use a daemon thread + stop_event so a manifest download failure never hangs on retries.
        stop_event = threading.Event()
        img_result: dict[str, Any] = {}

        def _prefetch_images() -> None:
            try:
                img_result["data"] = load_real_verification_images(
                    cfg=cfg,
                    num_images=args.verify_num_images,
                    parquet_path=args.images_parquet,
                    stop_event=stop_event,
                )
            except BaseException as exc:
                img_result["error"] = exc

        img_thread = threading.Thread(
            target=_prefetch_images,
            name="setup-models-img-prefetch",
            daemon=True,
        )
        img_thread.start()
        try:
            manifest = setup_and_cache_models(cfg, download=True)
        except BaseException:
            stop_event.set()
            raise
        img_thread.join()
        if "error" in img_result:
            raise img_result["error"]
        preloaded_images = img_result["data"]
        print(json.dumps(manifest.to_dict(), indent=2))
        stats = verify_flux2_vae_bn_roundtrip(
            manifest=manifest,
            cfg=cfg,
            device=args.device,
            num_images=args.verify_num_images,
            images_parquet=args.images_parquet,
            preloaded_images=preloaded_images,
        )
        print("FLUX.2 VAE vae.bn verification PASSED:", json.dumps(stats, indent=2))
    else:
        manifest = setup_and_cache_models(cfg, download=not args.check_only)
        print(json.dumps(manifest.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
