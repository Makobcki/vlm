#!/usr/bin/env python3
"""Zero-Disk fit of frozen 64-ch DINOv3-Small PCA (dino_pca.pt) uploaded via `rclone rcat`."""

from __future__ import annotations

import argparse
import gc
import io
import logging
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fp8_pipeline.config import load_config  # noqa: E402
from fp8_pipeline.uploader import create_uploader  # noqa: E402

logger = logging.getLogger(__name__)


def fit_and_save_dino_pca(
    cfg_path: Path,
    max_images: int | None = None,
    synthetic: bool = False,
    device: str = "auto",
    upload: bool = True,
    dry_run: bool = False,
    skip_if_remote_exists: bool | None = None,
    force: bool = False,
) -> Path:
    """Zero-disk stream random mix images, fit IncrementalPCA -> 64, save & rclone rcat upload."""
    cfg = load_config(cfg_path)
    if not force and not synthetic and cfg.pca_path.is_file() and cfg.pca_path.stat().st_size > 0:
        logger.info(
            "Local dino_pca.pt already exists at %s; skipping remote download and re-fitting.",
            cfg.pca_path,
        )
        return cfg.pca_path

    check_remote = (
        cfg.state_sync.enabled if skip_if_remote_exists is None else bool(skip_if_remote_exists)
    )
    if check_remote and not force and not synthetic and upload and not dry_run:
        uploader_chk = create_uploader(cfg, dry_run=False, local_only=False)
        try:
            remote_pca = uploader_chk.remote_pca_path()
            if uploader_chk.remote_exists(remote_pca):
                from fp8_pipeline.pca import require_dino_pca

                cfg.env.state_dir.mkdir(parents=True, exist_ok=True)
                tmp_pca = cfg.pca_path.with_name(f"{cfg.pca_path.name}.{os.getpid()}.pull.tmp")
                tmp_pca.unlink(missing_ok=True)
                try:
                    uploader_chk.download_file(remote_pca, tmp_pca)
                    require_dino_pca(tmp_pca)
                    os.replace(tmp_pca, cfg.pca_path)
                finally:
                    tmp_pca.unlink(missing_ok=True)
                logger.info(
                    "Remote dino_pca.pt already exists at %s; downloaded to %s and skipped "
                    "re-fitting.",
                    remote_pca,
                    cfg.pca_path,
                )
                return cfg.pca_path
        finally:
            if hasattr(uploader_chk, "close"):
                uploader_chk.close()

    # Lazy-import heavy ML stack only when actually fitting PCA (saves ~4-5s on fast skip).
    import numpy as np
    import torch
    from fp8_pipeline.bucketing import assign_bucket_no_upscale, smart_crop_resize
    from fp8_pipeline.device import resolve_accelerator
    from fp8_pipeline.encoders import (
        extract_dinov3_spatial_patches,
        load_dinov3_small,
        release_cuda_memory,
    )
    from fp8_pipeline.models import ModelsManifest
    from fp8_pipeline.pca import StreamingDinoPCABuilder, require_dino_pca
    from fp8_pipeline.sources import (
        build_pool_stream_iterators,
        generate_synthetic_stream,
        interleave_weighted_sources,
    )
    from PIL import Image, UnidentifiedImageError

    manifest = ModelsManifest.load(cfg.models_manifest_path)

    pca_cfg = cfg.raw.get("pca", {})
    n_components = int(pca_cfg.get("n_components", 64))
    target_images = (
        int(max_images) if max_images is not None else int(pca_cfg.get("sample_images", 30_000))
    )
    if target_images <= 0:
        raise ValueError(f"target_images must be > 0, got {target_images}")
    patches_per_img = int(pca_cfg.get("patches_per_image", 64))
    batch_size = max(1, int(pca_cfg.get("batch_size", 8)))
    fit_batch_patches = int(pca_cfg.get("fit_batch_patches", 4096))
    seed = int(pca_cfg.get("seed", 42))

    accel_backend, torch_device = resolve_accelerator(
        requested_device=device,
        accelerator=cfg.runtime.accelerator,
    )
    if accel_backend == "cuda":
        torch.backends.cudnn.benchmark = bool(cfg.runtime.cudnn_benchmark)
        torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(seed)
    builder = StreamingDinoPCABuilder(
        n_components=n_components,
        fit_batch_patches=fit_batch_patches,
        model_id=manifest.dino.repo_id,
    )

    stream: Any = None
    dino_model: Any = None
    backend = ""
    num_prefix = 1
    bucket_buf: dict[tuple[int, int], list[np.ndarray]] = {}
    processed = 0
    corrupt_skipped = 0
    source_counts: Counter[str] = Counter()
    t_start = time.monotonic()
    last_log_t = t_start
    last_log_count = 0

    def _log_progress(force: bool = False) -> None:
        nonlocal last_log_t, last_log_count
        now = time.monotonic()
        if not force and (processed - last_log_count) < 500 and (now - last_log_t) < 15.0:
            return
        elapsed = max(1e-6, now - t_start)
        breakdown = ", ".join(f"{k}={v}" for k, v in sorted(source_counts.items()))
        logger.info(
            "fit_pca progress: %d/%d images (%.2f img/s, corrupt_skipped=%d) | sources: %s",
            processed,
            target_images,
            processed / elapsed,
            corrupt_skipped,
            breakdown or "none",
        )
        last_log_t = now
        last_log_count = processed

    def _flush_bucket(hw: tuple[int, int], model_obj: object) -> None:
        imgs = bucket_buf.get(hw)
        if not imgs:
            return
        arr = np.stack(imgs, axis=0)
        with torch.inference_mode():
            patches = extract_dinov3_spatial_patches(
                model_obj, backend, num_prefix, arr, torch_device
            )
            b, h16, w16, d = patches.shape
            flat = patches.reshape(b, h16 * w16, d).float().cpu().numpy()

        sampled_list: list[np.ndarray] = []
        n_spatial = flat.shape[1]
        k = min(patches_per_img, n_spatial)
        for bi in range(b):
            idx = rng.choice(n_spatial, size=k, replace=False)
            sampled_list.append(flat[bi, idx])
        builder.add_patches(np.concatenate(sampled_list, axis=0), n_images=b)
        bucket_buf[hw] = []

    try:
        if synthetic:
            stream = generate_synthetic_stream(
                "base", count=target_images, resolution=512, seed=seed
            )
            dino_model, backend, num_prefix = load_dinov3_small(manifest, torch_device)
        else:
            max_booru_candidates = max(50_000, int(target_images * 1.5))
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="pca-init") as init_pool:
                fut_model = init_pool.submit(load_dinov3_small, manifest, torch_device)
                iters, weights = build_pool_stream_iterators(
                    pool="base",
                    cfg=cfg,
                    state_db=None,
                    tokenizer=None,
                    seed=seed,
                    max_booru_candidates=max_booru_candidates,
                )
                stream = interleave_weighted_sources(
                    iters,
                    weights,
                    seed=seed,
                    prefetch_per_source=cfg.runtime.prefetch_per_source,
                )
                dino_model, backend, num_prefix = fut_model.result()

        for sample in stream:
            try:
                with Image.open(io.BytesIO(sample.raw_bytes)) as im:
                    rgb_im = im.convert("RGB")
                    b_hw = assign_bucket_no_upscale(rgb_im.width, rgb_im.height, base_res=512)
                    if b_hw is None:
                        continue
                    cropped = smart_crop_resize(
                        rgb_im,
                        target_h=b_hw[0],
                        target_w=b_hw[1],
                        portrait_y_offset=cfg.filters.portrait_crop_y_offset,
                    )
            except (UnidentifiedImageError, OSError) as exc:
                corrupt_skipped += 1
                if corrupt_skipped <= 5 or corrupt_skipped % 100 == 0:
                    logger.warning(
                        "fit_pca skipping corrupt image #%d (source=%s): %s",
                        corrupt_skipped,
                        getattr(sample, "source", "unknown"),
                        exc,
                    )
                continue
            bucket_buf.setdefault(b_hw, []).append(cropped)
            processed += 1
            source_counts[sample.source] += 1
            if len(bucket_buf[b_hw]) >= batch_size:
                _flush_bucket(b_hw, dino_model)
            _log_progress()
            if processed >= target_images:
                break

        _log_progress(force=True)
        for hw in list(bucket_buf.keys()):
            _flush_bucket(hw, dino_model)
    finally:
        if stream is not None:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                close_fn()
        dino_model = None
        if accel_backend == "cuda":
            release_cuda_memory("fit_pca (DINOv3-Small)")
        else:
            gc.collect()

    pca = builder.finalize()
    saved_path = pca.save(cfg.pca_path)
    require_dino_pca(saved_path)
    explained = float(pca.explained_variance_ratio.sum().item())
    logger.info(
        "Saved frozen dino_pca.pt to %s (d_in=%d->%d, images=%d, patches=%d, explained_var=%.4f)",
        saved_path,
        pca.d_in,
        pca.d_out,
        pca.n_images,
        pca.n_patches,
        explained,
    )

    if upload:
        uploader = create_uploader(cfg, dry_run=dry_run, local_only=False)
        try:
            remote_subpath = str(pca_cfg.get("remote_subpath", "dino_pca.pt"))
            dst = uploader.upload_local_file_via_rcat(saved_path, remote_subpath)
            logger.info("Uploaded dino_pca.pt via %s to %s", cfg.rclone.backend, dst)
        finally:
            if hasattr(uploader, "close"):
                uploader.close()

    return saved_path


def main() -> int:
    """CLI entrypoint for zero-disk fitting and uploading frozen DINOv3-Small PCA."""
    parser = argparse.ArgumentParser(
        description="Zero-Disk fit of frozen 64-ch DINOv3-Small PCA (dino_pca.pt) over 30k images."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml."
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Override number of images sampled for PCA (default from config.yaml: 30000).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Fit on local synthetic images (for smoke tests without HF downloads).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device (auto, cuda, cuda:<idx>, xla, tpu, or cpu; default: auto).",
    )
    parser.add_argument(
        "--no-upload", action="store_true", help="Do not upload dino_pca.pt via rclone rcat."
    )
    parser.add_argument("--dry-run", action="store_true", help="Pass --dry-run to rclone rcat.")
    parser.add_argument(
        "--skip-if-remote-exists",
        action="store_true",
        default=None,
        help="Skip fitting and download locally if <RCLONE_REMOTE>/dino_pca.pt already exists.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-fitting dino_pca.pt even if it already exists on the remote.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    fit_and_save_dino_pca(
        cfg_path=args.config,
        max_images=args.max_images,
        synthetic=args.synthetic,
        device=args.device,
        upload=not args.no_upload,
        dry_run=args.dry_run,
        skip_if_remote_exists=args.skip_if_remote_exists,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
