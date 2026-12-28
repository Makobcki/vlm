#!/usr/bin/env python3
"""Zero-Disk validator for UnifiedFP8Encoder, FP8 accuracy, RF stats, and VAE visual grid."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fp8_pipeline.bucketing import (  # noqa: E402
    assign_bucket_no_upscale,
    decode_and_validate_image,
    smart_crop_resize,
)
from fp8_pipeline.config import PipelineConfig, load_config  # noqa: E402
from fp8_pipeline.encoders import UnifiedFP8Encoder, flux2_bn_denormalize  # noqa: E402
from fp8_pipeline.fp8 import dequantize_fp8_e4m3fn  # noqa: E402
from fp8_pipeline.models import (  # noqa: E402
    ModelsManifest,
    assert_flux2_vae_health,
    evaluate_latent_rf_stats,
)
from fp8_pipeline.packing import EncodedSample, pack_samples_to_bytesio, read_webdataset_shard  # noqa: E402
from fp8_pipeline.pca import require_dino_pca  # noqa: E402
from fp8_pipeline.sources import (  # noqa: E402
    RawStreamSample,
    generate_synthetic_stream,
    select_danbooru_buckets,
    stream_booru_tar_source,
    stream_hf_webdataset_tar_source,
)

logger = logging.getLogger(__name__)


def _iter_validation_samples(
    cfg: PipelineConfig,
    num_samples: int,
    resolution: int,
    source_mode: str,
    repo_id: str,
    tar_glob: str,
    danbooru_buckets: list[int] | None = None,
    stream_stats: dict[str, Any] | None = None,
) -> list[RawStreamSample]:
    """Collect `num_samples` samples strictly in RAM (zero disk writes)."""
    if source_mode == "synthetic":
        pool_name = "golden" if resolution == 1024 else "base"
        return list(generate_synthetic_stream(pool_name, count=num_samples, resolution=resolution))

    if source_mode == "danbooru2026":
        pool_name = "golden" if resolution == 1024 else "base"
        pool_cfg = cfg.raw["dataset_mix"][f"{pool_name}_pool"]
        src_key = "danbooru2026_top" if pool_name == "golden" else "danbooru2026"
        dc = pool_cfg["sources"][src_key]
        chosen_buckets = (
            danbooru_buckets
            if danbooru_buckets
            else select_danbooru_buckets(num_buckets=2, seed=42)
        )
        logger.info(
            "Validating %s using explicit buckets=%s (target %d samples)...",
            src_key,
            chosen_buckets,
            num_samples,
        )
        stream = stream_booru_tar_source(
            repo_id=dc["repo_id"],
            metadata_file=dc["metadata_file"],
            tar_pattern=dc["tar_pattern"],
            source_name=src_key,
            pool=pool_name,
            cfg=cfg,
            min_short_side=resolution,
            max_text_len_512=int(cfg.raw["dataset_mix"]["base_pool"]["max_text_len"]),
            max_text_len_1024=int(cfg.raw["dataset_mix"]["golden_pool"]["max_text_len"]),
            priority_years=tuple(dc.get("priority_years", [2018, 2026])),
            min_percentile=float(dc.get("min_percentile", 0.0)),
            target_count=max(num_samples * 100, 10000),
            state_db=None,
            tokenizer=None,
            seed=42,
            target_buckets=chosen_buckets,
            stats_out=stream_stats,
        )
        out_booru: list[RawStreamSample] = []
        try:
            for sample in stream:
                out_booru.append(sample)
                if len(out_booru) >= num_samples:
                    break
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                close_fn()
        if stream_stats is not None:
            logger.info(
                "Danbooru2026 validation hit-rate: archives=%d scanned=%d matched=%d "
                "yielded=%d hit_rate=%.1f%%",
                int(stream_stats.get("archives_opened", 0)),
                int(stream_stats.get("scanned_members", 0)),
                int(stream_stats.get("matched_members", 0)),
                int(stream_stats.get("yielded_members", 0)),
                float(stream_stats.get("hit_rate", 0.0)) * 100.0,
            )
        return out_booru

    stream = stream_hf_webdataset_tar_source(
        repo_id=repo_id,
        tar_glob=tar_glob,
        source_name=f"validate:{repo_id.split('/')[-1]}",
        pool="base",
        cfg=cfg,
        min_short_side=resolution,
        max_text_len_512=int(cfg.raw["dataset_mix"]["base_pool"]["max_text_len"]),
        max_text_len_1024=int(cfg.raw["dataset_mix"]["golden_pool"]["max_text_len"]),
        seed=42,
    )
    out: list[RawStreamSample] = []
    try:
        for sample in stream:
            out.append(sample)
            if len(out) >= num_samples:
                break
    finally:
        close_fn = getattr(stream, "close", None)
        if callable(close_fn):
            close_fn()
    return out


def _save_comparison_grid(
    orig_imgs: list[np.ndarray],
    bf16_recons: list[np.ndarray],
    fp8_recons: list[np.ndarray],
    out_path: Path,
    cell_size: int = 256,
) -> Path:
    """Save a visual N x 3 PNG grid comparing `orig | bf16_recon | fp8_recon`."""
    n = len(orig_imgs)
    header_h = 28
    canvas = Image.new("RGB", (cell_size * 3, header_h + cell_size * n), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for col_i, title in enumerate(("Original", "BF16 Recon (vae.bn)", "FP8 E4M3FN Recon")):
        draw.text((col_i * cell_size + 8, 6), title, fill=(240, 240, 240))

    for row_i in range(n):
        for col_i, arr in enumerate((orig_imgs[row_i], bf16_recons[row_i], fp8_recons[row_i])):
            tile = Image.fromarray(arr, mode="RGB").resize(
                (cell_size, cell_size), Image.Resampling.LANCZOS
            )
            canvas.paste(tile, (col_i * cell_size, header_h + row_i * cell_size))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def run_validation(
    cfg: PipelineConfig,
    num_samples: int = 128,
    resolution: int = 512,
    source_mode: str = "hf",
    repo_id: str = "BLIP3o/BLIP3o-Pretrain-JourneyDB",
    tar_glob: str = "JourneyDB_*.tar",
    device: str = "cuda",
    output_grid: Path = Path("pipeline_state/validate_shard_grid.png"),
    num_visual: int = 8,
    danbooru_buckets: list[int] | None = None,
) -> dict[str, Any]:
    """Run full Zero-Disk validation without uploading to GDrive."""
    pca = require_dino_pca(cfg.pca_path)
    manifest = ModelsManifest.load(cfg.models_manifest_path)

    logger.info(
        "Streaming %d samples (mode=%s, res=%dpx) in memory...",
        num_samples,
        source_mode,
        resolution,
    )
    stream_stats: dict[str, Any] = {}
    raw_samples = _iter_validation_samples(
        cfg=cfg,
        num_samples=num_samples,
        resolution=resolution,
        source_mode=source_mode,
        repo_id=repo_id,
        tar_glob=tar_glob,
        danbooru_buckets=danbooru_buckets,
        stream_stats=stream_stats,
    )
    if not raw_samples:
        raise RuntimeError("No valid samples collected for validation.")

    # Bucket & smart crop in memory (EXIF + alpha composite + corrupt/geometry guards)
    bucketed: dict[tuple[int, int], list[tuple[RawStreamSample, np.ndarray]]] = {}
    min_file_bytes = 0 if source_mode == "synthetic" else cfg.filters.min_file_bytes
    for s in raw_samples:
        rgb_im, check = decode_and_validate_image(
            s.raw_bytes,
            min_short_side=resolution,
            min_file_bytes=min_file_bytes,
            max_aspect_ratio=cfg.filters.max_aspect_ratio,
        )
        s.raw_bytes = b""
        if rgb_im is None or not check.ok:
            continue
        try:
            b_hw = assign_bucket_no_upscale(rgb_im.width, rgb_im.height, base_res=resolution)
            if b_hw is None:
                continue
            cropped = smart_crop_resize(
                rgb_im,
                target_h=b_hw[0],
                target_w=b_hw[1],
                portrait_y_offset=cfg.filters.portrait_crop_y_offset,
            )
        finally:
            rgb_im.close()
        bucketed.setdefault(b_hw, []).append((s, cropped))
    if not bucketed:
        raise RuntimeError(
            f"No valid samples remained after decode/bucketing for resolution={resolution}."
        )

    max_text_len = (
        int(cfg.raw["dataset_mix"]["golden_pool"]["max_text_len"])
        if resolution == 1024
        else int(cfg.raw["dataset_mix"]["base_pool"]["max_text_len"])
    )
    batch_size = cfg.runtime.batch_size_1024 if resolution == 1024 else cfg.runtime.batch_size_512

    encoded_samples: list[EncodedSample] = []
    lat_mse_vals: list[float] = []
    lat_max_abs = 0.0
    dino_mse_vals: list[float] = []
    dino_cos_vals: list[float] = []
    dino_max_abs = 0.0
    txt_mse_vals: list[float] = []
    txt_cos_vals: list[float] = []
    txt_max_abs = 0.0
    all_norm_latents: list[torch.Tensor] = []

    visual_orig: list[np.ndarray] = []
    visual_bf16_lat: list[torch.Tensor] = []
    visual_fp8_lat: list[torch.Tensor] = []

    with UnifiedFP8Encoder(manifest=manifest, pca=pca, cfg=cfg, device=device) as encoder:
        # Warmup GPU kernels + static torch.compile per present bucket before steady-state timer
        for _hw, b_items in bucketed.items():
            warm_chunk = b_items[: min(batch_size, len(b_items))]
            warm_rgb = np.stack([rgb for _, rgb in warm_chunk], axis=0)
            warm_prompts = [
                (
                    s.formatted_caption_1024
                    if (resolution == 1024 and s.formatted_caption_1024)
                    else s.formatted_caption_512
                )
                for s, _ in warm_chunk
            ]
            _ = encoder.encode_batch(
                rgb_batch_u8=warm_rgb,
                prompts=warm_prompts,
                resolution_tier=resolution,
                max_text_len=max_text_len,
                return_debug=False,
            )
            del warm_rgb, warm_prompts
        if torch.cuda.is_available() and device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        # Run pure GPU encoding pass first so CPU metrics don't pollute throughput_img_per_sec
        raw_encoded_records: list[
            tuple[tuple[int, int], RawStreamSample, np.ndarray, str, Any]
        ] = []
        gpu_encode_sec = 0.0
        for (bh, bw), items in bucketed.items():
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                rgb_arr = np.stack([rgb for _, rgb in chunk], axis=0)
                prompts = [
                    (
                        s.formatted_caption_1024
                        if (resolution == 1024 and s.formatted_caption_1024)
                        else s.formatted_caption_512
                    )
                    for s, _ in chunk
                ]
                if torch.cuda.is_available() and device == "cuda":
                    torch.cuda.synchronize()
                t_b0 = time.perf_counter()
                out_items = encoder.encode_batch(
                    rgb_batch_u8=rgb_arr,
                    prompts=prompts,
                    resolution_tier=resolution,
                    max_text_len=max_text_len,
                    return_debug=True,
                )
                if torch.cuda.is_available() and device == "cuda":
                    torch.cuda.synchronize()
                gpu_encode_sec += time.perf_counter() - t_b0
                for (s, rgb), enc, prompt in zip(chunk, out_items, prompts, strict=True):
                    raw_encoded_records.append(((bh, bw), s, rgb, prompt, enc))

        elapsed = max(1e-6, gpu_encode_sec)
        peak_vram_gb = encoder.peak_vram_gb()
        encoder_timing_ms = getattr(encoder, "last_batch_timing_ms", None)

    # Compute CPU FP8 error metrics strictly outside GPU throughput timing
    for idx_counter, ((bh, bw), s, rgb, prompt, enc) in enumerate(raw_encoded_records):
        assert enc.debug_latent_f32 is not None
        lat_fp8_rec = dequantize_fp8_e4m3fn(
            enc.latent.raw_bytes, enc.latent.shape, enc.latent.scale
        )
        diff_l = (enc.debug_latent_f32 - lat_fp8_rec).abs()
        lat_mse_vals.append(float((diff_l**2).mean().item()))
        lat_max_abs = max(lat_max_abs, float(diff_l.max().item()))
        all_norm_latents.append(enc.debug_latent_f32.reshape(-1))

        if enc.dino_pca is not None and enc.debug_dino_f32 is not None:
            dino_rec = dequantize_fp8_e4m3fn(
                enc.dino_pca.raw_bytes, enc.dino_pca.shape, enc.dino_pca.scale
            )
            diff_d = (enc.debug_dino_f32 - dino_rec).abs()
            dino_mse_vals.append(float((diff_d**2).mean().item()))
            dino_max_abs = max(dino_max_abs, float(diff_d.max().item()))
            cos_d = F.cosine_similarity(enc.debug_dino_f32.reshape(1, -1), dino_rec.reshape(1, -1))
            dino_cos_vals.append(float(cos_d.item()))

        if enc.debug_text_f32 is not None and enc.caption_len > 0:
            txt_rec = dequantize_fp8_e4m3fn(
                enc.text_emb.raw_bytes, enc.text_emb.shape, enc.text_emb.scale
            )
            diff_t = (enc.debug_text_f32 - txt_rec).abs()
            txt_mse_vals.append(float((diff_t**2).mean().item()))
            txt_max_abs = max(txt_max_abs, float(diff_t.max().item()))
            cos_t = F.cosine_similarity(enc.debug_text_f32.reshape(1, -1), txt_rec.reshape(1, -1))
            txt_cos_vals.append(float(cos_t.item()))

        if len(visual_orig) < num_visual:
            visual_orig.append(rgb)
            visual_bf16_lat.append(enc.debug_latent_f32)
            visual_fp8_lat.append(lat_fp8_rec)

        encoded_samples.append(
            EncodedSample(
                sample_uid=s.sample_uid,
                sample_key=f"val_{idx_counter:05d}",
                orig_id=s.orig_id,
                source=s.source,
                pool=s.pool,
                resolution_tier=resolution,
                bucket_hw=(bh, bw),
                rating=s.rating,
                year=s.year,
                quality_tag=s.quality_tag,
                original_caption=s.original_caption,
                formatted_caption=prompt,
                caption_len=enc.caption_len,
                latent=enc.latent,
                dino_pca=enc.dino_pca,
                text_emb=enc.text_emb,
            )
        )

    # Pack into in-memory BytesIO WebDataset .tar and verify zero-disk round-trip integrity
    shard_pool = encoded_samples[0].pool
    packed = pack_samples_to_bytesio(
        samples=encoded_samples,
        shard_name=f"validate_{resolution}px.tar",
        pool=shard_pool,
        resolution_tier=resolution,
        shuffle_seed=42,
    )
    try:
        read_back = read_webdataset_shard(packed.tar_buffer, dequantize=True)
        assert len(read_back) == len(encoded_samples)
        by_key = {es.sample_key: es for es in encoded_samples}
        for rb in read_back:
            prefix = str(rb["prefix"])
            _, sample_key = prefix.split("_", 1)
            orig = by_key[sample_key]
            meta = rb["meta"]
            assert meta["orig_id"] == orig.orig_id
            assert meta["source"] == orig.source
            assert meta["pool"] == orig.pool
            assert meta["resolution_tier"] == orig.resolution_tier
            assert meta["bucket_hw"] == [orig.bucket_hw[0], orig.bucket_hw[1]]
            assert meta["has_dino"] is orig.has_dino
            assert meta["caption_len"] == orig.caption_len
            assert meta["formatted_caption"] == orig.formatted_caption

            tinfo = meta["tensors"]
            assert tuple(tinfo["latent"]["shape"]) == orig.latent.shape
            assert math.isclose(
                float(tinfo["latent"]["scale"]), orig.latent.scale, rel_tol=1e-6, abs_tol=1e-12
            )
            assert tuple(rb["latent"].shape) == orig.latent.shape

            assert tuple(tinfo["text_emb"]["shape"]) == orig.text_emb.shape
            assert math.isclose(
                float(tinfo["text_emb"]["scale"]), orig.text_emb.scale, rel_tol=1e-6, abs_tol=1e-12
            )
            assert tuple(rb["text_emb"].shape) == orig.text_emb.shape

            if orig.dino_pca is not None:
                assert rb["dino_pca"] is not None
                assert tuple(tinfo["dino_pca"]["shape"]) == orig.dino_pca.shape
                assert math.isclose(
                    float(tinfo["dino_pca"]["scale"]),
                    orig.dino_pca.scale,
                    rel_tol=1e-6,
                    abs_tol=1e-12,
                )
                assert tuple(rb["dino_pca"].shape) == orig.dino_pca.shape
            else:
                assert rb["dino_pca"] is None
                assert "dino_pca" not in tinfo

        avg_sample_kb = (packed.size_bytes / max(1, packed.num_samples)) / 1024.0
    finally:
        packed.tar_buffer.close()

    # Latent distribution & step-0 Rectified Flow MSE E[(eps - x0)^2]
    cat_lat = torch.cat(all_norm_latents, dim=0)
    rf_stats = evaluate_latent_rf_stats(cat_lat, seed=1234)

    # Temporarily load vae.decoder ONLY inside validate_shard.py to decode 8 visual samples
    from diffusers import AutoencoderKLFlux2

    use_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    vae_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if manifest.flux2_vae.subfolder:
        vae_kwargs["subfolder"] = manifest.flux2_vae.subfolder
    vae_full = AutoencoderKLFlux2.from_pretrained(manifest.flux2_vae.local_dir, **vae_kwargs).eval()
    vae_full.to(use_device)

    bf16_imgs: list[np.ndarray] = []
    fp8_imgs: list[np.ndarray] = []
    bf16_psnrs: list[float] = []
    fp8_psnrs: list[float] = []
    max_ch_drift = 0.0

    def _decode_one(
        vae_obj: Any, lat_3d: torch.Tensor, orig_01: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        dn = flux2_bn_denormalize(lat_3d.unsqueeze(0).to(use_device), vae_obj)
        rec = vae_obj.decode(dn.to(torch.bfloat16), return_dict=False)[0].float()
        rec_01 = ((rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 0.5).clip(0.0, 1.0)
        mse = float(np.mean((orig_01 - rec_01) ** 2))
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
        drift = float(np.abs(orig_01.mean(axis=(0, 1)) - rec_01.mean(axis=(0, 1))).max())
        return (rec_01 * 255.0).round().astype(np.uint8), psnr, drift

    try:
        with torch.inference_mode():
            for orig_arr, lat_bf16, lat_fp8 in zip(
                visual_orig, visual_bf16_lat, visual_fp8_lat, strict=True
            ):
                orig_01 = orig_arr.astype(np.float32) / 255.0
                b_img, b_psnr, b_drift = _decode_one(vae_full, lat_bf16, orig_01)
                f_img, f_psnr, f_drift = _decode_one(vae_full, lat_fp8, orig_01)
                bf16_imgs.append(b_img)
                fp8_imgs.append(f_img)
                bf16_psnrs.append(b_psnr)
                fp8_psnrs.append(f_psnr)
                max_ch_drift = max(max_ch_drift, b_drift, f_drift)
    finally:
        del vae_full
        gc.collect()
        if use_device == "cuda":
            torch.cuda.empty_cache()

    grid_path = _save_comparison_grid(visual_orig, bf16_imgs, fp8_imgs, output_grid)

    report: dict[str, Any] = {
        "num_samples": len(encoded_samples),
        "resolution": resolution,
        "peak_vram_gb": peak_vram_gb,
        "vram_limit_gb": cfg.runtime.vram_ceiling_gb,
        "throughput_img_per_sec": len(encoded_samples) / elapsed,
        "avg_sample_kb": avg_sample_kb,
        "latent_mean": rf_stats["latent_mean"],
        "latent_std": rf_stats["latent_std"],
        "sim_rf_loss": rf_stats["sim_rf_loss"],
        "fp8_latent_mse": float(np.mean(lat_mse_vals)),
        "fp8_latent_max_abs": lat_max_abs,
        "fp8_dino_mse": float(np.mean(dino_mse_vals)) if dino_mse_vals else None,
        "fp8_dino_max_abs": dino_max_abs if dino_mse_vals else None,
        "fp8_dino_cosine_sim": float(np.mean(dino_cos_vals)) if dino_cos_vals else None,
        "fp8_text_mse": float(np.mean(txt_mse_vals)) if txt_mse_vals else None,
        "fp8_text_max_abs": txt_max_abs if txt_mse_vals else None,
        "fp8_text_cosine_sim": float(np.mean(txt_cos_vals)) if txt_cos_vals else None,
        "recon_psnr_db": float(np.mean(bf16_psnrs)),
        "fp8_recon_psnr_db": float(np.mean(fp8_psnrs)),
        "max_channel_mean_drift": max_ch_drift,
        "visual_grid_path": str(grid_path),
    }
    if encoder_timing_ms:
        report["encoder_timing_ms"] = encoder_timing_ms
    if stream_stats:
        report["stream_hit_rate"] = stream_stats

    if peak_vram_gb > cfg.runtime.vram_ceiling_gb:
        raise RuntimeError(
            f"Peak VRAM {peak_vram_gb:.2f} GB exceeded limit {cfg.runtime.vram_ceiling_gb:.2f} GB!"
        )
    if source_mode != "synthetic":
        assert_flux2_vae_health(report)
    return report


def main() -> int:
    """CLI entrypoint for `scripts/validate_shard.py`."""
    parser = argparse.ArgumentParser(
        description="Zero-Disk validator for UnifiedFP8Encoder, FP8 accuracy, RF stats & VAE grid."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml."
    )
    parser.add_argument(
        "--num-samples", type=int, default=128, help="Number of samples to validate (default: 128)."
    )
    parser.add_argument(
        "--resolution", type=int, choices=(512, 1024), default=512, help="Target resolution tier."
    )
    parser.add_argument(
        "--source-mode",
        choices=("hf", "danbooru2026", "synthetic"),
        default="hf",
        help="Stream from HF WebDataset (`hf`), bucket-aligned `danbooru2026`, or `synthetic`.",
    )
    parser.add_argument(
        "--danbooru-buckets",
        type=int,
        nargs="+",
        default=None,
        help="Explicit bucket IDs (0..999) for `--source-mode danbooru2026`.",
    )
    parser.add_argument(
        "--repo-id",
        default="BLIP3o/BLIP3o-Pretrain-JourneyDB",
        help="HF dataset repo for `--source-mode hf`.",
    )
    parser.add_argument(
        "--tar-glob",
        default="JourneyDB_*.tar",
        help="Tar glob pattern for `--source-mode hf`.",
    )
    parser.add_argument(
        "--output-grid",
        type=Path,
        default=Path("pipeline_state/validate_shard_grid.png"),
        help="Output PNG grid path (orig vs bf16_recon vs fp8_recon).",
    )
    parser.add_argument("--device", default="cuda", help="Device (cuda or cpu).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    report = run_validation(
        cfg=cfg,
        num_samples=args.num_samples,
        resolution=args.resolution,
        source_mode=args.source_mode,
        repo_id=args.repo_id,
        tar_glob=args.tar_glob,
        device=args.device,
        output_grid=args.output_grid,
        danbooru_buckets=args.danbooru_buckets,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
