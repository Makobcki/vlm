#!/usr/bin/env python3
"""Quick TPU v6e-1 (torch_xla / PJRT) smoke test and steady-state throughput check.

Runs 2-3 synthetic batches across distinct anime aspect-ratio buckets plus a partial tail batch
through `UnifiedFP8Encoder`, verifying:
  - Zero NaN/Inf in dequantized FP8 latent, DINO PCA, and Qwen text embeddings
  - Exact `tensor_contract` shapes (NCHW [32, H/8, W/8], NHWC [H/16, W/16, 64], [L_real, 1024])
  - `latent_std` near ~1.0 (sanity bounds configurable via CLI)
  - Zero XLA recompilations on repeat pass of the same bucket or partial tail batch
  - Steady-state throughput (img/s)

Usage on Google Colab TPU v6e-1:
    python scripts/smoke_tpu_v6e.py --config config_colab_v6e_10m.yaml
    python scripts/smoke_tpu_v6e.py --config config_colab_v6e_10m.yaml --batch-size 48
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from fp8_pipeline.config import load_config  # noqa: E402
from fp8_pipeline.encoders import EncodedBatchItem, UnifiedFP8Encoder  # noqa: E402
from fp8_pipeline.fp8 import dequantize_fp8_e4m3fn  # noqa: E402
from fp8_pipeline.models import ModelsManifest  # noqa: E402
from fp8_pipeline.pca import require_dino_pca  # noqa: E402

_SAMPLE_PROMPTS: tuple[str, ...] = (
    "masterpiece, best quality, 1girl, solo, long silver hair, blue eyes, sunset sky, rooftop",
    "1boy, school uniform, outdoors, cherry blossoms, wind, depth of field, warm sunlight",
    "landscape, fantasy castle on a cliff, dramatic clouds, waterfall, vibrant colors, wide shot",
    "2girls, cafe interior, coffee cups, soft afternoon lighting, smiling, detailed background",
)


@dataclass
class BucketSmokeReport:
    """Smoke check telemetry for one bucket resolution."""

    height: int
    width: int
    batch_size: int
    first_pass_sec: float
    repeat_pass_secs: list[float]
    steady_img_per_sec: float
    latent_mean: float
    latent_std: float
    recompile_warnings: int


def _infer_shape_tier(height: int, width: int) -> int:
    """Infer canonical resolution tier (`512` or `1024`) from bucket dimensions."""
    return 1024 if max(height, width) > 768 else 512


def parse_shapes(text: str) -> list[tuple[int, int]]:
    """Parse comma-separated `HxW` bucket resolutions."""
    shapes: list[tuple[int, int]] = []
    for part in text.split(","):
        p = part.strip().lower()
        if not p:
            continue
        h_str, w_str = p.split("x", 1)
        h, w = int(h_str), int(w_str)
        if h <= 0 or w <= 0 or h % 32 != 0 or w % 32 != 0:
            raise ValueError(f"Bucket shape {part!r} must be positive and divisible by 32.")
        shapes.append((h, w))
    if not shapes:
        raise ValueError("At least one HxW bucket shape is required.")
    return shapes


def generate_synthetic_rgb_batch(
    batch_size: int,
    height: int,
    width: int,
    seed: int = 0,
) -> np.ndarray:
    """Generate smooth natural-like synthetic uint8 RGB images `[B, H, W, 3]`.

    Uses low-frequency gradients and sinusoids with mild texture so FLUX.2 VAE produces
    realistic normalized latent statistics (`latent_std ~ 1.0`) rather than flat-noise artifacts.
    """
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 2.0 * math.pi, height, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 2.0 * math.pi, width, dtype=np.float32)[None, :]
    out = np.empty((batch_size, height, width, 3), dtype=np.uint8)
    for i in range(batch_size):
        fx = float(rng.uniform(0.8, 2.5))
        fy = float(rng.uniform(0.8, 2.5))
        px = float(rng.uniform(0.0, 2.0 * math.pi))
        py = float(rng.uniform(0.0, 2.0 * math.pi))
        base_r = 0.5 + 0.35 * np.sin(fx * xx + px) * np.cos(fy * yy + py)
        base_g = 0.5 + 0.35 * np.cos(0.7 * fx * xx + py) * np.sin(1.2 * fy * yy + px)
        base_b = 0.5 + 0.30 * np.sin(0.5 * (fx * xx + fy * yy) + px)
        noise = rng.normal(0.0, 0.04, size=(height, width, 3)).astype(np.float32)
        img = np.stack([base_r, base_g, base_b], axis=-1) + noise
        out[i] = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def _verify_encoded_items(
    items: list[EncodedBatchItem],
    *,
    expected_n: int,
    height: int,
    width: int,
    expect_dino: bool,
    d_txt_expected: int,
    dino_pca_dim: int,
) -> tuple[float, float]:
    """Validate FP8 binary contract, finite scales/values, and return (latent_mean, latent_std)."""
    if len(items) != expected_n:
        raise AssertionError(f"Expected {expected_n} encoded items, got {len(items)}.")

    expected_lat_shape = (32, height // 8, width // 8)
    expected_dino_shape = (height // 16, width // 16, dino_pca_dim)
    lat_tensors: list[torch.Tensor] = []

    for idx, item in enumerate(items):
        if item.latent.shape != expected_lat_shape:
            raise AssertionError(
                f"Sample {idx} latent shape {item.latent.shape} != {expected_lat_shape}"
            )
        if not (math.isfinite(item.latent.scale) and item.latent.scale > 0.0):
            raise AssertionError(f"Sample {idx} invalid latent scale: {item.latent.scale}")
        lat_f32 = dequantize_fp8_e4m3fn(item.latent.raw_bytes, item.latent.shape, item.latent.scale)
        if not bool(torch.isfinite(lat_f32).all()):
            raise AssertionError(f"Sample {idx} dequantized latent contains NaN/Inf!")
        lat_tensors.append(lat_f32)

        if expect_dino:
            if item.dino_pca is None:
                raise AssertionError(f"Sample {idx} missing dino_pca payload.")
            if item.dino_pca.shape != expected_dino_shape:
                raise AssertionError(
                    f"Sample {idx} dino_pca shape {item.dino_pca.shape} != {expected_dino_shape}"
                )
            if not (math.isfinite(item.dino_pca.scale) and item.dino_pca.scale > 0.0):
                raise AssertionError(f"Sample {idx} invalid dino scale: {item.dino_pca.scale}")
            dino_f32 = dequantize_fp8_e4m3fn(
                item.dino_pca.raw_bytes, item.dino_pca.shape, item.dino_pca.scale
            )
            if not bool(torch.isfinite(dino_f32).all()):
                raise AssertionError(f"Sample {idx} dequantized dino_pca contains NaN/Inf!")
        elif item.dino_pca is not None:
            raise AssertionError(
                f"Sample {idx} unexpectedly included dino_pca payload when expect_dino=False."
            )

        if item.text_emb.shape != (item.caption_len, d_txt_expected):
            raise AssertionError(
                f"Sample {idx} text_emb shape {item.text_emb.shape} != "
                f"({item.caption_len}, {d_txt_expected})"
            )
        if not (math.isfinite(item.text_emb.scale) and item.text_emb.scale > 0.0):
            raise AssertionError(f"Sample {idx} invalid text scale: {item.text_emb.scale}")
        if item.caption_len > 0:
            txt_f32 = dequantize_fp8_e4m3fn(
                item.text_emb.raw_bytes, item.text_emb.shape, item.text_emb.scale
            )
            if not bool(torch.isfinite(txt_f32).all()):
                raise AssertionError(f"Sample {idx} dequantized text_emb contains NaN/Inf!")
        elif item.text_emb.raw_bytes != b"" or item.text_emb.scale != 1.0:
            raise AssertionError(
                f"Sample {idx} empty caption (caption_len=0) must have raw_bytes=b'' and "
                f"scale=1.0, got len={len(item.text_emb.raw_bytes)}, scale={item.text_emb.scale}."
            )

    cat_lat = torch.stack(lat_tensors, dim=0)
    return float(cat_lat.mean().item()), float(cat_lat.std().item())


def run_tpu_smoke_check(
    encoder: Any,
    *,
    shapes: list[tuple[int, int]],
    batch_size: int,
    max_text_len: int = 64,
    iters: int = 3,
    recompile_threshold_sec: float = 10.0,
    latent_std_min: float = 0.3,
    latent_std_max: float = 2.5,
    check_latent_std: bool = True,
    d_txt_expected: int = 1024,
    dino_pca_dim: int = 64,
    resolution_tier: int = 512,
) -> list[BucketSmokeReport]:
    """Execute synthetic multi-bucket + partial-tail smoke test on an encoder instance."""
    if not shapes:
        raise ValueError("shapes must contain at least one (height, width) bucket.")
    if iters < 2:
        raise ValueError("iters must be >= 2 to verify repeat-pass non-recompilation.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if max_text_len < 1:
        raise ValueError(f"max_text_len must be >= 1, got {max_text_len}.")

    inferred_tiers = {_infer_shape_tier(h, w) for h, w in shapes}
    if len(inferred_tiers) > 1:
        raise ValueError(
            "Mixed 512px and 1024px bucket shapes in a single smoke run are not supported: "
            f"{shapes}."
        )

    is_xla_backend = str(getattr(encoder, "backend", "xla")).strip().lower() == "xla"
    if hasattr(encoder, "_xla_warmup_buckets_target"):
        cur_target = int(getattr(encoder, "_xla_warmup_buckets_target", 8))
        encoder._xla_warmup_buckets_target = max(cur_target, 8, len(shapes))

    expect_dino = (
        True if resolution_tier == 512 else bool(getattr(encoder, "save_dino_1024", False))
    )
    reports: list[BucketSmokeReport] = []
    cur_bs = max(1, int(batch_size))
    initial_warns = int(getattr(encoder, "_xla_recompile_warnings", 0))

    for s_idx, (h, w) in enumerate(shapes):
        warns_before = int(getattr(encoder, "_xla_recompile_warnings", 0))
        if hasattr(encoder, "effective_batch_size"):
            cur_bs = min(cur_bs, int(encoder.effective_batch_size(resolution_tier)))
        rgb = generate_synthetic_rgb_batch(cur_bs, h, w, seed=100 + s_idx)
        prompts = [_SAMPLE_PROMPTS[(i + s_idx) % len(_SAMPLE_PROMPTS)] for i in range(cur_bs)]

        first_sec = 0.0
        repeat_secs: list[float] = []
        lat_mean = 0.0
        lat_std = 0.0

        for it in range(iters):
            t0 = time.perf_counter()
            items = encoder.encode_batch(
                rgb_batch_u8=rgb,
                prompts=prompts,
                resolution_tier=resolution_tier,
                max_text_len=max_text_len,
                encode_dino=expect_dino,
            )
            elapsed = time.perf_counter() - t0
            timing = getattr(encoder, "last_batch_timing_ms", None) or {}

            if it == 0:
                first_sec = elapsed
                lat_mean, lat_std = _verify_encoded_items(
                    items,
                    expected_n=cur_bs,
                    height=h,
                    width=w,
                    expect_dino=expect_dino,
                    d_txt_expected=d_txt_expected,
                    dino_pca_dim=dino_pca_dim,
                )
                if check_latent_std and not (latent_std_min <= lat_std <= latent_std_max):
                    raise AssertionError(
                        f"Bucket {h}x{w} latent_std={lat_std:.4f} outside expected range "
                        f"[{latent_std_min:.2f}, {latent_std_max:.2f}] (mean={lat_mean:.4f})."
                    )
                # Refresh active batch size if XLA HBM OOM stepped down (e.g. 64 -> 48)
                if hasattr(encoder, "effective_batch_size"):
                    new_bs = int(encoder.effective_batch_size(resolution_tier))
                    if new_bs < cur_bs:
                        logging.warning(
                            "Smoke test detected OOM batch-size backoff %d -> %d; "
                            "adjusting subsequent steady-state passes to bs=%d.",
                            cur_bs,
                            new_bs,
                            new_bs,
                        )
                        cur_bs = new_bs
                        rgb = rgb[:cur_bs].copy()
                        prompts = prompts[:cur_bs]
            else:
                repeat_secs.append(elapsed)
                if is_xla_backend:
                    if timing.get("xla_first_compile") is True:
                        raise AssertionError(
                            f"Unexpected XLA first-compile flag on repeat iter {it + 1} "
                            f"for {h}x{w}!"
                        )
                    if elapsed > recompile_threshold_sec:
                        raise AssertionError(
                            f"Repeat pass #{it + 1} for bucket {h}x{w} took {elapsed:.2f}s "
                            f"(> {recompile_threshold_sec:.1f}s — possible XLA recompilation)!"
                        )

        # Verify partial tail batch padding + CPU slicing on the first bucket without recompiling
        if s_idx == 0 and cur_bs > 1:
            tail_n = max(1, min(7, cur_bs - 1))
            tail_rgb = rgb[:tail_n].copy()
            tail_prompts = list(prompts[:tail_n])
            if tail_n >= 2:
                tail_prompts[-1] = ""
            t_tail_0 = time.perf_counter()
            tail_items = encoder.encode_batch(
                rgb_batch_u8=tail_rgb,
                prompts=tail_prompts,
                resolution_tier=resolution_tier,
                max_text_len=max_text_len,
                encode_dino=expect_dino,
            )
            tail_sec = time.perf_counter() - t_tail_0
            _verify_encoded_items(
                tail_items,
                expected_n=tail_n,
                height=h,
                width=w,
                expect_dino=expect_dino,
                d_txt_expected=d_txt_expected,
                dino_pca_dim=dino_pca_dim,
            )
            if tail_n >= 2 and tail_items[-1].caption_len != 0:
                raise AssertionError(
                    f"Empty prompt in tail batch must produce caption_len=0, got "
                    f"{tail_items[-1].caption_len}."
                )
            if is_xla_backend:
                tail_timing = getattr(encoder, "last_batch_timing_ms", None) or {}
                if tail_timing.get("xla_first_compile") is True:
                    raise AssertionError(
                        f"Partial tail batch (N={tail_n} < B={cur_bs}) triggered XLA compile!"
                    )
                if tail_sec > recompile_threshold_sec:
                    raise AssertionError(
                        f"Partial tail batch (N={tail_n}) took {tail_sec:.2f}s "
                        f"(> {recompile_threshold_sec:.1f}s threshold — possible XLA recompile)!"
                    )

        mean_repeat = sum(repeat_secs) / max(1, len(repeat_secs))
        steady_ips = cur_bs / max(1e-6, mean_repeat)
        warns_delta = int(getattr(encoder, "_xla_recompile_warnings", 0)) - warns_before
        reports.append(
            BucketSmokeReport(
                height=h,
                width=w,
                batch_size=cur_bs,
                first_pass_sec=first_sec,
                repeat_pass_secs=repeat_secs,
                steady_img_per_sec=steady_ips,
                latent_mean=lat_mean,
                latent_std=lat_std,
                recompile_warnings=warns_delta,
            )
        )

    total_warns = int(getattr(encoder, "_xla_recompile_warnings", 0)) - initial_warns
    if is_xla_backend and total_warns > 0:
        raise AssertionError(f"Detected {total_warns} XLA recompilation warning(s) during smoke.")
    return reports


def main() -> int:
    """CLI entrypoint for quick Google Colab TPU v6e-1 verification."""
    parser = argparse.ArgumentParser(
        description="Smoke test fp8_pipeline on Google Colab TPU v6e-1 (torch_xla / PJRT)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config_colab_v6e_10m.yaml"),
        help="Path to pipeline YAML config (default: config_colab_v6e_10m.yaml).",
    )
    parser.add_argument(
        "--shapes",
        default="512x512,640x416,448x608",
        help="Comma-separated HxW bucket resolutions to verify (default: 512x512,640x416,448x608).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for batch_size_512 (e.g., 48 if 64 hits HBM OOM).",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=3,
        help="Iterations per bucket shape (>= 2: iter 1 compiles, iter 2..N measure steady-state).",
    )
    parser.add_argument(
        "--recompile-threshold-sec",
        type=float,
        default=10.0,
        help="Fail if any repeat pass exceeds this latency in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--latent-std-min",
        type=float,
        default=0.3,
        help="Minimum acceptable dequantized latent_std (default: 0.3).",
    )
    parser.add_argument(
        "--latent-std-max",
        type=float,
        default=2.5,
        help="Maximum acceptable dequantized latent_std (default: 2.5).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Accelerator device (auto, xla, tpu, cuda, or cpu).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    cfg = load_config(args.config)
    shapes = parse_shapes(args.shapes)
    tiers = {_infer_shape_tier(h, w) for h, w in shapes}
    if len(tiers) > 1:
        parser.error(
            "Mixed 512px and 1024px bucket shapes in --shapes are not supported in one run; "
            "specify shapes from a single resolution tier."
        )
    resolution_tier = next(iter(tiers))
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size must be >= 1.")
        if resolution_tier == 1024:
            cfg.runtime.batch_size_1024 = int(args.batch_size)
        else:
            cfg.runtime.batch_size_512 = int(args.batch_size)

    pool_key = "golden_pool" if resolution_tier == 1024 else "base_pool"
    default_text_len = 128 if resolution_tier == 1024 else 64
    mix_sec = cfg.raw.get("dataset_mix") or {}
    pool_sec = mix_sec.get(pool_key) or {}
    max_text_len = int(pool_sec.get("max_text_len", default_text_len))
    txt_sec = (cfg.raw.get("models") or {}).get("text_encoder") or {}
    d_txt_expected = int(txt_sec.get("expected_hidden_size", 1024))
    dino_pca_dim = int((cfg.raw.get("tensor_contract") or {}).get("dino_pca_dim", 64))

    manifest = ModelsManifest.load(cfg.models_manifest_path)
    pca = require_dino_pca(cfg.pca_path)
    encoder = UnifiedFP8Encoder(manifest=manifest, pca=pca, cfg=cfg, device=args.device)
    try:
        bs = encoder.effective_batch_size(resolution_tier)
        reports = run_tpu_smoke_check(
            encoder,
            shapes=shapes,
            batch_size=bs,
            max_text_len=max_text_len,
            iters=args.iters,
            recompile_threshold_sec=args.recompile_threshold_sec,
            latent_std_min=args.latent_std_min,
            latent_std_max=args.latent_std_max,
            d_txt_expected=d_txt_expected,
            dino_pca_dim=dino_pca_dim,
            resolution_tier=resolution_tier,
        )
    finally:
        encoder.close()

    print("\n=== TPU v6e-1 Smoke Test PASSED ===")
    for rep in reports:
        rep_str = ", ".join(f"{s:.3f}s" for s in rep.repeat_pass_secs)
        print(
            f"  bucket {rep.height}x{rep.width} (bs={rep.batch_size}): "
            f"first={rep.first_pass_sec:.2f}s | repeat=[{rep_str}] | "
            f"steady={rep.steady_img_per_sec:.1f} img/s | "
            f"latent_mean={rep.latent_mean:+.4f}, latent_std={rep.latent_std:.4f}"
        )
    avg_ips = sum(r.steady_img_per_sec for r in reports) / max(1, len(reports))
    print(f"  mean steady-state throughput: {avg_ips:.1f} img/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
