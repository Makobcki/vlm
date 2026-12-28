"""4-NFE CFG-free DMD2 and N-step CFG inference CLI for U-DiT-0.4B (CUDA 13.4 sm_120f)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

try:
    from scripts.udit_bridge import UDiTEngine
except ImportError:
    from udit_bridge import UDiTEngine


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert contiguous float32 array to raw uint16 BF16 (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    out = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
    return np.where(np.isnan(f32), np.uint16(0x7FC0), out)


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 array to float32."""
    return (np.ascontiguousarray(arr, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(
        np.float32
    )


def main() -> int:
    """Run U-DiT-0.4B latent sampling on GPU via libudit_sm120f.so."""
    parser = argparse.ArgumentParser(description="U-DiT-0.4B 4-NFE DMD2 / CFG inference script")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional .udit checkpoint")
    parser.add_argument("--height", type=int, default=None, help="Height (multiple of 32px)")
    parser.add_argument("--width", type=int, default=None, help="Width (multiple of 32px)")
    parser.add_argument("--text-len", type=int, default=128, help="Prompt token length <= 256")
    parser.add_argument("--nfe", type=int, default=4, help="Euler NFE steps (default 4 for DMD2)")
    parser.add_argument("--shift-alpha", type=float, default=3.0, help="Flow shift alpha")
    parser.add_argument("--cfg-scale", type=float, default=1.0, help="1.0 = CFG-free DMD2")
    parser.add_argument("--precision", choices=["bf16", "fp8", "mxfp8"], default=None)
    parser.add_argument(
        "--looped", action="store_true", default=None, help="Enable Looped-DiT v1.1"
    )
    parser.add_argument("--save-latent", type=Path, default=None, help="Save latent .npy output")
    args = parser.parse_args()

    cfg: dict[str, object] = {}
    if args.config is not None:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))

    if args.precision is not None:
        cfg["precision"] = args.precision
    elif "precision" not in cfg:
        cfg["precision"] = "fp8"

    if args.looped is not None:
        cfg["looped_dit_v11"] = args.looped
    elif "looped_dit_v11" not in cfg:
        cfg["looped_dit_v11"] = False

    default_res = int(cfg.get("resolution", 1024))
    if args.height is not None:
        cfg["target_height"] = args.height
    elif "target_height" not in cfg:
        cfg["target_height"] = default_res

    if args.width is not None:
        cfg["target_width"] = args.width
    elif "target_width" not in cfg:
        cfg["target_width"] = default_res

    height = int(cfg["target_height"])
    width = int(cfg["target_width"])
    if height <= 0 or height % 32 != 0 or width <= 0 or width % 32 != 0:
        parser.error(f"height and width must be positive multiples of 32, got {height}x{width}")
    if args.text_len <= 0:
        parser.error(f"--text-len must be > 0, got {args.text_len}")
    if args.nfe <= 0:
        parser.error(f"--nfe must be > 0, got {args.nfe}")
    if not np.isfinite(args.shift_alpha) or args.shift_alpha <= 0.0:
        parser.error(f"--shift-alpha must be finite and > 0, got {args.shift_alpha}")

    with UDiTEngine(config=cfg, allocate_train_state=False, allocate_aux_heads=False) as engine:
        if args.checkpoint is not None:
            engine.load_checkpoint(args.checkpoint)

        budget = engine.get_budget()
        d_txt = int(cfg.get("d_txt", 1024))
        rng = np.random.default_rng(42)
        txt = _f32_to_bf16_u16(
            rng.standard_normal((1, args.text_len, d_txt)).astype(np.float32) * 0.25
        )
        mask = np.ones((1, args.text_len), dtype=np.uint8)
        txt_u = np.zeros_like(txt) if args.cfg_scale > 1.0001 else None
        mask_u = np.zeros_like(mask) if args.cfg_scale > 1.0001 else None

        # Warmup 1 step before timing (matching udit_infer_main.cu)
        engine.sample_euler_bf16(
            txt_hidden_bf16=txt,
            text_mask=mask,
            height=height,
            width=width,
            nfe_steps=1,
            shift_alpha=args.shift_alpha,
            cfg_scale=args.cfg_scale,
            txt_uncond_bf16=txt_u,
            mask_uncond=mask_u,
        )

        t0 = time.perf_counter()
        latent_bf16 = engine.sample_euler_bf16(
            txt_hidden_bf16=txt,
            text_mask=mask,
            height=height,
            width=width,
            nfe_steps=args.nfe,
            shift_alpha=args.shift_alpha,
            cfg_scale=args.cfg_scale,
            txt_uncond_bf16=txt_u,
            mask_uncond=mask_u,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        print(
            f"Sampled latent {tuple(latent_bf16.shape)} | "
            f"backbone={budget.backbone_total / 1e6:.2f}M | "
            f"NFE={args.nfe} | {dt_ms:.2f} ms ({dt_ms / args.nfe:.2f} ms/NFE)"
        )
        if args.save_latent is not None:
            args.save_latent.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.save_latent, _bf16_u16_to_f32(latent_bf16))
            print(f"Saved latent to {args.save_latent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
