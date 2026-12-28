"""Memory-safe validation renderer on 8 GB VRAM using CPU EMA (0.999) + temporary FLUX.2 VAE."""

from __future__ import annotations

import gc
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from .ema import DualCPUEMA
from .optimizers import HybridOptimizer
from .schedules import shift_timesteps

logger = logging.getLogger(__name__)


def _build_default_val_items(
    device: torch.device,
    resolution: int = 512,
    text_dim: int = 1024,
    max_prompts: int = 2,
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """Build deterministic synthetic fallback prompts if `val_prompts.pt` does not exist yet."""
    g = torch.Generator(device="cpu").manual_seed(12345)
    null_emb = torch.zeros((1, text_dim), dtype=torch.bfloat16)
    items: list[dict[str, Any]] = []
    for i in range(max_prompts):
        emb = torch.randn((16, text_dim), generator=g, dtype=torch.float32) * 0.2
        items.append(
            {
                "name": f"synthetic_{i}",
                "prompt": f"synthetic test prompt {i}",
                "negative": "low quality",
                "text_emb": emb.to(torch.bfloat16),
                "bucket_512": (resolution, resolution),
                "bucket_1024": (1024, 1024),
            }
        )
    return items, null_emb


def load_val_assets(
    val_prompts_path: str | Path | None,
    null_emb_path: str | Path | None,
    *,
    resolution: int = 512,
    text_dim: int = 1024,
    max_prompts: int | None = None,
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """Load precomputed `val_prompts.pt` and `null_text_emb.pt` (with synthetic fallback)."""
    vp = Path(val_prompts_path) if val_prompts_path else None
    np_path = Path(null_emb_path) if null_emb_path else None

    if vp is not None and vp.is_file():
        data = torch.load(vp, map_location="cpu", weights_only=False)
        items = list(data.get("prompts", []))
        null_emb = data.get("null_text_emb")
        if null_emb is None and np_path is not None and np_path.is_file():
            null_data = torch.load(np_path, map_location="cpu", weights_only=False)
            null_emb = null_data["emb"] if isinstance(null_data, dict) else null_data
        if null_emb is None:
            null_emb = torch.zeros((1, text_dim), dtype=torch.bfloat16)
        if max_prompts is not None and max_prompts > 0:
            items = items[:max_prompts]
        return items, null_emb

    logger.warning(
        "val_prompts.pt not found at %s; using synthetic prompts for validation smoke render.",
        vp,
    )
    return _build_default_val_items(
        device=torch.device("cpu"),
        resolution=resolution,
        text_dim=text_dim,
        max_prompts=max_prompts or 2,
    )


def _pad_pair_text(
    cond_emb: torch.Tensor,
    uncond_emb: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare `(cond_emb, cond_mask, uncond_emb, uncond_mask)` on `device`."""
    c = cond_emb.to(device=device, dtype=dtype)
    if c.ndim == 2:
        c = c.unsqueeze(0)
    u = uncond_emb.to(device=device, dtype=dtype)
    if u.ndim == 2:
        u = u.unsqueeze(0)
    c_mask = torch.ones((c.shape[0], c.shape[1]), device=device, dtype=torch.uint8)
    u_mask = torch.ones((u.shape[0], u.shape[1]), device=device, dtype=torch.uint8)
    return c, c_mask, u, u_mask


def _load_flux2_vae_decoder(manifest_path: str | Path, device: torch.device) -> Any:
    """Load ONLY `vae.decoder` + `vae.post_quant_conv` + `vae.bn` from cached `FLUX.2 VAE`."""
    from diffusers import AutoencoderKLFlux2
    from fp8_pipeline.models import ModelsManifest

    manifest = ModelsManifest.load(Path(manifest_path))
    vae_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if manifest.flux2_vae.subfolder:
        vae_kwargs["subfolder"] = manifest.flux2_vae.subfolder
    vae = AutoencoderKLFlux2.from_pretrained(manifest.flux2_vae.local_dir, **vae_kwargs).eval()
    if hasattr(vae, "encoder"):
        vae.encoder = None
    if hasattr(vae, "quant_conv"):
        vae.quant_conv = None
    gc.collect()
    return vae.to(device=device, dtype=torch.bfloat16)


def _save_image_grid(images: list[np.ndarray], labels: list[str], out_path: Path) -> Path:
    """Arrange rendered RGB uint8 images into a compact labeled PNG grid."""
    n = len(images)
    cols = max(1, min(4, math.ceil(math.sqrt(n))))
    rows = math.ceil(n / cols)
    cell_w = max(img.shape[1] for img in images)
    cell_h = max(img.shape[0] for img in images)
    pad = 8
    label_h = 20

    canvas = Image.new(
        "RGB",
        (cols * (cell_w + pad) + pad, rows * (cell_h + label_h + pad) + pad),
        (20, 20, 24),
    )
    draw = ImageDraw.Draw(canvas)
    for idx, (arr, label) in enumerate(zip(images, labels, strict=True)):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + label_h + pad)
        im = Image.fromarray(arr, mode="RGB")
        im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + (cell_h - im.height) // 2))
        draw.text((x0 + 4, y0 + cell_h + 2), label[:42], fill=(220, 220, 225))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        canvas.save(tmp_path, format="PNG")
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return out_path


def run_validation_step(
    model: torch.nn.Module,
    optimizer: HybridOptimizer,
    ema: DualCPUEMA,
    *,
    step: int,
    output_dir: str | Path = "outputs/val",
    val_prompts_path: str | Path | None = "pipeline_state/val_prompts.pt",
    null_emb_path: str | Path | None = "pipeline_state/null_text_emb.pt",
    manifest_path: str | Path = "pipeline_state/models_manifest.json",
    resolution: int = 512,
    shift_alpha: float = 2.0,
    cfg_scale: float = 4.5,
    nfe_steps: int = 25,
    seed: int = 1234,
    max_prompts: int | None = None,
    device: torch.device | str = "cuda",
    model_dtype: torch.dtype = torch.bfloat16,
    decode_vae: bool = True,
    cloud_backup: Any | None = None,
) -> dict[str, Any]:
    """Generate validation renders from CPU EMA (0.999) + temporary FLUX.2 VAE decoder.

    Frees gradients before rendering, swaps live GPU weights to CPU via `ema.swap_to_model`,
    generates latents strictly at batch=1, restores live weights, then temporarily loads
    only `vae.decoder` + `vae.bn` to decode one image at a time so peak VRAM stays < 7.5 GB.
    """
    dev = torch.device(device)
    raw_model = getattr(model, "_orig_mod", model)
    was_training = raw_model.training

    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    items, null_emb = load_val_assets(
        val_prompts_path=val_prompts_path,
        null_emb_path=null_emb_path,
        resolution=resolution,
        text_dim=int(raw_model.cfg.d_txt),
        max_prompts=max_prompts,
    )
    if not items:
        return {"skipped": True, "reason": "no_val_prompts"}

    # 1. Sample latents with CPU EMA (0.999), swapping live weights to CPU (no VRAM doubling)
    latents_cpu: list[torch.Tensor] = []
    labels: list[str] = []
    bucket_key = "bucket_1024" if resolution >= 1024 else "bucket_512"

    t_lin = torch.linspace(1.0, 0.0, nfe_steps + 1, device=dev, dtype=torch.float32)
    t_sched = shift_timesteps(t_lin, shift_alpha)
    t_sched_cpu = t_sched.detach().cpu().tolist()

    raw_model.eval()
    try:
        with ema.swap_to_model(raw_model, which="fast"), torch.inference_mode():
            for idx, item in enumerate(items):
                bh, bw = item.get(bucket_key, (resolution, resolution))
                bh = int(bh)
                bw = int(bw)
                h8, w8 = bh // 8, bw // 8
                g = torch.Generator(device="cpu").manual_seed(int(seed) + idx)
                x = torch.randn((1, 32, h8, w8), generator=g, dtype=torch.float32).to(
                    device=dev, dtype=model_dtype
                )
                cond_emb = item["text_emb"]
                uncond_emb = item.get("neg_emb", null_emb)
                c_emb, c_mask, u_emb, u_mask = _pad_pair_text(
                    cond_emb, uncond_emb, dev, model_dtype
                )

                for s_i in range(nfe_steps):
                    t_cur = t_sched[s_i].view(1)
                    dt = float(t_sched_cpu[s_i] - t_sched_cpu[s_i + 1])
                    v_c = raw_model(x, t_cur, c_emb, c_mask, mask_ratio=0.0, run_repa=False).v_pred
                    if cfg_scale > 1.0001:
                        v_u = raw_model(
                            x, t_cur, u_emb, u_mask, mask_ratio=0.0, run_repa=False
                        ).v_pred
                        v = v_u + cfg_scale * (v_c - v_u)
                        del v_u
                    else:
                        v = v_c
                    x = (x.float() - dt * v.float()).to(model_dtype)
                    del v_c, v

                latents_cpu.append(x.detach().float().cpu())
                labels.append(str(item.get("name", f"p{idx}")) + f" ({bw}x{bh})")
                del x, c_emb, c_mask, u_emb, u_mask
    finally:
        del t_lin, t_sched
        if was_training:
            raw_model.train()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Decode latents one-by-one using ONLY FLUX.2 VAE decoder + bn (~0.16 GB VRAM)
    out_path = Path(output_dir) / f"step_{step:06d}.png"
    rendered_imgs: list[np.ndarray] = []

    if decode_vae:
        from fp8_pipeline.encoders import flux2_bn_denormalize

        vae: Any | None = None
        try:
            vae = _load_flux2_vae_decoder(manifest_path, dev)
            with torch.inference_mode():
                for lat in latents_cpu:
                    lat_dev = lat.to(dev)
                    dn = flux2_bn_denormalize(lat_dev, vae)
                    rec = vae.decode(dn.to(torch.bfloat16), return_dict=False)[0].float()
                    rgb = ((rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 0.5).clip(0.0, 1.0)
                    rendered_imgs.append((rgb * 255.0).round().astype(np.uint8))
                    del lat_dev, dn, rec
        finally:
            vae = None
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        _save_image_grid(rendered_imgs, labels, out_path)
        logger.info("Saved validation grid (%d images) -> %s", len(rendered_imgs), out_path)
        if cloud_backup is not None:
            cloud_backup.submit(out_path, f"val_samples/{out_path.name}")

    peak_gb = float(torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    return {
        "step": step,
        "num_images": len(latents_cpu),
        "grid_path": str(out_path) if decode_vae else None,
        "peak_vram_gb": peak_gb,
        "latent_std": float(torch.cat([lat.reshape(-1) for lat in latents_cpu]).std().item()),
    }
