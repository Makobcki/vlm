"""Pre-caching pipeline for U-DiT-0.4B training shards (.uditshard).

Implements RFC Section 1 & 4.1 contracts:
  - Aspect-ratio bucketing (AR 1:3 .. 3:1) rounded to multiples of 32px.
  - Dual-style VLM caption sampling (short tag prompt vs dense descriptive prompt),
    5-10% typography quota tracking, and 10% empty-text CFG dropout.
  - Frozen FLUX.2 VAE (AutoencoderKLFlux2, 32ch, f=8) with 128-channel vae.bn subpixel
    normalization after 2x2 patchification (PixelUnshuffle(2)).
  - Frozen Qwen3.5-0.8B hidden_states[-2] (no system prompt, L <= 256, attention_mask).
  - Optional frozen DINOv3 patch-16 features (stripping CLS + register tokens).
  - Offline --synthetic-demo mode to generate valid .uditshard binaries without downloads.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

UDIT_SHARD_MAGIC = 0x3144524148534455
UDIT_SHARD_VERSION = 1


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 numpy array to raw uint16 BF16 storage (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    out = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    return np.where(np.isnan(f32), np.uint16(0x7FC0), out)


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 storage to float32 numpy array."""
    u32 = arr.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def generate_ar_buckets(
    base_res: int,
    step: int = 32,
    min_ar: float = 1.0 / 3.0,
    max_ar: float = 3.0,
) -> list[tuple[int, int]]:
    """Generate Aspect Ratio Buckets covering [1:3, 3:1] with sides divisible by 32px.

    Args:
        base_res: Target square resolution (256, 512, or 1024).
        step: Spatial divisibility constraint (32px for stride-32 core DiT).
        min_ar: Minimum width/height aspect ratio.
        max_ar: Maximum width/height aspect ratio.

    Returns:
        Sorted list of unique (height, width) buckets with area close to base_res^2.
    """
    target_area = float(base_res * base_res)
    buckets: set[tuple[int, int]] = {(base_res, base_res)}
    min_side = max(step * 2, int(round(math.sqrt(target_area / max_ar) / step)) * step)
    max_side = int(round(math.sqrt(target_area * max_ar) / step)) * step

    for h in range(min_side, max_side + step, step):
        w = max(step * 2, int(round((target_area / h) / step)) * step)
        ar = w / h
        if min_ar <= ar <= max_ar:
            buckets.add((h, w))
    return sorted(buckets)


def assign_bucket(width: int, height: int, buckets: list[tuple[int, int]]) -> tuple[int, int]:
    """Assign an image (width, height) to the closest aspect-ratio bucket."""
    ar = width / max(1, height)
    return min(buckets, key=lambda hw: abs(math.log((hw[1] / hw[0]) / ar)))


def select_training_caption(
    short_caption: str,
    dense_caption: str,
    rng: random.Random,
    cfg_dropout: float = 0.10,
) -> tuple[str, bool]:
    """Sample dual-style caption with 10% CFG empty-string dropout (RFC Section 4.1)."""
    if rng.random() < cfg_dropout:
        return "", True
    chosen = short_caption if rng.random() < 0.5 else dense_caption
    return chosen, False


def apply_flux2_bn_norm(
    latent_nchw: np.ndarray,
    bn_mean_128: np.ndarray,
    bn_var_128: np.ndarray,
    eps: float = 1e-4,
    inverse: bool = False,
) -> np.ndarray:
    """Apply or invert FLUX.2 VAE 128-channel patchified BatchNorm normalization.

    Operates on [C=32, H/8, W/8] by folding 2x2 spatial patches into 128 channels
    (matching AutoencoderKLFlux2 vae.bn), applying (x - mean) / sqrt(var + eps), and unfolding.
    """
    c, h8, w8 = latent_nchw.shape
    if c != 32 or h8 % 2 != 0 or w8 % 2 != 0:
        raise ValueError(f"Expected [32, even, even] FLUX.2 latent, got {latent_nchw.shape}")
    h16, w16 = h8 // 2, w8 // 2
    patched = latent_nchw.reshape(c, h16, 2, w16, 2).transpose(0, 2, 4, 1, 3).reshape(128, h16, w16)
    std = np.sqrt(bn_var_128.astype(np.float32) + eps).reshape(128, 1, 1)
    mean = bn_mean_128.astype(np.float32).reshape(128, 1, 1)
    if inverse:
        normed = patched * std + mean
    else:
        normed = (patched - mean) / std
    return normed.reshape(c, 2, 2, h16, w16).transpose(0, 3, 1, 4, 2).reshape(c, h8, w8)


@dataclass
class ShardSpec:
    """Binary layout specification of a .uditshard file."""

    num_samples: int
    latent_c: int
    height: int
    width: int
    text_len: int
    d_txt: int
    d_dino: int = 0
    d_teacher: int = 0


def _pack_shard_header(spec: ShardSpec) -> bytes:
    """Serialize a 44-byte .uditshard v1 binary header."""
    return struct.pack(
        "<QI8i",
        UDIT_SHARD_MAGIC,
        UDIT_SHARD_VERSION,
        spec.num_samples,
        spec.latent_c,
        spec.height,
        spec.width,
        spec.text_len,
        spec.d_txt,
        spec.d_dino,
        spec.d_teacher,
    )


def _validate_shard_spec(spec: ShardSpec) -> None:
    """Validate ShardSpec dimensions before writing a .uditshard file."""
    if spec.num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {spec.num_samples}")
    if spec.latent_c <= 0 or spec.text_len <= 0 or spec.d_txt <= 0:
        raise ValueError(
            f"latent_c, text_len, and d_txt must be > 0, got "
            f"({spec.latent_c}, {spec.text_len}, {spec.d_txt})"
        )
    if spec.height <= 0 or spec.width <= 0 or spec.height % 16 != 0 or spec.width % 16 != 0:
        raise ValueError(
            f"height and width must be positive multiples of 16, got ({spec.height}, {spec.width})"
        )
    if spec.d_dino < 0 or spec.d_teacher < 0:
        raise ValueError(
            f"d_dino and d_teacher must be >= 0, got ({spec.d_dino}, {spec.d_teacher})"
        )


def write_synthetic_shard(path: str | Path, spec: ShardSpec, seed: int = 1234) -> Path:
    """Write a deterministic synthetic .uditshard binary readable by C++ ShardDatasetReader."""
    _validate_shard_spec(spec)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    with out_path.open("wb") as f:
        f.write(_pack_shard_header(spec))
        h8, w8 = spec.height // 8, spec.width // 8
        h16, w16 = spec.height // 16, spec.width // 16
        for i in range(spec.num_samples):
            lat = rng.standard_normal((spec.latent_c, h8, w8)).astype(np.float32) * 0.5
            txt = rng.standard_normal((spec.text_len, spec.d_txt)).astype(np.float32) * 0.25
            # Simulate variable prompt lengths + 10% empty CFG dropout
            mask = np.zeros((spec.text_len,), dtype=np.uint8)
            if i % 10 != 0:
                valid = int(rng.integers(max(1, spec.text_len // 4), spec.text_len + 1))
                mask[:valid] = 1
            f.write(f32_to_bf16_u16(lat).tobytes())
            f.write(f32_to_bf16_u16(txt).tobytes())
            f.write(mask.tobytes())
            if spec.d_dino > 0:
                dino = rng.standard_normal((h16, w16, spec.d_dino)).astype(np.float32)
                f.write(f32_to_bf16_u16(dino).tobytes())
            if spec.d_teacher > 0:
                tv = rng.standard_normal((spec.latent_c, h8, w8)).astype(np.float32) * 0.5
                tf0 = rng.standard_normal((h16, w16, spec.d_teacher)).astype(np.float32)
                tf1 = rng.standard_normal((h16, w16, spec.d_teacher)).astype(np.float32)
                f.write(f32_to_bf16_u16(tv).tobytes())
                f.write(f32_to_bf16_u16(tf0).tobytes())
                f.write(f32_to_bf16_u16(tf1).tobytes())
    return out_path


def _center_crop_resize(img: object, width: int, height: int) -> object:
    """Aspect-preserving center crop followed by Lanczos resize to (width, height)."""
    from PIL import Image

    assert isinstance(img, Image.Image)
    src_w, src_h = img.size
    target_ar = width / height
    src_ar = src_w / max(1, src_h)
    if src_ar > target_ar:
        new_w = max(1, int(round(src_h * target_ar)))
        left = (src_w - new_w) // 2
        img = img.crop((left, 0, left + new_w, src_h))
    else:
        new_h = max(1, int(round(src_w / target_ar)))
        top = (src_h - new_h) // 2
        img = img.crop((0, top, src_w, top + new_h))
    return img.resize((width, height), Image.Resampling.LANCZOS)


def _iter_parquet_chunks(
    parquet_path: Path,
    resolution: int,
    max_samples: int | None,
    chunk_size: int,
    rng: random.Random,
    cfg_dropout: float,
) -> Any:
    """Stream resized uint8 RGB chunks and sampled captions from a Parquet dataset."""
    import pyarrow.parquet as pq
    from PIL import Image

    pf = pq.ParquetFile(parquet_path)
    cols = set(pf.schema_arrow.names)
    caption_cols = sorted(c for c in cols if c.startswith("caption_"))
    if caption_cols:
        needed_cols = ["image", *caption_cols]
        fallback_col = None
    else:
        fallback_col = "text" if "text" in cols else "caption"
        needed_cols = ["image", fallback_col]

    seen = 0
    rgb_buf: list[np.ndarray] = []
    cap_buf: list[tuple[str, bool]] = []

    for batch in pf.iter_batches(batch_size=chunk_size, columns=needed_cols):
        n_rows = batch.num_rows
        if max_samples is not None:
            remaining = max_samples - seen
            if remaining <= 0:
                break
            n_rows = min(n_rows, remaining)

        img_col = batch.column("image")
        cap_arrays = [batch.column(c) for c in caption_cols] if caption_cols else None
        fb_array = batch.column(fallback_col) if fallback_col is not None else None

        for idx in range(n_rows):
            img_cell = img_col[idx].as_py()
            if isinstance(img_cell, dict) and img_cell.get("bytes") is not None:
                raw_bytes = img_cell["bytes"]
            elif isinstance(img_cell, (bytes, bytearray)):
                raw_bytes = img_cell
            else:
                raise ValueError(f"Unsupported image column format in {parquet_path}")

            with Image.open(io.BytesIO(raw_bytes)) as im:
                cropped = _center_crop_resize(im.convert("RGB"), resolution, resolution)
                rgb_buf.append(np.asarray(cropped, dtype=np.uint8))

            if cap_arrays is not None:
                caps = []
                for arr in cap_arrays:
                    val = arr[idx].as_py()
                    if val is not None:
                        s = str(val).strip()
                        if s:
                            caps.append(s)
                short_cap = min(caps, key=len) if caps else ""
                dense_cap = max(caps, key=len) if caps else ""
            else:
                assert fb_array is not None
                val = fb_array[idx].as_py()
                c = "" if val is None else str(val).strip()
                short_cap, dense_cap = c, c

            cap_buf.append(
                select_training_caption(short_cap, dense_cap, rng, cfg_dropout=cfg_dropout)
            )
            seen += 1

            if len(rgb_buf) >= chunk_size:
                yield np.stack(rgb_buf, axis=0), cap_buf
                rgb_buf = []
                cap_buf = []

        if max_samples is not None and seen >= max_samples:
            break

    if rgb_buf:
        yield np.stack(rgb_buf, axis=0), cap_buf


@dataclass
class _EncoderBundle:
    """Loaded frozen encoders kept on CPU between passes so peak VRAM stays bounded."""

    vae: Any
    bn_mean_cpu: Any
    bn_std_cpu: Any
    tokenizer: Any
    txt_model: Any
    lm: Any
    d_txt: int
    dino_model: Any | None
    dino_backend: str | None
    d_dino: int
    dino_prefix_tokens: int


def _load_encoder_bundle(
    vae_id: str,
    vae_subfolder: str | None,
    text_encoder_id: str,
    dino_id: str | None,
) -> tuple[_EncoderBundle, Any]:
    """Load frozen FLUX.2 VAE, Qwen3.5-0.8B, and optional DINOv3 onto CPU."""
    try:
        import torch
        from diffusers import AutoencoderKLFlux2
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Real dataset pre-caching requires optional ML dependencies: run `uv sync --extra ml`."
        ) from exc

    vae_kwargs: dict[str, object] = {"torch_dtype": torch.bfloat16}
    if vae_subfolder:
        vae_kwargs["subfolder"] = vae_subfolder
    vae = AutoencoderKLFlux2.from_pretrained(vae_id, **vae_kwargs).eval()
    bn_mean_cpu = vae.bn.running_mean.detach().float().cpu().view(1, 128, 1, 1)
    bn_var_cpu = vae.bn.running_var.detach().float().cpu().view(1, 128, 1, 1)
    bn_eps = float(getattr(vae.config, "batch_norm_eps", 1e-4))
    bn_std_cpu = torch.sqrt(bn_var_cpu + bn_eps)

    tokenizer = AutoTokenizer.from_pretrained(text_encoder_id)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    txt_model = AutoModel.from_pretrained(text_encoder_id, torch_dtype=torch.bfloat16).eval()
    lm = getattr(txt_model, "language_model", txt_model)
    text_cfg = getattr(txt_model.config, "text_config", txt_model.config)
    d_txt = int(getattr(text_cfg, "hidden_size", 1024))

    dino_model = None
    dino_backend = None
    d_dino = 0
    dino_prefix_tokens = 1
    if dino_id:
        try:
            import timm

            dino_model = (
                timm.create_model(f"hf-hub:{dino_id}", pretrained=True, dynamic_img_size=True)
                .to(dtype=torch.bfloat16)
                .eval()
            )
            dino_backend = "timm"
            d_dino = int(dino_model.num_features)
            dino_prefix_tokens = int(getattr(dino_model, "num_prefix_tokens", 1))
        except Exception:
            dino_model = AutoModel.from_pretrained(dino_id, torch_dtype=torch.bfloat16).eval()
            dino_backend = "transformers"
            d_dino = int(dino_model.config.hidden_size)

    return (
        _EncoderBundle(
            vae=vae,
            bn_mean_cpu=bn_mean_cpu,
            bn_std_cpu=bn_std_cpu,
            tokenizer=tokenizer,
            txt_model=txt_model,
            lm=lm,
            d_txt=d_txt,
            dino_model=dino_model,
            dino_backend=dino_backend,
            d_dino=d_dino,
            dino_prefix_tokens=dino_prefix_tokens,
        ),
        torch,
    )


def _encode_chunk(
    rgb_chunk_u8: np.ndarray,
    captions: list[tuple[str, bool]],
    max_text_len: int,
    bundle: _EncoderBundle,
    img_batch_size: int,
    txt_batch_size: int,
    device: str,
    torch_mod: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Encode one chunk of RGB images & captions with sequential per-encoder GPU residency."""
    n, height, width, _ = rgb_chunk_u8.shape
    h8, w8 = height // 8, width // 8
    h16, w16 = height // 16, width // 16

    # Pass 1: Batched FLUX.2 VAE + GPU 128-ch BN normalization + GPU BF16 uint16 cast
    latents_u16 = np.empty((n, 32, h8, w8), dtype=np.uint16)
    bundle.vae.to(device)
    bn_mean_dev = bundle.bn_mean_cpu.to(device)
    bn_std_dev = bundle.bn_std_cpu.to(device)
    try:
        with torch_mod.no_grad():
            for start in range(0, n, img_batch_size):
                end = min(start + img_batch_size, n)
                x = torch_mod.from_numpy(rgb_chunk_u8[start:end]).to(
                    device=device, dtype=torch_mod.float32
                )
                x = x.permute(0, 3, 1, 2).contiguous()
                x.mul_(1.0 / 127.5).sub_(1.0)
                lat = bundle.vae.encode(x.to(torch_mod.bfloat16)).latent_dist.mean
                b, c, lh8, lw8 = lat.shape
                lh16, lw16 = lh8 // 2, lw8 // 2
                patched = (
                    lat.float()
                    .reshape(b, c, lh16, 2, lw16, 2)
                    .permute(0, 1, 3, 5, 2, 4)
                    .reshape(b, 128, lh16, lw16)
                )
                normed = (patched - bn_mean_dev) / bn_std_dev
                unpatched = (
                    normed.reshape(b, c, 2, 2, lh16, lw16)
                    .permute(0, 1, 4, 2, 5, 3)
                    .reshape(b, c, lh8, lw8)
                )
                latents_u16[start:end] = (
                    unpatched.to(torch_mod.bfloat16)
                    .contiguous()
                    .view(torch_mod.uint16)
                    .cpu()
                    .numpy()
                )
    finally:
        del bn_mean_dev, bn_std_dev
        if device == "cuda":
            bundle.vae.to("cpu")
            torch_mod.cuda.empty_cache()

    # Pass 2: Batched Qwen3.5-0.8B with dynamic batch padding + length sorting
    txt_u16 = np.zeros((n, max_text_len, bundle.d_txt), dtype=np.uint16)
    masks_u8 = np.zeros((n, max_text_len), dtype=np.uint8)
    active_indices = [i for i, (cap, is_drop) in enumerate(captions) if not is_drop and cap]
    if active_indices:
        active_indices.sort(key=lambda i: len(captions[i][0]))
        bundle.txt_model.to(device)
        try:
            with torch_mod.no_grad():
                for start in range(0, len(active_indices), txt_batch_size):
                    batch_idxs = active_indices[start : start + txt_batch_size]
                    batch_texts = [captions[i][0] for i in batch_idxs]
                    toks = bundle.tokenizer(
                        batch_texts,
                        max_length=max_text_len,
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                    )
                    input_ids = toks["input_ids"].to(device)
                    attn_mask = toks["attention_mask"].to(device)
                    out_llm = bundle.lm(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        output_hidden_states=True,
                        use_cache=False,
                    )
                    hidden = out_llm.hidden_states[-2]
                    hidden = hidden * attn_mask.unsqueeze(-1).to(hidden.dtype)
                    hidden_u16 = (
                        hidden.to(torch_mod.bfloat16)
                        .contiguous()
                        .view(torch_mod.uint16)
                        .cpu()
                        .numpy()
                    )
                    mask_np = toks["attention_mask"].to(torch_mod.uint8).cpu().numpy()
                    l_batch = hidden_u16.shape[1]
                    for bi, orig_idx in enumerate(batch_idxs):
                        txt_u16[orig_idx, :l_batch, :] = hidden_u16[bi]
                        masks_u8[orig_idx, :l_batch] = mask_np[bi]
        finally:
            if device == "cuda":
                bundle.txt_model.to("cpu")
                torch_mod.cuda.empty_cache()

    # Pass 3 (optional): Batched DINOv3 with GPU ImageNet normalization + BF16 uint16 cast
    dino_u16: np.ndarray | None = None
    if bundle.dino_model is not None and bundle.d_dino > 0:
        dino_u16 = np.empty((n, h16, w16, bundle.d_dino), dtype=np.uint16)
        bundle.dino_model.to(device)
        mean_im = torch_mod.tensor(
            [0.485, 0.456, 0.406], device=device, dtype=torch_mod.float32
        ).view(1, 3, 1, 1)
        std_im = torch_mod.tensor(
            [0.229, 0.224, 0.225], device=device, dtype=torch_mod.float32
        ).view(1, 3, 1, 1)
        n_patches = h16 * w16
        try:
            with torch_mod.no_grad():
                for start in range(0, n, img_batch_size):
                    end = min(start + img_batch_size, n)
                    b = end - start
                    x = torch_mod.from_numpy(rgb_chunk_u8[start:end]).to(
                        device=device, dtype=torch_mod.float32
                    )
                    x = x.permute(0, 3, 1, 2).contiguous()
                    x.mul_(1.0 / 255.0).sub_(mean_im).div_(std_im)
                    x = x.to(torch_mod.bfloat16)
                    if bundle.dino_backend == "timm":
                        feats = bundle.dino_model.forward_features(x)
                        p0 = bundle.dino_prefix_tokens
                        patch_toks = feats[:, p0 : p0 + n_patches].reshape(
                            b, h16, w16, bundle.d_dino
                        )
                    else:
                        d_out = bundle.dino_model(pixel_values=x).last_hidden_state
                        patch_toks = d_out[:, -n_patches:].reshape(b, h16, w16, bundle.d_dino)
                    dino_u16[start:end] = (
                        patch_toks.to(torch_mod.bfloat16)
                        .contiguous()
                        .view(torch_mod.uint16)
                        .cpu()
                        .numpy()
                    )
        finally:
            del mean_im, std_im
            if device == "cuda":
                bundle.dino_model.to("cpu")
                torch_mod.cuda.empty_cache()

    return latents_u16, txt_u16, masks_u8, dino_u16


def _write_encoded_chunk(
    f: BinaryIO,
    latents_u16: np.ndarray,
    txt_u16: np.ndarray,
    masks_u8: np.ndarray,
    dino_u16: np.ndarray | None,
) -> None:
    """Append encoded chunk samples to an open .uditshard stream in v1 interleaved layout."""
    for i in range(latents_u16.shape[0]):
        f.write(latents_u16[i].tobytes())
        f.write(txt_u16[i].tobytes())
        f.write(masks_u8[i].tobytes())
        if dino_u16 is not None:
            f.write(dino_u16[i].tobytes())


def build_from_parquet(
    parquet_path: Path,
    output_shard: Path,
    resolution: int,
    max_text_len: int,
    vae_id: str,
    vae_subfolder: str | None,
    text_encoder_id: str,
    dino_id: str | None,
    cfg_dropout: float,
    max_samples: int | None = 256,
    encode_batch_size: int | None = None,
    chunk_size: int = 256,
) -> Path:
    """Stream-encode real images & captions from Parquet into a .uditshard on an 8GB GPU.

    Processes chunks sequentially and keeps only one encoder on GPU per pass so both peak
    host RAM and peak VRAM remain flat regardless of dataset size.
    """
    if resolution <= 0 or resolution % 32 != 0:
        raise ValueError(f"resolution must be a positive multiple of 32, got {resolution}")
    if max_text_len <= 0:
        raise ValueError(f"max_text_len must be > 0, got {max_text_len}")
    bundle, torch = _load_encoder_bundle(
        vae_id=vae_id,
        vae_subfolder=vae_subfolder,
        text_encoder_id=text_encoder_id,
        dino_id=dino_id,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_bs = max(1, encode_batch_size) if encode_batch_size is not None else 8
    txt_bs = max(1, encode_batch_size) if encode_batch_size is not None else 16
    effective_chunk = max(1, chunk_size)
    rng = random.Random(42)

    output_shard.parent.mkdir(parents=True, exist_ok=True)
    spec = ShardSpec(
        num_samples=0,
        latent_c=32,
        height=resolution,
        width=resolution,
        text_len=max_text_len,
        d_txt=bundle.d_txt,
        d_dino=bundle.d_dino,
        d_teacher=0,
    )
    total_written = 0
    with output_shard.open("wb") as f:
        f.write(_pack_shard_header(spec))
        for rgb_chunk_u8, captions in _iter_parquet_chunks(
            parquet_path=parquet_path,
            resolution=resolution,
            max_samples=max_samples,
            chunk_size=effective_chunk,
            rng=rng,
            cfg_dropout=cfg_dropout,
        ):
            latents_u16, txt_u16, masks_u8, dino_u16 = _encode_chunk(
                rgb_chunk_u8=rgb_chunk_u8,
                captions=captions,
                max_text_len=max_text_len,
                bundle=bundle,
                img_batch_size=img_bs,
                txt_batch_size=txt_bs,
                device=device,
                torch_mod=torch,
            )
            _write_encoded_chunk(f, latents_u16, txt_u16, masks_u8, dino_u16)
            total_written += int(latents_u16.shape[0])

        spec.num_samples = total_written
        f.seek(0)
        f.write(_pack_shard_header(spec))

    del bundle
    if device == "cuda":
        torch.cuda.empty_cache()
    return output_shard


def build_from_manifest(
    manifest_jsonl: Path,
    output_dir: Path,
    base_res: int,
    max_text_len: int,
    vae_id: str,
    text_encoder_id: str,
    dino_id: str | None,
    cfg_dropout: float,
    vae_subfolder: str | None = "vae",
    encode_batch_size: int | None = None,
    chunk_size: int = 256,
) -> list[Path]:
    """Stream-encode a JSONL manifest into aspect-ratio bucketed .uditshard files.

    Opens each image file once, applies aspect-preserving center-crop + Lanczos resize,
    and runs batched sequential GPU encoding (one encoder resident on GPU at a time).
    """
    if base_res <= 0 or base_res % 32 != 0:
        raise ValueError(f"base_res must be a positive multiple of 32, got {base_res}")
    if max_text_len <= 0:
        raise ValueError(f"max_text_len must be > 0, got {max_text_len}")
    bundle, torch = _load_encoder_bundle(
        vae_id=vae_id,
        vae_subfolder=vae_subfolder,
        text_encoder_id=text_encoder_id,
        dino_id=dino_id,
    )
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_bs = max(1, encode_batch_size) if encode_batch_size is not None else 8
    txt_bs = max(1, encode_batch_size) if encode_batch_size is not None else 16
    effective_chunk = max(1, chunk_size)
    buckets = generate_ar_buckets(base_res)
    rng = random.Random(42)

    output_dir.mkdir(parents=True, exist_ok=True)
    bucket_rgb: dict[tuple[int, int], list[np.ndarray]] = {}
    bucket_caps: dict[tuple[int, int], list[tuple[str, bool]]] = {}
    bucket_files: dict[tuple[int, int], BinaryIO] = {}
    bucket_paths: dict[tuple[int, int], Path] = {}
    bucket_counts: dict[tuple[int, int], int] = {}
    buffered_total = 0

    def _flush_bucket(hw: tuple[int, int], enc: _EncoderBundle) -> None:
        nonlocal buffered_total
        rgb_list = bucket_rgb.get(hw)
        if not rgb_list:
            return
        bh, bw = hw
        caps_list = bucket_caps[hw]
        rgb_chunk = np.stack(rgb_list, axis=0)
        latents_u16, txt_u16, masks_u8, dino_u16 = _encode_chunk(
            rgb_chunk_u8=rgb_chunk,
            captions=caps_list,
            max_text_len=max_text_len,
            bundle=enc,
            img_batch_size=img_bs,
            txt_batch_size=txt_bs,
            device=device,
            torch_mod=torch,
        )
        if hw not in bucket_files:
            shard_path = output_dir / f"shard_{bh}x{bw}.uditshard"
            fh = shard_path.open("wb")
            bucket_files[hw] = fh
            bucket_paths[hw] = shard_path
            bucket_counts[hw] = 0
            fh.write(
                _pack_shard_header(ShardSpec(0, 32, bh, bw, max_text_len, enc.d_txt, enc.d_dino, 0))
            )

        _write_encoded_chunk(bucket_files[hw], latents_u16, txt_u16, masks_u8, dino_u16)
        n_flushed = int(latents_u16.shape[0])
        bucket_counts[hw] += n_flushed
        buffered_total -= n_flushed
        bucket_rgb[hw] = []
        bucket_caps[hw] = []

    try:
        with manifest_jsonl.open("r", encoding="utf-8") as mf:
            for line in mf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                with Image.open(rec["image_path"]) as im:
                    bh, bw = assign_bucket(im.width, im.height, buckets)
                    cropped = _center_crop_resize(im.convert("RGB"), bw, bh)
                    rgb = np.asarray(cropped, dtype=np.uint8)

                cap = select_training_caption(
                    str(rec.get("short_caption", "")),
                    str(rec.get("dense_caption", rec.get("caption", ""))),
                    rng,
                    cfg_dropout=cfg_dropout,
                )
                hw = (bh, bw)
                bucket_rgb.setdefault(hw, []).append(rgb)
                bucket_caps.setdefault(hw, []).append(cap)
                buffered_total += 1

                if len(bucket_rgb[hw]) >= effective_chunk:
                    _flush_bucket(hw, bundle)
                elif buffered_total >= effective_chunk:
                    largest_hw = max(bucket_rgb, key=lambda k: len(bucket_rgb[k]))
                    _flush_bucket(largest_hw, bundle)

        for hw in list(bucket_rgb):
            _flush_bucket(hw, bundle)

        for hw, fh in bucket_files.items():
            bh, bw = hw
            fh.seek(0)
            fh.write(
                _pack_shard_header(
                    ShardSpec(
                        bucket_counts[hw],
                        32,
                        bh,
                        bw,
                        max_text_len,
                        bundle.d_txt,
                        bundle.d_dino,
                        0,
                    )
                )
            )
    finally:
        for fh in bucket_files.values():
            fh.close()
        if device == "cuda":
            torch.cuda.empty_cache()

    return list(bucket_paths.values())


def main() -> int:
    """CLI entry point for building U-DiT-0.4B pre-cached .uditshard datasets."""
    parser = argparse.ArgumentParser(description="Build pre-cached .uditshard datasets for U-DiT")
    parser.add_argument("--manifest", type=Path, help="Input JSONL manifest of image/caption pairs")
    parser.add_argument("--parquet", type=Path, help="Input HuggingFace image-caption .parquet")
    parser.add_argument("--output", type=Path, required=True, help="Output shard path or directory")
    parser.add_argument(
        "--resolution", type=int, default=256, help="Base resolution (256/512/1024)"
    )
    parser.add_argument("--text-len", type=int, default=128, help="Padded text length (<= 256)")
    parser.add_argument("--d-txt", type=int, default=1024, help="Text encoder hidden_size")
    parser.add_argument("--d-dino", type=int, default=768, help="DINOv3 feature dim (0 disables)")
    parser.add_argument("--cfg-dropout", type=float, default=0.10, help="Empty-prompt CFG dropout")
    parser.add_argument("--synthetic-demo", action="store_true", help="Write synthetic demo shard")
    parser.add_argument(
        "--num-samples", type=int, default=8, help="Sample count for synthetic mode"
    )
    parser.add_argument("--max-samples", type=int, default=256, help="Max samples for --parquet")
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=None,
        help="GPU encoding batch size (default: 8 for VAE/DINO, 16 for Qwen)",
    )
    parser.add_argument("--vae-id", default="black-forest-labs/FLUX.2-klein-4B")
    parser.add_argument("--vae-subfolder", default="vae")
    parser.add_argument("--text-encoder-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--dino-id", default=None)
    args = parser.parse_args()

    if args.synthetic_demo:
        spec = ShardSpec(
            num_samples=args.num_samples,
            latent_c=32,
            height=args.resolution,
            width=args.resolution,
            text_len=args.text_len,
            d_txt=args.d_txt,
            d_dino=args.d_dino,
            d_teacher=0,
        )
        out = write_synthetic_shard(args.output, spec)
        print(f"Wrote synthetic shard: {out} ({args.num_samples} samples, {args.resolution}px)")
        return 0

    if args.parquet:
        out = build_from_parquet(
            parquet_path=args.parquet,
            output_shard=args.output,
            resolution=args.resolution,
            max_text_len=args.text_len,
            vae_id=args.vae_id,
            vae_subfolder=args.vae_subfolder or None,
            text_encoder_id=args.text_encoder_id,
            dino_id=args.dino_id,
            cfg_dropout=args.cfg_dropout,
            max_samples=args.max_samples,
            encode_batch_size=args.encode_batch_size,
        )
        print(f"Built real shard from Parquet: {out}")
        return 0

    if not args.manifest:
        parser.error("Specify --parquet, --manifest, or --synthetic-demo")

    written = build_from_manifest(
        args.manifest,
        args.output,
        args.resolution,
        args.text_len,
        args.vae_id,
        args.text_encoder_id,
        args.dino_id,
        args.cfg_dropout,
        vae_subfolder=args.vae_subfolder or None,
        encode_batch_size=args.encode_batch_size,
    )
    print(f"Built {len(written)} bucketed shards in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
