"""Blackwell-optimized Triton kernels & fused FLUX.2 VAE encoder (`cos >= 0.99997` BF16).

Accelerates the memory-bandwidth-bound and fallback stages of `AutoencoderKLFlux2` on `sm_120`
(RTX PRO 6000 Blackwell / RTX 50-series) while remaining 100% compatible with `torch.compile`
via `@torch.library.custom_op`:

  1. `preprocess_u8_to_vae_dino`: Single-read Triton kernel converting uint8 NHWC RGB into both
     BF16 channels-last VAE input `[-1, 1]` and BF16 NCHW normalized DINOv3 input (~10x faster
     than separate FP32 PyTorch ops; eliminates ~900 MB transient FP32 tensors at bs=96).
  2. Coalesced NHWC Triton GroupNorm + SiLU (~96% DRAM BW vs Inductor's ~48% strided NHWC
     reduction), folding preceding `conv1.bias` in registers, fusing `conv2.bias + residual_add`
     with the next block's shifted FP64 GroupNorm stats, and fusing `conv2.bias + residual_add +
     pad(0,1,0,1)` ahead of `Downsample2D`.
  3. `flash_attn_d512`: Split-2x256 Triton FlashAttention for the single-head `D=512` mid-block
     attention that fits `sm_120`'s 99 KB shared memory (~1.67x faster than `sm80` mem-efficient
     fallback), with safe PyTorch SDPA fallback on unsupported shapes/dtypes/devices.
  4. `FastFlux2EncoderModule`: Fuses the patched `vae.encoder`, sliced `quant_conv` (first 32
     mean channels only, dropping unused `logvar`), and `pixel_unshuffle(2) -> vae.bn ->
     pixel_shuffle(2)` into one compile-friendly module.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU/non-triton fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

_SUPPORTED_GN_CHANNELS = (128, 256, 512)
_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _block_pix_for_channels(c: int) -> int:
    if c <= 128:
        return 32
    if c <= 256:
        return 16
    return 8


def _gn_stats_splits(hw: int, bp: int) -> int:
    """Cap grid-stride splits per image to 64 CTAs to eliminate FP64 atomic contention."""
    tot_tiles = max(1, (hw + bp - 1) // bp)
    return min(64, tot_tiles)


def _parse_cuda_device_index(device: str | torch.device) -> int | None:
    """Return CUDA device index for `'cuda'` / `'cuda:N'`, or `None` for non-CUDA devices."""
    dev_str = str(device).strip().lower()
    if dev_str == "cuda":
        return int(torch.cuda.current_device()) if torch.cuda.is_available() else None
    if dev_str.startswith("cuda:"):
        try:
            idx = int(dev_str.split(":", 1)[1])
        except ValueError:
            return None
        if not torch.cuda.is_available() or idx < 0 or idx >= torch.cuda.device_count():
            return None
        return idx
    return None


def _extract_rgb_triplet(
    val: torch.Tensor | tuple[float, float, float] | list[float] | None,
    default: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Extract 3 FP32 scalars without per-batch CUDA syncs via tensor version-tagged caching."""
    if val is None:
        return default
    if isinstance(val, torch.Tensor):
        if val.numel() != 3:
            raise ValueError(f"Expected 3-element RGB stats tensor, got shape {tuple(val.shape)}")
        ver: int | None = None
        if not val.is_inference():
            try:
                ver = int(val._version)
            except RuntimeError:
                ver = None
        if ver is not None:
            cached = getattr(val, "_fp8pipe_rgb_cache", None)
            if cached is not None and cached[0] == ver:
                return cached[1]
        vals = tuple(float(v) for v in val.detach().float().reshape(3).cpu().tolist())
        triplet = (vals[0], vals[1], vals[2])
        if ver is not None:
            try:
                val._fp8pipe_rgb_cache = (ver, triplet)  # type: ignore[attr-defined]
            except Exception:
                pass
        return triplet
    vals = tuple(float(v) for v in val)
    if len(vals) != 3:
        raise ValueError(f"Expected 3-element RGB stats sequence, got length {len(vals)}")
    return (vals[0], vals[1], vals[2])


def _validate_gn_tensor(
    x: torch.Tensor,
    num_groups: int,
    *,
    op_name: str,
    expected_dtype: torch.dtype = torch.bfloat16,
) -> tuple[int, int, int, int]:
    """Validate 4D NCHW/CL CUDA tensor inputs for `fp8pipe::*` GroupNorm/fusion custom ops."""
    if not x.is_cuda:
        raise ValueError(f"{op_name} requires a CUDA tensor, got device={x.device}")
    if x.ndim != 4:
        raise ValueError(f"{op_name} requires a 4D tensor [B, C, H, W], got shape={tuple(x.shape)}")
    if x.dtype != expected_dtype:
        raise ValueError(f"{op_name} requires dtype={expected_dtype}, got dtype={x.dtype}")
    b, c, h, w = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
    if c not in _SUPPORTED_GN_CHANNELS:
        raise ValueError(f"{op_name} requires C in {_SUPPORTED_GN_CHANNELS}, got C={c}")
    if num_groups <= 0 or c % num_groups != 0:
        raise ValueError(
            f"{op_name} requires num_groups > 0 dividing C={c}, got num_groups={num_groups}"
        )
    if h <= 0 or w <= 0:
        raise ValueError(f"{op_name} requires H > 0 and W > 0, got H={h}, W={w}")
    return b, c, h, w


def _validate_fp8_conv_inputs(
    x_nhwc: torch.Tensor,
    w_fp8: torch.Tensor,
    num_groups: int,
    *,
    op_name: str,
    min_hw: int = 1,
) -> tuple[int, int, int, int, int]:
    """Validate 4D NHWC FP8 activation and packed FP8 weight inputs for Triton FP8 conv ops."""
    if not (x_nhwc.is_cuda and w_fp8.is_cuda):
        raise ValueError(f"{op_name} requires CUDA tensors")
    if x_nhwc.ndim != 4:
        raise ValueError(f"{op_name} requires 4D NHWC x, got shape={tuple(x_nhwc.shape)}")
    if x_nhwc.dtype != torch.float8_e4m3fn or w_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"{op_name} requires float8_e4m3fn inputs, got x={x_nhwc.dtype}, w={w_fp8.dtype}"
        )
    b, h, w_sp, c_in = (
        int(x_nhwc.shape[0]),
        int(x_nhwc.shape[1]),
        int(x_nhwc.shape[2]),
        int(x_nhwc.shape[3]),
    )
    if w_fp8.ndim != 2 or int(w_fp8.shape[1]) != 9 * c_in:
        raise ValueError(
            f"{op_name} weight shape mismatch: got {tuple(w_fp8.shape)}, "
            f"expected [Cout, {9 * c_in}]"
        )
    c_out = int(w_fp8.shape[0])
    if c_in not in _SUPPORTED_GN_CHANNELS or c_out not in _SUPPORTED_GN_CHANNELS:
        raise ValueError(
            f"{op_name} requires Cin/Cout in {_SUPPORTED_GN_CHANNELS}, got Cin={c_in}, Cout={c_out}"
        )
    if h < min_hw or w_sp < min_hw:
        raise ValueError(f"{op_name} requires H, W >= {min_hw}, got H={h}, W={w_sp}")
    if num_groups <= 0 or c_out % num_groups != 0:
        raise ValueError(
            f"{op_name} requires num_groups > 0 dividing Cout={c_out}, got num_groups={num_groups}"
        )
    if (c_out // num_groups) > 128:
        raise ValueError(
            f"{op_name} requires Cout // num_groups <= 128, got Cout={c_out}, "
            f"num_groups={num_groups}"
        )
    return b, h, w_sp, c_in, c_out


if _HAS_TRITON:

    @triton.jit
    def _preprocess_u8_to_vae_dino_kernel(
        u8_ptr,
        vae_ptr,
        dino_ptr,
        HW,
        scale_r,
        scale_g,
        scale_b,
        bias_r,
        bias_g,
        bias_b,
        DO_DINO: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
    ):
        pid_p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        hw64 = tl.zeros((), dtype=tl.int64) + HW
        p_offs = pid_p * BLOCK_PIX + tl.arange(0, BLOCK_PIX).to(tl.int64)
        mask = p_offs < hw64
        base_rgb = (b * hw64 + p_offs) * 3
        r = tl.load(u8_ptr + base_rgb + 0, mask=mask, other=0).to(tl.float32)
        g = tl.load(u8_ptr + base_rgb + 1, mask=mask, other=0).to(tl.float32)
        bl = tl.load(u8_ptr + base_rgb + 2, mask=mask, other=0).to(tl.float32)

        inv1275: tl.constexpr = 1.0 / 127.5
        tl.store(vae_ptr + base_rgb + 0, (r * inv1275 - 1.0).to(tl.bfloat16), mask=mask)
        tl.store(vae_ptr + base_rgb + 1, (g * inv1275 - 1.0).to(tl.bfloat16), mask=mask)
        tl.store(vae_ptr + base_rgb + 2, (bl * inv1275 - 1.0).to(tl.bfloat16), mask=mask)

        if DO_DINO:
            dino_b_base = (b * 3) * hw64 + p_offs
            tl.store(
                dino_ptr + dino_b_base,
                (r * scale_r + bias_r).to(tl.bfloat16),
                mask=mask,
            )
            tl.store(
                dino_ptr + dino_b_base + hw64,
                (g * scale_g + bias_g).to(tl.bfloat16),
                mask=mask,
            )
            tl.store(
                dino_ptr + dino_b_base + 2 * hw64,
                (bl * scale_b + bias_b).to(tl.bfloat16),
                mask=mask,
            )

    @triton.jit
    def _gn_nhwc_stats_bias_kernel(
        x_ptr,
        prev_bias_ptr,
        sum_ptr,
        sq_ptr,
        HW,
        num_splits,
        C: tl.constexpr,
        G: tl.constexpr,
        CPG: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
        HAS_PREV_BIAS: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        hw64 = tl.zeros((), dtype=tl.int64) + HW
        c_offs = tl.arange(0, C)
        if HAS_PREV_BIAS:
            pb = tl.load(prev_bias_ptr + c_offs).to(tl.float32)

        tot_tiles = tl.cdiv(hw64, BLOCK_PIX)
        tiles_per_split = tl.cdiv(tot_tiles, num_splits)
        start_tile = pid_s * tiles_per_split
        end_tile = tl.minimum(start_tile + tiles_per_split, tot_tiles)

        s_acc = tl.zeros((G,), dtype=tl.float64)
        sq_acc = tl.zeros((G,), dtype=tl.float64)
        for t_idx in range(start_tile, end_tile):
            p_offs = t_idx * BLOCK_PIX + tl.arange(0, BLOCK_PIX).to(tl.int64)
            p_mask = p_offs < hw64
            ptrs = x_ptr + (b * hw64 + p_offs[:, None]) * C + c_offs[None, :]
            x = tl.load(ptrs, mask=p_mask[:, None], other=0.0).to(tl.float32)
            if HAS_PREV_BIAS:
                x = tl.where(p_mask[:, None], x + pb[None, :], 0.0)

            # Shifted local mean + FP64 group accumulation eliminates catastrophic cancellation.
            n_pix = tl.sum(p_mask.to(tl.int32), axis=0)
            n_valid_f32 = n_pix.to(tl.float32) * CPG
            s_c_init = tl.sum(x, axis=0)
            s_g_init = tl.sum(tl.reshape(s_c_init, (G, CPG)), axis=1)
            anchor_g = tl.where(n_valid_f32 > 0.0, s_g_init / n_valid_f32, 0.0)
            anchor_c = tl.reshape(tl.broadcast_to(anchor_g[:, None], (G, CPG)), (C,))
            dx = tl.where(p_mask[:, None], x - anchor_c[None, :], 0.0)
            s_dx_c = tl.sum(dx, axis=0)
            sq_dx_c = tl.sum(dx * dx, axis=0)
            s_dx_g = tl.sum(tl.reshape(s_dx_c, (G, CPG)), axis=1).to(tl.float64)
            sq_dx_g = tl.sum(tl.reshape(sq_dx_c, (G, CPG)), axis=1).to(tl.float64)
            n_valid_f64 = n_pix.to(tl.float64) * CPG
            a_f64 = anchor_g.to(tl.float64)
            s_acc += s_dx_g + n_valid_f64 * a_f64
            sq_acc += sq_dx_g + 2.0 * a_f64 * s_dx_g + n_valid_f64 * a_f64 * a_f64

        if start_tile < end_tile:
            g_offs = tl.arange(0, G)
            tl.atomic_add(sum_ptr + b * G + g_offs, s_acc)
            tl.atomic_add(sq_ptr + b * G + g_offs, sq_acc)

    @triton.jit
    def _gn_nhwc_apply_bias_kernel(
        x_ptr,
        prev_bias_ptr,
        w_ptr,
        b_ptr,
        sum_ptr,
        sq_ptr,
        out_ptr,
        HW,
        eps,
        C: tl.constexpr,
        G: tl.constexpr,
        CPG: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
        HAS_PREV_BIAS: tl.constexpr,
        DO_SILU: tl.constexpr,
    ):
        pid_p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        hw64 = tl.zeros((), dtype=tl.int64) + HW
        p_offs = pid_p * BLOCK_PIX + tl.arange(0, BLOCK_PIX).to(tl.int64)
        p_mask = p_offs < hw64
        c_offs = tl.arange(0, C)
        g_idx = c_offs // CPG
        inv_n = 1.0 / (hw64.to(tl.float64) * CPG)
        s = tl.load(sum_ptr + b * G + g_idx).to(tl.float64)
        sq = tl.load(sq_ptr + b * G + g_idx).to(tl.float64)
        mean_f64 = s * inv_n
        var_f64 = sq * inv_n - mean_f64 * mean_f64
        var = tl.where(var_f64 > 0.0, var_f64, 0.0).to(tl.float32)
        mean = mean_f64.to(tl.float32)
        rstd = tl.rsqrt(var + eps)
        gamma = tl.load(w_ptr + c_offs).to(tl.float32)
        beta = tl.load(b_ptr + c_offs).to(tl.float32)
        scale = rstd * gamma
        mean_eff = mean
        if HAS_PREV_BIAS:
            pb = tl.load(prev_bias_ptr + c_offs).to(tl.float32)
            mean_eff = mean - pb
        offs = (b * hw64 + p_offs[:, None]) * C + c_offs[None, :]
        x = tl.load(x_ptr + offs, mask=p_mask[:, None], other=0.0).to(tl.float32)
        y = (x - mean_eff[None, :]) * scale[None, :] + beta[None, :]
        if DO_SILU:
            y = y * tl.sigmoid(y)
        tl.store(
            out_ptr + offs,
            y.to(tl.bfloat16),
            mask=p_mask[:, None],
        )

    @triton.jit
    def _add_bias_and_stats_kernel(
        x_ptr,
        bias_ptr,
        out_ptr,
        sum_ptr,
        sq_ptr,
        HW,
        num_splits,
        C: tl.constexpr,
        G: tl.constexpr,
        CPG: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        hw64 = tl.zeros((), dtype=tl.int64) + HW
        c_offs = tl.arange(0, C)
        bi = tl.load(bias_ptr + c_offs).to(tl.float32)

        tot_tiles = tl.cdiv(hw64, BLOCK_PIX)
        tiles_per_split = tl.cdiv(tot_tiles, num_splits)
        start_tile = pid_s * tiles_per_split
        end_tile = tl.minimum(start_tile + tiles_per_split, tot_tiles)

        s_acc = tl.zeros((G,), dtype=tl.float64)
        sq_acc = tl.zeros((G,), dtype=tl.float64)
        for t_idx in range(start_tile, end_tile):
            p_offs = t_idx * BLOCK_PIX + tl.arange(0, BLOCK_PIX).to(tl.int64)
            p_mask = p_offs < hw64
            offs = (b * hw64 + p_offs[:, None]) * C + c_offs[None, :]
            x = tl.load(x_ptr + offs, mask=p_mask[:, None], other=0.0).to(tl.float32)
            y = tl.where(p_mask[:, None], x + bi[None, :], 0.0)
            y_bf16 = y.to(tl.bfloat16)
            tl.store(out_ptr + offs, y_bf16, mask=p_mask[:, None])
            y_s = tl.where(p_mask[:, None], y_bf16.to(tl.float32), 0.0)

            n_pix = tl.sum(p_mask.to(tl.int32), axis=0)
            n_valid_f32 = n_pix.to(tl.float32) * CPG
            s_c_init = tl.sum(y_s, axis=0)
            s_g_init = tl.sum(tl.reshape(s_c_init, (G, CPG)), axis=1)
            anchor_g = tl.where(n_valid_f32 > 0.0, s_g_init / n_valid_f32, 0.0)
            anchor_c = tl.reshape(tl.broadcast_to(anchor_g[:, None], (G, CPG)), (C,))
            dx = tl.where(p_mask[:, None], y_s - anchor_c[None, :], 0.0)
            s_dx_c = tl.sum(dx, axis=0)
            sq_dx_c = tl.sum(dx * dx, axis=0)
            s_dx_g = tl.sum(tl.reshape(s_dx_c, (G, CPG)), axis=1).to(tl.float64)
            sq_dx_g = tl.sum(tl.reshape(sq_dx_c, (G, CPG)), axis=1).to(tl.float64)
            n_valid_f64 = n_pix.to(tl.float64) * CPG
            a_f64 = anchor_g.to(tl.float64)
            s_acc += s_dx_g + n_valid_f64 * a_f64
            sq_acc += sq_dx_g + 2.0 * a_f64 * s_dx_g + n_valid_f64 * a_f64 * a_f64

        if start_tile < end_tile:
            g_offs = tl.arange(0, G)
            tl.atomic_add(sum_ptr + b * G + g_offs, s_acc)
            tl.atomic_add(sq_ptr + b * G + g_offs, sq_acc)

    @triton.jit
    def _res_add_bias_and_stats_kernel(
        x_ptr,
        res_ptr,
        bias_ptr,
        out_ptr,
        sum_ptr,
        sq_ptr,
        HW,
        num_splits,
        C: tl.constexpr,
        G: tl.constexpr,
        CPG: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        hw64 = tl.zeros((), dtype=tl.int64) + HW
        c_offs = tl.arange(0, C)
        bi = tl.load(bias_ptr + c_offs).to(tl.float32)

        tot_tiles = tl.cdiv(hw64, BLOCK_PIX)
        tiles_per_split = tl.cdiv(tot_tiles, num_splits)
        start_tile = pid_s * tiles_per_split
        end_tile = tl.minimum(start_tile + tiles_per_split, tot_tiles)

        s_acc = tl.zeros((G,), dtype=tl.float64)
        sq_acc = tl.zeros((G,), dtype=tl.float64)
        for t_idx in range(start_tile, end_tile):
            p_offs = t_idx * BLOCK_PIX + tl.arange(0, BLOCK_PIX).to(tl.int64)
            p_mask = p_offs < hw64
            offs = (b * hw64 + p_offs[:, None]) * C + c_offs[None, :]
            x = tl.load(x_ptr + offs, mask=p_mask[:, None], other=0.0).to(tl.float32)
            r = tl.load(res_ptr + offs, mask=p_mask[:, None], other=0.0).to(tl.float32)
            y = tl.where(p_mask[:, None], x + r + bi[None, :], 0.0)
            y_bf16 = y.to(tl.bfloat16)
            tl.store(out_ptr + offs, y_bf16, mask=p_mask[:, None])
            y_s = tl.where(p_mask[:, None], y_bf16.to(tl.float32), 0.0)

            n_pix = tl.sum(p_mask.to(tl.int32), axis=0)
            n_valid_f32 = n_pix.to(tl.float32) * CPG
            s_c_init = tl.sum(y_s, axis=0)
            s_g_init = tl.sum(tl.reshape(s_c_init, (G, CPG)), axis=1)
            anchor_g = tl.where(n_valid_f32 > 0.0, s_g_init / n_valid_f32, 0.0)
            anchor_c = tl.reshape(tl.broadcast_to(anchor_g[:, None], (G, CPG)), (C,))
            dx = tl.where(p_mask[:, None], y_s - anchor_c[None, :], 0.0)
            s_dx_c = tl.sum(dx, axis=0)
            sq_dx_c = tl.sum(dx * dx, axis=0)
            s_dx_g = tl.sum(tl.reshape(s_dx_c, (G, CPG)), axis=1).to(tl.float64)
            sq_dx_g = tl.sum(tl.reshape(sq_dx_c, (G, CPG)), axis=1).to(tl.float64)
            n_valid_f64 = n_pix.to(tl.float64) * CPG
            a_f64 = anchor_g.to(tl.float64)
            s_acc += s_dx_g + n_valid_f64 * a_f64
            sq_acc += sq_dx_g + 2.0 * a_f64 * s_dx_g + n_valid_f64 * a_f64 * a_f64

        if start_tile < end_tile:
            g_offs = tl.arange(0, G)
            tl.atomic_add(sum_ptr + b * G + g_offs, s_acc)
            tl.atomic_add(sq_ptr + b * G + g_offs, sq_acc)

    @triton.jit
    def _conv_in_3to128_bias_stats_kernel(
        x_ptr,
        w_ptr,
        bias_ptr,
        out_ptr,
        sum_ptr,
        sq_ptr,
        H,
        W,
        num_splits,
        G: tl.constexpr,
        CPG: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
    ):
        """Fused 3->128 3x3 s1p1 BF16 conv_in + bias + shifted FP64 GroupNorm stats."""
        pid_s = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        h64 = tl.zeros((), dtype=tl.int64) + H
        w64 = tl.zeros((), dtype=tl.int64) + W
        hw64 = h64 * w64
        c_offs = tl.arange(0, 128)
        bi = tl.load(bias_ptr + c_offs).to(tl.float32)

        k_offs = tl.arange(0, 32)
        w_mat = tl.load(
            w_ptr + k_offs[:, None] * 128 + c_offs[None, :],
            mask=k_offs[:, None] < 27,
            other=0.0,
        )

        tot_tiles = tl.cdiv(hw64, BLOCK_PIX)
        tiles_per_split = tl.cdiv(tot_tiles, num_splits)
        start_tile = pid_s * tiles_per_split
        end_tile = tl.minimum(start_tile + tiles_per_split, tot_tiles)

        x_b_ptr = x_ptr + b * hw64 * 3
        out_b_ptr = out_ptr + b * hw64 * 128
        s_acc = tl.zeros((G,), dtype=tl.float64)
        sq_acc = tl.zeros((G,), dtype=tl.float64)
        kh = k_offs // 9
        rem = k_offs % 9
        kw = rem // 3
        kc = rem % 3

        for t_idx in range(start_tile, end_tile):
            p_offs = t_idx * BLOCK_PIX + tl.arange(0, BLOCK_PIX).to(tl.int64)
            p_mask = p_offs < hw64
            oh = p_offs // w64
            ow = p_offs % w64
            ih = oh[:, None] + kh[None, :] - 1
            iw = ow[:, None] + kw[None, :] - 1
            in_ok = (
                p_mask[:, None]
                & (k_offs[None, :] < 27)
                & (ih >= 0)
                & (ih < h64)
                & (iw >= 0)
                & (iw < w64)
            )
            src_idx = (ih * w64 + iw) * 3 + kc[None, :]
            a_tile = tl.load(x_b_ptr + src_idx, mask=in_ok, other=0.0)
            acc = tl.dot(a_tile, w_mat)
            y = tl.where(p_mask[:, None], acc + bi[None, :], 0.0)
            y_bf16 = y.to(tl.bfloat16)
            tl.store(
                out_b_ptr + p_offs[:, None] * 128 + c_offs[None, :],
                y_bf16,
                mask=p_mask[:, None],
            )
            y_s = tl.where(p_mask[:, None], y_bf16.to(tl.float32), 0.0)

            n_pix = tl.sum(p_mask.to(tl.int32), axis=0)
            n_valid_f32 = n_pix.to(tl.float32) * CPG
            s_c_init = tl.sum(y_s, axis=0)
            s_g_init = tl.sum(tl.reshape(s_c_init, (G, CPG)), axis=1)
            anchor_g = tl.where(n_valid_f32 > 0.0, s_g_init / n_valid_f32, 0.0)
            anchor_c = tl.reshape(tl.broadcast_to(anchor_g[:, None], (G, CPG)), (128,))
            dx = tl.where(p_mask[:, None], y_s - anchor_c[None, :], 0.0)
            s_dx_c = tl.sum(dx, axis=0)
            sq_dx_c = tl.sum(dx * dx, axis=0)
            s_dx_g = tl.sum(tl.reshape(s_dx_c, (G, CPG)), axis=1).to(tl.float64)
            sq_dx_g = tl.sum(tl.reshape(sq_dx_c, (G, CPG)), axis=1).to(tl.float64)
            n_valid_f64 = n_pix.to(tl.float64) * CPG
            a_f64 = anchor_g.to(tl.float64)
            s_acc += s_dx_g + n_valid_f64 * a_f64
            sq_acc += sq_dx_g + 2.0 * a_f64 * s_dx_g + n_valid_f64 * a_f64 * a_f64

        if start_tile < end_tile:
            g_offs = tl.arange(0, G)
            tl.atomic_add(sum_ptr + b * G + g_offs, s_acc)
            tl.atomic_add(sq_ptr + b * G + g_offs, sq_acc)

    @triton.jit
    def _scaled_softmax_1pass_pow2_bf16_kernel(
        x_ptr,
        N,
        scale,
        BLOCK_N: tl.constexpr,
    ):
        """Single-pass in-place scaled softmax in BF16 for attention rows with N <= 8192."""
        row = tl.program_id(0).to(tl.int64)
        n64 = tl.zeros((), dtype=tl.int64) + N
        row_ptr = x_ptr + row * n64
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        v = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32) * (
            scale * 1.4426950408889634
        )
        m = tl.max(v, axis=0)
        p = tl.where(mask, tl.math.exp2(v - m), 0.0)
        inv_s = 1.0 / tl.sum(p, axis=0)
        tl.store(row_ptr + cols, (p * inv_s).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _scaled_softmax_online2_bf16_kernel(
        x_ptr,
        N,
        scale,
        BLOCK_N: tl.constexpr,
    ):
        """Two-pass online in-place scaled softmax in BF16 for long rows (N > 8192)."""
        row = tl.program_id(0).to(tl.int64)
        n64 = tl.zeros((), dtype=tl.int64) + N
        row_ptr = x_ptr + row * n64
        log2e_scale = scale * 1.4426950408889634
        m = -float("inf")
        s = 0.0
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            v = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32) * log2e_scale
            m_blk = tl.max(v, axis=0)
            m_new = tl.maximum(m, m_blk)
            s = s * tl.math.exp2(m - m_new) + tl.sum(
                tl.where(mask, tl.math.exp2(v - m_new), 0.0), axis=0
            )
            m = m_new
        inv_s = 1.0 / s
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            v = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32) * log2e_scale
            p = tl.where(mask, tl.math.exp2(v - m) * inv_s, 0.0)
            tl.store(row_ptr + cols, p.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _causal_conv1d_k4_silu_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        C,
        L,
        x_sb,
        x_sc,
        x_sl,
        o_sb,
        o_sc,
        o_sl,
        HAS_BIAS: tl.constexpr,
        DO_SILU: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        """Strided depthwise causal Conv1D (k=4) + optional bias/SiLU (zero transpose copies)."""
        pid_c = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        c64 = tl.zeros((), dtype=tl.int64) + C
        l64 = tl.zeros((), dtype=tl.int64) + L
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < c64

        w0 = tl.load(w_ptr + c_offs * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + c_offs * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + c_offs * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + c_offs * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)
        bi = (
            tl.load(b_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            if HAS_BIAS
            else tl.zeros((BLOCK_C,), dtype=tl.float32)
        )

        x_bc = x_ptr + b * x_sb + c_offs[:, None] * x_sc
        o_bc = out_ptr + b * o_sb + c_offs[:, None] * o_sc
        for l_start in range(0, L, BLOCK_L):
            l_offs = l_start + tl.arange(0, BLOCK_L).to(tl.int64)
            l_mask = l_offs < l64
            cl_mask = c_mask[:, None] & l_mask[None, :]
            x0 = tl.load(
                x_bc + (l_offs[None, :] - 3) * x_sl,
                mask=cl_mask & (l_offs[None, :] >= 3),
                other=0.0,
            ).to(tl.float32)
            x1 = tl.load(
                x_bc + (l_offs[None, :] - 2) * x_sl,
                mask=cl_mask & (l_offs[None, :] >= 2),
                other=0.0,
            ).to(tl.float32)
            x2 = tl.load(
                x_bc + (l_offs[None, :] - 1) * x_sl,
                mask=cl_mask & (l_offs[None, :] >= 1),
                other=0.0,
            ).to(tl.float32)
            x3 = tl.load(
                x_bc + l_offs[None, :] * x_sl,
                mask=cl_mask,
                other=0.0,
            ).to(tl.float32)
            acc = (
                x0 * w0[:, None]
                + x1 * w1[:, None]
                + x2 * w2[:, None]
                + x3 * w3[:, None]
                + bi[:, None]
            )
            if DO_SILU:
                acc = acc * tl.sigmoid(acc)
            tl.store(o_bc + l_offs[None, :] * o_sl, acc.to(x_ptr.dtype.element_ty), mask=cl_mask)

    @triton.jit
    def _res_add_bias_pad0101_kernel(
        x_ptr,
        res_ptr,
        bias_ptr,
        out_ptr,
        H,
        W,
        C: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
    ):
        """Fuse `out[:, :H, :W, :] = x + res + bias` with right/bottom zero border `(0,1,0,1)`."""
        pid_p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        h64 = tl.zeros((), dtype=tl.int64) + H
        w64 = tl.zeros((), dtype=tl.int64) + W
        h1 = h64 + 1
        w1 = w64 + 1
        hw1 = h1 * w1
        p_offs = pid_p * BLOCK_PIX + tl.arange(0, BLOCK_PIX).to(tl.int64)
        p_mask = p_offs < hw1
        oh = p_offs // w1
        ow = p_offs % w1
        in_src = p_mask & (oh < h64) & (ow < w64)

        c_offs = tl.arange(0, C)
        src_offs = ((b * h64 + oh) * w64 + ow)[:, None] * C + c_offs[None, :]
        x = tl.load(x_ptr + src_offs, mask=in_src[:, None], other=0.0).to(tl.float32)
        r = tl.load(res_ptr + src_offs, mask=in_src[:, None], other=0.0).to(tl.float32)
        bi = tl.load(bias_ptr + c_offs).to(tl.float32)
        y = tl.where(in_src[:, None], x + r + bi[None, :], 0.0)
        dst_offs = (b * hw1 + p_offs[:, None]) * C + c_offs[None, :]
        tl.store(out_ptr + dst_offs, y.to(tl.bfloat16), mask=p_mask[:, None])

    @triton.jit
    def _flash_attn_d512_split_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        N,
        sm_scale,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        b64 = tl.program_id(1).to(tl.int64)
        n64 = tl.zeros((), dtype=tl.int64) + N
        q_offs = pid_m * BM + tl.arange(0, BM)
        d0 = tl.arange(0, 256)
        d1 = 256 + tl.arange(0, 256)
        q_mask = q_offs < N
        base = b64 * n64 * 512
        q_b_ptr = q_ptr + base
        k_b_ptr = k_ptr + base
        v_b_ptr = v_ptr + base
        o_b_ptr = o_ptr + base
        q0 = tl.load(
            q_b_ptr + q_offs[:, None] * 512 + d0[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        q1 = tl.load(
            q_b_ptr + q_offs[:, None] * 512 + d1[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BM,), dtype=tl.float32)
        acc0 = tl.zeros((BM, 256), dtype=tl.float32)
        acc1 = tl.zeros((BM, 256), dtype=tl.float32)
        qk_scale = sm_scale * 1.4426950408889634
        for start_n in range(0, N, BN):
            n_offs = start_n + tl.arange(0, BN)
            n_mask = n_offs < N
            k0 = tl.load(
                k_b_ptr + n_offs[:, None] * 512 + d0[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q0, tl.trans(k0))
            k1 = tl.load(
                k_b_ptr + n_offs[:, None] * 512 + d1[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q1, tl.trans(k1), qk) * qk_scale
            qk = tl.where(n_mask[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            m_ij_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
            p = tl.math.exp2(qk - m_ij_safe[:, None])
            alpha = tl.math.exp2(m_i - m_ij_safe)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            p_cast = p.to(q0.dtype)
            v0 = tl.load(
                v_b_ptr + n_offs[:, None] * 512 + d0[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            acc0 = tl.dot(p_cast, v0, acc0)
            v1 = tl.load(
                v_b_ptr + n_offs[:, None] * 512 + d1[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            acc1 = tl.dot(p_cast, v1, acc1)
            m_i = m_ij
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)[:, None]
        tl.store(
            o_b_ptr + q_offs[:, None] * 512 + d0[None, :],
            (acc0 * inv_l).to(q0.dtype),
            mask=q_mask[:, None],
        )
        tl.store(
            o_b_ptr + q_offs[:, None] * 512 + d1[None, :],
            (acc1 * inv_l).to(q0.dtype),
            mask=q_mask[:, None],
        )

    @torch.library.custom_op("fp8pipe::gn_silu", mutates_args=())
    def _gn_silu_op(
        x: torch.Tensor,
        prev_bias: torch.Tensor | None,
        weight: torch.Tensor,
        bias: torch.Tensor,
        num_groups: int,
        eps: float,
        do_silu: bool,
    ) -> torch.Tensor:
        b, c, h, w = _validate_gn_tensor(x, num_groups, op_name="fp8pipe::gn_silu")
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        weight = weight.contiguous()
        bias = bias.contiguous()
        if prev_bias is not None:
            prev_bias = prev_bias.contiguous()
        if b == 0:
            return torch.empty_like(x, memory_format=torch.channels_last)
        hw = h * w
        x_nhwc = x.permute(0, 2, 3, 1)
        sum_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float64)
        sq_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float64)
        out_nhwc = torch.empty_like(x_nhwc)
        bp = _block_pix_for_channels(c)
        n_splits = _gn_stats_splits(hw, bp)
        stats_grid = (n_splits, b)
        grid = (triton.cdiv(hw, bp), b)
        has_pb = prev_bias is not None
        pb_arg = prev_bias if has_pb else weight
        _gn_nhwc_stats_bias_kernel[stats_grid](
            x_nhwc,
            pb_arg,
            sum_buf,
            sq_buf,
            hw,
            n_splits,
            c,
            num_groups,
            c // num_groups,
            bp,
            has_pb,
            num_warps=4,
        )
        _gn_nhwc_apply_bias_kernel[grid](
            x_nhwc,
            pb_arg,
            weight,
            bias,
            sum_buf,
            sq_buf,
            out_nhwc,
            hw,
            eps,
            c,
            num_groups,
            c // num_groups,
            bp,
            has_pb,
            do_silu,
            num_warps=4,
        )
        return out_nhwc.permute(0, 3, 1, 2)

    @_gn_silu_op.register_fake
    def _(
        x: torch.Tensor,
        prev_bias: torch.Tensor | None,
        weight: torch.Tensor,
        bias: torch.Tensor,
        num_groups: int,
        eps: float,
        do_silu: bool,
    ) -> torch.Tensor:
        return torch.empty_like(x, memory_format=torch.channels_last)

    @torch.library.custom_op("fp8pipe::add_bias_stats", mutates_args=())
    def _add_bias_stats_op(
        x: torch.Tensor, bias: torch.Tensor, num_groups: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = _validate_gn_tensor(x, num_groups, op_name="fp8pipe::add_bias_stats")
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        bias = bias.contiguous()
        if b == 0:
            return (
                torch.empty_like(x, memory_format=torch.channels_last),
                torch.zeros((0, num_groups), device=x.device, dtype=torch.float64),
                torch.zeros((0, num_groups), device=x.device, dtype=torch.float64),
            )
        hw = h * w
        x_nhwc = x.permute(0, 2, 3, 1)
        out_nhwc = torch.empty_like(x_nhwc)
        sum_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float64)
        sq_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float64)
        bp = _block_pix_for_channels(c)
        n_splits = _gn_stats_splits(hw, bp)
        grid = (n_splits, b)
        _add_bias_and_stats_kernel[grid](
            x_nhwc,
            bias,
            out_nhwc,
            sum_buf,
            sq_buf,
            hw,
            n_splits,
            c,
            num_groups,
            c // num_groups,
            bp,
            num_warps=4,
        )
        return out_nhwc.permute(0, 3, 1, 2), sum_buf, sq_buf

    @_add_bias_stats_op.register_fake
    def _(
        x: torch.Tensor, bias: torch.Tensor, num_groups: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(x, memory_format=torch.channels_last),
            torch.empty((x.shape[0], num_groups), device=x.device, dtype=torch.float64),
            torch.empty((x.shape[0], num_groups), device=x.device, dtype=torch.float64),
        )

    @torch.library.custom_op("fp8pipe::res_add_bias_stats", mutates_args=())
    def _res_add_bias_stats_op(
        x: torch.Tensor, res: torch.Tensor, bias: torch.Tensor, num_groups: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = _validate_gn_tensor(x, num_groups, op_name="fp8pipe::res_add_bias_stats")
        if res.shape != x.shape or res.dtype != x.dtype or not res.is_cuda:
            raise ValueError(
                f"fp8pipe::res_add_bias_stats res mismatch: got {tuple(res.shape)} {res.dtype}"
            )
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        if not res.is_contiguous(memory_format=torch.channels_last):
            res = res.contiguous(memory_format=torch.channels_last)
        bias = bias.contiguous()
        if b == 0:
            return (
                torch.empty_like(x, memory_format=torch.channels_last),
                torch.zeros((0, num_groups), device=x.device, dtype=torch.float64),
                torch.zeros((0, num_groups), device=x.device, dtype=torch.float64),
            )
        hw = h * w
        x_nhwc = x.permute(0, 2, 3, 1)
        r_nhwc = res.permute(0, 2, 3, 1)
        out_nhwc = torch.empty_like(x_nhwc)
        sum_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float64)
        sq_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float64)
        bp = _block_pix_for_channels(c)
        n_splits = _gn_stats_splits(hw, bp)
        grid = (n_splits, b)
        _res_add_bias_and_stats_kernel[grid](
            x_nhwc,
            r_nhwc,
            bias,
            out_nhwc,
            sum_buf,
            sq_buf,
            hw,
            n_splits,
            c,
            num_groups,
            c // num_groups,
            bp,
            num_warps=4,
        )
        return out_nhwc.permute(0, 3, 1, 2), sum_buf, sq_buf

    @_res_add_bias_stats_op.register_fake
    def _(
        x: torch.Tensor, res: torch.Tensor, bias: torch.Tensor, num_groups: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(x, memory_format=torch.channels_last),
            torch.empty((x.shape[0], num_groups), device=x.device, dtype=torch.float64),
            torch.empty((x.shape[0], num_groups), device=x.device, dtype=torch.float64),
        )

    @torch.library.custom_op("fp8pipe::res_add_bias_pad0101", mutates_args=())
    def _res_add_bias_pad0101_op(
        x: torch.Tensor, res: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        b, c, h, w = _validate_gn_tensor(x, 32, op_name="fp8pipe::res_add_bias_pad0101")
        if res.shape != x.shape or res.dtype != x.dtype or not res.is_cuda:
            raise ValueError(
                f"fp8pipe::res_add_bias_pad0101 res mismatch: got {tuple(res.shape)} {res.dtype}"
            )
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        if not res.is_contiguous(memory_format=torch.channels_last):
            res = res.contiguous(memory_format=torch.channels_last)
        bias = bias.contiguous()
        out_nhwc = torch.empty((b, h + 1, w + 1, c), device=x.device, dtype=x.dtype)
        if b == 0:
            return out_nhwc.permute(0, 3, 1, 2)
        x_nhwc = x.permute(0, 2, 3, 1)
        r_nhwc = res.permute(0, 2, 3, 1)
        bp = _block_pix_for_channels(c)
        grid = (triton.cdiv((h + 1) * (w + 1), bp), b)
        _res_add_bias_pad0101_kernel[grid](x_nhwc, r_nhwc, bias, out_nhwc, h, w, c, bp, num_warps=4)
        return out_nhwc.permute(0, 3, 1, 2)

    @_res_add_bias_pad0101_op.register_fake
    def _(x: torch.Tensor, res: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        return torch.empty((b, h + 1, w + 1, c), device=x.device, dtype=x.dtype).permute(0, 3, 1, 2)

    @torch.library.custom_op("fp8pipe::gn_apply_prestats", mutates_args=())
    def _gn_apply_prestats_op(
        x: torch.Tensor,
        sum_buf: torch.Tensor,
        sq_buf: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        num_groups: int,
        eps: float,
        do_silu: bool,
    ) -> torch.Tensor:
        b, c, h, w = _validate_gn_tensor(x, num_groups, op_name="fp8pipe::gn_apply_prestats")
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        sum_buf = sum_buf.contiguous()
        sq_buf = sq_buf.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()
        if b == 0:
            return torch.empty_like(x, memory_format=torch.channels_last)
        hw = h * w
        x_nhwc = x.permute(0, 2, 3, 1)
        out_nhwc = torch.empty_like(x_nhwc)
        bp = _block_pix_for_channels(c)
        grid = (triton.cdiv(hw, bp), b)
        _gn_nhwc_apply_bias_kernel[grid](
            x_nhwc,
            weight,
            weight,
            bias,
            sum_buf,
            sq_buf,
            out_nhwc,
            hw,
            eps,
            c,
            num_groups,
            c // num_groups,
            bp,
            False,
            do_silu,
            num_warps=4,
        )
        return out_nhwc.permute(0, 3, 1, 2)

    @_gn_apply_prestats_op.register_fake
    def _(
        x: torch.Tensor,
        sum_buf: torch.Tensor,
        sq_buf: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        num_groups: int,
        eps: float,
        do_silu: bool,
    ) -> torch.Tensor:
        return torch.empty_like(x, memory_format=torch.channels_last)

    @triton.jit
    def _gn_nhwc_apply_to_fp8_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        sum_ptr,
        sq_ptr,
        out_ptr,
        HW,
        eps,
        C: tl.constexpr,
        G: tl.constexpr,
        CPG: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
        DO_SILU: tl.constexpr,
    ):
        pid_p = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        hw64 = tl.zeros((), dtype=tl.int64) + HW
        p_offs = pid_p * BLOCK_PIX + tl.arange(0, BLOCK_PIX).to(tl.int64)
        p_mask = p_offs < hw64
        c_offs = tl.arange(0, C)
        g_idx = c_offs // CPG
        inv_n = 1.0 / (hw64.to(tl.float64) * CPG)
        s = tl.load(sum_ptr + b * G + g_idx).to(tl.float64)
        sq = tl.load(sq_ptr + b * G + g_idx).to(tl.float64)
        mean_f64 = s * inv_n
        var_f64 = sq * inv_n - mean_f64 * mean_f64
        var = tl.where(var_f64 > 0.0, var_f64, 0.0).to(tl.float32)
        mean = mean_f64.to(tl.float32)
        rstd = tl.rsqrt(var + eps)
        gamma = tl.load(w_ptr + c_offs).to(tl.float32)
        beta = tl.load(b_ptr + c_offs).to(tl.float32)
        scale = rstd * gamma
        offs = (b * hw64 + p_offs[:, None]) * C + c_offs[None, :]
        x = tl.load(x_ptr + offs, mask=p_mask[:, None], other=0.0).to(tl.float32)
        y = (x - mean[None, :]) * scale[None, :] + beta[None, :]
        if DO_SILU:
            y = y * tl.sigmoid(y)
        # Bound activations to [-32, 32] paired with weight bound [-28, 28] so per-step FP16 MMA
        # satisfies BK(64) * 32.0 * 28.0 = 57,344 < 65,504 (FP16_MAX) for any input.
        y = tl.minimum(tl.maximum(y, -32.0), 32.0)
        tl.store(
            out_ptr + offs,
            y.to(tl.float8e4nv),
            mask=p_mask[:, None],
        )

    @triton.jit
    def _fp8_conv3x3_s1p1_fused_kernel(
        x_ptr,
        w_ptr,
        res_ptr,
        bias_ptr,
        sw_ptr,
        y_ptr,
        sum_ptr,
        sq_ptr,
        H,
        W,
        Cin: tl.constexpr,
        Cout: tl.constexpr,
        G: tl.constexpr,
        CPG: tl.constexpr,
        HAS_RES: tl.constexpr,
        EMIT_STATS: tl.constexpr,
        PAD0101: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        h64 = tl.zeros((), dtype=tl.int64) + H
        w64 = tl.zeros((), dtype=tl.int64) + W
        hw64 = h64 * w64
        HW = H * W
        num_pid_m = tl.cdiv(HW, BM)
        num_pid_n = tl.cdiv(Cout, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        # Batch base offset is int64 (overflow-free for large B); intra-sample offsets stay int32.
        rm = pid_m * BM + tl.arange(0, BM)
        m_mask = rm < HW
        oh = rm // W
        ow = rm % W
        rn = pid_n * BN + tl.arange(0, BN)
        n_mask = rn < Cout

        x_b_ptr = x_ptr + b * hw64 * Cin
        acc = tl.zeros((BM, BN), dtype=tl.float32)

        N_CK: tl.constexpr = Cin // BK
        TOTAL_K_STEPS: tl.constexpr = 9 * N_CK
        for k_step in range(0, TOTAL_K_STEPS):
            k_pos = k_step // N_CK
            c_idx = k_step % N_CK
            kh = k_pos // 3
            kw = k_pos % 3
            ih = oh + kh - 1
            iw = ow + kw - 1
            in_ok = m_mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            rc = c_idx * BK + tl.arange(0, BK)
            x_ptrs = x_b_ptr + ((ih * W + iw) * Cin)[:, None] + rc[None, :]
            w_ptrs = w_ptr + rn[:, None] * (9 * Cin) + (k_pos * Cin + rc)[None, :]
            x_tile = tl.load(x_ptrs, mask=in_ok[:, None], other=0.0)
            w_tile = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
            # Per-step FP16 Tensor Core MMA (~1.55x faster on sm_120/sm_89) promoted to FP32 acc.
            acc = acc + tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float16).to(tl.float32)

        sw = tl.load(sw_ptr + rn, mask=n_mask, other=1.0)
        bi = tl.load(bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
        out = acc * sw[None, :] + bi[None, :]

        rm64 = rm.to(tl.int64)
        rn64 = rn.to(tl.int64)
        oh64 = oh.to(tl.int64)
        ow64 = ow.to(tl.int64)
        res_offs = (b * hw64 + rm64)[:, None] * Cout + rn64[None, :]
        out_mask = m_mask[:, None] & n_mask[None, :]
        if HAS_RES:
            res_tile = tl.load(res_ptr + res_offs, mask=out_mask, other=0.0).to(tl.float32)
            out = out + res_tile

        out_bf16 = out.to(tl.bfloat16)
        if PAD0101:
            h1 = h64 + 1
            w1 = w64 + 1
            y_offs = ((b * h1 + oh64) * w1 + ow64)[:, None] * Cout + rn64[None, :]
            tl.store(y_ptr + y_offs, out_bf16, mask=out_mask)
            zeros_bf16 = tl.zeros((BM, BN), dtype=tl.bfloat16)
            bot_mask = (m_mask & (oh == H - 1))[:, None] & n_mask[None, :]
            bot_offs = ((b * h1 + h64) * w1 + ow64)[:, None] * Cout + rn64[None, :]
            tl.store(y_ptr + bot_offs, zeros_bf16, mask=bot_mask)
            right_mask = (m_mask & (ow == W - 1))[:, None] & n_mask[None, :]
            right_offs = ((b * h1 + oh64) * w1 + w64)[:, None] * Cout + rn64[None, :]
            tl.store(y_ptr + right_offs, zeros_bf16, mask=right_mask)
            corner_mask = (m_mask & (oh == H - 1) & (ow == W - 1))[:, None] & n_mask[None, :]
            corner_offs = ((b * h1 + oh64 + 1) * w1 + (ow64 + 1))[:, None] * Cout + rn64[None, :]
            tl.store(y_ptr + corner_offs, zeros_bf16, mask=corner_mask)
        else:
            tl.store(y_ptr + res_offs, out_bf16, mask=out_mask)

        if EMIT_STATS:
            out_q = out_bf16.to(tl.float32)
            out_m = tl.where(out_mask, out_q, 0.0)
            NG_TILE: tl.constexpr = BN // CPG
            n_valid_c = tl.sum(out_mask.to(tl.int32), axis=0)
            n_valid_g = tl.sum(tl.reshape(n_valid_c, (NG_TILE, CPG)), axis=1)
            n_valid_f32 = n_valid_g.to(tl.float32)
            s_c_init = tl.sum(out_m, axis=0)
            s_g_init = tl.sum(tl.reshape(s_c_init, (NG_TILE, CPG)), axis=1)
            anchor_g = tl.where(n_valid_f32 > 0.0, s_g_init / n_valid_f32, 0.0)
            anchor_c = tl.reshape(tl.broadcast_to(anchor_g[:, None], (NG_TILE, CPG)), (BN,))
            dx = tl.where(out_mask, out_q - anchor_c[None, :], 0.0)
            s_dx_c = tl.sum(dx, axis=0)
            sq_dx_c = tl.sum(dx * dx, axis=0)
            s_dx_g = tl.sum(tl.reshape(s_dx_c, (NG_TILE, CPG)), axis=1).to(tl.float64)
            sq_dx_g = tl.sum(tl.reshape(sq_dx_c, (NG_TILE, CPG)), axis=1).to(tl.float64)
            n_valid_f64 = n_valid_g.to(tl.float64)
            a_f64 = anchor_g.to(tl.float64)
            s_g = s_dx_g + n_valid_f64 * a_f64
            sq_g = sq_dx_g + 2.0 * a_f64 * s_dx_g + n_valid_f64 * a_f64 * a_f64
            g_offs = pid_n * NG_TILE + tl.arange(0, NG_TILE)
            tl.atomic_add(sum_ptr + b * G + g_offs, s_g, mask=g_offs < G)
            tl.atomic_add(sq_ptr + b * G + g_offs, sq_g, mask=g_offs < G)

    @torch.library.custom_op("fp8pipe::gn_apply_prestats_fp8", mutates_args=())
    def _gn_apply_prestats_fp8_op(
        x: torch.Tensor,
        sum_buf: torch.Tensor,
        sq_buf: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        num_groups: int,
        eps: float,
        do_silu: bool,
    ) -> torch.Tensor:
        b, c, h, w = _validate_gn_tensor(x, num_groups, op_name="fp8pipe::gn_apply_prestats_fp8")
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        sum_buf = sum_buf.contiguous()
        sq_buf = sq_buf.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()
        out_nhwc = torch.empty((b, h, w, c), device=x.device, dtype=torch.float8_e4m3fn)
        if b == 0:
            return out_nhwc
        hw = h * w
        x_nhwc = x.permute(0, 2, 3, 1)
        bp = _block_pix_for_channels(c)
        grid = (triton.cdiv(hw, bp), b)
        _gn_nhwc_apply_to_fp8_kernel[grid](
            x_nhwc,
            weight,
            bias,
            sum_buf,
            sq_buf,
            out_nhwc,
            hw,
            eps,
            c,
            num_groups,
            c // num_groups,
            bp,
            do_silu,
            num_warps=4,
        )
        return out_nhwc

    @_gn_apply_prestats_fp8_op.register_fake
    def _(
        x: torch.Tensor,
        sum_buf: torch.Tensor,
        sq_buf: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        num_groups: int,
        eps: float,
        do_silu: bool,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        return torch.empty((b, h, w, c), device=x.device, dtype=torch.float8_e4m3fn)

    @torch.library.custom_op("fp8pipe::gn_silu_fp8", mutates_args=())
    def _gn_silu_fp8_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        num_groups: int,
        eps: float,
        do_silu: bool,
    ) -> torch.Tensor:
        b, c, h, w = _validate_gn_tensor(x, num_groups, op_name="fp8pipe::gn_silu_fp8")
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        weight = weight.contiguous()
        bias = bias.contiguous()
        out_nhwc = torch.empty((b, h, w, c), device=x.device, dtype=torch.float8_e4m3fn)
        if b == 0:
            return out_nhwc
        hw = h * w
        x_nhwc = x.permute(0, 2, 3, 1)
        sum_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float64)
        sq_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float64)
        bp = _block_pix_for_channels(c)
        n_splits = _gn_stats_splits(hw, bp)
        stats_grid = (n_splits, b)
        grid = (triton.cdiv(hw, bp), b)
        _gn_nhwc_stats_bias_kernel[stats_grid](
            x_nhwc,
            weight,
            sum_buf,
            sq_buf,
            hw,
            n_splits,
            c,
            num_groups,
            c // num_groups,
            bp,
            False,
            num_warps=4,
        )
        _gn_nhwc_apply_to_fp8_kernel[grid](
            x_nhwc,
            weight,
            bias,
            sum_buf,
            sq_buf,
            out_nhwc,
            hw,
            eps,
            c,
            num_groups,
            c // num_groups,
            bp,
            do_silu,
            num_warps=4,
        )
        return out_nhwc

    @_gn_silu_fp8_op.register_fake
    def _(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        num_groups: int,
        eps: float,
        do_silu: bool,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        return torch.empty((b, h, w, c), device=x.device, dtype=torch.float8_e4m3fn)

    @torch.library.custom_op("fp8pipe::fp8_conv3x3_s1p1_stats", mutates_args=())
    def _fp8_conv3x3_s1p1_stats_op(
        x_nhwc: torch.Tensor,
        w_fp8: torch.Tensor,
        res: torch.Tensor | None,
        bias: torch.Tensor,
        sw: torch.Tensor,
        num_groups: int,
        emit_stats: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, h, w_sp, c_in, c_out = _validate_fp8_conv_inputs(
            x_nhwc, w_fp8, num_groups, op_name="fp8pipe::fp8_conv3x3_s1p1_stats"
        )
        x_nhwc = x_nhwc.contiguous()
        w_fp8 = w_fp8.contiguous()
        bias = bias.contiguous()
        sw = sw.contiguous()
        y_nhwc = torch.empty((b, h, w_sp, c_out), device=x_nhwc.device, dtype=torch.bfloat16)
        if b == 0:
            s_shape = (0, num_groups) if emit_stats else (1,)
            return (
                y_nhwc.permute(0, 3, 1, 2),
                torch.zeros(s_shape, device=x_nhwc.device, dtype=torch.float64),
                torch.zeros(s_shape, device=x_nhwc.device, dtype=torch.float64),
            )
        hw = h * w_sp
        has_res = res is not None
        if has_res:
            assert res is not None
            if (
                not res.is_cuda
                or res.dtype != torch.bfloat16
                or tuple(res.shape) != (b, c_out, h, w_sp)
            ):
                raise ValueError(
                    "fp8pipe::fp8_conv3x3_s1p1_stats res mismatch: "
                    f"got {tuple(res.shape)} {res.dtype}"
                )
            if not res.is_contiguous(memory_format=torch.channels_last):
                res = res.contiguous(memory_format=torch.channels_last)
            res_nhwc = res.permute(0, 2, 3, 1)
        else:
            res_nhwc = y_nhwc
        if emit_stats:
            sum_buf = torch.zeros((b, num_groups), device=x_nhwc.device, dtype=torch.float64)
            sq_buf = torch.zeros((b, num_groups), device=x_nhwc.device, dtype=torch.float64)
        else:
            sum_buf = torch.empty((1,), device=x_nhwc.device, dtype=torch.float64)
            sq_buf = torch.empty((1,), device=x_nhwc.device, dtype=torch.float64)
        bm = 64 if hw <= 4096 else 128
        bn = 128
        bk = 64
        grid = (triton.cdiv(hw, bm) * triton.cdiv(c_out, bn), b)
        _fp8_conv3x3_s1p1_fused_kernel[grid](
            x_nhwc,
            w_fp8,
            res_nhwc,
            bias,
            sw,
            y_nhwc,
            sum_buf,
            sq_buf,
            h,
            w_sp,
            c_in,
            c_out,
            num_groups,
            c_out // num_groups,
            has_res,
            emit_stats,
            False,
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP_M=8,
            num_warps=4,
            num_stages=3,
        )
        return y_nhwc.permute(0, 3, 1, 2), sum_buf, sq_buf

    @_fp8_conv3x3_s1p1_stats_op.register_fake
    def _(
        x_nhwc: torch.Tensor,
        w_fp8: torch.Tensor,
        res: torch.Tensor | None,
        bias: torch.Tensor,
        sw: torch.Tensor,
        num_groups: int,
        emit_stats: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, h, w_sp, _ = x_nhwc.shape
        c_out = int(w_fp8.shape[0])
        y = torch.empty((b, h, w_sp, c_out), device=x_nhwc.device, dtype=torch.bfloat16).permute(
            0, 3, 1, 2
        )
        s_shape = (b, num_groups) if emit_stats else (1,)
        return (
            y,
            torch.empty(s_shape, device=x_nhwc.device, dtype=torch.float64),
            torch.empty(s_shape, device=x_nhwc.device, dtype=torch.float64),
        )

    @torch.library.custom_op("fp8pipe::fp8_conv3x3_s1p1_res_pad0101", mutates_args=())
    def _fp8_conv3x3_s1p1_res_pad0101_op(
        x_nhwc: torch.Tensor,
        w_fp8: torch.Tensor,
        res: torch.Tensor,
        bias: torch.Tensor,
        sw: torch.Tensor,
    ) -> torch.Tensor:
        """Fused FP8 3x3 conv + BF16 residual add + bias + `(0,1,0,1)` pad in BF16."""
        b, h, w_sp, c_in, c_out = _validate_fp8_conv_inputs(
            x_nhwc, w_fp8, 32, op_name="fp8pipe::fp8_conv3x3_s1p1_res_pad0101"
        )
        if (
            not res.is_cuda
            or res.dtype != torch.bfloat16
            or tuple(res.shape) != (b, c_out, h, w_sp)
        ):
            raise ValueError(
                "fp8pipe::fp8_conv3x3_s1p1_res_pad0101 res mismatch: "
                f"got {tuple(res.shape)} {res.dtype}"
            )
        x_nhwc = x_nhwc.contiguous()
        w_fp8 = w_fp8.contiguous()
        bias = bias.contiguous()
        sw = sw.contiguous()
        if not res.is_contiguous(memory_format=torch.channels_last):
            res = res.contiguous(memory_format=torch.channels_last)
        y_nhwc = torch.empty(
            (b, h + 1, w_sp + 1, c_out), device=x_nhwc.device, dtype=torch.bfloat16
        )
        if b == 0:
            return y_nhwc.permute(0, 3, 1, 2)
        hw = h * w_sp
        res_nhwc = res.permute(0, 2, 3, 1)
        dummy_s = torch.empty((1,), device=x_nhwc.device, dtype=torch.float64)
        bm = 64 if hw <= 4096 else 128
        bn = 128
        bk = 64
        grid = (triton.cdiv(hw, bm) * triton.cdiv(c_out, bn), b)
        _fp8_conv3x3_s1p1_fused_kernel[grid](
            x_nhwc,
            w_fp8,
            res_nhwc,
            bias,
            sw,
            y_nhwc,
            dummy_s,
            dummy_s,
            h,
            w_sp,
            c_in,
            c_out,
            32,
            c_out // 32,
            True,
            False,
            True,
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP_M=8,
            num_warps=4,
            num_stages=3,
        )
        return y_nhwc.permute(0, 3, 1, 2)

    @_fp8_conv3x3_s1p1_res_pad0101_op.register_fake
    def _(
        x_nhwc: torch.Tensor,
        w_fp8: torch.Tensor,
        res: torch.Tensor,
        bias: torch.Tensor,
        sw: torch.Tensor,
    ) -> torch.Tensor:
        b, h, w_sp, _ = x_nhwc.shape
        c_out = int(w_fp8.shape[0])
        return torch.empty(
            (b, h + 1, w_sp + 1, c_out), device=x_nhwc.device, dtype=torch.bfloat16
        ).permute(0, 3, 1, 2)

    @torch.library.custom_op("fp8pipe::conv_in_3to128_bias_stats", mutates_args=())
    def _conv_in_3to128_bias_stats_op(
        x: torch.Tensor,
        w_pack: torch.Tensor,
        bias: torch.Tensor,
        num_groups: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not (x.is_cuda and w_pack.is_cuda and bias.is_cuda):
            raise ValueError("fp8pipe::conv_in_3to128_bias_stats requires CUDA tensors")
        if x.ndim != 4 or int(x.shape[1]) != 3 or x.dtype != torch.bfloat16:
            raise ValueError(
                f"fp8pipe::conv_in_3to128_bias_stats requires BF16 [B, 3, H, W], "
                f"got {tuple(x.shape)} {x.dtype}"
            )
        if tuple(w_pack.shape) != (27, 128) or w_pack.dtype != torch.bfloat16:
            raise ValueError(
                f"fp8pipe::conv_in_3to128_bias_stats requires BF16 [27, 128] w_pack, "
                f"got {tuple(w_pack.shape)} {w_pack.dtype}"
            )
        if num_groups <= 0 or 128 % num_groups != 0:
            raise ValueError(f"Invalid num_groups={num_groups} for C=128")
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        w_pack = w_pack.contiguous()
        bias = bias.contiguous()
        b, _, h, w = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
        out_nhwc = torch.empty((b, h, w, 128), device=x.device, dtype=torch.bfloat16)
        sum_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float64)
        sq_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float64)
        if b == 0 or h == 0 or w == 0:
            return out_nhwc.permute(0, 3, 1, 2), sum_buf, sq_buf
        hw = h * w
        bp = 32
        n_splits = min(128, max(1, (hw + bp - 1) // bp))
        x_nhwc = x.permute(0, 2, 3, 1)
        _conv_in_3to128_bias_stats_kernel[(n_splits, b)](
            x_nhwc,
            w_pack,
            bias,
            out_nhwc,
            sum_buf,
            sq_buf,
            h,
            w,
            n_splits,
            num_groups,
            128 // num_groups,
            bp,
            num_warps=4,
        )
        return out_nhwc.permute(0, 3, 1, 2), sum_buf, sq_buf

    @_conv_in_3to128_bias_stats_op.register_fake
    def _(
        x: torch.Tensor,
        w_pack: torch.Tensor,
        bias: torch.Tensor,
        num_groups: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h, w = x.shape
        return (
            torch.empty((b, h, w, 128), device=x.device, dtype=torch.bfloat16).permute(0, 3, 1, 2),
            torch.empty((b, num_groups), device=x.device, dtype=torch.float64),
            torch.empty((b, num_groups), device=x.device, dtype=torch.float64),
        )

    @torch.library.custom_op("fp8pipe::causal_conv1d_k4_silu", mutates_args=())
    def _causal_conv1d_k4_silu_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        do_silu: bool,
    ) -> torch.Tensor:
        if not (x.is_cuda and weight.is_cuda):
            raise ValueError("fp8pipe::causal_conv1d_k4_silu requires CUDA tensors")
        if x.ndim != 3 or x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"fp8pipe::causal_conv1d_k4_silu requires BF16/FP16 [B, C, L], "
                f"got {tuple(x.shape)} {x.dtype}"
            )
        b, c, l_seq = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
        if weight.ndim != 2 or int(weight.shape[0]) != c or int(weight.shape[1]) != 4:
            raise ValueError(
                f"fp8pipe::causal_conv1d_k4_silu requires weight [C={c}, 4], "
                f"got {tuple(weight.shape)}"
            )
        weight = weight.contiguous()
        has_bias = bias is not None
        b_arg = bias.contiguous() if has_bias and bias is not None else weight
        # Preserve [B, L, C].transpose(1, 2) stride layout when stride_c == 1 so callers
        # (Qwen3_5GatedDeltaNet) avoid contiguous copies before and after causal_conv1d.
        if int(x.stride(1)) == 1 and int(x.stride(2)) == c:
            out = torch.empty((b, l_seq, c), device=x.device, dtype=x.dtype).transpose(1, 2)
        else:
            if not x.is_contiguous():
                x = x.contiguous()
            out = torch.empty_like(x)
        if b == 0 or c == 0 or l_seq == 0:
            return out
        bc = 16
        bl = 64 if l_seq <= 64 else 128
        grid = (triton.cdiv(c, bc), b)
        _causal_conv1d_k4_silu_kernel[grid](
            x,
            weight,
            b_arg,
            out,
            c,
            l_seq,
            int(x.stride(0)),
            int(x.stride(1)),
            int(x.stride(2)),
            int(out.stride(0)),
            int(out.stride(1)),
            int(out.stride(2)),
            has_bias,
            bool(do_silu),
            bc,
            bl,
            num_warps=4,
        )
        return out

    @_causal_conv1d_k4_silu_op.register_fake
    def _(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        do_silu: bool,
    ) -> torch.Tensor:
        b, c, l_seq = x.shape
        if int(x.stride(1)) == 1 and int(x.stride(2)) == c:
            return torch.empty((b, l_seq, c), device=x.device, dtype=x.dtype).transpose(1, 2)
        return torch.empty_like(x)

    @torch.library.custom_op("fp8pipe::flash_attn_d512", mutates_args=())
    def _flash_attn_d512_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if (
            not (q.is_cuda and k.is_cuda and v.is_cuda)
            or q.ndim != 4
            or k.shape != q.shape
            or v.shape != q.shape
            or int(q.shape[-1]) != 512
            or q.dtype not in (torch.bfloat16, torch.float16)
            or k.dtype != q.dtype
            or v.dtype != q.dtype
        ):
            return F.scaled_dot_product_attention(q, k, v)
        b, h, n, d = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]))
        if b == 0 or h == 0 or n == 0:
            return torch.empty_like(q)
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()

        # For large D=512 attention (N >= 1024, BF16), chunked cuBLAS bmm + fused 1/2-pass
        # Triton softmax hits ~166-173 TFLOPs on A100 (~2.7x faster than split FlashAttention)
        # while capping transient score VRAM strictly to the GPU's memory tier.
        props = torch.cuda.get_device_properties(q.device)
        if q.dtype == torch.bfloat16 and n >= 1024:
            total_vram_gb = float(getattr(props, "total_memory", 0)) / (1024**3)
            max_buf_mb = 768 if total_vram_gb >= 24.0 else (384 if total_vram_gb >= 14.0 else 192)
            bh = b * h
            max_elems = (max_buf_mb * 1024 * 1024) // 2
            mc = min(n, max_elems // max(1, bh * n))
            if mc < n and mc >= 128:
                mc = (mc // 128) * 128
            if mc >= 128:
                q3 = qc.reshape(bh, n, d)
                k3t = kc.reshape(bh, n, d).transpose(1, 2)
                v3 = vc.reshape(bh, n, d)
                o3 = torch.empty_like(q3)
                scale = d**-0.5
                scores = torch.empty((bh, mc, n), device=q.device, dtype=q.dtype)
                bn_pow2 = triton.next_power_of_2(n)
                for start in range(0, n, mc):
                    end = min(start + mc, n)
                    cur_m = end - start
                    s_buf = (
                        scores[:, :cur_m, :]
                        if cur_m == mc
                        else torch.empty((bh, cur_m, n), device=q.device, dtype=q.dtype)
                    )
                    torch.bmm(q3[:, start:end, :], k3t, out=s_buf)
                    if bn_pow2 <= 8192:
                        _scaled_softmax_1pass_pow2_bf16_kernel[(bh * cur_m,)](
                            s_buf, n, scale, BLOCK_N=bn_pow2, num_warps=8
                        )
                    else:
                        _scaled_softmax_online2_bf16_kernel[(bh * cur_m,)](
                            s_buf, n, scale, BLOCK_N=4096, num_warps=8
                        )
                    torch.bmm(s_buf, v3, out=o3[:, start:end, :])
                return o3.reshape(b, h, n, d)

        o = torch.empty_like(qc)
        # Tuned sm_80/sm_89/sm_120 split-FlashAttention fallback for small N / FP16 / low-VRAM.
        optin_smem = int(getattr(props, "shared_memory_per_block_optin", 0))
        if optin_smem >= 140000:
            bm_cfg, bn_cfg, warps_cfg, stages_cfg = 64, 64, 8, 1
        elif n > 8192 and optin_smem >= 73728:
            bm_cfg, bn_cfg, warps_cfg, stages_cfg = 32, 64, 8, 1
        elif optin_smem >= 101376:
            bm_cfg, bn_cfg, warps_cfg, stages_cfg = 32, 32, 4, 2
        else:
            bm_cfg, bn_cfg, warps_cfg, stages_cfg = 32, 32, 4, 1
        grid = (triton.cdiv(n, bm_cfg), b * h)
        try:
            _flash_attn_d512_split_kernel[grid](
                qc,
                kc,
                vc,
                o,
                n,
                d**-0.5,
                BM=bm_cfg,
                BN=bn_cfg,
                num_warps=warps_cfg,
                num_stages=stages_cfg,
            )
        except triton.runtime.errors.OutOfResources:
            if bm_cfg == 32 and bn_cfg == 32 and warps_cfg == 4 and stages_cfg == 1:
                raise
            grid_fb = (triton.cdiv(n, 32), b * h)
            _flash_attn_d512_split_kernel[grid_fb](
                qc, kc, vc, o, n, d**-0.5, BM=32, BN=32, num_warps=4, num_stages=1
            )
        return o

    @_flash_attn_d512_op.register_fake
    def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(q)


def preprocess_u8_to_vae_dino(
    x_u8: torch.Tensor,
    *,
    encode_dino: bool,
    vae_channels_last: bool,
    dino_mean: torch.Tensor | None,
    dino_std: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Convert contiguous uint8 `[B, H, W, 3]` RGB to BF16 VAE `[-1, 1]` and optional DINOv3 input.

    Uses a single-pass Triton kernel on CUDA (`~10x` faster, zero FP32 intermediates) when
    `vae_channels_last=True`, falling back transparently to PyTorch ops on CPU or non-CL mode.
    """
    if (
        _HAS_TRITON
        and x_u8.is_cuda
        and vae_channels_last
        and x_u8.is_contiguous()
        and x_u8.dtype == torch.uint8
        and x_u8.ndim == 4
        and int(x_u8.shape[3]) == 3
    ):
        b, h, w = int(x_u8.shape[0]), int(x_u8.shape[1]), int(x_u8.shape[2])
        hw = h * w
        vae_nhwc = torch.empty((b, h, w, 3), device=x_u8.device, dtype=torch.bfloat16)
        if encode_dino:
            dino_nchw = torch.empty((b, 3, h, w), device=x_u8.device, dtype=torch.bfloat16)
            mr, mg, mb = _extract_rgb_triplet(dino_mean, _IMAGENET_MEAN)
            sr, sg, sb = _extract_rgb_triplet(dino_std, _IMAGENET_STD)
            scale_r = 1.0 / (255.0 * sr)
            scale_g = 1.0 / (255.0 * sg)
            scale_b = 1.0 / (255.0 * sb)
            bias_r = -mr / sr
            bias_g = -mg / sg
            bias_b = -mb / sb
        else:
            dino_nchw = torch.empty(1, device=x_u8.device, dtype=torch.bfloat16)
            scale_r = scale_g = scale_b = 0.0
            bias_r = bias_g = bias_b = 0.0
        if b > 0 and hw > 0:
            grid = (triton.cdiv(hw, 512), b)
            _preprocess_u8_to_vae_dino_kernel[grid](
                x_u8,
                vae_nhwc,
                dino_nchw,
                hw,
                scale_r,
                scale_g,
                scale_b,
                bias_r,
                bias_g,
                bias_b,
                encode_dino,
                512,
                num_warps=4,
            )
        return vae_nhwc.permute(0, 3, 1, 2), (dino_nchw if encode_dino else None)

    x_f32 = x_u8.permute(0, 3, 1, 2).float()
    x_vae = x_f32.mul(1.0 / 127.5).sub_(1.0).to(torch.bfloat16)
    if vae_channels_last:
        if not x_vae.is_contiguous(memory_format=torch.channels_last):
            x_vae = x_vae.to(memory_format=torch.channels_last)
    elif not x_vae.is_contiguous():
        x_vae = x_vae.contiguous()
    if encode_dino:
        mean_t = (
            dino_mean.to(device=x_f32.device, dtype=torch.float32)
            if dino_mean is not None
            else torch.tensor(_IMAGENET_MEAN, device=x_f32.device, dtype=torch.float32).view(
                1, 3, 1, 1
            )
        )
        std_t = (
            dino_std.to(device=x_f32.device, dtype=torch.float32)
            if dino_std is not None
            else torch.tensor(_IMAGENET_STD, device=x_f32.device, dtype=torch.float32).view(
                1, 3, 1, 1
            )
        )
        x_dino: torch.Tensor | None = (
            x_f32.mul(1.0 / 255.0).sub_(mean_t).div_(std_t).to(torch.bfloat16)
        )
    else:
        x_dino = None
    return x_vae, x_dino


def _check_resnet_compat(r: Any) -> bool:
    """Validate that a diffusers ResnetBlock2D matches FastFlux2EncoderModule invariants."""
    norm1 = getattr(r, "norm1", None)
    norm2 = getattr(r, "norm2", None)
    conv1 = getattr(r, "conv1", None)
    conv2 = getattr(r, "conv2", None)
    if norm1 is None or norm2 is None or conv1 is None or conv2 is None:
        return False
    return (
        getattr(norm1, "num_groups", 0) == 32
        and getattr(norm2, "num_groups", 0) == 32
        and getattr(norm1, "num_channels", 0) in _SUPPORTED_GN_CHANNELS
        and getattr(norm2, "num_channels", 0) in _SUPPORTED_GN_CHANNELS
        and getattr(norm1, "weight", None) is not None
        and getattr(norm1, "bias", None) is not None
        and getattr(norm2, "weight", None) is not None
        and getattr(norm2, "bias", None) is not None
        and getattr(conv1, "bias", None) is not None
        and getattr(conv2, "bias", None) is not None
        and float(getattr(r, "output_scale_factor", 1.0)) == 1.0
        and getattr(r, "time_emb_proj", None) is None
    )


def can_use_fast_flux2_encoder(vae: Any, device: str, vae_channels_last: bool) -> bool:
    """Return True if `vae` matches the standard BF16 `AutoencoderKLFlux2` encoder layout."""
    if not (_HAS_TRITON and _parse_cuda_device_index(device) is not None and vae_channels_last):
        return False
    enc = getattr(vae, "encoder", None)
    qc = getattr(vae, "quant_conv", None)
    bn = getattr(vae, "bn", None)
    if enc is None or qc is None or bn is None:
        return False
    if not (hasattr(enc, "conv_in") and hasattr(enc, "down_blocks") and hasattr(enc, "mid_block")):
        return False
    if not (hasattr(enc, "conv_norm_out") and hasattr(enc, "conv_out")):
        return False
    if getattr(qc, "out_channels", 0) != 64:
        return False
    if enc.conv_in.weight.dtype != torch.bfloat16:
        return False
    if getattr(enc.conv_in, "out_channels", 0) not in _SUPPORTED_GN_CHANNELS:
        return False
    if getattr(enc.conv_norm_out, "num_groups", 0) != 32:
        return False
    if getattr(enc.conv_norm_out, "num_channels", 0) not in _SUPPORTED_GN_CHANNELS:
        return False
    if (
        getattr(enc.conv_norm_out, "weight", None) is None
        or getattr(enc.conv_norm_out, "bias", None) is None
    ):
        return False
    bn_mean = getattr(bn, "running_mean", None)
    bn_var = getattr(bn, "running_var", None)
    if (
        bn_mean is None
        or bn_var is None
        or int(bn_mean.numel()) != 128
        or int(bn_var.numel()) != 128
    ):
        return False

    for db in enc.down_blocks:
        for r in db.resnets:
            if not _check_resnet_compat(r):
                return False
        if db.downsamplers is not None:
            for ds in db.downsamplers:
                ds_conv = getattr(ds, "conv", None)
                if not (
                    ds_conv is not None
                    and getattr(ds, "use_conv", True)
                    and getattr(ds, "norm", None) is None
                    and getattr(ds, "padding", 0) == 0
                    and tuple(getattr(ds_conv, "stride", ())) == (2, 2)
                    and tuple(getattr(ds_conv, "padding", ())) == (0, 0)
                    and getattr(ds_conv, "out_channels", 0) in _SUPPORTED_GN_CHANNELS
                ):
                    return False

    mb = enc.mid_block
    if len(mb.resnets) != 2 or len(mb.attentions) != 1 or mb.attentions[0] is None:
        return False
    if not all(_check_resnet_compat(r) for r in mb.resnets):
        return False
    attn = mb.attentions[0]
    if getattr(attn, "heads", 0) != 1 or getattr(attn, "group_norm", None) is None:
        return False
    if (
        attn.group_norm.num_groups != 32
        or attn.group_norm.num_channels != 512
        or getattr(attn.group_norm, "weight", None) is None
        or getattr(attn.group_norm, "bias", None) is None
    ):
        return False
    if float(getattr(attn, "rescale_output_factor", 1.0)) != 1.0:
        return False
    to_out = getattr(attn, "to_out", None)
    if not to_out or len(to_out) < 1:
        return False
    for proj in (
        getattr(attn, "to_q", None),
        getattr(attn, "to_k", None),
        getattr(attn, "to_v", None),
        to_out[0],
    ):
        if (
            proj is None
            or getattr(proj, "in_features", 0) != 512
            or getattr(proj, "out_features", 0) != 512
        ):
            return False
    return True


def can_use_fp8_flux2_encoder(device: str) -> bool:
    """Return True if the CUDA device has native FP8 E4M3 Tensor Cores (Ada/Hopper/Blackwell)."""
    if not _HAS_TRITON:
        return False
    dev_idx = _parse_cuda_device_index(device)
    if dev_idx is None:
        return False
    try:
        major, minor = torch.cuda.get_device_capability(dev_idx)
        return (major, minor) >= (8, 9)
    except Exception:
        return False


def _quantize_conv3x3_weight_fp8(
    conv: nn.Conv2d,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-quantize a 3x3 Conv2d weight `[Cout, Cin, 3, 3]` to FP8 E4M3 `[Cout, 9 * Cin]`.

    Uses `28.0` (exact 4-bit exponent shift below `448.0`) paired with `[-32.0, 32.0]` activation
    clamping so every `BK=64` FP16 Tensor Core MMA step is strictly bounded by
    `64 * 32.0 * 28.0 = 57,344 < 65,504 (FP16_MAX)`, making overflow mathematically impossible.
    """
    w_ohwi = conv.weight.detach().permute(0, 2, 3, 1).contiguous()  # [Cout, 3, 3, Cin]
    w_f32 = w_ohwi.float()
    sw = torch.clamp(w_f32.abs().amax(dim=(1, 2, 3)) / 28.0, min=1e-12)
    w_q = (
        torch.clamp(w_f32 / sw.view(-1, 1, 1, 1), min=-28.0, max=28.0)
        .to(torch.float8_e4m3fn)
        .reshape(w_ohwi.shape[0], -1)
        .contiguous()
    )
    return w_q, sw.contiguous()


def _is_fp8_conv3x3_eligible(
    conv: nn.Conv2d,
    *,
    expected_stride: tuple[int, int] = (1, 1),
    expected_padding: tuple[int, int] = (1, 1),
) -> bool:
    """Check whether a Conv2d layer matches our Triton FP8 implicit-GEMM kernel constraints."""
    if not isinstance(conv, nn.Conv2d):
        return False
    w = conv.weight
    return (
        w.ndim == 4
        and int(w.shape[2]) == 3
        and int(w.shape[3]) == 3
        and int(w.shape[0]) in _SUPPORTED_GN_CHANNELS
        and int(w.shape[1]) in _SUPPORTED_GN_CHANNELS
        and (int(w.shape[0]) % 128 == 0)
        and (int(w.shape[1]) % 64 == 0)
        and tuple(conv.stride) == expected_stride
        and tuple(conv.padding) == expected_padding
        and conv.groups == 1
        and tuple(conv.dilation) == (1, 1)
        and conv.bias is not None
    )


class FastFlux2EncoderModule(nn.Module):
    """Fused BF16/FP8 FLUX.2 VAE encoder + mean-only `quant_conv` + 128-ch `vae.bn` normalization.

    Reuses the pretrained weights of `vae.encoder` directly (zero weight duplication except the
    tiny `[32, 64, 1, 1]` sliced `quant_conv_mean`, plus optional ~30 MB FP8 packed 3x3 ResNet
    weights when `use_fp8=True`; `Downsample2D` remains BF16 so the unnormalized residual stream
    never clips FP8 outliers) and outputs `[B, 32, H/8, W/8]` float32 BN-normalized latents ready
    for FP8 quantization.
    """

    bm: torch.Tensor
    bs: torch.Tensor

    def __init__(self, vae: Any, *, use_fp8: bool = False) -> None:
        super().__init__()
        self.enc = vae.encoder
        self.use_fp8 = bool(use_fp8)
        qc = vae.quant_conv
        qc_mean = nn.Conv2d(
            qc.in_channels,
            32,
            kernel_size=qc.kernel_size,
            stride=qc.stride,
            padding=qc.padding,
            bias=(qc.bias is not None),
        ).to(device=qc.weight.device, dtype=qc.weight.dtype)
        with torch.no_grad():
            qc_mean.weight.copy_(qc.weight[:32])
            if qc.bias is not None and qc_mean.bias is not None:
                qc_mean.bias.copy_(qc.bias[:32])
        self.quant_conv_mean = qc_mean.to(memory_format=torch.channels_last)

        self.register_buffer(
            "bm",
            vae.bn.running_mean.detach().float().view(1, -1, 1, 1).to(qc.weight.device),
        )
        bn_eps = float(getattr(vae.config, "batch_norm_eps", 1e-4))
        self.register_buffer(
            "bs",
            torch.sqrt(
                vae.bn.running_var.detach().float().view(1, -1, 1, 1).to(qc.weight.device) + bn_eps
            ),
        )

        # Pre-pack 3->128 3x3 conv_in weight [27, 128] (~7 KB) for fused conv_in + bias + GN stats.
        self._has_fused_conv_in = False
        conv_in = self.enc.conv_in
        if (
            isinstance(conv_in, nn.Conv2d)
            and int(conv_in.in_channels) == 3
            and int(conv_in.out_channels) == 128
            and tuple(conv_in.kernel_size) == (3, 3)
            and tuple(conv_in.stride) == (1, 1)
            and tuple(conv_in.padding) == (1, 1)
            and int(conv_in.groups) == 1
            and tuple(conv_in.dilation) == (1, 1)
            and conv_in.bias is not None
            and conv_in.weight.dtype == torch.bfloat16
        ):
            w_pack = conv_in.weight.detach().permute(2, 3, 1, 0).reshape(27, 128).contiguous()
            self.register_buffer("_conv_in_w_pack", w_pack)
            self._has_fused_conv_in = True

        # Pre-quantize eligible 3x3 ResNet convs keyed by stable path strings (deepcopy-safe).
        # Downsample2D remains BF16 for higher latent cos_sim (~0.99945) and -0.50 GB peak VRAM.
        self._fp8_w_by_key: dict[str, tuple[str, str]] = {}
        if self.use_fp8:
            idx = 0
            keyed_convs: list[tuple[str, nn.Conv2d]] = []
            for db_idx, db in enumerate(self.enc.down_blocks):
                for r_idx, r in enumerate(db.resnets):
                    keyed_convs.append((f"down.{db_idx}.res.{r_idx}.conv1", r.conv1))
                    keyed_convs.append((f"down.{db_idx}.res.{r_idx}.conv2", r.conv2))
            for r_idx, r in enumerate(self.enc.mid_block.resnets):
                keyed_convs.append((f"mid.res.{r_idx}.conv1", r.conv1))
                keyed_convs.append((f"mid.res.{r_idx}.conv2", r.conv2))

            for key, conv in keyed_convs:
                if _is_fp8_conv3x3_eligible(conv, expected_stride=(1, 1), expected_padding=(1, 1)):
                    w_q, sw = _quantize_conv3x3_weight_fp8(conv)
                    wn = f"_fp8_w_{idx}"
                    sn = f"_fp8_sw_{idx}"
                    self.register_buffer(wn, w_q)
                    self.register_buffer(sn, sw)
                    self._fp8_w_by_key[key] = (wn, sn)
                    idx += 1

    def _get_fp8_weight(self, key: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        names = self._fp8_w_by_key.get(key)
        if names is None:
            return None
        return getattr(self, names[0]), getattr(self, names[1])

    def _run_resnet(
        self,
        r: Any,
        x: torch.Tensor,
        pre_stats: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        key_prefix: str,
        emit_next_stats: bool,
        pad_for_downsample: bool = False,
        out_fp8_for_downsample: bool = False,
        mid_pause_fn: Callable[[], None] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        need_pad = pad_for_downsample or out_fp8_for_downsample
        fp8_c1 = self._get_fp8_weight(f"{key_prefix}.conv1") if self.use_fp8 else None
        fp8_c2 = self._get_fp8_weight(f"{key_prefix}.conv2") if self.use_fp8 else None
        if fp8_c1 is not None and fp8_c2 is not None:
            w1_fp8, sw1 = fp8_c1
            w2_fp8, sw2 = fp8_c2
            if pre_stats is not None:
                s_buf, sq_buf = pre_stats
                h_fp8 = torch.ops.fp8pipe.gn_apply_prestats_fp8(
                    x,
                    s_buf,
                    sq_buf,
                    r.norm1.weight,
                    r.norm1.bias,
                    int(r.norm1.num_groups),
                    float(r.norm1.eps),
                    True,
                )
            else:
                h_fp8 = torch.ops.fp8pipe.gn_silu_fp8(
                    x,
                    r.norm1.weight,
                    r.norm1.bias,
                    int(r.norm1.num_groups),
                    float(r.norm1.eps),
                    True,
                )

            # conv1 + bias + norm2 stats fused in one FP8 implicit-GEMM pass.
            h, s2, sq2 = torch.ops.fp8pipe.fp8_conv3x3_s1p1_stats(
                h_fp8, w1_fp8, None, r.conv1.bias, sw1, int(r.norm2.num_groups), True
            )
            if mid_pause_fn is not None:
                mid_pause_fn()
            h2_fp8 = torch.ops.fp8pipe.gn_apply_prestats_fp8(
                h,
                s2,
                sq2,
                r.norm2.weight,
                r.norm2.bias,
                int(r.norm2.num_groups),
                float(r.norm2.eps),
                True,
            )
            res = r.conv_shortcut(x) if r.conv_shortcut is not None else x

            if need_pad:
                # Emit BF16 padded `(0,1,0,1)` directly so Downsample2D runs lossless in BF16.
                out = torch.ops.fp8pipe.fp8_conv3x3_s1p1_res_pad0101(
                    h2_fp8, w2_fp8, res, r.conv2.bias, sw2
                )
                return out, None
            if emit_next_stats:
                out, ns, nsq = torch.ops.fp8pipe.fp8_conv3x3_s1p1_stats(
                    h2_fp8, w2_fp8, res, r.conv2.bias, sw2, 32, True
                )
                return out, (ns, nsq)
            out, _, _ = torch.ops.fp8pipe.fp8_conv3x3_s1p1_stats(
                h2_fp8, w2_fp8, res, r.conv2.bias, sw2, 32, False
            )
            return out, None

        if pre_stats is not None:
            s_buf, sq_buf = pre_stats
            h = torch.ops.fp8pipe.gn_apply_prestats(
                x,
                s_buf,
                sq_buf,
                r.norm1.weight,
                r.norm1.bias,
                int(r.norm1.num_groups),
                float(r.norm1.eps),
                True,
            )
        else:
            h = torch.ops.fp8pipe.gn_silu(
                x,
                None,
                r.norm1.weight,
                r.norm1.bias,
                int(r.norm1.num_groups),
                float(r.norm1.eps),
                True,
            )

        # conv1 without bias -> conv1.bias is folded directly into norm2 shift in registers.
        h = F.conv2d(h, r.conv1.weight, None, stride=r.conv1.stride, padding=r.conv1.padding)
        if mid_pause_fn is not None:
            mid_pause_fn()
        h = torch.ops.fp8pipe.gn_silu(
            h,
            r.conv1.bias,
            r.norm2.weight,
            r.norm2.bias,
            int(r.norm2.num_groups),
            float(r.norm2.eps),
            True,
        )
        h = F.conv2d(h, r.conv2.weight, None, stride=r.conv2.stride, padding=r.conv2.padding)
        res = r.conv_shortcut(x) if r.conv_shortcut is not None else x

        if need_pad:
            out = torch.ops.fp8pipe.res_add_bias_pad0101(h, res, r.conv2.bias)
            return out, None
        if emit_next_stats:
            out, ns, nsq = torch.ops.fp8pipe.res_add_bias_stats(h, res, r.conv2.bias, 32)
            return out, (ns, nsq)
        out = h + res + r.conv2.bias.view(1, -1, 1, 1)
        return out, None

    def _run_mid_attn(
        self,
        attn: Any,
        x: torch.Tensor,
        pre_stats: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        residual = x
        b, c, h_sp, w_sp = x.shape
        if pre_stats is not None:
            s_buf, sq_buf = pre_stats
            h = torch.ops.fp8pipe.gn_apply_prestats(
                x,
                s_buf,
                sq_buf,
                attn.group_norm.weight,
                attn.group_norm.bias,
                int(attn.group_norm.num_groups),
                float(attn.group_norm.eps),
                False,
            )
        else:
            h = torch.ops.fp8pipe.gn_silu(
                x,
                None,
                attn.group_norm.weight,
                attn.group_norm.bias,
                int(attn.group_norm.num_groups),
                float(attn.group_norm.eps),
                False,
            )
        # h is channels_last [B, C, H, W] -> permute(0, 2, 3, 1) is contiguous [B, H, W, C].
        h_seq = h.permute(0, 2, 3, 1).reshape(b, h_sp * w_sp, c)
        q = attn.to_q(h_seq).unsqueeze(1)
        k = attn.to_k(h_seq).unsqueeze(1)
        v = attn.to_v(h_seq).unsqueeze(1)
        out = torch.ops.fp8pipe.flash_attn_d512(q, k, v).squeeze(1)
        out = attn.to_out[0](out)
        out_cl = out.reshape(b, h_sp, w_sp, c).permute(0, 3, 1, 2)
        return out_cl + residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode BF16 channels-last RGB `[-1, 1]` to FP32 BN-normalized `[B, 32, H/8, W/8]`."""
        # Fuse 3->128 conv_in + bias + GroupNorm stats for down_blocks[0].resnets[0].norm1.
        if self._has_fused_conv_in and x.is_cuda and x.dtype == torch.bfloat16:
            h, s_buf, sq_buf = torch.ops.fp8pipe.conv_in_3to128_bias_stats(
                x, self._conv_in_w_pack, self.enc.conv_in.bias, 32
            )
            pre_stats: tuple[torch.Tensor, torch.Tensor] | None = (s_buf, sq_buf)
        else:
            h = F.conv2d(
                x,
                self.enc.conv_in.weight,
                None,
                stride=self.enc.conv_in.stride,
                padding=self.enc.conv_in.padding,
            )
            if self.enc.conv_in.bias is not None:
                h, s_buf, sq_buf = torch.ops.fp8pipe.add_bias_stats(h, self.enc.conv_in.bias, 32)
                pre_stats = (s_buf, sq_buf)
            else:
                pre_stats = None

        for db_idx, db in enumerate(self.enc.down_blocks):
            n_res = len(db.resnets)
            has_single_pad0_ds = (
                db.downsamplers is not None
                and len(db.downsamplers) == 1
                and getattr(db.downsamplers[0], "padding", 0) == 0
            )
            for r_idx, r in enumerate(db.resnets):
                is_last_res = r_idx + 1 == n_res
                key_prefix = f"down.{db_idx}.res.{r_idx}"
                if is_last_res and has_single_pad0_ds:
                    h, pre_stats = self._run_resnet(
                        r,
                        h,
                        pre_stats,
                        key_prefix=key_prefix,
                        emit_next_stats=False,
                        pad_for_downsample=True,
                    )
                else:
                    has_next_gn = (not is_last_res) or (db.downsamplers is None)
                    h, pre_stats = self._run_resnet(
                        r,
                        h,
                        pre_stats,
                        key_prefix=key_prefix,
                        emit_next_stats=has_next_gn,
                        pad_for_downsample=False,
                    )
            if db.downsamplers is not None:
                if has_single_pad0_ds:
                    ds_conv = db.downsamplers[0].conv
                    h = F.conv2d(
                        h, ds_conv.weight, None, stride=ds_conv.stride, padding=ds_conv.padding
                    )
                    if ds_conv.bias is not None:
                        h, s_buf, sq_buf = torch.ops.fp8pipe.add_bias_stats(h, ds_conv.bias, 32)
                        pre_stats = (s_buf, sq_buf)
                    else:
                        pre_stats = None
                else:
                    for ds in db.downsamplers:
                        h = ds(h)
                    pre_stats = None

        mb = self.enc.mid_block
        h, pre_stats = self._run_resnet(
            mb.resnets[0], h, pre_stats, key_prefix="mid.res.0", emit_next_stats=True
        )
        h = self._run_mid_attn(mb.attentions[0], h, pre_stats)
        h, pre_stats = self._run_resnet(
            mb.resnets[1], h, None, key_prefix="mid.res.1", emit_next_stats=True
        )

        assert pre_stats is not None
        s_buf, sq_buf = pre_stats
        h = torch.ops.fp8pipe.gn_apply_prestats(
            h,
            s_buf,
            sq_buf,
            self.enc.conv_norm_out.weight,
            self.enc.conv_norm_out.bias,
            int(self.enc.conv_norm_out.num_groups),
            float(self.enc.conv_norm_out.eps),
            True,
        )
        h = self.enc.conv_out(h)
        raw_lat = self.quant_conv_mean(h)
        patched = F.pixel_unshuffle(raw_lat.float().contiguous(), 2)
        normed_128 = (patched - self.bm) / self.bs
        return F.pixel_shuffle(normed_128, 2)

    def forward_paced(
        self,
        x: torch.Tensor,
        stage_pause_fn: Callable[[float], None],
    ) -> torch.Tensor:
        """Eager equivalent of `forward` with FLOP-weighted intra-layer GPU pacing pauses."""
        if self._has_fused_conv_in and x.is_cuda and x.dtype == torch.bfloat16:
            h, s_buf, sq_buf = torch.ops.fp8pipe.conv_in_3to128_bias_stats(
                x, self._conv_in_w_pack, self.enc.conv_in.bias, 32
            )
            pre_stats: tuple[torch.Tensor, torch.Tensor] | None = (s_buf, sq_buf)
        else:
            h = F.conv2d(
                x,
                self.enc.conv_in.weight,
                None,
                stride=self.enc.conv_in.stride,
                padding=self.enc.conv_in.padding,
            )
            if self.enc.conv_in.bias is not None:
                h, s_buf, sq_buf = torch.ops.fp8pipe.add_bias_stats(h, self.enc.conv_in.bias, 32)
                pre_stats = (s_buf, sq_buf)
            else:
                pre_stats = None
        stage_pause_fn(0.5)

        down_res_weights = (1.2, 1.2, 1.0, 0.8)
        down_ds_weights = (0.8, 0.8, 0.6, 0.4)
        for db_idx, db in enumerate(self.enc.down_blocks):
            n_res = len(db.resnets)
            has_single_pad0_ds = (
                db.downsamplers is not None
                and len(db.downsamplers) == 1
                and getattr(db.downsamplers[0], "padding", 0) == 0
            )
            res_w = down_res_weights[db_idx] if db_idx < len(down_res_weights) else 0.8
            ds_w = down_ds_weights[db_idx] if db_idx < len(down_ds_weights) else 0.4
            split_conv = db_idx <= 2
            mid_fn = (lambda _w=res_w: stage_pause_fn(_w)) if split_conv else None
            for r_idx, r in enumerate(db.resnets):
                is_last_res = r_idx + 1 == n_res
                key_prefix = f"down.{db_idx}.res.{r_idx}"
                if is_last_res and has_single_pad0_ds:
                    h, pre_stats = self._run_resnet(
                        r,
                        h,
                        pre_stats,
                        key_prefix=key_prefix,
                        emit_next_stats=False,
                        pad_for_downsample=True,
                        mid_pause_fn=mid_fn,
                    )
                else:
                    has_next_gn = (not is_last_res) or (db.downsamplers is None)
                    h, pre_stats = self._run_resnet(
                        r,
                        h,
                        pre_stats,
                        key_prefix=key_prefix,
                        emit_next_stats=has_next_gn,
                        pad_for_downsample=False,
                        mid_pause_fn=mid_fn,
                    )
                stage_pause_fn(res_w)
            if db.downsamplers is not None:
                if has_single_pad0_ds:
                    ds_conv = db.downsamplers[0].conv
                    h = F.conv2d(
                        h, ds_conv.weight, None, stride=ds_conv.stride, padding=ds_conv.padding
                    )
                    if ds_conv.bias is not None:
                        h, s_buf, sq_buf = torch.ops.fp8pipe.add_bias_stats(h, ds_conv.bias, 32)
                        pre_stats = (s_buf, sq_buf)
                    else:
                        pre_stats = None
                else:
                    for ds in db.downsamplers:
                        h = ds(h)
                    pre_stats = None
                stage_pause_fn(ds_w)

        mb = self.enc.mid_block
        h, pre_stats = self._run_resnet(
            mb.resnets[0], h, pre_stats, key_prefix="mid.res.0", emit_next_stats=True
        )
        stage_pause_fn(0.6)
        h = self._run_mid_attn(mb.attentions[0], h, pre_stats)
        stage_pause_fn(0.6)
        h, pre_stats = self._run_resnet(
            mb.resnets[1], h, None, key_prefix="mid.res.1", emit_next_stats=True
        )
        stage_pause_fn(0.6)

        assert pre_stats is not None
        s_buf, sq_buf = pre_stats
        h = torch.ops.fp8pipe.gn_apply_prestats(
            h,
            s_buf,
            sq_buf,
            self.enc.conv_norm_out.weight,
            self.enc.conv_norm_out.bias,
            int(self.enc.conv_norm_out.num_groups),
            float(self.enc.conv_norm_out.eps),
            True,
        )
        h = self.enc.conv_out(h)
        raw_lat = self.quant_conv_mean(h)
        patched = F.pixel_unshuffle(raw_lat.float().contiguous(), 2)
        normed_128 = (patched - self.bm) / self.bs
        out = F.pixel_shuffle(normed_128, 2)
        stage_pause_fn(0.4)
        return out
