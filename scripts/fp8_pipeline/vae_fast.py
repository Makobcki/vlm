"""Blackwell-optimized Triton kernels & fused FLUX.2 VAE encoder (`cos >= 0.99997` BF16).

Accelerates the memory-bandwidth-bound and fallback stages of `AutoencoderKLFlux2` on `sm_120`
(RTX PRO 6000 Blackwell / RTX 50-series) while remaining 100% compatible with `torch.compile`
via `@torch.library.custom_op`:

  1. `preprocess_u8_to_vae_dino`: Single-read Triton kernel converting uint8 NHWC RGB into both
     BF16 channels-last VAE input `[-1, 1]` and BF16 NCHW ImageNet-normalized DINOv3 input (~10x
     faster than separate FP32 PyTorch ops; eliminates ~900 MB transient FP32 tensors at bs=96).
  2. Coalesced NHWC Triton GroupNorm + SiLU (~96% DRAM BW vs Inductor's ~48% strided NHWC
     reduction), folding preceding `conv1.bias` in registers, fusing `conv2.bias + residual_add`
     with the next block's GroupNorm stats, and fusing `conv2.bias + residual_add + pad(0,1,0,1)`
     ahead of `Downsample2D`.
  3. `flash_attn_d512`: Split-2x256 Triton FlashAttention for the single-head `D=512` mid-block
     attention that fits `sm_120`'s 99 KB shared memory (~1.67x faster than `sm80` mem-efficient
     fallback).
  4. `FastFlux2EncoderModule`: Fuses the patched `vae.encoder`, sliced `quant_conv` (first 32
     mean channels only, dropping unused `logvar`), and `pixel_unshuffle(2) -> vae.bn ->
     pixel_shuffle(2)` into one compile-friendly module.
"""

from __future__ import annotations

import logging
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


def _block_pix_for_channels(c: int) -> int:
    if c <= 128:
        return 32
    if c <= 256:
        return 16
    return 8


if _HAS_TRITON:

    @triton.jit
    def _preprocess_u8_to_vae_dino_kernel(
        u8_ptr,
        vae_ptr,
        dino_ptr,
        HW,
        DO_DINO: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        b = tl.program_id(1)
        p_offs = pid_p * BLOCK_PIX + tl.arange(0, BLOCK_PIX)
        mask = p_offs < HW
        base_rgb = (b * HW + p_offs) * 3
        r = tl.load(u8_ptr + base_rgb + 0, mask=mask, other=0).to(tl.float32)
        g = tl.load(u8_ptr + base_rgb + 1, mask=mask, other=0).to(tl.float32)
        bl = tl.load(u8_ptr + base_rgb + 2, mask=mask, other=0).to(tl.float32)

        inv1275: tl.constexpr = 1.0 / 127.5
        tl.store(vae_ptr + base_rgb + 0, (r * inv1275 - 1.0).to(tl.bfloat16), mask=mask)
        tl.store(vae_ptr + base_rgb + 1, (g * inv1275 - 1.0).to(tl.bfloat16), mask=mask)
        tl.store(vae_ptr + base_rgb + 2, (bl * inv1275 - 1.0).to(tl.bfloat16), mask=mask)

        if DO_DINO:
            # ImageNet norm: (x / 255 - mean) / std
            dino_b_base = b * 3 * HW + p_offs
            tl.store(
                dino_ptr + dino_b_base + 0 * HW,
                (r * 0.017124753831663668 - 2.1179039301310043).to(tl.bfloat16),
                mask=mask,
            )
            tl.store(
                dino_ptr + dino_b_base + 1 * HW,
                (g * 0.01750700280112045 - 2.0357142857142856).to(tl.bfloat16),
                mask=mask,
            )
            tl.store(
                dino_ptr + dino_b_base + 2 * HW,
                (bl * 0.017429193899782137 - 1.8044444444444445).to(tl.bfloat16),
                mask=mask,
            )

    @triton.jit
    def _gn_nhwc_stats_bias_kernel(
        x_ptr,
        prev_bias_ptr,
        sum_ptr,
        sq_ptr,
        HW,
        C: tl.constexpr,
        G: tl.constexpr,
        CPG: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
        HAS_PREV_BIAS: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        b = tl.program_id(1)
        p_offs = pid_p * BLOCK_PIX + tl.arange(0, BLOCK_PIX)
        p_mask = p_offs < HW
        c_offs = tl.arange(0, C)
        ptrs = x_ptr + (b * HW + p_offs[:, None]) * C + c_offs[None, :]
        x = tl.load(ptrs, mask=p_mask[:, None], other=0.0).to(tl.float32)
        if HAS_PREV_BIAS:
            pb = tl.load(prev_bias_ptr + c_offs).to(tl.float32)
            x = tl.where(p_mask[:, None], x + pb[None, :], 0.0)
        s_c = tl.sum(x, axis=0)
        sq_c = tl.sum(x * x, axis=0)
        s_g = tl.sum(tl.reshape(s_c, (G, CPG)), axis=1)
        sq_g = tl.sum(tl.reshape(sq_c, (G, CPG)), axis=1)
        g_offs = tl.arange(0, G)
        tl.atomic_add(sum_ptr + b * G + g_offs, s_g)
        tl.atomic_add(sq_ptr + b * G + g_offs, sq_g)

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
        pid_p = tl.program_id(0)
        b = tl.program_id(1)
        p_offs = pid_p * BLOCK_PIX + tl.arange(0, BLOCK_PIX)
        p_mask = p_offs < HW
        c_offs = tl.arange(0, C)
        g_idx = c_offs // CPG
        inv_n = 1.0 / (HW * CPG)
        s = tl.load(sum_ptr + b * G + g_idx)
        sq = tl.load(sq_ptr + b * G + g_idx)
        mean = s * inv_n
        var = tl.maximum(sq * inv_n - mean * mean, 0.0)
        rstd = tl.rsqrt(var + eps)
        gamma = tl.load(w_ptr + c_offs).to(tl.float32)
        beta = tl.load(b_ptr + c_offs).to(tl.float32)
        scale = rstd * gamma
        shift = beta - mean * scale
        if HAS_PREV_BIAS:
            pb = tl.load(prev_bias_ptr + c_offs).to(tl.float32)
            shift = shift + pb * scale
        ptrs = x_ptr + (b * HW + p_offs[:, None]) * C + c_offs[None, :]
        x = tl.load(ptrs, mask=p_mask[:, None], other=0.0).to(tl.float32)
        y = x * scale[None, :] + shift[None, :]
        if DO_SILU:
            y = y * tl.sigmoid(y)
        tl.store(
            out_ptr + (b * HW + p_offs[:, None]) * C + c_offs[None, :],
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
        C: tl.constexpr,
        G: tl.constexpr,
        CPG: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        b = tl.program_id(1)
        p_offs = pid_p * BLOCK_PIX + tl.arange(0, BLOCK_PIX)
        p_mask = p_offs < HW
        c_offs = tl.arange(0, C)
        offs = (b * HW + p_offs[:, None]) * C + c_offs[None, :]
        x = tl.load(x_ptr + offs, mask=p_mask[:, None], other=0.0).to(tl.float32)
        bi = tl.load(bias_ptr + c_offs).to(tl.float32)
        y = tl.where(p_mask[:, None], x + bi[None, :], 0.0)
        tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=p_mask[:, None])
        s_c = tl.sum(y, axis=0)
        sq_c = tl.sum(y * y, axis=0)
        s_g = tl.sum(tl.reshape(s_c, (G, CPG)), axis=1)
        sq_g = tl.sum(tl.reshape(sq_c, (G, CPG)), axis=1)
        g_offs = tl.arange(0, G)
        tl.atomic_add(sum_ptr + b * G + g_offs, s_g)
        tl.atomic_add(sq_ptr + b * G + g_offs, sq_g)

    @triton.jit
    def _res_add_bias_and_stats_kernel(
        x_ptr,
        res_ptr,
        bias_ptr,
        out_ptr,
        sum_ptr,
        sq_ptr,
        HW,
        C: tl.constexpr,
        G: tl.constexpr,
        CPG: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        b = tl.program_id(1)
        p_offs = pid_p * BLOCK_PIX + tl.arange(0, BLOCK_PIX)
        p_mask = p_offs < HW
        c_offs = tl.arange(0, C)
        offs = (b * HW + p_offs[:, None]) * C + c_offs[None, :]
        x = tl.load(x_ptr + offs, mask=p_mask[:, None], other=0.0).to(tl.float32)
        r = tl.load(res_ptr + offs, mask=p_mask[:, None], other=0.0).to(tl.float32)
        bi = tl.load(bias_ptr + c_offs).to(tl.float32)
        y = tl.where(p_mask[:, None], x + r + bi[None, :], 0.0)
        tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=p_mask[:, None])
        s_c = tl.sum(y, axis=0)
        sq_c = tl.sum(y * y, axis=0)
        s_g = tl.sum(tl.reshape(s_c, (G, CPG)), axis=1)
        sq_g = tl.sum(tl.reshape(sq_c, (G, CPG)), axis=1)
        g_offs = tl.arange(0, G)
        tl.atomic_add(sum_ptr + b * G + g_offs, s_g)
        tl.atomic_add(sq_ptr + b * G + g_offs, sq_g)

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
        pid_p = tl.program_id(0)
        b = tl.program_id(1)
        H1 = H + 1
        W1 = W + 1
        HW1 = H1 * W1
        p_offs = pid_p * BLOCK_PIX + tl.arange(0, BLOCK_PIX)
        p_mask = p_offs < HW1
        oh = p_offs // W1
        ow = p_offs % W1
        in_src = p_mask & (oh < H) & (ow < W)

        c_offs = tl.arange(0, C)
        src_offs = ((b * H + oh) * W + ow)[:, None] * C + c_offs[None, :]
        x = tl.load(x_ptr + src_offs, mask=in_src[:, None], other=0.0).to(tl.float32)
        r = tl.load(res_ptr + src_offs, mask=in_src[:, None], other=0.0).to(tl.float32)
        bi = tl.load(bias_ptr + c_offs).to(tl.float32)
        y = tl.where(in_src[:, None], x + r + bi[None, :], 0.0)
        dst_offs = (b * HW1 + p_offs[:, None]) * C + c_offs[None, :]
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
        b = tl.program_id(1)
        q_offs = pid_m * BM + tl.arange(0, BM)
        d0 = tl.arange(0, 256)
        d1 = 256 + tl.arange(0, 256)
        q_mask = q_offs < N
        base = b * N * 512
        q0 = tl.load(
            q_ptr + base + q_offs[:, None] * 512 + d0[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        q1 = tl.load(
            q_ptr + base + q_offs[:, None] * 512 + d1[None, :],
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
                k_ptr + base + n_offs[:, None] * 512 + d0[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q0, tl.trans(k0))
            k1 = tl.load(
                k_ptr + base + n_offs[:, None] * 512 + d1[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q1, tl.trans(k1), qk) * qk_scale
            qk = tl.where(n_mask[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            p_cast = p.to(q0.dtype)
            v0 = tl.load(
                v_ptr + base + n_offs[:, None] * 512 + d0[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            acc0 = tl.dot(p_cast, v0, acc0)
            v1 = tl.load(
                v_ptr + base + n_offs[:, None] * 512 + d1[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            acc1 = tl.dot(p_cast, v1, acc1)
            m_i = m_ij
        inv_l = 1.0 / l_i[:, None]
        tl.store(
            o_ptr + base + q_offs[:, None] * 512 + d0[None, :],
            (acc0 * inv_l).to(q0.dtype),
            mask=q_mask[:, None],
        )
        tl.store(
            o_ptr + base + q_offs[:, None] * 512 + d1[None, :],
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
        b, c, h, w = x.shape
        hw = h * w
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        x_nhwc = x.permute(0, 2, 3, 1)
        sum_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float32)
        sq_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float32)
        out_nhwc = torch.empty_like(x_nhwc)
        bp = _block_pix_for_channels(c)
        grid = (triton.cdiv(hw, bp), b)
        has_pb = prev_bias is not None
        pb_arg = prev_bias if has_pb else weight
        _gn_nhwc_stats_bias_kernel[grid](
            x_nhwc,
            pb_arg,
            sum_buf,
            sq_buf,
            hw,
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
        b, c, h, w = x.shape
        hw = h * w
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        x_nhwc = x.permute(0, 2, 3, 1)
        out_nhwc = torch.empty_like(x_nhwc)
        sum_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float32)
        sq_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float32)
        bp = _block_pix_for_channels(c)
        grid = (triton.cdiv(hw, bp), b)
        _add_bias_and_stats_kernel[grid](
            x_nhwc,
            bias,
            out_nhwc,
            sum_buf,
            sq_buf,
            hw,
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
            torch.empty((x.shape[0], num_groups), device=x.device, dtype=torch.float32),
            torch.empty((x.shape[0], num_groups), device=x.device, dtype=torch.float32),
        )

    @torch.library.custom_op("fp8pipe::res_add_bias_stats", mutates_args=())
    def _res_add_bias_stats_op(
        x: torch.Tensor, res: torch.Tensor, bias: torch.Tensor, num_groups: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        hw = h * w
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        if not res.is_contiguous(memory_format=torch.channels_last):
            res = res.contiguous(memory_format=torch.channels_last)
        x_nhwc = x.permute(0, 2, 3, 1)
        r_nhwc = res.permute(0, 2, 3, 1)
        out_nhwc = torch.empty_like(x_nhwc)
        sum_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float32)
        sq_buf = torch.zeros((b, num_groups), device=x.device, dtype=torch.float32)
        bp = _block_pix_for_channels(c)
        grid = (triton.cdiv(hw, bp), b)
        _res_add_bias_and_stats_kernel[grid](
            x_nhwc,
            r_nhwc,
            bias,
            out_nhwc,
            sum_buf,
            sq_buf,
            hw,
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
            torch.empty((x.shape[0], num_groups), device=x.device, dtype=torch.float32),
            torch.empty((x.shape[0], num_groups), device=x.device, dtype=torch.float32),
        )

    @torch.library.custom_op("fp8pipe::res_add_bias_pad0101", mutates_args=())
    def _res_add_bias_pad0101_op(
        x: torch.Tensor, res: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        if not res.is_contiguous(memory_format=torch.channels_last):
            res = res.contiguous(memory_format=torch.channels_last)
        x_nhwc = x.permute(0, 2, 3, 1)
        r_nhwc = res.permute(0, 2, 3, 1)
        out_nhwc = torch.empty((b, h + 1, w + 1, c), device=x.device, dtype=x.dtype)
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
        b, c, h, w = x.shape
        hw = h * w
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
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

    @torch.library.custom_op("fp8pipe::flash_attn_d512", mutates_args=())
    def _flash_attn_d512_op(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        b, h, n, d = q.shape
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()
        o = torch.empty_like(qc)
        grid = (triton.cdiv(n, 32), b * h)
        _flash_attn_d512_split_kernel[grid](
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
    if _HAS_TRITON and x_u8.is_cuda and vae_channels_last and x_u8.is_contiguous():
        b, h, w, _ = x_u8.shape
        hw = h * w
        vae_nhwc = torch.empty((b, h, w, 3), device=x_u8.device, dtype=torch.bfloat16)
        if encode_dino:
            dino_nchw = torch.empty((b, 3, h, w), device=x_u8.device, dtype=torch.bfloat16)
        else:
            dino_nchw = torch.empty(1, device=x_u8.device, dtype=torch.bfloat16)
        grid = (triton.cdiv(hw, 512), b)
        _preprocess_u8_to_vae_dino_kernel[grid](
            x_u8, vae_nhwc, dino_nchw, hw, encode_dino, 512, num_warps=4
        )
        return vae_nhwc.permute(0, 3, 1, 2), (dino_nchw if encode_dino else None)

    x_f32 = x_u8.permute(0, 3, 1, 2).float()
    x_vae = x_f32.mul(1.0 / 127.5).sub_(1.0).to(torch.bfloat16)
    if vae_channels_last:
        if not x_vae.is_contiguous(memory_format=torch.channels_last):
            x_vae = x_vae.to(memory_format=torch.channels_last)
    elif not x_vae.is_contiguous():
        x_vae = x_vae.contiguous()
    x_dino = (
        x_f32.mul(1.0 / 255.0).sub_(dino_mean).div_(dino_std).to(torch.bfloat16)
        if encode_dino
        else None
    )
    return x_vae, x_dino


def can_use_fast_flux2_encoder(vae: Any, device: str, vae_channels_last: bool) -> bool:
    """Return True if `vae` matches the standard BF16 `AutoencoderKLFlux2` encoder layout."""
    if not (_HAS_TRITON and device == "cuda" and vae_channels_last):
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
    if getattr(enc.conv_norm_out, "num_groups", 0) != 32:
        return False
    if getattr(enc.conv_norm_out, "num_channels", 0) not in _SUPPORTED_GN_CHANNELS:
        return False

    for db in enc.down_blocks:
        for r in db.resnets:
            if (
                r.norm1.num_groups != 32
                or r.norm2.num_groups != 32
                or r.norm1.num_channels not in _SUPPORTED_GN_CHANNELS
                or r.norm2.num_channels not in _SUPPORTED_GN_CHANNELS
                or r.conv1.bias is None
                or r.conv2.bias is None
                or float(getattr(r, "output_scale_factor", 1.0)) != 1.0
                or getattr(r, "time_emb_proj", None) is not None
            ):
                return False
        if db.downsamplers is not None:
            for ds in db.downsamplers:
                if not (
                    hasattr(ds, "conv")
                    and getattr(ds, "use_conv", True)
                    and getattr(ds, "norm", None) is None
                    and getattr(ds, "padding", 0) == 0
                ):
                    return False

    mb = enc.mid_block
    if len(mb.resnets) != 2 or len(mb.attentions) != 1 or mb.attentions[0] is None:
        return False
    attn = mb.attentions[0]
    if getattr(attn, "heads", 0) != 1 or getattr(attn, "group_norm", None) is None:
        return False
    if attn.group_norm.num_groups != 32 or attn.group_norm.num_channels != 512:
        return False
    if float(getattr(attn, "rescale_output_factor", 1.0)) != 1.0:
        return False
    return True


class FastFlux2EncoderModule(nn.Module):
    """Fused BF16 FLUX.2 VAE encoder + mean-only `quant_conv` + 128-ch `vae.bn` normalization.

    Reuses the pretrained weights of `vae.encoder` directly (zero weight duplication except the
    tiny `[32, 64, 1, 1]` sliced `quant_conv_mean`) and outputs `[B, 32, H/8, W/8]` float32
    BN-normalized latents ready for FP8 quantization.
    """

    bm: torch.Tensor
    bs: torch.Tensor

    def __init__(self, vae: Any) -> None:
        super().__init__()
        self.enc = vae.encoder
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

    def _run_resnet(
        self,
        r: Any,
        x: torch.Tensor,
        pre_stats: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        emit_next_stats: bool,
        pad_for_downsample: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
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

        if pad_for_downsample:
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
        # Fuse conv_in.bias add + GroupNorm stats for down_blocks[0].resnets[0].norm1.
        h = F.conv2d(
            x,
            self.enc.conv_in.weight,
            None,
            stride=self.enc.conv_in.stride,
            padding=self.enc.conv_in.padding,
        )
        if self.enc.conv_in.bias is not None:
            h, s_buf, sq_buf = torch.ops.fp8pipe.add_bias_stats(h, self.enc.conv_in.bias, 32)
            pre_stats: tuple[torch.Tensor, torch.Tensor] | None = (s_buf, sq_buf)
        else:
            pre_stats = None

        for db in self.enc.down_blocks:
            n_res = len(db.resnets)
            has_single_pad0_ds = (
                db.downsamplers is not None
                and len(db.downsamplers) == 1
                and getattr(db.downsamplers[0], "padding", 0) == 0
            )
            for r_idx, r in enumerate(db.resnets):
                is_last_res = r_idx + 1 == n_res
                if is_last_res and has_single_pad0_ds:
                    h, pre_stats = self._run_resnet(
                        r, h, pre_stats, emit_next_stats=False, pad_for_downsample=True
                    )
                else:
                    has_next_gn = (not is_last_res) or (db.downsamplers is None)
                    h, pre_stats = self._run_resnet(
                        r, h, pre_stats, emit_next_stats=has_next_gn, pad_for_downsample=False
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
        h, pre_stats = self._run_resnet(mb.resnets[0], h, pre_stats, emit_next_stats=True)
        h = self._run_mid_attn(mb.attentions[0], h, pre_stats)
        h, pre_stats = self._run_resnet(mb.resnets[1], h, None, emit_next_stats=True)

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
