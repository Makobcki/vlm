"""Memory-efficient Hybrid Optimizer: BF16 Muon (with Stochastic Rounding) + 8-bit/BF16 AdamW.

Designed to keep peak VRAM <= 7.5 GB on an RTX 5060 Ti 8 GB for U-DiT-0.4B (390.22M):
  - BF16 weights + BF16 grads (~1.56 GB)
  - BF16 Muon momentum buffers (~0.75 GB, NO FP32 master copy when `fp32_master_weights=False`)
  - Honest unbiased 16-bit FP32 -> BF16 stochastic rounding on both momentum and weight updates
  - Newton-Schulz-5 orthogonalization executed in BF16 per logical matrix slice (`w_qkv` -> 3,
    `w_gate_up` -> 2) strictly at optimizer step time
  - `bitsandbytes.optim.AdamW8bit` for the remaining ~16.4M params (with automatic
    `StochasticBF16AdamW` fallback when `bitsandbytes` is not installed)
  - Separate gradient clipping (`clip_grad_norm_(max_norm=1.0)`) for Muon and AdamW groups
"""

from __future__ import annotations

import itertools
import logging
import math
from typing import Any

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU/non-triton fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

# Monotonic per-call seed counter for Triton Philox stochastic rounding (never touches global RNG).
_SR_SEED_COUNTER = itertools.count(1)


def _next_sr_seed() -> int:
    """Return a fresh 31-bit integer seed for Triton Philox stochastic rounding.

    Forces the low two bits to `0b11` so Triton never triggers `seed == 1` or `seed % 16 == 0`
    divisibility specializations on subsequent calls.
    """
    return ((next(_SR_SEED_COUNTER) * 0x9E3779B1) & 0x7FFF_FFFF) | 3


if _HAS_TRITON:

    @triton.jit
    def _sr_bf16_from_f32(x_f32, seed, rng_offs):
        """Unbiased 16-bit FP32 -> BF16 stochastic rounding preserving +/-0, +/-Inf, and NaN."""
        bits = x_f32.to(tl.uint32, bitcast=True)
        r = tl.randint(seed, rng_offs).to(tl.uint32, bitcast=True) & 0xFFFF
        is_nonfin = (bits & 0x7F800000) == 0x7F800000
        rounded_bits = (bits + r) & 0xFFFF0000
        out_bits = tl.where(is_nonfin, bits, rounded_bits)
        return out_bits.to(tl.float32, bitcast=True).to(tl.bfloat16)

    @triton.jit(do_not_specialize=("seed",))
    def _sr_fp32_to_bf16_kernel(
        src_ptr,
        dst_ptr,
        n_elements,
        seed,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(src_ptr + offs, mask=mask)
        out = _sr_bf16_from_f32(x, seed, offs)
        tl.store(dst_ptr + offs, out, mask=mask)

    @triton.jit(do_not_specialize=("seed",))
    def _muon_pre_step_1d_kernel(
        g_ptrs_ptr,
        b_ptrs_ptr,
        u_out_ptr,
        blk_amax_ptr,
        blk_ssq_ptr,
        slice_elems,
        num_slices,
        num_blocks,
        beta,
        one_minus_beta,
        seed,
        NESTEROV: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_blk = tl.program_id(0)
        pid_s = tl.program_id(1)
        p_idx = pid_s // num_slices
        sl_idx = pid_s % num_slices

        g_base = tl.load(g_ptrs_ptr + p_idx).to(tl.pointer_type(tl.bfloat16)) + sl_idx * slice_elems
        b_base = tl.load(b_ptrs_ptr + p_idx).to(tl.pointer_type(tl.bfloat16)) + sl_idx * slice_elems

        offs = pid_blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < slice_elems

        gf = tl.load(g_base + offs, mask=mask, other=0.0).to(tl.float32)
        bf = tl.load(b_base + offs, mask=mask, other=0.0).to(tl.float32)

        bf_new = bf * beta + gf * one_minus_beta
        rng_offs = pid_s * slice_elems + offs
        b_bf16 = _sr_bf16_from_f32(bf_new, seed, rng_offs)
        tl.store(b_base + offs, b_bf16, mask=mask)

        u = (gf * one_minus_beta + bf_new * beta) if NESTEROV else bf_new
        u_masked = tl.where(mask, u, 0.0)
        tl.store(u_out_ptr + pid_s * slice_elems + offs, u, mask=mask)

        abs_u = tl.abs(u_masked)
        b_amax = tl.max(abs_u, axis=0)
        has_nan = tl.sum((u_masked != u_masked).to(tl.int32), axis=0) > 0
        b_amax = tl.where(has_nan, float("nan"), b_amax)
        is_fin_pos = (b_amax > 0.0) & (b_amax < float("inf"))
        safe_s = tl.where(is_fin_pos, b_amax, 1.0)
        u_s = u_masked / safe_s
        b_ssq = tl.sum(u_s * u_s, axis=0)

        stat_idx = pid_s * num_blocks + pid_blk
        tl.store(blk_amax_ptr + stat_idx, b_amax)
        tl.store(blk_ssq_ptr + stat_idx, b_ssq)

    @triton.jit(do_not_specialize=("seed",))
    def _muon_pre_step_trans2d_kernel(
        g_ptrs_ptr,
        b_ptrs_ptr,
        u_out_ptr,
        blk_amax_ptr,
        blk_ssq_ptr,
        R,
        C,
        num_slices,
        tiles_c,
        num_blocks,
        beta,
        one_minus_beta,
        seed,
        NESTEROV: tl.constexpr,
        TILE: tl.constexpr,
    ):
        pid_blk = tl.program_id(0)
        pid_s = tl.program_id(1)
        p_idx = pid_s // num_slices
        sl_idx = pid_s % num_slices
        slice_elems = R * C

        tile_r = pid_blk // tiles_c
        tile_c = pid_blk % tiles_c
        offs_r = tile_r * TILE + tl.arange(0, TILE)
        offs_c = tile_c * TILE + tl.arange(0, TILE)

        g_base = tl.load(g_ptrs_ptr + p_idx).to(tl.pointer_type(tl.bfloat16)) + sl_idx * slice_elems
        b_base = tl.load(b_ptrs_ptr + p_idx).to(tl.pointer_type(tl.bfloat16)) + sl_idx * slice_elems

        in_offs = offs_r[:, None] * C + offs_c[None, :]
        gf = tl.load(g_base + in_offs).to(tl.float32)
        bf = tl.load(b_base + in_offs).to(tl.float32)

        bf_new = bf * beta + gf * one_minus_beta
        rng_offs = pid_s * slice_elems + in_offs
        b_bf16 = _sr_bf16_from_f32(bf_new, seed, rng_offs)
        tl.store(b_base + in_offs, b_bf16)

        u = (gf * one_minus_beta + bf_new * beta) if NESTEROV else bf_new
        u_t = tl.trans(u)
        out_offs = offs_c[:, None] * R + offs_r[None, :]
        tl.store(u_out_ptr + pid_s * slice_elems + out_offs, u_t)

        abs_u = tl.abs(u)
        b_amax = tl.max(abs_u)
        has_nan = tl.sum((u != u).to(tl.int32)) > 0
        b_amax = tl.where(has_nan, float("nan"), b_amax)
        is_fin_pos = (b_amax > 0.0) & (b_amax < float("inf"))
        safe_s = tl.where(is_fin_pos, b_amax, 1.0)
        u_s = u / safe_s
        b_ssq = tl.sum(u_s * u_s)

        stat_idx = pid_s * num_blocks + pid_blk
        tl.store(blk_amax_ptr + stat_idx, b_amax)
        tl.store(blk_ssq_ptr + stat_idx, b_ssq)

    @triton.jit
    def _muon_reduce_ssq_kernel(
        blk_amax_ptr,
        blk_ssq_ptr,
        scale1_ptr,
        scale2_ptr,
        num_blocks,
        REDUCE_BLK: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        base = pid_s * num_blocks

        g_amax = 0.0
        has_nan = 0
        for start in range(0, num_blocks, REDUCE_BLK):
            offs = start + tl.arange(0, REDUCE_BLK)
            mask = offs < num_blocks
            a = tl.load(blk_amax_ptr + base + offs, mask=mask, other=0.0)
            has_nan = has_nan | (tl.sum((a != a).to(tl.int32), axis=0) > 0)
            g_amax = tl.maximum(g_amax, tl.max(a, axis=0))

        g_amax = tl.where(has_nan > 0, float("nan"), g_amax)
        is_fin = (g_amax == g_amax) & (g_amax < float("inf"))
        inv_a = tl.where(is_fin & (g_amax > 0.0), 1.0 / g_amax, 0.0)

        g_ssq = 0.0
        for start in range(0, num_blocks, REDUCE_BLK):
            offs = start + tl.arange(0, REDUCE_BLK)
            mask = offs < num_blocks
            a = tl.load(blk_amax_ptr + base + offs, mask=mask, other=0.0)
            ssq = tl.load(blk_ssq_ptr + base + offs, mask=mask, other=0.0)
            ratio = a * inv_a
            g_ssq += tl.sum(tl.where(mask, ssq * ratio * ratio, 0.0), axis=0)

        sqrt_ssq = tl.sqrt(g_ssq)
        use_scale = is_fin & (g_amax > 1e-6)
        norm_small = g_amax * sqrt_ssq
        s1 = tl.where(use_scale, inv_a, 1.0)
        s2_fin = tl.where(use_scale, 1.0 / sqrt_ssq, 1.0 / tl.maximum(norm_small, 1e-7))
        s2 = tl.where(is_fin, s2_fin, 1.0 / g_amax)

        tl.store(scale1_ptr + pid_s, s1)
        tl.store(scale2_ptr + pid_s, s2)

    @triton.jit
    def _muon_scale_u_to_fp16_kernel(
        u_ptr,
        x_fp16_ptr,
        scale1_ptr,
        scale2_ptr,
        slice_elems,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_blk = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs = pid_blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < slice_elems
        s1 = tl.load(scale1_ptr + pid_s)
        s2 = tl.load(scale2_ptr + pid_s)
        idx = pid_s * slice_elems + offs
        u = tl.load(u_ptr + idx, mask=mask)
        x = ((u * s1) * s2).to(tl.float16)
        tl.store(x_fp16_ptr + idx, x, mask=mask)

    @triton.jit(do_not_specialize=("seed",))
    def _muon_post_step_1d_kernel(
        p_ptrs_ptr,
        orth_ptr,
        slice_elems,
        num_slices,
        decay_mul,
        neg_lr_eff,
        seed,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_blk = tl.program_id(0)
        pid_s = tl.program_id(1)
        p_idx = pid_s // num_slices
        sl_idx = pid_s % num_slices
        p_base = tl.load(p_ptrs_ptr + p_idx).to(tl.pointer_type(tl.bfloat16)) + sl_idx * slice_elems

        offs = pid_blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < slice_elems
        pf = tl.load(p_base + offs, mask=mask).to(tl.float32)
        of = tl.load(orth_ptr + pid_s * slice_elems + offs, mask=mask).to(tl.float32)
        pf_new = pf * decay_mul + neg_lr_eff * of
        rng_offs = pid_s * slice_elems + offs
        p_bf16 = _sr_bf16_from_f32(pf_new, seed, rng_offs)
        tl.store(p_base + offs, p_bf16, mask=mask)

    @triton.jit(do_not_specialize=("seed",))
    def _muon_post_step_trans2d_kernel(
        p_ptrs_ptr,
        orth_ptr,
        R,
        C,
        num_slices,
        tiles_c,
        decay_mul,
        neg_lr_eff,
        seed,
        TILE: tl.constexpr,
    ):
        pid_blk = tl.program_id(0)
        pid_s = tl.program_id(1)
        p_idx = pid_s // num_slices
        sl_idx = pid_s % num_slices
        slice_elems = R * C
        p_base = tl.load(p_ptrs_ptr + p_idx).to(tl.pointer_type(tl.bfloat16)) + sl_idx * slice_elems

        tile_r = pid_blk // tiles_c
        tile_c = pid_blk % tiles_c
        offs_r = tile_r * TILE + tl.arange(0, TILE)
        offs_c = tile_c * TILE + tl.arange(0, TILE)

        orth_offs = offs_c[:, None] * R + offs_r[None, :]
        of_t = tl.load(orth_ptr + pid_s * slice_elems + orth_offs).to(tl.float32)
        of = tl.trans(of_t)

        p_offs = offs_r[:, None] * C + offs_c[None, :]
        pf = tl.load(p_base + p_offs).to(tl.float32)
        pf_new = pf * decay_mul + neg_lr_eff * of
        rng_offs = pid_s * slice_elems + p_offs
        p_bf16 = _sr_bf16_from_f32(pf_new, seed, rng_offs)
        tl.store(p_base + p_offs, p_bf16)

    @triton.jit
    def _bmm_sym_xxt_fp32acc_kernel(
        a_ptr,
        c_ptr,
        M,
        K,
        stride_ab,
        stride_am,
        stride_ak,
        stride_cb,
        stride_cm,
        stride_cn,
        GRID_M: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        ACC16: tl.constexpr = False,
    ):
        # Launch only exact upper-triangular blocks: pid_tri in [0, GRID_M * (GRID_M + 1) // 2).
        pid_tri = tl.program_id(0)
        pid_b = tl.program_id(1)
        total_tri = GRID_M * (GRID_M + 1) // 2
        rev = total_tri - 1 - pid_tri
        k_i = ((tl.sqrt((8 * rev + 1).to(tl.float32)) - 1.0) * 0.5).to(tl.int32)
        k_i = tl.where((k_i + 1) * (k_i + 2) // 2 <= rev, k_i + 1, k_i)
        k_i = tl.where(k_i * (k_i + 1) // 2 > rev, k_i - 1, k_i)
        pid_m = GRID_M - 1 - k_i
        row_start = pid_m * GRID_M - pid_m * (pid_m - 1) // 2
        pid_n = pid_m + (pid_tri - row_start)

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BM + tl.arange(0, BM)
        offs_k = tl.arange(0, BK)
        a_ptrs = (
            a_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        )
        b_ptrs = (
            a_ptr + pid_b * stride_ab + offs_n[None, :] * stride_am + offs_k[:, None] * stride_ak
        )
        acc = tl.zeros((BM, BM), dtype=tl.float16 if ACC16 else tl.float32)
        for _k in range(0, K, BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, out_dtype=tl.float16 if ACC16 else tl.float32)
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_ak
        out = acc if ACC16 else acc.to(tl.float16)
        c_ptrs = (
            c_ptr + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        )
        tl.store(c_ptrs, out)
        if pid_m != pid_n:
            ct_ptrs = (
                c_ptr
                + pid_b * stride_cb
                + offs_n[:, None] * stride_cm
                + offs_m[None, :] * stride_cn
            )
            tl.store(ct_ptrs, tl.trans(out))

    @triton.jit
    def _bmm_sym_gram_poly_fp32acc_kernel(
        g_ptr,
        b_ptr,
        M,
        stride_gb,
        stride_gm,
        stride_gn,
        stride_bb,
        stride_bm,
        stride_bn,
        b_coeff,
        c_coeff,
        GRID_M: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        ACC16: tl.constexpr = False,
    ):
        pid_tri = tl.program_id(0)
        pid_b = tl.program_id(1)
        total_tri = GRID_M * (GRID_M + 1) // 2
        rev = total_tri - 1 - pid_tri
        k_i = ((tl.sqrt((8 * rev + 1).to(tl.float32)) - 1.0) * 0.5).to(tl.int32)
        k_i = tl.where((k_i + 1) * (k_i + 2) // 2 <= rev, k_i + 1, k_i)
        k_i = tl.where(k_i * (k_i + 1) // 2 > rev, k_i - 1, k_i)
        pid_m = GRID_M - 1 - k_i
        row_start = pid_m * GRID_M - pid_m * (pid_m - 1) // 2
        pid_n = pid_m + (pid_tri - row_start)

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BM + tl.arange(0, BM)
        offs_k = tl.arange(0, BK)
        a_ptrs = (
            g_ptr + pid_b * stride_gb + offs_m[:, None] * stride_gm + offs_k[None, :] * stride_gn
        )
        b_ptrs = (
            g_ptr + pid_b * stride_gb + offs_k[:, None] * stride_gm + offs_n[None, :] * stride_gn
        )
        acc = tl.zeros((BM, BM), dtype=tl.float16 if ACC16 else tl.float32)
        for _k in range(0, M, BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, out_dtype=tl.float16 if ACC16 else tl.float32)
            a_ptrs += BK * stride_gn
            b_ptrs += BK * stride_gm
        g_tile = tl.load(
            g_ptr + pid_b * stride_gb + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn
        )
        res = (b_coeff * g_tile.to(tl.float32) + c_coeff * acc.to(tl.float32)).to(tl.float16)
        tl.store(
            b_ptr + pid_b * stride_bb + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
            res,
        )
        if pid_m != pid_n:
            tl.store(
                b_ptr
                + pid_b * stride_bb
                + offs_n[:, None] * stride_bm
                + offs_m[None, :] * stride_bn,
                tl.trans(res),
            )

    @triton.jit
    def _bmm_add_fp32acc_kernel(
        a_ptr,
        b_ptr,
        x_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_ab,
        stride_am,
        stride_ak,
        stride_bb,
        stride_bk,
        stride_bn,
        stride_xb,
        stride_xm,
        stride_xn,
        stride_cb,
        stride_cm,
        stride_cn,
        a_coeff,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
        ACC16: tl.constexpr = False,
    ):
        pid = tl.program_id(0)
        pid_b = tl.program_id(1)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        a_ptrs = (
            a_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        )
        b_ptrs = (
            b_ptr + pid_b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        )
        acc = tl.zeros((BM, BN), dtype=tl.float16 if ACC16 else tl.float32)
        for _k in range(0, K, BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, out_dtype=tl.float16 if ACC16 else tl.float32)
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk
        x_tile = tl.load(
            x_ptr + pid_b * stride_xb + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn
        )
        res = (a_coeff * x_tile.to(tl.float32) + acc.to(tl.float32)).to(tl.float16)
        tl.store(
            c_ptr + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            res,
        )


def _newton_schulz_5_fp16_triton(
    x_fp16: torch.Tensor,
    ns_steps: int = 5,
    *,
    gram_buf: torch.Tensor | None = None,
    b_mat_buf: torch.Tensor | None = None,
    buf_a: torch.Tensor | None = None,
    buf_b: torch.Tensor | None = None,
    inplace_x: bool = False,
) -> torch.Tensor:
    """Run Newton-Schulz-5 on normalized `[S, M, K]` FP16 tensor (hybrid FP32-iter0 / FP16-acc).

    Requires `M <= K` and both `M, K` divisible by 64. Iteration 0 runs with FP32 Tensor Core
    accumulation to prevent subnormal underflow on spiked spectra; iterations 1..4 (once singular
    values are compressed toward O(1)) switch to native FP16 accumulation (~1.6-2x faster on
    Blackwell sm_120 while preserving >=0.9999 cosine on random/huge and >=0.99 on 1000:1 spiked).
    """
    a_c, b_c, c_c = 3.4445, -4.7750, 2.0315
    s, m, k = int(x_fp16.shape[0]), int(x_fp16.shape[1]), int(x_fp16.shape[2])

    cur = x_fp16.contiguous()
    if ns_steps <= 0:
        return cur

    # Iteration 0 (FP32-acc): BM=64, BK=32 sym; BM=128, BN=128, BK=32 add when aligned.
    # Iterations 1..4 (FP16-acc): BM=128, BK=32 sym when M%128==0; BM=128, BN=128, BK=32 add.
    sym0_bm, sym0_bk, sym0_nw, sym0_ns = 64, 32, 4, 4
    sym1_bm, sym1_bk, sym1_nw, sym1_ns = (128, 32, 4, 4) if (m % 128) == 0 else (64, 32, 4, 4)
    if (m % 128) == 0 and (k % 128) == 0:
        add_bm, add_bn, add_bk, add_nw, add_ns = 128, 128, 32, 4, 4
    else:
        add_bm, add_bn, add_bk, add_nw, add_ns = 64, 64, 64, 4, 3

    gram = (
        gram_buf[: s * m * m].view(s, m, m)
        if gram_buf is not None
        else torch.empty((s, m, m), device=cur.device, dtype=torch.float16)
    )
    b_mat = (
        b_mat_buf[: s * m * m].view(s, m, m)
        if b_mat_buf is not None
        else torch.empty((s, m, m), device=cur.device, dtype=torch.float16)
    )
    work_a = (
        buf_a[: s * m * k].view(s, m, k)
        if buf_a is not None
        else torch.empty((s, m, k), device=cur.device, dtype=torch.float16)
    )
    if ns_steps <= 1:
        work_b = work_a
    elif buf_b is not None:
        work_b = buf_b[: s * m * k].view(s, m, k)
    elif inplace_x:
        work_b = cur
    else:
        work_b = torch.empty((s, m, k), device=cur.device, dtype=torch.float16)

    sym0_gm = m // sym0_bm
    grid_tri0 = (sym0_gm * (sym0_gm + 1) // 2, s)
    sym1_gm = m // sym1_bm
    grid_tri1 = (sym1_gm * (sym1_gm + 1) // 2, s)
    grid_add = ((m // add_bm) * (k // add_bn), s)
    for step_i in range(ns_steps):
        dst = work_a if (step_i & 1) == 0 else work_b
        use_acc16 = step_i >= 1
        sym_gm = sym1_gm if use_acc16 else sym0_gm
        grid_tri = grid_tri1 if use_acc16 else grid_tri0
        sym_bm = sym1_bm if use_acc16 else sym0_bm
        sym_bk = sym1_bk if use_acc16 else sym0_bk
        sym_nw = sym1_nw if use_acc16 else sym0_nw
        sym_ns = sym1_ns if use_acc16 else sym0_ns

        _bmm_sym_xxt_fp32acc_kernel[grid_tri](
            cur,
            gram,
            m,
            k,
            cur.stride(0),
            cur.stride(1),
            cur.stride(2),
            gram.stride(0),
            gram.stride(1),
            gram.stride(2),
            GRID_M=sym_gm,
            BM=sym_bm,
            BK=sym_bk,
            ACC16=use_acc16,
            num_warps=sym_nw,
            num_stages=sym_ns,
        )
        _bmm_sym_gram_poly_fp32acc_kernel[grid_tri](
            gram,
            b_mat,
            m,
            gram.stride(0),
            gram.stride(1),
            gram.stride(2),
            b_mat.stride(0),
            b_mat.stride(1),
            b_mat.stride(2),
            b_c,
            c_c,
            GRID_M=sym_gm,
            BM=sym_bm,
            BK=sym_bk,
            ACC16=use_acc16,
            num_warps=sym_nw,
            num_stages=sym_ns,
        )
        _bmm_add_fp32acc_kernel[grid_add](
            b_mat,
            cur,
            cur,
            dst,
            m,
            k,
            m,
            b_mat.stride(0),
            b_mat.stride(1),
            b_mat.stride(2),
            cur.stride(0),
            cur.stride(1),
            cur.stride(2),
            cur.stride(0),
            cur.stride(1),
            cur.stride(2),
            dst.stride(0),
            dst.stride(1),
            dst.stride(2),
            a_c,
            BM=add_bm,
            BN=add_bn,
            BK=add_bk,
            GROUP_M=4,
            ACC16=use_acc16,
            num_warps=add_nw,
            num_stages=add_ns,
        )
        cur = dst
    return cur


# Backward-compatible alias for any callers importing the previous internal helper name.
_newton_schulz_5_fp16acc_triton = _newton_schulz_5_fp16_triton


def _muon_pre_step_eager(
    g_stack: torch.Tensor,
    buf_stack: torch.Tensor,
    beta: float,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    gf = g_stack.float()
    bf = buf_stack.float()
    bf_new = bf * beta + gf * (1.0 - beta)
    bits = bf_new.view(torch.int32)
    rand_u16 = torch.randint(0, 65536, size=bits.shape, device=bits.device, dtype=torch.int32)
    rounded = ((bits + rand_u16) & (-65536)).view(torch.float32)
    buf_out = torch.where(torch.isfinite(bf_new), rounded, bf_new).to(torch.bfloat16)
    u = (gf * (1.0 - beta) + bf_new * beta) if nesterov else bf_new
    return buf_out, u


def _muon_post_step_eager(
    p_stack: torch.Tensor,
    orth_stack: torch.Tensor,
    lr: float,
    wd: float,
) -> torch.Tensor:
    pf = p_stack.float()
    if wd != 0.0:
        pf = pf * (1.0 - lr * wd)
    pf = pf - lr * orth_stack.float()
    bits = pf.view(torch.int32)
    rand_u16 = torch.randint(0, 65536, size=bits.shape, device=bits.device, dtype=torch.int32)
    rounded = ((bits + rand_u16) & (-65536)).view(torch.float32)
    return torch.where(torch.isfinite(pf), rounded, pf).to(torch.bfloat16)


def _safe_frobenius_normalize_3d(xf: torch.Tensor) -> torch.Tensor:
    """Normalize `[S, M, K]` FP32 matrices by Frobenius norm without FP32 squaring overflow."""
    amax = xf.abs().amax(dim=(1, 2), keepdim=True)
    use_scale = torch.isfinite(amax) & (amax > 1e-6)
    safe_scale = torch.where(use_scale, amax, torch.ones_like(amax))
    scaled = xf / safe_scale
    scaled_norm = torch.linalg.vector_norm(scaled, dim=(1, 2), keepdim=True)
    # Since ||X||_F >= max(|X_ij|), `amax > 1e-6` implies `||X||_F > 1e-6 > 1e-7`,
    # so `clamp_min(1e-7)` is only needed on the unscaled small-norm branch.
    denom = torch.where(use_scale, scaled_norm, scaled_norm.clamp_min(1e-7))
    return scaled / denom


def _muon_norm_fp16_eager(x_in: torch.Tensor) -> torch.Tensor:
    return _safe_frobenius_normalize_3d(x_in.float()).to(torch.float16)


_COMPILED_MUON_OPS: dict[str, Any] = {}


def _get_compiled_muon_ops() -> tuple[Any, Any, Any]:
    if not _COMPILED_MUON_OPS:
        _COMPILED_MUON_OPS["pre"] = torch.compile(_muon_pre_step_eager, dynamic=True)
        _COMPILED_MUON_OPS["post"] = torch.compile(_muon_post_step_eager, dynamic=True)
        _COMPILED_MUON_OPS["norm"] = torch.compile(_muon_norm_fp16_eager, dynamic=True)
    return _COMPILED_MUON_OPS["pre"], _COMPILED_MUON_OPS["post"], _COMPILED_MUON_OPS["norm"]


def stochastic_round_fp32_to_bf16(
    x: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Round an FP32 tensor to BF16 using unbiased 16-bit bitwise stochastic rounding.

    Adds uniform random integers in `[0, 2^16)` to the lower 16 mantissa bits of the IEEE-754
    float32 representation before truncation to BF16, preserving non-finite values unchanged.
    """
    xf = x.float().contiguous()
    if xf.is_cuda and _HAS_TRITON and generator is None:
        n = int(xf.numel())
        out = torch.empty(xf.shape, device=xf.device, dtype=torch.bfloat16)
        if n > 0:
            _sr_fp32_to_bf16_kernel[(triton.cdiv(n, 1024),)](
                xf, out, n, _next_sr_seed(), BLOCK_SIZE=1024, num_warps=4
            )
        return out

    bits = xf.view(torch.int32)
    rand_u16 = torch.randint(
        0, 65536, size=bits.shape, device=bits.device, dtype=torch.int32, generator=generator
    )
    rounded_bits = (bits + rand_u16) & (-65536)
    rounded_f32 = rounded_bits.view(torch.float32)
    safe_f32 = torch.where(torch.isfinite(xf), rounded_f32, xf)
    return safe_f32.to(torch.bfloat16)


def _bump_tensor_versions(tensors: list[torch.Tensor]) -> None:
    """Increment PyTorch autograd `_version` after raw `data_ptr()` Triton in-place mutations."""
    if not tensors:
        return
    bump_fn = getattr(torch._C._autograd, "_unsafe_set_version_counter", None)
    if bump_fn is None:
        return
    next_vers = tuple(int(t._version) + 1 for t in tensors)
    bump_fn(tuple(tensors), next_vers)


def copy_stochastic_bf16_(
    dst: torch.Tensor, src_fp32: torch.Tensor, generator: torch.Generator | None = None
) -> None:
    """Update a BF16 tensor in-place from FP32 using stochastic rounding (no-op if FP32 dst)."""
    if dst.dtype == torch.bfloat16:
        if (
            dst.is_cuda
            and src_fp32.is_cuda
            and dst.device == src_fp32.device
            and dst.is_contiguous()
            and _HAS_TRITON
            and generator is None
        ):
            xf = src_fp32.float().contiguous()
            n = int(dst.numel())
            if n > 0:
                _sr_fp32_to_bf16_kernel[(triton.cdiv(n, 1024),)](
                    xf, dst, n, _next_sr_seed(), BLOCK_SIZE=1024, num_warps=4
                )
            _bump_tensor_versions([dst])
            return
        dst.copy_(stochastic_round_fp32_to_bf16(src_fp32, generator=generator))
    else:
        dst.copy_(src_fp32.to(dst.dtype))


_MUON_MAX_CHUNK_ELEMS = 50_331_648  # ~192 MiB FP32 transient workspace per batched chunk


def _newton_schulz_5_bf16_batched(grad_3d: torch.Tensor, ns_steps: int = 5) -> torch.Tensor:
    """Compute approximate orthogonal factors for a batch `[S, rows, cols]` via NS-5.

    On CUDA when the reduced `(r_ns, c_ns)` dimensions are divisible by 64 and Triton is available,
    uses symmetric FP16-storage / FP32-accumulate Triton kernels.
    """
    rows, cols = int(grad_3d.shape[1]), int(grad_3d.shape[2])
    transposed = rows > cols
    r_ns, c_ns = (cols, rows) if transposed else (rows, cols)
    aspect_scale = math.sqrt(max(1.0, float(rows) / float(cols)))

    if grad_3d.is_cuda and _HAS_TRITON and (r_ns % 64) == 0 and (c_ns % 64) == 0:
        # Materialize contiguous FP32 before compiled normalization so transposed vs non-transposed
        # buckets share a single Inductor graph without stride-mismatch recompilation storms.
        x_in = (grad_3d.transpose(1, 2) if transposed else grad_3d).float().contiguous()
        _, _, norm_fn = _get_compiled_muon_ops()
        x_fp16 = norm_fn(x_in)
        out_fp16 = _newton_schulz_5_fp16_triton(x_fp16, ns_steps=ns_steps)
        if transposed:
            out_fp16 = out_fp16.transpose(1, 2).contiguous()
        return out_fp16 * aspect_scale

    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad_3d.float()
    if transposed:
        x = x.transpose(1, 2).contiguous()

    x = _safe_frobenius_normalize_3d(x).to(torch.bfloat16)

    for _ in range(ns_steps):
        gram = torch.bmm(x, x.transpose(1, 2))
        gram2 = torch.bmm(gram, gram)
        b_mat = b * gram + c * gram2
        x = a * x + torch.bmm(b_mat, x)

    if transposed:
        x = x.transpose(1, 2).contiguous()
    return x * aspect_scale


def newton_schulz_5_bf16(grad_2d: torch.Tensor, ns_steps: int = 5) -> torch.Tensor:
    """Compute approximate orthogonal factor via 5 BF16 Newton-Schulz iterations.

    Matches the coefficients `(3.4445, -4.7750, 2.0315)` and aspect ratio scaling
    `sqrt(max(1.0, rows / cols))` used in `src/kernels/optim_losses.cu`.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    rows, cols = int(grad_2d.shape[0]), int(grad_2d.shape[1])
    xf = grad_2d.float()
    transposed = rows > cols
    if transposed:
        xf = xf.t().contiguous()

    x = _safe_frobenius_normalize_3d(xf.unsqueeze(0)).squeeze(0).to(torch.bfloat16)

    for _ in range(ns_steps):
        gram = torch.matmul(x, x.t())  # [r_ns, r_ns] where r_ns <= c_ns
        gram2 = torch.matmul(gram, gram)
        b_mat = b * gram + c * gram2
        x = a * x + torch.matmul(b_mat, x)

    if transposed:
        x = x.t().contiguous()
    aspect_scale = math.sqrt(max(1.0, float(rows) / float(cols)))
    return x * aspect_scale


def _load_state_dict_preserving_dtype(
    opt: torch.optim.Optimizer, state_dict: dict[str, Any]
) -> None:
    """Load optimizer state while preserving saved state tensor dtypes (no silent BF16 downcast)."""
    preserve_ctx = getattr(torch.optim, "preserve_state_dtype_on_load", None)
    if preserve_ctx is not None:
        with preserve_ctx(True):
            torch.optim.Optimizer.load_state_dict(opt, state_dict)
    else:
        torch.optim.Optimizer.load_state_dict(opt, state_dict)


class BF16Muon(torch.optim.Optimizer):
    """Muon optimizer supporting 8GB BF16+SR mode and Colab FP32-master mode."""

    def __init__(
        self,
        params: list[dict[str, Any]],
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        nesterov: bool = True,
        fp32_master_weights: bool = False,
    ) -> None:
        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
            "ns_steps": int(ns_steps),
            "nesterov": bool(nesterov),
            "muon_num_slices": 1,
        }
        super().__init__(params, defaults)
        self.fp32_master_weights = bool(fp32_master_weights)
        for group in self.param_groups:
            group.setdefault("initial_lr", float(group["lr"]))

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore Muon state while preserving FP32 master weights and momentum dtypes."""
        _load_state_dict_preserving_dtype(self, state_dict)
        for p, st in self.state.items():
            if not isinstance(st, dict) or not st:
                continue
            if self.fp32_master_weights:
                if "momentum_buffer" in st and isinstance(st["momentum_buffer"], torch.Tensor):
                    st["momentum_buffer"] = st["momentum_buffer"].to(
                        device=p.device, dtype=torch.float32
                    )
                if "master_param" in st and isinstance(st["master_param"], torch.Tensor):
                    st["master_param"] = st["master_param"].to(device=p.device, dtype=torch.float32)
                elif "momentum_buffer" in st:
                    st["master_param"] = p.detach().float().clone()
            else:
                st.pop("master_param", None)
                mom_dtype = torch.bfloat16 if p.dtype == torch.bfloat16 else torch.float32
                if "momentum_buffer" in st and isinstance(st["momentum_buffer"], torch.Tensor):
                    st["momentum_buffer"] = st["momentum_buffer"].to(
                        device=p.device, dtype=mom_dtype
                    )

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:  # noqa: D102
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        buckets: dict[
            tuple[float, float, float, int, bool, int, int, int, torch.device, torch.dtype],
            list[tuple[torch.Tensor, dict[str, Any]]],
        ] = {}

        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["momentum"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            nesterov = bool(group["nesterov"])
            num_slices = max(1, int(group.get("muon_num_slices", 1)))

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(f"BF16Muon expects 2D matrices, got shape {tuple(p.shape)}")
                rows, cols = int(p.shape[0]), int(p.shape[1])
                if rows % num_slices != 0:
                    raise ValueError(
                        f"Muon rows {rows} not divisible by muon_num_slices={num_slices}"
                    )

                state = self.state[p]
                if not state:
                    if self.fp32_master_weights:
                        state["momentum_buffer"] = torch.zeros(
                            p.shape, device=p.device, dtype=torch.float32
                        )
                        state["master_param"] = p.detach().float().clone()
                    else:
                        mom_dtype = torch.bfloat16 if p.dtype == torch.bfloat16 else torch.float32
                        state["momentum_buffer"] = torch.zeros(
                            p.shape, device=p.device, dtype=mom_dtype
                        )

                key = (lr, beta, wd, ns_steps, nesterov, rows, cols, num_slices, p.device, p.dtype)
                buckets.setdefault(key, []).append((p, state))

        # Pre-plan all chunks so eligible CUDA BF16+SR chunks share a single transient workspace
        # (freed before returning -> 0 persistent VRAM) and a single tiny H2D pointer table.
        fused_chunks: list[tuple[Any, ...]] = []
        fallback_chunks: list[tuple[Any, ...]] = []

        for (
            lr,
            beta,
            wd,
            ns_steps,
            nesterov,
            rows,
            cols,
            num_slices,
            _dev,
            p_dtype,
        ), items in buckets.items():
            elem_per_param = max(1, rows * cols)
            chunk_size = max(1, _MUON_MAX_CHUNK_ELEMS // elem_per_param)
            slice_rows = rows // num_slices
            transposed = slice_rows > cols
            r_ns, c_ns = (cols, slice_rows) if transposed else (slice_rows, cols)

            for start in range(0, len(items), chunk_size):
                chunk = items[start : start + chunk_size]
                params = [p for p, _ in chunk]
                bufs = [st["momentum_buffer"] for _, st in chunk]

                can_fused_triton = (
                    not self.fp32_master_weights
                    and p_dtype == torch.bfloat16
                    and _dev.type == "cuda"
                    and _HAS_TRITON
                    and (r_ns % 64) == 0
                    and (c_ns % 64) == 0
                    and all(
                        p.is_contiguous()
                        and p.grad is not None
                        and p.grad.is_contiguous()
                        and p.grad.dtype == torch.bfloat16
                        and b.is_contiguous()
                        and b.dtype == torch.bfloat16
                        for p, b in zip(params, bufs, strict=True)
                    )
                )
                entry = (
                    lr,
                    beta,
                    wd,
                    ns_steps,
                    nesterov,
                    rows,
                    cols,
                    num_slices,
                    slice_rows,
                    transposed,
                    r_ns,
                    c_ns,
                    _dev,
                    p_dtype,
                    chunk,
                    params,
                    bufs,
                )
                if can_fused_triton:
                    fused_chunks.append(entry)
                else:
                    fallback_chunks.append(entry)

        if fused_chunks:
            # Group fused chunks by CUDA device so multi-GPU (if ever used) stays isolated.
            dev_groups: dict[torch.device, list[tuple[Any, ...]]] = {}
            for entry in fused_chunks:
                dev_groups.setdefault(entry[12], []).append(entry)

            for dev, entries in dev_groups.items():
                max_elems = 0
                max_s_mm = 0
                max_s = 0
                max_stat_elems = 0
                ptr_list: list[int] = []
                ptr_slices: list[tuple[int, int]] = []

                for entry in entries:
                    (
                        _lr,
                        _beta,
                        _wd,
                        _ns_steps,
                        _nesterov,
                        rows,
                        cols,
                        num_slices,
                        slice_rows,
                        transposed,
                        r_ns,
                        c_ns,
                        _dev,
                        _p_dtype,
                        _chunk,
                        params,
                        bufs,
                    ) = entry
                    k = len(params)
                    s_cnt = k * num_slices
                    slice_elems = slice_rows * cols
                    total_elems = s_cnt * slice_elems
                    n_blk = (
                        (slice_rows // 32) * (cols // 32)
                        if transposed
                        else triton.cdiv(slice_elems, 1024)
                    )
                    max_elems = max(max_elems, total_elems)
                    max_s_mm = max(max_s_mm, s_cnt * r_ns * r_ns)
                    max_s = max(max_s, s_cnt)
                    max_stat_elems = max(max_stat_elems, s_cnt * n_blk)

                    off = len(ptr_list)
                    ptr_list.extend(p.data_ptr() for p in params)
                    ptr_list.extend(p.grad.data_ptr() for p in params)
                    ptr_list.extend(b.data_ptr() for b in bufs)
                    ptr_slices.append((off, k))

                # One tiny H2D transfer for all parameter/grad/buffer pointers in this step.
                all_ptrs = torch.tensor(ptr_list, dtype=torch.int64, device=dev)

                # Transient workspaces reused across chunks and freed on exit (0 persistent VRAM).
                u_ws = torch.empty(max_elems, device=dev, dtype=torch.float32)
                x_ws = torch.empty(max_elems, device=dev, dtype=torch.float16)
                buf_a_ws = torch.empty(max_elems, device=dev, dtype=torch.float16)
                gram_ws = torch.empty(max_s_mm, device=dev, dtype=torch.float16)
                b_mat_ws = torch.empty(max_s_mm, device=dev, dtype=torch.float16)
                blk_amax_ws = torch.empty(max_stat_elems, device=dev, dtype=torch.float32)
                blk_ssq_ws = torch.empty(max_stat_elems, device=dev, dtype=torch.float32)
                scale1_ws = torch.empty(max_s, device=dev, dtype=torch.float32)
                scale2_ws = torch.empty(max_s, device=dev, dtype=torch.float32)

                for entry, (off, k) in zip(entries, ptr_slices, strict=True):
                    (
                        lr,
                        beta,
                        wd,
                        ns_steps,
                        nesterov,
                        _rows,
                        cols,
                        num_slices,
                        slice_rows,
                        transposed,
                        r_ns,
                        c_ns,
                        _dev,
                        _p_dtype,
                        _chunk,
                        _params,
                        _bufs,
                    ) = entry
                    s_cnt = k * num_slices
                    slice_elems = slice_rows * cols
                    total_elems = s_cnt * slice_elems
                    p_ptrs = all_ptrs[off : off + k]
                    g_ptrs = all_ptrs[off + k : off + 2 * k]
                    b_ptrs = all_ptrs[off + 2 * k : off + 3 * k]

                    u_view = u_ws[:total_elems]
                    x_view = x_ws[:total_elems].view(s_cnt, r_ns, c_ns)

                    if transposed:
                        tiles_c = cols // 32
                        n_blk = (slice_rows // 32) * tiles_c
                        _muon_pre_step_trans2d_kernel[(n_blk, s_cnt)](
                            g_ptrs,
                            b_ptrs,
                            u_view,
                            blk_amax_ws,
                            blk_ssq_ws,
                            slice_rows,
                            cols,
                            num_slices,
                            tiles_c,
                            n_blk,
                            beta,
                            1.0 - beta,
                            _next_sr_seed(),
                            NESTEROV=nesterov,
                            TILE=32,
                            num_warps=4,
                        )
                    else:
                        n_blk = triton.cdiv(slice_elems, 1024)
                        _muon_pre_step_1d_kernel[(n_blk, s_cnt)](
                            g_ptrs,
                            b_ptrs,
                            u_view,
                            blk_amax_ws,
                            blk_ssq_ws,
                            slice_elems,
                            num_slices,
                            n_blk,
                            beta,
                            1.0 - beta,
                            _next_sr_seed(),
                            NESTEROV=nesterov,
                            BLOCK_SIZE=1024,
                            num_warps=4,
                        )

                    _muon_reduce_ssq_kernel[(s_cnt,)](
                        blk_amax_ws,
                        blk_ssq_ws,
                        scale1_ws,
                        scale2_ws,
                        n_blk,
                        REDUCE_BLK=1024,
                        num_warps=4,
                    )
                    _muon_scale_u_to_fp16_kernel[(triton.cdiv(slice_elems, 1024), s_cnt)](
                        u_view,
                        x_view,
                        scale1_ws,
                        scale2_ws,
                        slice_elems,
                        BLOCK_SIZE=1024,
                        num_warps=4,
                    )

                    # Reuse x_view as buf_b in NS-5 (safe since x_view is a transient workspace).
                    orth_fp16 = _newton_schulz_5_fp16_triton(
                        x_view,
                        ns_steps=ns_steps,
                        gram_buf=gram_ws,
                        b_mat_buf=b_mat_ws,
                        buf_a=buf_a_ws,
                        inplace_x=True,
                    )

                    aspect_scale = math.sqrt(max(1.0, float(slice_rows) / float(cols)))
                    decay_mul = (1.0 - lr * wd) if wd != 0.0 else 1.0
                    neg_lr_eff = -lr * aspect_scale

                    if transposed:
                        _muon_post_step_trans2d_kernel[(n_blk, s_cnt)](
                            p_ptrs,
                            orth_fp16,
                            slice_rows,
                            cols,
                            num_slices,
                            cols // 32,
                            decay_mul,
                            neg_lr_eff,
                            _next_sr_seed(),
                            TILE=32,
                            num_warps=4,
                        )
                    else:
                        _muon_post_step_1d_kernel[(triton.cdiv(slice_elems, 1024), s_cnt)](
                            p_ptrs,
                            orth_fp16,
                            slice_elems,
                            num_slices,
                            decay_mul,
                            neg_lr_eff,
                            _next_sr_seed(),
                            BLOCK_SIZE=1024,
                            num_warps=4,
                        )
                    # Bump PyTorch _version after raw data_ptr() in-place Triton updates so
                    # FastFP8Linear version guards and autograd checks never see stale caches.
                    _bump_tensor_versions(_params)
                    _bump_tensor_versions(_bufs)

                del (
                    all_ptrs,
                    u_ws,
                    x_ws,
                    buf_a_ws,
                    gram_ws,
                    b_mat_ws,
                    blk_amax_ws,
                    blk_ssq_ws,
                    scale1_ws,
                    scale2_ws,
                )

        for entry in fallback_chunks:
            (
                lr,
                beta,
                wd,
                ns_steps,
                nesterov,
                rows,
                cols,
                num_slices,
                slice_rows,
                _transposed,
                _r_ns,
                _c_ns,
                _dev,
                p_dtype,
                chunk,
                params,
                bufs,
            ) = entry
            k = len(chunk)

            use_fused_cuda = (
                not self.fp32_master_weights
                and p_dtype == torch.bfloat16
                and _dev.type == "cuda"
                and _HAS_TRITON
            )
            if use_fused_cuda:
                pre_fn, post_fn, _ = _get_compiled_muon_ops()
                g_raw = torch.stack([p.grad.detach() for p in params], dim=0)
                b_raw = torch.stack(bufs, dim=0)
                buf_out, u_stack = pre_fn(g_raw, b_raw, beta, nesterov)
                torch._foreach_copy_(bufs, list(buf_out.unbind(0)))
                del g_raw, b_raw, buf_out
            else:
                g_stack = torch.stack([p.grad.detach().float() for p in params], dim=0)
                buf_stack = torch.stack([b.float() for b in bufs], dim=0)
                buf_stack.mul_(beta).add_(g_stack, alpha=1.0 - beta)

                if not self.fp32_master_weights and p_dtype == torch.bfloat16:
                    buf_out = stochastic_round_fp32_to_bf16(buf_stack)
                    torch._foreach_copy_(bufs, list(buf_out.unbind(0)))
                    del buf_out
                else:
                    torch._foreach_copy_(bufs, list(buf_stack.unbind(0)))

                if nesterov:
                    u_stack = g_stack.mul_(1.0 - beta).add_(buf_stack, alpha=beta)
                else:
                    u_stack = buf_stack
                del g_stack, buf_stack

            u_slices = u_stack.view(k * num_slices, slice_rows, cols)
            orth_raw = _newton_schulz_5_bf16_batched(u_slices, ns_steps=ns_steps)
            del u_stack, u_slices

            if use_fused_cuda:
                orth_view = orth_raw.view(k, rows, cols)
                p_raw = torch.stack([p.detach() for p in params], dim=0)
                p_out = post_fn(p_raw, orth_view, lr, wd)
                torch._foreach_copy_(params, list(p_out.unbind(0)))
                del p_raw, p_out, orth_view, orth_raw
            elif self.fp32_master_weights:
                orth_f32 = orth_raw.float().view(k, rows, cols)
                del orth_raw
                masters = [st["master_param"] for _, st in chunk]
                if wd != 0.0:
                    torch._foreach_mul_(masters, 1.0 - lr * wd)
                torch._foreach_add_(masters, list(orth_f32.unbind(0)), alpha=-lr)
                torch._foreach_copy_(params, masters)
                del orth_f32
            else:
                orth_f32 = orth_raw.float().view(k, rows, cols)
                del orth_raw
                p_stack = torch.stack([p.detach().float() for p in params], dim=0)
                if wd != 0.0:
                    p_stack.mul_(1.0 - lr * wd)
                p_stack.add_(orth_f32, alpha=-lr)
                if p_dtype == torch.bfloat16:
                    p_out = stochastic_round_fp32_to_bf16(p_stack)
                    torch._foreach_copy_(params, list(p_out.unbind(0)))
                    del p_out
                else:
                    torch._foreach_copy_(params, list(p_stack.unbind(0)))
                del p_stack, orth_f32

        return loss


class StochasticBF16AdamW(torch.optim.Optimizer):
    """Fallback AdamW for the ~16.4M non-Muon parameters with BF16 stochastic rounding."""

    def __init__(
        self,
        params: list[dict[str, Any]],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        fp32_master_weights: bool = False,
    ) -> None:
        defaults = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        super().__init__(params, defaults)
        self.fp32_master_weights = bool(fp32_master_weights)
        for group in self.param_groups:
            group.setdefault("initial_lr", float(group["lr"]))

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore AdamW state while keeping FP32 moments and optional FP32 master weights."""
        _load_state_dict_preserving_dtype(self, state_dict)
        for p, st in self.state.items():
            if not isinstance(st, dict) or not st:
                continue
            for key in ("exp_avg", "exp_avg_sq"):
                if key in st and isinstance(st[key], torch.Tensor):
                    st[key] = st[key].to(device=p.device, dtype=torch.float32)
            if self.fp32_master_weights:
                if "master_param" in st and isinstance(st["master_param"], torch.Tensor):
                    st["master_param"] = st["master_param"].to(device=p.device, dtype=torch.float32)
                elif "exp_avg" in st:
                    st["master_param"] = p.detach().float().clone()
            else:
                st.pop("master_param", None)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:  # noqa: D102
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            buckets: dict[
                tuple[int, torch.device, torch.dtype],
                list[tuple[torch.Tensor, dict[str, Any]]],
            ] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                    if self.fp32_master_weights:
                        state["master_param"] = p.detach().float().clone()

                state["step"] += 1
                step_t = int(state["step"])
                buckets.setdefault((step_t, p.device, p.dtype), []).append((p, state))

            for (step_t, _dev, bucket_dtype), items in buckets.items():
                bucket_params = [p for p, _ in items]
                grads_f32 = [p.grad.detach().float() for p in bucket_params]
                exp_avgs = [st["exp_avg"] for _, st in items]
                exp_avg_sqs = [st["exp_avg_sq"] for _, st in items]

                torch._foreach_mul_(exp_avgs, beta1)
                torch._foreach_add_(exp_avgs, grads_f32, alpha=1.0 - beta1)
                torch._foreach_mul_(exp_avg_sqs, beta2)
                torch._foreach_addcmul_(exp_avg_sqs, grads_f32, grads_f32, value=1.0 - beta2)

                bc1 = 1.0 - beta1**step_t
                bc2 = 1.0 - beta2**step_t
                step_size = lr / bc1
                denom = torch._foreach_sqrt(exp_avg_sqs)
                torch._foreach_div_(denom, math.sqrt(bc2))
                torch._foreach_add_(denom, eps)

                if self.fp32_master_weights:
                    masters = [st["master_param"] for _, st in items]
                    if wd != 0.0:
                        torch._foreach_mul_(masters, 1.0 - lr * wd)
                    torch._foreach_addcdiv_(masters, exp_avgs, denom, value=-step_size)
                    torch._foreach_copy_(bucket_params, masters)
                else:
                    p_f32s = [p.detach().float() for p in bucket_params]
                    if wd != 0.0:
                        torch._foreach_mul_(p_f32s, 1.0 - lr * wd)
                    torch._foreach_addcdiv_(p_f32s, exp_avgs, denom, value=-step_size)
                    if bucket_dtype == torch.bfloat16:
                        sizes = [int(t.numel()) for t in p_f32s]
                        flat = torch.cat([t.reshape(-1) for t in p_f32s], dim=0)
                        rounded_flat = stochastic_round_fp32_to_bf16(flat)
                        rounded_views = [
                            chunk.view(p.shape)
                            for chunk, p in zip(
                                rounded_flat.split(sizes), bucket_params, strict=True
                            )
                        ]
                        torch._foreach_copy_(bucket_params, rounded_views)
                    else:
                        torch._foreach_copy_(bucket_params, p_f32s)

        return loss


def _build_adamw_optimizer(
    adamw_groups: list[dict[str, Any]],
    lr: float,
    betas: tuple[float, float],
    weight_decay: float,
    fp32_master_weights: bool,
    use_8bit: bool = True,
) -> tuple[torch.optim.Optimizer, str]:
    """Create `bitsandbytes.optim.AdamW8bit` when available, else `StochasticBF16AdamW`."""
    if use_8bit and not fp32_master_weights:
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]

            class _AsyncAdamW8bit(bnb.optim.AdamW8bit):
                """Non-blocking `AdamW8bit` skipping per-param `cuda.synchronize()` if non-paged.

                `bitsandbytes` `Optimizer8bit.step()` calls `sync_gpu(p)` after every parameter,
                flushing the CUDA pipeline ~340 times per step even for non-paged GPU tensors that
                execute strictly in-order on the default CUDA stream.
                """

                @torch.no_grad()
                def step(self, closure: Any = None) -> Any:
                    if self.is_paged:
                        return super().step(closure=closure)
                    loss = None
                    if closure is not None:
                        with torch.enable_grad():
                            loss = closure()
                    if not self.initialized:
                        self.check_overrides()
                        self.to_gpu()
                        self.initialized = True
                    for gindex, group in enumerate(self.param_groups):
                        for pindex, p in enumerate(group["params"]):
                            if p.grad is None:
                                continue
                            state = self.state[p]
                            if len(state) == 0:
                                self.init_state(group, p, gindex, pindex)
                            self.update_step(group, p, gindex, pindex)
                    return loss

            opt = _AsyncAdamW8bit(
                adamw_groups,
                lr=lr,
                betas=betas,
                eps=1e-8,
                weight_decay=weight_decay,
            )
            for g in opt.param_groups:
                g.setdefault("initial_lr", float(g["lr"]))
            return opt, "AdamW8bit"
        except Exception as exc:
            logger.info(
                "bitsandbytes AdamW8bit unavailable (%s); falling back to StochasticBF16AdamW.",
                exc,
            )

    opt = StochasticBF16AdamW(
        adamw_groups,
        lr=lr,
        betas=betas,
        eps=1e-8,
        weight_decay=weight_decay,
        fp32_master_weights=fp32_master_weights,
    )
    return opt, "StochasticBF16AdamW"


class HybridOptimizer:
    """Coordinates `BF16Muon` + (`AdamW8bit` / `StochasticBF16AdamW`) with separate clipping."""

    def __init__(
        self,
        model: nn.Module,
        *,
        muon_lr: float = 1e-3,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        adamw_lr: float = 1e-4,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        fp32_master_weights: bool = False,
        grad_clip_norm: float = 1.0,
        use_8bit_adamw: bool = True,
    ) -> None:
        muon_groups, adamw_groups = model.get_optimizer_param_groups(weight_decay=weight_decay)  # type: ignore[operator]
        self.muon = BF16Muon(
            muon_groups,
            lr=muon_lr,
            momentum=muon_momentum,
            weight_decay=weight_decay,
            ns_steps=muon_ns_steps,
            fp32_master_weights=fp32_master_weights,
        )
        self.adamw, self.adamw_backend = _build_adamw_optimizer(
            adamw_groups,
            lr=adamw_lr,
            betas=adamw_betas,
            weight_decay=weight_decay,
            fp32_master_weights=fp32_master_weights,
            use_8bit=use_8bit_adamw,
        )
        self.grad_clip_norm = float(grad_clip_norm)
        self.muon_params: list[nn.Parameter] = [
            p for g in self.muon.param_groups for p in g["params"]
        ]
        self.adamw_params: list[nn.Parameter] = [
            p for g in self.adamw.param_groups for p in g["params"]
        ]
        self.base_muon_lr = float(muon_lr)
        self.base_adamw_lr = float(adamw_lr)
        self.fp32_master_weights = bool(fp32_master_weights)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients for both optimizer parameter groups."""
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def set_lr_scale(self, scale: float) -> tuple[float, float]:
        """Apply a WSD scalar multiplier to both Muon and AdamW base learning rates."""
        m_lr = self.base_muon_lr * float(scale)
        a_lr = self.base_adamw_lr * float(scale)
        for g in self.muon.param_groups:
            g["lr"] = m_lr
        for g in self.adamw.param_groups:
            g["lr"] = a_lr
        return m_lr, a_lr

    def clip_grad_norm_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Separately clip Muon and AdamW groups without forcing a CPU-GPU sync."""
        ref_dev = (
            self.muon_params[0].device
            if self.muon_params
            else (self.adamw_params[0].device if self.adamw_params else torch.device("cpu"))
        )
        gn_muon_t = (
            nn.utils.clip_grad_norm_(self.muon_params, max_norm=self.grad_clip_norm)
            .detach()
            .to(device=ref_dev, dtype=torch.float32)
            if self.muon_params
            else torch.zeros((), device=ref_dev, dtype=torch.float32)
        )
        gn_adamw_t = (
            nn.utils.clip_grad_norm_(self.adamw_params, max_norm=self.grad_clip_norm)
            .detach()
            .to(device=ref_dev, dtype=torch.float32)
            if self.adamw_params
            else torch.zeros((), device=ref_dev, dtype=torch.float32)
        )
        return gn_muon_t, gn_adamw_t

    def clip_grad_norm(self) -> tuple[float, float]:
        """Separately clip Muon and AdamW groups and return `(gnorm_muon, gnorm_adamw)` pre-clip."""
        gn_muon_t, gn_adamw_t = self.clip_grad_norm_tensors()
        return float(gn_muon_t.item()), float(gn_adamw_t.item())

    def step(self) -> None:
        """Advance both Muon and AdamW optimizers."""
        self.muon.step()
        self.adamw.step()

    def state_dict(self) -> dict[str, Any]:
        """Serialize both optimizer states for resumable checkpoints."""
        return {
            "muon": self.muon.state_dict(),
            "adamw": self.adamw.state_dict(),
            "adamw_backend": self.adamw_backend,
            "base_muon_lr": self.base_muon_lr,
            "base_adamw_lr": self.base_adamw_lr,
            "fp32_master_weights": self.fp32_master_weights,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore both optimizer states from a resumable checkpoint."""
        self.muon.load_state_dict(state["muon"])
        saved_backend = state.get("adamw_backend")
        if saved_backend is not None and saved_backend != self.adamw_backend:
            logger.warning(
                "Checkpoint AdamW backend %s differs from active %s; resetting AdamW moment state "
                "while keeping Muon state & weights.",
                saved_backend,
                self.adamw_backend,
            )
            self.adamw.state.clear()
        else:
            self.adamw.load_state_dict(state["adamw"])
