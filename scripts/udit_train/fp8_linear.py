"""Triton-quantized Hybrid FP8 (`E4M3FN` fwd, `E5M2` bwd) Linear and Fused MLP ops for Blackwell.

Keeps master parameters in BF16 (preserving `state_dict` keys, optimizer routing metadata, and
exact BF16/FP32 evaluation semantics), while accelerating forward and backward GEMMs via
`torch._scaled_mm` with cached per-step FP8 weights and fused dual (row-major + transposed)
activation (`float8_e4m3fn`) and grad-output (`float8_e5m2`) quantization.

Uses `torch.library.triton_op` + `wrap_triton` so `torch.compile` / Inductor inlines Triton
kernel launches directly with minimal CPU dispatch overhead, and includes fused `ConvNeXt`
(`pw1 -> exact GELU -> pw2`) and `DiT` (`w_gate_up -> SwiGLU -> w_down`) FP8 MLPs.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .native_ops import has_native_torch_ops, is_sm120_mxfp8_available

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU/non-triton fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    triton_op = None  # type: ignore[assignment]
    wrap_triton = None  # type: ignore[assignment]
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

_FP8_E4M3_MAX = 448.0
_FP8_E5M2_MAX = 57344.0
_FP8_MIN_SCALE = 1e-30
FP8_LINEAR_PREFIXES = (
    "dit_blocks.",
    "enc_conv.",
    "dec_conv.",
    "up_conv",
    "skip_conv",
    "text_refiner.",
    "txt_proj",
)
# Cache transposed FP8/MXFP8 weights for all FP8 linears so backward dX never runs runtime
# weight transposes or on-the-fly column-major MXFP8 requantization.
_CACHE_TRANSPOSED_PREFIXES = FP8_LINEAR_PREFIXES


def _select_block_size(n_elements: int) -> int:
    if n_elements > 1024 * 4096:
        return 16384
    if n_elements > 512 * 4096:
        return 8192
    return 4096


if _HAS_TRITON:

    @triton.jit
    def _max_nan_combine(a, b):
        return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)

    @triton.jit
    def _amax_to_scale_inv(amax, fp8_max: tl.constexpr):
        is_nan = amax != amax
        has_nz = amax > 0.0
        raw_scale = tl.maximum(amax / fp8_max, 1e-30, propagate_nan=tl.PropagateNan.ALL)
        scale = tl.where(is_nan, amax, tl.where(has_nz, raw_scale, 1.0))
        inv_scale = tl.where(is_nan, amax, tl.where(has_nz, 1.0 / scale, 0.0))
        return scale, inv_scale

    @triton.jit
    def _scale_to_inv(s):
        is_nan = s != s
        return tl.where(is_nan, s, tl.where(s > 0.0, 1.0 / s, 0.0))

    @triton.jit
    def _amax_stage1_kernel(
        x_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pids = tl.num_programs(0)
        n_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
        if pid >= n_blocks:
            tl.store(out_ptr + pid, 0.0)
            return
        m = 0.0
        blk = pid
        while blk < n_blocks:
            offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.maximum(
                m, tl.reduce(tl.abs(x), 0, _max_nan_combine), propagate_nan=tl.PropagateNan.ALL
            )
            blk += num_pids
        tl.store(out_ptr + pid, m)

    @triton.jit
    def _reduce_amax_ptr(amax_ptr, n_blocks, MAX_BLOCKS: tl.constexpr):
        """Reduce `n_blocks` partial maxes in chunks of `MAX_BLOCKS` (safe for any `n_blocks`)."""
        boffs = tl.arange(0, MAX_BLOCKS)
        amax = tl.reduce(
            tl.load(amax_ptr + boffs, mask=(boffs < n_blocks), other=0.0), 0, _max_nan_combine
        )
        off = MAX_BLOCKS
        while off < n_blocks:
            idx = off + boffs
            chunk_max = tl.reduce(
                tl.load(amax_ptr + idx, mask=(idx < n_blocks), other=0.0), 0, _max_nan_combine
            )
            amax = tl.maximum(amax, chunk_max, propagate_nan=tl.PropagateNan.ALL)
            off += MAX_BLOCKS
        return amax

    @triton.jit
    def _quant_e4m3_row_kernel(
        x_ptr,
        amax_ptr,
        n_blocks,
        out_ptr,
        scale_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
    ):
        amax = _reduce_amax_ptr(amax_ptr, n_blocks, MAX_BLOCKS)
        scale, inv_scale = _amax_to_scale_inv(amax, 448.0)

        pid = tl.program_id(0)
        if pid == 0:
            tl.store(scale_ptr, scale)

        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(x * inv_scale, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL).to(
            tl.float8e4nv
        )
        tl.store(out_ptr + offs, q, mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _quant_fp8_dual_kernel(
        x_ptr,
        amax_ptr,
        n_blocks,
        q_row_ptr,
        q_t_ptr,
        scale_ptr,
        M,
        M_pad,
        K,
        BM: tl.constexpr,
        BN: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        IS_E5M2: tl.constexpr,
    ):
        fp8_max: tl.constexpr = 57344.0 if IS_E5M2 else 448.0
        amax = _reduce_amax_ptr(amax_ptr, n_blocks, MAX_BLOCKS)
        scale, inv_scale = _amax_to_scale_inv(amax, fp8_max)

        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_m == 0 and pid_n == 0:
            tl.store(scale_ptr, scale)

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)

        in_m = rm < M
        in_mpad = rm < M_pad
        in_n = rn < K

        x_ptrs = x_ptr + rm[:, None] * K + rn[None, :]
        load_mask = in_m[:, None] & in_n[None, :]
        x = tl.load(x_ptrs, mask=load_mask, other=0.0).to(tl.float32)
        scaled = tl.clamp(x * inv_scale, -fp8_max, fp8_max, propagate_nan=tl.PropagateNan.ALL)
        q = scaled.to(tl.float8e5) if IS_E5M2 else scaled.to(tl.float8e4nv)

        row_mask = in_mpad[:, None] & in_n[None, :]
        tl.store(
            q_row_ptr + rm[:, None] * K + rn[None, :],
            q,
            mask=row_mask,
            eviction_policy="evict_first",
        )

        # Write transposed [K, M_pad] contiguous tile.
        t_mask = in_n[:, None] & in_mpad[None, :]
        tl.store(
            q_t_ptr + rn[:, None] * M_pad + rm[None, :],
            tl.trans(q),
            mask=t_mask,
            eviction_policy="evict_first",
        )

    @triton.jit
    def _bias_gelu_amax_stage1_kernel(
        x_ptr,
        b_ptr,
        out_ptr,
        M,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pids = tl.num_programs(0)
        gm = tl.cdiv(M, BLOCK_M)
        gk = tl.cdiv(K, BLOCK_K)
        total_tiles = gm * gk
        if pid >= total_tiles:
            tl.store(out_ptr + pid, 0.0)
            return

        # Exact GELU(z) is monotone increasing on [0, +inf), decreasing on (-inf, z*], and
        # increasing on (z*, 0), where z* = -0.7517915241485566 is the unique global minimizer.
        # Accumulating the 3 extrema across grid-stride tiles evaluates erf() only 3x per CTA;
        # a cold fallback reloads to cover the FP32 erff staircase on (-5.6, -4.0].
        z_star = -0.7517915241485566
        z_pos = -float("inf")
        z_left = -float("inf")
        z_right = float("inf")
        has_nan = 0

        tile = pid
        while tile < total_tiles:
            pm = tile // gk
            pk = tile - pm * gk
            rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
            rk = pk * BLOCK_K + tl.arange(0, BLOCK_K)
            in_k = rk < K
            mask = (rm[:, None] < M) & in_k[None, :]
            x = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mask, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + rk, mask=in_k, other=0.0).to(tl.float32)
            z = x + b[None, :]
            has_nan = has_nan | (tl.sum((mask & (z != z)).to(tl.int32)) > 0).to(tl.int32)
            z_pos = tl.maximum(z_pos, tl.max(tl.where(mask & (z > 0.0), z, -float("inf"))))
            z_left = tl.maximum(z_left, tl.max(tl.where(mask & (z <= z_star), z, -float("inf"))))
            z_right = tl.minimum(
                z_right, tl.min(tl.where(mask & (z > z_star) & (z < 0.0), z, float("inf")))
            )
            tile += num_pids

        inv_s2 = 0.7071067811865476
        cdf_pos = 0.5 * (1.0 + tl.extra.cuda.libdevice.erf(z_pos * inv_s2))
        g_pos = tl.where((z_pos > 0.0) & (cdf_pos > 0.0), z_pos * cdf_pos, 0.0)
        cdf_left = 0.5 * (1.0 + tl.extra.cuda.libdevice.erf(z_left * inv_s2))
        g_left = tl.where((z_left <= z_star) & (cdf_left > 0.0), -z_left * cdf_left, 0.0)
        cdf_right = 0.5 * (1.0 + tl.extra.cuda.libdevice.erf(z_right * inv_s2))
        g_right = tl.where(z_right < 0.0, -z_right * cdf_right, 0.0)
        mval = tl.maximum(
            g_pos,
            tl.maximum(g_left, g_right, propagate_nan=tl.PropagateNan.ALL),
            propagate_nan=tl.PropagateNan.ALL,
        )
        if has_nan != 0:
            mval = float("nan")
        elif mval < 2.0e-4:
            mval = 0.0
            tile = pid
            while tile < total_tiles:
                pm = tile // gk
                pk = tile - pm * gk
                rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
                rk = pk * BLOCK_K + tl.arange(0, BLOCK_K)
                in_k = rk < K
                mask = (rm[:, None] < M) & in_k[None, :]
                x = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mask, other=0.0).to(
                    tl.float32
                )
                b = tl.load(b_ptr + rk, mask=in_k, other=0.0).to(tl.float32)
                z = x + b[None, :]
                cdf = 0.5 * (1.0 + tl.extra.cuda.libdevice.erf(z * inv_s2))
                g = tl.where(mask & (cdf > 0.0), tl.abs(z * cdf), 0.0)
                mval = tl.maximum(mval, tl.max(g))
                tile += num_pids
        tl.store(out_ptr + pid, mval)

    @triton.jit
    def _bias_gelu_quant_e4m3_row_kernel(
        x_ptr,
        b_ptr,
        amax_ptr,
        n_blocks,
        q_row_ptr,
        scale_ptr,
        M,
        M_pad,
        K,
        BM: tl.constexpr,
        BN: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
    ):
        amax = _reduce_amax_ptr(amax_ptr, n_blocks, MAX_BLOCKS)
        scale, inv_scale = _amax_to_scale_inv(amax, 448.0)

        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_m == 0 and pid_n == 0:
            tl.store(scale_ptr, scale)

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        in_m = rm < M
        in_mpad = rm < M_pad
        in_n = rn < K
        load_mask = in_m[:, None] & in_n[None, :]

        x = tl.load(x_ptr + rm[:, None] * K + rn[None, :], mask=load_mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + rn, mask=in_n, other=0.0).to(tl.float32)
        z = x + b[None, :]
        cdf = 0.5 * (1.0 + tl.extra.cuda.libdevice.erf(z * 0.7071067811865476))
        g = tl.where(cdf == 0.0, 0.0, z * cdf)
        g = tl.where(load_mask, g, 0.0)
        q = tl.clamp(g * inv_scale, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL).to(
            tl.float8e4nv
        )

        tl.store(
            q_row_ptr + rm[:, None] * K + rn[None, :],
            q,
            mask=(in_mpad[:, None] & in_n[None, :]),
            eviction_policy="evict_first",
        )

    @triton.jit
    def _gelu_bwd_stage_e4m3_db_gt_kernel(
        dg_ptr,
        x_ptr,
        b_ptr,
        g_scale_ptr,
        dz_q_ptr,
        blk_scale_ptr,
        g_t_ptr,
        partial_amax_ptr,
        partial_db_ptr,
        M,
        M_pad,
        K,
        BM_OUTER: tl.constexpr,
        BM_TILE: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Single-pass exact GELU' computing `db`, `amax`, `g_t`, and L2-staged E4M3 `dz`."""
        inv_g_scale = _scale_to_inv(tl.load(g_scale_ptr))
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        n_tiles_n = tl.num_programs(1)
        rn = pid_n * BN + tl.arange(0, BN)
        in_n = rn < K
        b = tl.load(b_ptr + rn, mask=in_n, other=0.0).to(tl.float32)

        db_acc = tl.zeros((BN,), dtype=tl.float32)
        amax_val = 0.0
        m_start = pid_m * BM_OUTER
        n_sub: tl.constexpr = BM_OUTER // BM_TILE
        for si in range(0, n_sub):
            rm = m_start + si * BM_TILE + tl.arange(0, BM_TILE)
            in_m = rm < M
            in_mpad = rm < M_pad
            load_mask = in_m[:, None] & in_n[None, :]
            dg = tl.load(
                dg_ptr + rm[:, None] * K + rn[None, :],
                mask=load_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            x = tl.load(
                x_ptr + rm[:, None] * K + rn[None, :],
                mask=load_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            z = x + b[None, :]
            cdf = 0.5 * (1.0 + tl.extra.cuda.libdevice.erf(z * 0.7071067811865476))
            pdf = 0.3989422804014327 * tl.exp(-0.5 * z * z)
            z_pdf = tl.where(pdf == 0.0, 0.0, z * pdf)
            dz = tl.where(load_mask, dg * (cdf + z_pdf), 0.0)
            db_acc += tl.sum(dz, axis=0)
            tile_max = tl.reduce(tl.abs(dz), None, _max_nan_combine)
            amax_val = tl.maximum(amax_val, tile_max, propagate_nan=tl.PropagateNan.ALL)

            # Stage dz in 1-byte E4M3FN (3 mantissa bits > E5M2's 2) pinned in L2 for Pass 2.
            t_scale, t_inv = _amax_to_scale_inv(tile_max, 448.0)
            dz_q = tl.clamp(dz * t_inv, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL).to(
                tl.float8e4nv
            )
            tl.store(
                dz_q_ptr + rm[:, None] * K + rn[None, :],
                dz_q,
                mask=(in_mpad[:, None] & in_n[None, :]),
                eviction_policy="evict_last",
            )
            tile_m_idx = pid_m * n_sub + si
            tl.store(blk_scale_ptr + tile_m_idx * n_tiles_n + pid_n, t_scale)

            g_raw = tl.where(cdf == 0.0, 0.0, z * cdf)
            g = tl.where(load_mask, g_raw, 0.0)
            gq = tl.clamp(g * inv_g_scale, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL).to(
                tl.float8e4nv
            )
            tl.store(
                g_t_ptr + rn[:, None] * M_pad + rm[None, :],
                tl.trans(gq),
                mask=(in_n[:, None] & in_mpad[None, :]),
                eviction_policy="evict_first",
            )

        tl.store(partial_db_ptr + pid_m * K + rn, db_acc, mask=in_n)
        tl.store(partial_amax_ptr + pid_m * n_tiles_n + pid_n, amax_val)

    @triton.jit
    def _reduce_gelu_db_and_amax_kernel(
        part_db_ptr,
        part_amax_ptr,
        db_ptr,
        scale_ptr,
        inv_scale_ptr,
        gm,
        n_blocks,
        K,
        BLOCK_K: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid == 0:
            amax = _reduce_amax_ptr(part_amax_ptr, n_blocks, MAX_BLOCKS)
            scale, inv_scale = _amax_to_scale_inv(amax, 57344.0)
            tl.store(scale_ptr, scale)
            tl.store(inv_scale_ptr, inv_scale)
        else:
            pk = pid - 1
            rk = pk * BLOCK_K + tl.arange(0, BLOCK_K)
            in_k = rk < K
            acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for mi in range(0, gm):
                acc += tl.load(part_db_ptr + mi * K + rk, mask=in_k, other=0.0)
            tl.store(db_ptr + rk, acc.to(db_ptr.dtype.element_ty), mask=in_k)

    @triton.jit
    def _requant_e5m2_dual_from_e4m3_kernel(
        dz_q_ptr,
        blk_scale_ptr,
        inv_scale_ptr,
        q_row_ptr,
        q_t_ptr,
        M_pad,
        K,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        n_tiles_n = tl.num_programs(1)
        inv_scale = tl.load(inv_scale_ptr)
        t_scale = tl.load(blk_scale_ptr + pid_m * n_tiles_n + pid_n)
        ratio = tl.where((inv_scale == 0.0) & (t_scale == t_scale), 0.0, t_scale * inv_scale)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        in_mpad = rm < M_pad
        in_n = rn < K
        row_mask = in_mpad[:, None] & in_n[None, :]
        t_mask = in_n[:, None] & in_mpad[None, :]
        dz_q = tl.load(
            dz_q_ptr + rm[:, None] * K + rn[None, :],
            mask=row_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        q = tl.clamp(dz_q * ratio, -57344.0, 57344.0, propagate_nan=tl.PropagateNan.ALL).to(
            tl.float8e5
        )
        tl.store(
            q_row_ptr + rm[:, None] * K + rn[None, :],
            q,
            mask=row_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            q_t_ptr + rn[:, None] * M_pad + rm[None, :],
            tl.trans(q),
            mask=t_mask,
            eviction_policy="evict_first",
        )

    @triton.jit
    def _swiglu_amax_stage1_kernel(
        gu_ptr,
        out_ptr,
        M,
        D,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pids = tl.num_programs(0)
        gm = tl.cdiv(M, BLOCK_M)
        gd = tl.cdiv(D, BLOCK_D)
        total_tiles = gm * gd
        if pid >= total_tiles:
            tl.store(out_ptr + pid, 0.0)
            return
        m = 0.0
        stride_m = 2 * D
        tile = pid
        while tile < total_tiles:
            pm = tile // gd
            pd = tile - pm * gd
            rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
            rd = pd * BLOCK_D + tl.arange(0, BLOCK_D)
            mask = (rm[:, None] < M) & (rd[None, :] < D)
            base = gu_ptr + rm[:, None] * stride_m
            gate = tl.load(base + rd[None, :], mask=mask, other=0.0).to(tl.float32)
            up = tl.load(base + D + rd[None, :], mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(gate)
            silu_g = tl.where(sig == 0.0, 0.0, gate * sig)
            s = tl.where(mask, silu_g * up, 0.0)
            m = tl.maximum(
                m, tl.reduce(tl.abs(s), None, _max_nan_combine), propagate_nan=tl.PropagateNan.ALL
            )
            tile += num_pids
        tl.store(out_ptr + pid, m)

    @triton.jit
    def _swiglu_quant_e4m3_row_kernel(
        gu_ptr,
        amax_ptr,
        n_blocks,
        q_row_ptr,
        scale_ptr,
        M,
        M_pad,
        D,
        BM: tl.constexpr,
        BD: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
    ):
        amax = _reduce_amax_ptr(amax_ptr, n_blocks, MAX_BLOCKS)
        scale, inv_scale = _amax_to_scale_inv(amax, 448.0)

        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_m == 0 and pid_d == 0:
            tl.store(scale_ptr, scale)

        rm = pid_m * BM + tl.arange(0, BM)
        rd = pid_d * BD + tl.arange(0, BD)
        in_m = rm < M
        in_mpad = rm < M_pad
        in_d = rd < D
        load_mask = in_m[:, None] & in_d[None, :]

        stride_m = 2 * D
        base = gu_ptr + rm[:, None] * stride_m
        gate = tl.load(base + rd[None, :], mask=load_mask, other=0.0).to(tl.float32)
        up = tl.load(base + D + rd[None, :], mask=load_mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gate)
        silu_g = tl.where(sig == 0.0, 0.0, gate * sig)
        s = tl.where(load_mask, silu_g * up, 0.0)
        q = tl.clamp(s * inv_scale, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL).to(
            tl.float8e4nv
        )

        tl.store(
            q_row_ptr + rm[:, None] * D + rd[None, :],
            q,
            mask=(in_mpad[:, None] & in_d[None, :]),
            eviction_policy="evict_first",
        )

    @triton.jit
    def _swiglu_bwd_amax_stage1_kernel(
        ds_ptr,
        gu_ptr,
        out_ptr,
        M,
        D,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pids = tl.num_programs(0)
        gm = tl.cdiv(M, BLOCK_M)
        gd = tl.cdiv(D, BLOCK_D)
        total_tiles = gm * gd
        if pid >= total_tiles:
            tl.store(out_ptr + pid, 0.0)
            return
        m = 0.0
        stride_gu = 2 * D
        tile = pid
        while tile < total_tiles:
            pm = tile // gd
            pd = tile - pm * gd
            rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
            rd = pd * BLOCK_D + tl.arange(0, BLOCK_D)
            mask = (rm[:, None] < M) & (rd[None, :] < D)
            ds = tl.load(ds_ptr + rm[:, None] * D + rd[None, :], mask=mask, other=0.0).to(
                tl.float32
            )
            base = gu_ptr + rm[:, None] * stride_gu
            gate = tl.load(base + rd[None, :], mask=mask, other=0.0).to(tl.float32)
            up = tl.load(base + D + rd[None, :], mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(gate)
            silu_g = tl.where(sig == 0.0, 0.0, gate * sig)
            d_silu = sig + tl.where(sig == 1.0, 0.0, silu_g * (1.0 - sig))
            d_up = tl.where(mask, ds * silu_g, 0.0)
            d_gate = tl.where(mask, ds * up * d_silu, 0.0)
            m_val = tl.maximum(
                tl.reduce(tl.abs(d_gate), None, _max_nan_combine),
                tl.reduce(tl.abs(d_up), None, _max_nan_combine),
                propagate_nan=tl.PropagateNan.ALL,
            )
            m = tl.maximum(m, m_val, propagate_nan=tl.PropagateNan.ALL)
            tile += num_pids
        tl.store(out_ptr + pid, m)

    @triton.jit
    def _swiglu_bwd_quant_e5m2_dual_and_st_kernel(
        ds_ptr,
        gu_ptr,
        amax_ptr,
        s_scale_ptr,
        n_blocks,
        q_row_ptr,
        q_t_ptr,
        s_t_ptr,
        scale_ptr,
        M,
        M_pad,
        D,
        BM: tl.constexpr,
        BD: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
    ):
        amax = _reduce_amax_ptr(amax_ptr, n_blocks, MAX_BLOCKS)
        scale, inv_scale = _amax_to_scale_inv(amax, 57344.0)
        s_s = tl.load(s_scale_ptr)
        inv_s_scale = _scale_to_inv(s_s)

        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_m == 0 and pid_d == 0:
            tl.store(scale_ptr, scale)

        rm = pid_m * BM + tl.arange(0, BM)
        rd = pid_d * BD + tl.arange(0, BD)
        in_m = rm < M
        in_mpad = rm < M_pad
        in_d = rd < D
        load_mask = in_m[:, None] & in_d[None, :]

        stride_gu = 2 * D
        ds = tl.load(ds_ptr + rm[:, None] * D + rd[None, :], mask=load_mask, other=0.0).to(
            tl.float32
        )
        base = gu_ptr + rm[:, None] * stride_gu
        gate = tl.load(base + rd[None, :], mask=load_mask, other=0.0).to(tl.float32)
        up = tl.load(base + D + rd[None, :], mask=load_mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gate)
        silu_g = tl.where(sig == 0.0, 0.0, gate * sig)
        d_silu = sig + tl.where(sig == 1.0, 0.0, silu_g * (1.0 - sig))
        d_up = tl.where(load_mask, ds * silu_g, 0.0)
        d_gate = tl.where(load_mask, ds * up * d_silu, 0.0)
        s = tl.where(load_mask, silu_g * up, 0.0)

        qg = tl.clamp(d_gate * inv_scale, -57344.0, 57344.0, propagate_nan=tl.PropagateNan.ALL).to(
            tl.float8e5
        )
        qu = tl.clamp(d_up * inv_scale, -57344.0, 57344.0, propagate_nan=tl.PropagateNan.ALL).to(
            tl.float8e5
        )
        sq = tl.clamp(s * inv_s_scale, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL).to(
            tl.float8e4nv
        )

        row_mask = in_mpad[:, None] & in_d[None, :]
        t_mask = in_d[:, None] & in_mpad[None, :]
        tl.store(
            q_row_ptr + rm[:, None] * stride_gu + rd[None, :],
            qg,
            mask=row_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            q_row_ptr + rm[:, None] * stride_gu + (D + rd[None, :]),
            qu,
            mask=row_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            q_t_ptr + rd[:, None] * M_pad + rm[None, :],
            tl.trans(qg),
            mask=t_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            q_t_ptr + (D + rd[:, None]) * M_pad + rm[None, :],
            tl.trans(qu),
            mask=t_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            s_t_ptr + rd[:, None] * M_pad + rm[None, :],
            tl.trans(sq),
            mask=t_mask,
            eviction_policy="evict_first",
        )

    def _bump_tensor_versions(*tensors: torch.Tensor | None) -> None:
        """Increment autograd version counters after raw in-place Triton buffer writes."""
        valid = tuple(t for t in tensors if t is not None and not t.is_inference())
        if not valid:
            return
        if hasattr(torch._C, "_autograd") and hasattr(
            torch._C._autograd, "_unsafe_set_version_counter"
        ):
            torch._C._autograd._unsafe_set_version_counter(
                valid, tuple(t._version + 1 for t in valid)
            )
        else:  # pragma: no cover - defensive fallback
            for t in valid:
                t.copy_(t)

    def _quant_fp8_e4m3_row_into(x: torch.Tensor, out: torch.Tensor, scale: torch.Tensor) -> None:
        """Quantize `x` directly into pre-allocated `out` (`float8_e4m3fn`) and `scale` buffers."""
        xc = x.contiguous()
        n = int(xc.numel())
        block = _select_block_size(n)
        n_blocks = max(1, (n + block - 1) // block)
        n_grid = min(72, n_blocks)
        partial = torch.empty((n_grid,), device=xc.device, dtype=torch.float32)
        _amax_stage1_kernel[(n_grid,)](xc, partial, n, BLOCK_SIZE=block, num_warps=8)
        _quant_e4m3_row_kernel[(n_blocks,)](
            xc,
            partial,
            n_grid,
            out,
            scale,
            n,
            BLOCK_SIZE=block,
            MAX_BLOCKS=128,
            num_warps=8,
        )
        _bump_tensor_versions(out, scale)

    def _quant_fp8_e4m3_dual_into(
        x: torch.Tensor, out_row: torch.Tensor, out_t: torch.Tensor, scale: torch.Tensor
    ) -> None:
        """Quantize aligned 2D `x [M, K]` into pre-allocated `out_row`, `out_t`, and `scale`."""
        xc = x.contiguous()
        m, k = int(xc.shape[0]), int(xc.shape[1])
        n = m * k
        block = _select_block_size(n)
        n_blocks = max(1, (n + block - 1) // block)
        n_grid = min(72, n_blocks)
        partial = torch.empty((n_grid,), device=xc.device, dtype=torch.float32)
        _amax_stage1_kernel[(n_grid,)](xc, partial, n, BLOCK_SIZE=block, num_warps=8)
        bm, bn = 64, 128
        num_warps = 8 if n >= 8_388_608 else 4
        grid = ((m + bm - 1) // bm, (k + bn - 1) // bn)
        _quant_fp8_dual_kernel[grid](
            xc,
            partial,
            n_grid,
            out_row,
            out_t,
            scale,
            m,
            m,
            k,
            BM=bm,
            BN=bn,
            MAX_BLOCKS=128,
            IS_E5M2=False,
            num_warps=num_warps,
        )
        _bump_tensor_versions(out_row, out_t, scale)

    @triton_op("udit::quant_fp8_e4m3_row", mutates_args={})
    def quant_fp8_e4m3_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize a tensor to contiguous `float8_e4m3fn` with dynamic per-tensor scale."""
        xc = x.contiguous()
        n = xc.numel()
        if n == 0:
            return (
                torch.empty(xc.shape, device=xc.device, dtype=torch.float8_e4m3fn),
                torch.ones((), device=xc.device, dtype=torch.float32),
            )
        block = 16384
        n_blocks = (n + block - 1) // block
        n_grid = 72
        partial = torch.empty((n_grid,), device=xc.device, dtype=torch.float32)
        out = torch.empty(xc.shape, device=xc.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((), device=xc.device, dtype=torch.float32)
        wrap_triton(_amax_stage1_kernel)[(n_grid,)](xc, partial, n, BLOCK_SIZE=block, num_warps=8)
        wrap_triton(_quant_e4m3_row_kernel)[(n_blocks,)](
            xc, partial, n_grid, out, scale, n, BLOCK_SIZE=block, MAX_BLOCKS=128, num_warps=8
        )
        return out, scale

    def _launch_quant_fp8_dual_triton_op(
        x: torch.Tensor, *, is_e5m2: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xc = x.contiguous()
        m, k = xc.shape[0], xc.shape[1]
        m_pad = ((m + 15) // 16) * 16
        out_dtype = torch.float8_e5m2 if is_e5m2 else torch.float8_e4m3fn
        if m == 0 or k == 0:
            return (
                torch.empty((m_pad, k), device=xc.device, dtype=out_dtype),
                torch.empty((k, m_pad), device=xc.device, dtype=out_dtype),
                torch.ones((), device=xc.device, dtype=torch.float32),
            )
        n = m * k
        block = 16384
        n_grid = 72
        partial = torch.empty((n_grid,), device=xc.device, dtype=torch.float32)
        wrap_triton(_amax_stage1_kernel)[(n_grid,)](xc, partial, n, BLOCK_SIZE=block, num_warps=8)

        q_row = torch.empty((m_pad, k), device=xc.device, dtype=out_dtype)
        q_t = torch.empty((k, m_pad), device=xc.device, dtype=out_dtype)
        scale = torch.empty((), device=xc.device, dtype=torch.float32)

        bm, bn = 64, 128
        grid = ((m_pad + bm - 1) // bm, (k + bn - 1) // bn)
        wrap_triton(_quant_fp8_dual_kernel)[grid](
            xc,
            partial,
            n_grid,
            q_row,
            q_t,
            scale,
            m,
            m_pad,
            k,
            BM=bm,
            BN=bn,
            MAX_BLOCKS=128,
            IS_E5M2=is_e5m2,
            num_warps=4,
        )
        return q_row, q_t, scale

    @triton_op("udit::quant_fp8_e4m3_dual", mutates_args={})
    def quant_fp8_e4m3_dual(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize 2D `[M, K]` to row-major `[M_pad, K]` and transposed `[K, M_pad]` E4M3FN."""
        return _launch_quant_fp8_dual_triton_op(x, is_e5m2=False)

    @triton_op("udit::quant_fp8_e5m2_dual", mutates_args={})
    def quant_fp8_e5m2_dual(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize 2D `[M, K]` to row-major `[M_pad, K]` and transposed `[K, M_pad]` E5M2."""
        return _launch_quant_fp8_dual_triton_op(x, is_e5m2=True)

    @triton_op("udit::bias_gelu_quant_fp8_e4m3_row", mutates_args={})
    def bias_gelu_quant_fp8_e4m3_row(
        x: torch.Tensor, bias: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact `GELU(x + bias)` and quantize to row-major E4M3FN without saving `g_t`."""
        xc = x.contiguous()
        bc = bias.contiguous()
        m, k = xc.shape[0], xc.shape[1]
        m_pad = ((m + 15) // 16) * 16
        if m == 0 or k == 0:
            return (
                torch.empty((m_pad, k), device=xc.device, dtype=torch.float8_e4m3fn),
                torch.ones((), device=xc.device, dtype=torch.float32),
            )
        n_grid = 72
        partial = torch.empty((n_grid,), device=xc.device, dtype=torch.float32)
        wrap_triton(_bias_gelu_amax_stage1_kernel)[(n_grid,)](
            xc, bc, partial, m, k, BLOCK_M=32, BLOCK_K=256, num_warps=8
        )
        q_row = torch.empty((m_pad, k), device=xc.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((), device=xc.device, dtype=torch.float32)
        bm, bn = 32, 256
        wrap_triton(_bias_gelu_quant_e4m3_row_kernel)[((m_pad + bm - 1) // bm, (k + bn - 1) // bn)](
            xc,
            bc,
            partial,
            n_grid,
            q_row,
            scale,
            m,
            m_pad,
            k,
            BM=bm,
            BN=bn,
            MAX_BLOCKS=128,
            num_warps=4,
        )
        return q_row, scale

    @triton_op("udit::gelu_bwd_quant_fp8_e5m2_dual_and_gt", mutates_args={})
    def gelu_bwd_quant_fp8_e5m2_dual_and_gt(
        dg: torch.Tensor, x: torch.Tensor, bias: torch.Tensor, g_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse exact `GELU'` dual E5M2 quant, `db1`, and recomputed transposed E4M3 `g_t`."""
        dgc = dg.contiguous()
        xc = x.contiguous()
        bc = bias.contiguous()
        m, k = xc.shape[0], xc.shape[1]
        m_pad = ((m + 15) // 16) * 16
        if m == 0 or k == 0:
            return (
                torch.empty((m_pad, k), device=xc.device, dtype=torch.float8_e5m2),
                torch.empty((k, m_pad), device=xc.device, dtype=torch.float8_e5m2),
                torch.ones((), device=xc.device, dtype=torch.float32),
                torch.empty((k, m_pad), device=xc.device, dtype=torch.float8_e4m3fn),
                torch.zeros_like(bc),
            )
        bm_outer, bm_tile, bn = 256, 64, 128
        n_sub = bm_outer // bm_tile
        gm_a = (m_pad + bm_outer - 1) // bm_outer
        gn_a = (k + bn - 1) // bn
        n_blocks = gm_a * gn_a
        partial_amax = torch.empty((n_blocks,), device=xc.device, dtype=torch.float32)
        partial_db = torch.empty((gm_a, k), device=xc.device, dtype=torch.float32)
        dz_q = torch.empty((m_pad, k), device=xc.device, dtype=torch.float8_e4m3fn)
        blk_scale = torch.empty((gm_a * n_sub, gn_a), device=xc.device, dtype=torch.float32)
        g_t = torch.empty((k, m_pad), device=xc.device, dtype=torch.float8_e4m3fn)
        wrap_triton(_gelu_bwd_stage_e4m3_db_gt_kernel)[(gm_a, gn_a)](
            dgc,
            xc,
            bc,
            g_scale,
            dz_q,
            blk_scale,
            g_t,
            partial_amax,
            partial_db,
            m,
            m_pad,
            k,
            BM_OUTER=bm_outer,
            BM_TILE=bm_tile,
            BN=bn,
            num_warps=8,
        )
        db = torch.empty_like(bc)
        scale = torch.empty((), device=xc.device, dtype=torch.float32)
        inv_scale = torch.empty((), device=xc.device, dtype=torch.float32)
        wrap_triton(_reduce_gelu_db_and_amax_kernel)[(1 + (k + 127) // 128,)](
            partial_db,
            partial_amax,
            db,
            scale,
            inv_scale,
            gm_a,
            n_blocks,
            k,
            BLOCK_K=128,
            MAX_BLOCKS=1024,
            num_warps=4,
        )
        q_row = torch.empty((m_pad, k), device=xc.device, dtype=torch.float8_e5m2)
        q_t = torch.empty((k, m_pad), device=xc.device, dtype=torch.float8_e5m2)
        wrap_triton(_requant_e5m2_dual_from_e4m3_kernel)[((m_pad + bm_tile - 1) // bm_tile, gn_a)](
            dz_q,
            blk_scale,
            inv_scale,
            q_row,
            q_t,
            m_pad,
            k,
            BM=bm_tile,
            BN=bn,
            num_warps=4,
        )
        return q_row, q_t, scale, g_t, db

    @triton_op("udit::swiglu_quant_fp8_e4m3_row", mutates_args={})
    def swiglu_quant_fp8_e4m3_row(
        gate_up: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `silu(gate) * up` from `[M, 2*D]` and quantize to row-major E4M3FN."""
        guc = gate_up.contiguous()
        m, d2 = guc.shape[0], guc.shape[1]
        d = d2 // 2
        m_pad = ((m + 15) // 16) * 16
        if m == 0 or d == 0:
            return (
                torch.empty((m_pad, d), device=guc.device, dtype=torch.float8_e4m3fn),
                torch.ones((), device=guc.device, dtype=torch.float32),
            )
        n_grid = 72
        partial = torch.empty((n_grid,), device=guc.device, dtype=torch.float32)
        wrap_triton(_swiglu_amax_stage1_kernel)[(n_grid,)](
            guc, partial, m, d, BLOCK_M=32, BLOCK_D=128, num_warps=4
        )
        q_row = torch.empty((m_pad, d), device=guc.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((), device=guc.device, dtype=torch.float32)
        bm, bd = 32, 128
        wrap_triton(_swiglu_quant_e4m3_row_kernel)[((m_pad + bm - 1) // bm, (d + bd - 1) // bd)](
            guc,
            partial,
            n_grid,
            q_row,
            scale,
            m,
            m_pad,
            d,
            BM=bm,
            BD=bd,
            MAX_BLOCKS=128,
            num_warps=4,
        )
        return q_row, scale

    @triton_op("udit::swiglu_bwd_quant_fp8_e5m2_dual_and_st", mutates_args={})
    def swiglu_bwd_quant_fp8_e5m2_dual_and_st(
        ds: torch.Tensor, gate_up: torch.Tensor, s_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse `SwiGLU` backward dual E5M2 quant with recomputed transposed E4M3 `s_t`."""
        dsc = ds.contiguous()
        guc = gate_up.contiguous()
        m, d = dsc.shape[0], dsc.shape[1]
        m_pad = ((m + 15) // 16) * 16
        if m == 0 or d == 0:
            return (
                torch.empty((m_pad, 2 * d), device=guc.device, dtype=torch.float8_e5m2),
                torch.empty((2 * d, m_pad), device=guc.device, dtype=torch.float8_e5m2),
                torch.ones((), device=guc.device, dtype=torch.float32),
                torch.empty((d, m_pad), device=guc.device, dtype=torch.float8_e4m3fn),
            )
        n_grid = 72
        partial = torch.empty((n_grid,), device=guc.device, dtype=torch.float32)
        wrap_triton(_swiglu_bwd_amax_stage1_kernel)[(n_grid,)](
            dsc, guc, partial, m, d, BLOCK_M=32, BLOCK_D=128, num_warps=4
        )
        q_row = torch.empty((m_pad, 2 * d), device=guc.device, dtype=torch.float8_e5m2)
        q_t = torch.empty((2 * d, m_pad), device=guc.device, dtype=torch.float8_e5m2)
        s_t = torch.empty((d, m_pad), device=guc.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((), device=guc.device, dtype=torch.float32)
        bm, bd = 64, 64
        wrap_triton(_swiglu_bwd_quant_e5m2_dual_and_st_kernel)[
            ((m_pad + bm - 1) // bm, (d + bd - 1) // bd)
        ](
            dsc,
            guc,
            partial,
            s_scale,
            n_grid,
            q_row,
            q_t,
            s_t,
            scale,
            m,
            m_pad,
            d,
            BM=bm,
            BD=bd,
            MAX_BLOCKS=128,
            num_warps=4,
        )
        return q_row, q_t, scale, s_t

    # -------------------------------------------------------------------------
    # Single-pass Blackwell MXFP8 (VEC32_UE8M0, 128x4 swizzled scales) kernels
    # -------------------------------------------------------------------------

    @triton.jit
    def _mxfp8_quant_vec32(vals):
        """Quantize `(R, G, 32)` FP32 blocks along axis 2 to E4M3FN + UE8M0 (`uint8`)."""
        amax = tl.reduce(tl.abs(vals), 2, _max_nan_combine)
        is_nonfin = (amax != amax) | (amax == float("inf"))
        has_nz = amax > 0.0
        raw = amax / 448.0
        bits = raw.to(tl.uint32, bitcast=True)
        e_raw = (bits >> 23) & 0xFF
        has_mant = (bits & 0x007FFFFF) != 0
        e_ceil = e_raw + has_mant.to(tl.uint32)
        e_clamped = tl.minimum(e_ceil, 254)
        inv_bits = tl.where(e_clamped == 254, 0x00400000, (254 - e_clamped) << 23)
        inv_norm = inv_bits.to(tl.float32, bitcast=True)
        exp_u8 = tl.where(is_nonfin, 255, tl.where(has_nz, e_clamped, 127)).to(tl.uint8)
        inv_s = tl.where(is_nonfin, float("nan"), tl.where(has_nz, inv_norm, 0.0))
        q = tl.clamp(vals * inv_s[:, :, None], -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL).to(
            tl.float8e4nv
        )
        return q, exp_u8

    @triton.jit
    def _mxfp8_sf_offset(row_idx, kb_idx, n_kb_tiles):
        """Compute cuBLASLt 128x4 swizzled scale byte offset for `(row_idx, kb_idx)`."""
        tile_r = row_idx >> 7
        tile_k = kb_idx >> 2
        local_r = row_idx & 127
        local_k = kb_idx & 3
        intra = (((local_r & 31) << 4) | ((local_r >> 5) << 2))[:, None] | local_k[None, :]
        return (tile_r[:, None] * n_kb_tiles + tile_k[None, :]) * 512 + intra

    @triton.jit
    def _quant_mxfp8_row_kernel(
        x_ptr,
        q_row_ptr,
        sf_row_ptr,
        M,
        M_pad_row,
        M_sf_pad,
        K,
        Kb_pad,
        n_kb_tiles,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        G: tl.constexpr = BN // 32
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk_blk = pid_n * G + tl.arange(0, G)

        in_m = rm < M
        in_mpad_row = rm < M_pad_row
        in_msf = rm < M_sf_pad
        in_n = rn < K
        in_kb = rk_blk < Kb_pad

        x = tl.load(
            x_ptr + rm[:, None] * K + rn[None, :],
            mask=(in_m[:, None] & in_n[None, :]),
            other=0.0,
        ).to(tl.float32)
        q3, sf = _mxfp8_quant_vec32(tl.reshape(x, (BM, G, 32)))
        q = tl.reshape(q3, (BM, BN))

        tl.store(
            q_row_ptr + rm[:, None] * K + rn[None, :],
            q,
            mask=(in_mpad_row[:, None] & in_n[None, :]),
            eviction_policy="evict_first",
        )
        sf_off = _mxfp8_sf_offset(rm.to(tl.int64), rk_blk.to(tl.int64), n_kb_tiles)
        tl.store(
            sf_row_ptr + sf_off,
            sf,
            mask=(in_msf[:, None] & in_kb[None, :]),
            eviction_policy="evict_first",
        )

    @triton.jit
    def _quant_mxfp8_dual_kernel(
        x_ptr,
        q_row_ptr,
        sf_row_ptr,
        q_t_ptr,
        sf_col_ptr,
        M,
        M_pad_row,
        M_pad,
        K,
        K_sf_pad,
        Kb_pad,
        Mb_pad,
        n_kb_tiles,
        n_mb_tiles,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        GM: tl.constexpr = BM // 32
        GN: tl.constexpr = BN // 32
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rm_blk = pid_m * GM + tl.arange(0, GM)
        rk_blk = pid_n * GN + tl.arange(0, GN)

        in_m = rm < M
        in_mpad_row = rm < M_pad_row
        in_mpad = rm < M_pad
        in_n = rn < K
        in_ksf = rn < K_sf_pad
        in_kb = rk_blk < Kb_pad
        in_mb = rm_blk < Mb_pad

        x = tl.load(
            x_ptr + rm[:, None] * K + rn[None, :],
            mask=(in_m[:, None] & in_n[None, :]),
            other=0.0,
        ).to(tl.float32)

        qr3, sf_r = _mxfp8_quant_vec32(tl.reshape(x, (BM, GN, 32)))
        q_row = tl.reshape(qr3, (BM, BN))
        tl.store(
            q_row_ptr + rm[:, None] * K + rn[None, :],
            q_row,
            mask=(in_mpad_row[:, None] & in_n[None, :]),
            eviction_policy="evict_first",
        )
        sf_r_off = _mxfp8_sf_offset(rm.to(tl.int64), rk_blk.to(tl.int64), n_kb_tiles)
        tl.store(
            sf_row_ptr + sf_r_off,
            sf_r,
            mask=(in_mpad[:, None] & in_kb[None, :]),
            eviction_policy="evict_first",
        )

        xt = tl.trans(x)
        qc3, sf_c = _mxfp8_quant_vec32(tl.reshape(xt, (BN, GM, 32)))
        q_col = tl.reshape(qc3, (BN, BM))
        tl.store(
            q_t_ptr + rn[:, None] * M_pad + rm[None, :],
            q_col,
            mask=(in_n[:, None] & in_mpad[None, :]),
            eviction_policy="evict_first",
        )
        sf_c_off = _mxfp8_sf_offset(rn.to(tl.int64), rm_blk.to(tl.int64), n_mb_tiles)
        tl.store(
            sf_col_ptr + sf_c_off,
            sf_c,
            mask=(in_ksf[:, None] & in_mb[None, :]),
            eviction_policy="evict_first",
        )

    @triton.jit
    def _bias_gelu_quant_mxfp8_row_kernel(
        x_ptr,
        b_ptr,
        q_row_ptr,
        sf_row_ptr,
        M,
        M_pad_row,
        M_sf_pad,
        K,
        Kb_pad,
        n_kb_tiles,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        G: tl.constexpr = BN // 32
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk_blk = pid_n * G + tl.arange(0, G)

        in_m = rm < M
        in_mpad_row = rm < M_pad_row
        in_msf = rm < M_sf_pad
        in_n = rn < K
        in_kb = rk_blk < Kb_pad
        load_mask = in_m[:, None] & in_n[None, :]

        x = tl.load(x_ptr + rm[:, None] * K + rn[None, :], mask=load_mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + rn, mask=in_n, other=0.0).to(tl.float32)
        z = x + b[None, :]
        cdf = 0.5 * (1.0 + tl.extra.cuda.libdevice.erf(z * 0.7071067811865476))
        g = tl.where(load_mask, tl.where(cdf == 0.0, 0.0, z * cdf), 0.0)

        q3, sf = _mxfp8_quant_vec32(tl.reshape(g, (BM, G, 32)))
        q = tl.reshape(q3, (BM, BN))
        tl.store(
            q_row_ptr + rm[:, None] * K + rn[None, :],
            q,
            mask=(in_mpad_row[:, None] & in_n[None, :]),
            eviction_policy="evict_first",
        )
        sf_off = _mxfp8_sf_offset(rm.to(tl.int64), rk_blk.to(tl.int64), n_kb_tiles)
        tl.store(
            sf_row_ptr + sf_off,
            sf,
            mask=(in_msf[:, None] & in_kb[None, :]),
            eviction_policy="evict_first",
        )

    @triton.jit
    def _gelu_bwd_quant_mxfp8_dual_and_gt_kernel(
        dg_ptr,
        x_ptr,
        b_ptr,
        dz_q_ptr,
        dz_sf_row_ptr,
        dz_t_ptr,
        dz_sf_col_ptr,
        g_t_ptr,
        g_sf_col_ptr,
        partial_db_ptr,
        M,
        M_pad_row,
        M_pad,
        K,
        K_sf_pad,
        Kb_pad,
        Mb_pad,
        n_kb_tiles,
        n_mb_tiles,
        BM_OUTER: tl.constexpr,
        BM_TILE: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Single-pass exact GELU' computing dual MXFP8 `dz`, col MXFP8 `g_t`, and partial `db1`."""
        GM: tl.constexpr = BM_TILE // 32
        GN: tl.constexpr = BN // 32
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rn = pid_n * BN + tl.arange(0, BN)
        rk_blk = pid_n * GN + tl.arange(0, GN)
        in_n = rn < K
        in_ksf = rn < K_sf_pad
        in_kb = rk_blk < Kb_pad
        b = tl.load(b_ptr + rn, mask=in_n, other=0.0).to(tl.float32)

        db_acc = tl.zeros((BN,), dtype=tl.float32)
        m_start = pid_m * BM_OUTER
        n_sub: tl.constexpr = BM_OUTER // BM_TILE
        for si in range(0, n_sub):
            rm = m_start + si * BM_TILE + tl.arange(0, BM_TILE)
            rm_blk = (m_start // 32) + si * GM + tl.arange(0, GM)
            in_m = rm < M
            in_mpad_row = rm < M_pad_row
            in_mpad = rm < M_pad
            in_mb = rm_blk < Mb_pad
            load_mask = in_m[:, None] & in_n[None, :]

            dg = tl.load(
                dg_ptr + rm[:, None] * K + rn[None, :],
                mask=load_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            x = tl.load(
                x_ptr + rm[:, None] * K + rn[None, :],
                mask=load_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            z = x + b[None, :]
            cdf = 0.5 * (1.0 + tl.extra.cuda.libdevice.erf(z * 0.7071067811865476))
            pdf = 0.3989422804014327 * tl.exp(-0.5 * z * z)
            z_pdf = tl.where(pdf == 0.0, 0.0, z * pdf)
            dz = tl.where(load_mask, dg * (cdf + z_pdf), 0.0)
            db_acc += tl.sum(dz, axis=0)

            dz_r3, dz_sfr = _mxfp8_quant_vec32(tl.reshape(dz, (BM_TILE, GN, 32)))
            tl.store(
                dz_q_ptr + rm[:, None] * K + rn[None, :],
                tl.reshape(dz_r3, (BM_TILE, BN)),
                mask=(in_mpad_row[:, None] & in_n[None, :]),
                eviction_policy="evict_first",
            )
            sf_r_off = _mxfp8_sf_offset(rm.to(tl.int64), rk_blk.to(tl.int64), n_kb_tiles)
            tl.store(
                dz_sf_row_ptr + sf_r_off,
                dz_sfr,
                mask=(in_mpad[:, None] & in_kb[None, :]),
                eviction_policy="evict_first",
            )

            dz_c3, dz_sfc = _mxfp8_quant_vec32(tl.reshape(tl.trans(dz), (BN, GM, 32)))
            tl.store(
                dz_t_ptr + rn[:, None] * M_pad + rm[None, :],
                tl.reshape(dz_c3, (BN, BM_TILE)),
                mask=(in_n[:, None] & in_mpad[None, :]),
                eviction_policy="evict_first",
            )
            sf_c_off = _mxfp8_sf_offset(rn.to(tl.int64), rm_blk.to(tl.int64), n_mb_tiles)
            tl.store(
                dz_sf_col_ptr + sf_c_off,
                dz_sfc,
                mask=(in_ksf[:, None] & in_mb[None, :]),
                eviction_policy="evict_first",
            )

            g = tl.where(load_mask, tl.where(cdf == 0.0, 0.0, z * cdf), 0.0)
            g_c3, g_sfc = _mxfp8_quant_vec32(tl.reshape(tl.trans(g), (BN, GM, 32)))
            tl.store(
                g_t_ptr + rn[:, None] * M_pad + rm[None, :],
                tl.reshape(g_c3, (BN, BM_TILE)),
                mask=(in_n[:, None] & in_mpad[None, :]),
                eviction_policy="evict_first",
            )
            tl.store(
                g_sf_col_ptr + sf_c_off,
                g_sfc,
                mask=(in_ksf[:, None] & in_mb[None, :]),
                eviction_policy="evict_first",
            )

        tl.store(partial_db_ptr + pid_m * K + rn, db_acc, mask=in_n)

    @triton.jit
    def _reduce_gelu_db_only_kernel(
        part_db_ptr,
        db_ptr,
        gm,
        K,
        BLOCK_K: tl.constexpr,
    ):
        pk = tl.program_id(0)
        rk = pk * BLOCK_K + tl.arange(0, BLOCK_K)
        in_k = rk < K
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for mi in range(0, gm):
            acc += tl.load(part_db_ptr + mi * K + rk, mask=in_k, other=0.0)
        tl.store(db_ptr + rk, acc.to(db_ptr.dtype.element_ty), mask=in_k)

    @triton.jit
    def _swiglu_quant_mxfp8_row_kernel(
        gu_ptr,
        q_row_ptr,
        sf_row_ptr,
        M,
        M_pad_row,
        M_sf_pad,
        D,
        Db_pad,
        n_db_tiles,
        BM: tl.constexpr,
        BD: tl.constexpr,
    ):
        GD: tl.constexpr = BD // 32
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rd = pid_d * BD + tl.arange(0, BD)
        rd_blk = pid_d * GD + tl.arange(0, GD)

        in_m = rm < M
        in_mpad_row = rm < M_pad_row
        in_msf = rm < M_sf_pad
        in_d = rd < D
        in_db = rd_blk < Db_pad
        load_mask = in_m[:, None] & in_d[None, :]

        stride_m = 2 * D
        base = gu_ptr + rm[:, None] * stride_m
        gate = tl.load(base + rd[None, :], mask=load_mask, other=0.0).to(tl.float32)
        up = tl.load(base + D + rd[None, :], mask=load_mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gate)
        silu_g = tl.where(sig == 0.0, 0.0, gate * sig)
        s = tl.where(load_mask, silu_g * up, 0.0)

        q3, sf = _mxfp8_quant_vec32(tl.reshape(s, (BM, GD, 32)))
        tl.store(
            q_row_ptr + rm[:, None] * D + rd[None, :],
            tl.reshape(q3, (BM, BD)),
            mask=(in_mpad_row[:, None] & in_d[None, :]),
            eviction_policy="evict_first",
        )
        sf_off = _mxfp8_sf_offset(rm.to(tl.int64), rd_blk.to(tl.int64), n_db_tiles)
        tl.store(
            sf_row_ptr + sf_off,
            sf,
            mask=(in_msf[:, None] & in_db[None, :]),
            eviction_policy="evict_first",
        )

    @triton.jit
    def _swiglu_bwd_quant_mxfp8_dual_and_st_kernel(
        ds_ptr,
        gu_ptr,
        dgu_q_ptr,
        dgu_sf_row_ptr,
        dgu_t_ptr,
        dgu_sf_col_ptr,
        s_t_ptr,
        s_sf_col_ptr,
        M,
        M_pad_row,
        M_pad,
        D,
        Mb_pad,
        n_kb_tiles_2d,
        n_mb_tiles,
        BM: tl.constexpr,
        BD: tl.constexpr,
    ):
        GM: tl.constexpr = BM // 32
        GD: tl.constexpr = BD // 32
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rd = pid_d * BD + tl.arange(0, BD)
        rm_blk = pid_m * GM + tl.arange(0, GM)
        rd_blk = pid_d * GD + tl.arange(0, GD)

        in_m = rm < M
        in_mpad_row = rm < M_pad_row
        in_mpad = rm < M_pad
        in_d = rd < D
        in_mb = rm_blk < Mb_pad
        load_mask = in_m[:, None] & in_d[None, :]

        stride_gu = 2 * D
        d_blk_off = D // 32
        ds = tl.load(ds_ptr + rm[:, None] * D + rd[None, :], mask=load_mask, other=0.0).to(
            tl.float32
        )
        base = gu_ptr + rm[:, None] * stride_gu
        gate = tl.load(base + rd[None, :], mask=load_mask, other=0.0).to(tl.float32)
        up = tl.load(base + D + rd[None, :], mask=load_mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gate)
        silu_g = tl.where(sig == 0.0, 0.0, gate * sig)
        d_silu = sig + tl.where(sig == 1.0, 0.0, silu_g * (1.0 - sig))
        d_up = tl.where(load_mask, ds * silu_g, 0.0)
        d_gate = tl.where(load_mask, ds * up * d_silu, 0.0)
        s = tl.where(load_mask, silu_g * up, 0.0)

        row_mask = in_mpad_row[:, None] & in_d[None, :]
        t_mask = in_d[:, None] & in_mpad[None, :]
        rm_i64 = rm.to(tl.int64)
        rd_i64 = rd.to(tl.int64)
        rmb_i64 = rm_blk.to(tl.int64)
        rdb_i64 = rd_blk.to(tl.int64)

        # Row-major d_gate & d_up
        qg_r3, sfg_r = _mxfp8_quant_vec32(tl.reshape(d_gate, (BM, GD, 32)))
        tl.store(
            dgu_q_ptr + rm[:, None] * stride_gu + rd[None, :],
            tl.reshape(qg_r3, (BM, BD)),
            mask=row_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            dgu_sf_row_ptr + _mxfp8_sf_offset(rm_i64, rdb_i64, n_kb_tiles_2d),
            sfg_r,
            mask=(in_mpad[:, None] & (rd_blk[None, :] < d_blk_off)),
            eviction_policy="evict_first",
        )

        qu_r3, sfu_r = _mxfp8_quant_vec32(tl.reshape(d_up, (BM, GD, 32)))
        tl.store(
            dgu_q_ptr + rm[:, None] * stride_gu + (D + rd[None, :]),
            tl.reshape(qu_r3, (BM, BD)),
            mask=row_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            dgu_sf_row_ptr + _mxfp8_sf_offset(rm_i64, d_blk_off + rdb_i64, n_kb_tiles_2d),
            sfu_r,
            mask=(in_mpad[:, None] & (rd_blk[None, :] < d_blk_off)),
            eviction_policy="evict_first",
        )

        # Col-major d_gate_t, d_up_t, and s_t
        sf_g_col_off = _mxfp8_sf_offset(rd_i64, rmb_i64, n_mb_tiles)
        sf_u_col_off = _mxfp8_sf_offset(D + rd_i64, rmb_i64, n_mb_tiles)

        qg_c3, sfg_c = _mxfp8_quant_vec32(tl.reshape(tl.trans(d_gate), (BD, GM, 32)))
        tl.store(
            dgu_t_ptr + rd[:, None] * M_pad + rm[None, :],
            tl.reshape(qg_c3, (BD, BM)),
            mask=t_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            dgu_sf_col_ptr + sf_g_col_off,
            sfg_c,
            mask=(in_d[:, None] & in_mb[None, :]),
            eviction_policy="evict_first",
        )

        qu_c3, sfu_c = _mxfp8_quant_vec32(tl.reshape(tl.trans(d_up), (BD, GM, 32)))
        tl.store(
            dgu_t_ptr + (D + rd[:, None]) * M_pad + rm[None, :],
            tl.reshape(qu_c3, (BD, BM)),
            mask=t_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            dgu_sf_col_ptr + sf_u_col_off,
            sfu_c,
            mask=(in_d[:, None] & in_mb[None, :]),
            eviction_policy="evict_first",
        )

        s_c3, sfs_c = _mxfp8_quant_vec32(tl.reshape(tl.trans(s), (BD, GM, 32)))
        tl.store(
            s_t_ptr + rd[:, None] * M_pad + rm[None, :],
            tl.reshape(s_c3, (BD, BM)),
            mask=t_mask,
            eviction_policy="evict_first",
        )
        tl.store(
            s_sf_col_ptr + sf_g_col_off,
            sfs_c,
            mask=(in_d[:, None] & in_mb[None, :]),
            eviction_policy="evict_first",
        )

    def _quant_mxfp8_row_into(x: torch.Tensor, out: torch.Tensor, sf: torch.Tensor) -> None:
        """Quantize aligned 2D `x [M, K]` (`M%128==0, K%128==0`) directly into `out` and `sf`."""
        xc = x.contiguous()
        m, k = int(xc.shape[0]), int(xc.shape[1])
        m_sf_pad = ((m + 127) // 128) * 128
        kb_pad = (((k // 32) + 3) // 4) * 4
        n_kb_tiles = kb_pad // 4
        bm, bn = 64, 128
        grid = ((m_sf_pad + bm - 1) // bm, (k + bn - 1) // bn)
        _quant_mxfp8_row_kernel[grid](
            xc,
            out,
            sf,
            m,
            m,
            m_sf_pad,
            k,
            kb_pad,
            n_kb_tiles,
            BM=bm,
            BN=bn,
            num_warps=4,
        )
        _bump_tensor_versions(out, sf)

    def _quant_mxfp8_dual_into(
        x: torch.Tensor,
        out_row: torch.Tensor,
        sf_row: torch.Tensor,
        out_t: torch.Tensor,
        sf_col: torch.Tensor,
    ) -> None:
        """Quantize aligned 2D `x [M, K]` (`M%128==0, K%128==0`) into row+col MXFP8 buffers."""
        xc = x.contiguous()
        m, k = int(xc.shape[0]), int(xc.shape[1])
        m_pad = ((m + 127) // 128) * 128
        k_sf_pad = ((k + 127) // 128) * 128
        kb_pad = (((k // 32) + 3) // 4) * 4
        mb_pad = (((m_pad // 32) + 3) // 4) * 4
        bm, bn = 64, 64
        grid = ((m_pad + bm - 1) // bm, (k_sf_pad + bn - 1) // bn)
        _quant_mxfp8_dual_kernel[grid](
            xc,
            out_row,
            sf_row,
            out_t,
            sf_col,
            m,
            m,
            m_pad,
            k,
            k_sf_pad,
            kb_pad,
            mb_pad,
            kb_pad // 4,
            mb_pad // 4,
            BM=bm,
            BN=bn,
            num_warps=4,
        )
        _bump_tensor_versions(out_row, sf_row, out_t, sf_col)

    @triton_op("udit::quant_mxfp8_row", mutates_args={})
    def quant_mxfp8_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass quantize 2D `[M, K]` (`K%32==0`) to row-major MXFP8 (`E4M3FN` + UE8M0)."""
        xc = x.contiguous()
        m, k = xc.shape[0], xc.shape[1]
        m_pad_row = ((m + 15) // 16) * 16
        m_sf_pad = ((m_pad_row + 127) // 128) * 128
        kb_pad = (((k // 32) + 3) // 4) * 4
        if m == 0 or k == 0:
            return (
                torch.empty((m_pad_row, k), device=xc.device, dtype=torch.float8_e4m3fn),
                torch.full((m_sf_pad * kb_pad,), 127, device=xc.device, dtype=torch.uint8),
            )
        q_row = torch.empty((m_pad_row, k), device=xc.device, dtype=torch.float8_e4m3fn)
        sf_row = torch.empty((m_sf_pad * kb_pad,), device=xc.device, dtype=torch.uint8)
        bm, bn = 64, 128
        wrap_triton(_quant_mxfp8_row_kernel)[((m_sf_pad + bm - 1) // bm, (k + bn - 1) // bn)](
            xc,
            q_row,
            sf_row,
            m,
            m_pad_row,
            m_sf_pad,
            k,
            kb_pad,
            kb_pad // 4,
            BM=bm,
            BN=bn,
            num_warps=4,
        )
        return q_row, sf_row

    @triton_op("udit::quant_mxfp8_dual", mutates_args={})
    def quant_mxfp8_dual(
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-pass quantize 2D `[M, K]` (`K%32==0`) to row-major + col-major MXFP8."""
        xc = x.contiguous()
        m, k = xc.shape[0], xc.shape[1]
        m_pad_row = ((m + 15) // 16) * 16
        m_pad = ((m_pad_row + 127) // 128) * 128
        k_sf_pad = ((k + 127) // 128) * 128
        kb_pad = (((k // 32) + 3) // 4) * 4
        mb_pad = m_pad // 32
        if m == 0 or k == 0:
            return (
                torch.empty((m_pad_row, k), device=xc.device, dtype=torch.float8_e4m3fn),
                torch.full((m_pad * kb_pad,), 127, device=xc.device, dtype=torch.uint8),
                torch.empty((k, m_pad), device=xc.device, dtype=torch.float8_e4m3fn),
                torch.full((k_sf_pad * mb_pad,), 127, device=xc.device, dtype=torch.uint8),
            )
        q_row = torch.empty((m_pad_row, k), device=xc.device, dtype=torch.float8_e4m3fn)
        sf_row = torch.empty((m_pad * kb_pad,), device=xc.device, dtype=torch.uint8)
        q_t = torch.empty((k, m_pad), device=xc.device, dtype=torch.float8_e4m3fn)
        sf_col = torch.empty((k_sf_pad * mb_pad,), device=xc.device, dtype=torch.uint8)
        bm, bn = 64, 64
        wrap_triton(_quant_mxfp8_dual_kernel)[((m_pad + bm - 1) // bm, (k_sf_pad + bn - 1) // bn)](
            xc,
            q_row,
            sf_row,
            q_t,
            sf_col,
            m,
            m_pad_row,
            m_pad,
            k,
            k_sf_pad,
            kb_pad,
            mb_pad,
            kb_pad // 4,
            mb_pad // 4,
            BM=bm,
            BN=bn,
            num_warps=4,
        )
        return q_row, sf_row, q_t, sf_col

    @triton_op("udit::bias_gelu_quant_mxfp8_row", mutates_args={})
    def bias_gelu_quant_mxfp8_row(
        x: torch.Tensor, bias: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass exact `GELU(x + bias)` quantized to row-major MXFP8."""
        xc = x.contiguous()
        bc = bias.contiguous()
        m, k = xc.shape[0], xc.shape[1]
        m_pad_row = ((m + 15) // 16) * 16
        m_sf_pad = ((m_pad_row + 127) // 128) * 128
        kb_pad = (((k // 32) + 3) // 4) * 4
        if m == 0 or k == 0:
            return (
                torch.empty((m_pad_row, k), device=xc.device, dtype=torch.float8_e4m3fn),
                torch.full((m_sf_pad * kb_pad,), 127, device=xc.device, dtype=torch.uint8),
            )
        q_row = torch.empty((m_pad_row, k), device=xc.device, dtype=torch.float8_e4m3fn)
        sf_row = torch.empty((m_sf_pad * kb_pad,), device=xc.device, dtype=torch.uint8)
        bm, bn = 64, 128
        wrap_triton(_bias_gelu_quant_mxfp8_row_kernel)[
            ((m_sf_pad + bm - 1) // bm, (k + bn - 1) // bn)
        ](
            xc,
            bc,
            q_row,
            sf_row,
            m,
            m_pad_row,
            m_sf_pad,
            k,
            kb_pad,
            kb_pad // 4,
            BM=bm,
            BN=bn,
            num_warps=4,
        )
        return q_row, sf_row

    @triton_op("udit::gelu_bwd_quant_mxfp8_dual_and_gt", mutates_args={})
    def gelu_bwd_quant_mxfp8_dual_and_gt(
        dg: torch.Tensor, x: torch.Tensor, bias: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Single-pass exact `GELU'` dual MXFP8 quant + recomputed col MXFP8 `g_t` + `db1`."""
        dgc = dg.contiguous()
        xc = x.contiguous()
        bc = bias.contiguous()
        m, k = xc.shape[0], xc.shape[1]
        m_pad_row = ((m + 15) // 16) * 16
        m_pad = ((m_pad_row + 127) // 128) * 128
        k_sf_pad = ((k + 127) // 128) * 128
        kb_pad = (((k // 32) + 3) // 4) * 4
        mb_pad = m_pad // 32
        if m == 0 or k == 0:
            return (
                torch.empty((m_pad_row, k), device=xc.device, dtype=torch.float8_e4m3fn),
                torch.full((m_pad * kb_pad,), 127, device=xc.device, dtype=torch.uint8),
                torch.empty((k, m_pad), device=xc.device, dtype=torch.float8_e4m3fn),
                torch.full((k_sf_pad * mb_pad,), 127, device=xc.device, dtype=torch.uint8),
                torch.empty((k, m_pad), device=xc.device, dtype=torch.float8_e4m3fn),
                torch.full((k_sf_pad * mb_pad,), 127, device=xc.device, dtype=torch.uint8),
                torch.zeros_like(bc),
            )
        bm_outer, bm_tile, bn = 256, 64, 64
        gm_a = (m_pad + bm_outer - 1) // bm_outer
        gn_a = (k_sf_pad + bn - 1) // bn
        dz_q = torch.empty((m_pad_row, k), device=xc.device, dtype=torch.float8_e4m3fn)
        dz_sf_row = torch.empty((m_pad * kb_pad,), device=xc.device, dtype=torch.uint8)
        dz_t = torch.empty((k, m_pad), device=xc.device, dtype=torch.float8_e4m3fn)
        dz_sf_col = torch.empty((k_sf_pad * mb_pad,), device=xc.device, dtype=torch.uint8)
        g_t = torch.empty((k, m_pad), device=xc.device, dtype=torch.float8_e4m3fn)
        g_sf_col = torch.empty((k_sf_pad * mb_pad,), device=xc.device, dtype=torch.uint8)
        partial_db = torch.empty((gm_a, k), device=xc.device, dtype=torch.float32)

        wrap_triton(_gelu_bwd_quant_mxfp8_dual_and_gt_kernel)[(gm_a, gn_a)](
            dgc,
            xc,
            bc,
            dz_q,
            dz_sf_row,
            dz_t,
            dz_sf_col,
            g_t,
            g_sf_col,
            partial_db,
            m,
            m_pad_row,
            m_pad,
            k,
            k_sf_pad,
            kb_pad,
            mb_pad,
            kb_pad // 4,
            mb_pad // 4,
            BM_OUTER=bm_outer,
            BM_TILE=bm_tile,
            BN=bn,
            num_warps=4,
        )
        db = torch.empty_like(bc)
        wrap_triton(_reduce_gelu_db_only_kernel)[((k + 127) // 128,)](
            partial_db,
            db,
            gm_a,
            k,
            BLOCK_K=128,
            num_warps=4,
        )
        return dz_q, dz_sf_row, dz_t, dz_sf_col, g_t, g_sf_col, db

    @triton_op("udit::swiglu_quant_mxfp8_row", mutates_args={})
    def swiglu_quant_mxfp8_row(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass `silu(gate) * up` from `[M, 2*D]` quantized to row-major MXFP8."""
        guc = gate_up.contiguous()
        m, d2 = guc.shape[0], guc.shape[1]
        d = d2 // 2
        m_pad_row = ((m + 15) // 16) * 16
        m_sf_pad = ((m_pad_row + 127) // 128) * 128
        db_pad = (((d // 32) + 3) // 4) * 4
        if m == 0 or d == 0:
            return (
                torch.empty((m_pad_row, d), device=guc.device, dtype=torch.float8_e4m3fn),
                torch.full((m_sf_pad * db_pad,), 127, device=guc.device, dtype=torch.uint8),
            )
        q_row = torch.empty((m_pad_row, d), device=guc.device, dtype=torch.float8_e4m3fn)
        sf_row = torch.empty((m_sf_pad * db_pad,), device=guc.device, dtype=torch.uint8)
        bm, bd = 64, 128
        wrap_triton(_swiglu_quant_mxfp8_row_kernel)[
            ((m_sf_pad + bm - 1) // bm, (d + bd - 1) // bd)
        ](
            guc,
            q_row,
            sf_row,
            m,
            m_pad_row,
            m_sf_pad,
            d,
            db_pad,
            db_pad // 4,
            BM=bm,
            BD=bd,
            num_warps=4,
        )
        return q_row, sf_row

    @triton_op("udit::swiglu_bwd_quant_mxfp8_dual_and_st", mutates_args={})
    def swiglu_bwd_quant_mxfp8_dual_and_st(
        ds: torch.Tensor, gate_up: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Single-pass `SwiGLU'` dual MXFP8 quant + recomputed col MXFP8 `s_t` (`D%128==0`)."""
        dsc = ds.contiguous()
        guc = gate_up.contiguous()
        m, d = dsc.shape[0], dsc.shape[1]
        m_pad_row = ((m + 15) // 16) * 16
        m_pad = ((m_pad_row + 127) // 128) * 128
        kb_2d = (2 * d) // 32
        mb_pad = m_pad // 32
        if m == 0 or d == 0:
            return (
                torch.empty((m_pad_row, 2 * d), device=guc.device, dtype=torch.float8_e4m3fn),
                torch.full((m_pad * kb_2d,), 127, device=guc.device, dtype=torch.uint8),
                torch.empty((2 * d, m_pad), device=guc.device, dtype=torch.float8_e4m3fn),
                torch.full((2 * d * mb_pad,), 127, device=guc.device, dtype=torch.uint8),
                torch.empty((d, m_pad), device=guc.device, dtype=torch.float8_e4m3fn),
                torch.full((d * mb_pad,), 127, device=guc.device, dtype=torch.uint8),
            )
        dgu_q = torch.empty((m_pad_row, 2 * d), device=guc.device, dtype=torch.float8_e4m3fn)
        dgu_sf_row = torch.empty((m_pad * kb_2d,), device=guc.device, dtype=torch.uint8)
        dgu_t = torch.empty((2 * d, m_pad), device=guc.device, dtype=torch.float8_e4m3fn)
        dgu_sf_col = torch.empty((2 * d * mb_pad,), device=guc.device, dtype=torch.uint8)
        s_t = torch.empty((d, m_pad), device=guc.device, dtype=torch.float8_e4m3fn)
        s_sf_col = torch.empty((d * mb_pad,), device=guc.device, dtype=torch.uint8)
        bm, bd = 64, 64
        wrap_triton(_swiglu_bwd_quant_mxfp8_dual_and_st_kernel)[
            ((m_pad + bm - 1) // bm, (d + bd - 1) // bd)
        ](
            dsc,
            guc,
            dgu_q,
            dgu_sf_row,
            dgu_t,
            dgu_sf_col,
            s_t,
            s_sf_col,
            m,
            m_pad_row,
            m_pad,
            d,
            mb_pad,
            kb_2d // 4,
            mb_pad // 4,
            BM=bm,
            BD=bd,
            num_warps=4,
        )
        return dgu_q, dgu_sf_row, dgu_t, dgu_sf_col, s_t, s_sf_col

    @triton.jit
    def _rmsnorm_adaln_dense_fwd_kernel(
        x_ptr,
        w_ptr,
        g_ptr,
        b_ptr,
        out_ptr,
        rstd_ptr,
        N_per_b,
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        bi = row // N_per_b
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x * rstd) * w * (1.0 + g) + b
        tl.store(out_ptr + row * D + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_adaln_packed_fwd_kernel(
        x_ptr,
        w_ptr,
        g_ptr,
        b_ptr,
        batch_idx_ptr,
        valid_ptr,
        out_ptr,
        rstd_ptr,
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        if tl.load(valid_ptr + row) == 0:
            tl.store(
                out_ptr + row * D + offs,
                tl.zeros((BLOCK_D,), dtype=out_ptr.dtype.element_ty),
                mask=mask,
            )
            tl.store(rstd_ptr + row, 0.0)
            return
        bi = tl.load(batch_idx_ptr + row)
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x * rstd) * w * (1.0 + g) + b
        tl.store(out_ptr + row * D + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_adaln_dense_bwd_kernel(
        dh_ptr,
        x_ptr,
        rstd_ptr,
        w_ptr,
        g_ptr,
        dx_ptr,
        part_dg_ptr,
        part_db_ptr,
        part_dw_ptr,
        N_per_b,
        D,
        NUM_TILES: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bi = tl.program_id(0)
        tile_id = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        seg_start = bi * N_per_b
        seg_end = seg_start + N_per_b
        rows_per_tile = (N_per_b + NUM_TILES - 1) // NUM_TILES
        r_start = seg_start + tile_id * rows_per_tile
        r_end = tl.minimum(seg_end, r_start + rows_per_tile)

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        wg = w * (1.0 + g)

        acc_dg = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_db = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for r in range(r_start, r_end):
            dh = tl.load(dh_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + r)
            xn = x * rstd
            acc_db += dh
            acc_dg += dh * (xn * w)
            acc_dw += dh * xn * (1.0 + g)
            dy_n = dh * wg
            dot = tl.sum(dy_n * xn, axis=0) / D
            dx = rstd * (dy_n - xn * dot)
            tl.store(dx_ptr + r * D + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

        out_off = (bi * NUM_TILES + tile_id) * D + offs
        tl.store(part_dg_ptr + out_off, acc_dg, mask=mask)
        tl.store(part_db_ptr + out_off, acc_db, mask=mask)
        tl.store(part_dw_ptr + out_off, acc_dw, mask=mask)

    @triton.jit
    def _rmsnorm_adaln_packed_bwd_kernel(
        dh_ptr,
        x_ptr,
        rstd_ptr,
        w_ptr,
        g_ptr,
        cu_ptr,
        dx_ptr,
        part_dg_ptr,
        part_db_ptr,
        part_dw_ptr,
        B,
        T_buf,
        D,
        NUM_TILES: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bi = tl.program_id(0)
        tile_id = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        seg_start = tl.load(cu_ptr + bi)
        seg_end = tl.load(cu_ptr + bi + 1)
        seg_len = seg_end - seg_start
        rows_per_tile = (seg_len + NUM_TILES - 1) // NUM_TILES
        r_start = seg_start + tile_id * rows_per_tile
        r_end = tl.minimum(seg_end, r_start + rows_per_tile)

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        wg = w * (1.0 + g)

        acc_dg = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_db = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for r in range(r_start, r_end):
            dh = tl.load(dh_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + r)
            xn = x * rstd
            acc_db += dh
            acc_dg += dh * (xn * w)
            acc_dw += dh * xn * (1.0 + g)
            dy_n = dh * wg
            dot = tl.sum(dy_n * xn, axis=0) / D
            dx = rstd * (dy_n - xn * dot)
            tl.store(dx_ptr + r * D + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

        out_off = (bi * NUM_TILES + tile_id) * D + offs
        tl.store(part_dg_ptr + out_off, acc_dg, mask=mask)
        tl.store(part_db_ptr + out_off, acc_db, mask=mask)
        tl.store(part_dw_ptr + out_off, acc_dw, mask=mask)

        total_valid = tl.load(cu_ptr + B)
        gid = bi * NUM_TILES + tile_id
        n_ctas = B * NUM_TILES
        r_pad = total_valid + gid
        zero_row = tl.zeros((BLOCK_D,), dtype=dx_ptr.dtype.element_ty)
        while r_pad < T_buf:
            tl.store(dx_ptr + r_pad * D + offs, zero_row, mask=mask)
            r_pad += n_ctas

    @triton.jit
    def _reduce_norm_bwd_kernel(
        part_dg_ptr,
        part_db_ptr,
        part_dw_ptr,
        dg_ptr,
        db_ptr,
        dw_ptr,
        B,
        D,
        NUM_TILES: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < D

        if pid_b < B:
            dg_b = tl.zeros((BLOCK_C,), dtype=tl.float32)
            db_b = tl.zeros((BLOCK_C,), dtype=tl.float32)
            base = pid_b * NUM_TILES * D + offs_c
            for ti in tl.static_range(NUM_TILES):
                off = base + ti * D
                dg_b += tl.load(part_dg_ptr + off, mask=mask_c, other=0.0)
                db_b += tl.load(part_db_ptr + off, mask=mask_c, other=0.0)
            tl.store(dg_ptr + pid_b * D + offs_c, dg_b.to(dg_ptr.dtype.element_ty), mask=mask_c)
            tl.store(db_ptr + pid_b * D + offs_c, db_b.to(db_ptr.dtype.element_ty), mask=mask_c)
        else:
            dw_tot = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for bi in range(0, B):
                base = bi * NUM_TILES * D + offs_c
                for ti in tl.static_range(NUM_TILES):
                    dw_tot += tl.load(part_dw_ptr + base + ti * D, mask=mask_c, other=0.0)
            tl.store(dw_ptr + offs_c, dw_tot.to(dw_ptr.dtype.element_ty), mask=mask_c)

    @triton.jit
    def _gated_res_dense_fwd_kernel(
        x_ptr,
        delta_ptr,
        alpha_ptr,
        out_ptr,
        N_per_b,
        D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        bi = row // N_per_b
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        delta = tl.load(delta_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        alpha = tl.load(alpha_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            out_ptr + row * D + offs,
            (x + alpha * delta).to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _gated_res_bias_dense_fwd_kernel(
        x_ptr,
        delta_ptr,
        alpha_ptr,
        bias_ptr,
        out_ptr,
        N_per_b,
        D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        bi = row // N_per_b
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        delta = tl.load(delta_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        alpha = tl.load(alpha_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        out = x + alpha * (delta + bias)
        tl.store(out_ptr + row * D + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gated_res_packed_fwd_kernel(
        x_ptr,
        delta_ptr,
        alpha_ptr,
        batch_idx_ptr,
        valid_ptr,
        out_ptr,
        D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0)
        if tl.load(valid_ptr + row) == 0:
            # Identity on invalid slots (`out = x + 0 * delta`) keeps `dx = dout` exact zero-copy
            # while outputting exact zeros whenever `x` is zero on trailing padding slots.
            tl.store(out_ptr + row * D + offs, x.to(out_ptr.dtype.element_ty), mask=mask)
            return
        bi = tl.load(batch_idx_ptr + row)
        xf = x.to(tl.float32)
        delta = tl.load(delta_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        alpha = tl.load(alpha_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            out_ptr + row * D + offs,
            (xf + alpha * delta).to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _gated_res_dense_bwd_kernel(
        dout_ptr,
        delta_ptr,
        alpha_ptr,
        ddelta_ptr,
        part_da_ptr,
        N_per_b,
        D,
        NUM_TILES: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bi = tl.program_id(0)
        tile_id = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        seg_start = bi * N_per_b
        seg_end = seg_start + N_per_b
        rows_per_tile = (N_per_b + NUM_TILES - 1) // NUM_TILES
        r_start = seg_start + tile_id * rows_per_tile
        r_end = tl.minimum(seg_end, r_start + rows_per_tile)

        alpha = tl.load(alpha_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        acc_da = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for r in range(r_start, r_end):
            dout = tl.load(dout_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            delta = tl.load(delta_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            acc_da += dout * delta
            tl.store(
                ddelta_ptr + r * D + offs,
                (dout * alpha).to(ddelta_ptr.dtype.element_ty),
                mask=mask,
            )
        tl.store(part_da_ptr + (bi * NUM_TILES + tile_id) * D + offs, acc_da, mask=mask)

    @triton.jit
    def _gated_res_bias_dense_bwd_kernel(
        dout_ptr,
        delta_ptr,
        alpha_ptr,
        bias_ptr,
        ddelta_ptr,
        part_da_ptr,
        part_db_ptr,
        N_per_b,
        D,
        NUM_TILES: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bi = tl.program_id(0)
        tile_id = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        seg_start = bi * N_per_b
        seg_end = seg_start + N_per_b
        rows_per_tile = (N_per_b + NUM_TILES - 1) // NUM_TILES
        r_start = seg_start + tile_id * rows_per_tile
        r_end = tl.minimum(seg_end, r_start + rows_per_tile)

        alpha = tl.load(alpha_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc_da = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_db = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for r in range(r_start, r_end):
            dout = tl.load(dout_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            delta = tl.load(delta_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32) + bias
            dd = dout * alpha
            acc_da += dout * delta
            acc_db += dd
            tl.store(ddelta_ptr + r * D + offs, dd.to(ddelta_ptr.dtype.element_ty), mask=mask)
        out_off = (bi * NUM_TILES + tile_id) * D + offs
        tl.store(part_da_ptr + out_off, acc_da, mask=mask)
        tl.store(part_db_ptr + out_off, acc_db, mask=mask)

    @triton.jit
    def _gated_res_packed_bwd_kernel(
        dout_ptr,
        delta_ptr,
        alpha_ptr,
        cu_ptr,
        ddelta_ptr,
        part_da_ptr,
        B,
        T_buf,
        D,
        NUM_TILES: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bi = tl.program_id(0)
        tile_id = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        seg_start = tl.load(cu_ptr + bi)
        seg_end = tl.load(cu_ptr + bi + 1)
        seg_len = seg_end - seg_start
        rows_per_tile = (seg_len + NUM_TILES - 1) // NUM_TILES
        r_start = seg_start + tile_id * rows_per_tile
        r_end = tl.minimum(seg_end, r_start + rows_per_tile)

        alpha = tl.load(alpha_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        acc_da = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for r in range(r_start, r_end):
            dout = tl.load(dout_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            delta = tl.load(delta_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            acc_da += dout * delta
            tl.store(
                ddelta_ptr + r * D + offs,
                (dout * alpha).to(ddelta_ptr.dtype.element_ty),
                mask=mask,
            )
        tl.store(part_da_ptr + (bi * NUM_TILES + tile_id) * D + offs, acc_da, mask=mask)

        total_valid = tl.load(cu_ptr + B)
        gid = bi * NUM_TILES + tile_id
        n_ctas = B * NUM_TILES
        r_pad = total_valid + gid
        zero_row = tl.zeros((BLOCK_D,), dtype=ddelta_ptr.dtype.element_ty)
        while r_pad < T_buf:
            tl.store(ddelta_ptr + r_pad * D + offs, zero_row, mask=mask)
            r_pad += n_ctas

    @triton.jit
    def _reduce_res_bwd_nobias_kernel(
        part_da_ptr,
        da_ptr,
        D,
        NUM_TILES: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        bi = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < D
        da_b = tl.zeros((BLOCK_C,), dtype=tl.float32)
        base = bi * NUM_TILES * D + offs_c
        for ti in tl.static_range(NUM_TILES):
            da_b += tl.load(part_da_ptr + base + ti * D, mask=mask_c, other=0.0)
        tl.store(da_ptr + bi * D + offs_c, da_b.to(da_ptr.dtype.element_ty), mask=mask_c)

    @triton.jit
    def _reduce_res_bwd_bias_kernel(
        part_da_ptr,
        part_db_ptr,
        da_ptr,
        db_ptr,
        B,
        D,
        NUM_TILES: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < D
        if pid_b < B:
            da_b = tl.zeros((BLOCK_C,), dtype=tl.float32)
            base = pid_b * NUM_TILES * D + offs_c
            for ti in tl.static_range(NUM_TILES):
                da_b += tl.load(part_da_ptr + base + ti * D, mask=mask_c, other=0.0)
            tl.store(da_ptr + pid_b * D + offs_c, da_b.to(da_ptr.dtype.element_ty), mask=mask_c)
        else:
            db_tot = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for bi in range(0, B):
                base = bi * NUM_TILES * D + offs_c
                for ti in tl.static_range(NUM_TILES):
                    db_tot += tl.load(part_db_ptr + base + ti * D, mask=mask_c, other=0.0)
            tl.store(db_ptr + offs_c, db_tot.to(db_ptr.dtype.element_ty), mask=mask_c)

    @triton.jit
    def _qkv_qk_norm_rope_fwd_kernel(
        qkv_ptr,
        q_norm_ptr,
        k_norm_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        eps,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        D_HEAD: tl.constexpr = 2 * HALF_D
        D: tl.constexpr = H * D_HEAD
        offs_d = tl.arange(0, D)
        offs_p = tl.arange(0, HALF_D)
        offs_h = tl.arange(0, H)

        cos = tl.load(cos_ptr + row * HALF_D + offs_p).to(tl.float32)
        sin = tl.load(sin_ptr + row * HALF_D + offs_p).to(tl.float32)

        qkv_base = qkv_ptr + row * (3 * D)
        q = tl.load(qkv_base + offs_d).to(tl.float32)
        q0, q1 = tl.split(tl.reshape(q, (H, HALF_D, 2)))
        q_rstd = tl.rsqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) / D_HEAD + eps)
        tl.store(q_rstd_ptr + row * H + offs_h, q_rstd)
        qw = tl.load(q_norm_ptr + offs_d).to(tl.float32)
        qw0, qw1 = tl.split(tl.reshape(qw, (H, HALF_D, 2)))
        qn0 = (q0 * q_rstd[:, None]) * qw0
        qn1 = (q1 * q_rstd[:, None]) * qw1
        qy0 = qn0 * cos[None, :] - qn1 * sin[None, :]
        qy1 = qn0 * sin[None, :] + qn1 * cos[None, :]
        tl.store(
            q_out_ptr + row * D + offs_d,
            tl.reshape(tl.join(qy0, qy1), (D,)).to(q_out_ptr.dtype.element_ty),
        )

        k = tl.load(qkv_base + D + offs_d).to(tl.float32)
        k0, k1 = tl.split(tl.reshape(k, (H, HALF_D, 2)))
        k_rstd = tl.rsqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) / D_HEAD + eps)
        tl.store(k_rstd_ptr + row * H + offs_h, k_rstd)
        kw = tl.load(k_norm_ptr + offs_d).to(tl.float32)
        kw0, kw1 = tl.split(tl.reshape(kw, (H, HALF_D, 2)))
        kn0 = (k0 * k_rstd[:, None]) * kw0
        kn1 = (k1 * k_rstd[:, None]) * kw1
        ky0 = kn0 * cos[None, :] - kn1 * sin[None, :]
        ky1 = kn0 * sin[None, :] + kn1 * cos[None, :]
        tl.store(
            k_out_ptr + row * D + offs_d,
            tl.reshape(tl.join(ky0, ky1), (D,)).to(k_out_ptr.dtype.element_ty),
        )

    @triton.jit
    def _qkv_qk_norm_rope_bwd_kernel(
        dq_ptr,
        dk_ptr,
        dv_ptr,
        qkv_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        q_norm_ptr,
        k_norm_ptr,
        cos_ptr,
        sin_ptr,
        dqkv_ptr,
        part_dqw_ptr,
        part_dkw_ptr,
        T_buf,
        NUM_TILES: tl.constexpr,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        D_HEAD: tl.constexpr = 2 * HALF_D
        D: tl.constexpr = H * D_HEAD
        offs_d = tl.arange(0, D)
        offs_p = tl.arange(0, HALF_D)
        offs_h = tl.arange(0, H)

        rows_per_tile = (T_buf + NUM_TILES - 1) // NUM_TILES
        r_start = tile_id * rows_per_tile
        r_end = tl.minimum(T_buf, r_start + rows_per_tile)

        qw = tl.load(q_norm_ptr + offs_d).to(tl.float32)
        qw0, qw1 = tl.split(tl.reshape(qw, (H, HALF_D, 2)))
        kw = tl.load(k_norm_ptr + offs_d).to(tl.float32)
        kw0, kw1 = tl.split(tl.reshape(kw, (H, HALF_D, 2)))

        acc_dqw0 = tl.zeros((H, HALF_D), dtype=tl.float32)
        acc_dqw1 = tl.zeros((H, HALF_D), dtype=tl.float32)
        acc_dkw0 = tl.zeros((H, HALF_D), dtype=tl.float32)
        acc_dkw1 = tl.zeros((H, HALF_D), dtype=tl.float32)

        for r in range(r_start, r_end):
            cos = tl.load(cos_ptr + r * HALF_D + offs_p).to(tl.float32)
            sin = tl.load(sin_ptr + r * HALF_D + offs_p).to(tl.float32)
            qkv_base = qkv_ptr + r * (3 * D)
            dqkv_base = dqkv_ptr + r * (3 * D)

            dq = tl.load(dq_ptr + r * D + offs_d).to(tl.float32)
            dq0, dq1 = tl.split(tl.reshape(dq, (H, HALF_D, 2)))
            dqn0 = dq0 * cos[None, :] + dq1 * sin[None, :]
            dqn1 = -dq0 * sin[None, :] + dq1 * cos[None, :]
            q = tl.load(qkv_base + offs_d).to(tl.float32)
            q0, q1 = tl.split(tl.reshape(q, (H, HALF_D, 2)))
            q_rstd = tl.load(q_rstd_ptr + r * H + offs_h)
            qu0 = q0 * q_rstd[:, None]
            qu1 = q1 * q_rstd[:, None]
            acc_dqw0 += dqn0 * qu0
            acc_dqw1 += dqn1 * qu1
            dqw0 = dqn0 * qw0
            dqw1 = dqn1 * qw1
            dot_q = tl.sum(dqw0 * qu0 + dqw1 * qu1, axis=1) / D_HEAD
            dxq0 = q_rstd[:, None] * (dqw0 - qu0 * dot_q[:, None])
            dxq1 = q_rstd[:, None] * (dqw1 - qu1 * dot_q[:, None])
            tl.store(
                dqkv_base + offs_d,
                tl.reshape(tl.join(dxq0, dxq1), (D,)).to(dqkv_ptr.dtype.element_ty),
            )

            dk = tl.load(dk_ptr + r * D + offs_d).to(tl.float32)
            dk0, dk1 = tl.split(tl.reshape(dk, (H, HALF_D, 2)))
            dkn0 = dk0 * cos[None, :] + dk1 * sin[None, :]
            dkn1 = -dk0 * sin[None, :] + dk1 * cos[None, :]
            k = tl.load(qkv_base + D + offs_d).to(tl.float32)
            k0, k1 = tl.split(tl.reshape(k, (H, HALF_D, 2)))
            k_rstd = tl.load(k_rstd_ptr + r * H + offs_h)
            ku0 = k0 * k_rstd[:, None]
            ku1 = k1 * k_rstd[:, None]
            acc_dkw0 += dkn0 * ku0
            acc_dkw1 += dkn1 * ku1
            dkw0 = dkn0 * kw0
            dkw1 = dkn1 * kw1
            dot_k = tl.sum(dkw0 * ku0 + dkw1 * ku1, axis=1) / D_HEAD
            dxk0 = k_rstd[:, None] * (dkw0 - ku0 * dot_k[:, None])
            dxk1 = k_rstd[:, None] * (dkw1 - ku1 * dot_k[:, None])
            tl.store(
                dqkv_base + D + offs_d,
                tl.reshape(tl.join(dxk0, dxk1), (D,)).to(dqkv_ptr.dtype.element_ty),
            )

            dv = tl.load(dv_ptr + r * D + offs_d)
            tl.store(dqkv_base + 2 * D + offs_d, dv.to(dqkv_ptr.dtype.element_ty))

        tl.store(part_dqw_ptr + tile_id * D + offs_d, tl.reshape(tl.join(acc_dqw0, acc_dqw1), (D,)))
        tl.store(part_dkw_ptr + tile_id * D + offs_d, tl.reshape(tl.join(acc_dkw0, acc_dkw1), (D,)))

    @triton.jit
    def _reduce_qk_norm_bwd_kernel(
        part_dqw_ptr,
        part_dkw_ptr,
        dqw_ptr,
        dkw_ptr,
        D,
        NUM_TILES: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        which = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < D
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        if which == 0:
            for ti in tl.static_range(NUM_TILES):
                acc += tl.load(part_dqw_ptr + ti * D + offs_c, mask=mask_c, other=0.0)
            tl.store(dqw_ptr + offs_c, acc.to(dqw_ptr.dtype.element_ty), mask=mask_c)
        else:
            for ti in tl.static_range(NUM_TILES):
                acc += tl.load(part_dkw_ptr + ti * D + offs_c, mask=mask_c, other=0.0)
            tl.store(dkw_ptr + offs_c, acc.to(dkw_ptr.dtype.element_ty), mask=mask_c)

    @triton.jit
    def _uskip_rmsnorm_adaln_packed_fwd_kernel(
        x_ptr,
        skip_ptr,
        gate_ptr,
        is_vis_ptr,
        w_ptr,
        g_ptr,
        b_ptr,
        batch_idx_ptr,
        valid_ptr,
        z_out_ptr,
        h_out_ptr,
        rstd_ptr,
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x_raw = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0)
        if tl.load(valid_ptr + row) == 0:
            tl.store(z_out_ptr + row * D + offs, x_raw.to(z_out_ptr.dtype.element_ty), mask=mask)
            tl.store(
                h_out_ptr + row * D + offs,
                tl.zeros((BLOCK_D,), dtype=h_out_ptr.dtype.element_ty),
                mask=mask,
            )
            tl.store(rstd_ptr + row, 0.0)
            return
        xf = x_raw.to(tl.float32)
        if tl.load(is_vis_ptr + row) != 0:
            skip = tl.load(skip_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            zf = xf + gate * skip
        else:
            zf = xf
        z_cast = zf.to(z_out_ptr.dtype.element_ty)
        tl.store(z_out_ptr + row * D + offs, z_cast, mask=mask)
        z_for_norm = z_cast.to(tl.float32)
        var = tl.sum(z_for_norm * z_for_norm, axis=0) / D
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        bi = tl.load(batch_idx_ptr + row)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        y = (z_for_norm * rstd) * w * (1.0 + g) + b
        tl.store(h_out_ptr + row * D + offs, y.to(h_out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _uskip_rmsnorm_adaln_packed_bwd_kernel(
        dz_out_ptr,
        dh_ptr,
        z_out_ptr,
        skip_ptr,
        gate_ptr,
        is_vis_ptr,
        rstd_ptr,
        w_ptr,
        g_ptr,
        cu_ptr,
        dx_ptr,
        dskip_ptr,
        part_dg_ptr,
        part_db_ptr,
        part_dw_ptr,
        part_dgate_ptr,
        B,
        T_buf,
        D,
        NUM_TILES: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bi = tl.program_id(0)
        tile_id = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        seg_start = tl.load(cu_ptr + bi)
        seg_end = tl.load(cu_ptr + bi + 1)
        seg_len = seg_end - seg_start
        rows_per_tile = (seg_len + NUM_TILES - 1) // NUM_TILES
        r_start = seg_start + tile_id * rows_per_tile
        r_end = tl.minimum(seg_end, r_start + rows_per_tile)

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + bi * D + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        wg = w * (1.0 + g)

        acc_dg = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_db = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dw = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dgate = tl.zeros((BLOCK_D,), dtype=tl.float32)
        zero_skip = tl.zeros((BLOCK_D,), dtype=dskip_ptr.dtype.element_ty)

        for r in range(r_start, r_end):
            dh = tl.load(dh_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            dz_o = tl.load(dz_out_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            z = tl.load(z_out_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + r)
            xn = z * rstd
            acc_db += dh
            acc_dg += dh * (xn * w)
            acc_dw += dh * xn * (1.0 + g)
            dy_n = dh * wg
            dot = tl.sum(dy_n * xn, axis=0) / D
            dz_tot = dz_o + rstd * (dy_n - xn * dot)
            tl.store(dx_ptr + r * D + offs, dz_tot.to(dx_ptr.dtype.element_ty), mask=mask)
            if tl.load(is_vis_ptr + r) != 0:
                skip = tl.load(skip_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
                acc_dgate += dz_tot * skip
                tl.store(
                    dskip_ptr + r * D + offs,
                    (dz_tot * gate).to(dskip_ptr.dtype.element_ty),
                    mask=mask,
                )
            else:
                tl.store(dskip_ptr + r * D + offs, zero_skip, mask=mask)

        out_off = (bi * NUM_TILES + tile_id) * D + offs
        tl.store(part_dg_ptr + out_off, acc_dg, mask=mask)
        tl.store(part_db_ptr + out_off, acc_db, mask=mask)
        tl.store(part_dw_ptr + out_off, acc_dw, mask=mask)
        tl.store(part_dgate_ptr + out_off, acc_dgate, mask=mask)

        total_valid = tl.load(cu_ptr + B)
        gid = bi * NUM_TILES + tile_id
        n_ctas = B * NUM_TILES
        r_pad = total_valid + gid
        while r_pad < T_buf:
            dz_p = tl.load(dz_out_ptr + r_pad * D + offs, mask=mask, other=0.0)
            tl.store(dx_ptr + r_pad * D + offs, dz_p.to(dx_ptr.dtype.element_ty), mask=mask)
            tl.store(dskip_ptr + r_pad * D + offs, zero_skip, mask=mask)
            r_pad += n_ctas

    @triton.jit
    def _reduce_uskip_norm_bwd_kernel(
        part_dg_ptr,
        part_db_ptr,
        part_dw_ptr,
        part_dgate_ptr,
        dg_ptr,
        db_ptr,
        dw_ptr,
        dgate_ptr,
        B,
        D,
        NUM_TILES: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < D

        if pid_b < B:
            dg_b = tl.zeros((BLOCK_C,), dtype=tl.float32)
            db_b = tl.zeros((BLOCK_C,), dtype=tl.float32)
            base = pid_b * NUM_TILES * D + offs_c
            for ti in tl.static_range(NUM_TILES):
                off = base + ti * D
                dg_b += tl.load(part_dg_ptr + off, mask=mask_c, other=0.0)
                db_b += tl.load(part_db_ptr + off, mask=mask_c, other=0.0)
            tl.store(dg_ptr + pid_b * D + offs_c, dg_b.to(dg_ptr.dtype.element_ty), mask=mask_c)
            tl.store(db_ptr + pid_b * D + offs_c, db_b.to(db_ptr.dtype.element_ty), mask=mask_c)
        elif pid_b == B:
            dw_tot = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for bi in range(0, B):
                base = bi * NUM_TILES * D + offs_c
                for ti in tl.static_range(NUM_TILES):
                    dw_tot += tl.load(part_dw_ptr + base + ti * D, mask=mask_c, other=0.0)
            tl.store(dw_ptr + offs_c, dw_tot.to(dw_ptr.dtype.element_ty), mask=mask_c)
        else:
            dgate_tot = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for bi in range(0, B):
                base = bi * NUM_TILES * D + offs_c
                for ti in tl.static_range(NUM_TILES):
                    dgate_tot += tl.load(part_dgate_ptr + base + ti * D, mask=mask_c, other=0.0)
            tl.store(dgate_ptr + offs_c, dgate_tot.to(dgate_ptr.dtype.element_ty), mask=mask_c)

    @triton.jit
    def _zero_trailing_1_kernel(
        x_ptr,
        cu_ptr,
        B,
        T_buf,
        D,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_ctas = tl.num_programs(0)
        total_valid = tl.load(cu_ptr + B)
        r = total_valid + pid
        if r >= T_buf:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        zero = tl.zeros((BLOCK_D,), dtype=x_ptr.dtype.element_ty)
        while r < T_buf:
            tl.store(x_ptr + r * D + offs, zero, mask=mask)
            r += n_ctas

    @triton.jit
    def _zero_trailing_out_lse_kernel(
        out_ptr,
        lse_ptr,
        cu_ptr,
        B,
        T_buf,
        D,
        H,
        lse_stride_h,
        lse_stride_t,
        BLOCK_D: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_ctas = tl.num_programs(0)
        total_valid = tl.load(cu_ptr + B)
        r = total_valid + pid
        if r >= T_buf:
            return
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        offs_h = tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        zero_out = tl.zeros((BLOCK_D,), dtype=out_ptr.dtype.element_ty)
        zero_lse = tl.zeros((BLOCK_H,), dtype=lse_ptr.dtype.element_ty)
        while r < T_buf:
            tl.store(out_ptr + r * D + offs_d, zero_out, mask=mask_d)
            tl.store(lse_ptr + offs_h * lse_stride_h + r * lse_stride_t, zero_lse, mask=mask_h)
            r += n_ctas

    @triton.jit
    def _zero_trailing_3_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        cu_ptr,
        B,
        T_buf,
        D,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_ctas = tl.num_programs(0)
        total_valid = tl.load(cu_ptr + B)
        r = total_valid + pid
        if r >= T_buf:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        zero_a = tl.zeros((BLOCK_D,), dtype=a_ptr.dtype.element_ty)
        zero_b = tl.zeros((BLOCK_D,), dtype=b_ptr.dtype.element_ty)
        zero_c = tl.zeros((BLOCK_D,), dtype=c_ptr.dtype.element_ty)
        while r < T_buf:
            off = r * D + offs
            tl.store(a_ptr + off, zero_a, mask=mask)
            tl.store(b_ptr + off, zero_b, mask=mask)
            tl.store(c_ptr + off, zero_c, mask=mask)
            r += n_ctas

    def _call_with_block_d(
        kernel: Any, grid: tuple[Any, ...], d: Any, *args: Any, **kwargs: Any
    ) -> None:
        if d <= 128:
            wrap_triton(kernel)[grid](*args, BLOCK_D=128, num_warps=4, **kwargs)
        elif d <= 512:
            wrap_triton(kernel)[grid](*args, BLOCK_D=512, num_warps=4, **kwargs)
        elif d <= 1024:
            wrap_triton(kernel)[grid](*args, BLOCK_D=1024, num_warps=4, **kwargs)
        elif d <= 2048:
            wrap_triton(kernel)[grid](*args, BLOCK_D=2048, num_warps=8, **kwargs)
        else:
            raise ValueError(f"Unsupported channel dim D={d} > 2048 in fused Triton kernel")

    @triton_op("udit::rmsnorm_adaln_dense_fwd", mutates_args={})
    def rmsnorm_adaln_dense_fwd(
        x: torch.Tensor,
        norm_w: torch.Tensor,
        gamma_b: torch.Tensor,
        beta_b: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused RMSNorm + AdaLN forward for dense `[B, N, D]` tensors."""
        xc = x.contiguous()
        b, n, d = xc.shape[0], xc.shape[1], xc.shape[2]
        out = torch.empty_like(xc)
        rstd = torch.empty((b * n,), device=xc.device, dtype=torch.float32)
        _call_with_block_d(
            _rmsnorm_adaln_dense_fwd_kernel,
            (b * n,),
            d,
            xc,
            norm_w.contiguous(),
            gamma_b.contiguous(),
            beta_b.contiguous(),
            out,
            rstd,
            n,
            d,
            eps,
        )
        return out, rstd

    @triton_op("udit::rmsnorm_adaln_dense_bwd", mutates_args={})
    def rmsnorm_adaln_dense_bwd(
        dh: torch.Tensor,
        x: torch.Tensor,
        rstd: torch.Tensor,
        norm_w: torch.Tensor,
        gamma_b: torch.Tensor,
        beta_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused RMSNorm + AdaLN backward for dense `[B, N, D]` tensors."""
        dhc = dh.contiguous()
        xc = x.contiguous()
        b, n, d = xc.shape[0], xc.shape[1], xc.shape[2]
        dx = torch.empty_like(xc)
        num_tiles = 16
        part_dg = torch.empty((b, num_tiles, d), device=xc.device, dtype=torch.float32)
        part_db = torch.empty((b, num_tiles, d), device=xc.device, dtype=torch.float32)
        part_dw = torch.empty((b, num_tiles, d), device=xc.device, dtype=torch.float32)
        _call_with_block_d(
            _rmsnorm_adaln_dense_bwd_kernel,
            (b, num_tiles),
            d,
            dhc,
            xc,
            rstd,
            norm_w.contiguous(),
            gamma_b.contiguous(),
            dx,
            part_dg,
            part_db,
            part_dw,
            n,
            d,
            NUM_TILES=16,
        )
        dg = torch.empty((b, d), device=xc.device, dtype=gamma_b.dtype)
        db = torch.empty((b, d), device=xc.device, dtype=beta_dtype)
        dw = torch.empty((d,), device=xc.device, dtype=norm_w.dtype)
        wrap_triton(_reduce_norm_bwd_kernel)[(b + 1, (d + 127) // 128)](
            part_dg, part_db, part_dw, dg, db, dw, b, d, NUM_TILES=16, BLOCK_C=128, num_warps=4
        )
        return dx, dw, dg, db

    @triton_op("udit::rmsnorm_adaln_packed_fwd", mutates_args={})
    def rmsnorm_adaln_packed_fwd(
        x: torch.Tensor,
        norm_w: torch.Tensor,
        gamma_b: torch.Tensor,
        beta_b: torch.Tensor,
        batch_idx: torch.Tensor,
        valid_u8: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused RMSNorm + AdaLN forward for packed `[T_buf, D]` tensors with `[B, D]` mod."""
        xc = x.contiguous()
        t_buf, d = xc.shape[0], xc.shape[1]
        out = torch.empty_like(xc)
        rstd = torch.empty((t_buf,), device=xc.device, dtype=torch.float32)
        _call_with_block_d(
            _rmsnorm_adaln_packed_fwd_kernel,
            (t_buf,),
            d,
            xc,
            norm_w.contiguous(),
            gamma_b.contiguous(),
            beta_b.contiguous(),
            batch_idx.contiguous(),
            valid_u8.contiguous(),
            out,
            rstd,
            d,
            eps,
        )
        return out, rstd

    @triton_op("udit::rmsnorm_adaln_packed_bwd", mutates_args={})
    def rmsnorm_adaln_packed_bwd(
        dh: torch.Tensor,
        x: torch.Tensor,
        rstd: torch.Tensor,
        norm_w: torch.Tensor,
        gamma_b: torch.Tensor,
        cu_seqlens: torch.Tensor,
        beta_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused RMSNorm + AdaLN backward for packed `[T_buf, D]` tensors reducing to `[B, D]`."""
        dhc = dh.contiguous()
        xc = x.contiguous()
        t_buf, d = xc.shape[0], xc.shape[1]
        b = gamma_b.shape[0]
        dx = torch.empty_like(xc)
        num_tiles = 16
        part_dg = torch.empty((b, num_tiles, d), device=xc.device, dtype=torch.float32)
        part_db = torch.empty((b, num_tiles, d), device=xc.device, dtype=torch.float32)
        part_dw = torch.empty((b, num_tiles, d), device=xc.device, dtype=torch.float32)
        _call_with_block_d(
            _rmsnorm_adaln_packed_bwd_kernel,
            (b, num_tiles),
            d,
            dhc,
            xc,
            rstd,
            norm_w.contiguous(),
            gamma_b.contiguous(),
            cu_seqlens.contiguous(),
            dx,
            part_dg,
            part_db,
            part_dw,
            b,
            t_buf,
            d,
            NUM_TILES=16,
        )
        dg = torch.empty((b, d), device=xc.device, dtype=gamma_b.dtype)
        db = torch.empty((b, d), device=xc.device, dtype=beta_dtype)
        dw = torch.empty((d,), device=xc.device, dtype=norm_w.dtype)
        wrap_triton(_reduce_norm_bwd_kernel)[(b + 1, (d + 127) // 128)](
            part_dg, part_db, part_dw, dg, db, dw, b, d, NUM_TILES=16, BLOCK_C=128, num_warps=4
        )
        return dx, dw, dg, db

    @triton_op("udit::uskip_rmsnorm_adaln_packed_fwd", mutates_args={})
    def uskip_rmsnorm_adaln_packed_fwd(
        x: torch.Tensor,
        skip_z: torch.Tensor,
        gate: torch.Tensor,
        is_vis_u8: torch.Tensor,
        norm_w: torch.Tensor,
        gamma_b: torch.Tensor,
        beta_b: torch.Tensor,
        batch_idx: torch.Tensor,
        valid_u8: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused U-Skip injection + packed RMSNorm + AdaLN forward."""
        xc = x.contiguous()
        sc = skip_z.contiguous()
        t_buf, d = xc.shape[0], xc.shape[1]
        z_out = torch.empty_like(xc)
        h_out = torch.empty_like(xc)
        rstd = torch.empty((t_buf,), device=xc.device, dtype=torch.float32)
        _call_with_block_d(
            _uskip_rmsnorm_adaln_packed_fwd_kernel,
            (t_buf,),
            d,
            xc,
            sc,
            gate.contiguous(),
            is_vis_u8.contiguous(),
            norm_w.contiguous(),
            gamma_b.contiguous(),
            beta_b.contiguous(),
            batch_idx.contiguous(),
            valid_u8.contiguous(),
            z_out,
            h_out,
            rstd,
            d,
            eps,
        )
        return z_out, h_out, rstd

    @triton_op("udit::uskip_rmsnorm_adaln_packed_bwd", mutates_args={})
    def uskip_rmsnorm_adaln_packed_bwd(
        dz_out: torch.Tensor,
        dh: torch.Tensor,
        z_out: torch.Tensor,
        skip_z: torch.Tensor,
        gate: torch.Tensor,
        is_vis_u8: torch.Tensor,
        rstd: torch.Tensor,
        norm_w: torch.Tensor,
        gamma_b: torch.Tensor,
        cu_seqlens: torch.Tensor,
        beta_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused U-Skip + packed RMSNorm + AdaLN backward."""
        dzc = dz_out.contiguous()
        dhc = dh.contiguous()
        zc = z_out.contiguous()
        sc = skip_z.contiguous()
        t_buf, d = zc.shape[0], zc.shape[1]
        b = gamma_b.shape[0]
        dx = torch.empty_like(zc)
        dskip = torch.empty_like(sc)
        num_tiles = 16
        part_dg = torch.empty((b, num_tiles, d), device=zc.device, dtype=torch.float32)
        part_db = torch.empty((b, num_tiles, d), device=zc.device, dtype=torch.float32)
        part_dw = torch.empty((b, num_tiles, d), device=zc.device, dtype=torch.float32)
        part_dgate = torch.empty((b, num_tiles, d), device=zc.device, dtype=torch.float32)
        _call_with_block_d(
            _uskip_rmsnorm_adaln_packed_bwd_kernel,
            (b, num_tiles),
            d,
            dzc,
            dhc,
            zc,
            sc,
            gate.contiguous(),
            is_vis_u8.contiguous(),
            rstd,
            norm_w.contiguous(),
            gamma_b.contiguous(),
            cu_seqlens.contiguous(),
            dx,
            dskip,
            part_dg,
            part_db,
            part_dw,
            part_dgate,
            b,
            t_buf,
            d,
            NUM_TILES=16,
        )
        dg = torch.empty((b, d), device=zc.device, dtype=gamma_b.dtype)
        db = torch.empty((b, d), device=zc.device, dtype=beta_dtype)
        dw = torch.empty((d,), device=zc.device, dtype=norm_w.dtype)
        dgate = torch.empty((d,), device=zc.device, dtype=gate.dtype)
        wrap_triton(_reduce_uskip_norm_bwd_kernel)[(b + 2, (d + 127) // 128)](
            part_dg,
            part_db,
            part_dw,
            part_dgate,
            dg,
            db,
            dw,
            dgate,
            b,
            d,
            NUM_TILES=16,
            BLOCK_C=128,
            num_warps=4,
        )
        return dx, dskip, dgate, dw, dg, db

    @triton_op("udit::gated_res_dense_fwd", mutates_args={})
    def gated_res_dense_fwd(
        x: torch.Tensor,
        delta: torch.Tensor,
        alpha_b: torch.Tensor,
    ) -> torch.Tensor:
        """Fused `x + alpha_b[:, None, :] * delta` forward for dense `[B, N, D]`."""
        xc = x.contiguous()
        dc = delta.contiguous()
        b, n, d = xc.shape[0], xc.shape[1], xc.shape[2]
        out = torch.empty_like(xc)
        _call_with_block_d(
            _gated_res_dense_fwd_kernel, (b * n,), d, xc, dc, alpha_b.contiguous(), out, n, d
        )
        return out

    @triton_op("udit::gated_res_dense_bwd", mutates_args={})
    def gated_res_dense_bwd(
        dout: torch.Tensor,
        delta: torch.Tensor,
        alpha_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused `gated_res_dense` backward returning `(d_delta, d_alpha_b)` (`dx` is `dout`)."""
        doc = dout.contiguous()
        dc = delta.contiguous()
        b, n, d = dc.shape[0], dc.shape[1], dc.shape[2]
        dd = torch.empty_like(dc)
        num_tiles = 16
        part_da = torch.empty((b, num_tiles, d), device=dc.device, dtype=torch.float32)
        _call_with_block_d(
            _gated_res_dense_bwd_kernel,
            (b, num_tiles),
            d,
            doc,
            dc,
            alpha_b.contiguous(),
            dd,
            part_da,
            n,
            d,
            NUM_TILES=16,
        )
        da = torch.empty((b, d), device=dc.device, dtype=alpha_b.dtype)
        wrap_triton(_reduce_res_bwd_nobias_kernel)[(b, (d + 127) // 128)](
            part_da, da, d, NUM_TILES=16, BLOCK_C=128, num_warps=4
        )
        return dd, da

    @triton_op("udit::gated_res_bias_dense_fwd", mutates_args={})
    def gated_res_bias_dense_fwd(
        x: torch.Tensor,
        delta: torch.Tensor,
        alpha_b: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        """Fused `x + alpha_b[:, None, :] * (delta + bias)` forward for dense `[B, N, D]`."""
        xc = x.contiguous()
        dc = delta.contiguous()
        b, n, d = xc.shape[0], xc.shape[1], xc.shape[2]
        out = torch.empty_like(xc)
        _call_with_block_d(
            _gated_res_bias_dense_fwd_kernel,
            (b * n,),
            d,
            xc,
            dc,
            alpha_b.contiguous(),
            bias.contiguous(),
            out,
            n,
            d,
        )
        return out

    @triton_op("udit::gated_res_bias_dense_bwd", mutates_args={})
    def gated_res_bias_dense_bwd(
        dout: torch.Tensor,
        delta: torch.Tensor,
        alpha_b: torch.Tensor,
        bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused `gated_res_bias_dense` backward returning `(d_delta, d_alpha_b, d_bias)`."""
        doc = dout.contiguous()
        dc = delta.contiguous()
        b, n, d = dc.shape[0], dc.shape[1], dc.shape[2]
        dd = torch.empty_like(dc)
        num_tiles = 16
        part_da = torch.empty((b, num_tiles, d), device=dc.device, dtype=torch.float32)
        part_db = torch.empty((b, num_tiles, d), device=dc.device, dtype=torch.float32)
        _call_with_block_d(
            _gated_res_bias_dense_bwd_kernel,
            (b, num_tiles),
            d,
            doc,
            dc,
            alpha_b.contiguous(),
            bias.contiguous(),
            dd,
            part_da,
            part_db,
            n,
            d,
            NUM_TILES=16,
        )
        da = torch.empty((b, d), device=dc.device, dtype=alpha_b.dtype)
        db = torch.empty((d,), device=dc.device, dtype=bias.dtype)
        wrap_triton(_reduce_res_bwd_bias_kernel)[(b + 1, (d + 127) // 128)](
            part_da, part_db, da, db, b, d, NUM_TILES=16, BLOCK_C=128, num_warps=4
        )
        return dd, da, db

    @triton_op("udit::gated_res_packed_fwd", mutates_args={})
    def gated_res_packed_fwd(
        x: torch.Tensor,
        delta: torch.Tensor,
        alpha_b: torch.Tensor,
        batch_idx: torch.Tensor,
        valid_u8: torch.Tensor,
    ) -> torch.Tensor:
        """Fused `x + alpha_b[batch_idx] * delta` forward for packed `[T_buf, D]`."""
        xc = x.contiguous()
        dc = delta.contiguous()
        t_buf, d = xc.shape[0], xc.shape[1]
        out = torch.empty_like(xc)
        _call_with_block_d(
            _gated_res_packed_fwd_kernel,
            (t_buf,),
            d,
            xc,
            dc,
            alpha_b.contiguous(),
            batch_idx.contiguous(),
            valid_u8.contiguous(),
            out,
            d,
        )
        return out

    @triton_op("udit::gated_res_packed_bwd", mutates_args={})
    def gated_res_packed_bwd(
        dout: torch.Tensor,
        delta: torch.Tensor,
        alpha_b: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused `gated_res_packed` backward returning `(d_delta, d_alpha_b)` (`dx` is `dout`)."""
        doc = dout.contiguous()
        dc = delta.contiguous()
        t_buf, d = dc.shape[0], dc.shape[1]
        b = alpha_b.shape[0]
        dd = torch.empty_like(dc)
        num_tiles = 16
        part_da = torch.empty((b, num_tiles, d), device=dc.device, dtype=torch.float32)
        _call_with_block_d(
            _gated_res_packed_bwd_kernel,
            (b, num_tiles),
            d,
            doc,
            dc,
            alpha_b.contiguous(),
            cu_seqlens.contiguous(),
            dd,
            part_da,
            b,
            t_buf,
            d,
            NUM_TILES=16,
        )
        da = torch.empty((b, d), device=dc.device, dtype=alpha_b.dtype)
        wrap_triton(_reduce_res_bwd_nobias_kernel)[(b, (d + 127) // 128)](
            part_da, da, d, NUM_TILES=16, BLOCK_C=128, num_warps=4
        )
        return dd, da

    @triton_op("udit::qkv_qk_norm_rope_fwd", mutates_args={})
    def qkv_qk_norm_rope_fwd(
        qkv: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        n_heads: int,
        d_head: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused per-head QK-RMSNorm + 3D-mRoPE forward directly from `[T_buf, 3*D]` `qkv`."""
        qkvc = qkv.contiguous()
        t_buf = qkvc.shape[0]
        q_out = torch.empty((t_buf, n_heads, d_head), device=qkvc.device, dtype=qkvc.dtype)
        k_out = torch.empty((t_buf, n_heads, d_head), device=qkvc.device, dtype=qkvc.dtype)
        q_rstd = torch.empty((t_buf, n_heads), device=qkvc.device, dtype=torch.float32)
        k_rstd = torch.empty((t_buf, n_heads), device=qkvc.device, dtype=torch.float32)
        half_d = d_head // 2
        nw = 4 if (n_heads * d_head) <= 1024 else 8
        wrap_triton(_qkv_qk_norm_rope_fwd_kernel)[(t_buf,)](
            qkvc,
            q_norm.contiguous(),
            k_norm.contiguous(),
            cos.contiguous(),
            sin.contiguous(),
            q_out,
            k_out,
            q_rstd,
            k_rstd,
            eps,
            H=n_heads,
            HALF_D=half_d,
            num_warps=nw,
        )
        return q_out, k_out, q_rstd, k_rstd

    @triton_op("udit::qkv_qk_norm_rope_bwd", mutates_args={})
    def qkv_qk_norm_rope_bwd(
        dq: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
        qkv: torch.Tensor,
        q_rstd: torch.Tensor,
        k_rstd: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        n_heads: int,
        d_head: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused QK-RMSNorm + 3D-mRoPE backward assembling `dqkv` alongside `(dq_norm, dk_norm)`."""
        qkvc = qkv.contiguous()
        t_buf = qkvc.shape[0]
        d = n_heads * d_head
        half_d = d_head // 2
        dqkv = torch.empty_like(qkvc)
        num_tiles = 64
        part_dqw = torch.empty((num_tiles, d), device=qkvc.device, dtype=torch.float32)
        part_dkw = torch.empty((num_tiles, d), device=qkvc.device, dtype=torch.float32)
        nw = 4 if d <= 1024 else 8
        wrap_triton(_qkv_qk_norm_rope_bwd_kernel)[(num_tiles,)](
            dq.contiguous(),
            dk.contiguous(),
            dv.contiguous(),
            qkvc,
            q_rstd,
            k_rstd,
            q_norm.contiguous(),
            k_norm.contiguous(),
            cos.contiguous(),
            sin.contiguous(),
            dqkv,
            part_dqw,
            part_dkw,
            t_buf,
            NUM_TILES=64,
            H=n_heads,
            HALF_D=half_d,
            num_warps=nw,
        )
        dqw = torch.empty_like(q_norm)
        dkw = torch.empty_like(k_norm)
        wrap_triton(_reduce_qk_norm_bwd_kernel)[(2, (d + 127) // 128)](
            part_dqw, part_dkw, dqw, dkw, d, NUM_TILES=64, BLOCK_C=128, num_warps=4
        )
        return dqkv, dqw, dkw


def _quant_fp8_e4m3_row_eager(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager fallback for quantization when Triton is unavailable."""
    if x.numel() == 0:
        return (
            torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn),
            torch.ones((), device=x.device, dtype=torch.float32),
        )
    amax = x.detach().abs().max().to(torch.float32)
    is_nan = torch.isnan(amax)
    has_nz = amax > 0.0
    raw_scale = (amax / _FP8_E4M3_MAX).clamp_min(_FP8_MIN_SCALE)
    scale = torch.where(is_nan, amax, torch.where(has_nz, raw_scale, torch.ones_like(amax)))
    inv_scale = torch.where(is_nan, amax, torch.where(has_nz, 1.0 / scale, torch.zeros_like(amax)))
    scaled = x.float() * inv_scale
    clamped = torch.where(torch.isnan(scaled), scaled, scaled.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX))
    return clamped.to(torch.float8_e4m3fn).contiguous(), scale


class _FastFP8LinearFn(torch.autograd.Function):
    """Autograd function performing FP8 forward, dX, and dW via bias-free `torch._scaled_mm`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None,
        w_fp8: torch.Tensor,
        w_fp8_t: torch.Tensor | None,
        w_scale: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        m = x2d.shape[0]
        x_fp8, x_t, x_scale = torch.ops.udit.quant_fp8_e4m3_dual(x2d)
        # Keep bias=None inside _scaled_mm so Blackwell sm_120 stays on native nvjet_sm120 kernels
        # instead of falling back to slower sm89_xmma_gemm bias-epilogue kernels.
        out = torch._scaled_mm(
            x_fp8,
            w_fp8.t(),
            scale_a=x_scale,
            scale_b=w_scale,
            out_dtype=x.dtype,
            use_fast_accum=True,
        )[:m]
        if bias is not None:
            out = out + bias
        ctx.save_for_backward(x_t, x_scale, w_fp8, w_fp8_t, w_scale)
        ctx.has_bias = bias is not None
        ctx.orig_shape = orig_shape
        ctx.m = m
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out.reshape(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None]:
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = ctx.has_bias and ctx.needs_input_grad[2]
        if not (need_dx or need_dw or need_db):
            return None, None, None, None, None, None

        x_t, x_scale, w_fp8, w_fp8_t, w_scale = ctx.saved_tensors
        m = ctx.m
        dy2d = grad_out.reshape(m, grad_out.shape[-1])
        dx: torch.Tensor | None = None
        dw: torch.Tensor | None = None
        if need_dx or need_dw:
            dy_fp8, dy_t, dy_scale = torch.ops.udit.quant_fp8_e5m2_dual(dy2d)
            if need_dx:
                # w_fp8_t is pre-transposed [K, N] row-major -> w_fp8_t.t() is [N, K] col-major.
                wt_col = w_fp8_t.t() if w_fp8_t is not None else w_fp8.t().contiguous().t()
                dx = torch._scaled_mm(
                    dy_fp8,
                    wt_col,
                    scale_a=dy_scale,
                    scale_b=w_scale,
                    out_dtype=ctx.x_dtype,
                    use_fast_accum=False,
                )[:m].reshape(ctx.orig_shape)
            if need_dw:
                # dy_t is [N, M_pad] row-major, x_t.t() is [M_pad, K] col-major -> dW = dY^T @ X.
                dw = torch._scaled_mm(
                    dy_t,
                    x_t.t(),
                    scale_a=dy_scale,
                    scale_b=x_scale,
                    out_dtype=ctx.w_dtype,
                    use_fast_accum=False,
                )
        db = dy2d.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype) if need_db else None
        return dx, dw, db, None, None, None


def _call_quant_mxfp8_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if has_native_torch_ops():
        return torch.ops.udit.quant_mxfp8_row_native(x)
    return torch.ops.udit.quant_mxfp8_row(x)


def _call_quant_mxfp8_dual(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if has_native_torch_ops():
        return torch.ops.udit.quant_mxfp8_dual_native(x)
    return torch.ops.udit.quant_mxfp8_dual(x)


def _call_bias_gelu_quant_mxfp8_row(
    x: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if has_native_torch_ops():
        return torch.ops.udit.bias_gelu_quant_mxfp8_row_native(x, bias)
    return torch.ops.udit.bias_gelu_quant_mxfp8_row(x, bias)


def _call_gelu_bwd_quant_mxfp8_dual_and_gt(
    dg: torch.Tensor, x: torch.Tensor, bias: torch.Tensor
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    if has_native_torch_ops():
        return torch.ops.udit.gelu_bwd_quant_mxfp8_dual_and_gt_native(dg, x, bias)
    return torch.ops.udit.gelu_bwd_quant_mxfp8_dual_and_gt(dg, x, bias)


def _call_swiglu_quant_mxfp8_row(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if has_native_torch_ops():
        return torch.ops.udit.swiglu_quant_mxfp8_row_native(gate_up)
    return torch.ops.udit.swiglu_quant_mxfp8_row(gate_up)


def _call_swiglu_bwd_quant_mxfp8_dual_and_st(
    ds: torch.Tensor, gate_up: torch.Tensor
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    if has_native_torch_ops():
        return torch.ops.udit.swiglu_bwd_quant_mxfp8_dual_and_st_native(ds, gate_up)
    return torch.ops.udit.swiglu_bwd_quant_mxfp8_dual_and_st(ds, gate_up)


class _FastMXFP8LinearFn(torch.autograd.Function):
    """Autograd function performing Blackwell MXFP8 (`VEC32_UE8M0`) forward, dX, and dW."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None,
        w_fp8: torch.Tensor,
        w_sf: torch.Tensor,
        w_fp8_t: torch.Tensor | None,
        w_sf_t: torch.Tensor | None,
        dw_buf: torch.Tensor | None,
        beta_flag: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        m = x2d.shape[0]
        x_q, x_sf_r, x_t, x_sf_c = _call_quant_mxfp8_dual(x2d)
        out = torch.ops.udit.mxfp8_gemm_bf16(x_q, x_sf_r, w_fp8, w_sf)[:m]
        if out.dtype != x.dtype:
            out = out.to(x.dtype)
        if bias is not None:
            out = out + bias
        ctx.save_for_backward(
            x_t,
            x_sf_c,
            w_fp8,
            w_sf,
            w if (w_fp8_t is None or w_sf_t is None) else None,
            w_fp8_t,
            w_sf_t,
            dw_buf,
            beta_flag,
        )
        ctx.has_bias = bias is not None
        ctx.orig_shape = orig_shape
        ctx.m = m
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out.reshape(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[Any, ...]:
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = ctx.has_bias and ctx.needs_input_grad[2]
        if not (need_dx or need_dw or need_db):
            return (None,) * 9

        x_t, x_sf_c, _w_fp8, _w_sf, w_opt, w_fp8_t, w_sf_t, dw_buf, beta_flag = ctx.saved_tensors
        m = ctx.m
        dy2d = grad_out.reshape(m, grad_out.shape[-1])
        dx: torch.Tensor | None = None
        dw: torch.Tensor | None = None
        if need_dx or need_dw:
            dy_q, dy_sf_r, dy_t, dy_sf_c = _call_quant_mxfp8_dual(dy2d)
            if need_dx:
                if w_fp8_t is None or w_sf_t is None:
                    wt_q, wt_sf = _call_quant_mxfp8_row(w_opt.t())
                else:
                    wt_q, wt_sf = w_fp8_t, w_sf_t
                dx_2d = torch.ops.udit.mxfp8_gemm_bf16(dy_q, dy_sf_r, wt_q, wt_sf)[:m]
                if dx_2d.dtype != ctx.x_dtype:
                    dx_2d = dx_2d.to(ctx.x_dtype)
                dx = dx_2d.reshape(ctx.orig_shape)
            if need_dw:
                if (
                    dw_buf is not None
                    and beta_flag is not None
                    and dw_buf.dtype == torch.bfloat16
                    and ctx.w_dtype == torch.bfloat16
                ):
                    torch.ops.udit.mxfp8_gemm_accum_bf16(
                        dy_t, dy_sf_c, x_t, x_sf_c, dw_buf, beta_flag
                    )
                    dw = None
                else:
                    dw = torch.ops.udit.mxfp8_gemm_bf16(dy_t, dy_sf_c, x_t, x_sf_c)
                    if dw.dtype != ctx.w_dtype:
                        dw = dw.to(ctx.w_dtype)
        db = dy2d.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype) if need_db else None
        return dx, dw, db, None, None, None, None, None, None


class _FusedConvNeXtMXFP8MLPNoB2Fn(torch.autograd.Function):
    """Single-pass MXFP8 `pw1 -> exact GELU -> pw2(no bias2)` autograd function for ConvNeXt."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w1_fp8: torch.Tensor,
        w1_sf: torch.Tensor,
        w1_fp8_t: torch.Tensor | None,
        w1_sf_t: torch.Tensor | None,
        dw1_buf: torch.Tensor | None,
        beta_flag1: torch.Tensor | None,
        w2: torch.Tensor,
        w2_fp8: torch.Tensor,
        w2_sf: torch.Tensor,
        w2_fp8_t: torch.Tensor | None,
        w2_sf_t: torch.Tensor | None,
        dw2_buf: torch.Tensor | None,
        beta_flag2: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = h.shape
        h2d = h.reshape(-1, orig_shape[-1])
        m = h2d.shape[0]
        h_q, h_sf_r, h_t, h_sf_c = _call_quant_mxfp8_dual(h2d)
        z1 = torch.ops.udit.mxfp8_gemm_bf16(h_q, h_sf_r, w1_fp8, w1_sf)[:m]
        g_q, g_sf_r = _call_bias_gelu_quant_mxfp8_row(z1, b1)
        y = torch.ops.udit.mxfp8_gemm_bf16(g_q, g_sf_r, w2_fp8, w2_sf)[:m]
        if y.dtype != h.dtype:
            y = y.to(h.dtype)

        ctx.save_for_backward(
            h_t,
            h_sf_c,
            z1,
            b1,
            w1_fp8,
            w1_sf,
            w1 if (w1_fp8_t is None or w1_sf_t is None) else None,
            w1_fp8_t,
            w1_sf_t,
            dw1_buf,
            beta_flag1,
            w2_fp8,
            w2_sf,
            w2 if (w2_fp8_t is None or w2_sf_t is None) else None,
            w2_fp8_t,
            w2_sf_t,
            dw2_buf,
            beta_flag2,
        )
        ctx.orig_shape = orig_shape
        ctx.m = m
        ctx.h_dtype = h.dtype
        ctx.w1_dtype = w1.dtype
        ctx.w2_dtype = w2.dtype
        return y.reshape(*orig_shape[:-1], w2.shape[0])

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dy: torch.Tensor
    ) -> tuple[Any, ...]:
        need_dh = ctx.needs_input_grad[0]
        need_dw1 = ctx.needs_input_grad[1]
        need_db1 = ctx.needs_input_grad[2]
        need_dw2 = ctx.needs_input_grad[9]
        if not (need_dh or need_dw1 or need_db1 or need_dw2):
            return (None,) * 16
        (
            h_t,
            h_sf_c,
            z1,
            b1,
            _w1_fp8,
            _w1_sf,
            w1_opt,
            w1_fp8_t,
            w1_sf_t,
            dw1_buf,
            beta_flag1,
            _w2_fp8,
            _w2_sf,
            w2_opt,
            w2_fp8_t,
            w2_sf_t,
            dw2_buf,
            beta_flag2,
        ) = ctx.saved_tensors
        m = ctx.m
        dy2d = dy.reshape(m, dy.shape[-1])
        dy_q, dy_sf_r, dy_t, dy_sf_c = _call_quant_mxfp8_dual(dy2d)

        if w2_fp8_t is None or w2_sf_t is None:
            w2t_q, w2t_sf = _call_quant_mxfp8_row(w2_opt.t())
        else:
            w2t_q, w2t_sf = w2_fp8_t, w2_sf_t
        dg = torch.ops.udit.mxfp8_gemm_bf16(dy_q, dy_sf_r, w2t_q, w2t_sf)[:m]

        dz_q, dz_sf_r, dz_t, dz_sf_c, g_t, g_sf_c, db1 = _call_gelu_bwd_quant_mxfp8_dual_and_gt(
            dg, z1, b1
        )

        dw2: torch.Tensor | None = None
        if need_dw2:
            if (
                dw2_buf is not None
                and beta_flag2 is not None
                and dw2_buf.dtype == torch.bfloat16
                and ctx.w2_dtype == torch.bfloat16
            ):
                torch.ops.udit.mxfp8_gemm_accum_bf16(
                    dy_t, dy_sf_c, g_t, g_sf_c, dw2_buf, beta_flag2
                )
            else:
                dw2 = torch.ops.udit.mxfp8_gemm_bf16(dy_t, dy_sf_c, g_t, g_sf_c)
                if dw2.dtype != ctx.w2_dtype:
                    dw2 = dw2.to(ctx.w2_dtype)

        dh: torch.Tensor | None = None
        if need_dh:
            if w1_fp8_t is None or w1_sf_t is None:
                w1t_q, w1t_sf = _call_quant_mxfp8_row(w1_opt.t())
            else:
                w1t_q, w1t_sf = w1_fp8_t, w1_sf_t
            dh_2d = torch.ops.udit.mxfp8_gemm_bf16(dz_q, dz_sf_r, w1t_q, w1t_sf)[:m]
            if dh_2d.dtype != ctx.h_dtype:
                dh_2d = dh_2d.to(ctx.h_dtype)
            dh = dh_2d.reshape(ctx.orig_shape)

        dw1: torch.Tensor | None = None
        if need_dw1:
            if (
                dw1_buf is not None
                and beta_flag1 is not None
                and dw1_buf.dtype == torch.bfloat16
                and ctx.w1_dtype == torch.bfloat16
            ):
                torch.ops.udit.mxfp8_gemm_accum_bf16(
                    dz_t, dz_sf_c, h_t, h_sf_c, dw1_buf, beta_flag1
                )
            else:
                dw1 = torch.ops.udit.mxfp8_gemm_bf16(dz_t, dz_sf_c, h_t, h_sf_c)
                if dw1.dtype != ctx.w1_dtype:
                    dw1 = dw1.to(ctx.w1_dtype)

        return (
            dh,
            dw1,
            db1 if need_db1 else None,
            None,
            None,
            None,
            None,
            None,
            None,
            dw2,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedSwiGLUMXFP8MLPFn(torch.autograd.Function):
    """Single-pass MXFP8 `w_gate_up -> silu(gate) * up -> w_down` autograd function."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h: torch.Tensor,
        w_gu: torch.Tensor,
        w_gu_fp8: torch.Tensor,
        w_gu_sf: torch.Tensor,
        w_gu_fp8_t: torch.Tensor | None,
        w_gu_sf_t: torch.Tensor | None,
        dw_gu_buf: torch.Tensor | None,
        beta_flag_gu: torch.Tensor | None,
        w_dn: torch.Tensor,
        w_dn_fp8: torch.Tensor,
        w_dn_sf: torch.Tensor,
        w_dn_fp8_t: torch.Tensor | None,
        w_dn_sf_t: torch.Tensor | None,
        dw_dn_buf: torch.Tensor | None,
        beta_flag_dn: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = h.shape
        h2d = h.reshape(-1, orig_shape[-1])
        m = h2d.shape[0]
        h_q, h_sf_r, h_t, h_sf_c = _call_quant_mxfp8_dual(h2d)
        gu = torch.ops.udit.mxfp8_gemm_bf16(h_q, h_sf_r, w_gu_fp8, w_gu_sf)[:m]
        s_q, s_sf_r = _call_swiglu_quant_mxfp8_row(gu)
        y = torch.ops.udit.mxfp8_gemm_bf16(s_q, s_sf_r, w_dn_fp8, w_dn_sf)[:m]
        if y.dtype != h.dtype:
            y = y.to(h.dtype)

        ctx.save_for_backward(
            h_t,
            h_sf_c,
            gu,
            w_gu_fp8,
            w_gu_sf,
            w_gu if (w_gu_fp8_t is None or w_gu_sf_t is None) else None,
            w_gu_fp8_t,
            w_gu_sf_t,
            dw_gu_buf,
            beta_flag_gu,
            w_dn_fp8,
            w_dn_sf,
            w_dn if (w_dn_fp8_t is None or w_dn_sf_t is None) else None,
            w_dn_fp8_t,
            w_dn_sf_t,
            dw_dn_buf,
            beta_flag_dn,
        )
        ctx.orig_shape = orig_shape
        ctx.m = m
        ctx.h_dtype = h.dtype
        ctx.w_gu_dtype = w_gu.dtype
        ctx.w_dn_dtype = w_dn.dtype
        return y.reshape(*orig_shape[:-1], w_dn.shape[0])

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dy: torch.Tensor
    ) -> tuple[Any, ...]:
        need_dh = ctx.needs_input_grad[0]
        need_dw_gu = ctx.needs_input_grad[1]
        need_dw_dn = ctx.needs_input_grad[8]
        if not (need_dh or need_dw_gu or need_dw_dn):
            return (None,) * 15
        (
            h_t,
            h_sf_c,
            gu,
            _w_gu_fp8,
            _w_gu_sf,
            w_gu_opt,
            w_gu_fp8_t,
            w_gu_sf_t,
            dw_gu_buf,
            beta_flag_gu,
            _w_dn_fp8,
            _w_dn_sf,
            w_dn_opt,
            w_dn_fp8_t,
            w_dn_sf_t,
            dw_dn_buf,
            beta_flag_dn,
        ) = ctx.saved_tensors
        m = ctx.m
        dy2d = dy.reshape(m, dy.shape[-1])
        dy_q, dy_sf_r, dy_t, dy_sf_c = _call_quant_mxfp8_dual(dy2d)

        if w_dn_fp8_t is None or w_dn_sf_t is None:
            wdnt_q, wdnt_sf = _call_quant_mxfp8_row(w_dn_opt.t())
        else:
            wdnt_q, wdnt_sf = w_dn_fp8_t, w_dn_sf_t
        ds = torch.ops.udit.mxfp8_gemm_bf16(dy_q, dy_sf_r, wdnt_q, wdnt_sf)[:m]

        dgu_q, dgu_sf_r, dgu_t, dgu_sf_c, s_t, s_sf_c = _call_swiglu_bwd_quant_mxfp8_dual_and_st(
            ds, gu
        )

        dw_dn: torch.Tensor | None = None
        if need_dw_dn:
            if (
                dw_dn_buf is not None
                and beta_flag_dn is not None
                and dw_dn_buf.dtype == torch.bfloat16
                and ctx.w_dn_dtype == torch.bfloat16
            ):
                torch.ops.udit.mxfp8_gemm_accum_bf16(
                    dy_t, dy_sf_c, s_t, s_sf_c, dw_dn_buf, beta_flag_dn
                )
            else:
                dw_dn = torch.ops.udit.mxfp8_gemm_bf16(dy_t, dy_sf_c, s_t, s_sf_c)
                if dw_dn.dtype != ctx.w_dn_dtype:
                    dw_dn = dw_dn.to(ctx.w_dn_dtype)

        dh: torch.Tensor | None = None
        if need_dh:
            if w_gu_fp8_t is None or w_gu_sf_t is None:
                wgut_q, wgut_sf = _call_quant_mxfp8_row(w_gu_opt.t())
            else:
                wgut_q, wgut_sf = w_gu_fp8_t, w_gu_sf_t
            dh_2d = torch.ops.udit.mxfp8_gemm_bf16(dgu_q, dgu_sf_r, wgut_q, wgut_sf)[:m]
            if dh_2d.dtype != ctx.h_dtype:
                dh_2d = dh_2d.to(ctx.h_dtype)
            dh = dh_2d.reshape(ctx.orig_shape)

        dw_gu: torch.Tensor | None = None
        if need_dw_gu:
            if (
                dw_gu_buf is not None
                and beta_flag_gu is not None
                and dw_gu_buf.dtype == torch.bfloat16
                and ctx.w_gu_dtype == torch.bfloat16
            ):
                torch.ops.udit.mxfp8_gemm_accum_bf16(
                    dgu_t, dgu_sf_c, h_t, h_sf_c, dw_gu_buf, beta_flag_gu
                )
            else:
                dw_gu = torch.ops.udit.mxfp8_gemm_bf16(dgu_t, dgu_sf_c, h_t, h_sf_c)
                if dw_gu.dtype != ctx.w_gu_dtype:
                    dw_gu = dw_gu.to(ctx.w_gu_dtype)

        return (
            dh,
            dw_gu,
            None,
            None,
            None,
            None,
            None,
            None,
            dw_dn,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedConvNeXtFP8MLPNoB2Fn(torch.autograd.Function):
    """Fused FP8 `pw1 -> exact GELU -> pw2(no bias2)` autograd function for ConvNeXt blocks.

    Adding `pw2.bias` outside this autograd Function lets Inductor fuse `+ bias2` (forward) and
    `db2` reduction (backward) directly into the surrounding `gated_residual` kernel.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w1_fp8: torch.Tensor,
        w1_fp8_t: torch.Tensor | None,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_fp8: torch.Tensor,
        w2_fp8_t: torch.Tensor | None,
        w2_scale: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = h.shape
        h2d = h.reshape(-1, orig_shape[-1])
        m = h2d.shape[0]
        h_q, h_t, h_s = torch.ops.udit.quant_fp8_e4m3_dual(h2d)
        z1 = torch._scaled_mm(
            h_q,
            w1_fp8.t(),
            scale_a=h_s,
            scale_b=w1_scale,
            out_dtype=h.dtype,
            use_fast_accum=True,
        )[:m]

        g_q, g_s = torch.ops.udit.bias_gelu_quant_fp8_e4m3_row(z1, b1)
        y = torch._scaled_mm(
            g_q,
            w2_fp8.t(),
            scale_a=g_s,
            scale_b=w2_scale,
            out_dtype=h.dtype,
            use_fast_accum=True,
        )[:m]

        ctx.save_for_backward(
            h_t,
            h_s,
            z1,
            b1,
            g_s,
            w1_fp8,
            w1_fp8_t,
            w1_scale,
            w2_fp8,
            w2_fp8_t,
            w2_scale,
        )
        ctx.orig_shape = orig_shape
        ctx.m = m
        ctx.h_dtype = h.dtype
        ctx.w1_dtype = w1.dtype
        ctx.w2_dtype = w2.dtype
        return y.reshape(*orig_shape[:-1], w2.shape[0])

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dy: torch.Tensor
    ) -> tuple[Any, ...]:
        need_dh = ctx.needs_input_grad[0]
        need_dw1 = ctx.needs_input_grad[1]
        need_db1 = ctx.needs_input_grad[2]
        need_dw2 = ctx.needs_input_grad[6]
        if not (need_dh or need_dw1 or need_db1 or need_dw2):
            return (None,) * 10
        (
            h_t,
            h_s,
            z1,
            b1,
            g_s,
            w1_fp8,
            w1_fp8_t,
            w1_scale,
            w2_fp8,
            w2_fp8_t,
            w2_scale,
        ) = ctx.saved_tensors
        m = ctx.m
        dy2d = dy.reshape(m, dy.shape[-1])
        dy_q, dy_t, dy_s = torch.ops.udit.quant_fp8_e5m2_dual(dy2d)

        w2_col = w2_fp8_t.t() if w2_fp8_t is not None else w2_fp8.t().contiguous().t()
        dg = torch._scaled_mm(
            dy_q,
            w2_col,
            scale_a=dy_s,
            scale_b=w2_scale,
            out_dtype=ctx.h_dtype,
            use_fast_accum=False,
        )[:m]
        dz_q, dz_t, dz_s, g_t, db1 = torch.ops.udit.gelu_bwd_quant_fp8_e5m2_dual_and_gt(
            dg, z1, b1, g_s
        )
        dw2 = (
            torch._scaled_mm(
                dy_t,
                g_t.t(),
                scale_a=dy_s,
                scale_b=g_s,
                out_dtype=ctx.w2_dtype,
                use_fast_accum=False,
            )
            if need_dw2
            else None
        )
        dh: torch.Tensor | None = None
        if need_dh:
            w1_col = w1_fp8_t.t() if w1_fp8_t is not None else w1_fp8.t().contiguous().t()
            dh = torch._scaled_mm(
                dz_q,
                w1_col,
                scale_a=dz_s,
                scale_b=w1_scale,
                out_dtype=ctx.h_dtype,
                use_fast_accum=False,
            )[:m].reshape(ctx.orig_shape)
        dw1 = (
            torch._scaled_mm(
                dz_t,
                h_t.t(),
                scale_a=dz_s,
                scale_b=h_s,
                out_dtype=ctx.w1_dtype,
                use_fast_accum=False,
            )
            if need_dw1
            else None
        )
        return (
            dh,
            dw1,
            db1 if need_db1 else None,
            None,
            None,
            None,
            dw2,
            None,
            None,
            None,
        )


class _FusedSwiGLUFP8MLPFn(torch.autograd.Function):
    """Fused FP8 `w_gate_up -> silu(gate) * up -> w_down` autograd function for DiT FFN."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h: torch.Tensor,
        w_gu: torch.Tensor,
        w_gu_fp8: torch.Tensor,
        w_gu_fp8_t: torch.Tensor | None,
        w_gu_scale: torch.Tensor,
        w_dn: torch.Tensor,
        w_dn_fp8: torch.Tensor,
        w_dn_fp8_t: torch.Tensor | None,
        w_dn_scale: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = h.shape
        h2d = h.reshape(-1, orig_shape[-1])
        m = h2d.shape[0]
        h_q, h_t, h_s = torch.ops.udit.quant_fp8_e4m3_dual(h2d)
        gu = torch._scaled_mm(
            h_q,
            w_gu_fp8.t(),
            scale_a=h_s,
            scale_b=w_gu_scale,
            out_dtype=h.dtype,
            use_fast_accum=True,
        )[:m]
        s_q, s_s = torch.ops.udit.swiglu_quant_fp8_e4m3_row(gu)
        y = torch._scaled_mm(
            s_q,
            w_dn_fp8.t(),
            scale_a=s_s,
            scale_b=w_dn_scale,
            out_dtype=h.dtype,
            use_fast_accum=True,
        )[:m]
        ctx.save_for_backward(
            h_t,
            h_s,
            gu,
            s_s,
            w_gu_fp8,
            w_gu_fp8_t,
            w_gu_scale,
            w_dn_fp8,
            w_dn_fp8_t,
            w_dn_scale,
        )
        ctx.orig_shape = orig_shape
        ctx.m = m
        ctx.h_dtype = h.dtype
        ctx.w_gu_dtype = w_gu.dtype
        ctx.w_dn_dtype = w_dn.dtype
        return y.reshape(*orig_shape[:-1], w_dn.shape[0])

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dy: torch.Tensor
    ) -> tuple[Any, ...]:
        need_dh = ctx.needs_input_grad[0]
        need_dw_gu = ctx.needs_input_grad[1]
        need_dw_dn = ctx.needs_input_grad[5]
        if not (need_dh or need_dw_gu or need_dw_dn):
            return (None,) * 9
        (
            h_t,
            h_s,
            gu,
            s_s,
            w_gu_fp8,
            w_gu_fp8_t,
            w_gu_scale,
            w_dn_fp8,
            w_dn_fp8_t,
            w_dn_scale,
        ) = ctx.saved_tensors
        m = ctx.m
        dy2d = dy.reshape(m, dy.shape[-1])
        dy_q, dy_t, dy_s = torch.ops.udit.quant_fp8_e5m2_dual(dy2d)

        wdn_col = w_dn_fp8_t.t() if w_dn_fp8_t is not None else w_dn_fp8.t().contiguous().t()
        ds = torch._scaled_mm(
            dy_q,
            wdn_col,
            scale_a=dy_s,
            scale_b=w_dn_scale,
            out_dtype=ctx.h_dtype,
            use_fast_accum=False,
        )[:m]
        dgu_q, dgu_t, dgu_s, s_t = torch.ops.udit.swiglu_bwd_quant_fp8_e5m2_dual_and_st(ds, gu, s_s)
        dw_dn = (
            torch._scaled_mm(
                dy_t,
                s_t.t(),
                scale_a=dy_s,
                scale_b=s_s,
                out_dtype=ctx.w_dn_dtype,
                use_fast_accum=False,
            )
            if need_dw_dn
            else None
        )
        dh: torch.Tensor | None = None
        if need_dh:
            wgu_col = w_gu_fp8_t.t() if w_gu_fp8_t is not None else w_gu_fp8.t().contiguous().t()
            dh = torch._scaled_mm(
                dgu_q,
                wgu_col,
                scale_a=dgu_s,
                scale_b=w_gu_scale,
                out_dtype=ctx.h_dtype,
                use_fast_accum=False,
            )[:m].reshape(ctx.orig_shape)
        dw_gu = (
            torch._scaled_mm(
                dgu_t,
                h_t.t(),
                scale_a=dgu_s,
                scale_b=h_s,
                out_dtype=ctx.w_gu_dtype,
                use_fast_accum=False,
            )
            if need_dw_gu
            else None
        )
        return (
            dh,
            dw_gu,
            None,
            None,
            None,
            dw_dn,
            None,
            None,
            None,
        )


class _FusedRMSNormAdaLNDenseFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        gamma_b: torch.Tensor,
        beta_b: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        out, rstd = torch.ops.udit.rmsnorm_adaln_dense_fwd(x, norm_w, gamma_b, beta_b, eps)
        ctx.save_for_backward(x, rstd, norm_w, gamma_b)
        ctx.beta_dtype = beta_b.dtype
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dh: torch.Tensor
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
    ]:
        if not any(ctx.needs_input_grad[:4]):
            return None, None, None, None, None
        x, rstd, norm_w, gamma_b = ctx.saved_tensors
        dx, dw, dg, db = torch.ops.udit.rmsnorm_adaln_dense_bwd(
            dh, x, rstd, norm_w, gamma_b, ctx.beta_dtype
        )
        return (
            dx if ctx.needs_input_grad[0] else None,
            dw if ctx.needs_input_grad[1] else None,
            dg if ctx.needs_input_grad[2] else None,
            db if ctx.needs_input_grad[3] else None,
            None,
        )


class _FusedRMSNormAdaLNPackedFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        gamma_b: torch.Tensor,
        beta_b: torch.Tensor,
        cu_seqlens: torch.Tensor,
        batch_idx: torch.Tensor,
        valid_u8: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        out, rstd = torch.ops.udit.rmsnorm_adaln_packed_fwd(
            x, norm_w, gamma_b, beta_b, batch_idx, valid_u8, eps
        )
        ctx.save_for_backward(x, rstd, norm_w, gamma_b, cu_seqlens)
        ctx.beta_dtype = beta_b.dtype
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dh: torch.Tensor
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
    ]:
        if not any(ctx.needs_input_grad[:4]):
            return None, None, None, None, None, None, None, None
        x, rstd, norm_w, gamma_b, cu_seqlens = ctx.saved_tensors
        dx, dw, dg, db = torch.ops.udit.rmsnorm_adaln_packed_bwd(
            dh, x, rstd, norm_w, gamma_b, cu_seqlens, ctx.beta_dtype
        )
        return (
            dx if ctx.needs_input_grad[0] else None,
            dw if ctx.needs_input_grad[1] else None,
            dg if ctx.needs_input_grad[2] else None,
            db if ctx.needs_input_grad[3] else None,
            None,
            None,
            None,
            None,
        )


class _FusedUSkipRMSNormAdaLNPackedFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        skip_z: torch.Tensor,
        gate: torch.Tensor,
        is_vis_u8: torch.Tensor,
        norm_w: torch.Tensor,
        gamma_b: torch.Tensor,
        beta_b: torch.Tensor,
        cu_seqlens: torch.Tensor,
        batch_idx: torch.Tensor,
        valid_u8: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_out, h_out, rstd = torch.ops.udit.uskip_rmsnorm_adaln_packed_fwd(
            x, skip_z, gate, is_vis_u8, norm_w, gamma_b, beta_b, batch_idx, valid_u8, eps
        )
        ctx.save_for_backward(z_out, skip_z, gate, is_vis_u8, rstd, norm_w, gamma_b, cu_seqlens)
        ctx.beta_dtype = beta_b.dtype
        return z_out, h_out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dz_out: torch.Tensor | None, dh: torch.Tensor | None
    ) -> tuple[Any, ...]:
        if not any(
            (
                ctx.needs_input_grad[0],
                ctx.needs_input_grad[1],
                ctx.needs_input_grad[2],
                ctx.needs_input_grad[4],
                ctx.needs_input_grad[5],
                ctx.needs_input_grad[6],
            )
        ):
            return (None,) * 11
        z_out, skip_z, gate, is_vis_u8, rstd, norm_w, gamma_b, cu_seqlens = ctx.saved_tensors
        dz_t = dz_out if dz_out is not None else torch.zeros_like(z_out)
        dh_t = dh if dh is not None else torch.zeros_like(z_out)
        dx, dskip, dgate, dw, dg, db = torch.ops.udit.uskip_rmsnorm_adaln_packed_bwd(
            dz_t,
            dh_t,
            z_out,
            skip_z,
            gate,
            is_vis_u8,
            rstd,
            norm_w,
            gamma_b,
            cu_seqlens,
            ctx.beta_dtype,
        )
        return (
            dx if ctx.needs_input_grad[0] else None,
            dskip if ctx.needs_input_grad[1] else None,
            dgate if ctx.needs_input_grad[2] else None,
            None,
            dw if ctx.needs_input_grad[4] else None,
            dg if ctx.needs_input_grad[5] else None,
            db if ctx.needs_input_grad[6] else None,
            None,
            None,
            None,
            None,
        )


class _FusedGatedResidualDenseFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        delta: torch.Tensor,
        alpha_b: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.ops.udit.gated_res_dense_fwd(x, delta, alpha_b)
        ctx.save_for_backward(delta, alpha_b)
        ctx.x_dtype = x.dtype
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dout: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        need_dx, need_dd, need_da = ctx.needs_input_grad[:3]
        dx = (dout if dout.dtype == ctx.x_dtype else dout.to(ctx.x_dtype)) if need_dx else None
        if not (need_dd or need_da):
            return dx, None, None
        delta, alpha_b = ctx.saved_tensors
        dd, da = torch.ops.udit.gated_res_dense_bwd(dout, delta, alpha_b)
        return dx, dd if need_dd else None, da if need_da else None


class _FusedGatedResidualBiasDenseFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        delta: torch.Tensor,
        alpha_b: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.ops.udit.gated_res_bias_dense_fwd(x, delta, alpha_b, bias)
        ctx.save_for_backward(delta, alpha_b, bias)
        ctx.x_dtype = x.dtype
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dout: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        need_dx, need_dd, need_da, need_db = ctx.needs_input_grad[:4]
        dx = (dout if dout.dtype == ctx.x_dtype else dout.to(ctx.x_dtype)) if need_dx else None
        if not (need_dd or need_da or need_db):
            return dx, None, None, None
        delta, alpha_b, bias = ctx.saved_tensors
        dd, da, db = torch.ops.udit.gated_res_bias_dense_bwd(dout, delta, alpha_b, bias)
        return (
            dx,
            dd if need_dd else None,
            da if need_da else None,
            db if need_db else None,
        )


class _FusedGatedResidualPackedFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        delta: torch.Tensor,
        alpha_b: torch.Tensor,
        cu_seqlens: torch.Tensor,
        batch_idx: torch.Tensor,
        valid_u8: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.ops.udit.gated_res_packed_fwd(x, delta, alpha_b, batch_idx, valid_u8)
        ctx.save_for_backward(delta, alpha_b, cu_seqlens)
        ctx.x_dtype = x.dtype
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, dout: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None]:
        need_dx, need_dd, need_da = ctx.needs_input_grad[:3]
        dx = (dout if dout.dtype == ctx.x_dtype else dout.to(ctx.x_dtype)) if need_dx else None
        if not (need_dd or need_da):
            return dx, None, None, None, None, None
        delta, alpha_b, cu_seqlens = ctx.saved_tensors
        dd, da = torch.ops.udit.gated_res_packed_bwd(dout, delta, alpha_b, cu_seqlens)
        return dx, dd if need_dd else None, da if need_da else None, None, None, None


class _FusedQKVQKNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        qkv: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        n_heads: int,
        d_head: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkvc = qkv.contiguous()
        q_out, k_out, q_rstd, k_rstd = torch.ops.udit.qkv_qk_norm_rope_fwd(
            qkvc, q_norm, k_norm, cos, sin, n_heads, d_head, eps
        )
        v_view = qkvc.view(qkvc.shape[0], 3, n_heads, d_head)[:, 2, :, :]
        ctx.save_for_backward(qkvc, q_rstd, k_rstd, q_norm, k_norm, cos, sin)
        ctx.n_heads = n_heads
        ctx.d_head = d_head
        return q_out, k_out, v_view

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        dq: torch.Tensor | None,
        dk: torch.Tensor | None,
        dv: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
    ]:
        if not any(ctx.needs_input_grad[:3]):
            return None, None, None, None, None, None, None, None
        qkv, q_rstd, k_rstd, q_norm, k_norm, cos, sin = ctx.saved_tensors
        zero_shape = (qkv.shape[0], ctx.n_heads, ctx.d_head)
        dq_t = dq if dq is not None else torch.zeros(zero_shape, device=qkv.device, dtype=qkv.dtype)
        dk_t = dk if dk is not None else torch.zeros(zero_shape, device=qkv.device, dtype=qkv.dtype)
        dv_t = dv if dv is not None else torch.zeros(zero_shape, device=qkv.device, dtype=qkv.dtype)
        dqkv, dqw, dkw = torch.ops.udit.qkv_qk_norm_rope_bwd(
            dq_t, dk_t, dv_t, qkv, q_rstd, k_rstd, q_norm, k_norm, cos, sin, ctx.n_heads, ctx.d_head
        )
        return (
            dqkv if ctx.needs_input_grad[0] else None,
            dqw if ctx.needs_input_grad[1] else None,
            dkw if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
        )


def zero_trailing_rows_(t: torch.Tensor, cu_seqlens: torch.Tensor) -> None:
    """Zero trailing rows `[cu_seqlens[-1], T_buf)` of contiguous `[T_buf, ...]` in-place."""
    t_buf = int(t.shape[0])
    d = int(t.numel() // max(1, t_buf))
    b = int(cu_seqlens.shape[0]) - 1
    if _HAS_TRITON and t.is_cuda and t.is_contiguous() and 0 < d <= 2048:
        block_d = 128 if d <= 128 else (512 if d <= 512 else (1024 if d <= 1024 else 2048))
        nw = 8 if block_d == 2048 else 4
        _zero_trailing_1_kernel[(64,)](
            t, cu_seqlens.contiguous(), b, t_buf, d, BLOCK_D=block_d, num_warps=nw
        )
        return
    valid = (torch.arange(t_buf, device=t.device, dtype=torch.int32) < cu_seqlens[-1]).view(
        t_buf, *([1] * (t.ndim - 1))
    )
    t.masked_fill_(~valid, 0)


def zero_trailing_out_lse_(out: torch.Tensor, lse: torch.Tensor, cu_seqlens: torch.Tensor) -> None:
    """Zero trailing slots `[cu_seqlens[-1], T_buf)` of `out [T_buf, H, d]` & `lse [H, T_buf]`."""
    t_buf = int(out.shape[0])
    d = int(out.numel() // max(1, t_buf))
    h = int(lse.shape[0])
    b = int(cu_seqlens.shape[0]) - 1
    if (
        _HAS_TRITON
        and out.is_cuda
        and lse.is_cuda
        and out.is_contiguous()
        and 0 < d <= 2048
        and 0 < h <= 64
    ):
        block_d = 128 if d <= 128 else (512 if d <= 512 else (1024 if d <= 1024 else 2048))
        block_h = 16 if h <= 16 else (32 if h <= 32 else 64)
        nw = 8 if block_d == 2048 else 4
        _zero_trailing_out_lse_kernel[(64,)](
            out,
            lse,
            cu_seqlens.contiguous(),
            b,
            t_buf,
            d,
            h,
            int(lse.stride(0)),
            int(lse.stride(1)),
            BLOCK_D=block_d,
            BLOCK_H=block_h,
            num_warps=nw,
        )
        return
    zero_trailing_rows_(out, cu_seqlens)
    lse_valid = torch.arange(t_buf, device=out.device, dtype=torch.int32) < cu_seqlens[-1]
    lse.masked_fill_(~lse_valid.unsqueeze(0), 0.0)


def zero_trailing_qkv_(
    dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor, cu_seqlens: torch.Tensor
) -> None:
    """Zero trailing rows `[cu_seqlens[-1], T_buf)` of contiguous `(dq, dk, dv)` in one pass."""
    t_buf = int(dq.shape[0])
    d = int(dq.numel() // max(1, t_buf))
    b = int(cu_seqlens.shape[0]) - 1
    if (
        _HAS_TRITON
        and dq.is_cuda
        and dk.is_cuda
        and dv.is_cuda
        and dq.shape == dk.shape == dv.shape
        and dq.is_contiguous()
        and dk.is_contiguous()
        and dv.is_contiguous()
        and 0 < d <= 2048
    ):
        block_d = 128 if d <= 128 else (512 if d <= 512 else (1024 if d <= 1024 else 2048))
        nw = 8 if block_d == 2048 else 4
        _zero_trailing_3_kernel[(64,)](
            dq, dk, dv, cu_seqlens.contiguous(), b, t_buf, d, BLOCK_D=block_d, num_warps=nw
        )
        return
    for t in (dq, dk, dv):
        zero_trailing_rows_(t, cu_seqlens)


def fused_qkv_qk_norm_rope_packed(
    qkv: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
    d_head: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute fused per-head QK-RMSNorm + 3D-mRoPE + zero-copy strided V from `[T_buf, 3*D]`."""
    if (
        _HAS_TRITON
        and qkv.is_cuda
        and qkv.numel() > 0
        and d_head == 64
        and n_heads in (2, 4, 8, 16, 32)
    ):
        return _FusedQKVQKNormRopeFn.apply(
            qkv, q_norm, k_norm, cos, sin, n_heads, d_head, float(eps)
        )
    qkvc = qkv.contiguous()
    t_buf = qkvc.shape[0]
    q, k, v = qkvc.view(t_buf, 3, n_heads, d_head).unbind(dim=1)
    qw = q_norm.view(1, n_heads, d_head)
    kw = k_norm.view(1, n_heads, d_head)
    q = F.rms_norm(q, (d_head,), None, eps) * qw
    k = F.rms_norm(k, (d_head,), None, eps) * kw
    cos_b = cos.unsqueeze(1) if cos.ndim == 2 else cos
    sin_b = sin.unsqueeze(1) if sin.ndim == 2 else sin
    qf, kf = q.float(), k.float()
    q = (
        torch.stack(
            [
                qf[..., 0::2] * cos_b - qf[..., 1::2] * sin_b,
                qf[..., 0::2] * sin_b + qf[..., 1::2] * cos_b,
            ],
            dim=-1,
        )
        .flatten(-2)
        .to(qkv.dtype)
    )
    k = (
        torch.stack(
            [
                kf[..., 0::2] * cos_b - kf[..., 1::2] * sin_b,
                kf[..., 0::2] * sin_b + kf[..., 1::2] * cos_b,
            ],
            dim=-1,
        )
        .flatten(-2)
        .to(qkv.dtype)
    )
    return q, k, v


def fused_rmsnorm_adaln(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    gamma_b: torch.Tensor,
    beta_b: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute fused `RMSNorm(x, norm_w, eps) * (1 + gamma_b[:, None]) + beta_b[:, None]`."""
    if _HAS_TRITON and x.is_cuda and x.numel() > 0 and int(norm_w.shape[0]) <= 2048:
        return _FusedRMSNormAdaLNDenseFn.apply(x, norm_w, gamma_b, beta_b, float(eps))
    return F.rms_norm(x, (norm_w.shape[0],), norm_w, eps) * (
        1.0 + gamma_b.unsqueeze(1)
    ) + beta_b.unsqueeze(1)


def fused_rmsnorm_adaln_packed(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    gamma_b: torch.Tensor,
    beta_b: torch.Tensor,
    cu_seqlens: torch.Tensor,
    batch_idx: torch.Tensor,
    valid_u8: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute fused packed RMSNorm + AdaLN operating directly on `[B, D]` mod tensors."""
    if _HAS_TRITON and x.is_cuda and x.numel() > 0 and int(norm_w.shape[0]) <= 2048:
        return _FusedRMSNormAdaLNPackedFn.apply(
            x, norm_w, gamma_b, beta_b, cu_seqlens, batch_idx, valid_u8, float(eps)
        )
    valid_m = valid_u8.bool().unsqueeze(1)
    x_safe = torch.where(valid_m, x, 0.0)
    g = gamma_b.index_select(0, batch_idx)
    b = beta_b.index_select(0, batch_idx)
    out = F.rms_norm(x_safe, (norm_w.shape[0],), norm_w, eps) * (1.0 + g) + b
    return torch.where(valid_m, out, 0.0)


def fused_uskip_rmsnorm_adaln_packed(
    x: torch.Tensor,
    skip_z: torch.Tensor,
    gate: torch.Tensor,
    is_vis_u8: torch.Tensor,
    norm_w: torch.Tensor,
    gamma_b: torch.Tensor,
    beta_b: torch.Tensor,
    cu_seqlens: torch.Tensor,
    batch_idx: torch.Tensor,
    valid_u8: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fused U-Skip injection + packed RMSNorm + AdaLN returning `(z_new, h)`."""
    if _HAS_TRITON and x.is_cuda and x.numel() > 0 and int(norm_w.shape[0]) <= 2048:
        return _FusedUSkipRMSNormAdaLNPackedFn.apply(
            x,
            skip_z,
            gate,
            is_vis_u8,
            norm_w,
            gamma_b,
            beta_b,
            cu_seqlens,
            batch_idx,
            valid_u8,
            float(eps),
        )
    is_vis_f = is_vis_u8.to(x.dtype).unsqueeze(1)
    z_new = x + (gate.view(1, -1) * skip_z) * is_vis_f
    h = fused_rmsnorm_adaln_packed(
        z_new, norm_w, gamma_b, beta_b, cu_seqlens, batch_idx, valid_u8, eps
    )
    return z_new, h


def fused_gated_residual(
    x: torch.Tensor,
    delta: torch.Tensor,
    alpha_b: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute fused `x + alpha_b[:, None] * (delta + bias)` with zero-copy `dx` in backward."""
    if _HAS_TRITON and x.is_cuda and x.numel() > 0 and int(alpha_b.shape[1]) <= 2048:
        if bias is not None:
            return _FusedGatedResidualBiasDenseFn.apply(x, delta, alpha_b, bias)
        return _FusedGatedResidualDenseFn.apply(x, delta, alpha_b)
    d_eff = (delta + bias) if bias is not None else delta
    return x + alpha_b.unsqueeze(1) * d_eff


def fused_gated_residual_packed(
    x: torch.Tensor,
    delta: torch.Tensor,
    alpha_b: torch.Tensor,
    cu_seqlens: torch.Tensor,
    batch_idx: torch.Tensor,
    valid_u8: torch.Tensor,
) -> torch.Tensor:
    """Compute fused packed `x + alpha_b[batch_idx] * delta` with zero-copy `dx` in backward."""
    if _HAS_TRITON and x.is_cuda and x.numel() > 0 and int(alpha_b.shape[1]) <= 2048:
        return _FusedGatedResidualPackedFn.apply(x, delta, alpha_b, cu_seqlens, batch_idx, valid_u8)
    valid_m = valid_u8.bool().unsqueeze(1)
    delta_safe = torch.where(valid_m, delta, 0.0)
    return torch.where(valid_m, x + alpha_b.index_select(0, batch_idx) * delta_safe, x)


@torch.library.custom_op("udit::ensure_fp8_weight", mutates_args=("meta",))
def _ensure_fp8_weight_op(
    weight: torch.Tensor,
    w_fp8: torch.Tensor,
    w_fp8_t: torch.Tensor | None,
    w_scale: torch.Tensor,
    meta: torch.Tensor,
) -> torch.Tensor:
    """Sync cached FP8 weight buffers inside `torch.compile` without Dynamo version guards.

    Note: Only `meta` is listed in `mutates_args` intentionally; listing `w_fp8` causes
    `auto_functionalized_v2` to clone `w_fp8` on every forward (because `w_fp8` is saved for
    backward), adding ~370 MiB VRAM & HBM copies on U-DiT-0.4B. Returning `w_scale.clone()`
    enforces `ensure_fp8_weight -> _scaled_mm` ordering for normal forward passes (weights must
    not be mutated in-place between two calls to the same linear inside one compiled graph).
    """
    if not weight.is_cuda or not w_fp8.is_cuda:
        return w_scale.clone()
    is_inf = weight.is_inference()
    cur_ptr = int(weight.data_ptr()) & 0x7FFF_FFFF_FFFF_FFFF
    cur_ver = -2 if is_inf else int(weight._version)
    if (
        not is_inf
        and int(meta[0].item()) == 1
        and int(meta[1].item()) == cur_ptr
        and int(meta[2].item()) == cur_ver
    ):
        return w_scale.clone()
    w_det = weight.detach()
    if _HAS_TRITON:
        if w_fp8_t is not None:
            _quant_fp8_e4m3_dual_into(w_det, w_fp8, w_fp8_t, w_scale)
        else:
            _quant_fp8_e4m3_row_into(w_det, w_fp8, w_scale)
    else:
        q, s = _quant_fp8_e4m3_row_eager(w_det)
        w_fp8.copy_(q)
        if w_fp8_t is not None:
            w_fp8_t.copy_(q.t().contiguous())
        w_scale.copy_(s)
    if is_inf:
        # Inference tensors have no version counter; never mark cached meta valid.
        meta.zero_()
    else:
        meta[0] = 1
        meta[1] = cur_ptr
        meta[2] = cur_ver
    return w_scale.clone()


@_ensure_fp8_weight_op.register_fake
def _(
    weight: torch.Tensor,
    w_fp8: torch.Tensor,
    w_fp8_t: torch.Tensor | None,
    w_scale: torch.Tensor,
    meta: torch.Tensor,
) -> torch.Tensor:
    del weight, w_fp8, w_fp8_t, meta
    return torch.empty_like(w_scale)


@torch.library.custom_op("udit::ensure_mxfp8_weight", mutates_args=("meta",))
def _ensure_mxfp8_weight_op(
    weight: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    w_fp8_t: torch.Tensor | None,
    w_sf_t: torch.Tensor | None,
    meta: torch.Tensor,
) -> torch.Tensor:
    """Sync cached MXFP8 weight + swizzled scales inside `torch.compile` with 0 recompiles."""
    if not weight.is_cuda or not w_fp8.is_cuda:
        return w_sf.clone()
    is_inf = weight.is_inference()
    cur_ptr = int(weight.data_ptr()) & 0x7FFF_FFFF_FFFF_FFFF
    cur_ver = -2 if is_inf else int(weight._version)
    if (
        not is_inf
        and int(meta[0].item()) == 1
        and int(meta[1].item()) == cur_ptr
        and int(meta[2].item()) == cur_ver
    ):
        return w_sf.clone()
    w_det = weight.detach()
    if _HAS_TRITON:
        if w_fp8_t is not None and w_sf_t is not None:
            _quant_mxfp8_dual_into(w_det, w_fp8, w_sf, w_fp8_t, w_sf_t)
        else:
            _quant_mxfp8_row_into(w_det, w_fp8, w_sf)
    if is_inf:
        meta.zero_()
    else:
        meta[0] = 1
        meta[1] = cur_ptr
        meta[2] = cur_ver
    return w_sf.clone()


@_ensure_mxfp8_weight_op.register_fake
def _(
    weight: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    w_fp8_t: torch.Tensor | None,
    w_sf_t: torch.Tensor | None,
    meta: torch.Tensor,
) -> torch.Tensor:
    del weight, w_fp8, w_fp8_t, w_sf_t, meta
    return torch.empty_like(w_sf)


def fp8_linear_forward(mod: nn.Linear, x: torch.Tensor, *, presynced: bool = False) -> torch.Tensor:
    """Execute `mod(x)`, bypassing compiled weight sync when parent already synced."""
    if (
        presynced
        and isinstance(mod, FastFP8Linear)
        and mod.training
        and mod._fp8_dims_ok
        and mod.weight.is_cuda
        and _HAS_TRITON
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.numel() > 0
    ):
        if mod._use_mxfp8() and mod._w_sf is not None:
            return _FastMXFP8LinearFn.apply(
                x,
                mod.weight,
                mod.bias,
                mod._w_fp8,
                mod._w_sf,
                mod._w_fp8_t,
                mod._w_sf_t,
                mod._direct_grad_buf,
                mod._direct_beta_flag,
            )
        return _FastFP8LinearFn.apply(
            x, mod.weight, mod.bias, mod._w_fp8, mod._w_fp8_t, mod._w_scale
        )
    return mod(x)


def fused_convnext_fp8_mlp_and_residual(
    x: torch.Tensor,
    h: torch.Tensor,
    pw1: nn.Linear,
    pw2: nn.Linear,
    alpha_b: torch.Tensor,
    *,
    presynced: bool = False,
) -> torch.Tensor:
    """Execute `x + alpha_b * pw2(F.gelu(pw1(h)))`, fusing `pw2.bias` into gated residual."""
    if (
        isinstance(pw1, FastFP8Linear)
        and isinstance(pw2, FastFP8Linear)
        and pw1.training
        and pw2.training
        and pw1._fp8_dims_ok
        and pw2._fp8_dims_ok
        and pw1.weight.is_cuda
        and pw2.weight.is_cuda
        and _HAS_TRITON
        and h.is_cuda
        and h.dtype == torch.bfloat16
        and h.numel() > 0
        and pw1.bias is not None
    ):
        if (
            pw1._use_mxfp8()
            and pw2._use_mxfp8()
            and pw1._w_sf is not None
            and pw2._w_sf is not None
        ):
            w1_sf = pw1._w_sf if presynced else pw1.ensure_mxfp8_weight()
            w2_sf = pw2._w_sf if presynced else pw2.ensure_mxfp8_weight()
            mlp_no_b2 = _FusedConvNeXtMXFP8MLPNoB2Fn.apply(
                h,
                pw1.weight,
                pw1.bias,
                pw1._w_fp8,
                w1_sf,
                pw1._w_fp8_t,
                pw1._w_sf_t,
                pw1._direct_grad_buf,
                pw1._direct_beta_flag,
                pw2.weight,
                pw2._w_fp8,
                w2_sf,
                pw2._w_fp8_t,
                pw2._w_sf_t,
                pw2._direct_grad_buf,
                pw2._direct_beta_flag,
            )
            return fused_gated_residual(x, mlp_no_b2, alpha_b, pw2.bias)
        w1_scale = pw1._w_scale if presynced else pw1.ensure_fp8_weight()
        w2_scale = pw2._w_scale if presynced else pw2.ensure_fp8_weight()
        mlp_no_b2 = _FusedConvNeXtFP8MLPNoB2Fn.apply(
            h,
            pw1.weight,
            pw1.bias,
            pw1._w_fp8,
            pw1._w_fp8_t,
            w1_scale,
            pw2.weight,
            pw2._w_fp8,
            pw2._w_fp8_t,
            w2_scale,
        )
        return fused_gated_residual(x, mlp_no_b2, alpha_b, pw2.bias)
    mlp_out = pw2(F.gelu(pw1(h)))
    return fused_gated_residual(x, mlp_out, alpha_b, None)


def fused_convnext_fp8_mlp(
    h: torch.Tensor, pw1: nn.Linear, pw2: nn.Linear, *, presynced: bool = False
) -> torch.Tensor:
    """Execute `pw2(F.gelu(pw1(h)))`, using fused Triton+FP8/MXFP8 kernels when eligible."""
    if (
        isinstance(pw1, FastFP8Linear)
        and isinstance(pw2, FastFP8Linear)
        and pw1.training
        and pw2.training
        and pw1._fp8_dims_ok
        and pw2._fp8_dims_ok
        and pw1.weight.is_cuda
        and pw2.weight.is_cuda
        and _HAS_TRITON
        and h.is_cuda
        and h.dtype == torch.bfloat16
        and h.numel() > 0
        and pw1.bias is not None
    ):
        if (
            pw1._use_mxfp8()
            and pw2._use_mxfp8()
            and pw1._w_sf is not None
            and pw2._w_sf is not None
        ):
            w1_sf = pw1._w_sf if presynced else pw1.ensure_mxfp8_weight()
            w2_sf = pw2._w_sf if presynced else pw2.ensure_mxfp8_weight()
            out = _FusedConvNeXtMXFP8MLPNoB2Fn.apply(
                h,
                pw1.weight,
                pw1.bias,
                pw1._w_fp8,
                w1_sf,
                pw1._w_fp8_t,
                pw1._w_sf_t,
                pw1._direct_grad_buf,
                pw1._direct_beta_flag,
                pw2.weight,
                pw2._w_fp8,
                w2_sf,
                pw2._w_fp8_t,
                pw2._w_sf_t,
                pw2._direct_grad_buf,
                pw2._direct_beta_flag,
            )
            return (out + pw2.bias) if pw2.bias is not None else out
        w1_scale = pw1._w_scale if presynced else pw1.ensure_fp8_weight()
        w2_scale = pw2._w_scale if presynced else pw2.ensure_fp8_weight()
        out = _FusedConvNeXtFP8MLPNoB2Fn.apply(
            h,
            pw1.weight,
            pw1.bias,
            pw1._w_fp8,
            pw1._w_fp8_t,
            w1_scale,
            pw2.weight,
            pw2._w_fp8,
            pw2._w_fp8_t,
            w2_scale,
        )
        return (out + pw2.bias) if pw2.bias is not None else out
    return pw2(F.gelu(pw1(h)))


def fused_swiglu_fp8_mlp(
    h: torch.Tensor, w_gate_up: nn.Linear, w_down: nn.Linear, *, presynced: bool = False
) -> torch.Tensor:
    """Execute `w_down(F.silu(gate) * up)`, using fused Triton+FP8/MXFP8 kernels when eligible."""
    if (
        isinstance(w_gate_up, FastFP8Linear)
        and isinstance(w_down, FastFP8Linear)
        and w_gate_up.training
        and w_down.training
        and w_gate_up._fp8_dims_ok
        and w_down._fp8_dims_ok
        and w_gate_up.weight.is_cuda
        and w_down.weight.is_cuda
        and _HAS_TRITON
        and h.is_cuda
        and h.dtype == torch.bfloat16
        and h.numel() > 0
        and w_gate_up.bias is None
        and w_down.bias is None
    ):
        if (
            w_gate_up._use_mxfp8()
            and w_down._use_mxfp8()
            and w_gate_up._w_sf is not None
            and w_down._w_sf is not None
        ):
            w_gu_sf = w_gate_up._w_sf if presynced else w_gate_up.ensure_mxfp8_weight()
            w_dn_sf = w_down._w_sf if presynced else w_down.ensure_mxfp8_weight()
            return _FusedSwiGLUMXFP8MLPFn.apply(
                h,
                w_gate_up.weight,
                w_gate_up._w_fp8,
                w_gu_sf,
                w_gate_up._w_fp8_t,
                w_gate_up._w_sf_t,
                w_gate_up._direct_grad_buf,
                w_gate_up._direct_beta_flag,
                w_down.weight,
                w_down._w_fp8,
                w_dn_sf,
                w_down._w_fp8_t,
                w_down._w_sf_t,
                w_down._direct_grad_buf,
                w_down._direct_beta_flag,
            )
        w_gu_scale = w_gate_up._w_scale if presynced else w_gate_up.ensure_fp8_weight()
        w_dn_scale = w_down._w_scale if presynced else w_down.ensure_fp8_weight()
        return _FusedSwiGLUFP8MLPFn.apply(
            h,
            w_gate_up.weight,
            w_gate_up._w_fp8,
            w_gate_up._w_fp8_t,
            w_gu_scale,
            w_down.weight,
            w_down._w_fp8,
            w_down._w_fp8_t,
            w_dn_scale,
        )
    gate, up = w_gate_up(h).chunk(2, dim=-1)
    return w_down(F.silu(gate) * up)


class FastFP8Linear(nn.Linear):
    """Drop-in `nn.Linear` wrapper using cached per-step MXFP8 (sm_120) or FP8 weights.

    Falls back to exact `F.linear` during `eval()`, on CPU, or for non-BF16 inputs, preventing
    stale quantized weight usage during validation or EMA weight swaps.
    """

    _w_fp8: torch.Tensor
    _w_fp8_t: torch.Tensor | None
    _w_scale: torch.Tensor
    _w_sf: torch.Tensor | None
    _w_sf_t: torch.Tensor | None
    _w_fp8_meta: torch.Tensor

    def __init__(self, orig: nn.Linear, *, cache_transposed: bool = False) -> None:
        super().__init__(
            orig.in_features,
            orig.out_features,
            bias=(orig.bias is not None),
            device=orig.weight.device,
            dtype=orig.weight.dtype,
        )
        # Share parameter objects directly to preserve optimizer routing & metadata attributes.
        self.weight = orig.weight
        self.bias = orig.bias
        self._cache_transposed = bool(cache_transposed)
        self._fp8_dims_ok = (self.in_features % 16 == 0) and (self.out_features % 16 == 0)
        self._mxfp8_dims_ok = (self.in_features % 128 == 0) and (self.out_features % 128 == 0)
        self._cached_valid: bool = False
        self._cached_ptr: int = 0
        self._cached_ver: int = -1
        self._direct_grad_buf: torch.Tensor | None = None
        self._direct_beta_flag: torch.Tensor | None = None
        with torch.inference_mode(False):
            self.register_buffer(
                "_w_fp8",
                torch.zeros(
                    orig.weight.shape, device=orig.weight.device, dtype=torch.float8_e4m3fn
                ),
                persistent=False,
            )
            if self._cache_transposed:
                self.register_buffer(
                    "_w_fp8_t",
                    torch.zeros(
                        (orig.in_features, orig.out_features),
                        device=orig.weight.device,
                        dtype=torch.float8_e4m3fn,
                    ),
                    persistent=False,
                )
            else:
                self._w_fp8_t = None
            self.register_buffer(
                "_w_scale",
                torch.ones((), device=orig.weight.device, dtype=torch.float32),
                persistent=False,
            )
            if self._mxfp8_dims_ok:
                self.register_buffer(
                    "_w_sf",
                    torch.full(
                        (orig.out_features * (orig.in_features // 32),),
                        127,
                        device=orig.weight.device,
                        dtype=torch.uint8,
                    ),
                    persistent=False,
                )
                if self._cache_transposed:
                    self.register_buffer(
                        "_w_sf_t",
                        torch.full(
                            (orig.in_features * (orig.out_features // 32),),
                            127,
                            device=orig.weight.device,
                            dtype=torch.uint8,
                        ),
                        persistent=False,
                    )
                else:
                    self._w_sf_t = None
            else:
                self._w_sf = None
                self._w_sf_t = None
            # CPU metadata `[valid, weight_data_ptr, weight_version]` shared by eager & compile.
            self.register_buffer(
                "_w_fp8_meta",
                torch.zeros((3,), device="cpu", dtype=torch.int64),
                persistent=False,
            )
        self.refresh_fp8_weight()

    def _use_mxfp8(self) -> bool:
        """Return True if this layer should execute Blackwell native MXFP8 (`VEC32_UE8M0`)."""
        return self._mxfp8_dims_ok and is_sm120_mxfp8_available()

    def _ensure_fp8_buffer_specs(self) -> None:
        """Ensure FP8/MXFP8 cache buffers match `self.weight.device`, shape, and fixed dtypes."""
        dev = self.weight.device
        with torch.inference_mode(False):
            if (
                self._w_fp8.device != dev
                or self._w_fp8.dtype != torch.float8_e4m3fn
                or self._w_fp8.shape != self.weight.shape
                or self._w_fp8.is_inference()
            ):
                self._w_fp8 = torch.zeros(self.weight.shape, device=dev, dtype=torch.float8_e4m3fn)
            if self._cache_transposed:
                t_shape = (self.in_features, self.out_features)
                if (
                    self._w_fp8_t is None
                    or self._w_fp8_t.device != dev
                    or self._w_fp8_t.dtype != torch.float8_e4m3fn
                    or self._w_fp8_t.shape != t_shape
                    or self._w_fp8_t.is_inference()
                ):
                    self._w_fp8_t = torch.zeros(t_shape, device=dev, dtype=torch.float8_e4m3fn)
            if (
                self._w_scale.device != dev
                or self._w_scale.dtype != torch.float32
                or self._w_scale.is_inference()
            ):
                self._w_scale = torch.ones((), device=dev, dtype=torch.float32)
            if self._mxfp8_dims_ok:
                sf_shape = (self.out_features * (self.in_features // 32),)
                if (
                    self._w_sf is None
                    or self._w_sf.device != dev
                    or self._w_sf.dtype != torch.uint8
                    or self._w_sf.shape != sf_shape
                    or self._w_sf.is_inference()
                ):
                    self._w_sf = torch.full(sf_shape, 127, device=dev, dtype=torch.uint8)
                if self._cache_transposed:
                    sft_shape = (self.in_features * (self.out_features // 32),)
                    if (
                        self._w_sf_t is None
                        or self._w_sf_t.device != dev
                        or self._w_sf_t.dtype != torch.uint8
                        or self._w_sf_t.shape != sft_shape
                        or self._w_sf_t.is_inference()
                    ):
                        self._w_sf_t = torch.full(sft_shape, 127, device=dev, dtype=torch.uint8)
            if (
                self._w_fp8_meta.device.type != "cpu"
                or self._w_fp8_meta.dtype != torch.int64
                or self._w_fp8_meta.shape != (3,)
                or self._w_fp8_meta.is_inference()
            ):
                self._w_fp8_meta = torch.zeros((3,), device="cpu", dtype=torch.int64)

    def _invalidate_fp8_meta(self) -> None:
        self._cached_valid = False
        self._cached_ptr = 0
        self._cached_ver = -1
        with torch.inference_mode(False):
            if (
                self._w_fp8_meta.device.type != "cpu"
                or self._w_fp8_meta.dtype != torch.int64
                or self._w_fp8_meta.shape != (3,)
                or self._w_fp8_meta.is_inference()
            ):
                self._w_fp8_meta = torch.zeros((3,), device="cpu", dtype=torch.int64)
            else:
                self._w_fp8_meta.zero_()

    def _apply(self, fn: Any, recurse: bool = True) -> FastFP8Linear:
        """Preserve FP8/MXFP8 buffer dtypes across `.to()`/`.bfloat16()` and refresh on CUDA."""
        bufs = self._buffers
        self._buffers = {}
        try:
            super()._apply(fn, recurse=recurse)
        finally:
            self._buffers = bufs
        self._ensure_fp8_buffer_specs()
        self._invalidate_fp8_meta()
        if self.weight.is_cuda:
            self.refresh_fp8_weight()
        return self

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._invalidate_fp8_meta()
        if self.weight.is_cuda:
            self.refresh_fp8_weight()

    def train(self, mode: bool = True) -> FastFP8Linear:
        """Invalidate FP8 cache on `eval() -> train()` transitions so `.data` edits refresh."""
        was_training = self.training
        super().train(mode)
        if mode and not was_training:
            self._invalidate_fp8_meta()
        return self

    @torch.no_grad()
    def refresh_fp8_weight(self) -> None:
        """Re-quantize the cached FP8/MXFP8 weight buffer(s) in-place after step or load."""
        if not self.weight.is_cuda:
            self._invalidate_fp8_meta()
            return
        self._ensure_fp8_buffer_specs()
        w_det = self.weight.detach()
        if _HAS_TRITON and self._use_mxfp8() and self._w_sf is not None:
            if self._w_fp8_t is not None and self._w_sf_t is not None:
                _quant_mxfp8_dual_into(w_det, self._w_fp8, self._w_sf, self._w_fp8_t, self._w_sf_t)
            else:
                _quant_mxfp8_row_into(w_det, self._w_fp8, self._w_sf)
        elif _HAS_TRITON:
            if self._w_fp8_t is not None:
                _quant_fp8_e4m3_dual_into(w_det, self._w_fp8, self._w_fp8_t, self._w_scale)
            else:
                _quant_fp8_e4m3_row_into(w_det, self._w_fp8, self._w_scale)
        else:
            q, s = _quant_fp8_e4m3_row_eager(w_det)
            self._w_fp8.copy_(q)
            if self._w_fp8_t is not None:
                self._w_fp8_t.copy_(q.t().contiguous())
            self._w_scale.copy_(s)
        with torch.inference_mode(False):
            if self.weight.is_inference():
                self._cached_valid = False
                self._cached_ptr = 0
                self._cached_ver = -1
                self._w_fp8_meta.zero_()
            else:
                cur_ptr = int(self.weight.data_ptr()) & 0x7FFF_FFFF_FFFF_FFFF
                cur_ver = int(self.weight._version)
                self._cached_valid = True
                self._cached_ptr = cur_ptr
                self._cached_ver = cur_ver
                self._w_fp8_meta[0] = 1
                self._w_fp8_meta[1] = cur_ptr
                self._w_fp8_meta[2] = cur_ver

    def ensure_fp8_weight(self) -> torch.Tensor:
        """Ensure cached FP8 weights match master weight and return the active `w_scale` tensor."""
        if torch.compiler.is_compiling():
            return torch.ops.udit.ensure_fp8_weight(
                self.weight.detach(),
                self._w_fp8,
                self._w_fp8_t,
                self._w_scale,
                self._w_fp8_meta,
            )
        if self.weight.is_inference():
            self.refresh_fp8_weight()
            return self._w_scale
        cur_ptr = int(self.weight.data_ptr()) & 0x7FFF_FFFF_FFFF_FFFF
        cur_ver = int(self.weight._version)
        if not self._cached_valid or self._cached_ptr != cur_ptr or self._cached_ver != cur_ver:
            self.refresh_fp8_weight()
        return self._w_scale

    def ensure_mxfp8_weight(self) -> torch.Tensor:
        """Ensure cached MXFP8 weights match master weight and return the active `w_sf` tensor."""
        assert self._w_sf is not None
        if torch.compiler.is_compiling():
            return torch.ops.udit.ensure_mxfp8_weight(
                self.weight.detach(),
                self._w_fp8,
                self._w_sf,
                self._w_fp8_t,
                self._w_sf_t,
                self._w_fp8_meta,
            )
        if self.weight.is_inference():
            self.refresh_fp8_weight()
            return self._w_sf
        cur_ptr = int(self.weight.data_ptr()) & 0x7FFF_FFFF_FFFF_FFFF
        cur_ver = int(self.weight._version)
        if not self._cached_valid or self._cached_ptr != cur_ptr or self._cached_ver != cur_ver:
            self.refresh_fp8_weight()
        return self._w_sf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.training
            and self._fp8_dims_ok
            and self.weight.is_cuda
            and _HAS_TRITON
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.numel() > 0
        ):
            if self._use_mxfp8() and self._w_sf is not None:
                w_sf = self.ensure_mxfp8_weight()
                return _FastMXFP8LinearFn.apply(
                    x,
                    self.weight,
                    self.bias,
                    self._w_fp8,
                    w_sf,
                    self._w_fp8_t,
                    self._w_sf_t,
                    self._direct_grad_buf,
                    self._direct_beta_flag,
                )
            w_scale = self.ensure_fp8_weight()
            return _FastFP8LinearFn.apply(
                x, self.weight, self.bias, self._w_fp8, self._w_fp8_t, w_scale
            )
        return F.linear(x, self.weight, self.bias)


def is_fp8_linear_eligible(name: str, mod: nn.Module) -> bool:
    """Return True if `mod` is an `nn.Linear` matching U-DiT FP8 size and alignment criteria."""
    if isinstance(mod, FastFP8Linear) or not isinstance(mod, nn.Linear):
        return False
    if not name.startswith(FP8_LINEAR_PREFIXES):
        return False
    return (
        mod.in_features >= 512
        and mod.out_features >= 512
        and (mod.in_features % 16) == 0
        and (mod.out_features % 16) == 0
    )


def enable_fp8_linear(model: nn.Module) -> list[FastFP8Linear]:
    """Replace eligible `nn.Linear` layers in `model` with `FastFP8Linear` idempotently."""
    fp8_mods: list[FastFP8Linear] = []
    replacements: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, FastFP8Linear):
            fp8_mods.append(mod)
        elif is_fp8_linear_eligible(name, mod):
            replacements.append((name, mod))

    for name, mod in replacements:
        parts = name.split(".")
        parent: nn.Module = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        cache_t = name.startswith(_CACHE_TRANSPOSED_PREFIXES)
        wrapped = FastFP8Linear(mod, cache_transposed=cache_t)
        setattr(parent, parts[-1], wrapped)
        fp8_mods.append(wrapped)

    if fp8_mods and not _HAS_TRITON:
        logger.warning("Triton is unavailable; FastFP8Linear will fall back to F.linear.")
    model._fp8_linears = fp8_mods  # type: ignore[assignment]
    return fp8_mods


def refresh_fp8_weights(model: nn.Module) -> None:
    """Refresh all cached FP8 weight buffers on `FastFP8Linear` submodules in `model`."""
    cached = getattr(model, "_fp8_linears", None)
    if cached is not None:
        for mod in cached:
            mod.refresh_fp8_weight()
        return
    for mod in model.modules():
        if isinstance(mod, FastFP8Linear):
            mod.refresh_fp8_weight()
