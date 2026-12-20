"""Triton-quantized Hybrid FP8 (`E4M3FN` fwd, `E5M2` bwd) Linear layer for Blackwell/Ada/Hopper.

Keeps master parameters in BF16 (preserving `state_dict` keys, optimizer routing metadata, and
exact BF16/FP32 evaluation semantics), while accelerating forward and backward GEMMs via
`torch._scaled_mm` with cached per-step FP8 weights and fused dual (row-major + transposed)
activation (`float8_e4m3fn`) and grad-output (`float8_e5m2`) quantization.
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

_FP8_E4M3_MAX = 448.0
_FP8_E5M2_MAX = 57344.0
_FP8_MIN_SCALE = 1e-30
FP8_LINEAR_PREFIXES = ("dit_blocks.", "enc_conv.", "dec_conv.", "up_conv", "skip_conv")


def _select_block_size(n_elements: int) -> int:
    if n_elements > 1024 * 4096:
        return 16384
    if n_elements > 512 * 4096:
        return 8192
    return 4096


if _HAS_TRITON:

    @triton.jit
    def _amax_stage1_kernel(
        x_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.max(tl.abs(x), axis=0)
        tl.store(out_ptr + pid, m)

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
        boffs = tl.arange(0, MAX_BLOCKS)
        bmask = boffs < n_blocks
        amax = tl.max(tl.load(amax_ptr + boffs, mask=bmask, other=0.0), axis=0)
        has_nz = amax > 0.0
        scale = tl.where(has_nz, tl.maximum(amax / 448.0, 1e-30), 1.0)
        inv_scale = tl.where(has_nz, 1.0 / scale, 0.0)

        pid = tl.program_id(0)
        if pid == 0:
            tl.store(scale_ptr, scale)

        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_ptr + offs, q, mask=mask)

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
        boffs = tl.arange(0, MAX_BLOCKS)
        bmask = boffs < n_blocks
        amax = tl.max(tl.load(amax_ptr + boffs, mask=bmask, other=0.0), axis=0)
        has_nz = amax > 0.0
        scale = tl.where(has_nz, tl.maximum(amax / fp8_max, 1e-30), 1.0)
        inv_scale = tl.where(has_nz, 1.0 / scale, 0.0)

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
        scaled = tl.clamp(x * inv_scale, -fp8_max, fp8_max)
        q = scaled.to(tl.float8e5) if IS_E5M2 else scaled.to(tl.float8e4nv)

        row_mask = in_mpad[:, None] & in_n[None, :]
        tl.store(q_row_ptr + rm[:, None] * K + rn[None, :], q, mask=row_mask)

        # Write transposed [K, M_pad] contiguous tile.
        t_mask = in_n[:, None] & in_mpad[None, :]
        tl.store(q_t_ptr + rn[:, None] * M_pad + rm[None, :], tl.trans(q), mask=t_mask)

    def _quant_fp8_e4m3_row_into(x: torch.Tensor, out: torch.Tensor, scale: torch.Tensor) -> None:
        """Quantize `x` directly into pre-allocated `out` (`float8_e4m3fn`) and `scale` buffers."""
        xc = x.contiguous()
        n = int(xc.numel())
        block = _select_block_size(n)
        n_blocks = max(1, (n + block - 1) // block)
        max_b = max(32, min(1024, 1 << (n_blocks - 1).bit_length()))
        partial = torch.empty((n_blocks,), device=xc.device, dtype=torch.float32)
        _amax_stage1_kernel[(n_blocks,)](xc, partial, n, BLOCK_SIZE=block, num_warps=8)
        _quant_e4m3_row_kernel[(n_blocks,)](
            xc,
            partial,
            n_blocks,
            out,
            scale,
            n,
            BLOCK_SIZE=block,
            MAX_BLOCKS=max_b,
            num_warps=8,
        )

    @torch.library.custom_op("udit::quant_fp8_e4m3_row", mutates_args=())
    def quant_fp8_e4m3_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize a tensor to contiguous `float8_e4m3fn` with dynamic per-tensor scale."""
        out = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((), device=x.device, dtype=torch.float32)
        _quant_fp8_e4m3_row_into(x, out, scale)
        return out, scale

    @quant_fp8_e4m3_row.register_fake
    def _(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((), device=x.device, dtype=torch.float32),
        )

    def _launch_quant_fp8_dual(
        x: torch.Tensor, *, is_e5m2: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xc = x.contiguous()
        m, k = int(xc.shape[0]), int(xc.shape[1])
        m_pad = (m + 15) & ~15
        n = m * k
        block = _select_block_size(n)
        n_blocks = max(1, (n + block - 1) // block)
        max_b = max(32, min(1024, 1 << (n_blocks - 1).bit_length()))
        partial = torch.empty((n_blocks,), device=xc.device, dtype=torch.float32)
        _amax_stage1_kernel[(n_blocks,)](xc, partial, n, BLOCK_SIZE=block, num_warps=8)

        out_dtype = torch.float8_e5m2 if is_e5m2 else torch.float8_e4m3fn
        q_row = torch.empty((m_pad, k), device=xc.device, dtype=out_dtype)
        q_t = torch.empty((k, m_pad), device=xc.device, dtype=out_dtype)
        scale = torch.empty((), device=xc.device, dtype=torch.float32)

        bm, bn = 64, 64
        num_warps = 8 if n >= 8_388_608 else 4
        grid = ((m_pad + bm - 1) // bm, (k + bn - 1) // bn)
        _quant_fp8_dual_kernel[grid](
            xc,
            partial,
            n_blocks,
            q_row,
            q_t,
            scale,
            m,
            m_pad,
            k,
            BM=bm,
            BN=bn,
            MAX_BLOCKS=max_b,
            IS_E5M2=is_e5m2,
            num_warps=num_warps,
        )
        return q_row, q_t, scale

    @torch.library.custom_op("udit::quant_fp8_e4m3_dual", mutates_args=())
    def quant_fp8_e4m3_dual(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize 2D `[M, K]` to row-major `[M_pad, K]` and transposed `[K, M_pad]` E4M3FN."""
        return _launch_quant_fp8_dual(x, is_e5m2=False)

    @quant_fp8_e4m3_dual.register_fake
    def _(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m, k = x.shape[0], x.shape[1]
        m_pad = ((m + 15) // 16) * 16
        return (
            torch.empty((m_pad, k), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((k, m_pad), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((), device=x.device, dtype=torch.float32),
        )

    @torch.library.custom_op("udit::quant_fp8_e5m2_dual", mutates_args=())
    def quant_fp8_e5m2_dual(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize 2D `[M, K]` to row-major `[M_pad, K]` and transposed `[K, M_pad]` E5M2."""
        return _launch_quant_fp8_dual(x, is_e5m2=True)

    @quant_fp8_e5m2_dual.register_fake
    def _(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m, k = x.shape[0], x.shape[1]
        m_pad = ((m + 15) // 16) * 16
        return (
            torch.empty((m_pad, k), device=x.device, dtype=torch.float8_e5m2),
            torch.empty((k, m_pad), device=x.device, dtype=torch.float8_e5m2),
            torch.empty((), device=x.device, dtype=torch.float32),
        )


def _quant_fp8_e4m3_row_eager(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager fallback for quantization when Triton is unavailable."""
    amax = x.detach().abs().max().to(torch.float32)
    has_nz = amax > 0.0
    scale = torch.where(
        has_nz, (amax / _FP8_E4M3_MAX).clamp_min(_FP8_MIN_SCALE), torch.ones_like(amax)
    )
    inv_scale = torch.where(has_nz, 1.0 / scale, torch.zeros_like(amax))
    q = (x.float() * inv_scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale


class _FastFP8LinearFn(torch.autograd.Function):
    """Autograd function performing FP8 forward, dX, and dW via `torch._scaled_mm`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k = int(orig_shape[-1])
        m = int(x.numel()) // k
        x2d = x.reshape(m, k)
        x_fp8, x_t, x_scale = torch.ops.udit.quant_fp8_e4m3_dual(x2d)
        out = torch._scaled_mm(
            x_fp8,
            w_fp8.t(),
            scale_a=x_scale,
            scale_b=w_scale,
            out_dtype=x.dtype,
            bias=bias,
            use_fast_accum=True,
        )
        if int(out.shape[0]) != m:
            out = out[:m]
        ctx.save_for_backward(x_t, x_scale, w_fp8, w_scale)
        ctx.has_bias = bias is not None
        ctx.orig_shape = orig_shape
        ctx.m = m
        ctx.w_dtype = w.dtype
        return out.reshape(*orig_shape[:-1], int(w.shape[0]))

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None, None]:
        x_t, x_scale, w_fp8, w_scale = ctx.saved_tensors
        m = int(ctx.m)
        dy2d = grad_out.reshape(m, int(grad_out.shape[-1]))
        dy_fp8, dy_t, dy_scale = torch.ops.udit.quant_fp8_e5m2_dual(dy2d)

        # w_fp8 is [N, K] row-major -> w_fp8.t().contiguous().t() is col-major for dX = dY @ W.
        wt_col = w_fp8.t().contiguous().t()
        dx = torch._scaled_mm(
            dy_fp8,
            wt_col,
            scale_a=dy_scale,
            scale_b=w_scale,
            out_dtype=grad_out.dtype,
            use_fast_accum=False,
        )
        if int(dx.shape[0]) != m:
            dx = dx[:m]

        # dy_t is [N, M_pad] row-major, x_t.t() is [M_pad, K] col-major -> dW = dY^T @ X.
        dw = torch._scaled_mm(
            dy_t,
            x_t.t(),
            scale_a=dy_scale,
            scale_b=x_scale,
            out_dtype=ctx.w_dtype,
            use_fast_accum=False,
        )
        db = dy2d.sum(dim=0) if ctx.has_bias else None
        return dx.reshape(ctx.orig_shape), dw, db, None, None


class FastFP8Linear(nn.Linear):
    """Drop-in `nn.Linear` wrapper using cached per-step FP8 weights for training GEMMs.

    Falls back to exact `F.linear` during `eval()`, on CPU, or for non-BF16 inputs, preventing
    stale FP8 weight usage during validation or EMA weight swaps.
    """

    _w_fp8: torch.Tensor
    _w_scale: torch.Tensor

    def __init__(self, orig: nn.Linear) -> None:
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
        self.register_buffer(
            "_w_fp8",
            torch.empty(orig.weight.shape, device=orig.weight.device, dtype=torch.float8_e4m3fn),
            persistent=False,
        )
        self.register_buffer(
            "_w_scale",
            torch.ones((), device=orig.weight.device, dtype=torch.float32),
            persistent=False,
        )
        self.refresh_fp8_weight()

    @torch.no_grad()
    def refresh_fp8_weight(self) -> None:
        """Re-quantize the cached FP8 weight buffer in-place after an optimizer step or load."""
        if not self.weight.is_cuda:
            return
        w_det = self.weight.detach()
        if _HAS_TRITON:
            _quant_fp8_e4m3_row_into(w_det, self._w_fp8, self._w_scale)
        else:
            q, s = _quant_fp8_e4m3_row_eager(w_det)
            self._w_fp8.copy_(q)
            self._w_scale.copy_(s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.training
            and _HAS_TRITON
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.numel() > 0
        ):
            return _FastFP8LinearFn.apply(x, self.weight, self.bias, self._w_fp8, self._w_scale)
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
        wrapped = FastFP8Linear(mod)
        setattr(parent, parts[-1], wrapped)
        fp8_mods.append(wrapped)

    if fp8_mods and not _HAS_TRITON:
        logger.warning("Triton is unavailable; FastFP8Linear will fall back to F.linear.")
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
