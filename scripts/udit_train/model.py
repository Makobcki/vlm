"""PyTorch U-DiT-0.4B (Single-Stream, 390.22M) with Token Masking, REPA-64, and Grad Checkpointing.

Mirrors the canonical C++/CUDA architecture in `src/engine/udit_model.cu` and
`src/kernels/norm_adaln_rope.cu` 1-to-1 while adding:
  - Micro-Diffusion / MaskDiT token masking right after `Downsample` (stride 32) and before
    `Core Single-Stream DiT`, preserving exact original 2D `(y, x)` coordinates in 3D-mRoPE.
  - REPA-64 MLP head after Core DiT block 9 mapping each visible stride-32 token to its `2x2`
    DINOv3-PCA (`D_dino=64`, stride 16) patch target.
  - Configurable gradient checkpointing (`"full" | "dit_only" | "conv_only" | "conv_half" |
    "none"`).
  - Full backward compatibility when `mask_ratio == 0.0`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .fp8_linear import (
    _HAS_TRITON,
    FastFP8Linear,
    fp8_linear_forward,
    fused_convnext_fp8_mlp_and_residual,
    fused_gated_residual,
    fused_gated_residual_packed,
    fused_qkv_qk_norm_rope_packed,
    fused_rmsnorm_adaln,
    fused_rmsnorm_adaln_packed,
    fused_swiglu_fp8_mlp,
    fused_uskip_rmsnorm_adaln_packed,
    zero_trailing_out_lse_,
    zero_trailing_qkv_,
)
from .native_ops import has_native_train_ops

if _HAS_TRITON:
    from torch.library import triton_op, wrap_triton

    from .fp8_linear import _zero_trailing_3_kernel, _zero_trailing_out_lse_kernel

_CAN_VARLEN_FLASH = hasattr(torch.ops.aten, "_flash_attention_forward") and hasattr(
    torch.ops.aten, "_flash_attention_backward"
)
_FLASH_BWD_DUMMY_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_flash_bwd_dummy(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached read-only zero philox tensors for dropout-free FlashAttention backward."""
    pair = _FLASH_BWD_DUMMY_CACHE.get(device)
    if pair is None:
        with torch.inference_mode(False):
            pair = (
                torch.zeros((2,), device=device, dtype=torch.uint64),
                torch.zeros((), device=device, dtype=torch.uint64),
            )
        _FLASH_BWD_DUMMY_CACHE[device] = pair
    return pair


@torch.library.custom_op("udit::dwconv7x7_nhwc_fwd", mutates_args=())
def _dwconv7x7_nhwc_fwd(x_nhwc: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """NHWC 7x7 depthwise conv forward preserving zero-copy `channels_last` layout."""
    x_cl = x_nhwc.contiguous().permute(0, 3, 1, 2)
    y_cl = F.conv2d(x_cl, weight, bias=None, stride=1, padding=3, groups=int(weight.shape[0]))
    return y_cl.permute(0, 2, 3, 1).contiguous()


@_dwconv7x7_nhwc_fwd.register_fake
def _(x_nhwc: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty(x_nhwc.shape, device=x_nhwc.device, dtype=x_nhwc.dtype)


@torch.library.custom_op("udit::dwconv7x7_nhwc_bwd", mutates_args=())
def _dwconv7x7_nhwc_bwd(
    grad_out_nhwc: torch.Tensor, x_nhwc: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast NHWC 7x7 depthwise conv backward using flipped forward conv for `dgrad`."""
    dy_cast = (
        grad_out_nhwc if grad_out_nhwc.dtype == weight.dtype else grad_out_nhwc.to(weight.dtype)
    )
    x_cast = x_nhwc if x_nhwc.dtype == weight.dtype else x_nhwc.to(weight.dtype)
    dy_cl = dy_cast.contiguous().permute(0, 3, 1, 2)
    x_cl = x_cast.contiguous().permute(0, 3, 1, 2)
    c = int(weight.shape[0])
    # Exact mathematical identity: stride-1 padding-3 depthwise dgrad == conv2d(dy, flip180(w)),
    # hitting cuDNN's fast forward kernel (~3.3x faster than dgrad2d_c1_k1_nhwc_specialized).
    w_flip = weight.flip(-2, -1).contiguous(memory_format=torch.channels_last)
    dx_cl = F.conv2d(dy_cl, w_flip, bias=None, stride=1, padding=3, groups=c)
    _, dw, _ = torch.ops.aten.convolution_backward(
        dy_cl,
        x_cl,
        weight,
        None,
        [1, 1],
        [3, 3],
        [1, 1],
        False,
        [0, 0],
        c,
        [False, True, False],
    )
    dx = dx_cl.permute(0, 2, 3, 1).contiguous()
    if dx.dtype != x_nhwc.dtype:
        dx = dx.to(x_nhwc.dtype)
    return dx, dw


@_dwconv7x7_nhwc_bwd.register_fake
def _(
    grad_out_nhwc: torch.Tensor, x_nhwc: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x_nhwc), torch.empty_like(weight)


def _dwconv7x7_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    del output
    x_nhwc, weight = inputs
    ctx.save_for_backward(x_nhwc, weight)


def _dwconv7x7_autograd_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_nhwc, weight = ctx.saved_tensors
    return torch.ops.udit.dwconv7x7_nhwc_bwd(grad_out, x_nhwc, weight)


_dwconv7x7_nhwc_fwd.register_autograd(_dwconv7x7_autograd_bwd, setup_context=_dwconv7x7_setup_ctx)


class _SplitResidualDWConv7x7Fn(torch.autograd.Function):
    """Native sm_120f NHWC 7x7 depthwise conv fusing residual gradient add into dgrad epilogue."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_nhwc: torch.Tensor,
        weight: torch.Tensor,
        dw_buf: torch.Tensor | None,
        beta_flag: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dw_out = torch.ops.udit.dwconv7x7_native_fwd(x_nhwc, weight)
        ctx.save_for_backward(x_nhwc, weight, dw_buf, beta_flag)
        ctx.x_dtype = x_nhwc.dtype
        ctx.w_dtype = weight.dtype
        return x_nhwc.view_as(x_nhwc), dw_out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_x_skip: torch.Tensor | None,
        grad_dw_out: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not (need_dx or need_dw):
            return None, None, None, None
        if grad_dw_out is None:
            dx_only = (
                (grad_x_skip if grad_x_skip.dtype == ctx.x_dtype else grad_x_skip.to(ctx.x_dtype))
                if (need_dx and grad_x_skip is not None)
                else None
            )
            return dx_only, None, None, None

        x_nhwc, weight, dw_buf, beta_flag = ctx.saved_tensors
        dy_bf16 = (
            grad_dw_out if grad_dw_out.dtype == torch.bfloat16 else grad_dw_out.to(torch.bfloat16)
        )
        add_bf16 = (
            (grad_x_skip if grad_x_skip.dtype == torch.bfloat16 else grad_x_skip.to(torch.bfloat16))
            if (need_dx and grad_x_skip is not None)
            else None
        )
        if (
            need_dw
            and dw_buf is not None
            and beta_flag is not None
            and dw_buf.dtype == torch.bfloat16
            and ctx.w_dtype == torch.bfloat16
        ):
            dx = torch.ops.udit.dwconv7x7_native_bwd_accum(
                dy_bf16, x_nhwc, weight, add_bf16, dw_buf, beta_flag, need_dx
            )
            return (dx if need_dx else None), None, None, None

        dx, dw = torch.ops.udit.dwconv7x7_native_bwd(
            dy_bf16, x_nhwc, weight, add_bf16, need_dx, need_dw
        )
        return (
            (dx if dx.dtype == ctx.x_dtype else dx.to(ctx.x_dtype)) if need_dx else None,
            (dw if dw.dtype == ctx.w_dtype else dw.to(ctx.w_dtype)) if need_dw else None,
            None,
            None,
        )


if _CAN_VARLEN_FLASH:

    @torch.library.custom_op("udit::varlen_flash_fwd", mutates_args=())
    def _varlen_flash_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Packed variable-length FlashAttention forward (`dropout_p=0`, fixed-buffer safe)."""
        out, lse, _, _, _ = torch.ops.aten._flash_attention_forward(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            0.0,
            False,
            return_debug_mask=False,
        )
        # FlashAttention leaves trailing buffer slots [cu_seqlens[-1], T_buf) uninitialized in
        # both `out` and `lse`. Zero both sync-free in a single fused kernel launch.
        zero_trailing_out_lse_(out, lse, cu_seqlens)
        return out, lse

    @_varlen_flash_fwd.register_fake
    def _(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(q),
            torch.empty((q.shape[1], q.shape[0]), device=q.device, dtype=torch.float32),
        )

    @torch.library.custom_op("udit::varlen_flash_bwd", mutates_args=())
    def _varlen_flash_bwd(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Packed variable-length FlashAttention backward (`dropout_p=0`)."""
        rng, unused = _get_flash_bwd_dummy(q.device)
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out,
            q,
            k,
            v,
            out,
            lse,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            0.0,
            False,
            rng,
            unused,
        )
        # Zero uninitialized trailing slots [cu_seqlens[-1], T_buf) in (dq, dk, dv) sync-free.
        zero_trailing_qkv_(dq, dk, dv, cu_seqlens)
        return dq, dk, dv

    @_varlen_flash_bwd.register_fake
    def _(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty(q.shape, device=q.device, dtype=q.dtype),
            torch.empty(k.shape, device=k.device, dtype=k.dtype),
            torch.empty(v.shape, device=v.device, dtype=v.dtype),
        )

    def _varlen_flash_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q, k, v, cu_seqlens, max_seqlen = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens)
        ctx.max_seqlen = max_seqlen

    def _varlen_flash_autograd_bwd(
        ctx: Any, grad_out: torch.Tensor | None, _grad_lse: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
        if grad_out is None:
            return None, None, None, None, None
        q, k, v, out, lse, cu_seqlens = ctx.saved_tensors
        dq, dk, dv = torch.ops.udit.varlen_flash_bwd(
            grad_out.contiguous(), q, k, v, out, lse, cu_seqlens, ctx.max_seqlen
        )
        return dq, dk, dv, None, None

    _varlen_flash_fwd.register_autograd(
        _varlen_flash_autograd_bwd, setup_context=_varlen_flash_setup_ctx
    )

    if _HAS_TRITON:

        @triton_op("udit::varlen_flash_fwd_triton", mutates_args={})
        def _varlen_flash_fwd_triton(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            cu_seqlens: torch.Tensor,
            max_seqlen: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Inductor-inlineable varlen FlashAttention fwd + fused trailing-slot zeroing."""
            out, lse, _, _, _ = torch.ops.aten._flash_attention_forward(
                q,
                k,
                v,
                cu_seqlens,
                cu_seqlens,
                max_seqlen,
                max_seqlen,
                0.0,
                False,
                return_debug_mask=False,
            )
            t_buf = q.shape[0]
            h = q.shape[1]
            d = h * q.shape[2]
            b = cu_seqlens.shape[0] - 1
            block_d = 128 if d <= 128 else (512 if d <= 512 else (1024 if d <= 1024 else 2048))
            block_h = 16 if h <= 16 else (32 if h <= 32 else 64)
            nw = 8 if block_d == 2048 else 4
            wrap_triton(_zero_trailing_out_lse_kernel)[(64,)](
                out,
                lse,
                cu_seqlens.contiguous(),
                b,
                t_buf,
                d,
                h,
                lse.stride(0),
                lse.stride(1),
                BLOCK_D=block_d,
                BLOCK_H=block_h,
                num_warps=nw,
            )
            return out, lse

        @triton_op("udit::varlen_flash_bwd_triton", mutates_args={})
        def _varlen_flash_bwd_triton(
            grad_out: torch.Tensor,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            out: torch.Tensor,
            lse: torch.Tensor,
            cu_seqlens: torch.Tensor,
            max_seqlen: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Inductor-inlineable varlen FlashAttention bwd + fused trailing-slot zeroing."""
            rng = torch.zeros((2,), device=q.device, dtype=torch.uint64)
            unused = torch.zeros((), device=q.device, dtype=torch.uint64)
            dq, dk, dv = torch.ops.aten._flash_attention_backward(
                grad_out,
                q,
                k,
                v,
                out,
                lse,
                cu_seqlens,
                cu_seqlens,
                max_seqlen,
                max_seqlen,
                0.0,
                False,
                rng,
                unused,
            )
            t_buf = q.shape[0]
            d = q.shape[1] * q.shape[2]
            b = cu_seqlens.shape[0] - 1
            block_d = 128 if d <= 128 else (512 if d <= 512 else (1024 if d <= 1024 else 2048))
            nw = 8 if block_d == 2048 else 4
            wrap_triton(_zero_trailing_3_kernel)[(64,)](
                dq,
                dk,
                dv,
                cu_seqlens.contiguous(),
                b,
                t_buf,
                d,
                BLOCK_D=block_d,
                num_warps=nw,
            )
            return dq, dk, dv

        class _VarlenFlashAttnFn(torch.autograd.Function):
            @staticmethod
            def forward(  # type: ignore[override]
                ctx: Any,
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                cu_seqlens: torch.Tensor,
                max_seqlen: int,
            ) -> torch.Tensor:
                out, lse = torch.ops.udit.varlen_flash_fwd_triton(q, k, v, cu_seqlens, max_seqlen)
                ctx.save_for_backward(q, k, v, out, lse, cu_seqlens)
                ctx.max_seqlen = max_seqlen
                return out

            @staticmethod
            def backward(  # type: ignore[override]
                ctx: Any, grad_out: torch.Tensor | None
            ) -> tuple[
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                None,
                None,
            ]:
                if grad_out is None or not any(ctx.needs_input_grad[:3]):
                    return None, None, None, None, None
                q, k, v, out, lse, cu_seqlens = ctx.saved_tensors
                dq, dk, dv = torch.ops.udit.varlen_flash_bwd_triton(
                    grad_out.contiguous(), q, k, v, out, lse, cu_seqlens, ctx.max_seqlen
                )
                return (
                    dq if ctx.needs_input_grad[0] else None,
                    dk if ctx.needs_input_grad[1] else None,
                    dv if ctx.needs_input_grad[2] else None,
                    None,
                    None,
                )


def _run_varlen_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
) -> torch.Tensor:
    """Run packed variable-length FlashAttention using Inductor-inlineable Triton ops when ready."""
    if _HAS_TRITON and q.is_cuda and q.shape[1] <= 64 and (q.shape[1] * q.shape[2]) <= 2048:
        return _VarlenFlashAttnFn.apply(q, k, v, cu_seqlens, max_seqlen)
    attn_out, _ = torch.ops.udit.varlen_flash_fwd(q, k, v, cu_seqlens, max_seqlen)
    return attn_out


@dataclass
class UDiTConfig:
    """Architectural configuration for U-DiT-0.4B (canonical 390,220,416 backbone params)."""

    latent_channels: int = 32
    d_txt: int = 1024
    c_conv: int = 512
    conv_expansion: int = 4
    n_enc_conv: int = 8
    n_dec_conv: int = 8
    d_model: int = 1024
    n_heads: int = 16
    d_head: int = 64
    d_ffn: int = 2560
    n_dit_blocks: int = 26
    n_text_refiner: int = 2
    time_sin_dim: int = 256

    # Auxiliary training-only head (DINOv3-PCA 384 -> 64)
    d_dino: int = 64
    repa_tap_block: int = 9
    enable_repa: bool = True

    # Topology & RoPE
    uskip_visual_only: bool = True
    rope_base_grid: int = 16
    rope_theta: float = 10000.0
    rope_scaling: str = "ntk"  # "none" | "ntk" | "yarn"

    # Memory / checkpointing / precision
    grad_checkpointing: str = "full"  # "full" | "dit_only" | "conv_only" | "conv_half" | "none"
    fp8_linear: bool = False

    def validate(self) -> None:
        """Validate architectural invariants before allocating parameters."""
        if self.d_model != self.n_heads * self.d_head:
            raise ValueError("d_model must equal n_heads * d_head")
        if self.d_head != 64:
            raise ValueError("3D-mRoPE (16, 24, 24) requires d_head == 64")
        if self.n_dit_blocks < 2 or self.n_dit_blocks % 2 != 0:
            raise ValueError("n_dit_blocks must be an even integer >= 2 for U-Skip pairing")
        if self.grad_checkpointing not in ("full", "dit_only", "conv_only", "conv_half", "none"):
            raise ValueError(
                f"Invalid grad_checkpointing={self.grad_checkpointing!r}; "
                "expected 'full', 'dit_only', 'conv_only', 'conv_half', or 'none'"
            )
        if self.rope_scaling not in ("none", "ntk", "yarn"):
            raise ValueError(
                f"Invalid rope_scaling={self.rope_scaling!r}; expected 'none', 'ntk', or 'yarn'"
            )
        if not (0 <= self.repa_tap_block < self.n_dit_blocks):
            raise ValueError(
                f"repa_tap_block={self.repa_tap_block} out of range [0, {self.n_dit_blocks})"
            )

    @classmethod
    def micro_test(cls) -> UDiTConfig:
        """Compact configuration preserving full topology for fast CPU/GPU unit tests."""
        return cls(
            latent_channels=32,
            d_txt=128,
            c_conv=64,
            conv_expansion=4,
            n_enc_conv=2,
            n_dec_conv=2,
            d_model=128,
            n_heads=2,
            d_head=64,
            d_ffn=256,
            n_dit_blocks=6,
            n_text_refiner=1,
            time_sin_dim=64,
            d_dino=64,
            repa_tap_block=2,
            grad_checkpointing="none",
        )


@dataclass
class UDiTOutput:
    """Outputs of a single `UDiTModel.forward` call."""

    v_pred: torch.Tensor  # [B, 32, H/8, W/8]
    vis_mask_32: torch.Tensor  # [B, H/32, W/32] bool (True = visible / unmasked)
    visible_indices: torch.Tensor | None  # [B, N_vis] long when masked, else None
    repa_pred: torch.Tensor | None  # [B, N_vis, 2, 2, d_dino] when run_repa=True


def _tag_muon(param: nn.Parameter, num_slices: int = 1) -> None:
    """Attach Muon optimizer routing metadata onto a 2D weight parameter."""
    param.udit_optim = "muon"  # type: ignore[attr-defined]
    param.udit_muon_slices = int(num_slices)  # type: ignore[attr-defined]


class RMSNorm(nn.Module):
    """RMSNorm computing variance strictly in FP32 and returning input dtype."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.weight.shape[0],), self.weight, self.eps)


def sinusoidal_timestep_embedding(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
    """Sinusoidal embedding matching `sinusoidal_timestep_kernel` (`t * 1000`, cos then sin)."""
    half = dim // 2
    idx = torch.arange(half, device=t.device, dtype=torch.float32)
    freqs = torch.exp(-math.log(10000.0) * idx / float(half))
    angles = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


def _rope_inv_freq(
    pair_idx: torch.Tensor,
    axis_dim: int,
    theta: float,
    mode: str,
    scale: float,
    base_grid: int,
) -> torch.Tensor:
    exp_val = -2.0 * pair_idx.float() / float(axis_dim)
    base_omega = theta**exp_val
    if scale <= 1.0 or mode == "none":
        return base_omega
    if mode == "ntk":
        theta_ntk = theta * (scale ** (float(axis_dim) / float(axis_dim - 2)))
        return theta_ntk**exp_val
    # YaRN smooth frequency interpolation matching norm_adaln_rope.cu
    wavelength = (2.0 * math.pi) / base_omega
    r = float(base_grid) / wavelength
    ramp = torch.clamp((r - 1.0) / (32.0 - 1.0), min=0.0, max=1.0)
    return (1.0 - ramp) * (base_omega / scale) + ramp * base_omega


def compute_1d_rope_cos_sin(
    seq_len: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 1D-RoPE `(cos, sin)` tables of shape `[1, 1, L, 32]` for the Text Refiner."""
    pair_idx = torch.arange(32, device=device, dtype=torch.float32)
    omega = theta ** (-2.0 * pair_idx / 64.0)
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = pos.unsqueeze(-1) * omega.unsqueeze(0)
    return torch.cos(angles).view(1, 1, seq_len, 32), torch.sin(angles).view(1, 1, seq_len, 32)


def compute_3d_mrope_cos_sin(
    text_mask: torch.Tensor | None,
    batch_size: int,
    text_len: int,
    h32: int,
    w32: int,
    *,
    rope_scaling: str = "ntk",
    base_grid: int = 16,
    theta: float = 10000.0,
    visible_indices: torch.Tensor | None = None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 3D-mRoPE `(cos, sin)` tables `[B, 1, L + N_vis, 32]` with `(16, 24, 24)` split.

    Strictly preserves the exact original `(y, x)` coordinates from the unmasked `H32 x W32`
    grid when `visible_indices` (`[B, N_vis]`) is supplied for Token Masking.
    Axis 0 uses `p_txt = l` for text tokens and `L_valid[b]` for visual tokens so visual
    positions remain invariant to right-padding length.
    """
    n_img_full = h32 * w32
    if visible_indices is None:
        n_vis = n_img_full
        vis_idx = (
            torch.arange(n_img_full, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
    else:
        n_vis = int(visible_indices.shape[1])
        vis_idx = visible_indices.to(device=device, dtype=torch.long)

    if text_mask is None:
        l_valid = torch.full((batch_size,), text_len, device=device, dtype=torch.float32)
    else:
        l_valid = (text_mask != 0).sum(dim=1).float()  # [B]

    grid_max = max(h32, w32)
    scale = float(grid_max) / float(base_grid) if grid_max > base_grid else 1.0
    m_scale = (0.1 * math.log(scale) + 1.0) if (rope_scaling == "yarn" and scale > 1.0) else 1.0

    # Axis 0 (pairs 0..7, 16 dims): text index (no YaRN scaling)
    p_txt_text = (
        torch.arange(text_len, device=device, dtype=torch.float32)
        .unsqueeze(0)
        .expand(batch_size, -1)
    )
    p_txt_vis = l_valid.unsqueeze(1).expand(batch_size, n_vis)
    pos_t = torch.cat([p_txt_text, p_txt_vis], dim=1)  # [B, N_tot]
    omega_t = _rope_inv_freq(torch.arange(8, device=device), 16, theta, "none", 1.0, base_grid)
    ang_t = pos_t.unsqueeze(-1) * omega_t.view(1, 1, 8)
    cos_t = torch.cos(ang_t)
    sin_t = torch.sin(ang_t)

    # Spatial coordinates on the FULL unmasked H32 x W32 grid
    iy = (vis_idx // w32).float()
    ix = (vis_idx % w32).float()
    y_vis = (iy + 0.5) - 0.5 * float(h32)
    x_vis = (ix + 0.5) - 0.5 * float(w32)
    zeros_txt = torch.zeros((batch_size, text_len), device=device, dtype=torch.float32)
    y_pos = torch.cat([zeros_txt, y_vis], dim=1)
    x_pos = torch.cat([zeros_txt, x_vis], dim=1)

    omega_y = _rope_inv_freq(
        torch.arange(12, device=device), 24, theta, rope_scaling, scale, base_grid
    )
    omega_x = _rope_inv_freq(
        torch.arange(12, device=device), 24, theta, rope_scaling, scale, base_grid
    )
    ang_y = y_pos.unsqueeze(-1) * omega_y.view(1, 1, 12)
    ang_x = x_pos.unsqueeze(-1) * omega_x.view(1, 1, 12)

    cos_y = torch.cos(ang_y) * m_scale
    sin_y = torch.sin(ang_y) * m_scale
    cos_x = torch.cos(ang_x) * m_scale
    sin_x = torch.sin(ang_x) * m_scale

    cos = torch.cat([cos_t, cos_y, cos_x], dim=-1).unsqueeze(1)  # [B, 1, N_tot, 32]
    sin = torch.cat([sin_t, sin_y, sin_x], dim=-1).unsqueeze(1)
    return cos, sin


def _apply_rope_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to consecutive `(even, odd)` pairs matching CUDA `float2` layout."""
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack([y0, y1], dim=-1).flatten(-2).to(x.dtype)


def _apply_adaln(
    norm_x: torch.Tensor,
    global_mod: torch.Tensor,
    table_mod: torch.Tensor,
    g_slot: int,
    b_slot: int,
) -> torch.Tensor:
    """Apply AdaLN-Single modulation `(x * (1 + g_g + t_g)) + (g_b + t_b)`."""
    gamma = (global_mod[:, g_slot, :] + table_mod[g_slot, :]).unsqueeze(1)
    beta = (global_mod[:, b_slot, :] + table_mod[b_slot, :]).unsqueeze(1)
    return norm_x * (1.0 + gamma) + beta


def _apply_gated_residual(
    x: torch.Tensor,
    delta: torch.Tensor,
    global_mod: torch.Tensor,
    table_mod: torch.Tensor,
    a_slot: int,
) -> torch.Tensor:
    """Apply AdaLN gated residual `x + (g_a + t_a) * delta`."""
    alpha = (global_mod[:, a_slot, :] + table_mod[a_slot, :]).unsqueeze(1)
    return x + alpha * delta


class TextPooler(nn.Module):
    """Masked multi-head attention pooler that outputs exact zeros (no NaN) when `L_valid == 0`."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm = RMSNorm(d_model)
        self.score = nn.Linear(d_model, n_heads, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=True)

    def forward(self, h_txt: torch.Tensor, text_mask: torch.Tensor | None) -> torch.Tensor:
        b, seq_len, _ = h_txt.shape
        if seq_len == 0:
            return self.out(torch.zeros((b, self.d_model), device=h_txt.device, dtype=h_txt.dtype))
        if text_mask is not None:
            valid = text_mask.bool()  # [B, L]
            any_valid = valid.any(dim=1)  # [B]
            # Zero masked positions before RMSNorm/matmul so NaN/Inf in pad slots cannot leak.
            h_safe = torch.where(valid.unsqueeze(-1), h_txt, 0.0)
            x_norm = torch.where(valid.unsqueeze(-1), self.norm(h_safe), 0.0)
            logits = self.score(x_norm).transpose(1, 2)  # [B, H, L]
            first_col = valid[:, :1] | (~any_valid).unsqueeze(1)
            safe_valid = torch.cat([first_col, valid[:, 1:]], dim=1)
            logits_f = torch.where(safe_valid.unsqueeze(1), logits.float(), float("-inf"))
            weights = torch.softmax(logits_f, dim=-1)
            weights = torch.where(
                valid.unsqueeze(1) & any_valid.view(b, 1, 1),
                weights,
                0.0,
            )
        else:
            x_norm = self.norm(h_txt)  # [B, L, D]
            logits = self.score(x_norm).transpose(1, 2)  # [B, H, L]
            weights = torch.softmax(logits.float(), dim=-1)
        x_heads = x_norm.view(b, seq_len, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, L, d]
        pooled = torch.matmul(weights.unsqueeze(2).to(x_heads.dtype), x_heads)  # [B, H, 1, d]
        pooled = pooled.squeeze(2).reshape(b, self.d_model)
        return self.out(pooled)


class TransformerBlock(nn.Module):
    """Single-Stream Transformer block (shared structure for Text Refiner and Core DiT)."""

    def __init__(self, d_model: int, n_heads: int, d_ffn: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ffn = d_ffn

        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.adaln_tbl = nn.Parameter(torch.zeros(6, d_model))

        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        _tag_muon(self.w_qkv.weight, num_slices=3)
        _tag_muon(self.w_o.weight, num_slices=1)

        self.q_norm = nn.Parameter(torch.ones(d_model))
        self.k_norm = nn.Parameter(torch.ones(d_model))

        self.w_gate_up = nn.Linear(d_model, 2 * d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_model, bias=False)
        _tag_muon(self.w_gate_up.weight, num_slices=2)
        _tag_muon(self.w_down.weight, num_slices=1)

    def forward(
        self,
        x: torch.Tensor,
        adaln_mod: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        all_empty: bool = False,
        row_valid_mask: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int = 0,
        batch_idx: torch.Tensor | None = None,
        valid_u8: torch.Tensor | None = None,
        skip_z: torch.Tensor | None = None,
        uskip_gate: torch.Tensor | None = None,
        is_vis_u8: torch.Tensor | None = None,
        fp8_presynced: bool = False,
    ) -> torch.Tensor:
        if cu_seqlens is not None:
            assert batch_idx is not None and valid_u8 is not None
            t_buf, d = x.shape

            # 1. Fused (optional U-Skip +) Pre-RMSNorm + AdaLN-Single -> QKV
            g0 = adaln_mod[:, 0, :] + self.adaln_tbl[0, :]
            b0 = adaln_mod[:, 1, :] + self.adaln_tbl[1, :]
            if skip_z is not None:
                assert uskip_gate is not None and is_vis_u8 is not None
                x, h = fused_uskip_rmsnorm_adaln_packed(
                    x,
                    skip_z,
                    uskip_gate,
                    is_vis_u8,
                    self.norm1.weight,
                    g0,
                    b0,
                    cu_seqlens,
                    batch_idx,
                    valid_u8,
                    self.norm1.eps,
                )
            else:
                h = fused_rmsnorm_adaln_packed(
                    x, self.norm1.weight, g0, b0, cu_seqlens, batch_idx, valid_u8, self.norm1.eps
                )
            qkv = fp8_linear_forward(self.w_qkv, h, presynced=fp8_presynced)
            # 2. Fused per-head QK-RMSNorm + 3D-mRoPE + zero-copy strided V
            q, k, v = fused_qkv_qk_norm_rope_packed(
                qkv, self.q_norm, self.k_norm, cos, sin, self.n_heads, self.d_head, 1e-6
            )

            # 3. Sync-free packed varlen FlashAttention + fused gated residual
            attn_out = _run_varlen_flash_attn(q, k, v, cu_seqlens, max_seqlen).reshape(t_buf, d)
            a2 = adaln_mod[:, 2, :] + self.adaln_tbl[2, :]
            x = fused_gated_residual_packed(
                x,
                fp8_linear_forward(self.w_o, attn_out, presynced=fp8_presynced),
                a2,
                cu_seqlens,
                batch_idx,
                valid_u8,
            )

            # 4. Fused Pre-RMSNorm + AdaLN-Single -> SwiGLU FFN + fused gated residual
            g3 = adaln_mod[:, 3, :] + self.adaln_tbl[3, :]
            b4 = adaln_mod[:, 4, :] + self.adaln_tbl[4, :]
            h2 = fused_rmsnorm_adaln_packed(
                x, self.norm2.weight, g3, b4, cu_seqlens, batch_idx, valid_u8, self.norm2.eps
            )
            ffn_out = fused_swiglu_fp8_mlp(h2, self.w_gate_up, self.w_down, presynced=fp8_presynced)
            a5 = adaln_mod[:, 5, :] + self.adaln_tbl[5, :]
            return fused_gated_residual_packed(x, ffn_out, a5, cu_seqlens, batch_idx, valid_u8)

        b, n_tot, d = x.shape

        # 1. Pre-RMSNorm + AdaLN-Single -> QKV
        g0 = adaln_mod[:, 0, :] + self.adaln_tbl[0, :]
        b0 = adaln_mod[:, 1, :] + self.adaln_tbl[1, :]
        h = fused_rmsnorm_adaln(x, self.norm1.weight, g0, b0, self.norm1.eps)
        qkv = fp8_linear_forward(self.w_qkv, h, presynced=fp8_presynced).view(
            b, n_tot, 3, self.n_heads, self.d_head
        )
        q, k, v = qkv.unbind(dim=2)  # each [B, N, H, d_head]
        q = q.transpose(1, 2)  # [B, H, N, d_head]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 2. Per-head QK-RMSNorm + RoPE (fused native RMSNorm, preserves dtype)
        qw = self.q_norm.view(1, self.n_heads, 1, self.d_head)
        kw = self.k_norm.view(1, self.n_heads, 1, self.d_head)
        q = F.rms_norm(q, (self.d_head,), None, 1e-6) * qw
        k = F.rms_norm(k, (self.d_head,), None, 1e-6) * kw
        q = _apply_rope_pairs(q, cos, sin)
        k = _apply_rope_pairs(k, cos, sin)

        # 3. Flash / SDPA attention (NaN-safe when a text-only row has 0 valid tokens)
        if all_empty:
            attn_out = torch.zeros_like(q)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            if row_valid_mask is not None:
                attn_out = torch.where(row_valid_mask, attn_out, 0.0)

        attn_out = attn_out.transpose(1, 2).contiguous().view(b, n_tot, d)
        a2 = adaln_mod[:, 2, :] + self.adaln_tbl[2, :]
        x = fused_gated_residual(
            x,
            fp8_linear_forward(self.w_o, attn_out, presynced=fp8_presynced),
            a2,
        )

        # 4. Pre-RMSNorm + AdaLN-Single -> SwiGLU FFN
        g3 = adaln_mod[:, 3, :] + self.adaln_tbl[3, :]
        b4 = adaln_mod[:, 4, :] + self.adaln_tbl[4, :]
        h2 = fused_rmsnorm_adaln(x, self.norm2.weight, g3, b4, self.norm2.eps)
        ffn_out = fused_swiglu_fp8_mlp(h2, self.w_gate_up, self.w_down, presynced=fp8_presynced)
        a5 = adaln_mod[:, 5, :] + self.adaln_tbl[5, :]
        x = fused_gated_residual(x, ffn_out, a5)
        return x


class ConvNeXtBlock(nn.Module):
    """NHWC-aligned ConvNeXt block with `7x7` depthwise conv and AdaLN-Single gating."""

    def __init__(self, c_conv: int, expansion: int = 4) -> None:
        super().__init__()
        c_mid = c_conv * expansion
        self.dw_conv = nn.Conv2d(
            c_conv, c_conv, kernel_size=7, padding=3, groups=c_conv, bias=False
        )
        # Keep depthwise 7x7 weights in NHWC (channels_last) so NHWC -> NCHW permute is zero-copy.
        self.dw_conv.to(memory_format=torch.channels_last)
        self.norm = RMSNorm(c_conv)
        self.adaln_tbl = nn.Parameter(torch.zeros(3, c_conv))
        self.pw1 = nn.Linear(c_conv, c_mid, bias=True)
        self.pw2 = nn.Linear(c_mid, c_conv, bias=True)
        _tag_muon(self.pw1.weight, num_slices=1)
        _tag_muon(self.pw2.weight, num_slices=1)
        self._direct_dw_grad_buf: torch.Tensor | None = None
        self._direct_beta_flag: torch.Tensor | None = None

    def forward(
        self, x_nhwc: torch.Tensor, adaln_conv: torch.Tensor, fp8_presynced: bool = False
    ) -> torch.Tensor:
        # x_nhwc: [B, H16, W16, C]
        b, h16, w16, c = x_nhwc.shape
        is_std_dw7 = (
            x_nhwc.is_cuda
            and self.dw_conv.bias is None
            and self.dw_conv.kernel_size == (7, 7)
            and self.dw_conv.stride == (1, 1)
            and self.dw_conv.padding == (3, 3)
            and self.dw_conv.dilation == (1, 1)
            and self.dw_conv.padding_mode == "zeros"
            and self.dw_conv.groups == c
        )
        if (
            is_std_dw7
            and x_nhwc.dtype == torch.bfloat16
            and self.dw_conv.weight.dtype == torch.bfloat16
            and has_native_train_ops()
        ):
            x_skip, dw_out = _SplitResidualDWConv7x7Fn.apply(
                x_nhwc,
                self.dw_conv.weight,
                self._direct_dw_grad_buf,
                self._direct_beta_flag,
            )
        elif is_std_dw7:
            x_skip = x_nhwc
            dw_out = torch.ops.udit.dwconv7x7_nhwc_fwd(x_nhwc, self.dw_conv.weight)
        else:
            x_skip = x_nhwc
            dw_in = x_nhwc.permute(0, 3, 1, 2)
            dw_out = self.dw_conv(dw_in).permute(0, 2, 3, 1)  # [B, H16, W16, C]
        dw_flat = dw_out.reshape(b, h16 * w16, c)
        g0 = adaln_conv[:, 0, :] + self.adaln_tbl[0, :]
        b0 = adaln_conv[:, 1, :] + self.adaln_tbl[1, :]
        h = fused_rmsnorm_adaln(dw_flat, self.norm.weight, g0, b0, self.norm.eps)
        a2 = adaln_conv[:, 2, :] + self.adaln_tbl[2, :]
        out_flat = fused_convnext_fp8_mlp_and_residual(
            x_skip.reshape(b, h16 * w16, c),
            h,
            self.pw1,
            self.pw2,
            a2,
            presynced=fp8_presynced,
        )
        return out_flat.reshape(b, h16, w16, c)


class REPAHead(nn.Module):
    """Per-token REPA-64 projector mapping one stride-32 token -> `2x2` DINOv3-PCA patches."""

    def __init__(self, d_model: int, d_dino: int = 64) -> None:
        super().__init__()
        self.d_dino = d_dino
        self.fc1 = nn.Linear(d_model, 4 * d_dino, bias=True)
        self.fc2 = nn.Linear(4 * d_dino, 4 * d_dino, bias=True)

    def forward(self, vis_tokens: torch.Tensor) -> torch.Tensor:
        """Project visible stride-32 tokens `[B, N_vis, D]` -> `[B, N_vis, 2, 2, d_dino]`."""
        b, n_vis, _ = vis_tokens.shape
        h = self.fc2(F.silu(self.fc1(vis_tokens)))
        return h.view(b, n_vis, 2, 2, self.d_dino)


class UDiTModel(nn.Module):
    """Canonical U-DiT-0.4B (Single-Stream) with Token Masking and REPA-64."""

    def __init__(self, cfg: UDiTConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else UDiTConfig()
        self.cfg.validate()

        c = self.cfg.c_conv
        d = self.cfg.d_model
        c_patch = 4 * self.cfg.latent_channels

        # 1. Global Conditioning (AdaLN-Single)
        self.time_fc1 = nn.Linear(self.cfg.time_sin_dim, d, bias=True)
        self.time_fc2 = nn.Linear(d, d, bias=True)
        self.pool_fc = nn.Linear(d, d, bias=True)
        self.adaln_dit = nn.Linear(d, 6 * d, bias=False)
        self.adaln_conv = nn.Linear(d, 3 * c, bias=False)

        # 2. Text Branch (Projector + Pooler + 2-block Text Refiner)
        self.txt_proj_norm = RMSNorm(self.cfg.d_txt)
        self.txt_proj = nn.Linear(self.cfg.d_txt, d, bias=True)
        self.txt_pooler = TextPooler(d, self.cfg.n_heads)
        self.text_refiner = nn.ModuleList(
            [
                TransformerBlock(d, self.cfg.n_heads, self.cfg.d_ffn)
                for _ in range(self.cfg.n_text_refiner)
            ]
        )

        # 3. Input Stem + Output Head (channels_last avoids NCHW <-> NHWC copies)
        self.stem_conv = nn.Conv2d(c_patch, c, kernel_size=3, padding=1, bias=True)
        self.stem_conv.to(memory_format=torch.channels_last)
        self.out_norm = RMSNorm(c)
        self.out_adaln_tbl = nn.Parameter(torch.zeros(2, c))
        self.out_conv = nn.Conv2d(c, c_patch, kernel_size=3, padding=1, bias=True)
        self.out_conv.to(memory_format=torch.channels_last)

        # 4. Downsample + Upsample + Skip Fusion
        self.down_conv = nn.Conv2d(c, d, kernel_size=2, stride=2, bias=True)
        self.down_conv.to(memory_format=torch.channels_last)
        self.up_conv = nn.Linear(d, 4 * c, bias=True)
        self.skip_norm = RMSNorm(2 * c)
        self.skip_conv = nn.Linear(2 * c, c, bias=True)
        _tag_muon(self.up_conv.weight, num_slices=1)
        _tag_muon(self.skip_conv.weight, num_slices=1)

        # 5. Encoder & Decoder ConvNeXt (8 + 8 blocks)
        self.enc_conv = nn.ModuleList(
            [ConvNeXtBlock(c, self.cfg.conv_expansion) for _ in range(self.cfg.n_enc_conv)]
        )
        self.dec_conv = nn.ModuleList(
            [ConvNeXtBlock(c, self.cfg.conv_expansion) for _ in range(self.cfg.n_dec_conv)]
        )

        # 6. Core Single-Stream DiT (26 blocks) + 13 U-Skip gates
        self.dit_blocks = nn.ModuleList(
            [
                TransformerBlock(d, self.cfg.n_heads, self.cfg.d_ffn)
                for _ in range(self.cfg.n_dit_blocks)
            ]
        )
        half = self.cfg.n_dit_blocks // 2
        self.uskip_gates = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(half)])

        # MaskDiT learnable mask token (used only when mask_ratio > 0)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))

        # 7. Auxiliary REPA-64 head (excluded from 390.22M backbone export)
        self.repa_head: REPAHead | None = (
            REPAHead(d, self.cfg.d_dino) if self.cfg.enable_repa else None
        )

        self._direct_grad_accum_enabled: bool = False
        self._direct_beta_flags: list[torch.Tensor] = []
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights matching CUDA `UDiTModel::init_parameters()` and zero-init rules."""
        d = self.cfg.d_model
        c = self.cfg.c_conv

        for name, p in self.named_parameters():
            if "norm" in name or name.endswith(".q_norm") or name.endswith(".k_norm"):
                nn.init.ones_(p)
            elif name.endswith(".bias") or name.endswith("adaln_tbl") or "uskip_gates" in name:
                nn.init.zeros_(p)
            elif name == "out_conv.weight":
                nn.init.zeros_(p)
            elif name == "mask_token":
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif p.ndim >= 2:
                fan_in = int(p[0].numel()) if p.ndim > 2 else int(p.shape[1])
                std = 1.0 / math.sqrt(max(1, fan_in))
                if "w_o." in name or "w_down." in name or "pw2." in name:
                    std *= 0.5
                nn.init.normal_(p, mean=0.0, std=std)

        # RFC Invariant #2: Zero-initialize AdaLN alpha rows
        with torch.no_grad():
            self.adaln_dit.weight[2 * d : 3 * d].zero_()
            self.adaln_dit.weight[5 * d : 6 * d].zero_()
            self.adaln_conv.weight[2 * c : 3 * c].zero_()

    def verify_zero_init(self) -> bool:
        """Verify all RFC zero-init invariants (output head, AdaLN alphas, U-Skip gates)."""
        d = self.cfg.d_model
        c = self.cfg.c_conv

        if self.out_conv.weight.abs().max().item() != 0.0:
            return False
        if self.out_conv.bias is not None and self.out_conv.bias.abs().max().item() != 0.0:
            return False
        if self.adaln_dit.weight[2 * d : 3 * d].abs().max().item() != 0.0:
            return False
        if self.adaln_dit.weight[5 * d : 6 * d].abs().max().item() != 0.0:
            return False
        if self.adaln_conv.weight[2 * c : 3 * c].abs().max().item() != 0.0:
            return False
        for blk in (*self.dit_blocks, *self.text_refiner):
            if blk.adaln_tbl[2].abs().max().item() != 0.0:
                return False
            if blk.adaln_tbl[5].abs().max().item() != 0.0:
                return False
        for blk in (*self.enc_conv, *self.dec_conv):
            if blk.adaln_tbl[2].abs().max().item() != 0.0:
                return False
        for g in self.uskip_gates:
            if g.abs().max().item() != 0.0:
                return False
        return True

    def audit_parameter_budget(self) -> dict[str, int]:
        """Return exact parameter counts per module group (verifying 390,220,416 backbone)."""
        groups = {
            "stem_and_out": 0,
            "down_up_skip": 0,
            "convnext_enc_dec": 0,
            "core_dit": 0,
            "text_branch": 0,
            "conditioning": 0,
            "mask_token": 0,
            "aux_repa": 0,
            "backbone_total": 0,
            "muon_params": 0,
            "adamw_backbone_params": 0,
            "adamw_total_params": 0,
        }
        for name, p in self.named_parameters():
            n = p.numel()
            is_muon = getattr(p, "udit_optim", "adamw") == "muon"
            if name.startswith("repa_head."):
                groups["aux_repa"] += n
                groups["adamw_total_params"] += n
                continue
            if name == "mask_token":
                groups["mask_token"] += n
                groups["adamw_total_params"] += n
                continue

            if name.startswith(("stem_conv.", "out_")):
                groups["stem_and_out"] += n
            elif name.startswith(("down_conv.", "up_conv.", "skip_")):
                groups["down_up_skip"] += n
            elif name.startswith(("enc_conv.", "dec_conv.")):
                groups["convnext_enc_dec"] += n
            elif name.startswith(("dit_blocks.", "uskip_gates.")):
                groups["core_dit"] += n
            elif name.startswith(("txt_", "text_refiner.")):
                groups["text_branch"] += n
            elif name.startswith(("time_fc", "pool_fc", "adaln_")):
                groups["conditioning"] += n

            groups["backbone_total"] += n
            if is_muon:
                groups["muon_params"] += n
            else:
                groups["adamw_backbone_params"] += n
                groups["adamw_total_params"] += n
        return groups

    def get_optimizer_param_groups(
        self, weight_decay: float = 0.01
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Split parameters into `(muon_groups, adamw_groups)` respecting logical slice metadata."""
        muon_groups: list[dict[str, Any]] = []
        adamw_wd: list[nn.Parameter] = []
        adamw_no_wd: list[nn.Parameter] = []

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if getattr(p, "udit_optim", "adamw") == "muon":
                muon_groups.append(
                    {
                        "params": [p],
                        "weight_decay": weight_decay,
                        "muon_num_slices": int(getattr(p, "udit_muon_slices", 1)),
                        "name": name,
                    }
                )
                continue

            no_wd = (
                p.ndim < 2
                or name.endswith(".bias")
                or "norm" in name
                or "adaln_tbl" in name
                or "uskip_gates" in name
                or name == "mask_token"
            )
            if no_wd:
                adamw_no_wd.append(p)
            else:
                adamw_wd.append(p)

        adamw_groups: list[dict[str, Any]] = []
        if adamw_wd:
            adamw_groups.append({"params": adamw_wd, "weight_decay": weight_decay})
        if adamw_no_wd:
            adamw_groups.append({"params": adamw_no_wd, "weight_decay": 0.0})
        return muon_groups, adamw_groups

    def enable_fp8_linear(self) -> int:
        """Replace eligible large `nn.Linear` layers with cached-weight `FastFP8Linear`."""
        from .fp8_linear import enable_fp8_linear as _enable_fp8

        self._fp8_linears = _enable_fp8(self)
        return len(self._fp8_linears)

    def refresh_fp8_weights(self) -> None:
        """Refresh cached FP8 weights for all enabled `FastFP8Linear` layers."""
        from .fp8_linear import refresh_fp8_weights as _refresh_fp8

        _refresh_fp8(self)

    def has_direct_grad_accum(self) -> bool:
        """Return True if direct BF16 gradient accumulation (`beta=1.0`) is supported."""
        fp8_mods = getattr(self, "_fp8_linears", None)
        if fp8_mods and any(
            isinstance(m, FastFP8Linear) and m._use_mxfp8() and m.weight.is_cuda for m in fp8_mods
        ):
            return True
        return has_native_train_ops() and any(
            blk.dw_conv.weight.is_cuda for blk in (*self.enc_conv, *self.dec_conv)
        )

    def set_direct_grad_accum(self, enabled: bool) -> None:
        """Enable or disable direct in-place `dW` accumulation (`beta=0.0/1.0`) across steps."""
        self._direct_grad_accum_enabled = bool(enabled)
        if not self._direct_grad_accum_enabled:
            self.clear_direct_grad_refs()

    def begin_grad_accum_step(self) -> None:
        """Pre-allocate zeroed BF16 `.grad` buffers for direct accumulation before micro-batch 0."""
        if not self._direct_grad_accum_enabled:
            return
        flags: list[torch.Tensor] = []
        fp8_mods = getattr(self, "_fp8_linears", None) or []
        with torch.inference_mode(False):
            for mod in fp8_mods:
                if (
                    isinstance(mod, FastFP8Linear)
                    and mod._use_mxfp8()
                    and mod.weight.requires_grad
                    and mod.weight.is_cuda
                    and mod.weight.dtype == torch.bfloat16
                ):
                    grad = torch.zeros_like(mod.weight)
                    mod.weight.grad = grad
                    mod._direct_grad_buf = grad
                    if mod._direct_beta_flag is None:
                        mod._direct_beta_flag = torch.zeros((1,), device="cpu", dtype=torch.int64)
                    else:
                        mod._direct_beta_flag[0] = 0
                    flags.append(mod._direct_beta_flag)
                elif isinstance(mod, FastFP8Linear):
                    mod._direct_grad_buf = None
                    mod._direct_beta_flag = None
            use_native_dw = has_native_train_ops()
            for blk in (*self.enc_conv, *self.dec_conv):
                w = blk.dw_conv.weight
                if use_native_dw and w.requires_grad and w.is_cuda and w.dtype == torch.bfloat16:
                    grad = torch.zeros(w.shape, device=w.device, dtype=w.dtype)
                    w.grad = grad
                    blk._direct_dw_grad_buf = grad
                    if blk._direct_beta_flag is None:
                        blk._direct_beta_flag = torch.zeros((1,), device="cpu", dtype=torch.int64)
                    else:
                        blk._direct_beta_flag[0] = 0
                    flags.append(blk._direct_beta_flag)
                else:
                    blk._direct_dw_grad_buf = None
                    blk._direct_beta_flag = None
        self._direct_beta_flags = flags

    def mark_first_micro_done(self) -> None:
        """Switch direct gradient accumulation from `beta=0.0` (overwrite) to `beta=1.0` (add)."""
        if self._direct_grad_accum_enabled:
            for fl in self._direct_beta_flags:
                fl[0] = 1

    def clear_direct_grad_refs(self) -> None:
        """Release references to pre-allocated `.grad` buffers after `optimizer.zero_grad()`."""
        fp8_mods = getattr(self, "_fp8_linears", None) or []
        for mod in fp8_mods:
            if isinstance(mod, FastFP8Linear):
                mod._direct_grad_buf = None
        for blk in (*self.enc_conv, *self.dec_conv):
            blk._direct_dw_grad_buf = None
        if not self._direct_grad_accum_enabled:
            for mod in fp8_mods:
                if isinstance(mod, FastFP8Linear):
                    mod._direct_beta_flag = None
            for blk in (*self.enc_conv, *self.dec_conv):
                blk._direct_beta_flag = None
            self._direct_beta_flags = []

    def compile_blocks(self, *, dynamic: bool = True) -> None:
        """Apply regional `torch.compile` per repeated block without altering `state_dict` keys.

        Regional compilation avoids unrolling all 44 blocks into a single monolithic graph and
        prevents recompilation storms across multi-aspect-ratio buckets and variable text lengths.
        """
        for blk in (*self.text_refiner, *self.dit_blocks, *self.enc_conv, *self.dec_conv):
            blk.compile(dynamic=dynamic)

    def _build_joint_attn_mask(
        self,
        text_mask: torch.Tensor | None,
        batch_size: int,
        text_len: int,
        n_vis: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if text_mask is None:
            return None
        valid_txt = text_mask.bool()
        valid_vis = torch.ones((batch_size, n_vis), device=device, dtype=torch.bool)
        valid_k = torch.cat([valid_txt, valid_vis], dim=1)  # [B, N_tot]
        return valid_k.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N_tot] broadcast over queries

    def _build_text_attn_mask(
        self, text_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Build sync-free NaN-safe `(attn_mask, row_valid_mask)` for the Text Refiner."""
        if text_mask is None:
            return None, None
        valid_txt = text_mask.bool()  # [B, L]
        any_valid = valid_txt.any(dim=1)  # [B]
        # Unmask slot 0 for any all-empty row so SDPA stays finite, then zero that row's output.
        first_col = valid_txt[:, :1] | (~any_valid).unsqueeze(1)
        safe_valid = torch.cat([first_col, valid_txt[:, 1:]], dim=1)
        return safe_valid.unsqueeze(1).unsqueeze(2), any_valid.view(-1, 1, 1, 1)

    def _should_ckpt_conv(self, block_idx: int, mode: str) -> bool:
        if mode in ("full", "conv_only"):
            return True
        if mode == "conv_half":
            return (block_idx % 2) == 0
        return False

    def _run_convnext(
        self,
        blk: ConvNeXtBlock,
        x_nhwc: torch.Tensor,
        adaln_conv: torch.Tensor,
        use_ckpt: bool,
        fp8_presynced: bool = False,
    ) -> torch.Tensor:
        if use_ckpt:
            return torch_checkpoint(blk, x_nhwc, adaln_conv, fp8_presynced, use_reentrant=False)
        return blk(x_nhwc, adaln_conv, fp8_presynced)

    def _run_dit_block(
        self,
        blk: TransformerBlock,
        x: torch.Tensor,
        adaln_mod: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        use_ckpt: bool,
        fp8_presynced: bool = False,
    ) -> torch.Tensor:
        if use_ckpt:
            return torch_checkpoint(
                blk,
                x,
                adaln_mod,
                cos,
                sin,
                attn_mask,
                False,
                None,
                None,
                0,
                None,
                None,
                None,
                None,
                None,
                fp8_presynced,
                use_reentrant=False,
            )
        return blk(x, adaln_mod, cos, sin, attn_mask, fp8_presynced=fp8_presynced)

    def _run_dit_block_packed(
        self,
        blk: TransformerBlock,
        x: torch.Tensor,
        adaln_mod: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        batch_idx: torch.Tensor,
        valid_u8: torch.Tensor,
        use_ckpt: bool,
        skip_z: torch.Tensor | None = None,
        uskip_gate: torch.Tensor | None = None,
        is_vis_u8: torch.Tensor | None = None,
        fp8_presynced: bool = False,
    ) -> torch.Tensor:
        if use_ckpt:
            return torch_checkpoint(
                blk,
                x,
                adaln_mod,
                cos,
                sin,
                None,
                False,
                None,
                cu_seqlens,
                max_seqlen,
                batch_idx,
                valid_u8,
                skip_z,
                uskip_gate,
                is_vis_u8,
                fp8_presynced,
                use_reentrant=False,
            )
        return blk(
            x,
            adaln_mod,
            cos,
            sin,
            None,
            False,
            None,
            cu_seqlens,
            max_seqlen,
            batch_idx,
            valid_u8,
            skip_z,
            uskip_gate,
            is_vis_u8,
            fp8_presynced,
        )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        txt_hidden: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        *,
        mask_ratio: float = 0.0,
        visible_indices: torch.Tensor | None = None,
        run_repa: bool = False,
        mask_generator: torch.Generator | None = None,
    ) -> UDiTOutput:
        """Forward pass of U-DiT-0.4B with optional Micro-Diffusion Token Masking and REPA-64.

        Args:
            x_t: Noised latent `[B, 32, H/8, W/8]`.
            t: Timesteps `[B]` in `[0, 1]`.
            txt_hidden: Qwen3.5-0.8B embeddings `[B, L, 1024]`.
            text_mask: Optional mask `[B, L]` (`1` real token, `0` pad).
            mask_ratio: Fraction of stride-32 tokens masked before Core DiT (`0.0` = full grid).
            visible_indices: Optional explicit `[B, N_vis]` long tensor on full `H32*W32` grid.
            run_repa: Compute REPA-64 predictions strictly on visible tokens after block 9.
            mask_generator: Optional RNG generator for deterministic token masking in tests.

        Returns:
            `UDiTOutput` containing `v_pred`, `vis_mask_32`, `visible_indices`, and `repa_pred`.
        """
        b, _, h8, w8 = x_t.shape
        if h8 % 4 != 0 or w8 % 4 != 0:
            raise ValueError(
                f"Latent spatial dims must be divisible by 4 (image % 32 == 0), got ({h8}, {w8})"
            )
        fp8_presynced = False
        if self.training and not torch.compiler.is_compiling():
            fp8_mods = getattr(self, "_fp8_linears", None)
            if fp8_mods:
                has_pre_hooks = any(
                    bool(getattr(mod, "_forward_pre_hooks", None)) for mod in fp8_mods
                )
                for mod in fp8_mods:
                    mod.ensure_fp8_weight()
                fp8_presynced = not has_pre_hooks
        h16, w16 = h8 // 2, w8 // 2
        h32, w32 = h8 // 4, w8 // 4
        n_img = h32 * w32
        seq_len = int(txt_hidden.shape[1])
        d = self.cfg.d_model
        c = self.cfg.c_conv
        device = x_t.device
        dtype = x_t.dtype

        use_ckpt_dit = (
            self.training
            and torch.is_grad_enabled()
            and self.cfg.grad_checkpointing in ("full", "dit_only")
        )
        conv_ckpt_mode = (
            self.cfg.grad_checkpointing if (self.training and torch.is_grad_enabled()) else "none"
        )

        # 1. Text Projector + Masked Attention Pooler + Global Conditioning
        # Zero masked pad slots up-front so arbitrary/non-finite pad values never leak into fwd/bwd.
        txt_in = (
            torch.where(text_mask.bool().unsqueeze(-1), txt_hidden, 0.0)
            if text_mask is not None
            else txt_hidden
        )
        h_txt = fp8_linear_forward(
            self.txt_proj, self.txt_proj_norm(txt_in), presynced=fp8_presynced
        )
        c_pool = self.txt_pooler(h_txt, text_mask)

        t_sin = sinusoidal_timestep_embedding(t, self.cfg.time_sin_dim).to(dtype)
        e_t = self.time_fc2(F.silu(self.time_fc1(t_sin)))
        e_pool = self.pool_fc(F.silu(c_pool))
        e = e_t + e_pool
        e_silu = F.silu(e)

        adaln_dit = self.adaln_dit(e_silu).view(b, 6, d)
        adaln_conv = self.adaln_conv(e_silu).view(b, 3, c)

        # Text Refiner (1D-RoPE, bidirectional with pad isolation)
        if seq_len > 0:
            cos_txt, sin_txt = compute_1d_rope_cos_sin(seq_len, self.cfg.rope_theta, device)
            txt_attn_mask, txt_row_valid = self._build_text_attn_mask(text_mask)
            for blk in self.text_refiner:
                h_txt = blk(
                    h_txt,
                    adaln_dit,
                    cos_txt,
                    sin_txt,
                    txt_attn_mask,
                    row_valid_mask=txt_row_valid,
                    fp8_presynced=fp8_presynced,
                )

        # 2. Input Stem (stride 8 -> stride 16)
        x_unshuf = F.pixel_unshuffle(x_t, 2)  # [B, 128, H/16, W/16]
        if x_unshuf.is_cuda:
            x_unshuf = x_unshuf.to(memory_format=torch.channels_last)
        h_conv = self.stem_conv(x_unshuf).permute(0, 2, 3, 1).contiguous()  # [B, H16, W16, C]

        # 3. Encoder ConvNeXt (stride 16)
        for idx, blk in enumerate(self.enc_conv):
            h_conv = self._run_convnext(
                blk,
                h_conv,
                adaln_conv,
                self._should_ckpt_conv(idx, conv_ckpt_mode),
                fp8_presynced,
            )
        h_enc64 = h_conv  # saved for skip fusion after Upsample

        # 4. Downsample (stride 16 -> stride 32; zero-copy channels_last [B, D, H32, W32])
        h_img = self.down_conv(h_enc64.permute(0, 3, 1, 2))
        h_img = h_img.permute(0, 2, 3, 1).reshape(b, n_img, d)  # [B, N_img, D]

        # 4b. Micro-Diffusion / MaskDiT Token Masking (before Core DiT)
        if visible_indices is None and not (0.0 <= mask_ratio < 1.0):
            raise ValueError(f"mask_ratio must be in [0, 1), got {mask_ratio}")
        do_mask = visible_indices is not None or mask_ratio > 0.0
        if do_mask:
            if visible_indices is None:
                n_vis = max(1, int(round(n_img * (1.0 - mask_ratio))))
                rand_scores = torch.rand((b, n_img), device=device, generator=mask_generator)
                vis_idx = torch.topk(rand_scores, k=n_vis, dim=1, largest=False).indices
                vis_idx, _ = torch.sort(vis_idx, dim=1)
            else:
                if visible_indices.ndim != 2 or int(visible_indices.shape[0]) != b:
                    raise ValueError(
                        f"visible_indices must have shape ({b}, N_vis), "
                        f"got {tuple(visible_indices.shape)}"
                    )
                n_vis = int(visible_indices.shape[1])
                if not (1 <= n_vis <= n_img):
                    raise ValueError(
                        f"visible_indices length N_vis={n_vis} must be in [1, {n_img}]"
                    )
                vis_idx = visible_indices.to(device=device, dtype=torch.long)

            vis_mask_flat = torch.zeros((b, n_img), device=device, dtype=torch.bool)
            vis_mask_flat.scatter_(1, vis_idx, True)
            vis_mask_32 = vis_mask_flat.view(b, h32, w32)

            gather_idx = vis_idx.unsqueeze(-1).expand(b, n_vis, d)
            h_vis = torch.gather(h_img, dim=1, index=gather_idx)
        else:
            vis_idx = None
            n_vis = n_img
            vis_mask_32 = torch.ones((b, h32, w32), device=device, dtype=torch.bool)
            h_vis = h_img

        # 5. Core Single-Stream DiT (26 blocks + 13 visual-only U-Skips)
        z = torch.cat([h_txt, h_vis], dim=1)  # [B, L + N_vis, D]
        cos_dit, sin_dit = compute_3d_mrope_cos_sin(
            text_mask=text_mask,
            batch_size=b,
            text_len=seq_len,
            h32=h32,
            w32=w32,
            rope_scaling=self.cfg.rope_scaling,
            base_grid=self.cfg.rope_base_grid,
            theta=self.cfg.rope_theta,
            visible_indices=vis_idx,
            device=device,
        )
        half = self.cfg.n_dit_blocks // 2
        uskip_saved: list[torch.Tensor | None] = [None] * half
        repa_pred: torch.Tensor | None = None

        use_packed_flash = (
            _CAN_VARLEN_FLASH
            and text_mask is not None
            and device.type == "cuda"
            and dtype in (torch.bfloat16, torch.float16)
            and self.cfg.d_head <= 256
        )
        if use_packed_flash:
            assert text_mask is not None
            n_tot = seq_len + n_vis
            total_slots = b * n_tot
            with torch.no_grad():
                valid_txt = text_mask.bool()
                valid_vis = torch.ones((b, n_vis), device=device, dtype=torch.bool)
                valid_k = torch.cat([valid_txt, valid_vis], dim=1)  # [B, N_tot]

                seqlens = valid_k.sum(dim=1, dtype=torch.int32)
                cu_seqlens = torch.zeros((b + 1,), device=device, dtype=torch.int32)
                torch.cumsum(seqlens, dim=0, out=cu_seqlens[1:])

                flat_valid = valid_k.reshape(-1)
                packed_slot = torch.cumsum(flat_valid.to(torch.int64), dim=0) - 1
                dst_slot = torch.where(flat_valid, packed_slot, total_slots)

                half_d = self.cfg.d_head // 2
                cos_flat = cos_dit.squeeze(1).expand(b, n_tot, half_d).reshape(total_slots, half_d)
                sin_flat = sin_dit.squeeze(1).expand(b, n_tot, half_d).reshape(total_slots, half_d)
                cos_p = (
                    torch.zeros((total_slots + 1, half_d), device=device, dtype=cos_dit.dtype)
                    .index_copy_(0, dst_slot, cos_flat)[:total_slots]
                    .unsqueeze(1)
                    .contiguous()
                    .clone()
                )
                sin_p = (
                    torch.zeros((total_slots + 1, half_d), device=device, dtype=sin_dit.dtype)
                    .index_copy_(0, dst_slot, sin_flat)[:total_slots]
                    .unsqueeze(1)
                    .contiguous()
                    .clone()
                )
                b_ids_flat = (
                    torch.arange(b, device=device, dtype=torch.int32)
                    .unsqueeze(1)
                    .expand(b, n_tot)
                    .reshape(-1)
                )
                batch_idx = (
                    torch.zeros((total_slots + 1,), device=device, dtype=torch.int32)
                    .index_copy_(0, dst_slot, b_ids_flat)[:total_slots]
                    .clone()
                )
                valid_u8 = (
                    torch.arange(total_slots, device=device, dtype=torch.int32) < cu_seqlens[-1]
                ).to(torch.uint8)
                vis_packed_idx = dst_slot.view(b, n_tot)[:, seq_len:].reshape(-1)
                if self.cfg.uskip_visual_only:
                    is_vis_flat = torch.cat(
                        [
                            torch.zeros((b, seq_len), device=device, dtype=torch.uint8),
                            torch.ones((b, n_vis), device=device, dtype=torch.uint8),
                        ],
                        dim=1,
                    ).reshape(-1)
                    is_vis_u8 = (
                        torch.zeros((total_slots + 1,), device=device, dtype=torch.uint8)
                        .index_copy_(0, dst_slot, is_vis_flat)[:total_slots]
                        .clone()
                    )
                else:
                    is_vis_u8 = valid_u8

            # Materialize z_p as a non-view tensor so dit_blocks[0] shares the exact Dynamo frame
            # with dit_blocks[1..25] (avoiding x._base view-vs-non-view recompilation guards).
            z_p = (
                torch.zeros((total_slots + 1, d), device=device, dtype=dtype)
                .index_copy(0, dst_slot, z.reshape(total_slots, d))[:total_slots]
                .clone()
            )

            for i, blk in enumerate(self.dit_blocks):
                skip_z: torch.Tensor | None = None
                uskip_gate: torch.Tensor | None = None
                if i == half:
                    # For the middle decoder block (i == half), skip_z aliases z_p; apply inline
                    # so Dynamo never sees duplicate tensor inputs to autograd.Function.apply.
                    src_i = (self.cfg.n_dit_blocks - 1) - i
                    uskip_saved[src_i] = None
                    gate = self.uskip_gates[src_i].view(1, d)
                    z_p = z_p + (gate * z_p) * is_vis_u8.to(dtype).unsqueeze(1)
                elif i > half:
                    src_i = (self.cfg.n_dit_blocks - 1) - i
                    skip_z = uskip_saved[src_i]
                    assert skip_z is not None
                    uskip_gate = self.uskip_gates[src_i]
                    uskip_saved[src_i] = None

                z_p = self._run_dit_block_packed(
                    blk,
                    z_p,
                    adaln_dit,
                    cos_p,
                    sin_p,
                    cu_seqlens,
                    n_tot,
                    batch_idx,
                    valid_u8,
                    use_ckpt_dit,
                    skip_z,
                    uskip_gate,
                    is_vis_u8 if skip_z is not None else None,
                    fp8_presynced,
                )

                if i < half:
                    uskip_saved[i] = z_p

                if run_repa and self.repa_head is not None and i == self.cfg.repa_tap_block:
                    vis_toks = z_p.index_select(0, vis_packed_idx).view(b, n_vis, d)
                    repa_pred = self.repa_head(vis_toks)

            # 5b. Unmask: gather packed visual tokens back into [B, N_vis, D]
            h_vis_out = z_p.index_select(0, vis_packed_idx).view(b, n_vis, d)
        else:
            joint_mask = self._build_joint_attn_mask(text_mask, b, seq_len, n_vis, device)

            for i, blk in enumerate(self.dit_blocks):
                if i >= half:
                    src_i = (self.cfg.n_dit_blocks - 1) - i
                    skip_z = uskip_saved[src_i]
                    assert skip_z is not None
                    gate = self.uskip_gates[src_i].view(1, 1, d)
                    if self.cfg.uskip_visual_only:
                        z_vis_upd = z[:, seq_len:, :] + gate * skip_z[:, seq_len:, :]
                        z = torch.cat([z[:, :seq_len, :], z_vis_upd], dim=1)
                    else:
                        z = z + gate * skip_z
                    uskip_saved[src_i] = None

                z = self._run_dit_block(
                    blk,
                    z,
                    adaln_dit,
                    cos_dit,
                    sin_dit,
                    joint_mask,
                    use_ckpt_dit,
                    fp8_presynced,
                )

                if i < half:
                    uskip_saved[i] = z

                if run_repa and self.repa_head is not None and i == self.cfg.repa_tap_block:
                    repa_pred = self.repa_head(z[:, seq_len:, :])

            # 5b. Unmask: drop text, scatter visible tokens back onto full H32 x W32 grid
            h_vis_out = z[:, seq_len:, :]
        if vis_idx is not None:
            mask_canvas = self.mask_token.to(dtype).expand(b, n_img, d)
            scatter_idx = vis_idx.unsqueeze(-1).expand(b, n_vis, d)
            h_full = mask_canvas.scatter(1, scatter_idx, h_vis_out)
        else:
            h_full = h_vis_out

        # 6. Upsample (stride 32 -> stride 16) + Skip Fusion
        # Direct NHWC pixel-shuffle avoids intermediate NCHW contiguous copies.
        up = (
            fp8_linear_forward(self.up_conv, h_full, presynced=fp8_presynced)
            .view(b, h32, w32, c, 2, 2)
            .permute(0, 1, 4, 2, 5, 3)
            .reshape(b, h16, w16, c)
        )
        fused = torch.cat([up, h_enc64], dim=-1)  # [B, H16, W16, 2C]
        h_dec = fp8_linear_forward(
            self.skip_conv, self.skip_norm(fused), presynced=fp8_presynced
        )  # [B, H16, W16, C]

        # 7. Decoder ConvNeXt (stride 16)
        for idx, blk in enumerate(self.dec_conv):
            h_dec = self._run_convnext(
                blk,
                h_dec,
                adaln_conv,
                self._should_ckpt_conv(len(self.enc_conv) + idx, conv_ckpt_mode),
                fp8_presynced,
            )

        # 8. Output Head (stride 16 -> stride 8)
        g_out = adaln_conv[:, 0, :] + self.out_adaln_tbl[0, :]
        b_out = adaln_conv[:, 1, :] + self.out_adaln_tbl[1, :]
        h_out = fused_rmsnorm_adaln(
            h_dec.reshape(b, h16 * w16, c), self.out_norm.weight, g_out, b_out, self.out_norm.eps
        )
        h_out_cl = h_out.view(b, h16, w16, c).permute(0, 3, 1, 2)  # zero-copy channels_last
        v_pred = F.pixel_shuffle(self.out_conv(h_out_cl), 2)  # [B, 32, H/8, W/8]

        return UDiTOutput(
            v_pred=v_pred,
            vis_mask_32=vis_mask_32,
            visible_indices=vis_idx,
            repa_pred=repa_pred,
        )


def compute_weighted_rf_loss(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    vis_mask_32: torch.Tensor,
    mask_loss_weight: float = 0.1,
) -> torch.Tensor:
    """Weighted Rectified Flow MSE on `[B, C, H/8, W/8]` (1.0 visible, `mask_loss_weight` masked).

    Returns the normalized weighted mean in FP32 so step-0 loss stays ~2.0 (`[1.8, 2.2]`)
    independent of `mask_ratio`.
    """
    mask_8 = vis_mask_32.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)  # [B, H/8, W/8]
    w_m = float(mask_loss_weight)
    weights = (mask_8.to(torch.float32) * (1.0 - w_m) + w_m).unsqueeze(1)  # [B, 1, H/8, W/8]
    sq_err = (v_pred.float() - v_target.float()).pow(2)
    denom = (weights.sum() * float(v_pred.shape[1])).clamp_min(1.0)
    return (sq_err * weights).sum() / denom


def compute_masked_repa_loss(
    repa_pred: torch.Tensor,
    dino_target: torch.Tensor,
    visible_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cosine distance `1 - cos_sim` between `repa_pred [B, N_vis, 2, 2, D]` and DINOv3-PCA.

    Maps stride-32 token `(iy, ix)` directly to its exact `2x2` DINO stride-16 patch block
    `(2*iy:2*iy+2, 2*ix:2*ix+2)` in `[B, H/16, W/16, 64]`.
    """
    b, h16, w16, d_dino = dino_target.shape
    if h16 % 2 != 0 or w16 % 2 != 0:
        raise ValueError(
            f"dino_target spatial dims must be even (2x2 stride-32 blocks), got ({h16}, {w16})"
        )
    h32, w32 = h16 // 2, w16 // 2
    target_grid = (
        dino_target.reshape(b, h32, 2, w32, 2, d_dino)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(b, h32 * w32, 2, 2, d_dino)
    )
    if visible_indices is not None:
        idx = visible_indices.reshape(b, -1, 1, 1, 1).expand(
            b, visible_indices.shape[1], 2, 2, d_dino
        )
        target_vis = torch.gather(target_grid, dim=1, index=idx)
    else:
        target_vis = target_grid
    cos = F.cosine_similarity(repa_pred.float(), target_vis.float(), dim=-1, eps=1e-8)
    return (1.0 - cos).mean()
