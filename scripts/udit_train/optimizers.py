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


if _HAS_TRITON:

    @triton.jit
    def _bmm_sym_xxt_fp16acc_kernel(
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
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_n < pid_m:
            return
        pid_b = tl.program_id(2)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        a_ptrs = (
            a_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        )
        b_ptrs = (
            a_ptr + pid_b * stride_ab + offs_n[None, :] * stride_am + offs_k[:, None] * stride_ak
        )
        acc = tl.zeros((BM, BN), dtype=tl.float16)
        for _k in range(0, K, BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, out_dtype=tl.float16)
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_ak
        c_ptrs = (
            c_ptr + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        )
        tl.store(c_ptrs, acc)
        if pid_m != pid_n:
            ct_ptrs = (
                c_ptr
                + pid_b * stride_cb
                + offs_n[:, None] * stride_cm
                + offs_m[None, :] * stride_cn
            )
            tl.store(ct_ptrs, tl.trans(acc))

    @triton.jit
    def _bmm_sym_gram_poly_kernel(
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
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_n < pid_m:
            return
        pid_b = tl.program_id(2)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        a_ptrs = (
            g_ptr + pid_b * stride_gb + offs_m[:, None] * stride_gm + offs_k[None, :] * stride_gn
        )
        b_ptrs = (
            g_ptr + pid_b * stride_gb + offs_k[:, None] * stride_gm + offs_n[None, :] * stride_gn
        )
        acc = tl.zeros((BM, BN), dtype=tl.float16)
        for _k in range(0, M, BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, out_dtype=tl.float16)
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
    def _bmm_add_fp16acc_kernel(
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
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = tl.program_id(2)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        a_ptrs = (
            a_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        )
        b_ptrs = (
            b_ptr + pid_b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        )
        acc = tl.zeros((BM, BN), dtype=tl.float16)
        for _k in range(0, K, BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, out_dtype=tl.float16)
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


def _newton_schulz_5_fp16acc_triton(x_fp16: torch.Tensor, ns_steps: int = 5) -> torch.Tensor:
    """Run Newton-Schulz-5 on normalized `[S, M, K]` FP16 tensor (`M <= K`, dims % 64 == 0)."""
    a_c, b_c, c_c = 3.4445, -4.7750, 2.0315
    s, m, k = int(x_fp16.shape[0]), int(x_fp16.shape[1]), int(x_fp16.shape[2])
    if (m % 128) == 0 and (k % 128) == 0:
        bm, bk, nw, ns = 128, 64, 8, 3
    else:
        bm, bk, nw, ns = 64, 64, 4, 3

    cur = x_fp16.contiguous()
    if ns_steps <= 0:
        return cur

    gram = torch.empty((s, m, m), device=cur.device, dtype=torch.float16)
    b_mat = torch.empty((s, m, m), device=cur.device, dtype=torch.float16)
    buf_a = torch.empty((s, m, k), device=cur.device, dtype=torch.float16)
    buf_b = (
        torch.empty((s, m, k), device=cur.device, dtype=torch.float16) if ns_steps > 1 else buf_a
    )

    grid_mm = (m // bm, m // bm, s)
    grid_mk = (m // bm, k // bm, s)
    for step_i in range(ns_steps):
        dst = buf_a if (step_i & 1) == 0 else buf_b
        _bmm_sym_xxt_fp16acc_kernel[grid_mm](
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
            BM=bm,
            BN=bm,
            BK=bk,
            num_warps=nw,
            num_stages=ns,
        )
        _bmm_sym_gram_poly_kernel[grid_mm](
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
            BM=bm,
            BN=bm,
            BK=bk,
            num_warps=nw,
            num_stages=ns,
        )
        _bmm_add_fp16acc_kernel[grid_mk](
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
            BM=bm,
            BN=bm,
            BK=bk,
            num_warps=nw,
            num_stages=ns,
        )
        cur = dst
    return cur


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


def _muon_norm_fp16_eager(x_in: torch.Tensor) -> torch.Tensor:
    xf = x_in.float()
    norm = torch.linalg.vector_norm(xf, dim=(1, 2), keepdim=True).clamp_min(1e-7)
    return (xf / norm).to(torch.float16)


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
    bits = xf.view(torch.int32)
    rand_u16 = torch.randint(
        0, 65536, size=bits.shape, device=bits.device, dtype=torch.int32, generator=generator
    )
    rounded_bits = (bits + rand_u16) & (-65536)
    rounded_f32 = rounded_bits.view(torch.float32)
    safe_f32 = torch.where(torch.isfinite(xf), rounded_f32, xf)
    return safe_f32.to(torch.bfloat16)


def copy_stochastic_bf16_(
    dst: torch.Tensor, src_fp32: torch.Tensor, generator: torch.Generator | None = None
) -> None:
    """Update a BF16 tensor in-place from FP32 using stochastic rounding (no-op if FP32 dst)."""
    if dst.dtype == torch.bfloat16:
        dst.copy_(stochastic_round_fp32_to_bf16(src_fp32, generator=generator))
    else:
        dst.copy_(src_fp32.to(dst.dtype))


_MUON_MAX_CHUNK_ELEMS = 16_777_216  # ~64 MiB FP32 per batched chunk


def _newton_schulz_5_bf16_batched(grad_3d: torch.Tensor, ns_steps: int = 5) -> torch.Tensor:
    """Compute approximate orthogonal factors for a batch `[S, rows, cols]` via NS-5.

    On CUDA when the reduced `(r_ns, c_ns)` dimensions are divisible by 64 and Triton is available,
    uses symmetric FP16-accumulate Triton kernels (faster and ~2.8x closer to FP32 than BF16).
    """
    rows, cols = int(grad_3d.shape[1]), int(grad_3d.shape[2])
    transposed = rows > cols
    r_ns, c_ns = (cols, rows) if transposed else (rows, cols)
    aspect_scale = math.sqrt(max(1.0, float(rows) / float(cols)))

    if grad_3d.is_cuda and _HAS_TRITON and (r_ns % 64) == 0 and (c_ns % 64) == 0:
        x_in = grad_3d.transpose(1, 2) if transposed else grad_3d
        _, _, norm_fn = _get_compiled_muon_ops()
        x_fp16 = norm_fn(x_in)
        out_fp16 = _newton_schulz_5_fp16acc_triton(x_fp16, ns_steps=ns_steps)
        if transposed:
            out_fp16 = out_fp16.transpose(1, 2).contiguous()
        return out_fp16 * aspect_scale

    a, b, c = 3.4445, -4.7750, 2.0315
    s = int(grad_3d.shape[0])
    x = grad_3d.to(torch.bfloat16)
    if transposed:
        x = x.transpose(1, 2).contiguous()

    xf = x.float()
    norm = xf.flatten(1).norm(dim=1).clamp_min(1e-7).view(s, 1, 1)
    x = (xf / norm).to(torch.bfloat16)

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
    x = grad_2d.to(torch.bfloat16)
    transposed = rows > cols
    if transposed:
        x = x.t().contiguous()

    norm = x.float().norm().clamp_min(1e-7)
    x = (x.float() / norm).to(torch.bfloat16)

    for _ in range(ns_steps):
        gram = torch.matmul(x, x.t())  # [r_ns, r_ns] where r_ns <= c_ns
        gram2 = torch.matmul(gram, gram)
        b_mat = b * gram + c * gram2
        x = a * x + torch.matmul(b_mat, x)

    if transposed:
        x = x.t().contiguous()
    aspect_scale = math.sqrt(max(1.0, float(rows) / float(cols)))
    return x * aspect_scale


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

            for start in range(0, len(items), chunk_size):
                chunk = items[start : start + chunk_size]
                k = len(chunk)
                params = [p for p, _ in chunk]
                bufs = [st["momentum_buffer"] for _, st in chunk]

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
            .to(dtype=torch.float32)
            if self.muon_params
            else torch.zeros((), device=ref_dev, dtype=torch.float32)
        )
        gn_adamw_t = (
            nn.utils.clip_grad_norm_(self.adamw_params, max_norm=self.grad_clip_norm)
            .detach()
            .to(dtype=torch.float32)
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
