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

logger = logging.getLogger(__name__)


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
                rows = int(p.shape[0])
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

                buf = state["momentum_buffer"]
                g_f32 = p.grad.detach().float()
                buf_f32 = buf.float()
                buf_f32.mul_(beta).add_(g_f32, alpha=1.0 - beta)
                copy_stochastic_bf16_(buf, buf_f32)

                u_f32 = g_f32.mul(1.0 - beta).add_(buf_f32, alpha=beta) if nesterov else buf_f32

                slice_rows = rows // num_slices
                if num_slices == 1:
                    orth_f32 = newton_schulz_5_bf16(u_f32, ns_steps=ns_steps).float()
                else:
                    parts = [
                        newton_schulz_5_bf16(
                            u_f32[s * slice_rows : (s + 1) * slice_rows], ns_steps=ns_steps
                        ).float()
                        for s in range(num_slices)
                    ]
                    orth_f32 = torch.cat(parts, dim=0)

                if self.fp32_master_weights:
                    master = state["master_param"]
                    if wd != 0.0:
                        master.mul_(1.0 - lr * wd)
                    master.add_(orth_f32, alpha=-lr)
                    p.copy_(master.to(p.dtype))
                else:
                    p_f32 = p.detach().float()
                    if wd != 0.0:
                        p_f32.mul_(1.0 - lr * wd)
                    p_f32.add_(orth_f32, alpha=-lr)
                    copy_stochastic_bf16_(p, p_f32)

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
                step_t = state["step"]
                g = p.grad.detach().float()
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                bc1 = 1.0 - beta1**step_t
                bc2 = 1.0 - beta2**step_t
                step_size = lr / bc1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

                if self.fp32_master_weights:
                    master = state["master_param"]
                    if wd != 0.0:
                        master.mul_(1.0 - lr * wd)
                    master.addcdiv_(exp_avg, denom, value=-step_size)
                    p.copy_(master.to(p.dtype))
                else:
                    p_f32 = p.detach().float()
                    if wd != 0.0:
                        p_f32.mul_(1.0 - lr * wd)
                    p_f32.addcdiv_(exp_avg, denom, value=-step_size)
                    copy_stochastic_bf16_(p, p_f32)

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

            opt = bnb.optim.AdamW8bit(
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

    def clip_grad_norm(self) -> tuple[float, float]:
        """Separately clip Muon and AdamW groups and return `(gnorm_muon, gnorm_adamw)` pre-clip."""
        gn_muon = float(
            nn.utils.clip_grad_norm_(self.muon_params, max_norm=self.grad_clip_norm).item()
            if self.muon_params
            else 0.0
        )
        gn_adamw = float(
            nn.utils.clip_grad_norm_(self.adamw_params, max_norm=self.grad_clip_norm).item()
            if self.adamw_params
            else 0.0
        )
        return gn_muon, gn_adamw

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
        self.adamw.load_state_dict(state["adamw"])
