"""WSD LR schedule, linear parameter schedules, and stratified shifted Logit-Normal sampling."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class WSDSchedule:
    """Warmup-Stable-Decay (WSD) learning-rate multiplier schedule.

    - Steps `[0, warmup_steps)`: linear ramp from `0 -> 1.0`.
    - Stable phase: constant `1.0` indefinitely until decay is triggered.
    - Optional linear decay: when `decay_steps > 0` and `decay_start_step` is set, decays
      linearly from `1.0 -> min_lr_ratio` over `decay_steps`, clamping at `min_lr_ratio`.
    """

    warmup_steps: int = 2000
    decay_steps: int = 0
    decay_start_step: int | None = None
    min_lr_ratio: float = 0.0

    def start_decay(self, at_step: int, decay_steps: int) -> None:
        """Activate linear decay starting from `at_step` over `decay_steps`."""
        self.decay_start_step = max(0, int(at_step))
        self.decay_steps = max(1, int(decay_steps))

    def lr_scale(self, step: int) -> float:
        """Return multiplicative LR factor for optimizer step `step` (1-indexed recommended)."""
        s = max(0, int(step))
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return float(s + 1) / float(self.warmup_steps)
        if (
            self.decay_steps > 0
            and self.decay_start_step is not None
            and s >= self.decay_start_step
        ):
            prog = float(s - self.decay_start_step) / float(max(1, self.decay_steps))
            prog = min(max(prog, 0.0), 1.0)
            return 1.0 + (self.min_lr_ratio - 1.0) * prog
        return 1.0

    def state_dict(self) -> dict[str, int | float | None]:
        """Serialize WSD state for resumable checkpoints."""
        return {
            "warmup_steps": self.warmup_steps,
            "decay_steps": self.decay_steps,
            "decay_start_step": self.decay_start_step,
            "min_lr_ratio": self.min_lr_ratio,
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, int | float | None]) -> WSDSchedule:
        """Restore WSD state from checkpoint dictionary."""
        ws = data.get("warmup_steps", 2000)
        dsteps = data.get("decay_steps", 0)
        ds = data.get("decay_start_step")
        mlr = data.get("min_lr_ratio", 0.0)
        return cls(
            warmup_steps=int(ws) if ws is not None else 0,
            decay_steps=int(dsteps) if dsteps is not None else 0,
            decay_start_step=int(ds) if ds is not None else None,
            min_lr_ratio=float(mlr) if mlr is not None else 0.0,
        )

    def load_state_dict(self, data: dict[str, int | float | None]) -> None:
        """Restore WSD state in-place from a serialized `state_dict()` dictionary."""
        restored = self.from_state_dict(data)
        self.warmup_steps = restored.warmup_steps
        self.decay_steps = restored.decay_steps
        self.decay_start_step = restored.decay_start_step
        self.min_lr_ratio = restored.min_lr_ratio


@dataclass
class LinearSchedule:
    """Linear interpolation schedule (used for `lambda_repa` and Stage 3 `mask_ratio` decay)."""

    start: float
    end: float
    total_steps: int = 0

    def value(self, step: int) -> float:
        """Return interpolated scalar at `step`."""
        if self.total_steps <= 0 or abs(self.end - self.start) < 1e-12:
            return float(self.start)
        frac = min(max(float(step) / float(self.total_steps), 0.0), 1.0)
        return float(self.start + (self.end - self.start) * frac)


def shift_timesteps(t: torch.Tensor, alpha: float) -> torch.Tensor:
    """Apply resolution-dependent flow time shift `t' = (alpha * t) / (1 + (alpha - 1) * t)`."""
    if alpha <= 0.0:
        raise ValueError(f"shift_timesteps requires alpha > 0.0, got {alpha}")
    if abs(alpha - 1.0) < 1e-6:
        return t
    return (alpha * t) / (1.0 + (alpha - 1.0) * t)


def sample_stratified_logit_normal_t(
    batch_size: int,
    shift_alpha: float = 2.0,
    device: torch.device | str = "cpu",
    *,
    std: float = 1.0,
    mean: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample stratified Logit-Normal timesteps and apply flow shift `alpha`.

    Draws one uniform quantile per stratum `[(i + u_i) / B]` (shuffled across the batch),
    maps via inverse normal CDF (`erfinv`) -> `sigmoid` -> resolution shift `alpha`.
    """
    if batch_size < 0:
        raise ValueError(f"batch_size must be >= 0, got {batch_size}")
    if std < 0.0:
        raise ValueError(f"std must be >= 0.0, got {std}")
    if shift_alpha <= 0.0:
        raise ValueError(f"shift_alpha must be > 0.0, got {shift_alpha}")
    if batch_size == 0:
        return torch.empty((0,), device=device, dtype=torch.float32)

    u = torch.rand(batch_size, device=device, dtype=torch.float32, generator=generator)
    strata = (torch.arange(batch_size, device=device, dtype=torch.float32) + u) / float(batch_size)
    strata = strata.clamp(1e-5, 1.0 - 1e-5)
    perm = torch.randperm(batch_size, device=device, generator=generator)
    strata = strata[perm]

    # Standard normal inverse CDF: Phi^{-1}(p) = sqrt(2) * erfinv(2*p - 1)
    z = mean + std * (2.0**0.5) * torch.erfinv(2.0 * strata - 1.0)
    t = torch.sigmoid(z)
    t_shifted = shift_timesteps(t, shift_alpha)
    return t_shifted.clamp(1e-4, 1.0 - 1e-4)
