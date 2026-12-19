"""Dual CPU EMA (0.999 and 0.9997) with zero VRAM overhead and safe in-place GPU weight swap."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn as nn


class DualCPUEMA:
    """Maintains two independent EMA weight shadow dicts strictly in system RAM (0 GB VRAM).

    Tracks all backbone parameters (excluding auxiliary training-only heads `repa_head.*`).
    Updates every `update_every` optimizer steps using `eff_decay = decay ** steps_since`.
    """

    def __init__(
        self,
        model: nn.Module,
        decays: tuple[float, float] = (0.999, 0.9997),
        update_every: int = 10,
        dtype: torch.dtype = torch.float32,
        use_warmup: bool = True,
    ) -> None:
        self.fast_decay = float(decays[0])
        self.slow_decay = float(decays[1])
        self.update_every = max(1, int(update_every))
        self.dtype = dtype
        self.use_warmup = bool(use_warmup)
        self.steps_since_update = 0

        self.fast: dict[str, torch.Tensor] = {}
        self.slow: dict[str, torch.Tensor] = {}
        for name, p in self._iter_backbone_params(model):
            cpu_copy = p.detach().to(device="cpu", dtype=self.dtype, copy=True)
            self.fast[name] = cpu_copy
            self.slow[name] = cpu_copy.clone()

    @staticmethod
    def _iter_backbone_params(model: nn.Module) -> Iterator[tuple[str, nn.Parameter]]:
        for name, p in model.named_parameters():
            if name.startswith("repa_head."):
                continue
            yield name, p

    def _effective_decay(self, target_decay: float, step: int, delta_steps: int) -> float:
        d = target_decay
        if self.use_warmup:
            warmup_d = float(1 + step) / float(10 + step)
            d = min(d, warmup_d)
        return d ** float(max(1, delta_steps))

    @torch.no_grad()
    def maybe_update(self, model: nn.Module, step: int, force: bool = False) -> bool:
        """Update both CPU EMA dicts when `update_every` steps have elapsed (or `force=True`)."""
        self.steps_since_update += 1
        if not force and step != 1 and self.steps_since_update < self.update_every:
            return False

        delta = self.steps_since_update
        self.steps_since_update = 0
        d_fast = self._effective_decay(self.fast_decay, step, delta)
        d_slow = self._effective_decay(self.slow_decay, step, delta)

        for name, p in self._iter_backbone_params(model):
            src = p.detach().to(device="cpu", dtype=self.dtype)
            self.fast[name].lerp_(src, 1.0 - d_fast)
            self.slow[name].lerp_(src, 1.0 - d_slow)
        return True

    def _get_shadow(self, which: str) -> dict[str, torch.Tensor]:
        if which == "fast":
            return self.fast
        if which == "slow":
            return self.slow
        raise ValueError(f"Unknown EMA shadow {which!r}; expected 'fast' or 'slow'.")

    @contextlib.contextmanager
    def swap_to_model(self, model: nn.Module, which: str = "fast") -> Iterator[None]:
        """Temporarily replace GPU model weights with CPU EMA without duplicating VRAM."""
        shadow = self._get_shadow(which)
        backup_cpu: dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, p in self._iter_backbone_params(model):
                    backup_cpu[name] = p.detach().to(device="cpu", copy=True)
                    p.copy_(shadow[name].to(device=p.device, dtype=p.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, p in self._iter_backbone_params(model):
                    if name in backup_cpu:
                        p.copy_(backup_cpu[name].to(device=p.device, dtype=p.dtype))

    def copy_from_model(self, model: nn.Module) -> None:
        """Reset both EMA shadows to match current model weights (used for `--init-from`)."""
        with torch.no_grad():
            for name, p in self._iter_backbone_params(model):
                cpu_copy = p.detach().to(device="cpu", dtype=self.dtype, copy=True)
                self.fast[name].copy_(cpu_copy)
                self.slow[name].copy_(cpu_copy)
        self.steps_since_update = 0

    def export_ema_state_dict(
        self, which: str = "fast", dtype: torch.dtype = torch.bfloat16
    ) -> dict[str, torch.Tensor]:
        """Export a compact inference-only backbone state dict from the selected CPU EMA."""
        shadow = self._get_shadow(which)
        return {k: v.to(dtype=dtype).cpu().clone() for k, v in shadow.items()}

    def state_dict(self) -> dict[str, Any]:
        """Serialize both CPU EMA dicts and update metadata."""
        return {
            "fast_decay": self.fast_decay,
            "slow_decay": self.slow_decay,
            "update_every": self.update_every,
            "steps_since_update": self.steps_since_update,
            "fast": self.fast,
            "slow": self.slow,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore both CPU EMA dicts from a checkpoint."""
        self.steps_since_update = int(state.get("steps_since_update", 0))
        fast_in = state.get("fast", {})
        slow_in = state.get("slow", {})
        for k in self.fast:
            if k in fast_in:
                self.fast[k].copy_(fast_in[k].to(device="cpu", dtype=self.dtype))
            if k in slow_in:
                self.slow[k].copy_(slow_in[k].to(device="cpu", dtype=self.dtype))
