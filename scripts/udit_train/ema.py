"""Dual CPU EMA (0.999 and 0.9997) with zero VRAM overhead and safe in-place GPU weight swap."""

from __future__ import annotations

import contextlib
import queue
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass(slots=True)
class _EMAJob:
    params: list[tuple[str, torch.Tensor]]
    d_fast: float
    d_slow: float
    ready_event: Any | None
    device: torch.device


class DualCPUEMA:
    """Maintains two independent EMA weight shadow dicts strictly in system RAM (0 GB VRAM).

    Tracks all backbone parameters (excluding auxiliary training-only heads `repa_head.*`).
    Updates every `update_every` optimizer steps using `eff_decay = decay ** steps_since`.

    When `async_update=True`, updates run on a background daemon thread using tiny
    double-buffered staging slots sized to the largest single parameter (avoiding full-model
    pinned RAM allocation) and a single reusable FP32 scratch buffer.
    """

    def __init__(
        self,
        model: nn.Module,
        decays: tuple[float, float] = (0.999, 0.9997),
        update_every: int = 10,
        dtype: torch.dtype = torch.float32,
        use_warmup: bool = True,
        async_update: bool = False,
    ) -> None:
        self.fast_decay = float(decays[0])
        self.slow_decay = float(decays[1])
        self.update_every = max(1, int(update_every))
        self.dtype = dtype
        self.use_warmup = bool(use_warmup)
        self.async_update = bool(async_update)
        self.steps_since_update = 0

        self.fast: dict[str, torch.Tensor] = {}
        self.slow: dict[str, torch.Tensor] = {}
        self._max_numel = 0
        for name, p in self._iter_backbone_params(model):
            cpu_copy = p.detach().to(device="cpu", dtype=self.dtype, copy=True)
            self.fast[name] = cpu_copy
            self.slow[name] = cpu_copy.clone()
            self._max_numel = max(self._max_numel, int(p.numel()))

        # Keep double-buffered pinned staging around ~16 MiB per BF16 slot so many small/medium
        # parameters share one DMA sync without inflating host RAM on 16 GB machines.
        self._chunk_target_numel = max(self._max_numel, 8_388_608)
        self._scratch_fp32: torch.Tensor | None = None
        self._staging_slots: dict[torch.dtype, list[torch.Tensor]] = {}
        self._copy_stream: Any | None = None
        self._copy_stream_device: torch.device | None = None
        self._slot_events: list[Any] | None = None

        self._exc_lock = threading.Lock()
        self._worker_exc: BaseException | None = None
        self._copy_done = threading.Event()
        self._update_done = threading.Event()
        self._copy_done.set()
        self._update_done.set()

        self._job_queue: queue.Queue[_EMAJob | None] | None = None
        self._worker_thread: threading.Thread | None = None
        self._async_enabled = False
        if self.async_update:
            self._start_worker()

    def _start_worker(self) -> None:
        self._job_queue = queue.Queue()
        self._async_enabled = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="udit-cpu-ema"
        )
        self._worker_thread.start()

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

    def _raise_if_failed(self) -> None:
        with self._exc_lock:
            exc = self._worker_exc
            self._worker_exc = None
        if exc is not None:
            raise RuntimeError("Background DualCPUEMA update failed") from exc

    def _get_fp32_scratch(self, numel: int) -> torch.Tensor:
        if self._scratch_fp32 is None or int(self._scratch_fp32.numel()) < numel:
            alloc_n = max(numel, self._max_numel)
            self._scratch_fp32 = torch.empty(alloc_n, device="cpu", dtype=self.dtype)
        return self._scratch_fp32[:numel]

    def _get_staging_slots(self, dtype: torch.dtype, numel: int, pin: bool) -> list[torch.Tensor]:
        slots = self._staging_slots.get(dtype)
        if slots is not None and int(slots[0].numel()) >= numel:
            return slots
        alloc_n = max(numel, self._chunk_target_numel)
        new_slots: list[torch.Tensor] = []
        for _ in range(2):
            buf: torch.Tensor | None = None
            if pin:
                try:
                    buf = torch.empty(alloc_n, device="cpu", dtype=dtype, pin_memory=True)
                except RuntimeError:
                    buf = None
            if buf is None:
                buf = torch.empty(alloc_n, device="cpu", dtype=dtype)
            new_slots.append(buf)
        self._staging_slots[dtype] = new_slots
        return new_slots

    def _ensure_cuda_copy_primitives(self, device: torch.device) -> tuple[Any, list[Any]]:
        if self._copy_stream is None or self._copy_stream_device != device:
            self._copy_stream = torch.cuda.Stream(device=device)
            self._copy_stream_device = device
            self._slot_events = [torch.cuda.Event(), torch.cuda.Event()]
        assert self._slot_events is not None
        return self._copy_stream, self._slot_events

    def _lerp_from_cpu_buf(
        self,
        name: str,
        src_cpu: torch.Tensor,
        w_fast: float,
        w_slow: float,
    ) -> None:
        if src_cpu.dtype == self.dtype:
            src = src_cpu
        else:
            scratch = self._get_fp32_scratch(int(src_cpu.numel())).view(src_cpu.shape)
            scratch.copy_(src_cpu)
            src = scratch
        self.fast[name].lerp_(src, w_fast)
        self.slow[name].lerp_(src, w_slow)

    def _run_update_job(self, job: _EMAJob) -> None:
        try:
            if not job.params:
                return
            w_fast = 1.0 - job.d_fast
            w_slow = 1.0 - job.d_slow

            if job.device.type == "cuda":
                with torch.cuda.device(job.device), torch.no_grad():
                    copy_stream, slot_events = self._ensure_cuda_copy_primitives(job.device)
                    if job.ready_event is not None:
                        copy_stream.wait_event(job.ready_event)

                    # Pack consecutive same-dtype parameters into ~16 MiB chunks so we issue
                    # ~50 chunk-level CUDA event synchronizations instead of ~486 per-tensor syncs.
                    chunks: list[tuple[torch.dtype, list[tuple[str, torch.Tensor, int]]]] = []
                    cur_dtype: torch.dtype | None = None
                    cur_items: list[tuple[str, torch.Tensor, int]] = []
                    cur_numel = 0
                    for name, p_det in job.params:
                        p_numel = int(p_det.numel())
                        if cur_items and (
                            p_det.dtype != cur_dtype
                            or cur_numel + p_numel > self._chunk_target_numel
                        ):
                            assert cur_dtype is not None
                            chunks.append((cur_dtype, cur_items))
                            cur_items = []
                            cur_numel = 0
                        cur_dtype = p_det.dtype
                        cur_items.append((name, p_det, p_numel))
                        cur_numel += p_numel
                    if cur_items:
                        assert cur_dtype is not None
                        chunks.append((cur_dtype, cur_items))

                    prev: tuple[list[tuple[str, torch.Tensor]], int] | None = None
                    for c_idx, (c_dtype, c_items) in enumerate(chunks):
                        slot = c_idx & 1
                        total_n = sum(n for _, _, n in c_items)
                        slots = self._get_staging_slots(c_dtype, total_n, pin=True)
                        slot_buf = slots[slot]
                        staged: list[tuple[str, torch.Tensor]] = []
                        offset = 0
                        with torch.cuda.stream(copy_stream):
                            for name, p_det, p_numel in c_items:
                                dst_view = slot_buf[offset : offset + p_numel].view(p_det.shape)
                                dst_view.copy_(p_det, non_blocking=True)
                                staged.append((name, dst_view))
                                offset += p_numel
                            slot_events[slot].record(copy_stream)

                        if prev is not None:
                            prev_staged, prev_slot = prev
                            slot_events[prev_slot].synchronize()
                            for prev_name, prev_view in prev_staged:
                                self._lerp_from_cpu_buf(prev_name, prev_view, w_fast, w_slow)
                        prev = (staged, slot)

                    if prev is not None:
                        prev_staged, prev_slot = prev
                        slot_events[prev_slot].synchronize()
                        self._copy_done.set()
                        for prev_name, prev_view in prev_staged:
                            self._lerp_from_cpu_buf(prev_name, prev_view, w_fast, w_slow)
                    else:
                        self._copy_done.set()
            else:
                with torch.no_grad():
                    for name, p_det in job.params:
                        self._lerp_from_cpu_buf(name, p_det, w_fast, w_slow)
                self._copy_done.set()
        except BaseException as exc:
            with self._exc_lock:
                self._worker_exc = exc
        finally:
            self._copy_done.set()
            self._update_done.set()

    def _worker_loop(self) -> None:
        assert self._job_queue is not None
        while True:
            job = self._job_queue.get()
            if job is None:
                return
            self._run_update_job(job)

    def _execute_sync_update(
        self,
        params: list[tuple[str, torch.Tensor]],
        d_fast: float,
        d_slow: float,
    ) -> None:
        w_fast = 1.0 - d_fast
        w_slow = 1.0 - d_slow
        with torch.no_grad():
            for name, p_det in params:
                if p_det.device.type == "cuda":
                    numel = int(p_det.numel())
                    slots = self._get_staging_slots(p_det.dtype, numel, pin=False)
                    cpu_view = slots[0][:numel].view(p_det.shape)
                    cpu_view.copy_(p_det)
                    self._lerp_from_cpu_buf(name, cpu_view, w_fast, w_slow)
                else:
                    self._lerp_from_cpu_buf(name, p_det, w_fast, w_slow)

    def wait_for_copy(self) -> None:
        """Wait until any active background DMA read of GPU weights has completed."""
        self._copy_done.wait()
        self._raise_if_failed()

    def wait(self) -> None:
        """Wait until any active background EMA update has fully completed."""
        self._update_done.wait()
        self._raise_if_failed()

    def close(self, timeout: float = 10.0) -> None:
        """Wait for any pending update and cleanly terminate the background worker thread."""
        thread = self._worker_thread
        if thread is None:
            return
        self._async_enabled = False
        try:
            self._update_done.wait(timeout=timeout)
        except Exception:
            pass
        if self._job_queue is not None:
            self._job_queue.put(None)
        if not sys.is_finalizing():
            try:
                thread.join(timeout=timeout)
            except RuntimeError:
                if not sys.is_finalizing():
                    raise
        self._worker_thread = None
        self._job_queue = None
        self._raise_if_failed()

    @torch.no_grad()
    def maybe_update(self, model: nn.Module, step: int, force: bool = False) -> bool:
        """Update both CPU EMA dicts when `update_every` steps have elapsed (or `force=True`)."""
        self.steps_since_update += 1
        if not force and step != 1 and self.steps_since_update < self.update_every:
            return False

        self.wait()

        delta = self.steps_since_update
        self.steps_since_update = 0
        d_fast = self._effective_decay(self.fast_decay, step, delta)
        d_slow = self._effective_decay(self.slow_decay, step, delta)

        params = [(name, p.detach()) for name, p in self._iter_backbone_params(model)]
        if not params:
            return True

        if self._async_enabled and self._job_queue is not None:
            dev = params[0][1].device
            ready_event = None
            if dev.type == "cuda":
                ready_event = torch.cuda.Event()
                ready_event.record(torch.cuda.current_stream(dev))
            self._copy_done.clear()
            self._update_done.clear()
            self._job_queue.put(
                _EMAJob(
                    params=params,
                    d_fast=d_fast,
                    d_slow=d_slow,
                    ready_event=ready_event,
                    device=dev,
                )
            )
            return True

        self._execute_sync_update(params, d_fast, d_slow)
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
        self.wait()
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
        self.wait()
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
        self.wait()
        shadow = self._get_shadow(which)
        return {k: v.to(dtype=dtype).cpu().clone() for k, v in shadow.items()}

    def state_dict(self) -> dict[str, Any]:
        """Serialize both CPU EMA dicts and update metadata."""
        self.wait()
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
        self.wait()
        self.steps_since_update = int(state.get("steps_since_update", 0))
        fast_in = state.get("fast", {})
        slow_in = state.get("slow", {})
        for k in self.fast:
            if k in fast_in:
                self.fast[k].copy_(fast_in[k].to(device="cpu", dtype=self.dtype))
            if k in slow_in:
                self.slow[k].copy_(slow_in[k].to(device="cpu", dtype=self.dtype))
