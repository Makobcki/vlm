"""Accelerator backend resolution, lazy PyTorch/XLA helpers, and static shape utilities."""

from __future__ import annotations

import importlib.util
import os
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

VALID_ACCELERATORS: tuple[str, ...] = ("auto", "cuda", "xla")
_TPU_ENV_HINTS: tuple[str, ...] = ("PJRT_DEVICE", "COLAB_TPU_ADDR", "TPU_NAME", "XRT_TPU_CONFIG")


@dataclass(frozen=True)
class StaticXLATextBatch:
    """Statically shaped `[B, L_static]` text inputs for XLA plus exact real CPU mask."""

    input_ids: torch.Tensor  # [B, L_static] int64 on CPU
    attention_mask_xla: torch.Tensor  # [B, L_static] int64 on CPU (dummy rows have [1, 0, ...])
    real_attention_mask_np: np.ndarray  # [N_real, L_static] bool on CPU (empty prompts all-False)
    non_empty_indices: list[int]  # original indices in [0, N_real) with non-empty prompts
    static_text_len: int


def parse_accelerator(value: Any) -> str:
    """Validate `runtime.accelerator` (`auto`, `cuda`, or `xla`)."""
    name = str(value).strip().lower()
    if name == "tpu":
        name = "xla"
    if name not in VALID_ACCELERATORS:
        raise ValueError(
            f"Unsupported runtime.accelerator {value!r}; expected one of {VALID_ACCELERATORS}."
        )
    return name


def _has_tpu_runtime_hint() -> bool:
    """Return True if environment or device nodes indicate an active TPU/PJRT runtime."""
    for env_key in _TPU_ENV_HINTS:
        val = os.environ.get(env_key, "").strip()
        if val:
            if env_key == "PJRT_DEVICE" and val.upper() not in ("TPU", "XLA"):
                continue
            return True
    return os.path.exists("/dev/accel0") or os.path.exists("/dev/vfio/0")


def is_xla_available(*, require_tpu_hint: bool = False) -> bool:
    """Return True if `torch_xla` is importable without importing it eagerly on CUDA machines."""
    if require_tpu_hint and not _has_tpu_runtime_hint():
        return False
    return importlib.util.find_spec("torch_xla") is not None


def resolve_backend_name(
    requested_device: str | None = "auto",
    accelerator: str = "auto",
) -> str:
    """Resolve canonical backend name (`'cuda'`, `'xla'`, or `'cpu'`) without initializing XLA.

    Explicit `requested_device` (`'cpu'`, `'cuda'`, `'xla'`, `'tpu'`) takes precedence over
    `accelerator`. When `requested_device='auto'`, `accelerator` selects the backend (`'auto'`
    prefers CUDA when available, then XLA only if TPU runtime hints + `torch_xla` are present).
    Never imports `torch_xla` when CUDA is selected or available.
    """
    dev = (requested_device or "auto").strip().lower()
    if dev not in ("auto", "cuda", "xla", "tpu", "cpu"):
        raise ValueError(
            f"Unsupported device {requested_device!r}; "
            "expected 'auto', 'cuda', 'xla', 'tpu', or 'cpu'."
        )
    acc = parse_accelerator(accelerator)

    if dev == "cpu":
        return "cpu"
    if dev in ("xla", "tpu"):
        return "xla"
    if dev == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"

    # dev == "auto": honor cfg.runtime.accelerator
    if acc == "xla":
        return "xla"
    if acc == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if is_xla_available(require_tpu_hint=True):
        return "xla"
    return "cpu"


def get_xla_device() -> Any:
    """Lazily import `torch_xla` and acquire the active PJRT/XLA device handle."""
    import torch_xla

    dev_fn = getattr(torch_xla, "device", None)
    if callable(dev_fn):
        return dev_fn()
    import torch_xla.core.xla_model as xm

    return xm.xla_device()


def resolve_accelerator(
    requested_device: str | None = "auto",
    accelerator: str = "auto",
) -> tuple[str, Any]:
    """Resolve `(backend_name, torch_device)` with lazy `torch_xla` import for XLA only."""
    backend = resolve_backend_name(requested_device=requested_device, accelerator=accelerator)
    if backend == "xla":
        return "xla", get_xla_device()
    return backend, backend


def xla_sync() -> None:
    """Flush and execute the lazy XLA computation graph once per step."""
    import torch_xla

    sync_fn = getattr(torch_xla, "sync", None)
    if callable(sync_fn):
        sync_fn()
        return
    import torch_xla.core.xla_model as xm

    xm.mark_step()


def xla_autocast_context(torch_device: Any) -> AbstractContextManager[Any]:
    """Return `torch.autocast(device_type='xla', dtype=torch.bfloat16)` for real XLA devices."""
    if str(torch_device).lower().startswith("xla"):
        return torch.autocast(device_type="xla", dtype=torch.bfloat16)
    return nullcontext()


def is_xla_oom(exc: BaseException) -> bool:
    """Return True if `exc` looks like a TPU/XLA HBM out-of-memory error."""
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc).lower()
    return (
        "resource_exhausted" in msg
        or "resource exhausted" in msg
        or "out of memory" in msg
        or ("hbm" in msg and "allocat" in msg)
    )


def build_static_qwen_xla_attention_mask(
    attn_mask_2d: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Build static Qwen3.5 full+linear attention masks without mid-step XLA host syncs.

    `Qwen3_5TextModel.forward` calls `create_causal_mask` and `create_recurrent_attention_mask`
    when given a 2D mask tensor; both inspect `bool(torch.all(mask == 1))`, which forces implicit
    XLA graph flushes and switches mask topology on unpadded batches. Passing this pre-built dict
    bypasses both helpers cleanly using pure static tensor ops.
    """
    b, seq_len = int(attn_mask_2d.shape[0]), int(attn_mask_2d.shape[1])
    dev = attn_mask_2d.device
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=dev))
    key_valid = attn_mask_2d.to(torch.bool).view(b, 1, 1, seq_len)
    allowed = causal.view(1, 1, seq_len, seq_len) & key_valid
    min_val = torch.finfo(dtype).min
    full_mask = torch.where(
        allowed,
        torch.zeros((), dtype=dtype, device=dev),
        torch.full((), min_val, dtype=dtype, device=dev),
    )
    return {
        "full_attention": full_mask,
        "linear_attention": attn_mask_2d.contiguous(),
    }


def resolve_xla_static_text_len(max_text_len: int, configured_static_len: int | None) -> int:
    """Return fixed XLA text length >= `max_text_len` so real tokens are never truncated."""
    base_len = max(1, int(max_text_len))
    if configured_static_len is None:
        return base_len
    return max(base_len, int(configured_static_len))


def pad_rgb_batch_static(
    rgb_batch_u8: np.ndarray,
    target_bs: int,
    *,
    mode: str = "repeat_last",
) -> tuple[np.ndarray, int]:
    """Pad an `[N, H, W, 3]` RGB batch on CPU to exact static batch size `[target_bs, H, W, 3]`.

    Args:
        rgb_batch_u8: Contiguous or non-contiguous uint8 image batch `[N, H, W, 3]`.
        target_bs: Required static batch size `B >= N`.
        mode: Padding fill strategy: `'repeat_last'` (default, avoids zero-variance norm inputs)
            or `'zeros'`.

    Returns:
        Tuple of `(padded_rgb_u8, n_real)`. Returns the original array without copying when
        `N == target_bs` and contiguous.
    """
    if rgb_batch_u8.ndim != 4:
        raise ValueError(f"Expected 4D RGB batch [N, H, W, 3], got shape {rgb_batch_u8.shape}")
    n_real = int(rgb_batch_u8.shape[0])
    if n_real <= 0:
        raise ValueError("Cannot pad an empty RGB batch.")
    if target_bs < n_real:
        raise ValueError(f"target_bs ({target_bs}) must be >= batch size ({n_real}).")
    if n_real == target_bs:
        return np.ascontiguousarray(rgb_batch_u8), n_real

    _, h, w, c = rgb_batch_u8.shape
    if mode == "zeros":
        padded = np.zeros((target_bs, h, w, c), dtype=rgb_batch_u8.dtype)
        padded[:n_real] = rgb_batch_u8
    elif mode == "repeat_last":
        padded = np.empty((target_bs, h, w, c), dtype=rgb_batch_u8.dtype)
        padded[:n_real] = rgb_batch_u8
        padded[n_real:] = rgb_batch_u8[n_real - 1]
    else:
        raise ValueError(f"Unsupported pad mode {mode!r}; expected 'repeat_last' or 'zeros'.")
    return padded, n_real


def prepare_static_xla_text_inputs(
    prompts: list[str],
    tokenizer: Any,
    *,
    target_bs: int,
    max_text_len: int,
    static_text_len: int | None = None,
    pretokenized: dict[str, torch.Tensor] | None = None,
) -> StaticXLATextBatch:
    """Build strictly static `[target_bs, L_static]` token inputs for XLA Qwen forward.

    Real non-empty prompts are tokenized with `max_length=max_text_len, truncation=True` (identical
    to CUDA) and right-padded to `L_static = max(max_text_len, static_text_len)`. Empty prompts and
    tail-padded rows (`N..target_bs-1`) receive a safe single-token dummy mask `[1, 0, ...]` in
    `attention_mask_xla` so causal softmax never sees all-zero rows, while `real_attention_mask_np`
    marks empty prompts as all-False so CPU post-processing matches CUDA's `tensor_contract`
    bit-for-bit (`shape=(0, D), scale=1.0, caption_len=0`).
    """
    n_real = len(prompts)
    if n_real <= 0:
        raise ValueError("Cannot prepare static text inputs for an empty prompt list.")
    if target_bs < n_real:
        raise ValueError(f"target_bs ({target_bs}) must be >= len(prompts) ({n_real}).")

    l_max = max(1, int(max_text_len))
    l_static = resolve_xla_static_text_len(l_max, static_text_len)
    non_empty_idxs = [i for i, p in enumerate(prompts) if p]

    # Zero-copy fast path when _BatchAssembler already pre-tokenized a full non-empty batch
    # at the exact static shape `[target_bs, l_static]`.
    if (
        pretokenized is not None
        and n_real == target_bs
        and len(non_empty_idxs) == n_real
        and tuple(pretokenized["input_ids"].shape) == (target_bs, l_static)
        and tuple(pretokenized["attention_mask"].shape) == (target_bs, l_static)
    ):
        ids_t = pretokenized["input_ids"].to(dtype=torch.long)
        mask_t = pretokenized["attention_mask"].to(dtype=torch.long)
        real_mask_np = mask_t.numpy().astype(bool, copy=False)
        # Ensure no row in attention_mask_xla is all-zero (defensive guard for empty-token strings).
        if not bool(real_mask_np.any(axis=1).all()):
            mask_xla = mask_t.clone()
            zero_rows = ~real_mask_np.any(axis=1)
            mask_xla[torch.from_numpy(zero_rows), 0] = 1
        else:
            mask_xla = mask_t
        return StaticXLATextBatch(
            input_ids=ids_t,
            attention_mask_xla=mask_xla,
            real_attention_mask_np=real_mask_np,
            non_empty_indices=non_empty_idxs,
            static_text_len=l_static,
        )

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    pad_id_int = int(pad_id) if pad_id is not None else 0

    input_ids = torch.full((target_bs, l_static), pad_id_int, dtype=torch.long)
    attn_mask_xla = torch.zeros((target_bs, l_static), dtype=torch.long)
    # Safe dummy token at position 0 for every row initially; overwritten for real non-empty rows.
    attn_mask_xla[:, 0] = 1
    real_mask_np = np.zeros((n_real, l_static), dtype=bool)

    if non_empty_idxs:
        if (
            pretokenized is not None
            and len(non_empty_idxs) == n_real
            and int(pretokenized["input_ids"].shape[0]) == n_real
            and int(pretokenized["input_ids"].shape[1]) <= l_static
        ):
            tok_ids = pretokenized["input_ids"].to(dtype=torch.long)
            tok_mask = pretokenized["attention_mask"].to(dtype=torch.long)
        else:
            toks = tokenizer(
                [prompts[i] for i in non_empty_idxs],
                max_length=l_max,
                padding="max_length",
                truncation=True,
                add_special_tokens=True,
                return_tensors="pt",
            )
            tok_ids = toks["input_ids"].to(dtype=torch.long)
            tok_mask = toks["attention_mask"].to(dtype=torch.long)

        tok_len = int(tok_ids.shape[1])
        if tok_len > l_static:
            tok_ids = tok_ids[:, :l_static]
            tok_mask = tok_mask[:, :l_static]
            tok_len = l_static

        tok_mask_bool = tok_mask.numpy().astype(bool, copy=False)
        for idx_pos, orig_i in enumerate(non_empty_idxs):
            input_ids[orig_i, :tok_len] = tok_ids[idx_pos]
            row_m = tok_mask_bool[idx_pos]
            real_mask_np[orig_i, :tok_len] = row_m
            if bool(row_m.any()):
                attn_mask_xla[orig_i, :] = 0
                attn_mask_xla[orig_i, :tok_len] = tok_mask[idx_pos]

    return StaticXLATextBatch(
        input_ids=input_ids,
        attention_mask_xla=attn_mask_xla,
        real_attention_mask_np=real_mask_np,
        non_empty_indices=non_empty_idxs,
        static_text_len=l_static,
    )
