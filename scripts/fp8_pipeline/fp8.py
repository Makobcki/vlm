"""Per-tensor FP8 (float8_e4m3fn) quantization and uint8 byte serialization."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

FP8_E4M3_MAX: float = 448.0
FP8_SCALE_MIN: float = 1e-12


@dataclass(frozen=True)
class FP8TensorPayload:
    """Quantized per-tensor FP8 payload ready for WebDataset .tar storage."""

    raw_bytes: bytes
    shape: tuple[int, ...]
    scale: float
    dtype: str = "float8_e4m3fn"
    storage: str = "uint8"

    @property
    def nbytes(self) -> int:
        """Return serialized payload byte size."""
        return len(self.raw_bytes)


def quantize_fp8_e4m3fn(
    tensor: torch.Tensor,
    fp8_max: float = FP8_E4M3_MAX,
    scale_min: float = FP8_SCALE_MIN,
) -> FP8TensorPayload:
    """Quantize a tensor to float8_e4m3fn with scale = clamp(amax / 448.0, min=1e-12).

    Args:
        tensor: Input floating-point tensor of any shape (CPU or CUDA).
        fp8_max: Maximum representable finite magnitude for E4M3FN (448.0).
        scale_min: Minimum clamp for scale to avoid division by zero on all-zero tensors.

    Returns:
        FP8TensorPayload holding raw uint8 bytes (via .view(torch.uint8)), shape, and float scale.
    """
    if not math.isfinite(fp8_max) or fp8_max <= 0.0 or fp8_max > FP8_E4M3_MAX:
        raise ValueError(f"fp8_max must be finite and in (0, {FP8_E4M3_MAX}], got {fp8_max}")
    if not math.isfinite(scale_min) or scale_min <= 0.0:
        raise ValueError(f"scale_min must be finite and > 0, got {scale_min}")
    t_f32 = tensor.detach().float()
    if t_f32.numel() == 0:
        return FP8TensorPayload(raw_bytes=b"", shape=tuple(int(d) for d in t_f32.shape), scale=1.0)

    amax = t_f32.abs().amax()
    scale_t = torch.clamp(amax / fp8_max, min=scale_min)
    scale_val = float(scale_t.item())
    if not math.isfinite(scale_val):
        raise ValueError("Cannot quantize non-finite (NaN/Inf) tensor to FP8.")
    scaled = torch.clamp(t_f32 / scale_t, min=-fp8_max, max=fp8_max)
    q_fp8 = scaled.to(torch.float8_e4m3fn).contiguous()
    raw_u8 = q_fp8.view(torch.uint8).cpu().numpy()
    return FP8TensorPayload(
        raw_bytes=raw_u8.tobytes(),
        shape=tuple(int(d) for d in t_f32.shape),
        scale=scale_val,
    )


def quantize_fp8_e4m3fn_batch(
    tensor: torch.Tensor,
    fp8_max: float = FP8_E4M3_MAX,
    scale_min: float = FP8_SCALE_MIN,
) -> list[FP8TensorPayload]:
    """Vectorized per-sample FP8 E4M3FN quantization for a batched tensor `[B, ...]`.

    Performs all amax/scale/cast ops in a single GPU pass and transfers all uint8 payloads and
    scales to CPU in one bulk copy instead of `2 * B` per-sample CUDA synchronizations.

    Args:
        tensor: Input floating-point tensor of shape `[B, ...]` (CPU or CUDA).
        fp8_max: Maximum representable finite magnitude for E4M3FN (448.0).
        scale_min: Minimum clamp for scale to avoid division by zero.

    Returns:
        List of `B` FP8TensorPayload objects matching `quantize_fp8_e4m3fn(tensor[i])`.
    """
    if not math.isfinite(fp8_max) or fp8_max <= 0.0 or fp8_max > FP8_E4M3_MAX:
        raise ValueError(f"fp8_max must be finite and in (0, {FP8_E4M3_MAX}], got {fp8_max}")
    if not math.isfinite(scale_min) or scale_min <= 0.0:
        raise ValueError(f"scale_min must be finite and > 0, got {scale_min}")
    t_f32 = tensor.detach().float()
    if t_f32.ndim < 2:
        raise ValueError(f"Expected batched tensor with ndim >= 2, got shape {tuple(t_f32.shape)}")
    b = int(t_f32.shape[0])
    sample_shape = tuple(int(d) for d in t_f32.shape[1:])
    if b == 0:
        return []
    if t_f32.numel() == 0:
        return [FP8TensorPayload(raw_bytes=b"", shape=sample_shape, scale=1.0) for _ in range(b)]

    reduce_dims = tuple(range(1, t_f32.ndim))
    amax = t_f32.abs().amax(dim=reduce_dims, keepdim=True)
    scale_t = torch.clamp(amax / fp8_max, min=scale_min)
    scaled = torch.clamp(t_f32 / scale_t, min=-fp8_max, max=fp8_max)
    q_u8 = scaled.to(torch.float8_e4m3fn).contiguous().view(torch.uint8)
    arr_u8 = q_u8.cpu().numpy()
    scales = scale_t.reshape(b).cpu().tolist()
    for i, s in enumerate(scales):
        if not math.isfinite(float(s)):
            raise ValueError(
                f"Cannot quantize non-finite (NaN/Inf) tensor to FP8 at batch index {i}."
            )
    return [
        FP8TensorPayload(
            raw_bytes=arr_u8[i].tobytes(),
            shape=sample_shape,
            scale=float(scales[i]),
        )
        for i in range(b)
    ]


def quantize_fp8_e4m3fn_masked_batch(
    tensor: torch.Tensor,
    attention_mask: torch.Tensor,
    attention_mask_cpu: np.ndarray | None = None,
    fp8_max: float = FP8_E4M3_MAX,
    scale_min: float = FP8_SCALE_MIN,
) -> tuple[list[FP8TensorPayload], list[int]]:
    """Vectorized per-sample masked FP8 quantization for padded sequences `[B, L, D]`.

    Computes per-sample `amax` strictly over real (masked-in) tokens on GPU, quantizes the
    entire batch in one pass with a single bulk D2H transfer, and slices real tokens on CPU.
    Works identically for right-padding, left-padding, and arbitrary boolean masks with zero
    GPU `nonzero()` synchronizations.

    Args:
        tensor: Hidden states of shape `[B, L, D]` (CPU or CUDA).
        attention_mask: Mask tensor of shape `[B, L]` (non-zero = real token) on same device.
        attention_mask_cpu: Optional pre-existing CPU boolean/int array `[B, L]` to avoid D2H copy.
        fp8_max: Maximum representable finite magnitude for E4M3FN (448.0).
        scale_min: Minimum clamp for scale to avoid division by zero.

    Returns:
        Tuple of `(payloads, real_lengths)` each of length `B`.
    """
    if not math.isfinite(fp8_max) or fp8_max <= 0.0 or fp8_max > FP8_E4M3_MAX:
        raise ValueError(f"fp8_max must be finite and in (0, {FP8_E4M3_MAX}], got {fp8_max}")
    if not math.isfinite(scale_min) or scale_min <= 0.0:
        raise ValueError(f"scale_min must be finite and > 0, got {scale_min}")
    t_f32 = tensor.detach().float()
    if t_f32.ndim != 3:
        raise ValueError(f"Expected 3D sequence tensor [B, L, D], got {tuple(t_f32.shape)}")
    b, l_seq, d = (int(t_f32.shape[0]), int(t_f32.shape[1]), int(t_f32.shape[2]))
    if tuple(attention_mask.shape) != (b, l_seq):
        raise ValueError(
            f"attention_mask shape mismatch: got {tuple(attention_mask.shape)}, "
            f"expected {(b, l_seq)}"
        )
    if b == 0:
        return [], []
    if t_f32.numel() == 0:
        return (
            [FP8TensorPayload(raw_bytes=b"", shape=(0, d), scale=1.0) for _ in range(b)],
            [0] * b,
        )

    mask_bool = attention_mask.bool()
    masked_abs = t_f32.abs().masked_fill(~mask_bool.unsqueeze(-1), 0.0)
    amax = masked_abs.amax(dim=(1, 2), keepdim=True)
    scale_t = torch.clamp(amax / fp8_max, min=scale_min)
    scaled = torch.clamp(t_f32 / scale_t, min=-fp8_max, max=fp8_max)
    q_u8 = scaled.to(torch.float8_e4m3fn).contiguous().view(torch.uint8)

    arr_u8 = q_u8.cpu().numpy()
    scales = scale_t.reshape(b).cpu().tolist()
    if attention_mask_cpu is None:
        mask_np = mask_bool.cpu().numpy()
    else:
        mask_np = np.asarray(attention_mask_cpu, dtype=bool)
        if mask_np.shape != (b, l_seq):
            raise ValueError(
                f"attention_mask_cpu shape mismatch: got {mask_np.shape}, expected {(b, l_seq)}"
            )

    payloads: list[FP8TensorPayload] = []
    lengths: list[int] = []
    for i in range(b):
        m_i = mask_np[i]
        l_real = int(m_i.sum())
        lengths.append(l_real)
        if l_real == 0:
            payloads.append(FP8TensorPayload(raw_bytes=b"", shape=(0, d), scale=1.0))
            continue
        scale_i = float(scales[i])
        if not math.isfinite(scale_i):
            raise ValueError(
                f"Cannot quantize non-finite (NaN/Inf) sequence to FP8 at batch index {i}."
            )
        # Fast zero-copy slice for contiguous right-padded prefixes; general mask fallback otherwise
        if bool(m_i[:l_real].all()):
            real_u8 = arr_u8[i, :l_real]
        else:
            real_u8 = np.ascontiguousarray(arr_u8[i][m_i])
        payloads.append(
            FP8TensorPayload(
                raw_bytes=real_u8.tobytes(),
                shape=(l_real, d),
                scale=scale_i,
            )
        )
    return payloads, lengths


def dequantize_fp8_e4m3fn(
    raw_bytes: bytes,
    shape: tuple[int, ...] | list[int],
    scale: float,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct a floating-point tensor from raw uint8 FP8 E4M3FN bytes and per-tensor scale.

    Args:
        raw_bytes: Contiguous uint8 bytes written from q_fp8.view(torch.uint8).
        shape: Target tensor shape.
        scale: Per-tensor scale factor stored in meta.json.
        dtype: Output floating-point dtype (default float32).

    Returns:
        Dequantized torch.Tensor of the requested shape and dtype.
    """
    shape_tuple = tuple(int(d) for d in shape)
    if any(d < 0 for d in shape_tuple):
        raise ValueError(f"Negative dimension in FP8 target shape: {shape_tuple}")
    scale_f = float(scale)
    if not math.isfinite(scale_f):
        raise ValueError(f"Non-finite FP8 scale: {scale}")
    expected = math.prod(shape_tuple)
    if len(raw_bytes) != expected:
        raise ValueError(
            f"FP8 byte length mismatch: got {len(raw_bytes)} bytes, "
            f"expected {expected} for shape {shape_tuple}"
        )
    if expected == 0:
        return torch.empty(shape_tuple, dtype=dtype)
    arr_u8 = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
    t_u8 = torch.from_numpy(arr_u8).reshape(shape_tuple)
    t_fp8 = t_u8.view(torch.float8_e4m3fn)
    return (t_fp8.float() * scale_f).to(dtype)
