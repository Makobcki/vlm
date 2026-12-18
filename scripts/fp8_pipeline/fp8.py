"""Per-tensor FP8 (float8_e4m3fn) quantization and uint8 byte serialization."""

from __future__ import annotations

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
    t_f32 = tensor.detach().float()
    if t_f32.numel() == 0:
        return FP8TensorPayload(raw_bytes=b"", shape=tuple(int(d) for d in t_f32.shape), scale=1.0)

    amax = t_f32.abs().amax()
    scale_t = torch.clamp(amax / fp8_max, min=scale_min)
    scaled = torch.clamp(t_f32 / scale_t, min=-fp8_max, max=fp8_max)
    q_fp8 = scaled.to(torch.float8_e4m3fn).contiguous()
    raw_u8 = q_fp8.view(torch.uint8).cpu().numpy()
    return FP8TensorPayload(
        raw_bytes=raw_u8.tobytes(),
        shape=tuple(int(d) for d in t_f32.shape),
        scale=float(scale_t.item()),
    )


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
    expected = int(np.prod(shape_tuple)) if shape_tuple else 0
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
    return (t_fp8.float() * float(scale)).to(dtype)
