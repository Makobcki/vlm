"""Native Blackwell sm_120f C-ABI CUDA ops wrapper (`build/libudit_train_ops.so`).

Exposes `torch.compile`-friendly `@torch.library.custom_op` wrappers around:
  - `udit::mxfp8_gemm_bf16`: cuBLASLt MXFP8 (`VEC32_UE8M0`, `128x4` swizzled) GEMM -> BF16
    with top-16 autotuned heuristic caching (falls back to `F.scaled_mm` if `.so` is absent).
  - `udit::mxfp8_gemm_accum_bf16`: cuBLASLt MXFP8 GEMM accumulating directly into a pre-allocated
    BF16 gradient buffer (`beta = 0.0` on micro-batch 0, `beta = 1.0` on subsequent micro-batches).
  - `udit::dwconv7x7_native_fwd` / `udit::dwconv7x7_native_bwd` /
    `udit::dwconv7x7_native_bwd_accum`: high-occupancy SMEM-tiled NHWC 7x7 depthwise conv with
    fused residual-gradient add epilogue and optional direct weight-gradient accumulation.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from pathlib import Path

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_LIB_LOCK = threading.Lock()
_LIB_LOADED = False
_LIB: ctypes.CDLL | None = None
_SM120_CHECKED: bool | None = None
_HAS_NATIVE_TORCH_OPS = False


def _is_cuda_sm120() -> bool:
    """Return True if the active CUDA device has Blackwell sm_120+ compute capability."""
    global _SM120_CHECKED
    if not torch.cuda.is_available():
        return False
    if _SM120_CHECKED is None:
        try:
            major, _minor = torch.cuda.get_device_capability()
            _SM120_CHECKED = major >= 12
        except Exception:
            _SM120_CHECKED = False
    return _SM120_CHECKED


def _resolve_lib_path() -> Path:
    env_p = os.environ.get("UDIT_TRAIN_OPS_LIB", "").strip()
    if env_p:
        return Path(env_p)
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "build" / "libudit_train_ops.so"


def _resolve_torch_lib_path() -> Path:
    env_p = os.environ.get("UDIT_TRAIN_TORCH_LIB", "").strip()
    if env_p:
        return Path(env_p)
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "build" / "libudit_train_torch.so"


def _try_load_native_torch_ops() -> bool:
    """Load the C++20 `TORCH_LIBRARY` extension (`libudit_train_torch.so`) on sm_120+."""
    global _HAS_NATIVE_TORCH_OPS
    if not _is_cuda_sm120():
        return False
    so_path = _resolve_torch_lib_path()
    if not so_path.is_file():
        return False
    try:
        torch.ops.load_library(str(so_path))
        _HAS_NATIVE_TORCH_OPS = True
        logger.info("Loaded C++20 TORCH_LIBRARY sm_120f ops: %s", so_path)
    except OSError as exc:
        logger.warning("Failed to load %s (%s); falling back to ctypes/Triton ops.", so_path, exc)
        _HAS_NATIVE_TORCH_OPS = False
    return _HAS_NATIVE_TORCH_OPS


def has_native_torch_ops() -> bool:
    """Return True when C++20 `TORCH_LIBRARY` ops (`libudit_train_torch.so`) are active."""
    return _HAS_NATIVE_TORCH_OPS


def _get_native_lib() -> ctypes.CDLL | None:
    """Lazily load and bind `build/libudit_train_ops.so` (returns None if unavailable)."""
    global _LIB_LOADED, _LIB
    if _LIB_LOADED:
        return _LIB
    with _LIB_LOCK:
        if _LIB_LOADED:
            return _LIB
        so_path = _resolve_lib_path()
        if so_path.is_file():
            try:
                lib = ctypes.CDLL(str(so_path))
                lib.udit_train_ops_version.argtypes = []
                lib.udit_train_ops_version.restype = ctypes.c_int

                lib.udit_train_mxfp8_gemm_bf16.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_float,
                    ctypes.c_uint64,
                ]
                lib.udit_train_mxfp8_gemm_bf16.restype = ctypes.c_int

                lib.udit_train_dwconv7x7_nhwc_fwd.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_uint64,
                ]
                lib.udit_train_dwconv7x7_nhwc_fwd.restype = ctypes.c_int

                lib.udit_train_dwconv7x7_nhwc_bwd.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_uint64,
                ]
                lib.udit_train_dwconv7x7_nhwc_bwd.restype = ctypes.c_int

                ver = int(lib.udit_train_ops_version())
                if ver >= 1:
                    _LIB = lib
                    logger.info("Loaded native sm_120f training ops: %s (v%d)", so_path, ver)
            except OSError as exc:
                logger.warning(
                    "Failed to load %s (%s); using Python/Triton fallback.", so_path, exc
                )
                _LIB = None
        _LIB_LOADED = True
        return _LIB


def has_native_train_ops() -> bool:
    """Return True when native sm_120f C++ ops are loaded on an sm_120+ CUDA GPU."""
    return _is_cuda_sm120() and (_HAS_NATIVE_TORCH_OPS or (_get_native_lib() is not None))


def is_sm120_mxfp8_available() -> bool:
    """Return True when native Blackwell MXFP8 GEMM (`libudit_train_ops` or `F.scaled_mm`) works."""
    if not _is_cuda_sm120():
        return False
    if _HAS_NATIVE_TORCH_OPS or _get_native_lib() is not None:
        return True
    return (
        hasattr(F, "scaled_mm")
        and hasattr(F, "ScalingType")
        and hasattr(F, "SwizzleType")
        and hasattr(torch, "float8_e8m0fnu")
    )


def _current_cuda_stream_ptr(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _fallback_f_scaled_mm_mxfp8(
    a_fp8: torch.Tensor,
    sf_a: torch.Tensor,
    b_fp8: torch.Tensor,
    sf_b: torch.Tensor,
) -> torch.Tensor:
    return F.scaled_mm(
        a_fp8,
        b_fp8.t(),
        scale_a=sf_a.view(torch.float8_e8m0fnu),
        scale_recipe_a=F.ScalingType.BlockWise1x32,
        scale_b=sf_b.view(torch.float8_e8m0fnu),
        scale_recipe_b=F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=torch.bfloat16,
    )


if _try_load_native_torch_ops():
    mxfp8_gemm_bf16 = torch.ops.udit.mxfp8_gemm_bf16
    mxfp8_gemm_accum_bf16 = torch.ops.udit.mxfp8_gemm_accum_bf16
    dwconv7x7_native_fwd = torch.ops.udit.dwconv7x7_native_fwd
    dwconv7x7_native_bwd = torch.ops.udit.dwconv7x7_native_bwd
    dwconv7x7_native_bwd_accum = torch.ops.udit.dwconv7x7_native_bwd_accum

    # Register FakeTensor kernels for ops that take a CPU `beta_flag` alongside CUDA tensors
    # (allows mixed-device FakeTensor tracing while keeping 100% C++ runtime dispatch).
    @torch.library.register_fake("udit::mxfp8_gemm_accum_bf16")
    def _fake_mxfp8_gemm_accum_bf16(
        a_fp8: torch.Tensor,
        sf_a: torch.Tensor,
        b_fp8: torch.Tensor,
        sf_b: torch.Tensor,
        d_bf16: torch.Tensor,
        beta_flag: torch.Tensor,
    ) -> None:
        del a_fp8, sf_a, b_fp8, sf_b, d_bf16, beta_flag
        return None

    @torch.library.register_fake("udit::dwconv7x7_native_bwd_accum")
    def _fake_dwconv7x7_native_bwd_accum(
        dy_nhwc: torch.Tensor,
        x_nhwc: torch.Tensor,
        weight: torch.Tensor,
        dx_add: torch.Tensor | None,
        dw_buf: torch.Tensor,
        beta_flag: torch.Tensor,
        need_dx: bool,
    ) -> torch.Tensor:
        del dy_nhwc, weight, dx_add, dw_buf, beta_flag
        if need_dx:
            return torch.empty(x_nhwc.shape, device=x_nhwc.device, dtype=x_nhwc.dtype)
        return torch.empty((0,), device=x_nhwc.device, dtype=x_nhwc.dtype)

else:

    @torch.library.custom_op("udit::mxfp8_gemm_bf16", mutates_args=())
    def mxfp8_gemm_bf16(
        a_fp8: torch.Tensor,
        sf_a: torch.Tensor,
        b_fp8: torch.Tensor,
        sf_b: torch.Tensor,
    ) -> torch.Tensor:
        """Compute row-major BF16 `A[M, K] @ B[N, K]^T` via Blackwell MXFP8 (`VEC32_UE8M0`)."""
        m, k = int(a_fp8.shape[0]), int(a_fp8.shape[1])
        n = int(b_fp8.shape[0])
        if m == 0 or n == 0 or k == 0:
            return torch.zeros((m, n), device=a_fp8.device, dtype=torch.bfloat16)

        lib = _get_native_lib()
        if lib is not None and a_fp8.is_cuda:
            ac = a_fp8.contiguous()
            bc = b_fp8.contiguous()
            sfa_c = sf_a.contiguous()
            sfb_c = sf_b.contiguous()
            out = torch.empty((m, n), device=ac.device, dtype=torch.bfloat16)
            st = lib.udit_train_mxfp8_gemm_bf16(
                ac.data_ptr(),
                sfa_c.data_ptr(),
                bc.data_ptr(),
                sfb_c.data_ptr(),
                out.data_ptr(),
                m,
                n,
                k,
                0.0,
                _current_cuda_stream_ptr(ac.device),
            )
            if st == 0:
                return out
            raise RuntimeError(
                f"udit_train_mxfp8_gemm_bf16 failed with code={st} for M={m}, N={n}, K={k}"
            )

        return _fallback_f_scaled_mm_mxfp8(
            a_fp8.contiguous(), sf_a.contiguous(), b_fp8.contiguous(), sf_b.contiguous()
        )

    @mxfp8_gemm_bf16.register_fake
    def _(
        a_fp8: torch.Tensor,
        sf_a: torch.Tensor,
        b_fp8: torch.Tensor,
        sf_b: torch.Tensor,
    ) -> torch.Tensor:
        del sf_a, sf_b
        return torch.empty(
            (a_fp8.shape[0], b_fp8.shape[0]), device=a_fp8.device, dtype=torch.bfloat16
        )

    @torch.library.custom_op("udit::mxfp8_gemm_accum_bf16", mutates_args=("beta_flag",))
    def mxfp8_gemm_accum_bf16(
        a_fp8: torch.Tensor,
        sf_a: torch.Tensor,
        b_fp8: torch.Tensor,
        sf_b: torch.Tensor,
        d_bf16: torch.Tensor,
        beta_flag: torch.Tensor,
    ) -> None:
        """Compute `D = A @ B^T + beta * D` in-place via cuBLASLt MXFP8 without allocating `dW`.

        Note: Only the 8-byte CPU `beta_flag` tensor is listed in `mutates_args` (without mutating
        its value) so Inductor never DCEs this op and never clones `d_bf16`.
        """
        m, k = int(a_fp8.shape[0]), int(a_fp8.shape[1])
        n = int(b_fp8.shape[0])
        if m == 0 or n == 0 or k == 0:
            return
        beta = 1.0 if int(beta_flag[0].item()) != 0 else 0.0
        lib = _get_native_lib()
        if lib is not None and a_fp8.is_cuda and d_bf16.is_contiguous():
            ac = a_fp8.contiguous()
            bc = b_fp8.contiguous()
            sfa_c = sf_a.contiguous()
            sfb_c = sf_b.contiguous()
            st = lib.udit_train_mxfp8_gemm_bf16(
                ac.data_ptr(),
                sfa_c.data_ptr(),
                bc.data_ptr(),
                sfb_c.data_ptr(),
                d_bf16.data_ptr(),
                m,
                n,
                k,
                beta,
                _current_cuda_stream_ptr(ac.device),
            )
            if st == 0:
                return
            raise RuntimeError(
                f"udit_train_mxfp8_gemm_bf16(accum beta={beta}) failed with code={st} "
                f"for M={m}, N={n}, K={k}"
            )

        out = _fallback_f_scaled_mm_mxfp8(
            a_fp8.contiguous(), sf_a.contiguous(), b_fp8.contiguous(), sf_b.contiguous()
        )
        if beta != 0.0:
            d_bf16.add_(out)
        else:
            d_bf16.copy_(out)

    @mxfp8_gemm_accum_bf16.register_fake
    def _(
        a_fp8: torch.Tensor,
        sf_a: torch.Tensor,
        b_fp8: torch.Tensor,
        sf_b: torch.Tensor,
        d_bf16: torch.Tensor,
        beta_flag: torch.Tensor,
    ) -> None:
        del a_fp8, sf_a, b_fp8, sf_b, d_bf16, beta_flag
        return None

    @torch.library.custom_op("udit::dwconv7x7_native_fwd", mutates_args=())
    def dwconv7x7_native_fwd(x_nhwc: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """High-occupancy SMEM-tiled NHWC 7x7 depthwise conv forward (BF16)."""
        xc = x_nhwc.contiguous()
        wc = weight.contiguous()
        b, h, w, c = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2]), int(xc.shape[3])
        out = torch.empty_like(xc)
        lib = _get_native_lib()
        if lib is None:
            raise RuntimeError("libudit_train_ops.so is not loaded for dwconv7x7_native_fwd")
        st = lib.udit_train_dwconv7x7_nhwc_fwd(
            xc.data_ptr(),
            wc.data_ptr(),
            out.data_ptr(),
            b,
            h,
            w,
            c,
            _current_cuda_stream_ptr(xc.device),
        )
        if st != 0:
            raise RuntimeError(f"udit_train_dwconv7x7_nhwc_fwd failed with code={st}")
        return out

    @dwconv7x7_native_fwd.register_fake
    def _(x_nhwc: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        del weight
        return torch.empty(x_nhwc.shape, device=x_nhwc.device, dtype=x_nhwc.dtype)

    @torch.library.custom_op("udit::dwconv7x7_native_bwd", mutates_args=())
    def dwconv7x7_native_bwd(
        dy_nhwc: torch.Tensor,
        x_nhwc: torch.Tensor,
        weight: torch.Tensor,
        dx_add: torch.Tensor | None,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Native SMEM-tiled NHWC 7x7 depthwise conv backward with optional fused `+ dx_add`."""
        dyc = dy_nhwc.contiguous()
        xc = x_nhwc.contiguous()
        wc = weight.contiguous()
        addc = dx_add.contiguous() if dx_add is not None else None
        b, h, w, c = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2]), int(xc.shape[3])

        dx = (
            torch.empty_like(xc) if need_dx else torch.empty((0,), device=xc.device, dtype=xc.dtype)
        )
        dw = (
            torch.empty_like(wc) if need_dw else torch.empty((0,), device=wc.device, dtype=wc.dtype)
        )

        lib = _get_native_lib()
        if lib is None:
            raise RuntimeError("libudit_train_ops.so is not loaded for dwconv7x7_native_bwd")
        st = lib.udit_train_dwconv7x7_nhwc_bwd(
            dyc.data_ptr(),
            xc.data_ptr(),
            wc.data_ptr(),
            dx.data_ptr() if need_dx else 0,
            dw.data_ptr() if need_dw else 0,
            addc.data_ptr() if (need_dx and addc is not None) else 0,
            b,
            h,
            w,
            c,
            0,
            _current_cuda_stream_ptr(xc.device),
        )
        if st != 0:
            raise RuntimeError(f"udit_train_dwconv7x7_nhwc_bwd failed with code={st}")
        return dx, dw

    @dwconv7x7_native_bwd.register_fake
    def _(
        dy_nhwc: torch.Tensor,
        x_nhwc: torch.Tensor,
        weight: torch.Tensor,
        dx_add: torch.Tensor | None,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del dy_nhwc, dx_add
        dx = (
            torch.empty(x_nhwc.shape, device=x_nhwc.device, dtype=x_nhwc.dtype)
            if need_dx
            else torch.empty((0,), device=x_nhwc.device, dtype=x_nhwc.dtype)
        )
        dw = (
            torch.empty(weight.shape, device=weight.device, dtype=weight.dtype)
            if need_dw
            else torch.empty((0,), device=weight.device, dtype=weight.dtype)
        )
        return dx, dw

    @torch.library.custom_op("udit::dwconv7x7_native_bwd_accum", mutates_args=("beta_flag",))
    def dwconv7x7_native_bwd_accum(
        dy_nhwc: torch.Tensor,
        x_nhwc: torch.Tensor,
        weight: torch.Tensor,
        dx_add: torch.Tensor | None,
        dw_buf: torch.Tensor,
        beta_flag: torch.Tensor,
        need_dx: bool,
    ) -> torch.Tensor:
        """Native NHWC 7x7 depthwise conv backward accumulating `dW` directly into `dw_buf`."""
        dyc = dy_nhwc.contiguous()
        xc = x_nhwc.contiguous()
        wc = weight.contiguous()
        addc = dx_add.contiguous() if dx_add is not None else None
        b, h, w, c = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2]), int(xc.shape[3])

        dx = (
            torch.empty_like(xc) if need_dx else torch.empty((0,), device=xc.device, dtype=xc.dtype)
        )
        accum_dw = 1 if int(beta_flag[0].item()) != 0 else 0

        lib = _get_native_lib()
        if lib is None:
            raise RuntimeError("libudit_train_ops.so is not loaded for dwconv7x7_native_bwd_accum")
        st = lib.udit_train_dwconv7x7_nhwc_bwd(
            dyc.data_ptr(),
            xc.data_ptr(),
            wc.data_ptr(),
            dx.data_ptr() if need_dx else 0,
            dw_buf.data_ptr(),
            addc.data_ptr() if (need_dx and addc is not None) else 0,
            b,
            h,
            w,
            c,
            accum_dw,
            _current_cuda_stream_ptr(xc.device),
        )
        if st != 0:
            raise RuntimeError(f"udit_train_dwconv7x7_nhwc_bwd(accum) failed with code={st}")
        return dx

    @dwconv7x7_native_bwd_accum.register_fake
    def _(
        dy_nhwc: torch.Tensor,
        x_nhwc: torch.Tensor,
        weight: torch.Tensor,
        dx_add: torch.Tensor | None,
        dw_buf: torch.Tensor,
        beta_flag: torch.Tensor,
        need_dx: bool,
    ) -> torch.Tensor:
        del dy_nhwc, weight, dx_add, dw_buf, beta_flag
        if need_dx:
            return torch.empty(x_nhwc.shape, device=x_nhwc.device, dtype=x_nhwc.dtype)
        return torch.empty((0,), device=x_nhwc.device, dtype=x_nhwc.dtype)
