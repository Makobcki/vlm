"""Python ctypes bridge to the native CUDA 13.4 Blackwell sm_120f library (libudit_sm120f.so)."""

from __future__ import annotations

import ctypes
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class _UDiTCBudget(ctypes.Structure):
    _fields_ = [
        ("stem_and_out", ctypes.c_uint64),
        ("down_up_skip", ctypes.c_uint64),
        ("convnext_enc_dec", ctypes.c_uint64),
        ("core_dit", ctypes.c_uint64),
        ("text_branch", ctypes.c_uint64),
        ("conditioning", ctypes.c_uint64),
        ("aux_train_heads", ctypes.c_uint64),
        ("backbone_total", ctypes.c_uint64),
        ("muon_params", ctypes.c_uint64),
        ("adamw_params", ctypes.c_uint64),
        ("gmac_1024_l256", ctypes.c_double),
        ("gmac_1024_l128", ctypes.c_double),
    ]


class _UDiTCStepMetrics(ctypes.Structure):
    _fields_ = [
        ("total_loss", ctypes.c_float),
        ("rf_loss", ctypes.c_float),
        ("repa_loss", ctypes.c_float),
        ("teacher_v_loss", ctypes.c_float),
        ("feat_64_loss", ctypes.c_float),
        ("dmd_loss", ctypes.c_float),
        ("critic_loss", ctypes.c_float),
        ("grad_norm", ctypes.c_float),
        ("step_ms", ctypes.c_double),
    ]


@dataclass
class BudgetInfo:
    """Exact parameter counts across all 6 RFC modules and GMAC estimates."""

    stem_and_out: int
    down_up_skip: int
    convnext_enc_dec: int
    core_dit: int
    text_branch: int
    conditioning: int
    aux_train_heads: int
    backbone_total: int
    muon_params: int
    adamw_params: int
    gmac_1024_l256: float
    gmac_1024_l128: float


@dataclass
class StepMetrics:
    """Training step loss breakdown and timing."""

    total_loss: float
    rf_loss: float
    repa_loss: float
    teacher_v_loss: float
    feat_64_loss: float
    dmd_loss: float
    critic_loss: float
    grad_norm: float
    step_ms: float


def find_shared_library(lib_path: str | Path | None = None) -> Path:
    """Locate build/libudit_sm120f.so relative to the repository root."""
    if lib_path is not None:
        p = Path(lib_path)
        if not p.exists():
            raise FileNotFoundError(f"Shared library not found: {p}")
        return p
    root = Path(__file__).resolve().parent.parent
    candidate = root / "build" / "libudit_sm120f.so"
    if not candidate.exists():
        raise FileNotFoundError(
            f"Compiled library not found at {candidate}. Build first with CMake."
        )
    return candidate


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def _bind_optional(
    lib: ctypes.CDLL,
    name: str,
    argtypes: list[Any],
    restype: Any,
) -> Any:
    """Bind ctypes signature for an optional symbol if exported by the shared library."""
    fn = getattr(lib, name, None)
    if fn is None:
        return None
    fn.argtypes = argtypes
    fn.restype = restype
    return fn


def _configure_library(lib: ctypes.CDLL) -> None:
    """Configure ctypes argtypes/restypes for required and optional C ABI symbols."""
    lib.udit_last_error.argtypes = []
    lib.udit_last_error.restype = ctypes.c_char_p
    lib.udit_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.udit_create.restype = ctypes.c_void_p
    lib.udit_destroy.argtypes = [ctypes.c_void_p]
    lib.udit_destroy.restype = None
    lib.udit_get_budget.argtypes = [ctypes.c_void_p, ctypes.POINTER(_UDiTCBudget)]
    lib.udit_get_budget.restype = ctypes.c_int
    lib.udit_verify_zero_init.argtypes = [ctypes.c_void_p]
    lib.udit_verify_zero_init.restype = ctypes.c_int
    lib.udit_forward_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.udit_forward_f32.restype = ctypes.c_int
    lib.udit_sample_euler_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.udit_sample_euler_f32.restype = ctypes.c_int
    lib.udit_train_shard_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_UDiTCStepMetrics),
    ]
    lib.udit_train_shard_step.restype = ctypes.c_int
    lib.udit_save_checkpoint.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.udit_save_checkpoint.restype = ctypes.c_int
    lib.udit_load_checkpoint.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.udit_load_checkpoint.restype = ctypes.c_int

    # Optional extended C ABI symbols (BF16 zero-copy I/O, persistent shards, C++ step loop)
    _bind_optional(
        lib,
        "udit_forward_bf16",
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint16),
        ],
        ctypes.c_int,
    )
    _bind_optional(
        lib,
        "udit_sample_euler_bf16",
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint16),
        ],
        ctypes.c_int,
    )
    _bind_optional(lib, "udit_shard_open", [ctypes.c_char_p], ctypes.c_void_p)
    _bind_optional(lib, "udit_shard_close", [ctypes.c_void_p], None)
    _bind_optional(lib, "udit_shard_num_samples", [ctypes.c_void_p], ctypes.c_int)
    _bind_optional(
        lib,
        "udit_train_shard_steps",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_UDiTCStepMetrics),
        ],
        ctypes.c_int,
    )


def _load_library(lib_path: str | Path | None = None) -> tuple[ctypes.CDLL, Path]:
    """Load and configure libudit_sm120f.so (cached per resolved path)."""
    resolved = find_shared_library(lib_path).resolve()
    lib = _LIB_CACHE.get(resolved)
    if lib is None:
        lib = ctypes.CDLL(str(resolved))
        _configure_library(lib)
        _LIB_CACHE[resolved] = lib
    return lib, resolved


def _metrics_from_struct(m: _UDiTCStepMetrics) -> StepMetrics:
    """Convert C _UDiTCStepMetrics struct into a StepMetrics dataclass."""
    return StepMetrics(
        total_loss=m.total_loss,
        rf_loss=m.rf_loss,
        repa_loss=m.repa_loss,
        teacher_v_loss=m.teacher_v_loss,
        feat_64_loss=m.feat_64_loss,
        dmd_loss=m.dmd_loss,
        critic_loss=m.critic_loss,
        grad_norm=m.grad_norm,
        step_ms=m.step_ms,
    )


class ShardHandle:
    """Context-managed wrapper around a persistent mmap-backed UDiTShardHandle."""

    def __init__(self, shard_path: str | Path, lib_path: str | Path | None = None) -> None:
        """Open a .uditshard file via udit_shard_open.

        Args:
            shard_path: Path to the binary .uditshard file.
            lib_path: Optional explicit path to libudit_sm120f.so.
        """
        self._lib, self._lib_path = _load_library(lib_path)
        self._handle: int | None = None
        self._close_fn = getattr(self._lib, "udit_shard_close", None)
        open_fn = getattr(self._lib, "udit_shard_open", None)
        if open_fn is None or self._close_fn is None:
            raise NotImplementedError(
                "udit_shard_open/udit_shard_close are not exported by libudit_sm120f.so."
            )

        self._path = Path(shard_path)
        handle = open_fn(str(self._path).encode("utf-8"))
        if not handle:
            msg = self._lib.udit_last_error()
            err = msg.decode("utf-8", errors="replace") if msg else "unknown error"
            raise RuntimeError(f"udit_shard_open failed for {self._path}: {err}")
        self._handle = handle

    @property
    def handle(self) -> int:
        """Return the underlying opaque C UDiTShardHandle pointer."""
        if not self._handle:
            raise RuntimeError("ShardHandle is closed")
        return self._handle

    @property
    def path(self) -> Path:
        """Return the filesystem path of the opened shard."""
        return self._path

    @property
    def num_samples(self) -> int:
        """Return the number of samples in the opened shard."""
        num_fn = getattr(self._lib, "udit_shard_num_samples", None)
        if num_fn is None:
            raise NotImplementedError(
                "udit_shard_num_samples is not exported by libudit_sm120f.so."
            )
        count = int(num_fn(self.handle))
        if count < 0:
            msg = self._lib.udit_last_error()
            err = msg.decode("utf-8", errors="replace") if msg else "unknown error"
            raise RuntimeError(f"udit_shard_num_samples failed: {err}")
        return count

    def __len__(self) -> int:
        return self.num_samples

    def close(self) -> None:
        """Close the native shard reader and release its mmap handle."""
        d = self.__dict__
        handle = d.get("_handle")
        close_fn = d.get("_close_fn")
        if handle and close_fn is not None:
            d["_handle"] = None
            close_fn(handle)

    def __enter__(self) -> ShardHandle:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class UDiTEngine:
    """Managed Python interface over the CUDA 13.4 U-DiT-0.4B sm_120f engine."""

    def __init__(
        self,
        config: dict[str, Any] | str | Path | None = None,
        device_id: int = 0,
        allocate_train_state: bool = True,
        allocate_aux_heads: bool = True,
        lib_path: str | Path | None = None,
    ) -> None:
        """Initialize a native GPU U-DiT-0.4B instance.

        Args:
            config: Dict, JSON string, path to JSON config, or None for canonical 0.4B.
            device_id: CUDA device index.
            allocate_train_state: Allocate FP32 master weights, grads, Muon/AdamW & EMA buffers.
            allocate_aux_heads: Allocate REPA, Teacher 64x64, and DMD2 discriminator heads.
            lib_path: Optional explicit path to libudit_sm120f.so.
        """
        self._handle: int | None = None
        self._lib, self._lib_path = _load_library(lib_path)
        self._destroy_fn = self._lib.udit_destroy
        self._latent_channels = 32
        self._d_txt = 1024

        cfg_bytes: bytes | None
        if config is None:
            cfg_bytes = None
        elif isinstance(config, dict):
            cfg_bytes = json.dumps(config).encode("utf-8")
        elif isinstance(config, Path):
            cfg_bytes = config.read_text(encoding="utf-8").encode("utf-8")
        elif isinstance(config, str):
            is_file = False
            if not config.lstrip().startswith("{"):
                try:
                    is_file = Path(config).is_file()
                except OSError:
                    is_file = False
            if is_file:
                cfg_bytes = Path(config).read_text(encoding="utf-8").encode("utf-8")
            else:
                cfg_bytes = config.encode("utf-8")
        else:
            cfg_bytes = str(config).encode("utf-8")

        if cfg_bytes is not None:
            try:
                parsed_cfg = json.loads(cfg_bytes.decode("utf-8"))
                if isinstance(parsed_cfg, dict):
                    if "latent_channels" in parsed_cfg:
                        self._latent_channels = int(parsed_cfg["latent_channels"])
                    if "d_txt" in parsed_cfg:
                        self._d_txt = int(parsed_cfg["d_txt"])
            except (ValueError, TypeError):
                pass

        self._handle = self._lib.udit_create(
            cfg_bytes,
            int(device_id),
            1 if allocate_train_state else 0,
            1 if allocate_aux_heads else 0,
        )
        if not self._handle:
            raise RuntimeError(f"udit_create failed: {self._last_error()}")

    def _require_handle(self) -> int:
        if not self._handle:
            raise RuntimeError("UDiTEngine is closed")
        return self._handle

    def _last_error(self) -> str:
        msg = self._lib.udit_last_error()
        return msg.decode("utf-8", errors="replace") if msg else "unknown error"

    def close(self) -> None:
        """Release GPU allocations held by this engine."""
        d = self.__dict__
        handle = d.get("_handle")
        destroy_fn = d.get("_destroy_fn")
        if handle and destroy_fn is not None:
            d["_handle"] = None
            destroy_fn(handle)

    def __enter__(self) -> UDiTEngine:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def get_budget(self) -> BudgetInfo:
        """Return exact parameter counts and theoretical GMACs."""
        handle = self._require_handle()
        b = _UDiTCBudget()
        if self._lib.udit_get_budget(handle, ctypes.byref(b)) != 0:
            raise RuntimeError(self._last_error())
        return BudgetInfo(
            stem_and_out=b.stem_and_out,
            down_up_skip=b.down_up_skip,
            convnext_enc_dec=b.convnext_enc_dec,
            core_dit=b.core_dit,
            text_branch=b.text_branch,
            conditioning=b.conditioning,
            aux_train_heads=b.aux_train_heads,
            backbone_total=b.backbone_total,
            muon_params=b.muon_params,
            adamw_params=b.adamw_params,
            gmac_1024_l256=b.gmac_1024_l256,
            gmac_1024_l128=b.gmac_1024_l128,
        )

    def verify_zero_init(self) -> bool:
        """Verify all RFC zero-init invariants (out_conv, AdaLN alpha, U-skip gates)."""
        handle = self._require_handle()
        return bool(self._lib.udit_verify_zero_init(handle))

    def _validate_forward_inputs(
        self,
        x_t: np.ndarray,
        t: np.ndarray,
        txt: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[int, int, int, int, int]:
        """Validate forward input shapes and return (b, c, h8, w8, l_seq)."""
        if x_t.ndim != 4:
            raise ValueError(f"x_t must be 4D [B, C, H/8, W/8], got shape {x_t.shape}")
        b, c, h8, w8 = (int(d) for d in x_t.shape)
        if b <= 0 or c != self._latent_channels or h8 <= 0 or w8 <= 0:
            raise ValueError(
                f"Invalid x_t shape {x_t.shape}; "
                f"expected [B>0, {self._latent_channels}, H8>0, W8>0]"
            )
        if h8 % 4 != 0 or w8 % 4 != 0:
            raise ValueError(
                f"x_t spatial dims ({h8}, {w8}) must be multiples of 4 (image dims multiple of 32)"
            )
        if t.size != b:
            raise ValueError(f"t must have {b} elements, got shape {t.shape}")
        if txt.ndim != 3:
            raise ValueError(f"txt_hidden must be 3D [B, L, D_txt], got shape {txt.shape}")
        tb, l_seq, d_txt = (int(d) for d in txt.shape)
        if tb != b or l_seq <= 0 or d_txt != self._d_txt:
            raise ValueError(
                f"Invalid txt_hidden shape {txt.shape}; expected ({b}, L>0, {self._d_txt})"
            )
        if mask.ndim != 2 or mask.shape != (b, l_seq):
            raise ValueError(f"text_mask must have shape ({b}, {l_seq}), got {mask.shape}")
        return b, c, h8, w8, l_seq

    def _validate_sample_inputs(
        self,
        txt: np.ndarray,
        mask: np.ndarray,
        height: int,
        width: int,
        nfe_steps: int,
        shift_alpha: float,
        cfg_scale: float,
        txt_uncond: np.ndarray | None,
        mask_uncond: np.ndarray | None,
    ) -> tuple[int, int]:
        """Validate Euler sampler inputs and return (b, l_seq)."""
        if txt.ndim != 3:
            raise ValueError(f"txt_hidden must be 3D [B, L, D_txt], got shape {txt.shape}")
        b, l_seq, d_txt = (int(d) for d in txt.shape)
        if b <= 0 or l_seq <= 0 or d_txt != self._d_txt:
            raise ValueError(
                f"Invalid txt_hidden shape {txt.shape}; expected (B>0, L>0, {self._d_txt})"
            )
        if mask.ndim != 2 or mask.shape != (b, l_seq):
            raise ValueError(f"text_mask must have shape ({b}, {l_seq}), got {mask.shape}")
        if height <= 0 or width <= 0 or height % 32 != 0 or width % 32 != 0:
            raise ValueError(
                f"height and width must be positive multiples of 32, got ({height}, {width})"
            )
        if nfe_steps < 0:
            raise ValueError(f"nfe_steps must be >= 0, got {nfe_steps}")
        if not np.isfinite(shift_alpha) or shift_alpha <= 0.0:
            raise ValueError(f"shift_alpha must be finite and > 0, got {shift_alpha}")
        if not np.isfinite(cfg_scale):
            raise ValueError(f"cfg_scale must be finite, got {cfg_scale}")
        if txt_uncond is not None and txt_uncond.shape != (b, l_seq, d_txt):
            raise ValueError(
                f"txt_uncond must have shape {(b, l_seq, d_txt)}, got {txt_uncond.shape}"
            )
        if mask_uncond is not None and mask_uncond.shape != (b, l_seq):
            raise ValueError(f"mask_uncond must have shape {(b, l_seq)}, got {mask_uncond.shape}")
        return b, l_seq

    def forward(
        self,
        x_t: np.ndarray,
        t: np.ndarray,
        txt_hidden: np.ndarray,
        text_mask: np.ndarray,
    ) -> np.ndarray:
        """Run a single forward pass on GPU and return predicted velocity [B, C, H/8, W/8]."""
        handle = self._require_handle()
        x_t_c = np.ascontiguousarray(x_t, dtype=np.float32)
        t_c = np.ascontiguousarray(t, dtype=np.float32)
        txt_c = np.ascontiguousarray(txt_hidden, dtype=np.float32)
        mask_c = np.ascontiguousarray(text_mask, dtype=np.uint8)

        b, c, h8, w8, l_seq = self._validate_forward_inputs(x_t_c, t_c, txt_c, mask_c)
        out = np.empty((b, c, h8, w8), dtype=np.float32)

        rc = self._lib.udit_forward_f32(
            handle,
            x_t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            txt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(b),
            int(l_seq),
            int(h8 * 8),
            int(w8 * 8),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"udit_forward_f32 failed: {self._last_error()}")
        return out

    def sample_euler(
        self,
        txt_hidden: np.ndarray,
        text_mask: np.ndarray,
        height: int = 1024,
        width: int = 1024,
        nfe_steps: int = 4,
        shift_alpha: float = 3.0,
        cfg_scale: float = 1.0,
        txt_uncond: np.ndarray | None = None,
        mask_uncond: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample FLUX.2 latents [B, C, H/8, W/8] via 4-NFE DMD2 or N-step CFG Euler flow."""
        handle = self._require_handle()
        txt_c = np.ascontiguousarray(txt_hidden, dtype=np.float32)
        mask_c = np.ascontiguousarray(text_mask, dtype=np.uint8)
        tu_c = (
            np.ascontiguousarray(txt_uncond, dtype=np.float32) if txt_uncond is not None else None
        )
        mu_c = (
            np.ascontiguousarray(mask_uncond, dtype=np.uint8) if mask_uncond is not None else None
        )
        b, l_seq = self._validate_sample_inputs(
            txt_c, mask_c, height, width, nfe_steps, shift_alpha, cfg_scale, tu_c, mu_c
        )
        out = np.empty((b, self._latent_channels, height // 8, width // 8), dtype=np.float32)

        tu_ptr = (
            tu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if tu_c is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        mu_ptr = (
            mu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if mu_c is not None
            else ctypes.POINTER(ctypes.c_uint8)()
        )

        rc = self._lib.udit_sample_euler_f32(
            handle,
            txt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tu_ptr,
            mu_ptr,
            int(b),
            int(l_seq),
            int(height),
            int(width),
            int(nfe_steps),
            float(shift_alpha),
            float(cfg_scale),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"udit_sample_euler_f32 failed: {self._last_error()}")
        return out

    def forward_bf16(
        self,
        x_t_bf16: np.ndarray,
        t: np.ndarray,
        txt_hidden_bf16: np.ndarray,
        text_mask: np.ndarray,
    ) -> np.ndarray:
        """Run a single forward pass directly on raw uint16 BF16 buffers [B, C, H/8, W/8]."""
        handle = self._require_handle()
        fn = getattr(self._lib, "udit_forward_bf16", None)
        if fn is None:
            raise NotImplementedError("udit_forward_bf16 is not exported by libudit_sm120f.so.")
        if x_t_bf16.dtype != np.uint16:
            raise TypeError(f"x_t_bf16 must have dtype uint16 (raw BF16), got {x_t_bf16.dtype}")
        if txt_hidden_bf16.dtype != np.uint16:
            raise TypeError(
                f"txt_hidden_bf16 must have dtype uint16 (raw BF16), got {txt_hidden_bf16.dtype}"
            )

        x_t_c = np.ascontiguousarray(x_t_bf16, dtype=np.uint16)
        t_c = np.ascontiguousarray(t, dtype=np.float32)
        txt_c = np.ascontiguousarray(txt_hidden_bf16, dtype=np.uint16)
        mask_c = np.ascontiguousarray(text_mask, dtype=np.uint8)

        b, c, h8, w8, l_seq = self._validate_forward_inputs(x_t_c, t_c, txt_c, mask_c)
        out = np.empty((b, c, h8, w8), dtype=np.uint16)

        rc = fn(
            handle,
            x_t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            txt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            mask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(b),
            int(l_seq),
            int(h8 * 8),
            int(w8 * 8),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != 0:
            raise RuntimeError(f"udit_forward_bf16 failed: {self._last_error()}")
        return out

    def sample_euler_bf16(
        self,
        txt_hidden_bf16: np.ndarray,
        text_mask: np.ndarray,
        height: int = 1024,
        width: int = 1024,
        nfe_steps: int = 4,
        shift_alpha: float = 3.0,
        cfg_scale: float = 1.0,
        txt_uncond_bf16: np.ndarray | None = None,
        mask_uncond: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample raw uint16 BF16 FLUX.2 latents [B, C, H/8, W/8] without FP32 conversion."""
        handle = self._require_handle()
        fn = getattr(self._lib, "udit_sample_euler_bf16", None)
        if fn is None:
            raise NotImplementedError(
                "udit_sample_euler_bf16 is not exported by libudit_sm120f.so."
            )
        if txt_hidden_bf16.dtype != np.uint16:
            raise TypeError(
                f"txt_hidden_bf16 must have dtype uint16 (raw BF16), got {txt_hidden_bf16.dtype}"
            )

        txt_c = np.ascontiguousarray(txt_hidden_bf16, dtype=np.uint16)
        mask_c = np.ascontiguousarray(text_mask, dtype=np.uint8)
        tu_c = None
        if txt_uncond_bf16 is not None:
            if txt_uncond_bf16.dtype != np.uint16:
                raise TypeError(
                    "txt_uncond_bf16 must have dtype uint16 (raw BF16), "
                    f"got {txt_uncond_bf16.dtype}"
                )
            tu_c = np.ascontiguousarray(txt_uncond_bf16, dtype=np.uint16)
        mu_c = (
            np.ascontiguousarray(mask_uncond, dtype=np.uint8) if mask_uncond is not None else None
        )
        b, l_seq = self._validate_sample_inputs(
            txt_c, mask_c, height, width, nfe_steps, shift_alpha, cfg_scale, tu_c, mu_c
        )
        out = np.empty((b, self._latent_channels, height // 8, width // 8), dtype=np.uint16)

        tu_ptr = (
            tu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            if tu_c is not None
            else ctypes.POINTER(ctypes.c_uint16)()
        )
        mu_ptr = (
            mu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if mu_c is not None
            else ctypes.POINTER(ctypes.c_uint8)()
        )

        rc = fn(
            handle,
            txt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            mask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tu_ptr,
            mu_ptr,
            int(b),
            int(l_seq),
            int(height),
            int(width),
            int(nfe_steps),
            float(shift_alpha),
            float(cfg_scale),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != 0:
            raise RuntimeError(f"udit_sample_euler_bf16 failed: {self._last_error()}")
        return out

    def train_shard_step(
        self, shard_path: str | Path, start_idx: int, batch_size: int, step_idx: int
    ) -> StepMetrics:
        """Execute one Stage 1/2 training step directly from a .uditshard file."""
        handle = self._require_handle()
        m = _UDiTCStepMetrics()
        rc = self._lib.udit_train_shard_step(
            handle,
            str(shard_path).encode("utf-8"),
            int(start_idx),
            int(batch_size),
            int(step_idx),
            ctypes.byref(m),
        )
        if rc != 0:
            raise RuntimeError(f"udit_train_shard_step failed: {self._last_error()}")
        return _metrics_from_struct(m)

    def train_shard_steps(
        self,
        shard: ShardHandle | str | Path,
        start_step: int,
        num_steps: int,
        batch_size: int,
        grad_accum: int = 1,
        overfit_samples: int = 0,
        log_every: int = 1,
    ) -> StepMetrics:
        """Run multiple Stage 1/2 training steps in C++ with zero per-step Python overhead."""
        handle = self._require_handle()
        fn = getattr(self._lib, "udit_train_shard_steps", None)
        if fn is None:
            raise NotImplementedError(
                "udit_train_shard_steps is not exported by libudit_sm120f.so."
            )

        if isinstance(shard, ShardHandle):
            m = _UDiTCStepMetrics()
            rc = fn(
                handle,
                shard.handle,
                int(start_step),
                int(num_steps),
                int(batch_size),
                int(grad_accum),
                int(overfit_samples),
                int(log_every),
                ctypes.byref(m),
            )
            if rc != 0:
                raise RuntimeError(f"udit_train_shard_steps failed: {self._last_error()}")
            return _metrics_from_struct(m)

        with ShardHandle(shard, lib_path=self._lib_path) as opened:
            return self.train_shard_steps(
                opened,
                start_step=start_step,
                num_steps=num_steps,
                batch_size=batch_size,
                grad_accum=grad_accum,
                overfit_samples=overfit_samples,
                log_every=log_every,
            )

    def save_checkpoint(
        self, path: str | Path, use_ema: bool = True, include_aux: bool = False
    ) -> None:
        """Save native .udit checkpoint."""
        handle = self._require_handle()
        rc = self._lib.udit_save_checkpoint(
            handle,
            str(path).encode("utf-8"),
            1 if use_ema else 0,
            1 if include_aux else 0,
        )
        if rc != 0:
            raise RuntimeError(f"udit_save_checkpoint failed: {self._last_error()}")

    def load_checkpoint(self, path: str | Path) -> None:
        """Load native .udit checkpoint."""
        handle = self._require_handle()
        rc = self._lib.udit_load_checkpoint(handle, str(path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"udit_load_checkpoint failed: {self._last_error()}")
