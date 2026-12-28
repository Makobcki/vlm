"""Unified simultaneous 3-encoder GPU engine (<= 6.5 GB VRAM) with OOM micro-batch fallback."""

from __future__ import annotations

import gc
import gzip
import importlib.util
import logging
import math
import os
import re
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import PipelineConfig
from .device import (
    build_static_qwen_xla_attention_mask,
    is_xla_oom,
    pad_rgb_batch_static,
    prepare_static_xla_text_inputs,
    resolve_accelerator,
    resolve_xla_static_text_len,
    xla_autocast_context,
    xla_sync,
)
from .fp8 import (
    FP8_E4M3_MAX,
    FP8_SCALE_MIN,
    FP8TensorPayload,
    quantize_fp8_e4m3fn_batch,
    quantize_fp8_e4m3fn_masked_batch,
)
from .models import ModelsManifest
from .pca import FrozenDinoPCA
from .vae_fast import (
    FastFlux2EncoderModule,
    can_use_fast_flux2_encoder,
    can_use_fp8_flux2_encoder,
    preprocess_u8_to_vae_dino,
)

logger = logging.getLogger(__name__)

_DINO_NORM_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def _parse_cuda_device_index(device: str | torch.device) -> int | None:
    """Return CUDA device index for `'cuda'` / `'cuda:N'`, or `None` for non-CUDA devices."""
    dev_str = str(device).strip().lower()
    if dev_str == "cuda":
        return int(torch.cuda.current_device()) if torch.cuda.is_available() else None
    if dev_str.startswith("cuda:"):
        try:
            idx = int(dev_str.split(":", 1)[1])
        except ValueError:
            return None
        if not torch.cuda.is_available() or idx < 0 or idx >= torch.cuda.device_count():
            return None
        return idx
    return None


def build_compile_cache_filename(cfg: PipelineConfig, device: str = "cuda") -> str | None:
    """Return a deterministic TorchInductor cache archive filename for this GPU + config."""
    rt = cfg.runtime
    if not (
        rt.compile_vae
        or (rt.compile_dino and rt.dino_compile_mode != "none")
        or (rt.compile_qwen and rt.qwen_compile_mode != "none")
    ):
        return None
    dev_idx = _parse_cuda_device_index(device)
    if dev_idx is None:
        return None
    try:
        major, minor = torch.cuda.get_device_capability(dev_idx)
        gpu_tag = f"sm{major}{minor}"
    except Exception:
        gpu_tag = "cuda"
    pt_ver = re.sub(r"[^0-9A-Za-z._-]+", "_", str(torch.__version__))
    eff_compile_dino = bool(rt.compile_dino and rt.dino_compile_mode != "none")
    eff_compile_qwen = bool(rt.compile_qwen and rt.qwen_compile_mode != "none")
    dm = "ro" if (eff_compile_dino and rt.dino_compile_mode == "reduce-overhead") else "def"
    qm = "ro" if (eff_compile_qwen and rt.qwen_compile_mode == "reduce-overhead") else "def"
    qtag = re.sub(r"[^0-9A-Za-z]+", "", str(rt.qwen_quantization)) or "none"
    vfp8 = "fp8" if rt.vae_fp8 else ""
    flags = f"v{int(rt.compile_vae)}{vfp8}d{int(eff_compile_dino)}{dm}q{int(eff_compile_qwen)}{qm}"
    return (
        f"inductor_cache_{gpu_tag}_pt{pt_ver}_bs{rt.batch_size_512}_{rt.batch_size_1024}_"
        f"{flags}_cl{int(rt.vae_channels_last)}_{qtag}_d1024_{int(rt.save_dino_1024)}_fv3.bin.gz"
    )


def load_torch_compile_cache(cache_path: Path | None) -> bool:
    """Hot-load persisted TorchInductor/Triton cache artifacts before compiling models."""
    if cache_path is None or not cache_path.is_file() or cache_path.stat().st_size == 0:
        return False
    loader = getattr(torch.compiler, "load_cache_artifacts", None)
    if not callable(loader):
        return False
    t0 = time.monotonic()
    try:
        with gzip.open(cache_path, "rb") as fh:
            raw = fh.read()
        if not raw:
            return False
        info = loader(raw)
        logger.info(
            "Loaded TorchInductor compile cache %s (%.2f MB raw, %.2f MB gz) in %.2fs (%s)",
            cache_path,
            len(raw) / (1024**2),
            cache_path.stat().st_size / (1024**2),
            time.monotonic() - t0,
            info,
        )
        return True
    except Exception as exc:
        logger.warning(
            "Failed to load TorchInductor cache %s (%s: %s); will recompile cleanly.",
            cache_path,
            type(exc).__name__,
            exc,
        )
        return False


def save_torch_compile_cache(cache_path: Path | None, *, compresslevel: int = 6) -> bool:
    """Serialize current TorchInductor/Triton cache artifacts to a gzipped file atomically."""
    if cache_path is None:
        return False
    saver = getattr(torch.compiler, "save_cache_artifacts", None)
    if not callable(saver):
        return False
    t0 = time.monotonic()
    try:
        res = saver()
        if res is None:
            return False
        raw_bytes, info = res
        if not raw_bytes:
            return False
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
        try:
            with gzip.open(tmp_path, "wb", compresslevel=max(1, min(9, int(compresslevel)))) as fh:
                fh.write(raw_bytes)
            os.replace(tmp_path, cache_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        logger.info(
            "Saved TorchInductor compile cache -> %s (%.2f MB raw, %.2f MB gz) in %.2fs (%s)",
            cache_path,
            len(raw_bytes) / (1024**2),
            cache_path.stat().st_size / (1024**2),
            time.monotonic() - t0,
            info,
        )
        return True
    except Exception as exc:
        logger.warning(
            "Failed to save TorchInductor cache %s (%s: %s).",
            cache_path,
            type(exc).__name__,
            exc,
        )
        return False


def release_cuda_memory(label: str = "", device: str | torch.device | None = None) -> float:
    """Force Python GC + CUDA cache purge and return peak allocated VRAM in GB."""
    peak_gb = 0.0
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        peak_gb = float(torch.cuda.max_memory_allocated(device) / (1024**3))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    if label:
        logger.info("Released GPU memory after %s (peak allocated: %.2f GB)", label, peak_gb)
    return peak_gb


def flux2_bn_normalize(raw_latents: torch.Tensor, vae: Any) -> torch.Tensor:
    """Normalize raw FLUX.2 VAE latents [B, 32, H/8, W/8] via F.pixel_unshuffle(2) + vae.bn.

    Uses strictly F.pixel_unshuffle(z, 2) (channel order (C, 2, 2), matching diffusers
    Flux2KleinPipeline._patchify_latents bit-for-bit) and F.pixel_shuffle back to [B, 32, H/8, W/8].
    """
    if raw_latents.shape[2] % 2 != 0 or raw_latents.shape[3] % 2 != 0:
        raise ValueError(f"FLUX.2 latent spatial dims must be even, got {tuple(raw_latents.shape)}")
    patched = F.pixel_unshuffle(raw_latents.float(), 2)  # [B, 128, H/16, W/16]
    bn_mean = vae.bn.running_mean.detach().float().view(1, -1, 1, 1).to(patched.device)
    bn_eps = float(getattr(vae.config, "batch_norm_eps", 1e-4))
    bn_std = torch.sqrt(
        vae.bn.running_var.detach().float().view(1, -1, 1, 1).to(patched.device) + bn_eps
    )
    normed_128 = (patched - bn_mean) / bn_std
    return F.pixel_shuffle(normed_128, 2)  # [B, 32, H/8, W/8]


def flux2_bn_denormalize(norm_latents: torch.Tensor, vae: Any) -> torch.Tensor:
    """Invert 128-channel vae.bn normalization via F.pixel_unshuffle(2) before vae.decode()."""
    patched = F.pixel_unshuffle(norm_latents.float(), 2)
    bn_mean = vae.bn.running_mean.detach().float().view(1, -1, 1, 1).to(patched.device)
    bn_eps = float(getattr(vae.config, "batch_norm_eps", 1e-4))
    bn_std = torch.sqrt(
        vae.bn.running_var.detach().float().view(1, -1, 1, 1).to(patched.device) + bn_eps
    )
    denorm_128 = patched * bn_std + bn_mean
    return F.pixel_shuffle(denorm_128, 2)


def extract_masked_hidden_states(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> list[torch.Tensor]:
    """Extract only real non-padding tokens using boolean mask `hs[i][mask[i].bool()]`.

    Works identically regardless of padding side (never slices `hs[i, :L_real]`).
    """
    mask_bool = attention_mask.bool()
    return [hidden_states[i][mask_bool[i]] for i in range(hidden_states.shape[0])]


def load_dinov3_small(manifest: ModelsManifest, device: str | torch.device) -> tuple[Any, str, int]:
    """Load DINOv3-Small (BF16) from cached weights without hitting gated endpoints."""
    import timm
    from safetensors.torch import load_file as load_safetensors

    local_dir = Path(manifest.dino.local_dir)
    timm_name = manifest.dino.timm_model_name or "vit_small_patch16_dinov3.lvd1689m"
    weights_file = local_dir / "model.safetensors"

    try:
        if weights_file.is_file():
            model = timm.create_model(timm_name, pretrained=False, dynamic_img_size=True)
            state_dict = load_safetensors(str(weights_file))
            model.load_state_dict(state_dict, strict=True)
        else:
            model = timm.create_model(
                f"hf-hub:{manifest.dino.repo_id}", pretrained=True, dynamic_img_size=True
            )
        model = model.to(device=device, dtype=torch.bfloat16).eval()
        num_prefix = int(getattr(model, "num_prefix_tokens", 1))
        return model, "timm", num_prefix
    except Exception as exc:
        logger.warning("timm load failed (%s); falling back to transformers AutoModel.", exc)
        from transformers import AutoModel

        model = AutoModel.from_pretrained(str(local_dir), dtype=torch.bfloat16).eval()
        model.to(device)
        num_reg = int(getattr(getattr(model, "config", None), "num_register_tokens", 0) or 0)
        return model, "transformers", 1 + num_reg


def extract_dinov3_spatial_patches(
    model: Any,
    backend: str,
    num_prefix: int,
    rgb_batch_u8: np.ndarray,
    device: str | torch.device,
) -> torch.Tensor:
    """Extract dense spatial patch-16 tokens [B, H/16, W/16, D_dino] without CLS/register tokens."""
    b, h, w, _ = rgb_batch_u8.shape
    if h % 16 != 0 or w % 16 != 0:
        raise ValueError(f"DINOv3 input spatial dims must be divisible by 16, got {h}x{w}")
    h16, w16 = h // 16, w // 16
    n_patches = h16 * w16

    dev_key = str(device)
    norm_pair = _DINO_NORM_CACHE.get(dev_key)
    if norm_pair is None:
        mean_im = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        std_im = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        _DINO_NORM_CACHE[dev_key] = (mean_im, std_im)
    else:
        mean_im, std_im = norm_pair

    x = torch.from_numpy(rgb_batch_u8).to(device=device, dtype=torch.float32)
    x = x.permute(0, 3, 1, 2).contiguous()
    x.mul_(1.0 / 255.0).sub_(mean_im).div_(std_im)
    x = x.to(torch.bfloat16)

    if backend == "timm":
        feats = model.forward_features(x)
        patch_toks = feats[:, num_prefix : num_prefix + n_patches]
    else:
        d_out = model(pixel_values=x).last_hidden_state
        patch_toks = d_out[:, -n_patches:]

    return patch_toks.reshape(b, h16, w16, -1)


def _apply_weight_only_quant(model: torch.nn.Module, mode: str, device: str) -> str:
    """Apply torchao weight-only INT8/FP8 to Linear layers while keeping embed_tokens intact.

    Supports ``"torchao_int8_wo"`` (or ``"int8"``), ``"torchao_fp8_wo"`` (or ``"fp8"``),
    and ``"none"`` (pure BF16 with zero dequantization overhead).
    """
    mode_norm = mode.strip().lower()
    if mode_norm in ("none", "bf16", "off"):
        return "none"
    dev_idx = _parse_cuda_device_index(device)
    if dev_idx is None:
        return "none"

    try:
        from torchao.quantization import Float8WeightOnlyConfig, Int8WeightOnlyConfig, quantize_

        if mode_norm in ("fp8", "torchao_fp8_wo"):
            major, minor = torch.cuda.get_device_capability(dev_idx)
            if (major, minor) < (8, 9):
                logger.warning(
                    "Float8WeightOnlyConfig requires sm_89+ (Ada/Hopper/Blackwell), "
                    "got sm_%d%d; falling back to pure BF16 ('none').",
                    major,
                    minor,
                )
                return "none"
            quantize_(model, Float8WeightOnlyConfig())
            return "torchao_fp8_wo"
        if mode_norm in ("int8", "torchao_int8_wo"):
            quantize_(model, Int8WeightOnlyConfig())
            return "torchao_int8_wo"
        logger.warning(
            "Unknown Qwen quantization mode %r; falling back to pure BF16 ('none').",
            mode,
        )
    except Exception as exc:
        logger.warning(
            "torchao weight-only quantization (%s) failed: %s; falling back to BF16.",
            mode_norm,
            exc,
        )
    return "none"


def _fast_single_chunk_gated_delta_rule(
    orig_fn: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Single-chunk fast path for Qwen3.5 GatedDeltaNet when `L <= chunk_size` and no state.

    Skips the second `torch.linalg.solve_triangular` (`k_cumdecay`) and zero-state matmuls that
    cancel identically to zero when `num_chunks == 1` and `initial_state is None`.
    """
    seq_len = int(key.shape[1])
    if seq_len > chunk_size or initial_state is not None or output_final_state:
        return orig_fn(
            query,
            key,
            value,
            g,
            beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    initial_dtype = query.dtype
    num_k_heads = int(key.shape[2])
    k_head_dim = int(key.shape[3])
    num_v_heads = int(value.shape[-2])
    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    q = query.transpose(1, 2).float()
    k = key.transpose(1, 2).float()
    v = value.transpose(1, 2).float()
    b = beta.transpose(1, 2).float()
    d = g.transpose(1, 2).float()

    if use_qk_l2norm_in_kernel:
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    q = q * (k_head_dim**-0.5)

    v_beta = v * b.unsqueeze(-1)
    k_beta = k * b.unsqueeze(-1)
    cum_decay = d.cumsum(dim=-1)
    strictly_upper = torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device).triu(1)
    pw_decay = (
        (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2))
        .masked_fill(strictly_upper, float("-inf"))
        .exp()
    )
    if q.device.type == "xla":
        with torch.autocast(device_type="xla", enabled=False):
            ut_system = (k_beta @ k.transpose(-1, -2)) * pw_decay
            intra_attn = (q @ k.transpose(-1, -2)) * pw_decay
            new_values = torch.linalg.solve_triangular(
                ut_system, v_beta, upper=False, unitriangular=True
            )
            out = (intra_attn @ new_values).transpose(1, 2).to(initial_dtype)
    else:
        ut_system = (k_beta @ k.transpose(-1, -2)) * pw_decay
        intra_attn = (q @ k.transpose(-1, -2)) * pw_decay
        new_values = torch.linalg.solve_triangular(
            ut_system, v_beta, upper=False, unitriangular=True
        )
        out = (intra_attn @ new_values).transpose(1, 2).to(initial_dtype)
    return out, None


def _maybe_patch_qwen35_single_chunk_gdr(*, prefer_compiled_torch: bool = False) -> bool:
    """Install zero-graph-break Qwen3.5 GatedDeltaNet fast path for compiled CUDA / non-fla runs.

    When `compile_qwen=True` on CUDA (`prefer_compiled_torch=True`), bypassing `fla`'s autograd
    wrapper eliminates 18 Dynamo graph breaks, ~80 fragmented CUDA Graph launches, and ~80s cold
    Triton autotuning while routing `L <= chunk_size` through `_fast_single_chunk_gated_delta_rule`
    and `L > chunk_size` through HF's unwrapped pure-PyTorch multi-chunk reference.
    """
    has_fla = importlib.util.find_spec("fla") is not None
    if has_fla and not prefer_compiled_torch:
        return False
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qm
    except Exception:
        return False

    cur = getattr(qm, "torch_chunk_gated_delta_rule", None)
    if cur is None or getattr(cur, "_udit_fast_single_chunk", False):
        return bool(getattr(cur, "_udit_fast_single_chunk", False))

    orig_fn = getattr(cur, "__wrapped__", cur)

    def _wrapped(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _fast_single_chunk_gated_delta_rule(orig_fn, *args, **kwargs)

    _wrapped._udit_fast_single_chunk = True  # type: ignore[attr-defined]
    qm.torch_chunk_gated_delta_rule = _wrapped
    logger.info(
        "Enabled zero-graph-break Qwen3.5 GatedDeltaNet fast path "
        "(fla_installed=%s, prefer_compiled_torch=%s).",
        has_fla,
        prefer_compiled_torch,
    )
    return True


def _maybe_patch_qwen35_causal_conv1d() -> bool:
    """Replace PyTorch reference `causal_conv1d_fn` with fused strided Triton k=4 kernel on CUDA."""
    if importlib.util.find_spec("causal_conv1d") is not None:
        return False
    if not (hasattr(torch.ops, "fp8pipe") and hasattr(torch.ops.fp8pipe, "causal_conv1d_k4_silu")):
        return False
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qm
    except Exception:
        return False

    cur = getattr(qm, "causal_conv1d_fn", None)
    if cur is None or getattr(cur, "_udit_fast_causal_conv1d", False):
        return bool(getattr(cur, "_udit_fast_causal_conv1d", False))

    orig_fn = cur

    def _wrapped_causal_conv1d(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if (
            x.is_cuda
            and weight.is_cuda
            and x.ndim == 3
            and weight.ndim == 2
            and int(weight.shape[1]) == 4
            and int(weight.shape[0]) == int(x.shape[1])
            and x.dtype in (torch.bfloat16, torch.float16)
            and activation in (None, "silu", "swish")
            and (bias is None or bias.is_cuda)
        ):
            return torch.ops.fp8pipe.causal_conv1d_k4_silu(
                x, weight, bias, activation in ("silu", "swish")
            )
        return orig_fn(x, weight, bias=bias, activation=activation, **kwargs)

    _wrapped_causal_conv1d._udit_fast_causal_conv1d = True  # type: ignore[attr-defined]
    qm.causal_conv1d_fn = _wrapped_causal_conv1d
    logger.info("Enabled fused strided Triton causal_conv1d_k4_silu fast path for Qwen3.5.")
    return True


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    return False


@dataclass
class EncodedBatchItem:
    """Single encoded output produced by `UnifiedFP8Encoder.encode_batch`."""

    latent: FP8TensorPayload
    dino_pca: FP8TensorPayload | None
    text_emb: FP8TensorPayload
    caption_len: int
    # Optional unquantized CPU tensors populated only when `return_debug=True` (validate_shard.py)
    debug_latent_f32: torch.Tensor | None = None
    debug_dino_f32: torch.Tensor | None = None
    debug_text_f32: torch.Tensor | None = None


class UnifiedFP8Encoder:
    """Simultaneous 3-encoder GPU engine (FLUX.2 VAE enc + DINOv3-Small/PCA + Qwen3.5-0.8B).

    Keeps all three frozen encoders resident on GPU concurrently in `torch.inference_mode()`
    within <= 6.5 GB VRAM (target ~3.5-4.5 GB) with automatic micro-batch OOM fallback.
    """

    def __init__(
        self,
        manifest: ModelsManifest,
        pca: FrozenDinoPCA,
        cfg: PipelineConfig,
        device: str = "auto",
    ) -> None:
        from diffusers import AutoencoderKLFlux2
        from transformers import AutoModel, AutoTokenizer

        self.cfg = cfg
        self.backend, self.torch_device = resolve_accelerator(
            requested_device=device,
            accelerator=cfg.runtime.accelerator,
        )
        self.device = self.backend
        self.vram_ceiling_gb = cfg.runtime.vram_ceiling_gb
        self.save_dino_1024 = cfg.runtime.save_dino_1024
        self.vae_channels_last = bool(cfg.runtime.vae_channels_last and self.device == "cuda")
        self.vae_compiled = False
        self.vae_fast_path = False
        self.vae_fp8_active = False
        self.dino_compiled = False
        self.qwen_compiled = False
        self._pinned_rgb_buf: torch.Tensor | None = None
        self._pinned_d2h_bufs: dict[str, torch.Tensor] = {}
        self._effective_bs_512 = max(1, int(cfg.runtime.batch_size_512))
        self._effective_bs_1024 = max(1, int(cfg.runtime.batch_size_1024))
        self._timing_batches_logged = 0
        self.last_batch_timing_ms: dict[str, Any] | None = None
        self._xla_sync_fn: Callable[[], None] = xla_sync
        self._xla_compiled_buckets: set[tuple[int, int, int, int, bool]] = set()
        self._xla_warmup_buckets_target = 8
        self._xla_recompile_warn_sec = float(cfg.runtime.xla_recompile_warn_sec)
        self._xla_recompile_warnings = 0

        txt_cfg = cfg.raw.get("models", {}).get("text_encoder", {})
        self.hidden_idx = int(txt_cfg.get("hidden_state_index", -2))
        self.d_txt_expected = int(txt_cfg.get("expected_hidden_size", 1024))
        quant_mode = cfg.runtime.qwen_quantization

        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = bool(cfg.runtime.cudnn_benchmark)
            torch.cuda.reset_peak_memory_stats(self.torch_device)
            if cfg.runtime.compile_vae or cfg.runtime.compile_dino or cfg.runtime.compile_qwen:
                os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
                try:
                    import torch._inductor.config as inductor_cfg

                    inductor_cfg.compile_threads = min(12, max(4, os.cpu_count() or 4))
                except Exception:
                    pass

        # 1. FLUX.2 VAE (BF16): strip decoder & post_quant_conv BEFORE moving to GPU
        vae_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
        if manifest.flux2_vae.subfolder:
            vae_kwargs["subfolder"] = manifest.flux2_vae.subfolder
        vae = AutoencoderKLFlux2.from_pretrained(manifest.flux2_vae.local_dir, **vae_kwargs).eval()
        if hasattr(vae, "decoder"):
            vae.decoder = None
        if hasattr(vae, "post_quant_conv"):
            vae.post_quant_conv = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        if self.vae_channels_last:
            self.vae = vae.to(device=self.torch_device, memory_format=torch.channels_last)
        else:
            self.vae = vae.to(self.torch_device)
        self._vae_encoder_eager = self.vae.encoder
        self._vae_encoder_compiled: Any | None = None
        self._vae_fast_eager: Any | None = None
        self._vae_fast_compiled: Any | None = None
        if can_use_fast_flux2_encoder(self.vae, str(self.torch_device), self.vae_channels_last):
            try:
                use_vae_fp8 = bool(
                    cfg.runtime.vae_fp8 and can_use_fp8_flux2_encoder(str(self.torch_device))
                )
                self._vae_fast_eager = FastFlux2EncoderModule(self.vae, use_fp8=use_vae_fp8).eval()
                self.vae_fast_path = True
                self.vae_fp8_active = use_vae_fp8
                if cfg.runtime.compile_vae:
                    torch._dynamo.config.cache_size_limit = max(
                        64, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
                    )
                    self._vae_fast_compiled = torch.compile(
                        self._vae_fast_eager,
                        mode="default",
                        dynamic=False,
                    )
                    self.vae_compiled = True
            except Exception as exc:
                logger.warning(
                    "FastFlux2EncoderModule init/compile failed (%s); using standard VAE path.",
                    exc,
                )
                self._vae_fast_eager = None
                self._vae_fast_compiled = None
                self.vae_fast_path = False
                self.vae_fp8_active = False
        if not self.vae_fast_path and cfg.runtime.compile_vae and self.device == "cuda":
            try:
                # Static shapes per AR bucket (8 buckets x 2 tiers -> cache_size_limit=64).
                # Use mode="default" (never max_autotune) to avoid `Not enough SMs` warnings
                # and multi-minute Triton autotune searches.
                torch._dynamo.config.cache_size_limit = max(
                    64, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
                )
                self._vae_encoder_compiled = torch.compile(
                    self._vae_encoder_eager,
                    mode="default",
                    dynamic=False,
                )
                self.vae_compiled = True
            except Exception as exc:
                logger.warning("torch.compile(vae.encoder) failed (%s); using eager mode.", exc)
        self._bn_mean = (
            self.vae.bn.running_mean.detach().float().view(1, -1, 1, 1).to(self.torch_device)
        )
        bn_eps = float(getattr(self.vae.config, "batch_norm_eps", 1e-4))
        self._bn_std = torch.sqrt(
            self.vae.bn.running_var.detach().float().view(1, -1, 1, 1).to(self.torch_device)
            + bn_eps
        )

        # 2. DINOv3-Small (BF16) + frozen PCA matrices on accelerator in BF16
        self.dino_model, self.dino_backend, self.dino_num_prefix = load_dinov3_small(
            manifest, self.torch_device
        )
        self._pca_mean_bf16 = pca.mean.to(device=self.torch_device, dtype=torch.bfloat16)
        self._pca_comp_t_bf16 = pca.components.to(
            device=self.torch_device, dtype=torch.bfloat16
        ).t()
        self._dino_fn_eager: Callable[[torch.Tensor], torch.Tensor] = (
            self.dino_model.forward_features
            if self.dino_backend == "timm"
            else (lambda x: self.dino_model(pixel_values=x).last_hidden_state)
        )
        self._dino_fn_compiled: Callable[[torch.Tensor], torch.Tensor] | None = None
        self._dino_pca_compiled: Callable[[torch.Tensor], torch.Tensor] | None = None
        self._dino_fn_compiled_orig: Callable[[torch.Tensor], torch.Tensor] | None = None
        if (
            cfg.runtime.compile_dino
            and cfg.runtime.dino_compile_mode != "none"
            and self.device == "cuda"
        ):
            try:
                torch._dynamo.config.cache_size_limit = max(
                    64, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
                )
                # Fuse DINOv3 forward + patch slicing + BF16 PCA projection into one CUDA Graph.
                _dino_mod = self.dino_model
                _dino_backend = self.dino_backend
                _dino_prefix = int(self.dino_num_prefix)
                _pca_mean = self._pca_mean_bf16
                _pca_comp_t = self._pca_comp_t_bf16

                class _FusedDinoPCAModule(torch.nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.dino = _dino_mod
                        self.register_buffer("pca_mean", _pca_mean, persistent=False)
                        self.register_buffer("pca_comp_t", _pca_comp_t, persistent=False)

                    def forward(self, x: torch.Tensor) -> torch.Tensor:
                        b_in, _, h_in, w_in = x.shape
                        h16_in, w16_in = h_in // 16, w_in // 16
                        n_p = h16_in * w16_in
                        if _dino_backend == "timm":
                            feats = self.dino.forward_features(x)
                            patch_toks = feats[:, _dino_prefix : _dino_prefix + n_p]
                        else:
                            feats = self.dino(pixel_values=x).last_hidden_state
                            patch_toks = feats[:, -n_p:]
                        patch_toks = patch_toks.reshape(b_in, h16_in, w16_in, -1)
                        return torch.matmul(patch_toks - self.pca_mean, self.pca_comp_t)

                self._dino_pca_compiled = torch.compile(
                    _FusedDinoPCAModule().eval(),
                    mode=cfg.runtime.dino_compile_mode,
                    dynamic=False,
                )
                # Keep _dino_fn_compiled populated as sentinel so tests/telemetry stay consistent.
                self._dino_fn_compiled = self._dino_pca_compiled
                self._dino_fn_compiled_orig = self._dino_pca_compiled
                self.dino_compiled = True
            except Exception as exc:
                logger.warning("torch.compile(dino) failed (%s); using eager mode.", exc)

        self._dino_mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.torch_device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self._dino_std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.torch_device, dtype=torch.float32
        ).view(1, 3, 1, 1)

        # 3. Qwen3.5-0.8B (language_model only, optional torchao INT8/FP8 or pure BF16)
        self._tokenizer_dir = manifest.text_encoder.local_dir
        self._tokenizer_lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_dir)
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        full_model = AutoModel.from_pretrained(
            manifest.text_encoder.local_dir,
            dtype=torch.bfloat16,
        ).eval()
        lm = getattr(full_model, "language_model", full_model)
        if lm is not full_model:
            del full_model
            gc.collect()
        if self.backend == "xla" and hasattr(lm, "config"):
            # Disable KV caching globally on XLA to keep the HLO graph strictly static.
            lm.config.use_cache = False
        # When hidden_state_index == -2 (penultimate layer), trim the unused final transformer
        # layer and final RMSNorm so forward() returns exact hidden_states[-2] as
        # last_hidden_state (0.0 diff, ~30 MB VRAM saved, skips capture_outputs hooks).
        self._lm_trimmed_penultimate = False
        if (
            self.hidden_idx == -2
            and isinstance(getattr(lm, "layers", None), torch.nn.ModuleList)
            and isinstance(getattr(lm, "norm", None), torch.nn.Module)
            and hasattr(lm, "config")
            and len(lm.layers) >= 2
            and getattr(lm.config, "num_hidden_layers", None) == len(lm.layers)
        ):
            lm.layers = torch.nn.ModuleList(list(lm.layers[:-1]))
            lm.config.num_hidden_layers = len(lm.layers)
            lm.norm = torch.nn.Identity()
            self._lm_trimmed_penultimate = True
        self.lm = lm.to(self.torch_device)
        self.text_quant_mode = _apply_weight_only_quant(self.lm, quant_mode, str(self.torch_device))
        fla_installed = importlib.util.find_spec("fla") is not None
        logger.info(
            "Qwen3.5 GatedDeltaNet backend: flash-linear-attention installed=%s, "
            "dino_compile_mode=%s, qwen_compile_mode=%s",
            fla_installed,
            cfg.runtime.dino_compile_mode,
            cfg.runtime.qwen_compile_mode,
        )
        will_compile_qwen = bool(
            cfg.runtime.compile_qwen
            and cfg.runtime.qwen_compile_mode != "none"
            and self.device == "cuda"
        )
        if self.device in ("cuda", "xla"):
            _maybe_patch_qwen35_single_chunk_gdr(prefer_compiled_torch=will_compile_qwen)
        if self.device == "cuda":
            _maybe_patch_qwen35_causal_conv1d()
        self._lm_eager = self.lm
        self._lm_compiled: Any | None = None
        if will_compile_qwen:
            try:
                torch._dynamo.config.cache_size_limit = max(
                    64, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
                )
                self._lm_compiled = torch.compile(
                    self._lm_eager,
                    mode=cfg.runtime.qwen_compile_mode,
                    dynamic=False,
                )
                self.qwen_compiled = True
            except Exception as exc:
                logger.warning("torch.compile(lm) failed (%s); using eager mode.", exc)

        if self.device == "cuda":
            torch.cuda.empty_cache()
        loaded_gb = self.peak_vram_gb()
        logger.info(
            "UnifiedFP8Encoder ready on %s (vae_channels_last=%s, vae_fast_path=%s, "
            "vae_fp8=%s, vae_compiled=%s, dino_compiled=%s, qwen_compiled=%s, cudnn_benchmark=%s, "
            "Qwen quant=%s, save_dino_1024=%s, resident/peak VRAM=%.2f GB, limit=%.2f GB)",
            self.torch_device,
            self.vae_channels_last,
            self.vae_fast_path,
            self.vae_fp8_active,
            self.vae_compiled,
            self.dino_compiled,
            self.qwen_compiled,
            bool(cfg.runtime.cudnn_benchmark and self.device == "cuda"),
            self.text_quant_mode,
            self.save_dino_1024,
            loaded_gb,
            self.vram_ceiling_gb,
        )

    def clone_tokenizer(self) -> Any:
        """Create an independent tokenizer instance for the background prefetch producer thread.

        Avoids concurrent mutation of Hugging Face Rust tokenizer padding/truncation state
        between the prefetch thread (`encode`) and the GPU thread (`__call__`).
        """
        from transformers import AutoTokenizer

        with self._tokenizer_lock:
            tok = AutoTokenizer.from_pretrained(self._tokenizer_dir)
            tok.padding_side = "right"
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
        return tok

    def peak_vram_gb(self) -> float:
        """Return peak CUDA allocated memory in GiB."""
        if self.device != "cuda" or not torch.cuda.is_available():
            return 0.0
        return float(torch.cuda.max_memory_allocated(self._torch_device()) / (1024**3))

    def effective_batch_size(self, resolution_tier: int) -> int:
        """Return active compiled micro-batch size for a resolution tier after any OOM backoff."""
        if resolution_tier >= 1024:
            return int(getattr(self, "_effective_bs_1024", self.cfg.runtime.batch_size_1024))
        return int(getattr(self, "_effective_bs_512", self.cfg.runtime.batch_size_512))

    def _is_xla(self) -> bool:
        """Return True when this encoder runs on the PyTorch/XLA (TPU) backend."""
        return getattr(self, "backend", self.device) == "xla"

    def _torch_device(self) -> Any:
        """Return the concrete `torch.device` (or device string) for tensor placement."""
        return getattr(self, "torch_device", self.device)

    def close(self) -> float:
        """Release all three encoders from accelerator cleanly."""
        was_compiled = bool(
            getattr(self, "vae_compiled", False)
            or getattr(self, "dino_compiled", False)
            or getattr(self, "qwen_compiled", False)
        )
        for attr in (
            "vae",
            "_vae_encoder_eager",
            "_vae_encoder_compiled",
            "_vae_fast_eager",
            "_vae_fast_compiled",
            "dino_model",
            "_dino_fn_eager",
            "_dino_fn_compiled",
            "_dino_pca_compiled",
            "_dino_fn_compiled_orig",
            "lm",
            "_lm_eager",
            "_lm_compiled",
            "tokenizer",
            "_pinned_rgb_buf",
            "_pinned_d2h_bufs",
            "_bn_mean",
            "_bn_std",
            "_pca_mean_bf16",
            "_pca_comp_t_bf16",
            "_dino_mean",
            "_dino_std",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        self.vae_compiled = False
        self.dino_compiled = False
        self.qwen_compiled = False
        if was_compiled:
            try:
                torch._dynamo.reset()
            except Exception:
                pass
        if getattr(self, "backend", self.device) == "cuda":
            return release_cuda_memory("UnifiedFP8Encoder", device=self._torch_device())
        gc.collect()
        return 0.0

    def __enter__(self) -> UnifiedFP8Encoder:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _get_pinned_d2h(self, key: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Return a reusable pinned host buffer of `shape`/`dtype` for async GPU->CPU DMA."""
        bufs: dict[str, torch.Tensor] | None = getattr(self, "_pinned_d2h_bufs", None)
        if bufs is None:
            bufs = {}
            self._pinned_d2h_bufs = bufs
        need = 1
        for d in shape:
            need *= int(d)
        buf = bufs.get(key)
        if buf is None or buf.dtype != dtype or int(buf.numel()) < need:
            buf = torch.empty(max(1, need), dtype=dtype, pin_memory=True)
            bufs[key] = buf
        return buf[:need].view(shape)

    @staticmethod
    def _gpu_quantize_fp8_batch(
        tensor: torch.Tensor,
        fp8_max: float = FP8_E4M3_MAX,
        scale_min: float = FP8_SCALE_MIN,
        *,
        check_finite: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize `[B, ...]` on GPU to `(uint8 [B, ...], float32 scales [B])`."""
        t_f32 = tensor.detach().float()
        b = int(t_f32.shape[0])
        reduce_dims = tuple(range(1, t_f32.ndim))
        amax = t_f32.abs().amax(dim=reduce_dims, keepdim=True)
        scale_t = torch.clamp(amax / fp8_max, min=scale_min)
        if check_finite and not bool(torch.isfinite(scale_t).all().item()):
            raise ValueError("Cannot quantize non-finite (NaN/Inf) batch tensor to FP8.")
        scaled = torch.clamp(t_f32 / scale_t, min=-fp8_max, max=fp8_max)
        q_u8 = scaled.to(torch.float8_e4m3fn).contiguous().view(torch.uint8)
        return q_u8, scale_t.reshape(b)

    @staticmethod
    def _gpu_quantize_fp8_masked_batch(
        tensor: torch.Tensor,
        attention_mask: torch.Tensor,
        fp8_max: float = FP8_E4M3_MAX,
        scale_min: float = FP8_SCALE_MIN,
        *,
        check_finite: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize masked `[B, L, D]` on GPU to `(uint8 [B, L, D], float32 scales [B])`."""
        t_f32 = tensor.detach().float()
        if t_f32.ndim != 3:
            raise ValueError(f"Expected 3D sequence tensor [B, L, D], got {tuple(t_f32.shape)}")
        b, l_seq = int(t_f32.shape[0]), int(t_f32.shape[1])
        if tuple(attention_mask.shape) != (b, l_seq):
            raise ValueError(
                f"attention_mask shape mismatch: got {tuple(attention_mask.shape)}, "
                f"expected {(b, l_seq)}"
            )
        mask_bool = attention_mask.bool()
        masked_abs = t_f32.abs().masked_fill(~mask_bool.unsqueeze(-1), 0.0)
        amax = masked_abs.amax(dim=(1, 2), keepdim=True)
        scale_t = torch.clamp(amax / fp8_max, min=scale_min)
        if check_finite and not bool(torch.isfinite(scale_t).all().item()):
            raise ValueError("Cannot quantize non-finite (NaN/Inf) masked sequence to FP8.")
        scaled = torch.clamp(t_f32 / scale_t, min=-fp8_max, max=fp8_max)
        q_u8 = scaled.to(torch.float8_e4m3fn).contiguous().view(torch.uint8)
        return q_u8, scale_t.reshape(b)

    def _forward_all_encoders(
        self,
        rgb_batch_u8: np.ndarray,
        prompts: list[str],
        max_text_len: int,
        encode_dino: bool,
        pinned_rgb_tensor: torch.Tensor | None = None,
        pretokenized: dict[str, torch.Tensor] | None = None,
        stage_pause_fn: Callable[[float], None] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        np.ndarray | None,
        list[int],
        dict[str, Any],
    ]:
        """Run stages 1-3 (preprocess + VAE + optional DINOv3 + Qwen3.5) inside inference_mode."""
        b, h, w, _ = rgb_batch_u8.shape
        h16, w16 = h // 16, w // 16
        n_patches = h16 * w16

        logged_cnt = int(getattr(self, "_timing_batches_logged", 0))
        batch_counter = int(getattr(self, "_batches_encoded", 0)) + 1
        self._batches_encoded = batch_counter
        seen_shapes: dict[tuple[int, int, int], int] = getattr(self, "_seen_batch_shapes", None)
        if seen_shapes is None:
            seen_shapes = {}
            self._seen_batch_shapes = seen_shapes
        shape_key = (b, h, w)
        shape_hits = seen_shapes.get(shape_key, 0) + 1
        seen_shapes[shape_key] = shape_hits
        warm_logged = int(getattr(self, "_warm_timing_logged", 0))
        any_compiled = bool(
            getattr(self, "_vae_fast_compiled", None) is not None
            or getattr(self, "_vae_encoder_compiled", None) is not None
            or getattr(self, "_dino_fn_compiled", None) is not None
            or getattr(self, "_lm_compiled", None) is not None
        )
        # Hit #1 = Dynamo/Inductor compile, Hit #2 = CUDA Graph capture, Hit #3 = warm replay!
        is_warm_timing = any_compiled and shape_hits == 3 and warm_logged < 2
        do_timing = (logged_cnt == 0 or is_warm_timing) and (stage_pause_fn is None)
        if is_warm_timing:
            self._warm_timing_logged = warm_logged + 1
        cuda_sync = do_timing and self.device == "cuda" and torch.cuda.is_available()
        vae_ms = 0.0
        dino_ms = 0.0
        qwen_ms = 0.0
        using_compiled = False
        using_dino_compiled = False
        using_qwen_compiled = False

        # Mark CUDA Graph step boundary once per batch before any reduce-overhead replay.
        if self.device == "cuda" and (
            getattr(self, "_dino_fn_compiled", None) is not None
            or getattr(self, "_lm_compiled", None) is not None
        ):
            mark_step = getattr(torch.compiler, "cudagraph_mark_step_begin", None)
            if callable(mark_step):
                mark_step()

        # Upload uint8 RGB once via pre-staged pinned tensor, CUDA-pinned SharedMemory array
        # (zero CPU copy on GPU worker!), or reusable pinned staging buffer.
        dev = self._torch_device()
        if self.device == "cuda":
            if pinned_rgb_tensor is not None:
                x_u8 = pinned_rgb_tensor.to(device=dev, non_blocking=True)
            else:
                rgb_contig = np.ascontiguousarray(rgb_batch_u8)
                t_in = torch.from_numpy(rgb_contig)
                if t_in.is_pinned():
                    x_u8 = t_in.to(device=dev, non_blocking=True)
                else:
                    need_bytes = int(rgb_contig.nbytes)
                    pinned = getattr(self, "_pinned_rgb_buf", None)
                    if pinned is None or int(pinned.numel()) < need_bytes:
                        pinned = torch.empty(need_bytes, dtype=torch.uint8, pin_memory=True)
                        self._pinned_rgb_buf = pinned
                    staged = pinned[:need_bytes].view(b, h, w, 3)
                    staged.copy_(t_in)
                    x_u8 = staged.to(device=dev, non_blocking=True)
        else:
            x_u8 = torch.from_numpy(np.ascontiguousarray(rgb_batch_u8))

        if cuda_sync:
            torch.cuda.synchronize(dev)
        t_vae_0 = time.perf_counter() if do_timing else 0.0

        # Single-read Triton kernel converts uint8 NHWC -> (x_vae BF16 CL, x_dino BF16 NCHW).
        x_vae, x_dino = preprocess_u8_to_vae_dino(
            x_u8,
            encode_dino=encode_dino,
            vae_channels_last=self.vae_channels_last,
            dino_mean=getattr(self, "_dino_mean", None),
            dino_std=getattr(self, "_dino_std", None),
        )
        del x_u8

        # 1) FLUX.2 VAE encoder + quant_conv mean + 128-ch vae.bn normalization
        target_bs = self.effective_batch_size(1024 if max(h, w) > 768 else 512)
        vae_fast_compiled = getattr(self, "_vae_fast_compiled", None)
        vae_fast_eager = getattr(self, "_vae_fast_eager", None)
        if vae_fast_eager is not None:
            using_compiled = (
                vae_fast_compiled is not None and b == target_bs and stage_pause_fn is None
            )
            active_vae_fast = vae_fast_compiled if using_compiled else vae_fast_eager
            norm_lat_fast: torch.Tensor | None = None
            if using_compiled:
                try:
                    norm_lat_fast = active_vae_fast(x_vae)
                except Exception as exc:
                    if _is_cuda_oom(exc):
                        raise
                    logger.warning(
                        "Compiled FastFlux2EncoderModule failed at runtime (%s: %s); "
                        "falling back to eager FastFlux2EncoderModule.",
                        type(exc).__name__,
                        exc,
                    )
                    self._vae_fast_compiled = None
                    self.vae_compiled = False
                    using_compiled = False
                    if self.device == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
            if norm_lat_fast is None:
                try:
                    if stage_pause_fn is not None and hasattr(vae_fast_eager, "forward_paced"):
                        norm_lat_fast = vae_fast_eager.forward_paced(x_vae, stage_pause_fn)
                    else:
                        norm_lat_fast = vae_fast_eager(x_vae)
                        if stage_pause_fn is not None:
                            stage_pause_fn(20.1)
                except Exception as exc:
                    if _is_cuda_oom(exc):
                        raise
                    logger.warning(
                        "FastFlux2EncoderModule failed at runtime (%s: %s); "
                        "permanently falling back to standard VAE encoder.",
                        type(exc).__name__,
                        exc,
                    )
                    self._vae_fast_compiled = None
                    self._vae_fast_eager = None
                    self.vae_fast_path = False
                    self.vae_fp8_active = False
                    self.vae_compiled = False
                    self.vae.encoder = self._vae_encoder_eager
                    using_compiled = False
                    if self.device == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raw_lat = self.vae.encode(x_vae).latent_dist.mean
                    patched = F.pixel_unshuffle(raw_lat.float().contiguous(), 2)
                    normed_128 = (patched - self._bn_mean) / self._bn_std
                    norm_lat_fast = F.pixel_shuffle(normed_128, 2)
                    del raw_lat, patched, normed_128
                    if stage_pause_fn is not None:
                        stage_pause_fn(20.1)
            norm_lat = norm_lat_fast
            del x_vae
        else:
            using_compiled = (
                self._vae_encoder_compiled is not None and b == target_bs and stage_pause_fn is None
            )
            if using_compiled:
                self.vae.encoder = self._vae_encoder_compiled
            else:
                self.vae.encoder = self._vae_encoder_eager
            try:
                raw_lat = self.vae.encode(x_vae).latent_dist.mean
            except Exception as exc:
                if not using_compiled or _is_cuda_oom(exc):
                    raise
                logger.warning(
                    "Compiled VAE encoder failed at runtime (%s: %s); "
                    "permanently falling back to eager mode.",
                    type(exc).__name__,
                    exc,
                )
                self._vae_encoder_compiled = None
                self.vae_compiled = False
                self.vae.encoder = self._vae_encoder_eager
                using_compiled = False
                if self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raw_lat = self.vae.encode(x_vae).latent_dist.mean
            patched = F.pixel_unshuffle(raw_lat.float().contiguous(), 2)
            normed_128 = (patched - self._bn_mean) / self._bn_std
            norm_lat = F.pixel_shuffle(normed_128, 2)
            del x_vae, raw_lat, patched, normed_128
            if stage_pause_fn is not None:
                stage_pause_fn(20.1)

        # Overlap CPU prompt tokenization with GPU VAE kernels during steady state (not timing).
        non_empty_idxs = [i for i, p in enumerate(prompts) if p]
        pre_toks: dict[str, torch.Tensor] | None = None
        lm_compiled_pre = getattr(self, "_lm_compiled", None)
        pre_using_qwen_compiled = (
            lm_compiled_pre is not None
            and b == target_bs
            and len(non_empty_idxs) == b
            and stage_pause_fn is None
        )
        if non_empty_idxs:
            if (
                pretokenized is not None
                and len(non_empty_idxs) == b
                and int(pretokenized["input_ids"].shape[0]) == b
                and (
                    (not pre_using_qwen_compiled)
                    or int(pretokenized["input_ids"].shape[1]) >= max_text_len
                )
            ):
                if int(pretokenized["input_ids"].shape[1]) > max_text_len:
                    pre_toks = {
                        k: v[:, :max_text_len]
                        for k, v in pretokenized.items()
                        if isinstance(v, torch.Tensor)
                    }
                else:
                    pre_toks = pretokenized
            elif not do_timing:
                pre_toks = self.tokenizer(
                    [prompts[i] for i in non_empty_idxs],
                    max_length=max_text_len,
                    padding="max_length" if pre_using_qwen_compiled else True,
                    truncation=True,
                    add_special_tokens=True,
                    return_tensors="pt",
                )

        if do_timing:
            if cuda_sync:
                torch.cuda.synchronize(dev)
            vae_ms = (time.perf_counter() - t_vae_0) * 1000.0

        # 2) Optional DINOv3-Small (BF16) + GPU BF16 PCA -> NHWC [B, H/16, W/16, 64]
        dino_proj: torch.Tensor | None = None
        if encode_dino:
            assert x_dino is not None
            t_dino_0 = time.perf_counter() if do_timing else 0.0
            dino_compiled_fn = getattr(self, "_dino_fn_compiled", None)
            dino_pca_compiled = getattr(self, "_dino_pca_compiled", None)
            dino_compiled_orig = getattr(self, "_dino_fn_compiled_orig", None)
            dino_eager_fn = getattr(self, "_dino_fn_eager", None)
            if dino_eager_fn is None:
                dino_eager_fn = (
                    self.dino_model.forward_features
                    if self.dino_backend == "timm"
                    else (lambda x: self.dino_model(pixel_values=x).last_hidden_state)
                )
            using_dino_compiled = (
                dino_compiled_fn is not None and b == target_bs and stage_pause_fn is None
            )
            use_fused_pca = (
                using_dino_compiled
                and dino_pca_compiled is not None
                and dino_compiled_fn is dino_compiled_orig
            )
            if use_fused_pca:
                try:
                    dino_proj = dino_pca_compiled(x_dino)
                except Exception as exc:
                    if _is_cuda_oom(exc):
                        raise
                    logger.warning(
                        "Compiled fused DINOv3+PCA failed at runtime (%s: %s); "
                        "permanently falling back to eager mode.",
                        type(exc).__name__,
                        exc,
                    )
                    self._dino_fn_compiled = None
                    self._dino_pca_compiled = None
                    self.dino_compiled = False
                    using_dino_compiled = False
                    if self.device == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    feats = dino_eager_fn(x_dino)
                    if self.dino_backend == "timm":
                        patch_toks = feats[
                            :, self.dino_num_prefix : self.dino_num_prefix + n_patches
                        ]
                    else:
                        patch_toks = feats[:, -n_patches:]
                    patch_toks = patch_toks.reshape(b, h16, w16, -1)
                    dino_proj = torch.matmul(
                        patch_toks - self._pca_mean_bf16, self._pca_comp_t_bf16
                    )
                    del feats, patch_toks
                del x_dino
            else:
                active_dino_fn = dino_compiled_fn if using_dino_compiled else dino_eager_fn
                try:
                    feats = active_dino_fn(x_dino)
                except Exception as exc:
                    if not using_dino_compiled or _is_cuda_oom(exc):
                        raise
                    logger.warning(
                        "Compiled DINOv3 encoder failed at runtime (%s: %s); "
                        "permanently falling back to eager mode.",
                        type(exc).__name__,
                        exc,
                    )
                    self._dino_fn_compiled = None
                    self._dino_pca_compiled = None
                    self.dino_compiled = False
                    using_dino_compiled = False
                    if self.device == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    feats = dino_eager_fn(x_dino)

                if self.dino_backend == "timm":
                    patch_toks = feats[:, self.dino_num_prefix : self.dino_num_prefix + n_patches]
                else:
                    patch_toks = feats[:, -n_patches:]
                patch_toks = patch_toks.reshape(b, h16, w16, -1)
                dino_proj = torch.matmul(patch_toks - self._pca_mean_bf16, self._pca_comp_t_bf16)
                del x_dino, feats, patch_toks

            if stage_pause_fn is not None:
                stage_pause_fn(2.0)

            if do_timing:
                if cuda_sync:
                    torch.cuda.synchronize(dev)
                dino_ms = (time.perf_counter() - t_dino_0) * 1000.0
        else:
            del x_dino

        # 3) Qwen3.5-0.8B (padding_side="right", boolean mask extraction, no lm_head)
        hidden_qwen: torch.Tensor | None = None
        attn_mask_gpu: torch.Tensor | None = None
        attn_mask_cpu: np.ndarray | None = None
        t_qwen_0 = time.perf_counter() if do_timing else 0.0
        if non_empty_idxs:
            lm_compiled = getattr(self, "_lm_compiled", None)
            lm_eager = getattr(self, "_lm_eager", None)
            if lm_eager is None:
                lm_eager = self.lm
            if pre_toks is not None:
                toks = pre_toks
                using_qwen_compiled = pre_using_qwen_compiled
            else:
                sub_prompts = [prompts[i] for i in non_empty_idxs]
                using_qwen_compiled = (
                    lm_compiled is not None
                    and b == target_bs
                    and len(non_empty_idxs) == b
                    and stage_pause_fn is None
                )
                toks = self.tokenizer(
                    sub_prompts,
                    max_length=max_text_len,
                    padding="max_length" if using_qwen_compiled else True,
                    truncation=True,
                    add_special_tokens=True,
                    return_tensors="pt",
                )
            attn_mask_t = toks["attention_mask"]
            attn_mask_cpu = attn_mask_t.detach().cpu().numpy()
            if int(attn_mask_t.shape[1]) > 0:
                zero_rows = attn_mask_cpu.sum(axis=1) == 0
                ids_cpu = toks["input_ids"].detach().cpu()
                mask_cpu = attn_mask_t.detach().cpu()
                if self.device == "cuda" and torch.cuda.is_available():
                    pin_ids = self._get_pinned_d2h(
                        "h2d_ids", tuple(int(d) for d in ids_cpu.shape), ids_cpu.dtype
                    )
                    pin_ids.copy_(ids_cpu)
                    input_ids = pin_ids.to(dev, non_blocking=True)
                    pin_mask = self._get_pinned_d2h(
                        "h2d_mask", tuple(int(d) for d in mask_cpu.shape), mask_cpu.dtype
                    )
                    pin_mask.copy_(mask_cpu)
                    attn_mask_gpu = pin_mask.to(dev, non_blocking=True)
                    if bool(zero_rows.any()):
                        pin_lm_mask = self._get_pinned_d2h(
                            "h2d_lm_mask", tuple(int(d) for d in mask_cpu.shape), mask_cpu.dtype
                        )
                        pin_lm_mask.copy_(mask_cpu)
                        pin_lm_mask[torch.from_numpy(zero_rows), 0] = 1
                        attn_mask_lm_gpu: torch.Tensor | None = pin_lm_mask.to(
                            dev, non_blocking=True
                        )
                    else:
                        attn_mask_lm_gpu = None
                else:
                    if bool(zero_rows.any()):
                        lm_mask_cpu = mask_cpu.clone()
                        lm_mask_cpu[torch.from_numpy(zero_rows), 0] = 1
                        attn_mask_lm_gpu = lm_mask_cpu.to(dev, non_blocking=True)
                    else:
                        attn_mask_lm_gpu = None
                    input_ids = ids_cpu.to(dev, non_blocking=True)
                    attn_mask_gpu = mask_cpu.to(dev, non_blocking=True)
                lm_mask_arg = attn_mask_lm_gpu if attn_mask_lm_gpu is not None else attn_mask_gpu
                active_lm = lm_compiled if using_qwen_compiled else lm_eager
                lm_trimmed = bool(getattr(self, "_lm_trimmed_penultimate", False))
                want_hidden_states = not lm_trimmed
                lm_hooks: list[Any] = []
                if stage_pause_fn is not None and not using_qwen_compiled:
                    lm_layers = getattr(lm_eager, "layers", None)
                    if isinstance(lm_layers, torch.nn.ModuleList) and len(lm_layers) >= 4:
                        n_ly = len(lm_layers)
                        hook_idxs = sorted(
                            {max(0, min(n_ly - 1, (n_ly * k) // 4 - 1)) for k in (1, 2, 3, 4)}
                        )
                        w_per_hook = 6.0 / max(1, len(hook_idxs))

                        def _lm_pause_hook(
                            _mod: Any,
                            _inp: Any,
                            _out: Any,
                            _fn: Callable[[float], None] = stage_pause_fn,
                            _w: float = w_per_hook,
                        ) -> None:
                            _fn(_w)

                        for h_idx in hook_idxs:
                            lm_hooks.append(lm_layers[h_idx].register_forward_hook(_lm_pause_hook))
                try:
                    out = active_lm(
                        input_ids=input_ids,
                        attention_mask=lm_mask_arg,
                        output_hidden_states=want_hidden_states,
                        use_cache=False,
                    )
                except Exception as exc:
                    if not using_qwen_compiled or _is_cuda_oom(exc):
                        raise
                    logger.warning(
                        "Compiled Qwen3.5 encoder failed at runtime (%s: %s); "
                        "permanently falling back to eager mode.",
                        type(exc).__name__,
                        exc,
                    )
                    self._lm_compiled = None
                    self.qwen_compiled = False
                    using_qwen_compiled = False
                    if self.device == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    out = lm_eager(
                        input_ids=input_ids,
                        attention_mask=lm_mask_arg,
                        output_hidden_states=want_hidden_states,
                        use_cache=False,
                    )
                finally:
                    for hk in lm_hooks:
                        hk.remove()
                if stage_pause_fn is not None and not lm_hooks:
                    stage_pause_fn(6.0)
                hidden_qwen = (
                    out.last_hidden_state if lm_trimmed else out.hidden_states[self.hidden_idx]
                )
                del input_ids, attn_mask_lm_gpu, lm_mask_arg, out

        if do_timing:
            if cuda_sync:
                torch.cuda.synchronize(dev)
            qwen_ms = (time.perf_counter() - t_qwen_0) * 1000.0

        timing_meta = {
            "do_timing": do_timing,
            "logged_cnt": logged_cnt,
            "batch_counter": batch_counter,
            "b": b,
            "h": h,
            "w": w,
            "vae_ms": vae_ms,
            "dino_ms": dino_ms,
            "qwen_ms": qwen_ms,
            "using_compiled": using_compiled,
            "using_dino_compiled": using_dino_compiled,
            "using_qwen_compiled": using_qwen_compiled,
        }
        return (
            norm_lat,
            dino_proj,
            hidden_qwen,
            attn_mask_gpu,
            attn_mask_cpu,
            non_empty_idxs,
            timing_meta,
        )

    def _finish_timing_and_vram_check(self, timing_meta: dict[str, Any], quant_ms: float) -> None:
        if timing_meta["do_timing"]:
            vae_ms = float(timing_meta["vae_ms"])
            dino_ms = float(timing_meta["dino_ms"])
            qwen_ms = float(timing_meta["qwen_ms"])
            total_ms = vae_ms + dino_ms + qwen_ms + quant_ms
            b = int(timing_meta["b"])
            h = int(timing_meta["h"])
            w = int(timing_meta["w"])
            batch_counter = int(timing_meta["batch_counter"])
            self._timing_batches_logged = int(timing_meta["logged_cnt"]) + 1
            self.last_batch_timing_ms = {
                "batch_num": batch_counter,
                "batch_size": b,
                "height": h,
                "width": w,
                "vae_ms": vae_ms,
                "dino_ms": dino_ms,
                "qwen_ms": qwen_ms,
                "quant_ms": quant_ms,
                "total_ms": total_ms,
            }
            logger.info(
                "Encoder batch #%d timing (bs=%d, %dx%d, vae_compiled=%s, "
                "dino_compiled=%s, qwen_compiled=%s): vae_ms=%.1f dino_ms=%.1f "
                "qwen_ms=%.1f quant_ms=%.1f total_ms=%.1f (%.1f img/s)",
                batch_counter,
                b,
                h,
                w,
                timing_meta["using_compiled"],
                timing_meta["using_dino_compiled"],
                timing_meta["using_qwen_compiled"],
                vae_ms,
                dino_ms,
                qwen_ms,
                quant_ms,
                total_ms,
                b / max(1e-6, total_ms / 1000.0),
            )
        peak = self.peak_vram_gb()
        if peak > self.vram_ceiling_gb:
            logger.warning(
                "UnifiedFP8Encoder peak VRAM %.2f GB exceeded hard ceiling %.2f GB!",
                peak,
                self.vram_ceiling_gb,
            )

    def _encode_microbatch_once(
        self,
        rgb_batch_u8: np.ndarray,
        prompts: list[str],
        max_text_len: int,
        encode_dino: bool,
        return_debug: bool,
        pinned_rgb_tensor: torch.Tensor | None = None,
        pretokenized: dict[str, torch.Tensor] | None = None,
        stage_pause_fn: Callable[[float], None] | None = None,
    ) -> list[EncodedBatchItem]:
        """Run one simultaneous forward pass through VAE encoder, optional DINOv3, and Qwen3.5."""
        b = int(rgb_batch_u8.shape[0])
        quant_ms = 0.0

        with torch.inference_mode():
            (
                norm_lat,
                dino_proj,
                hidden_qwen,
                attn_mask_gpu,
                attn_mask_cpu,
                non_empty_idxs,
                timing_meta,
            ) = self._forward_all_encoders(
                rgb_batch_u8=rgb_batch_u8,
                prompts=prompts,
                max_text_len=max_text_len,
                encode_dino=encode_dino,
                pinned_rgb_tensor=pinned_rgb_tensor,
                pretokenized=pretokenized,
                stage_pause_fn=stage_pause_fn,
            )

            # 4) Vectorized batched FP8 quantization with single-sync pinned async D2H on CUDA
            do_timing = bool(timing_meta["do_timing"])
            t_quant_0 = time.perf_counter() if do_timing else 0.0

            if self.device == "cuda" and not return_debug and norm_lat.is_cuda:
                dma_started = False
                dma_synced = False
                pin_dino: torch.Tensor | None = None
                pin_dino_s: torch.Tensor | None = None
                dino_shape: tuple[int, ...] = ()
                pin_txt: torch.Tensor | None = None
                pin_txt_s: torch.Tensor | None = None
                txt_d = self.d_txt_expected
                try:
                    q_lat_g, s_lat_g = self._gpu_quantize_fp8_batch(norm_lat, check_finite=False)
                    lat_shape = tuple(int(d) for d in norm_lat.shape[1:])
                    pin_lat = self._get_pinned_d2h("lat_u8", tuple(q_lat_g.shape), torch.uint8)
                    pin_lat_s = self._get_pinned_d2h("lat_s", (b,), torch.float32)
                    dma_started = True
                    pin_lat.copy_(q_lat_g, non_blocking=True)
                    pin_lat_s.copy_(s_lat_g, non_blocking=True)

                    if dino_proj is not None:
                        q_dino_g, s_dino_g = self._gpu_quantize_fp8_batch(
                            dino_proj, check_finite=False
                        )
                        dino_shape = tuple(int(d) for d in dino_proj.shape[1:])
                        pin_dino = self._get_pinned_d2h(
                            "dino_u8", tuple(q_dino_g.shape), torch.uint8
                        )
                        pin_dino_s = self._get_pinned_d2h("dino_s", (b,), torch.float32)
                        pin_dino.copy_(q_dino_g, non_blocking=True)
                        pin_dino_s.copy_(s_dino_g, non_blocking=True)

                    if hidden_qwen is not None and attn_mask_gpu is not None:
                        q_txt_g, s_txt_g = self._gpu_quantize_fp8_masked_batch(
                            hidden_qwen, attn_mask_gpu, check_finite=False
                        )
                        txt_b = int(q_txt_g.shape[0])
                        txt_d = int(q_txt_g.shape[2])
                        pin_txt = self._get_pinned_d2h("txt_u8", tuple(q_txt_g.shape), torch.uint8)
                        pin_txt_s = self._get_pinned_d2h("txt_s", (txt_b,), torch.float32)
                        pin_txt.copy_(q_txt_g, non_blocking=True)
                        pin_txt_s.copy_(s_txt_g, non_blocking=True)

                    del norm_lat, dino_proj, hidden_qwen, attn_mask_gpu
                    torch.cuda.current_stream(self._torch_device()).synchronize()
                    dma_synced = True
                finally:
                    if dma_started and not dma_synced:
                        torch.cuda.current_stream(self._torch_device()).synchronize()

                lat_arr = pin_lat.numpy()
                lat_scales = pin_lat_s.tolist()
                for i, s in enumerate(lat_scales):
                    if not math.isfinite(float(s)):
                        raise ValueError(
                            f"Non-finite (NaN/Inf) VAE latent scale at batch index {i}."
                        )
                lat_payloads = [
                    FP8TensorPayload(
                        raw_bytes=lat_arr[i].tobytes(),
                        shape=lat_shape,
                        scale=float(lat_scales[i]),
                    )
                    for i in range(b)
                ]
                dino_payloads: list[FP8TensorPayload] | None = None
                if pin_dino is not None and pin_dino_s is not None:
                    dino_arr = pin_dino.numpy()
                    dino_scales = pin_dino_s.tolist()
                    for i, s in enumerate(dino_scales):
                        if not math.isfinite(float(s)):
                            raise ValueError(
                                f"Non-finite (NaN/Inf) DINO PCA scale at batch index {i}."
                            )
                    dino_payloads = [
                        FP8TensorPayload(
                            raw_bytes=dino_arr[i].tobytes(),
                            shape=dino_shape,
                            scale=float(dino_scales[i]),
                        )
                        for i in range(b)
                    ]

                txt_payload_by_idx: dict[int, tuple[FP8TensorPayload, int]] = {}
                if pin_txt is not None and pin_txt_s is not None and attn_mask_cpu is not None:
                    txt_arr = pin_txt.numpy()
                    txt_scales = pin_txt_s.tolist()
                    mask_np = np.asarray(attn_mask_cpu, dtype=bool)
                    for idx_pos, orig_i in enumerate(non_empty_idxs):
                        m_i = mask_np[idx_pos]
                        l_real = int(m_i.sum())
                        if l_real == 0:
                            txt_payload_by_idx[orig_i] = (
                                FP8TensorPayload(raw_bytes=b"", shape=(0, txt_d), scale=1.0),
                                0,
                            )
                        else:
                            scale_txt = float(txt_scales[idx_pos])
                            if not math.isfinite(scale_txt):
                                raise ValueError(
                                    f"Non-finite (NaN/Inf) text embedding scale at index {orig_i}."
                                )
                            if bool(m_i[:l_real].all()):
                                real_u8 = txt_arr[idx_pos, :l_real]
                            else:
                                real_u8 = np.ascontiguousarray(txt_arr[idx_pos][m_i])
                            txt_payload_by_idx[orig_i] = (
                                FP8TensorPayload(
                                    raw_bytes=real_u8.tobytes(),
                                    shape=(l_real, txt_d),
                                    scale=scale_txt,
                                ),
                                l_real,
                            )

                empty_txt_payload = FP8TensorPayload(
                    raw_bytes=b"", shape=(0, self.d_txt_expected), scale=1.0
                )
                items = [
                    EncodedBatchItem(
                        latent=lat_payloads[i],
                        dino_pca=dino_payloads[i] if dino_payloads is not None else None,
                        text_emb=(
                            txt_payload_by_idx[i][0]
                            if i in txt_payload_by_idx
                            else empty_txt_payload
                        ),
                        caption_len=txt_payload_by_idx[i][1] if i in txt_payload_by_idx else 0,
                    )
                    for i in range(b)
                ]
            else:
                lat_payloads = quantize_fp8_e4m3fn_batch(norm_lat)
                dino_payloads = (
                    quantize_fp8_e4m3fn_batch(dino_proj) if dino_proj is not None else None
                )
                txt_payload_by_idx = {}
                if hidden_qwen is not None and attn_mask_gpu is not None:
                    sub_payloads, sub_lens = quantize_fp8_e4m3fn_masked_batch(
                        hidden_qwen,
                        attn_mask_gpu,
                        attention_mask_cpu=attn_mask_cpu,
                    )
                    for idx_pos, orig_i in enumerate(non_empty_idxs):
                        txt_payload_by_idx[orig_i] = (sub_payloads[idx_pos], sub_lens[idx_pos])

                dbg_lat_cpu = norm_lat.detach().float().cpu() if return_debug else None
                dbg_dino_cpu = (
                    dino_proj.detach().float().cpu()
                    if (return_debug and dino_proj is not None)
                    else None
                )
                dbg_txt_by_idx: dict[int, torch.Tensor] = {}
                if return_debug and hidden_qwen is not None and attn_mask_gpu is not None:
                    extracted_dbg = extract_masked_hidden_states(hidden_qwen, attn_mask_gpu)
                    for idx_pos, orig_i in enumerate(non_empty_idxs):
                        dbg_txt_by_idx[orig_i] = extracted_dbg[idx_pos].detach().float().cpu()

                del norm_lat, dino_proj, hidden_qwen, attn_mask_gpu

                empty_txt_payload = FP8TensorPayload(
                    raw_bytes=b"", shape=(0, self.d_txt_expected), scale=1.0
                )
                empty_dbg_t = (
                    torch.zeros((0, self.d_txt_expected), dtype=torch.float32)
                    if return_debug
                    else None
                )
                items = []
                for i in range(b):
                    txt_entry = txt_payload_by_idx.get(i)
                    if txt_entry is not None:
                        txt_fp8, l_real = txt_entry
                        dbg_txt = dbg_txt_by_idx.get(i) if return_debug else None
                    else:
                        txt_fp8 = empty_txt_payload
                        l_real = 0
                        dbg_txt = empty_dbg_t

                    items.append(
                        EncodedBatchItem(
                            latent=lat_payloads[i],
                            dino_pca=dino_payloads[i] if dino_payloads is not None else None,
                            text_emb=txt_fp8,
                            caption_len=l_real,
                            debug_latent_f32=dbg_lat_cpu[i] if dbg_lat_cpu is not None else None,
                            debug_dino_f32=dbg_dino_cpu[i] if dbg_dino_cpu is not None else None,
                            debug_text_f32=dbg_txt,
                        )
                    )

            if do_timing:
                quant_ms = (time.perf_counter() - t_quant_0) * 1000.0

        self._finish_timing_and_vram_check(timing_meta, quant_ms)
        return items

    def encode_batch_into_shm(
        self,
        rgb_batch_u8: np.ndarray,
        prompts: list[str],
        resolution_tier: int,
        max_text_len: int,
        out_slot_mv: memoryview,
        encode_dino: bool | None = None,
        out_slot_pinned: bool = False,
        pretokenized: dict[str, torch.Tensor] | None = None,
    ) -> tuple[bool, list[tuple[Any, ...]]] | None:
        """Fast zero-copy GPU->SharedMemory DMA path for `gpu_worker.py` (`return_debug=False`).

        Transfers quantized `latent`, `dino_pca`, and `text_emb` uint8 tensors directly from GPU
        into the `cudaHostRegister`-pinned `out_slot_mv` with a single `cudaStreamSynchronize()`,
        eliminating Python `.tobytes()` and `_pack_items_to_shm` CPU copies on the GPU worker.
        Returns `None` if the slot is too small or on CUDA OOM (falls back to `encode_batch`).
        """
        if self.device != "cuda" or not out_slot_pinned:
            return None
        b = int(rgb_batch_u8.shape[0])
        if b == 0:
            return True, []
        if len(prompts) != b:
            raise ValueError(f"Batch mismatch: {b} images vs {len(prompts)} prompts")
        if encode_dino is None:
            encode_dino = True if resolution_tier == 512 else self.save_dino_1024

        dev = self._torch_device()
        try:
            with torch.inference_mode():
                (
                    norm_lat,
                    dino_proj,
                    hidden_qwen,
                    attn_mask_gpu,
                    attn_mask_cpu,
                    non_empty_idxs,
                    timing_meta,
                ) = self._forward_all_encoders(
                    rgb_batch_u8=rgb_batch_u8,
                    prompts=prompts,
                    max_text_len=max_text_len,
                    encode_dino=encode_dino,
                    pretokenized=pretokenized,
                )
                do_timing = bool(timing_meta["do_timing"])
                quant_ms = 0.0
                t_quant_0 = time.perf_counter() if do_timing else 0.0

                q_lat_g, s_lat_g = self._gpu_quantize_fp8_batch(norm_lat, check_finite=False)
                lat_shape = tuple(int(d) for d in norm_lat.shape[1:])
                lat_nbytes = int(q_lat_g.numel())

                q_dino_g: torch.Tensor | None = None
                s_dino_g: torch.Tensor | None = None
                dino_shape: tuple[int, ...] = ()
                dino_nbytes = 0
                if dino_proj is not None:
                    q_dino_g, s_dino_g = self._gpu_quantize_fp8_batch(dino_proj, check_finite=False)
                    dino_shape = tuple(int(d) for d in dino_proj.shape[1:])
                    dino_nbytes = int(q_dino_g.numel())

                q_txt_g: torch.Tensor | None = None
                s_txt_g: torch.Tensor | None = None
                txt_nbytes = 0
                txt_d = self.d_txt_expected
                txt_l = 0
                if hidden_qwen is not None and attn_mask_gpu is not None:
                    q_txt_g, s_txt_g = self._gpu_quantize_fp8_masked_batch(
                        hidden_qwen, attn_mask_gpu, check_finite=False
                    )
                    txt_nbytes = int(q_txt_g.numel())
                    txt_l = int(q_txt_g.shape[1])
                    txt_d = int(q_txt_g.shape[2])

                total_dma = lat_nbytes + dino_nbytes + txt_nbytes
                if total_dma > len(out_slot_mv):
                    del norm_lat, dino_proj, hidden_qwen, attn_mask_gpu
                    if torch.cuda.is_available():
                        torch.cuda.current_stream(dev).synchronize()
                    return None

                # Direct async DMA from GPU into pinned SharedMemory output slot
                off = 0
                lat_base = off
                lat_view: memoryview | None = None
                dino_view: memoryview | None = None
                txt_view: memoryview | None = None
                lat_t: torch.Tensor | None = None
                dino_t: torch.Tensor | None = None
                txt_t: torch.Tensor | None = None
                txt_np_ref: np.ndarray | None = None
                dma_started = False
                dma_synced = False
                try:
                    lat_view = out_slot_mv[off : off + lat_nbytes]
                    lat_t = torch.from_numpy(
                        np.ndarray(shape=tuple(q_lat_g.shape), dtype=np.uint8, buffer=lat_view)
                    )
                    dma_started = True
                    lat_t.copy_(q_lat_g, non_blocking=True)
                    pin_lat_s = self._get_pinned_d2h("lat_s", (b,), torch.float32)
                    pin_lat_s.copy_(s_lat_g, non_blocking=True)
                    off += lat_nbytes

                    dino_base = off
                    pin_dino_s: torch.Tensor | None = None
                    if q_dino_g is not None and s_dino_g is not None:
                        dino_view = out_slot_mv[off : off + dino_nbytes]
                        dino_t = torch.from_numpy(
                            np.ndarray(
                                shape=tuple(q_dino_g.shape), dtype=np.uint8, buffer=dino_view
                            )
                        )
                        dino_t.copy_(q_dino_g, non_blocking=True)
                        pin_dino_s = self._get_pinned_d2h("dino_s", (b,), torch.float32)
                        pin_dino_s.copy_(s_dino_g, non_blocking=True)
                        off += dino_nbytes

                    txt_base = off
                    pin_txt_s: torch.Tensor | None = None
                    if q_txt_g is not None and s_txt_g is not None:
                        txt_view = out_slot_mv[off : off + txt_nbytes]
                        txt_t = torch.from_numpy(
                            np.ndarray(shape=tuple(q_txt_g.shape), dtype=np.uint8, buffer=txt_view)
                        )
                        txt_t.copy_(q_txt_g, non_blocking=True)
                        pin_txt_s = self._get_pinned_d2h(
                            "txt_s", (int(q_txt_g.shape[0]),), torch.float32
                        )
                        pin_txt_s.copy_(s_txt_g, non_blocking=True)
                        off += txt_nbytes

                    del norm_lat, dino_proj, hidden_qwen, attn_mask_gpu
                    torch.cuda.current_stream(dev).synchronize()
                    dma_synced = True

                    lat_scales = pin_lat_s.tolist()
                    dino_scales = pin_dino_s.tolist() if pin_dino_s is not None else None
                    txt_scales = pin_txt_s.tolist() if pin_txt_s is not None else None
                    for i, s in enumerate(lat_scales):
                        if not math.isfinite(float(s)):
                            raise ValueError(
                                f"Non-finite (NaN/Inf) VAE latent scale at batch index {i}."
                            )
                    if dino_scales is not None:
                        for i, s in enumerate(dino_scales):
                            if not math.isfinite(float(s)):
                                raise ValueError(
                                    f"Non-finite (NaN/Inf) DINO PCA scale at batch index {i}."
                                )

                    lat_stride = lat_nbytes // b
                    dino_stride = (dino_nbytes // b) if dino_nbytes else 0
                    txt_row_stride = txt_l * txt_d

                    txt_pos_by_orig = {
                        orig_i: idx_pos for idx_pos, orig_i in enumerate(non_empty_idxs)
                    }
                    mask_np = (
                        np.asarray(attn_mask_cpu, dtype=bool) if attn_mask_cpu is not None else None
                    )
                    txt_np_ref = (
                        np.ndarray(
                            shape=(len(non_empty_idxs), txt_l, txt_d),
                            dtype=np.uint8,
                            buffer=txt_view,
                        )
                        if txt_view is not None
                        else None
                    )

                    metas: list[tuple[Any, ...]] = []
                    for i in range(b):
                        lat_ref = (lat_base + i * lat_stride, lat_stride)
                        dino_meta: tuple[Any, ...] | None = None
                        if dino_scales is not None:
                            dino_meta = (
                                (dino_base + i * dino_stride, dino_stride),
                                dino_shape,
                                float(dino_scales[i]),
                            )

                        idx_pos = txt_pos_by_orig.get(i)
                        if (
                            idx_pos is not None
                            and mask_np is not None
                            and txt_scales is not None
                            and txt_np_ref is not None
                        ):
                            m_i = mask_np[idx_pos]
                            l_real = int(m_i.sum())
                            if l_real == 0:
                                txt_ref: Any = (0, 0)
                                txt_shape = (0, txt_d)
                                txt_scale = 1.0
                            else:
                                txt_scale = float(txt_scales[idx_pos])
                                if not math.isfinite(txt_scale):
                                    raise ValueError(
                                        f"Non-finite (NaN/Inf) text embedding scale at index {i}."
                                    )
                                if bool(m_i[:l_real].all()):
                                    # Zero-copy right-padded prefix directly inside pinned SHM!
                                    txt_ref = (txt_base + idx_pos * txt_row_stride, l_real * txt_d)
                                    txt_shape = (l_real, txt_d)
                                else:
                                    # Rare non-prefix boolean mask: compact in-place in sample slot
                                    compacted = np.ascontiguousarray(
                                        txt_np_ref[idx_pos][m_i]
                                    ).tobytes()
                                    c_off = txt_base + idx_pos * txt_row_stride
                                    out_slot_mv[c_off : c_off + len(compacted)] = compacted
                                    txt_ref = (c_off, len(compacted))
                                    txt_shape = (l_real, txt_d)
                        else:
                            txt_ref = (0, 0)
                            txt_shape = (0, self.d_txt_expected)
                            txt_scale = 1.0
                            l_real = 0

                        metas.append(
                            (
                                lat_ref,
                                lat_shape,
                                float(lat_scales[i]),
                                dino_meta,
                                txt_ref,
                                txt_shape,
                                txt_scale,
                                l_real,
                                None,
                            )
                        )
                finally:
                    if dma_started and not dma_synced:
                        torch.cuda.current_stream(dev).synchronize()
                    txt_np_ref = None
                    lat_t = None
                    dino_t = None
                    txt_t = None
                    if txt_view is not None:
                        txt_view.release()
                    if dino_view is not None:
                        dino_view.release()
                    if lat_view is not None:
                        lat_view.release()

                if do_timing:
                    quant_ms = (time.perf_counter() - t_quant_0) * 1000.0

            self._finish_timing_and_vram_check(timing_meta, quant_ms)
            return True, metas
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.current_stream(dev).synchronize()
                    torch.cuda.empty_cache()
                return None
            raise

    def _encode_microbatch_once_xla(
        self,
        rgb_batch_u8: np.ndarray,
        prompts: list[str],
        resolution_tier: int,
        max_text_len: int,
        encode_dino: bool,
        return_debug: bool,
        pretokenized: dict[str, torch.Tensor] | None = None,
    ) -> list[EncodedBatchItem]:
        """Run one strictly-static BF16 XLA step (VAE + DINO/PCA + Qwen), single sync, CPU FP8."""
        target_bs = self.effective_batch_size(resolution_tier)
        padded_rgb, n_real = pad_rgb_batch_static(rgb_batch_u8, target_bs=target_bs)
        _, h, w, _ = padded_rgb.shape
        h16, w16 = h // 16, w // 16
        n_patches = h16 * w16

        cfg_static_len = getattr(getattr(self, "cfg", None), "runtime", None)
        cfg_static_val = (
            getattr(cfg_static_len, "xla_static_text_len", None)
            if cfg_static_len is not None
            else None
        )
        static_text_len = resolve_xla_static_text_len(max_text_len, cfg_static_val)
        text_batch = prepare_static_xla_text_inputs(
            prompts=prompts,
            tokenizer=self.tokenizer,
            target_bs=target_bs,
            max_text_len=max_text_len,
            static_text_len=static_text_len,
            pretokenized=pretokenized,
        )

        torch_dev = self._torch_device()
        batch_counter = int(getattr(self, "_batches_encoded", 0)) + 1
        self._batches_encoded = batch_counter

        t_xla_0 = time.perf_counter()
        with torch.inference_mode(), xla_autocast_context(torch_dev):
            x_u8 = torch.from_numpy(padded_rgb).to(device=torch_dev)
            input_ids = text_batch.input_ids.to(device=torch_dev)
            attn_mask = text_batch.attention_mask_xla.to(device=torch_dev)

            x_vae, x_dino = preprocess_u8_to_vae_dino(
                x_u8,
                encode_dino=encode_dino,
                vae_channels_last=False,
                dino_mean=getattr(self, "_dino_mean", None),
                dino_std=getattr(self, "_dino_std", None),
            )
            del x_u8

            # 1) FLUX.2 VAE encoder (BF16) + FP32 BN normalize -> BF16 D2H output
            self.vae.encoder = self._vae_encoder_eager
            raw_lat = self.vae.encode(x_vae).latent_dist.mean
            patched = F.pixel_unshuffle(raw_lat.float().contiguous(), 2)
            normed_128 = (patched - self._bn_mean) / self._bn_std
            norm_lat = F.pixel_shuffle(normed_128, 2).to(torch.bfloat16)
            del x_vae, raw_lat, patched, normed_128

            # 2) Optional DINOv3-Small (BF16) + TPU BF16 PCA (matches A100 precision, 6x less D2H)
            dino_proj: torch.Tensor | None = None
            if encode_dino:
                assert x_dino is not None
                dino_eager_fn = getattr(self, "_dino_fn_eager", None)
                if dino_eager_fn is None:
                    dino_eager_fn = (
                        self.dino_model.forward_features
                        if self.dino_backend == "timm"
                        else (lambda x: self.dino_model(pixel_values=x).last_hidden_state)
                    )
                feats = dino_eager_fn(x_dino)
                if self.dino_backend == "timm":
                    patch_toks = feats[:, self.dino_num_prefix : self.dino_num_prefix + n_patches]
                else:
                    patch_toks = feats[:, -n_patches:]
                patch_toks = patch_toks.reshape(target_bs, h16, w16, -1).to(torch.bfloat16)
                dino_proj = torch.matmul(
                    patch_toks - self._pca_mean_bf16, self._pca_comp_t_bf16
                ).to(torch.bfloat16)
                del x_dino, feats, patch_toks
            else:
                del x_dino

            # 3) Qwen3.5-0.8B (BF16, strictly static [target_bs, static_text_len], use_cache=False)
            lm_eager = getattr(self, "_lm_eager", None)
            if lm_eager is None:
                lm_eager = self.lm
            lm_layer_types = getattr(getattr(lm_eager, "config", None), "layer_types", None)
            if (
                lm_layer_types is not None
                and "full_attention" in lm_layer_types
                and "linear_attention" in lm_layer_types
            ):
                # Bypass transformers' create_causal_mask / create_recurrent_attention_mask
                # which call bool(torch.all(...)) on XLA tensors (mid-step sync + recompiles).
                lm_attn_mask: Any = build_static_qwen_xla_attention_mask(
                    attn_mask, dtype=torch.bfloat16
                )
            else:
                lm_attn_mask = attn_mask
            lm_trimmed = bool(getattr(self, "_lm_trimmed_penultimate", False))
            out = lm_eager(
                input_ids=input_ids,
                attention_mask=lm_attn_mask,
                output_hidden_states=not lm_trimmed,
                use_cache=False,
            )
            hidden_qwen = (
                out.last_hidden_state if lm_trimmed else out.hidden_states[self.hidden_idx]
            ).to(torch.bfloat16)
            del input_ids, attn_mask, lm_attn_mask, out

            # Single XLA step sync after all 3 models, followed by bulk BF16 D2H transfer
            # (never slice [:n_real] on XLA before .cpu(), or XLA recompiles per tail size!).
            sync_fn = getattr(self, "_xla_sync_fn", xla_sync)
            sync_fn()
            norm_lat_cpu = norm_lat.detach().cpu()
            dino_proj_cpu = dino_proj.detach().cpu() if dino_proj is not None else None
            hidden_qwen_cpu = hidden_qwen.detach().cpu()
            del norm_lat, dino_proj, hidden_qwen

        xla_step_sec = time.perf_counter() - t_xla_0

        # 4) Slice padded tail [:n_real] and quantize to float8_e4m3fn strictly on CPU
        t_quant_0 = time.perf_counter()
        norm_lat_real = norm_lat_cpu[:n_real]
        dino_proj_real = dino_proj_cpu[:n_real] if dino_proj_cpu is not None else None
        hidden_qwen_real = hidden_qwen_cpu[:n_real]

        lat_payloads = quantize_fp8_e4m3fn_batch(norm_lat_real)
        dino_payloads = (
            quantize_fp8_e4m3fn_batch(dino_proj_real) if dino_proj_real is not None else None
        )
        real_mask_t = torch.from_numpy(text_batch.real_attention_mask_np)
        txt_payloads, txt_lens = quantize_fp8_e4m3fn_masked_batch(
            hidden_qwen_real,
            real_mask_t,
            attention_mask_cpu=text_batch.real_attention_mask_np,
        )

        dbg_lat_cpu = norm_lat_real.float() if return_debug else None
        dbg_dino_cpu = (
            dino_proj_real.float() if (return_debug and dino_proj_real is not None) else None
        )
        dbg_txt_list = (
            [t.float() for t in extract_masked_hidden_states(hidden_qwen_real, real_mask_t)]
            if return_debug
            else None
        )

        items = [
            EncodedBatchItem(
                latent=lat_payloads[i],
                dino_pca=dino_payloads[i] if dino_payloads is not None else None,
                text_emb=txt_payloads[i],
                caption_len=txt_lens[i],
                debug_latent_f32=dbg_lat_cpu[i] if dbg_lat_cpu is not None else None,
                debug_dino_f32=dbg_dino_cpu[i] if dbg_dino_cpu is not None else None,
                debug_text_f32=dbg_txt_list[i] if dbg_txt_list is not None else None,
            )
            for i in range(n_real)
        ]
        quant_ms = (time.perf_counter() - t_quant_0) * 1000.0
        xla_step_ms = xla_step_sec * 1000.0
        total_ms = xla_step_ms + quant_ms

        compiled_buckets: set[tuple[int, int, int, int, bool]] | None = getattr(
            self, "_xla_compiled_buckets", None
        )
        if compiled_buckets is None:
            compiled_buckets = set()
            self._xla_compiled_buckets = compiled_buckets
        warmup_target = int(getattr(self, "_xla_warmup_buckets_target", 8))
        warn_sec = float(getattr(self, "_xla_recompile_warn_sec", 10.0))
        bucket_sig = (target_bs, int(h), int(w), int(text_batch.static_text_len), bool(encode_dino))
        tier_key = (int(resolution_tier), int(target_bs))
        tier_buckets_map: dict[tuple[int, int], set[tuple[int, int, int, int, bool]]] | None = (
            getattr(self, "_xla_compiled_buckets_by_tier", None)
        )
        if tier_buckets_map is None:
            tier_buckets_map = {}
            self._xla_compiled_buckets_by_tier = tier_buckets_map
        tier_buckets = tier_buckets_map.setdefault(tier_key, set())
        is_first_compile = bucket_sig not in compiled_buckets

        if is_first_compile:
            prev_tier_count = len(tier_buckets)
            compiled_buckets.add(bucket_sig)
            tier_buckets.add(bucket_sig)
            if prev_tier_count >= warmup_target and xla_step_sec > warn_sec:
                self._xla_recompile_warnings = int(getattr(self, "_xla_recompile_warnings", 0)) + 1
                logger.warning(
                    "Unexpected XLA compilation after %d warmed %dpx buckets for bucket "
                    "(%dx%d, bs=%d, text_len=%d, dino=%s): xla_step=%.2fs (> %.1fs threshold)!",
                    prev_tier_count,
                    resolution_tier,
                    h,
                    w,
                    target_bs,
                    text_batch.static_text_len,
                    encode_dino,
                    xla_step_sec,
                    warn_sec,
                )
            else:
                logger.info(
                    "XLA first compilation #%d/%d (%dpx) for bucket (%dx%d, bs=%d, text_len=%d, "
                    "dino=%s): xla_step=%.2fs, cpu_fp8=%.1fms (total=%.2fs)",
                    len(tier_buckets),
                    warmup_target,
                    resolution_tier,
                    h,
                    w,
                    target_bs,
                    text_batch.static_text_len,
                    encode_dino,
                    xla_step_sec,
                    quant_ms,
                    total_ms / 1000.0,
                )
        elif xla_step_sec > warn_sec:
            self._xla_recompile_warnings = int(getattr(self, "_xla_recompile_warnings", 0)) + 1
            logger.warning(
                "Potential XLA parasitic recompilation detected (warmed_buckets=%d): "
                "bucket (%dx%d, bs=%d, text_len=%d, dino=%s) took %.2fs (> %.1fs threshold)!",
                len(tier_buckets),
                h,
                w,
                target_bs,
                text_batch.static_text_len,
                encode_dino,
                xla_step_sec,
                warn_sec,
            )

        self.last_batch_timing_ms = {
            "batch_num": batch_counter,
            "batch_size": n_real,
            "padded_batch_size": target_bs,
            "height": int(h),
            "width": int(w),
            "static_text_len": int(text_batch.static_text_len),
            "xla_step_ms": xla_step_ms,
            "quant_ms": quant_ms,
            "total_ms": total_ms,
            "xla_first_compile": is_first_compile,
            "xla_compiled_buckets": len(compiled_buckets),
            "xla_recompile_warnings": int(getattr(self, "_xla_recompile_warnings", 0)),
        }
        return items

    def encode_batch(
        self,
        rgb_batch_u8: np.ndarray,
        prompts: list[str],
        resolution_tier: int,
        max_text_len: int,
        encode_dino: bool | None = None,
        return_debug: bool = False,
        pinned_rgb_tensor: torch.Tensor | None = None,
        pretokenized: dict[str, torch.Tensor] | None = None,
        stage_pause_fn: Callable[[float], None] | None = None,
    ) -> list[EncodedBatchItem]:
        """Encode a same-bucket RGB batch + prompts with OOM micro-batch fallback (8->4->2->1)."""
        b = int(rgb_batch_u8.shape[0])
        if b == 0:
            return []
        if len(prompts) != b:
            raise ValueError(f"Batch mismatch: {b} images vs {len(prompts)} prompts")

        if encode_dino is None:
            encode_dino = True if resolution_tier == 512 else self.save_dino_1024

        if self._is_xla():
            target_bs = self.effective_batch_size(resolution_tier)
            if b > target_bs:
                out_items: list[EncodedBatchItem] = []
                for start in range(0, b, target_bs):
                    out_items.extend(
                        self.encode_batch(
                            rgb_batch_u8[start : start + target_bs],
                            prompts[start : start + target_bs],
                            resolution_tier=resolution_tier,
                            max_text_len=max_text_len,
                            encode_dino=encode_dino,
                            return_debug=return_debug,
                        )
                    )
                return out_items
            try:
                return self._encode_microbatch_once_xla(
                    rgb_batch_u8=rgb_batch_u8,
                    prompts=prompts,
                    resolution_tier=resolution_tier,
                    max_text_len=max_text_len,
                    encode_dino=encode_dino,
                    return_debug=return_debug,
                    pretokenized=pretokenized,
                )
            except Exception as exc:
                if not is_xla_oom(exc) or target_bs <= 1:
                    raise
                # Step down 128->64->48->32->16->... to preserve HBM headroom on TPU v6e-1.
                if target_bs == 64:
                    next_bs = 48
                else:
                    next_bs = 1 << ((target_bs - 1).bit_length() - 1)
                tier_attr = "_effective_bs_1024" if resolution_tier >= 1024 else "_effective_bs_512"
                setattr(self, tier_attr, next_bs)
                logger.warning(
                    "XLA HBM OOM at static batch_size=%d (%dx%d); lowering sticky %dpx "
                    "batch_size -> %d and retrying.",
                    target_bs,
                    rgb_batch_u8.shape[1],
                    rgb_batch_u8.shape[2],
                    resolution_tier,
                    next_bs,
                )
                gc.collect()
                return self.encode_batch(
                    rgb_batch_u8,
                    prompts,
                    resolution_tier=resolution_tier,
                    max_text_len=max_text_len,
                    encode_dino=encode_dino,
                    return_debug=return_debug,
                )

        if self.device == "cuda":
            target_bs = self.effective_batch_size(resolution_tier)
            # Avoid running huge eager partial batches (e.g. b=15 when compiled target_bs=16)
            # without TorchInductor buffer reuse on top of resident compiled CUDA Graph pools.
            if b > target_bs or (
                bool(getattr(self, "vae_compiled", False))
                and target_bs >= 8
                and (target_bs // 2) < b < target_bs
            ):
                chunk_bs = target_bs if b > target_bs else (target_bs // 2)
                out_items_cuda: list[EncodedBatchItem] = []
                for start in range(0, b, chunk_bs):
                    end = min(b, start + chunk_bs)
                    sub_pinned = (
                        pinned_rgb_tensor[start:end] if pinned_rgb_tensor is not None else None
                    )
                    sub_pre: dict[str, torch.Tensor] | None = None
                    if (
                        pretokenized is not None
                        and "input_ids" in pretokenized
                        and "attention_mask" in pretokenized
                        and int(pretokenized["input_ids"].shape[0]) == b
                    ):
                        sub_pre = {
                            k: v[start:end]
                            for k, v in pretokenized.items()
                            if isinstance(v, torch.Tensor) and int(v.shape[0]) == b
                        }
                    out_items_cuda.extend(
                        self.encode_batch(
                            rgb_batch_u8[start:end],
                            prompts[start:end],
                            resolution_tier=resolution_tier,
                            max_text_len=max_text_len,
                            encode_dino=encode_dino,
                            return_debug=return_debug,
                            pinned_rgb_tensor=sub_pinned,
                            pretokenized=sub_pre,
                        )
                    )
                return out_items_cuda

        oom_tb: Any = None
        try:
            return self._encode_microbatch_once(
                rgb_batch_u8=rgb_batch_u8,
                prompts=prompts,
                max_text_len=max_text_len,
                encode_dino=encode_dino,
                return_debug=return_debug,
                pinned_rgb_tensor=pinned_rgb_tensor,
                pretokenized=pretokenized,
                stage_pause_fn=stage_pause_fn,
            )
        except Exception as exc:
            if not _is_cuda_oom(exc) or b <= 1:
                if _is_cuda_oom(exc) and self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.current_stream(self._torch_device()).synchronize()
                raise
            oom_tb = exc.__traceback__

        # Exit `except` and clear traceback frames BEFORE freeing cache & retrying so intermediate
        # GPU tensors from the failed forward pass are released instead of piling up across splits.
        if oom_tb is not None:
            traceback.clear_frames(oom_tb)
            oom_tb = None
        gc.collect()
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.current_stream(self._torch_device()).synchronize()
            torch.cuda.empty_cache()

        # Step down to largest power-of-2 < b (e.g. 64->32+32, 24->16+8, 8->4+4, 2->1+1)
        mid = 1 << ((b - 1).bit_length() - 1)
        logger.warning(
            "CUDA OOM at micro-batch=%d (%dx%d); splitting -> %d + %d",
            b,
            rgb_batch_u8.shape[1],
            rgb_batch_u8.shape[2],
            mid,
            b - mid,
        )
        # Only lower sticky compiled batch size when the active compiled `target_bs` itself OOMs
        # (never discard working compiled graphs because an uncompiled eager partial batch OOM'd).
        if mid >= 4:
            tier_attr = "_effective_bs_1024" if resolution_tier >= 1024 else "_effective_bs_512"
            cur_eff = getattr(self, tier_attr, None)
            if cur_eff is not None and b >= int(cur_eff) and mid < int(cur_eff):
                setattr(self, tier_attr, mid)
                logger.warning(
                    "Lowering sticky %dpx micro-batch size %d -> %d after CUDA OOM "
                    "(compiled graphs will re-engage at bs=%d).",
                    resolution_tier,
                    int(cur_eff),
                    mid,
                    mid,
                )
        left = self.encode_batch(
            rgb_batch_u8[:mid],
            prompts[:mid],
            resolution_tier=resolution_tier,
            max_text_len=max_text_len,
            encode_dino=encode_dino,
            return_debug=return_debug,
        )
        right = self.encode_batch(
            rgb_batch_u8[mid:],
            prompts[mid:],
            resolution_tier=resolution_tier,
            max_text_len=max_text_len,
            encode_dino=encode_dino,
            return_debug=return_debug,
        )
        return left + right
