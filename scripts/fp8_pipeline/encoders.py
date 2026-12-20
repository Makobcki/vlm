"""Unified simultaneous 3-encoder GPU engine (<= 6.5 GB VRAM) with OOM micro-batch fallback."""

from __future__ import annotations

import gc
import gzip
import importlib.util
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import PipelineConfig
from .fp8 import (
    FP8TensorPayload,
    quantize_fp8_e4m3fn_batch,
    quantize_fp8_e4m3fn_masked_batch,
)
from .models import ModelsManifest
from .pca import FrozenDinoPCA

logger = logging.getLogger(__name__)


def build_compile_cache_filename(cfg: PipelineConfig, device: str = "cuda") -> str | None:
    """Return a deterministic TorchInductor cache archive filename for this GPU + config."""
    rt = cfg.runtime
    if not (rt.compile_vae or rt.compile_dino or rt.compile_qwen):
        return None
    if device != "cuda" or not torch.cuda.is_available():
        return None
    try:
        major, minor = torch.cuda.get_device_capability(0)
        gpu_tag = f"sm{major}{minor}"
    except Exception:
        gpu_tag = "cuda"
    pt_ver = re.sub(r"[^0-9A-Za-z._-]+", "_", str(torch.__version__))
    dm = "ro" if rt.dino_compile_mode == "reduce-overhead" else "def"
    qm = "ro" if rt.qwen_compile_mode == "reduce-overhead" else "def"
    qtag = re.sub(r"[^0-9A-Za-z]+", "", str(rt.qwen_quantization)) or "none"
    flags = f"v{int(rt.compile_vae)}d{int(rt.compile_dino)}{dm}q{int(rt.compile_qwen)}{qm}"
    return (
        f"inductor_cache_{gpu_tag}_pt{pt_ver}_bs{rt.batch_size_512}_{rt.batch_size_1024}_"
        f"{flags}_{qtag}_d1024_{int(rt.save_dino_1024)}.bin.gz"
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
        tmp_path = cache_path.with_name(f"{cache_path.name}.tmp")
        with gzip.open(tmp_path, "wb", compresslevel=max(1, min(9, int(compresslevel)))) as fh:
            fh.write(raw_bytes)
        os.replace(tmp_path, cache_path)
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


def release_cuda_memory(label: str = "") -> float:
    """Force Python GC + CUDA cache purge and return peak allocated VRAM in GB."""
    peak_gb = 0.0
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_gb = float(torch.cuda.max_memory_allocated() / (1024**3))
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


def load_dinov3_small(manifest: ModelsManifest, device: str) -> tuple[Any, str, int]:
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
        return model, "transformers", 1


def extract_dinov3_spatial_patches(
    model: Any,
    backend: str,
    num_prefix: int,
    rgb_batch_u8: np.ndarray,
    device: str,
) -> torch.Tensor:
    """Extract dense spatial patch-16 tokens [B, H/16, W/16, D_dino] without CLS/register tokens."""
    b, h, w, _ = rgb_batch_u8.shape
    h16, w16 = h // 16, w // 16
    n_patches = h16 * w16

    mean_im = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(
        1, 3, 1, 1
    )
    std_im = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(
        1, 3, 1, 1
    )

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
    if device != "cuda":
        return "cpu"

    try:
        from torchao.quantization import Float8WeightOnlyConfig, Int8WeightOnlyConfig, quantize_

        if mode_norm in ("fp8", "torchao_fp8_wo"):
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
        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)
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
    ut_system = (k_beta @ k.transpose(-1, -2)) * pw_decay
    intra_attn = (q @ k.transpose(-1, -2)) * pw_decay
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    out = (intra_attn @ new_values).transpose(1, 2).to(initial_dtype)
    return out, None


def _maybe_patch_qwen35_single_chunk_gdr() -> bool:
    """Install single-chunk GatedDeltaNet fast path only when `flash-linear-attention` is absent."""
    if importlib.util.find_spec("fla") is not None:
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
        "flash-linear-attention (`fla`) not installed; enabled single-chunk Qwen3.5 "
        "GatedDeltaNet fast path (install `flash-linear-attention` for fused Triton kernels)."
    )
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
        device: str = "cuda",
    ) -> None:
        from diffusers import AutoencoderKLFlux2
        from transformers import AutoModel, AutoTokenizer

        self.cfg = cfg
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.vram_ceiling_gb = cfg.runtime.vram_ceiling_gb
        self.save_dino_1024 = cfg.runtime.save_dino_1024
        self.vae_channels_last = bool(cfg.runtime.vae_channels_last and self.device == "cuda")
        self.vae_compiled = False
        self.dino_compiled = False
        self.qwen_compiled = False
        self._pinned_rgb_buf: torch.Tensor | None = None
        self._effective_bs_512 = max(1, int(cfg.runtime.batch_size_512))
        self._effective_bs_1024 = max(1, int(cfg.runtime.batch_size_1024))
        self._timing_batches_logged = 0
        self.last_batch_timing_ms: dict[str, Any] | None = None

        txt_cfg = cfg.raw.get("models", {}).get("text_encoder", {})
        self.hidden_idx = int(txt_cfg.get("hidden_state_index", -2))
        self.d_txt_expected = int(txt_cfg.get("expected_hidden_size", 1024))
        quant_mode = cfg.runtime.qwen_quantization

        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = bool(cfg.runtime.cudnn_benchmark)
            torch.cuda.reset_peak_memory_stats()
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
            self.vae = vae.to(device=self.device, memory_format=torch.channels_last)
        else:
            self.vae = vae.to(self.device)
        self._vae_encoder_eager = self.vae.encoder
        self._vae_encoder_compiled: Any | None = None
        if cfg.runtime.compile_vae and self.device == "cuda":
            try:
                # Static shapes per AR bucket (8 buckets x 2 tiers -> cache_size_limit=32).
                # Use mode="default" (never max_autotune) to avoid `Not enough SMs` warnings
                # and multi-minute Triton autotune searches.
                torch._dynamo.config.cache_size_limit = max(
                    32, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
                )
                self._vae_encoder_compiled = torch.compile(
                    self._vae_encoder_eager,
                    mode="default",
                    dynamic=False,
                )
                self.vae_compiled = True
            except Exception as exc:
                logger.warning("torch.compile(vae.encoder) failed (%s); using eager mode.", exc)
        self._bn_mean = self.vae.bn.running_mean.detach().float().view(1, -1, 1, 1).to(self.device)
        bn_eps = float(getattr(self.vae.config, "batch_norm_eps", 1e-4))
        self._bn_std = torch.sqrt(
            self.vae.bn.running_var.detach().float().view(1, -1, 1, 1).to(self.device) + bn_eps
        )

        # 2. DINOv3-Small (BF16) + frozen PCA matrices on GPU in BF16
        self.dino_model, self.dino_backend, self.dino_num_prefix = load_dinov3_small(
            manifest, self.device
        )
        self._dino_fn_eager: Callable[[torch.Tensor], torch.Tensor] = (
            self.dino_model.forward_features
            if self.dino_backend == "timm"
            else (lambda x: self.dino_model(pixel_values=x).last_hidden_state)
        )
        self._dino_fn_compiled: Callable[[torch.Tensor], torch.Tensor] | None = None
        if cfg.runtime.compile_dino and self.device == "cuda":
            try:
                torch._dynamo.config.cache_size_limit = max(
                    32, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
                )
                if self.dino_backend == "timm":
                    self._dino_fn_compiled = torch.compile(
                        self.dino_model.forward_features,
                        mode=cfg.runtime.dino_compile_mode,
                        dynamic=False,
                    )
                else:
                    compiled_dino_mod = torch.compile(
                        self.dino_model,
                        mode=cfg.runtime.dino_compile_mode,
                        dynamic=False,
                    )
                    self._dino_fn_compiled = lambda x, _m=compiled_dino_mod: (
                        _m(pixel_values=x).last_hidden_state
                    )
                self.dino_compiled = True
            except Exception as exc:
                logger.warning("torch.compile(dino) failed (%s); using eager mode.", exc)

        self._pca_mean_bf16 = pca.mean.to(device=self.device, dtype=torch.bfloat16)
        self._pca_comp_t_bf16 = pca.components.to(device=self.device, dtype=torch.bfloat16).t()
        self._dino_mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self._dino_std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device, dtype=torch.float32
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
        self.lm = lm.to(self.device)
        self.text_quant_mode = _apply_weight_only_quant(self.lm, quant_mode, self.device)
        fla_installed = importlib.util.find_spec("fla") is not None
        logger.info(
            "Qwen3.5 GatedDeltaNet backend: flash-linear-attention installed=%s, "
            "dino_compile_mode=%s, qwen_compile_mode=%s",
            fla_installed,
            cfg.runtime.dino_compile_mode,
            cfg.runtime.qwen_compile_mode,
        )
        if self.device == "cuda":
            _maybe_patch_qwen35_single_chunk_gdr()
        self._lm_eager = self.lm
        self._lm_compiled: Any | None = None
        if cfg.runtime.compile_qwen and self.device == "cuda":
            try:
                torch._dynamo.config.cache_size_limit = max(
                    32, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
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
            "UnifiedFP8Encoder ready on %s (vae_channels_last=%s, vae_compiled=%s, "
            "dino_compiled=%s, qwen_compiled=%s, cudnn_benchmark=%s, Qwen quant=%s, "
            "save_dino_1024=%s, resident/peak VRAM=%.2f GB, limit=%.2f GB)",
            self.device,
            self.vae_channels_last,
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
        return float(torch.cuda.max_memory_allocated() / (1024**3))

    def effective_batch_size(self, resolution_tier: int) -> int:
        """Return active compiled micro-batch size for a resolution tier after any OOM backoff."""
        if resolution_tier >= 1024:
            return int(getattr(self, "_effective_bs_1024", self.cfg.runtime.batch_size_1024))
        return int(getattr(self, "_effective_bs_512", self.cfg.runtime.batch_size_512))

    def close(self) -> float:
        """Release all three encoders from GPU cleanly."""
        for attr in (
            "vae",
            "_vae_encoder_eager",
            "_vae_encoder_compiled",
            "dino_model",
            "_dino_fn_eager",
            "_dino_fn_compiled",
            "lm",
            "_lm_eager",
            "_lm_compiled",
            "tokenizer",
            "_pinned_rgb_buf",
            "_bn_mean",
            "_bn_std",
            "_pca_mean_bf16",
            "_pca_comp_t_bf16",
            "_dino_mean",
            "_dino_std",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        return release_cuda_memory("UnifiedFP8Encoder")

    def __enter__(self) -> UnifiedFP8Encoder:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _encode_microbatch_once(
        self,
        rgb_batch_u8: np.ndarray,
        prompts: list[str],
        max_text_len: int,
        encode_dino: bool,
        return_debug: bool,
        pinned_rgb_tensor: torch.Tensor | None = None,
        pretokenized: dict[str, torch.Tensor] | None = None,
    ) -> list[EncodedBatchItem]:
        """Run one simultaneous forward pass through VAE encoder, optional DINOv3, and Qwen3.5."""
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
            getattr(self, "_vae_encoder_compiled", None) is not None
            or getattr(self, "_dino_fn_compiled", None) is not None
            or getattr(self, "_lm_compiled", None) is not None
        )
        # Hit #1 = Dynamo/Inductor compile, Hit #2 = CUDA Graph capture, Hit #3 = warm replay!
        is_warm_timing = any_compiled and shape_hits == 3 and warm_logged < 2
        do_timing = logged_cnt == 0 or is_warm_timing
        if is_warm_timing:
            self._warm_timing_logged = warm_logged + 1
        cuda_sync = do_timing and self.device == "cuda" and torch.cuda.is_available()
        vae_ms = 0.0
        dino_ms = 0.0
        qwen_ms = 0.0
        quant_ms = 0.0
        using_dino_compiled = False
        using_qwen_compiled = False

        with torch.inference_mode():
            # Mark CUDA Graph step boundary once per batch before any reduce-overhead replay.
            if self.device == "cuda" and (
                getattr(self, "_dino_fn_compiled", None) is not None
                or getattr(self, "_lm_compiled", None) is not None
            ):
                mark_step = getattr(torch.compiler, "cudagraph_mark_step_begin", None)
                if callable(mark_step):
                    mark_step()

            # Upload uint8 RGB once via pre-staged pinned tensor (zero CPU copy on GPU thread!)
            # or reusable pinned staging buffer, keeping NHWC channels_last layout.
            if self.device == "cuda":
                if pinned_rgb_tensor is not None:
                    x_u8 = pinned_rgb_tensor.to(device=self.device, non_blocking=True)
                else:
                    rgb_contig = np.ascontiguousarray(rgb_batch_u8)
                    need_bytes = int(rgb_contig.nbytes)
                    pinned = getattr(self, "_pinned_rgb_buf", None)
                    if pinned is None or int(pinned.numel()) < need_bytes:
                        pinned = torch.empty(need_bytes, dtype=torch.uint8, pin_memory=True)
                        self._pinned_rgb_buf = pinned
                    staged = pinned[:need_bytes].view(b, h, w, 3)
                    staged.copy_(torch.from_numpy(rgb_contig))
                    x_u8 = staged.to(device=self.device, non_blocking=True)
            else:
                x_u8 = torch.from_numpy(np.ascontiguousarray(rgb_batch_u8))
            x_f32 = x_u8.permute(0, 3, 1, 2).float()  # [B, 3, H, W] channels_last view in [0, 255]
            del x_u8

            # 1) FLUX.2 VAE encoder + F.pixel_unshuffle(2) -> vae.bn -> F.pixel_shuffle(2)
            # Use compiled graph for full target micro-batches; eager for rare tail batches
            # so torch.compile never wastes time compiling 1-off tail batch sizes.
            target_bs = self.effective_batch_size(1024 if max(h, w) > 768 else 512)
            using_compiled = self._vae_encoder_compiled is not None and b == target_bs
            if using_compiled:
                self.vae.encoder = self._vae_encoder_compiled
            else:
                self.vae.encoder = self._vae_encoder_eager

            if cuda_sync:
                torch.cuda.synchronize()
            t_vae_0 = time.perf_counter() if do_timing else 0.0

            x_vae = x_f32.mul(1.0 / 127.5).sub_(1.0).to(torch.bfloat16)
            if self.vae_channels_last:
                if not x_vae.is_contiguous(memory_format=torch.channels_last):
                    x_vae = x_vae.to(memory_format=torch.channels_last)
            elif not x_vae.is_contiguous():
                x_vae = x_vae.contiguous()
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
                if self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raw_lat = self.vae.encode(x_vae).latent_dist.mean
            patched = F.pixel_unshuffle(raw_lat.float().contiguous(), 2)
            normed_128 = (patched - self._bn_mean) / self._bn_std
            norm_lat = F.pixel_shuffle(normed_128, 2)  # [B, 32, H/8, W/8] float32
            del x_vae, raw_lat, patched, normed_128

            # Use pre-tokenized batch from _BatchAssembler when available, else overlap CPU prompt
            # tokenization with GPU VAE kernels during steady state (not timing).
            non_empty_idxs = [i for i, p in enumerate(prompts) if p]
            pre_toks: dict[str, torch.Tensor] | None = None
            lm_compiled_pre = getattr(self, "_lm_compiled", None)
            pre_using_qwen_compiled = (
                lm_compiled_pre is not None and b == target_bs and len(non_empty_idxs) == b
            )
            if non_empty_idxs:
                if (
                    pretokenized is not None
                    and len(non_empty_idxs) == b
                    and int(pretokenized["input_ids"].shape[0]) == b
                    and (
                        (not pre_using_qwen_compiled)
                        or int(pretokenized["input_ids"].shape[1]) == max_text_len
                    )
                ):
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
                    torch.cuda.synchronize()
                vae_ms = (time.perf_counter() - t_vae_0) * 1000.0

            # 2) Optional DINOv3-Small (BF16) + GPU BF16 PCA -> NHWC [B, H/16, W/16, 64]
            dino_proj: torch.Tensor | None = None
            if encode_dino:
                t_dino_0 = time.perf_counter() if do_timing else 0.0
                x_dino = (
                    x_f32.mul(1.0 / 255.0)
                    .sub_(self._dino_mean)
                    .div_(self._dino_std)
                    .to(torch.bfloat16)
                )
                dino_compiled_fn = getattr(self, "_dino_fn_compiled", None)
                dino_eager_fn = getattr(self, "_dino_fn_eager", None)
                if dino_eager_fn is None:
                    dino_eager_fn = (
                        self.dino_model.forward_features
                        if self.dino_backend == "timm"
                        else (lambda x: self.dino_model(pixel_values=x).last_hidden_state)
                    )
                using_dino_compiled = dino_compiled_fn is not None and b == target_bs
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

                if do_timing:
                    if cuda_sync:
                        torch.cuda.synchronize()
                    dino_ms = (time.perf_counter() - t_dino_0) * 1000.0

            del x_f32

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
                        lm_compiled is not None and b == target_bs and len(non_empty_idxs) == b
                    )
                    toks = self.tokenizer(
                        sub_prompts,
                        max_length=max_text_len,
                        padding="max_length" if using_qwen_compiled else True,
                        truncation=True,
                        add_special_tokens=True,
                        return_tensors="pt",
                    )
                attn_mask_cpu = toks["attention_mask"].numpy()
                input_ids = toks["input_ids"].to(self.device, non_blocking=True)
                attn_mask_gpu = toks["attention_mask"].to(self.device, non_blocking=True)
                active_lm = lm_compiled if using_qwen_compiled else lm_eager
                try:
                    out = active_lm(
                        input_ids=input_ids,
                        attention_mask=attn_mask_gpu,
                        output_hidden_states=True,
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
                        attention_mask=attn_mask_gpu,
                        output_hidden_states=True,
                        use_cache=False,
                    )
                hidden_qwen = out.hidden_states[self.hidden_idx]
                del input_ids, out

            if do_timing:
                if cuda_sync:
                    torch.cuda.synchronize()
                qwen_ms = (time.perf_counter() - t_qwen_0) * 1000.0

            # 4) Vectorized batched FP8 quantization (1 bulk D2H transfer per tensor type)
            t_quant_0 = time.perf_counter() if do_timing else 0.0
            lat_payloads = quantize_fp8_e4m3fn_batch(norm_lat)
            dino_payloads: list[FP8TensorPayload] | None = (
                quantize_fp8_e4m3fn_batch(dino_proj) if dino_proj is not None else None
            )
            txt_payload_by_idx: dict[int, tuple[FP8TensorPayload, int]] = {}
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
                torch.zeros((0, self.d_txt_expected), dtype=torch.float32) if return_debug else None
            )
            items: list[EncodedBatchItem] = []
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
                total_ms = vae_ms + dino_ms + qwen_ms + quant_ms
                self._timing_batches_logged = logged_cnt + 1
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
                    using_compiled,
                    using_dino_compiled,
                    using_qwen_compiled,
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
    ) -> list[EncodedBatchItem]:
        """Encode a same-bucket RGB batch + prompts with OOM micro-batch fallback (8->4->2->1)."""
        b = int(rgb_batch_u8.shape[0])
        if b == 0:
            return []
        if len(prompts) != b:
            raise ValueError(f"Batch mismatch: {b} images vs {len(prompts)} prompts")

        if encode_dino is None:
            encode_dino = True if resolution_tier == 512 else self.save_dino_1024

        try:
            return self._encode_microbatch_once(
                rgb_batch_u8=rgb_batch_u8,
                prompts=prompts,
                max_text_len=max_text_len,
                encode_dino=encode_dino,
                return_debug=return_debug,
                pinned_rgb_tensor=pinned_rgb_tensor,
                pretokenized=pretokenized,
            )
        except Exception as exc:
            if not _is_cuda_oom(exc) or b <= 1:
                raise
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
            # Sticky per-tier OOM backoff (>= 4) so torch.compile stays active at the stepped-down
            # batch size instead of repeatedly OOMing and falling back to eager forever.
            if mid >= 4:
                tier_attr = "_effective_bs_1024" if resolution_tier >= 1024 else "_effective_bs_512"
                cur_eff = getattr(self, tier_attr, None)
                if cur_eff is not None and mid < int(cur_eff):
                    setattr(self, tier_attr, mid)
                    logger.warning(
                        "Lowering sticky %dpx micro-batch size %d -> %d after CUDA OOM "
                        "(compiled graphs will re-engage at bs=%d).",
                        resolution_tier,
                        int(cur_eff),
                        mid,
                        mid,
                    )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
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
