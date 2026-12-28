"""Automatic Hugging Face Hub discovery, caching, and FLUX.2 VAE `vae.bn` verification."""

from __future__ import annotations

import contextlib
import fnmatch
import gc
import io
import json
import logging
import math
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
from PIL import Image

from .bucketing import smart_crop_resize
from .config import PipelineConfig
from .device import resolve_accelerator, xla_sync

logger = logging.getLogger(__name__)


@dataclass
class ResolvedModel:
    """Resolved model repository metadata persisted to models_manifest.json."""

    role: str
    repo_id: str
    revision: str
    subfolder: str | None
    local_dir: str
    timm_model_name: str | None = None
    gated: bool = False


@dataclass
class ModelsManifest:
    """Resolved repositories and local cache paths for all three frozen encoders."""

    flux2_vae: ResolvedModel
    text_encoder: ResolvedModel
    dino: ResolvedModel

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest to a JSON-compatible dict."""
        return {
            "flux2_vae": asdict(self.flux2_vae),
            "text_encoder": asdict(self.text_encoder),
            "dino": asdict(self.dino),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelsManifest:
        """Deserialize and validate manifest from a JSON dict."""
        if not isinstance(data, dict):
            raise ValueError(f"Models manifest must be a JSON object, got {type(data).__name__}.")
        required_roles = ("flux2_vae", "text_encoder", "dino")
        missing_roles = [r for r in required_roles if r not in data]
        if missing_roles:
            raise ValueError(f"Models manifest missing required role(s): {missing_roles}.")

        allowed_fields = {f.name for f in fields(ResolvedModel)}
        required_str_fields = ("role", "repo_id", "revision", "local_dir")
        parsed: dict[str, ResolvedModel] = {}
        for role in required_roles:
            entry = data[role]
            if not isinstance(entry, dict):
                raise ValueError(
                    f"Models manifest entry '{role}' must be an object, got {type(entry).__name__}."
                )
            missing_fields = [k for k in required_str_fields if k not in entry]
            if missing_fields:
                raise ValueError(
                    f"Models manifest entry '{role}' missing required field(s): {missing_fields}."
                )
            unknown_fields = [k for k in entry if k not in allowed_fields]
            if unknown_fields:
                raise ValueError(
                    f"Models manifest entry '{role}' has unexpected field(s): {unknown_fields}."
                )
            for key in required_str_fields:
                val = entry[key]
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(
                        f"Models manifest entry '{role}.{key}' must be a non-empty string."
                    )
            for opt_str in ("subfolder", "timm_model_name"):
                if (
                    opt_str in entry
                    and entry[opt_str] is not None
                    and not isinstance(entry[opt_str], str)
                ):
                    raise ValueError(
                        f"Models manifest entry '{role}.{opt_str}' must be a string or null."
                    )
            if "gated" in entry and not isinstance(entry["gated"], bool):
                raise ValueError(f"Models manifest entry '{role}.gated' must be a boolean.")
            parsed[role] = ResolvedModel(
                role=entry["role"],
                repo_id=entry["repo_id"],
                revision=entry["revision"],
                subfolder=entry.get("subfolder"),
                local_dir=entry["local_dir"],
                timm_model_name=entry.get("timm_model_name"),
                gated=bool(entry.get("gated", False)),
            )

        return cls(
            flux2_vae=parsed["flux2_vae"],
            text_encoder=parsed["text_encoder"],
            dino=parsed["dino"],
        )

    def save(self, path: str | Path) -> Path:
        """Save manifest atomically to disk using a PID-scoped temp file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
        return out

    @classmethod
    def load(cls, path: str | Path) -> ModelsManifest:
        """Load and schema-validate manifest from disk."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                f"Models manifest not found at {p}. "
                "Run `uv run python scripts/setup_models.py` first."
            )
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in models manifest {p}: {exc}") from exc
        return cls.from_dict(data)


def _repo_has_required_files(
    siblings: list[str],
    subfolder: str | None,
    required_files: list[str],
) -> bool:
    """Return True if all required files (exact names or glob patterns) exist under subfolder."""
    sibling_set = set(siblings)
    prefix = f"{subfolder.strip('/')}/" if subfolder else ""
    for req in required_files:
        if any(ch in req for ch in "*?["):
            matched = False
            for s in siblings:
                if not s.startswith(prefix):
                    continue
                rel = s[len(prefix) :]
                if "/" not in rel and fnmatch.fnmatch(rel, req):
                    matched = True
                    break
            if not matched:
                return False
        elif f"{prefix}{req}" not in sibling_set:
            return False
    return True


def _check_repo_accessible(
    api: HfApi,
    repo_id: str,
    token: str | None,
    subfolder: str | None = None,
    required_files: list[str] | None = None,
) -> tuple[bool, str | None, bool, list[str]]:
    """Verify repository accessibility on Hugging Face Hub."""
    try:
        info = api.model_info(repo_id=repo_id, token=token)
    except (GatedRepoError, RepositoryNotFoundError) as exc:
        logger.warning("Repo %s unavailable: %s", repo_id, exc)
        return False, None, True, []
    except Exception as exc:
        logger.warning("Repo %s check failed: %s", repo_id, exc)
        return False, None, False, []

    gated = bool(getattr(info, "gated", False))
    if gated and not token:
        logger.warning("Repo %s is gated and no HF_TOKEN is provided; skipping.", repo_id)
        return False, None, True, []

    siblings = [s.rfilename for s in (info.siblings or [])]
    if required_files and not _repo_has_required_files(siblings, subfolder, required_files):
        if subfolder and _repo_has_required_files(siblings, None, required_files):
            return True, str(info.sha or "main"), gated, siblings
        logger.warning("Repo %s is missing required files %s", repo_id, required_files)
        return False, None, gated, siblings

    return True, str(info.sha or "main"), gated, siblings


def _iter_candidate_repos(
    api: HfApi,
    role: str,
    primary_repo: str,
    fallback_repos: list[str],
    search_query: str,
    token: str | None,
    subfolder: str | None = None,
    required_files: list[str] | None = None,
) -> Iterator[tuple[str, str, str | None, bool]]:
    """Yield accessible HF model repos in priority order (primary -> fallbacks -> Hub search)."""
    candidates = [primary_repo, *fallback_repos]
    seen: set[str] = set()

    for repo_id in candidates:
        if repo_id in seen:
            continue
        seen.add(repo_id)
        ok, sha, gated, siblings = _check_repo_accessible(
            api, repo_id, token=token, subfolder=subfolder, required_files=required_files
        )
        if ok and sha is not None:
            resolved_sub = subfolder
            if subfolder and required_files:
                if not _repo_has_required_files(siblings, subfolder, required_files):
                    resolved_sub = None
            yield repo_id, sha, resolved_sub, gated

    logger.info("Searching Hugging Face Hub for open fallback for %s (%s)...", role, search_query)
    for model in api.list_models(search=search_query, sort="downloads", direction=-1, limit=25):
        repo_id = model.id
        if repo_id in seen:
            continue
        seen.add(repo_id)
        ok, sha, gated, siblings = _check_repo_accessible(
            api, repo_id, token=token, subfolder=subfolder, required_files=required_files
        )
        if ok and sha is not None:
            resolved_sub = subfolder
            if subfolder and required_files:
                if not _repo_has_required_files(siblings, subfolder, required_files):
                    resolved_sub = None
            logger.info("Selected Hub fallback %s for %s", repo_id, role)
            yield repo_id, sha, resolved_sub, gated


def _discover_candidate_repo(
    api: HfApi,
    role: str,
    primary_repo: str,
    fallback_repos: list[str],
    search_query: str,
    token: str | None,
    subfolder: str | None = None,
    required_files: list[str] | None = None,
) -> tuple[str, str, str | None, bool]:
    """Find the first accessible HF model repo (primary -> fallbacks -> Hub search)."""
    for candidate in _iter_candidate_repos(
        api=api,
        role=role,
        primary_repo=primary_repo,
        fallback_repos=fallback_repos,
        search_query=search_query,
        token=token,
        subfolder=subfolder,
        required_files=required_files,
    ):
        return candidate
    raise RuntimeError(f"Could not find an accessible Hugging Face repository for role '{role}'.")


def _resolve_and_download_role(
    *,
    api: HfApi,
    role: str,
    primary_repo: str,
    fallback_repos: list[str],
    search_query: str,
    token: str | None,
    download: bool,
    dl_workers: int,
    allow_patterns_fn: Callable[[str | None], list[str]],
    subfolder: str | None = None,
    required_files: list[str] | None = None,
    timm_model_name: str | None = None,
) -> ResolvedModel:
    """Resolve and optionally download a model role, falling back on gated/missing repos."""
    for repo_id, sha, resolved_sub, gated in _iter_candidate_repos(
        api=api,
        role=role,
        primary_repo=primary_repo,
        fallback_repos=fallback_repos,
        search_query=search_query,
        token=token,
        subfolder=subfolder,
        required_files=required_files,
    ):
        local_dir = repo_id
        if download:
            try:
                local_dir = snapshot_download(
                    repo_id=repo_id,
                    revision=sha,
                    allow_patterns=allow_patterns_fn(resolved_sub),
                    token=token,
                    max_workers=dl_workers,
                )
            except (GatedRepoError, RepositoryNotFoundError) as exc:
                logger.warning(
                    "Snapshot download failed for %s (%s): %s; trying next candidate.",
                    role,
                    repo_id,
                    exc,
                )
                continue
        return ResolvedModel(
            role=role,
            repo_id=repo_id,
            revision=sha,
            subfolder=resolved_sub,
            local_dir=str(local_dir),
            timm_model_name=timm_model_name,
            gated=gated,
        )

    raise RuntimeError(
        f"Could not find an accessible and downloadable Hugging Face repository for role '{role}'."
    )


def setup_and_cache_models(
    cfg: PipelineConfig,
    download: bool = True,
    max_download_workers: int = 16,
) -> ModelsManifest:
    """Discover, verify, and cache FLUX.2 VAE, Qwen3.5-0.8B, and DINOv3-Small in parallel."""
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    models_cfg = cfg.raw.get("models") or {}
    dl_workers = max(1, int(max_download_workers))

    def _resolve_and_download_vae() -> ResolvedModel:
        api = HfApi(token=cfg.env.hf_token)
        vae_cfg = models_cfg.get("flux2_vae") or {}
        return _resolve_and_download_role(
            api=api,
            role="flux2_vae",
            primary_repo=str(vae_cfg.get("primary_repo", "black-forest-labs/FLUX.2-klein-4B")),
            fallback_repos=list(vae_cfg.get("fallback_repos", ["Comfy-Org/Flux-2-Klein-4B"])),
            search_query=str(vae_cfg.get("search_query", "AutoencoderKLFlux2")),
            token=cfg.env.hf_token,
            download=download,
            dl_workers=dl_workers,
            subfolder=vae_cfg.get("subfolder", "vae"),
            required_files=list(
                vae_cfg.get(
                    "required_files",
                    ["config.json", "diffusion_pytorch_model.safetensors"],
                )
            ),
            allow_patterns_fn=lambda sub: [f"{sub}/*"] if sub else ["config.json", "*.safetensors"],
        )

    def _resolve_and_download_text() -> ResolvedModel:
        api = HfApi(token=cfg.env.hf_token)
        txt_cfg = models_cfg.get("text_encoder") or {}
        return _resolve_and_download_role(
            api=api,
            role="text_encoder",
            primary_repo=str(txt_cfg.get("primary_repo", "Qwen/Qwen3.5-0.8B")),
            fallback_repos=list(txt_cfg.get("fallback_repos", ["Qwen/Qwen3.5-0.8B-Base"])),
            search_query=str(txt_cfg.get("search_query", "Qwen3.5-0.8B")),
            token=cfg.env.hf_token,
            download=download,
            dl_workers=dl_workers,
            subfolder=None,
            required_files=["config.json", "tokenizer.json", "*.safetensors"],
            allow_patterns_fn=lambda _sub: [
                "config.json",
                "tokenizer*",
                "vocab*",
                "merges.txt",
                "chat_template*",
                "special_tokens_map.json",
                "*.safetensors",
                "*.safetensors.index.json",
            ],
        )

    def _resolve_and_download_dino() -> ResolvedModel:
        api = HfApi(token=cfg.env.hf_token)
        dino_cfg = models_cfg.get("dino") or {}
        return _resolve_and_download_role(
            api=api,
            role="dino",
            primary_repo=str(
                dino_cfg.get("primary_repo", "timm/vit_small_patch16_dinov3.lvd1689m")
            ),
            fallback_repos=list(
                dino_cfg.get("fallback_repos", ["facebook/dinov3-vits16-pretrain-lvd1689m"])
            ),
            search_query=str(dino_cfg.get("search_query", "vit_small_patch16_dinov3")),
            token=cfg.env.hf_token,
            download=download,
            dl_workers=dl_workers,
            subfolder=None,
            required_files=["config.json", "model.safetensors"],
            timm_model_name=str(
                dino_cfg.get("timm_model_name", "vit_small_patch16_dinov3.lvd1689m")
            ),
            allow_patterns_fn=lambda _sub: [
                "config.json",
                "model.safetensors",
                "preprocessor_config.json",
            ],
        )

    # Resolve & download all three repos concurrently to saturate high-speed links.
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="hf-model-setup") as pool:
        fut_vae = pool.submit(_resolve_and_download_vae)
        fut_txt = pool.submit(_resolve_and_download_text)
        fut_dino = pool.submit(_resolve_and_download_dino)
        resolved_vae = fut_vae.result()
        resolved_txt = fut_txt.result()
        resolved_dino = fut_dino.result()

    manifest = ModelsManifest(
        flux2_vae=resolved_vae,
        text_encoder=resolved_txt,
        dino=resolved_dino,
    )
    if download:
        manifest.save(cfg.models_manifest_path)
    return manifest


def load_real_verification_images(
    cfg: PipelineConfig | None = None,
    num_images: int = 16,
    resolution: int = 512,
    parquet_path: Path | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[np.ndarray, str]:
    """Load `num_images` real RGB images [N, H, W, 3] for FLUX.2 VAE `vae.bn` calibration checks.

    Priority:
      1. Explicit `parquet_path` if supplied.
      2. Zero-disk HF HTTP stream from `BLIP3o/BLIP3o-Pretrain-JourneyDB` (16 real arts in RAM).
      3. Local `datasets/flickr8k/validation.parquet` if present in workspace.
    """
    if num_images < 1:
        raise ValueError(f"num_images must be >= 1, got {num_images}.")
    collected: list[np.ndarray] = []

    def _from_parquet(p: Path) -> list[np.ndarray]:
        import pyarrow.parquet as pq

        out: list[np.ndarray] = []
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=64, columns=["image"]):
            for cell in batch.column("image").to_pylist():
                if stop_event is not None and stop_event.is_set():
                    return out
                raw = cell["bytes"] if isinstance(cell, dict) else cell
                if not raw:
                    continue
                with Image.open(io.BytesIO(raw)) as im:
                    rgb = im.convert("RGB")
                    # Resize down or up cleanly ONLY for verification if local flickr8k < 512
                    if rgb.width >= resolution and rgb.height >= resolution:
                        arr = smart_crop_resize(rgb, resolution, resolution)
                    else:
                        side = min(rgb.width, rgb.height)
                        left = (rgb.width - side) // 2
                        top = (rgb.height - side) // 2
                        arr = np.asarray(
                            rgb.crop((left, top, left + side, top + side)).resize(
                                (resolution, resolution), Image.Resampling.LANCZOS
                            ),
                            dtype=np.uint8,
                        )
                    out.append(arr)
                if len(out) >= num_images:
                    return out
        return out

    if stop_event is not None and stop_event.is_set():
        raise RuntimeError("Verification image loading cancelled.")

    if parquet_path is not None and parquet_path.is_file():
        collected = _from_parquet(parquet_path)
        if collected:
            return np.stack(collected, axis=0), f"parquet:{parquet_path}"

    # Stream real high-res illustrations directly via zero-disk HTTP Range stream
    if cfg is not None and not (stop_event is not None and stop_event.is_set()):
        try:
            from .sources import stream_hf_webdataset_tar_source

            stream = stream_hf_webdataset_tar_source(
                repo_id="BLIP3o/BLIP3o-Pretrain-JourneyDB",
                tar_glob="JourneyDB_*.tar",
                source_name="verify_journeydb",
                pool="base",
                cfg=cfg,
                min_short_side=resolution,
                max_text_len_512=64,
                max_text_len_1024=64,
                seed=42,
            )
            with contextlib.closing(stream):
                for sample in stream:
                    if stop_event is not None and stop_event.is_set():
                        raise RuntimeError("Verification image loading cancelled.")
                    with Image.open(io.BytesIO(sample.raw_bytes)) as im:
                        arr = smart_crop_resize(im.convert("RGB"), resolution, resolution)
                        collected.append(arr)
                    if len(collected) >= num_images:
                        return (
                            np.stack(collected, axis=0),
                            "hf_stream:BLIP3o/BLIP3o-Pretrain-JourneyDB",
                        )
        except Exception as exc:
            if stop_event is not None and stop_event.is_set():
                raise
            logger.warning(
                "HF real-image verification stream unavailable (%s); trying fallback.", exc
            )

    if stop_event is not None and stop_event.is_set():
        raise RuntimeError("Verification image loading cancelled.")

    local_flickr = Path("datasets/flickr8k/validation.parquet")
    if local_flickr.is_file():
        collected = _from_parquet(local_flickr)
        if collected:
            return np.stack(collected, axis=0), f"parquet:{local_flickr}"

    raise RuntimeError(
        "Could not load real images for FLUX.2 VAE verification. "
        "Provide --images-parquet or ensure HF Hub access is available."
    )


def evaluate_latent_rf_stats(
    norm_latents: Any,
    seed: int = 1234,
) -> dict[str, float]:
    """Compute normalized latent mean/std and simulated step-0 Rectified Flow MSE E[(eps - x0)^2].

    A correctly patchified & `vae.bn`-normalized FLUX.2 latent satisfies:
      - abs(mean) <= 0.15
      - 0.80 <= std <= 1.25
      - 1.80 <= E[(eps - x0)^2] <= 2.20  (ideal ~2.0 for unit-variance x0 and eps ~ N(0, 1))
    """
    import torch

    x0 = norm_latents.detach().float()
    gen = torch.Generator(device=x0.device).manual_seed(seed)
    eps = torch.randn(x0.shape, generator=gen, device=x0.device, dtype=torch.float32)
    sim_rf_loss = float(torch.mean((eps - x0) ** 2).item())
    return {
        "latent_mean": float(x0.mean().item()),
        "latent_std": float(x0.std().item()),
        "sim_rf_loss": sim_rf_loss,
    }


def assert_flux2_vae_health(stats: dict[str, float]) -> None:
    """Fail clearly if FLUX.2 VAE normalization or reconstruction violates invariants."""
    errors: list[str] = []
    if stats.get("recon_psnr_db", 0.0) < 28.0:
        errors.append(f"recon_psnr_db={stats['recon_psnr_db']:.2f} < 28.0 dB")
    if stats.get("max_channel_mean_drift", 1.0) > 0.03:
        errors.append(f"max_channel_mean_drift={stats['max_channel_mean_drift']:.4f} > 0.03")
    if abs(stats.get("latent_mean", 99.0)) > 0.15:
        errors.append(
            f"abs(latent_mean)={abs(stats['latent_mean']):.4f} > 0.15 "
            "(check patchify channel order vs vae.bn!)"
        )
    std = stats.get("latent_std", 0.0)
    if not (0.80 <= std <= 1.25):
        errors.append(
            f"latent_std={std:.4f} outside [0.80, 1.25] (check F.pixel_unshuffle(z, 2) + vae.bn!)"
        )
    rf = stats.get("sim_rf_loss", 0.0)
    if not (1.80 <= rf <= 2.20):
        errors.append(f"sim_rf_loss E[(eps - x0)^2]={rf:.4f} outside [1.80, 2.20] (ideal ~2.0!)")
    if errors:
        raise RuntimeError(
            "FLUX.2 VAE vae.bn verification FAILED:\n  - "
            + "\n  - ".join(errors)
            + f"\nFull stats: {json.dumps(stats, indent=2)}"
        )


def verify_flux2_vae_bn_roundtrip(
    manifest: ModelsManifest,
    cfg: PipelineConfig | None = None,
    device: str = "cuda",
    num_images: int = 16,
    resolution: int = 512,
    images_parquet: Path | None = None,
    preloaded_images: tuple[np.ndarray, str] | None = None,
) -> dict[str, Any]:
    """Verify FLUX.2 VAE `pixel_unshuffle(2)` + `vae.bn` stats, RF MSE, and PSNR on real images."""
    import torch
    from diffusers import AutoencoderKLFlux2

    from .encoders import flux2_bn_denormalize, flux2_bn_normalize

    if preloaded_images is not None:
        rgb_u8, image_source = preloaded_images
    else:
        rgb_u8, image_source = load_real_verification_images(
            cfg=cfg,
            num_images=num_images,
            resolution=resolution,
            parquet_path=images_parquet,
        )

    accelerator = cfg.runtime.accelerator if cfg is not None else "auto"
    backend, use_device = resolve_accelerator(requested_device=device, accelerator=accelerator)
    vae_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if manifest.flux2_vae.subfolder:
        vae_kwargs["subfolder"] = manifest.flux2_vae.subfolder

    vae: Any = None
    all_norm_latents: list[torch.Tensor] = []
    mse_sum = 0.0
    ch_drift_max = 0.0
    n_total = int(rgb_u8.shape[0])

    try:
        vae = AutoencoderKLFlux2.from_pretrained(manifest.flux2_vae.local_dir, **vae_kwargs).eval()
        vae.to(use_device)
        with torch.inference_mode():
            for start in range(0, n_total, 4):
                batch_np = rgb_u8[start : start + 4]
                x = torch.from_numpy(batch_np).to(device=use_device, dtype=torch.float32)
                x = x.permute(0, 3, 1, 2).contiguous()
                img = x.mul(1.0 / 127.5).sub_(1.0)

                raw_lat = vae.encode(img.to(torch.bfloat16)).latent_dist.mean
                norm_lat = flux2_bn_normalize(raw_lat, vae)
                denorm_lat = flux2_bn_denormalize(norm_lat, vae)
                recon = vae.decode(denorm_lat.to(torch.bfloat16), return_dict=False)[0].float()
                if backend == "xla":
                    xla_sync()

                all_norm_latents.append(norm_lat.cpu())
                img_01 = (img + 1.0) * 0.5
                rec_01 = ((recon + 1.0) * 0.5).clamp(0.0, 1.0)
                mse_sum += float(torch.mean((img_01 - rec_01) ** 2).item()) * len(batch_np)
                drift = float(
                    torch.abs(img_01.mean(dim=(0, 2, 3)) - rec_01.mean(dim=(0, 2, 3))).max().item()
                )
                ch_drift_max = max(ch_drift_max, drift)

        cat_lat = torch.cat(all_norm_latents, dim=0)
        rf_stats = evaluate_latent_rf_stats(cat_lat, seed=1234)
        mean_mse = mse_sum / max(1, n_total)
        psnr_db = 10.0 * math.log10(1.0 / max(mean_mse, 1e-12))

        stats: dict[str, Any] = {
            "image_source": image_source,
            "num_images": n_total,
            "latent_mean": rf_stats["latent_mean"],
            "latent_std": rf_stats["latent_std"],
            "sim_rf_loss": rf_stats["sim_rf_loss"],
            "recon_psnr_db": psnr_db,
            "max_channel_mean_drift": ch_drift_max,
            "latent_shape": list(cat_lat.shape),
        }
        assert_flux2_vae_health(stats)
        return stats
    finally:
        if vae is not None:
            del vae
        gc.collect()
        if backend == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
