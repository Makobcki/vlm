"""Automatic Hugging Face Hub discovery, caching, and FLUX.2 VAE `vae.bn` verification."""

from __future__ import annotations

import gc
import io
import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
from PIL import Image

from .bucketing import smart_crop_resize
from .config import PipelineConfig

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
        """Deserialize manifest from a JSON dict."""
        return cls(
            flux2_vae=ResolvedModel(**data["flux2_vae"]),
            text_encoder=ResolvedModel(**data["text_encoder"]),
            dino=ResolvedModel(**data["dino"]),
        )

    def save(self, path: str | Path) -> Path:
        """Save manifest atomically to disk."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> ModelsManifest:
        """Load manifest from disk."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                f"Models manifest not found at {p}. "
                "Run `uv run python scripts/setup_models.py` first."
            )
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


def _repo_has_required_files(
    siblings: list[str],
    subfolder: str | None,
    required_files: list[str],
) -> bool:
    """Return True if all required files exist under optional subfolder."""
    sibling_set = set(siblings)
    prefix = f"{subfolder.strip('/')}/" if subfolder else ""
    for req in required_files:
        if f"{prefix}{req}" not in sibling_set:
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
            return repo_id, sha, resolved_sub, gated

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
            return repo_id, sha, resolved_sub, gated

    raise RuntimeError(f"Could not find an accessible Hugging Face repository for role '{role}'.")


def setup_and_cache_models(
    cfg: PipelineConfig,
    download: bool = True,
    max_download_workers: int = 16,
) -> ModelsManifest:
    """Discover, verify, and cache FLUX.2 VAE, Qwen3.5-0.8B, and DINOv3-Small in parallel."""
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    models_cfg = cfg.raw.get("models", {})
    dl_workers = max(1, int(max_download_workers))

    def _resolve_and_download_vae() -> ResolvedModel:
        api = HfApi(token=cfg.env.hf_token)
        vae_cfg = models_cfg.get("flux2_vae", {})
        vae_repo, vae_sha, vae_sub, vae_gated = _discover_candidate_repo(
            api=api,
            role="flux2_vae",
            primary_repo=str(vae_cfg.get("primary_repo", "black-forest-labs/FLUX.2-klein-4B")),
            fallback_repos=list(vae_cfg.get("fallback_repos", ["Comfy-Org/Flux-2-Klein-4B"])),
            search_query=str(vae_cfg.get("search_query", "AutoencoderKLFlux2")),
            token=cfg.env.hf_token,
            subfolder=vae_cfg.get("subfolder", "vae"),
            required_files=list(
                vae_cfg.get(
                    "required_files",
                    ["config.json", "diffusion_pytorch_model.safetensors"],
                )
            ),
        )
        vae_local = vae_repo
        if download:
            allow_patterns = [f"{vae_sub}/*"] if vae_sub else ["config.json", "*.safetensors"]
            vae_local = snapshot_download(
                repo_id=vae_repo,
                revision=vae_sha,
                allow_patterns=allow_patterns,
                token=cfg.env.hf_token,
                max_workers=dl_workers,
            )
        return ResolvedModel(
            role="flux2_vae",
            repo_id=vae_repo,
            revision=vae_sha,
            subfolder=vae_sub,
            local_dir=str(vae_local),
            gated=vae_gated,
        )

    def _resolve_and_download_text() -> ResolvedModel:
        api = HfApi(token=cfg.env.hf_token)
        txt_cfg = models_cfg.get("text_encoder", {})
        txt_repo, txt_sha, _, txt_gated = _discover_candidate_repo(
            api=api,
            role="text_encoder",
            primary_repo=str(txt_cfg.get("primary_repo", "Qwen/Qwen3.5-0.8B")),
            fallback_repos=list(txt_cfg.get("fallback_repos", ["Qwen/Qwen3.5-0.8B-Base"])),
            search_query=str(txt_cfg.get("search_query", "Qwen3.5-0.8B")),
            token=cfg.env.hf_token,
            subfolder=None,
            required_files=["config.json", "tokenizer.json"],
        )
        txt_local = txt_repo
        if download:
            txt_local = snapshot_download(
                repo_id=txt_repo,
                revision=txt_sha,
                allow_patterns=[
                    "config.json",
                    "tokenizer*",
                    "vocab*",
                    "merges.txt",
                    "chat_template*",
                    "special_tokens_map.json",
                    "*.safetensors",
                    "*.safetensors.index.json",
                ],
                token=cfg.env.hf_token,
                max_workers=dl_workers,
            )
        return ResolvedModel(
            role="text_encoder",
            repo_id=txt_repo,
            revision=txt_sha,
            subfolder=None,
            local_dir=str(txt_local),
            gated=txt_gated,
        )

    def _resolve_and_download_dino() -> ResolvedModel:
        api = HfApi(token=cfg.env.hf_token)
        dino_cfg = models_cfg.get("dino", {})
        dino_repo, dino_sha, _, dino_gated = _discover_candidate_repo(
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
            subfolder=None,
            required_files=["config.json", "model.safetensors"],
        )
        dino_local = dino_repo
        if download:
            dino_local = snapshot_download(
                repo_id=dino_repo,
                revision=dino_sha,
                allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"],
                token=cfg.env.hf_token,
                max_workers=dl_workers,
            )
        return ResolvedModel(
            role="dino",
            repo_id=dino_repo,
            revision=dino_sha,
            subfolder=None,
            local_dir=str(dino_local),
            timm_model_name=str(
                dino_cfg.get("timm_model_name", "vit_small_patch16_dinov3.lvd1689m")
            ),
            gated=dino_gated,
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
    manifest.save(cfg.models_manifest_path)
    return manifest


def load_real_verification_images(
    cfg: PipelineConfig | None = None,
    num_images: int = 16,
    resolution: int = 512,
    parquet_path: Path | None = None,
) -> tuple[np.ndarray, str]:
    """Load `num_images` real RGB images [N, H, W, 3] for FLUX.2 VAE `vae.bn` calibration checks.

    Priority:
      1. Explicit `parquet_path` if supplied.
      2. Zero-disk HF HTTP stream from `BLIP3o/BLIP3o-Pretrain-JourneyDB` (16 real arts in RAM).
      3. Local `datasets/flickr8k/validation.parquet` if present in workspace.
    """
    collected: list[np.ndarray] = []

    def _from_parquet(p: Path) -> list[np.ndarray]:
        import pyarrow.parquet as pq

        out: list[np.ndarray] = []
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=64, columns=["image"]):
            for cell in batch.column("image").to_pylist():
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

    if parquet_path is not None and parquet_path.is_file():
        collected = _from_parquet(parquet_path)
        if collected:
            return np.stack(collected, axis=0), f"parquet:{parquet_path}"

    # Stream real high-res illustrations directly via zero-disk HTTP Range stream
    if cfg is not None:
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
            for sample in stream:
                with Image.open(io.BytesIO(sample.raw_bytes)) as im:
                    arr = smart_crop_resize(im.convert("RGB"), resolution, resolution)
                    collected.append(arr)
                if len(collected) >= num_images:
                    return np.stack(collected, axis=0), "hf_stream:BLIP3o/BLIP3o-Pretrain-JourneyDB"
        except Exception as exc:
            logger.warning(
                "HF real-image verification stream unavailable (%s); trying fallback.", exc
            )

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

    use_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    vae_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if manifest.flux2_vae.subfolder:
        vae_kwargs["subfolder"] = manifest.flux2_vae.subfolder
    vae = AutoencoderKLFlux2.from_pretrained(manifest.flux2_vae.local_dir, **vae_kwargs).eval()
    vae.to(use_device)

    all_norm_latents: list[torch.Tensor] = []
    mse_sum = 0.0
    ch_drift_max = 0.0
    n_total = int(rgb_u8.shape[0])

    try:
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
        del vae
        gc.collect()
        if use_device == "cuda":
            torch.cuda.empty_cache()
