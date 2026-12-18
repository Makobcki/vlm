"""Frozen DINOv3-Small IncrementalPCA (D_dino -> 64) artifact management and projection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import IncrementalPCA

logger = logging.getLogger(__name__)


@dataclass
class FrozenDinoPCA:
    """Frozen linear PCA projection matrix loaded from dino_pca.pt."""

    mean: torch.Tensor  # [D_in] float32
    components: torch.Tensor  # [D_out, D_in] float32
    explained_variance_ratio: torch.Tensor  # [D_out] float32
    d_in: int
    d_out: int
    n_images: int
    n_patches: int
    model_id: str

    def project(self, features: torch.Tensor) -> torch.Tensor:
        """Project DINOv3 spatial patch features [..., D_in] -> [..., D_out] in float32.

        Args:
            features: Tensor whose last dimension equals self.d_in (e.g., [B, H/16, W/16, 384]).

        Returns:
            Projected tensor [..., D_out] on the same device as `features`.
        """
        if features.shape[-1] != self.d_in:
            raise ValueError(
                f"DINO feature dim mismatch: got {features.shape[-1]}, expected {self.d_in}"
            )
        mean = self.mean.to(device=features.device, dtype=torch.float32)
        comp_t = self.components.to(device=features.device, dtype=torch.float32).t()
        return torch.matmul(features.float() - mean, comp_t)

    def save(self, path: str | Path) -> Path:
        """Persist frozen PCA artifact atomically as dino_pca.pt."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mean": self.mean.detach().cpu().float(),
            "components": self.components.detach().cpu().float(),
            "explained_variance_ratio": self.explained_variance_ratio.detach().cpu().float(),
            "d_in": int(self.d_in),
            "d_out": int(self.d_out),
            "n_images": int(self.n_images),
            "n_patches": int(self.n_patches),
            "model_id": str(self.model_id),
        }
        tmp = out.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> FrozenDinoPCA:
        """Load frozen dino_pca.pt; raises FileNotFoundError if missing."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                f"Required frozen PCA matrix not found at {p}. "
                "Run `uv run python scripts/fit_pca.py` before starting the main pipeline."
            )
        data: dict[str, Any] = torch.load(p, map_location="cpu", weights_only=True)
        mean = data["mean"].float()
        components = data["components"].float()
        evr = data["explained_variance_ratio"].float()
        d_out, d_in = int(components.shape[0]), int(components.shape[1])
        return cls(
            mean=mean,
            components=components,
            explained_variance_ratio=evr,
            d_in=d_in,
            d_out=d_out,
            n_images=int(data.get("n_images", 0)),
            n_patches=int(data.get("n_patches", 0)),
            model_id=str(data.get("model_id", "")),
        )


def require_dino_pca(path: str | Path) -> FrozenDinoPCA:
    """Hard guard ensuring dino_pca.pt exists and has valid shape before pipeline execution."""
    pca = FrozenDinoPCA.load(path)
    if pca.d_out != 64:
        logger.warning(
            "Loaded dino_pca.pt with d_out=%d (standard U-DiT contract is 64)", pca.d_out
        )
    if not torch.isfinite(pca.mean).all() or not torch.isfinite(pca.components).all():
        raise ValueError(f"Corrupted non-finite values in {path}")
    return pca


class StreamingDinoPCABuilder:
    """Incrementally fits a 64-component PCA over DINOv3 patch vectors using bounded RAM."""

    def __init__(
        self,
        n_components: int = 64,
        fit_batch_patches: int = 4096,
        model_id: str = "timm/vit_small_patch16_dinov3.lvd1689m",
    ) -> None:
        self.n_components = n_components
        self.fit_batch_patches = max(fit_batch_patches, n_components * 2)
        self.model_id = model_id
        self._ipca = IncrementalPCA(n_components=n_components)
        self._buffer: list[np.ndarray] = []
        self._buffered_rows = 0
        self.n_images = 0
        self.n_patches = 0
        self.d_in: int | None = None

    def add_patches(self, patches: np.ndarray, n_images: int) -> None:
        """Feed a [M, D_dino] float32 array of sampled patch embeddings."""
        arr = np.ascontiguousarray(patches, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return
        if self.d_in is None:
            self.d_in = int(arr.shape[1])
        elif arr.shape[1] != self.d_in:
            raise ValueError(f"Inconsistent patch dim: got {arr.shape[1]}, expected {self.d_in}")

        self._buffer.append(arr)
        self._buffered_rows += int(arr.shape[0])
        self.n_images += int(n_images)
        self.n_patches += int(arr.shape[0])

        if self._buffered_rows >= self.fit_batch_patches:
            self._flush(force=False)

    def _flush(self, force: bool) -> None:
        if not self._buffer:
            return
        if not force and self._buffered_rows < self.fit_batch_patches:
            return
        batch = np.concatenate(self._buffer, axis=0)
        if batch.shape[0] < self.n_components:
            if not force:
                return
            raise ValueError(
                f"Cannot fit {self.n_components}-component PCA on only {batch.shape[0]} patches."
            )
        self._ipca.partial_fit(batch)
        self._buffer.clear()
        self._buffered_rows = 0

    def finalize(self) -> FrozenDinoPCA:
        """Finalize IncrementalPCA fit and return FrozenDinoPCA."""
        if self._buffered_rows >= self.n_components:
            self._flush(force=True)
        elif self._buffered_rows > 0 and not hasattr(self._ipca, "components_"):
            raise ValueError(
                f"Insufficient patches ({self._buffered_rows}) "
                f"to fit {self.n_components} components."
            )

        if not hasattr(self._ipca, "components_"):
            raise RuntimeError("No patches were fitted to StreamingDinoPCABuilder.")

        assert self.d_in is not None
        return FrozenDinoPCA(
            mean=torch.from_numpy(self._ipca.mean_.astype(np.float32)),
            components=torch.from_numpy(self._ipca.components_.astype(np.float32)),
            explained_variance_ratio=torch.from_numpy(
                self._ipca.explained_variance_ratio_.astype(np.float32)
            ),
            d_in=self.d_in,
            d_out=self.n_components,
            n_images=self.n_images,
            n_patches=self.n_patches,
            model_id=self.model_id,
        )
