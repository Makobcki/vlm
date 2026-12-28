"""TAEF2 vs FLUX.2 VAE 1024px color saturation and contrast validation gate (RFC Invariant #4).

Verifies that the target TAEF2 revision includes the global-norm fix and does not exhibit
saturation drop or contrast collapse on 1024x1024 images relative to the full FLUX.2 VAE.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class Taef2AuditMetrics:
    """Quantitative color fidelity metrics between TAEF2 and full FLUX.2 VAE."""

    saturation_ratio: float
    contrast_ratio: float
    psnr_db: float
    max_channel_mean_drift: float
    max_channel_std_drift: float
    passed: bool
    reasons: list[str]


def rgb_to_hsv_saturation(rgb_01: np.ndarray) -> np.ndarray:
    """Compute per-pixel HSV saturation S = (max - min) / max for RGB in [0, 1] [..., 3]."""
    c_max = np.max(rgb_01, axis=-1)
    c_min = np.min(rgb_01, axis=-1)
    delta = c_max - c_min
    return np.where(c_max > 1e-6, delta / np.maximum(c_max, 1e-6), 0.0)


def rgb_to_luma(rgb_01: np.ndarray) -> np.ndarray:
    """Compute Rec.709 luminance Y for RGB in [0, 1] [..., 3]."""
    return 0.2126 * rgb_01[..., 0] + 0.7152 * rgb_01[..., 1] + 0.0722 * rgb_01[..., 2]


def evaluate_taef2_pair(
    ref_flux2_rgb: np.ndarray,
    cand_taef2_rgb: np.ndarray,
    min_sat_ratio: float = 0.92,
    max_sat_ratio: float = 1.08,
    min_contrast_ratio: float = 0.92,
    max_contrast_ratio: float = 1.08,
    min_psnr_db: float = 24.0,
    max_channel_drift: float = 0.04,
) -> Taef2AuditMetrics:
    """Evaluate decoded RGB [N, H, W, 3] in [0, 1] from TAEF2 against reference FLUX.2 VAE.

    Args:
        ref_flux2_rgb: Reference images decoded by full FLUX.2 VAE, range [0, 1].
        cand_taef2_rgb: Candidate images decoded by TAEF2, range [0, 1].
        min_sat_ratio: Lower bound on mean HSV saturation ratio (detects washed-out builds).
        max_sat_ratio: Upper bound on mean HSV saturation ratio.
        min_contrast_ratio: Lower bound on RMS luminance contrast ratio.
        max_contrast_ratio: Upper bound on RMS luminance contrast ratio.
        min_psnr_db: Minimum acceptable PSNR in dB.
        max_channel_drift: Max absolute per-channel mean or std drift.

    Returns:
        Taef2AuditMetrics with pass/fail status and explicit failure reasons.
    """
    ref_raw = np.asarray(ref_flux2_rgb, dtype=np.float32)
    cand_raw = np.asarray(cand_taef2_rgb, dtype=np.float32)
    if (
        ref_raw.shape != cand_raw.shape
        or ref_raw.ndim < 3
        or ref_raw.shape[-1] != 3
        or ref_raw.size == 0
    ):
        raise ValueError(
            f"Expected non-empty matching [..., H, W, 3] RGB arrays, "
            f"got {ref_raw.shape} vs {cand_raw.shape}"
        )
    if not (np.all(np.isfinite(ref_raw)) and np.all(np.isfinite(cand_raw))):
        raise ValueError("Input RGB arrays must contain only finite values (found NaN or Inf)")

    ref = np.clip(ref_raw, 0.0, 1.0)
    cand = np.clip(cand_raw, 0.0, 1.0)

    sat_ref = float(np.mean(rgb_to_hsv_saturation(ref)))
    sat_cand = float(np.mean(rgb_to_hsv_saturation(cand)))
    sat_ratio = sat_cand / max(sat_ref, 1e-6)

    luma_ref = rgb_to_luma(ref)
    luma_cand = rgb_to_luma(cand)
    contrast_ratio = float(np.std(luma_cand)) / max(float(np.std(luma_ref)), 1e-6)

    mse = float(np.mean((ref - cand) ** 2))
    psnr_db = 99.0 if mse < 1e-10 else float(10.0 * np.log10(1.0 / mse))

    axes = tuple(range(ref.ndim - 1))
    mean_drift = float(np.max(np.abs(np.mean(cand, axis=axes) - np.mean(ref, axis=axes))))
    std_drift = float(np.max(np.abs(np.std(cand, axis=axes) - np.std(ref, axis=axes))))

    reasons: list[str] = []
    if not (min_sat_ratio <= sat_ratio <= max_sat_ratio):
        reasons.append(
            f"Saturation ratio {sat_ratio:.4f} outside [{min_sat_ratio}, {max_sat_ratio}] "
            "(likely outdated TAEF2 build missing global norm fix)"
        )
    if not (min_contrast_ratio <= contrast_ratio <= max_contrast_ratio):
        reasons.append(
            f"Contrast ratio {contrast_ratio:.4f} outside "
            f"[{min_contrast_ratio}, {max_contrast_ratio}]"
        )
    if psnr_db < min_psnr_db:
        reasons.append(f"PSNR {psnr_db:.2f} dB below threshold {min_psnr_db:.2f} dB")
    if mean_drift > max_channel_drift:
        reasons.append(f"Channel mean drift {mean_drift:.4f} > {max_channel_drift}")
    if std_drift > max_channel_drift:
        reasons.append(f"Channel std drift {std_drift:.4f} > {max_channel_drift}")

    return Taef2AuditMetrics(
        saturation_ratio=sat_ratio,
        contrast_ratio=contrast_ratio,
        psnr_db=psnr_db,
        max_channel_mean_drift=mean_drift,
        max_channel_std_drift=std_drift,
        passed=(len(reasons) == 0),
        reasons=reasons,
    )


def main() -> int:
    """CLI entry point for TAEF2 validation gate."""
    parser = argparse.ArgumentParser(description="Validate TAEF2 saturation/contrast vs FLUX.2 VAE")
    parser.add_argument("--ref-npy", type=Path, help="Reference FLUX.2 VAE decoded RGB .npy [0..1]")
    parser.add_argument("--cand-npy", type=Path, help="Candidate TAEF2 decoded RGB .npy [0..1]")
    parser.add_argument(
        "--self-test", action="store_true", help="Run synthetic pass+fail self-test"
    )
    args = parser.parse_args()

    if args.self_test:
        rng = np.random.default_rng(7)
        ref = rng.uniform(0.05, 0.95, size=(2, 256, 256, 3)).astype(np.float32)
        good = np.clip(ref + rng.normal(0.0, 0.01, size=ref.shape), 0.0, 1.0)
        gray = rgb_to_luma(ref)[..., None]
        desat = np.clip(0.55 * ref + 0.45 * gray, 0.0, 1.0)
        m_good = evaluate_taef2_pair(ref, good)
        m_bad = evaluate_taef2_pair(ref, desat)
        print("GOOD:", json.dumps(asdict(m_good)))
        print("BAD :", json.dumps(asdict(m_bad)))
        return 0 if (m_good.passed and not m_bad.passed) else 1

    if not args.ref_npy or not args.cand_npy:
        parser.error("Provide --ref-npy and --cand-npy, or --self-test")

    metrics = evaluate_taef2_pair(np.load(args.ref_npy), np.load(args.cand_npy))
    print(json.dumps(asdict(metrics), indent=2))
    return 0 if metrics.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
