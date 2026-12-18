"""Pytest suite for U-DiT-0.4B Python bridge, dataset caching, safetensors, guards & TAEF2 gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_dataset_cache import (  # noqa: E402
    ShardSpec,
    apply_flux2_bn_norm,
    assign_bucket,
    generate_ar_buckets,
    write_synthetic_shard,
)
from export_safetensors import (  # noqa: E402
    read_udit_checkpoint,
    safetensors_to_udit,
    udit_to_safetensors,
)
from train_pipeline import validate_stage_invariants  # noqa: E402
from udit_bridge import UDiTEngine  # noqa: E402
from validate_taef2 import evaluate_taef2_pair, rgb_to_luma  # noqa: E402


def _micro_config() -> dict[str, object]:
    return {
        "latent_channels": 32,
        "d_txt": 128,
        "max_text_len": 32,
        "c_conv": 64,
        "conv_expansion": 4,
        "n_enc_conv": 2,
        "n_dec_conv": 2,
        "d_model": 128,
        "n_heads": 2,
        "d_head": 64,
        "d_ffn": 256,
        "n_dit_blocks": 6,
        "n_text_refiner": 1,
        "d_dino": 64,
        "d_teacher": 128,
        "target_height": 64,
        "target_width": 64,
        "precision": "fp8",
        "grad_checkpoint_dit": False,
        "stage": 1,
    }


def test_ar_bucketing_and_flux2_bn_roundtrip() -> None:
    """Verify 32px-divisible 1:3..3:1 AR buckets and exact FLUX.2 128ch BN roundtrip."""
    buckets = generate_ar_buckets(1024, step=32)
    assert (1024, 1024) in buckets
    for h, w in buckets:
        assert h % 32 == 0 and w % 32 == 0
        assert (1.0 / 3.0) - 1e-6 <= (w / h) <= 3.0 + 1e-6

    bh, bw = assign_bucket(1920, 1080, buckets)
    assert bw > bh and bh % 32 == 0 and bw % 32 == 0

    rng = np.random.default_rng(1)
    lat = rng.standard_normal((32, 16, 16)).astype(np.float32)
    mean = rng.normal(0.0, 0.3, size=(128,)).astype(np.float32)
    var = rng.uniform(0.5, 2.0, size=(128,)).astype(np.float32)
    normed = apply_flux2_bn_norm(lat, mean, var, inverse=False)
    rec = apply_flux2_bn_norm(normed, mean, var, inverse=True)
    assert np.allclose(rec, lat, atol=1e-5)


def test_stage_invariant_guards() -> None:
    """Verify RFC Invariant #1 (Stage 1 warmup cap) and Invariant #5 (teacher license gate)."""
    cfg1 = json.loads((ROOT / "config" / "stage1_warmup_256.json").read_text())
    validate_stage_invariants(cfg1, 5000)
    with pytest.raises(ValueError, match="Invariant #1"):
        validate_stage_invariants(cfg1, 50000)

    cfg3 = json.loads((ROOT / "config" / "stage3_highres_distill_1024.json").read_text())
    validate_stage_invariants(cfg3, 1000)
    cfg3_unverified = dict(cfg3, teacher_license_confirmed=False)
    with pytest.raises(ValueError, match="Invariant #5"):
        validate_stage_invariants(cfg3_unverified, 1000)


def test_taef2_validation_gate() -> None:
    """Verify RFC Invariant #4 catches desaturated TAEF2 revisions and passes calibrated ones."""
    rng = np.random.default_rng(99)
    ref = rng.uniform(0.05, 0.95, size=(2, 128, 128, 3)).astype(np.float32)
    good = np.clip(ref + rng.normal(0.0, 0.008, size=ref.shape), 0.0, 1.0)
    gray = rgb_to_luma(ref)[..., None]
    desaturated = np.clip(0.55 * ref + 0.45 * gray, 0.0, 1.0)

    m_good = evaluate_taef2_pair(ref, good)
    assert m_good.passed, m_good.reasons

    m_bad = evaluate_taef2_pair(ref, desaturated)
    assert not m_bad.passed
    assert any("Saturation ratio" in r for r in m_bad.reasons)


def test_cuda_bridge_shard_training_and_safetensors_roundtrip(tmp_path: Path) -> None:
    """End-to-end test: Python .uditshard -> CUDA sm_120f train -> .udit <-> .safetensors."""
    shard_path = write_synthetic_shard(
        tmp_path / "demo.uditshard",
        ShardSpec(
            num_samples=4,
            latent_c=32,
            height=64,
            width=64,
            text_len=16,
            d_txt=128,
            d_dino=64,
        ),
    )

    cfg = _micro_config()
    with UDiTEngine(config=cfg, allocate_train_state=True, allocate_aux_heads=True) as eng:
        assert eng.verify_zero_init()
        b = eng.get_budget()
        assert b.backbone_total > 0 and b.aux_train_heads > 0

        m1 = eng.train_shard_step(shard_path, start_idx=0, batch_size=2, step_idx=1)
        assert np.isfinite(m1.total_loss) and m1.rf_loss > 0.0 and m1.repa_loss > 0.0

        # Export backbone-only .udit -> .safetensors -> .udit and reload
        udit_a = tmp_path / "model_a.udit"
        st_path = tmp_path / "model.safetensors"
        udit_b = tmp_path / "model_b.udit"

        eng.save_checkpoint(udit_a, use_ema=False, include_aux=False)
        stats = udit_to_safetensors(udit_a, st_path, strip_aux=True)
        assert stats["total_params"] == b.backbone_total

        cfg_loaded, tensors_a = read_udit_checkpoint(udit_a)
        safetensors_to_udit(st_path, udit_b, cfg_loaded)
        eng.load_checkpoint(udit_b)

        # Verify 4-NFE Euler sampling via ctypes bridge
        rng = np.random.default_rng(7)
        txt = rng.standard_normal((1, 16, 128)).astype(np.float32) * 0.2
        mask = np.ones((1, 16), dtype=np.uint8)
        lat = eng.sample_euler(txt, mask, height=64, width=64, nfe_steps=4, shift_alpha=3.0)
        assert lat.shape == (1, 32, 8, 8) and np.all(np.isfinite(lat))
        assert all(not k.startswith("aux.") for k in tensors_a)
