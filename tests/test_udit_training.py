"""Unit and loopback integration tests for the 8GB U-DiT-0.4B trainer and LAN RAM server."""

from __future__ import annotations

import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import requests
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from fp8_pipeline.fp8 import quantize_fp8_e4m3fn  # noqa: E402
from fp8_pipeline.packing import EncodedSample, pack_samples_to_bytesio  # noqa: E402
from ram_server import RAMShardServer  # noqa: E402
from udit_train.checkpointing import (  # noqa: E402
    find_latest_checkpoint,
    load_training_checkpoint,
    save_training_checkpoint,
)
from udit_train.ema import DualCPUEMA  # noqa: E402
from udit_train.lan_dataset import (  # noqa: E402
    FP8BatchIterableDataset,
    dequantize_batch_on_gpu,
)
from udit_train.model import (  # noqa: E402
    UDiTConfig,
    UDiTModel,
    compute_3d_mrope_cos_sin,
    compute_masked_repa_loss,
    compute_weighted_rf_loss,
)
from udit_train.optimizers import (  # noqa: E402
    BF16Muon,
    HybridOptimizer,
    stochastic_round_fp32_to_bf16,
)
from udit_train.schedules import (  # noqa: E402
    WSDSchedule,
    sample_stratified_logit_normal_t,
    shift_timesteps,
)
from udit_train.wire import BucketShufflePool, CompactFP8Sample  # noqa: E402


def test_canonical_udit_04b_budget_and_zero_init() -> None:
    """Verify canonical PyTorch U-DiT-0.4B matches exact 390,220,416 backbone & zero-init."""
    with torch.device("meta"):
        model_meta = UDiTModel(UDiTConfig())
    budget = model_meta.audit_parameter_budget()

    assert budget["stem_and_out"] == 1_181_824
    assert budget["down_up_skip"] == 4_723_200
    assert budget["convnext_enc_dec"] == 34_029_568
    assert budget["core_dit"] == 313_803_776
    assert budget["text_branch"] == 26_255_360
    assert budget["conditioning"] == 10_226_688
    assert budget["backbone_total"] == 390_220_416
    assert budget["muon_params"] == 373_817_344
    assert budget["adamw_backbone_params"] == 16_403_072
    assert budget["mask_token"] == 1_024
    assert budget["aux_repa"] > 0

    micro = UDiTModel(UDiTConfig.micro_test())
    assert micro.verify_zero_init()


def test_token_masking_mrope_uskip_rf_and_repa_nonsquare_640x416() -> None:
    """Verify Token Masking, 3D-mRoPE coordinate preservation, U-Skips, RF & REPA on 640x416."""
    torch.manual_seed(7)
    cfg = UDiTConfig.micro_test()
    cfg.rope_base_grid = 16
    model = UDiTModel(cfg)
    model.train()

    bs = 2
    h, w = 640, 416
    h8, w8 = h // 8, w // 8
    h16, w16 = h // 16, w // 16
    h32, w32 = h // 32, w // 32
    n_img = h32 * w32  # 20 * 13 = 260
    seq_len = 12

    x_t = torch.randn(bs, 32, h8, w8)
    t = torch.rand(bs)
    txt = torch.randn(bs, seq_len, cfg.d_txt)
    txt_mask = torch.ones(bs, seq_len, dtype=torch.uint8)
    txt_mask[0, 9:] = 0  # ragged right-padding

    # 1. Backward compatibility when mask_ratio == 0.0
    out_full = model(x_t, t, txt, txt_mask, mask_ratio=0.0, run_repa=True)
    assert out_full.v_pred.shape == (bs, 32, h8, w8)
    assert out_full.vis_mask_32.shape == (bs, h32, w32)
    assert bool(out_full.vis_mask_32.all().item())
    assert out_full.visible_indices is None
    assert out_full.repa_pred is not None
    assert out_full.repa_pred.shape == (bs, n_img, 2, 2, cfg.d_dino)

    # mask_token receives NO gradient when unmasked
    out_full.v_pred.pow(2).mean().backward()
    assert model.mask_token.grad is None
    model.zero_grad(set_to_none=True)

    # 2. Token masking (mask_ratio=0.75) on non-square 640x416
    gen = torch.Generator().manual_seed(123)
    out_m = model(x_t, t, txt, txt_mask, mask_ratio=0.75, run_repa=True, mask_generator=gen)
    expected_n_vis = max(1, int(round(n_img * 0.25)))
    assert out_m.visible_indices is not None
    assert out_m.visible_indices.shape == (bs, expected_n_vis)
    assert out_m.vis_mask_32.shape == (bs, h32, w32)
    assert out_m.vis_mask_32.sum(dim=(1, 2)).tolist() == [expected_n_vis, expected_n_vis]
    assert out_m.repa_pred is not None
    assert out_m.repa_pred.shape == (bs, expected_n_vis, 2, 2, cfg.d_dino)
    # Different independent permutations across batch samples
    assert not torch.equal(out_m.visible_indices[0], out_m.visible_indices[1])

    # 3. Exact 3D-mRoPE coordinate preservation for visible tokens vs unmasked grid slice
    cos_full, sin_full = compute_3d_mrope_cos_sin(
        txt_mask, bs, seq_len, h32, w32, rope_scaling="ntk", base_grid=16, device=x_t.device
    )
    cos_mask, sin_mask = compute_3d_mrope_cos_sin(
        txt_mask,
        bs,
        seq_len,
        h32,
        w32,
        rope_scaling="ntk",
        base_grid=16,
        visible_indices=out_m.visible_indices,
        device=x_t.device,
    )
    assert torch.allclose(cos_mask[:, :, :seq_len, :], cos_full[:, :, :seq_len, :], atol=1e-6)
    assert torch.allclose(sin_mask[:, :, :seq_len, :], sin_full[:, :, :seq_len, :], atol=1e-6)
    for bi in range(bs):
        v_pos = seq_len + out_m.visible_indices[bi]
        assert torch.allclose(cos_mask[bi, 0, seq_len:, :], cos_full[bi, 0, v_pos, :], atol=1e-6)
        assert torch.allclose(sin_mask[bi, 0, seq_len:, :], sin_full[bi, 0, v_pos, :], atol=1e-6)

    # 4. Weighted RF loss (1.0 visible, 0.1 masked) exact numerical formula
    pred_dummy = torch.zeros(bs, 32, h8, w8)
    tgt_dummy = torch.ones(bs, 32, h8, w8)
    # Make masked cells have error 2.0 (sq_err = 4.0) and visible cells error 1.0 (sq_err = 1.0)
    mask_8 = out_m.vis_mask_32.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2).unsqueeze(1)
    tgt_dummy = torch.where(mask_8, torch.ones_like(tgt_dummy), torch.full_like(tgt_dummy, 2.0))
    rf_val = compute_weighted_rf_loss(pred_dummy, tgt_dummy, out_m.vis_mask_32, 0.1)
    n_vis_cells = int(mask_8.sum().item())
    n_msk_cells = int((~mask_8).sum().item())
    expected_rf = (1.0 * 1.0 * n_vis_cells + 0.1 * 4.0 * n_msk_cells) / (
        1.0 * n_vis_cells + 0.1 * n_msk_cells
    )
    assert rf_val.item() == pytest.approx(expected_rf, rel=1e-5)

    # 5. Masked REPA-64 2x2 patch correspondence + invariance to masked DINO patches
    dino_target = torch.randn(bs, h16, w16, cfg.d_dino)
    repa_loss_a = compute_masked_repa_loss(out_m.repa_pred, dino_target, out_m.visible_indices)
    # Mutate ONLY masked 2x2 DINO patches -> loss must remain bit-identical
    dino_mutated = dino_target.clone()
    for bi in range(bs):
        for iy in range(h32):
            for ix in range(w32):
                if not bool(out_m.vis_mask_32[bi, iy, ix].item()):
                    dino_mutated[bi, 2 * iy : 2 * iy + 2, 2 * ix : 2 * ix + 2, :] += 100.0
    repa_loss_b = compute_masked_repa_loss(out_m.repa_pred, dino_mutated, out_m.visible_indices)
    assert repa_loss_a.item() == pytest.approx(repa_loss_b.item(), abs=1e-6)

    # Perfect match -> 0.0; negated -> 2.0
    exact_patches = (
        dino_target.view(bs, h32, 2, w32, 2, cfg.d_dino)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(bs, n_img, 2, 2, cfg.d_dino)
    )
    gather_i = out_m.visible_indices.view(bs, expected_n_vis, 1, 1, 1).expand(
        bs, expected_n_vis, 2, 2, cfg.d_dino
    )
    exact_vis = torch.gather(exact_patches, dim=1, index=gather_i)
    assert compute_masked_repa_loss(exact_vis, dino_target, out_m.visible_indices).item() == (
        pytest.approx(0.0, abs=1e-5)
    )
    assert compute_masked_repa_loss(-exact_vis, dino_target, out_m.visible_indices).item() == (
        pytest.approx(2.0, abs=1e-5)
    )

    # 6. Backward flows through mask_token and uskip_gates
    loss = (
        compute_weighted_rf_loss(
            out_m.v_pred, torch.randn_like(out_m.v_pred), out_m.vis_mask_32, 0.1
        )
        + 0.5 * repa_loss_a
    )
    loss.backward()
    assert model.repa_head is not None
    assert model.repa_head.fc2.weight.grad is not None
    assert model.repa_head.fc2.weight.grad.abs().sum().item() > 0.0
    # After step 0 (when out_conv is non-zero), gradients flow into mask_token and all uskip_gates
    with torch.no_grad():
        model.out_conv.weight.normal_(0.0, 0.02)
    model.zero_grad(set_to_none=True)
    out_m2 = model(x_t, t, txt, txt_mask, mask_ratio=0.75, run_repa=True)
    out_m2.v_pred.pow(2).mean().backward()
    assert model.mask_token.grad is not None and model.mask_token.grad.abs().sum().item() > 0.0
    for g in model.uskip_gates:
        assert g.grad is not None and g.grad.abs().sum().item() > 0.0


def test_bf16_stochastic_rounding_statistics_and_muon() -> None:
    """1000 updates of +-1e-5 to BF16 1.0 must drift ~+-1e-2 (naive BF16 gives exact 0.0)."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    n = 4096
    delta = 1e-5
    steps = 1000

    # Baseline naive BF16 addition stalls completely
    naive = torch.ones(n, dtype=torch.bfloat16)
    for _ in range(steps):
        naive = (naive.float() + delta).to(torch.bfloat16)
    assert (naive.float() - 1.0).abs().max().item() == 0.0

    # Stochastic rounding tracks true cumulative shift ~+0.01 and ~-0.01
    pos = torch.ones(n, dtype=torch.bfloat16)
    neg = torch.ones(n, dtype=torch.bfloat16)
    for _ in range(steps):
        pos = stochastic_round_fp32_to_bf16(pos.float() + delta, generator=gen)
        neg = stochastic_round_fp32_to_bf16(neg.float() - delta, generator=gen)

    pos_shift = float((pos.float() - 1.0).mean().item())
    neg_shift = float((neg.float() - 1.0).mean().item())
    assert 0.008 <= pos_shift <= 0.012, f"Unexpected positive SR shift: {pos_shift}"
    assert -0.012 <= neg_shift <= -0.008, f"Unexpected negative SR shift: {neg_shift}"

    # BF16Muon works in both fp32_master_weights=False (8GB) and True (Colab) modes
    for fp32_master in (False, True):
        torch.manual_seed(42)
        w = torch.nn.Parameter(torch.randn(192, 64, dtype=torch.bfloat16))
        w_init = w.detach().float().clone()
        opt = BF16Muon(
            [{"params": [w], "weight_decay": 0.01, "muon_num_slices": 3}],
            lr=1e-3,
            momentum=0.95,
            ns_steps=5,
            fp32_master_weights=fp32_master,
        )
        for _ in range(5):
            w.grad = torch.randn_like(w) * 0.1
            opt.step()
        state = opt.state[w]
        if fp32_master:
            assert state["momentum_buffer"].dtype == torch.float32
            assert "master_param" in state
        else:
            assert state["momentum_buffer"].dtype == torch.bfloat16
            assert "master_param" not in state
        assert (w.detach().float() - w_init).abs().mean().item() > 1e-5


def test_dual_cpu_ema_wsd_and_atomic_checkpoint_resume(tmp_path: Path) -> None:
    """Verify DualCPUEMA, WSD schedule, stratified t shift, and atomic save/resume/init-from."""
    # 1. WSD schedule: warmup -> stable -> linear decay
    wsd = WSDSchedule(warmup_steps=10, decay_steps=0, decay_start_step=None, min_lr_ratio=0.1)
    assert wsd.lr_scale(0) == pytest.approx(0.1)
    assert wsd.lr_scale(9) == pytest.approx(1.0)
    assert wsd.lr_scale(5000) == pytest.approx(1.0)
    wsd.start_decay(at_step=100, decay_steps=100)
    assert wsd.lr_scale(100) == pytest.approx(1.0)
    assert wsd.lr_scale(150) == pytest.approx(0.55)
    assert wsd.lr_scale(200) == pytest.approx(0.1)
    assert wsd.lr_scale(300) == pytest.approx(0.1)

    # Stratified logit-normal shifted sampling
    t_s = sample_stratified_logit_normal_t(16, shift_alpha=2.0)
    assert t_s.shape == (16,) and bool(((t_s > 0.0) & (t_s < 1.0)).all().item())
    assert float(shift_timesteps(torch.tensor(0.5), 2.0).item()) == pytest.approx(2.0 / 3.0)

    # 2. DualCPUEMA update cadence and exact weight swap roundtrip
    model = UDiTModel(UDiTConfig.micro_test()).to(dtype=torch.bfloat16)
    ema = DualCPUEMA(
        model, decays=(0.999, 0.9997), update_every=3, dtype=torch.float32, use_warmup=False
    )

    assert ema.maybe_update(model, step=1) is True  # always updates step 1
    assert ema.maybe_update(model, step=2) is False
    assert ema.maybe_update(model, step=3) is False
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05)
    assert ema.maybe_update(model, step=4) is True

    # fast EMA tracks closer to live weights than slow EMA
    ref_name = "stem_conv.weight"
    live_before = dict(model.named_parameters())[ref_name].detach().clone()
    diff_fast = (ema.fast[ref_name] - live_before.float()).abs().mean().item()
    diff_slow = (ema.slow[ref_name] - live_before.float()).abs().mean().item()
    assert diff_fast < diff_slow

    with ema.swap_to_model(model, which="fast"):
        swapped = dict(model.named_parameters())[ref_name].detach().clone()
        assert torch.allclose(swapped.float(), ema.fast[ref_name], atol=1e-2)
    live_after = dict(model.named_parameters())[ref_name].detach().clone()
    assert torch.equal(live_before, live_after)

    # 3. Atomic save, rotation (keep_last_k=2), full resume, and --init-from
    opt = HybridOptimizer(model, fp32_master_weights=False, use_8bit_adamw=False)
    ckpt_dir = tmp_path / "ckpts"
    for s in (10, 20, 30):
        save_training_checkpoint(
            ckpt_dir,
            model,
            opt,
            ema,
            wsd,
            step=s,
            seen_images=s * 4,
            config={"test": True},
            keep_last_k=2,
        )
    kept = sorted(p.name for p in ckpt_dir.glob("ckpt_step_*.pt"))
    assert kept == ["ckpt_step_000020.pt", "ckpt_step_000030.pt"]
    kept_ema = sorted(p.name for p in ckpt_dir.glob("ema_step_*.pt"))
    assert kept_ema == ["ema_step_000020.pt", "ema_step_000030.pt"]

    latest = find_latest_checkpoint(ckpt_dir)
    assert latest is not None and latest.name == "ckpt_step_000030.pt"

    model2 = UDiTModel(UDiTConfig.micro_test()).to(dtype=torch.bfloat16)
    opt2 = HybridOptimizer(model2, fp32_master_weights=False, use_8bit_adamw=False)
    ema2 = DualCPUEMA(model2, decays=(0.999, 0.9997), update_every=3)
    wsd2 = WSDSchedule()
    state = load_training_checkpoint(latest, model2, optimizer=opt2, ema=ema2, wsd=wsd2)
    assert state["step"] == 30
    assert state["seen_images"] == 120
    assert wsd2.decay_start_step == 100
    assert torch.equal(
        dict(model.named_parameters())[ref_name], dict(model2.named_parameters())[ref_name]
    )

    model3 = UDiTModel(UDiTConfig.micro_test()).to(dtype=torch.bfloat16)
    ema3 = DualCPUEMA(model3)
    init_state = load_training_checkpoint(latest, model3, ema=ema3, init_from_only=True)
    assert init_state["step"] == 0 and init_state["seen_images"] == 0


def _write_synthetic_fp8_tar(out_path: Path, buckets: list[tuple[int, int]], per_bucket: int):
    samples: list[EncodedSample] = []
    idx = 0
    for bh, bw in buckets:
        h8, w8 = bh // 8, bw // 8
        h16, w16 = bh // 16, bw // 16
        for _ in range(per_bucket):
            l_real = 4 + (idx % 9)  # varying text length for dynamic padding test
            lat = torch.randn((32, h8, w8), dtype=torch.float32)
            dino = torch.randn((h16, w16, 64), dtype=torch.float32)
            txt = torch.randn((l_real, 1024), dtype=torch.float32)
            samples.append(
                EncodedSample(
                    sample_uid=f"uid_{idx}",
                    sample_key=f"k_{idx}",
                    orig_id=f"orig_{idx}",
                    source="synthetic",
                    pool="base",
                    resolution_tier=512,
                    bucket_hw=(bh, bw),
                    rating="g",
                    year=2025,
                    quality_tag="masterpiece",
                    original_caption=f"cap {idx}",
                    formatted_caption=f"cap {idx}",
                    caption_len=l_real,
                    latent=quantize_fp8_e4m3fn(lat),
                    dino_pca=quantize_fp8_e4m3fn(dino),
                    text_emb=quantize_fp8_e4m3fn(txt),
                )
            )
            idx += 1

    packed = pack_samples_to_bytesio(
        samples=samples,
        shard_name=out_path.name,
        pool="base",
        resolution_tier=512,
        shuffle_seed=42,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(packed.tar_buffer.getvalue())
    packed.tar_buffer.close()


def test_ram_server_loopback_and_backpressure(tmp_path: Path) -> None:
    """Loopback integration test: RAMShardServer -> FP8BatchIterableDataset(source='lan')."""
    shard_dir = tmp_path / "shards_512"
    _write_synthetic_fp8_tar(
        shard_dir / "shard_000.tar",
        buckets=[(512, 512), (640, 416)],
        per_bucket=6,
    )

    # 1. Verify RAMShardServer HTTP /health, 503 warmup, homogeneous buckets & FP8 roundtrip
    server = RAMShardServer(
        source="local_dir",
        local_dir=tmp_path,
        resolution=512,
        host="127.0.0.1",
        port=0,
        max_ram_gb=0.05,
        min_warmup_samples=1_000_000,  # exceeds RAM cap so 503 stays deterministic
        bwlimit=None,
        seed=7,
    )
    server.start(background=True)
    try:
        # Before warmup finishes, /batch must return 503 Retry-After: 1
        r_warm = requests.get(f"{server.url}/batch?bs=2&res=512", timeout=3.0)
        assert r_warm.status_code == 503
        assert r_warm.headers.get("Retry-After") == "1"

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            h = requests.get(f"{server.url}/health", timeout=3.0).json()
            if h["buffered_samples"] >= 12:
                break
            time.sleep(0.05)

        assert h["buffered_samples"] >= 12
        assert "512x512" in h["buckets_ready"] and "640x416" in h["buckets_ready"]
        assert "ram_used_gb" in h and "download_mbps" in h and "served_batches" in h

        # Wrong resolution returns 400
        r_bad = requests.get(f"{server.url}/batch?bs=2&res=1024", timeout=3.0)
        assert r_bad.status_code == 400

        # Complete warmup and pull micro-batches via LANDataset
        server.pool.mark_warmed_up()
        ds = FP8BatchIterableDataset(
            source="lan",
            micro_batch_size=3,
            resolution=512,
            lan_url=server.url,
            prefetch_batches=2,
            pin_memory=False,
        )
        it = iter(ds)
        for _ in range(4):
            raw_b = next(it)
            bh, bw = raw_b["bucket_hw"]
            assert (bh, bw) in ((512, 512), (640, 416))
            assert raw_b["latent_u8"].dtype == torch.uint8
            assert raw_b["latent_u8"].shape == (3, 32, bh // 8, bw // 8)
            assert raw_b["dino_u8"].shape == (3, bh // 16, bw // 16, 64)
            assert raw_b["text_mask"].shape == (3, raw_b["text_u8"].shape[1])
            assert raw_b["text_mask"].sum(dim=1).tolist() == raw_b["text_lengths"]

            gpu_b = dequantize_batch_on_gpu(raw_b, device="cpu", dtype=torch.bfloat16)
            assert gpu_b["latent"].dtype == torch.bfloat16
            assert torch.isfinite(gpu_b["latent"]).all()
            assert gpu_b["dino"] is not None and torch.isfinite(gpu_b["dino"]).all()

        h_after = requests.get(f"{server.url}/health", timeout=3.0).json()
        assert h_after["served_batches"] >= 4
    finally:
        server.stop()

    # 2. Verify hard RAM backpressure blocks producer until consumer pops
    tiny_pool = BucketShufflePool(max_ram_gb=1e-6, min_warmup_samples=1)  # ~1073 bytes cap

    def _mk_sample(i: int) -> CompactFP8Sample:
        return CompactFP8Sample(
            latent_bytes=b"\x00" * 1024,
            latent_shape=(32, 4, 8),
            latent_scale=1.0,
            dino_bytes=None,
            dino_shape=None,
            dino_scale=None,
            text_bytes=b"\x00" * 16,
            text_len=1,
            text_dim=16,
            text_scale=1.0,
            bucket_hw=(64, 64),
            has_dino=False,
            orig_id=str(i),
            source="t",
            rating="g",
            quality_tag="m",
        )

    assert tiny_pool.put(_mk_sample(0)) is True
    inserted_second = threading.Event()

    def _blocked_put() -> None:
        if tiny_pool.put(_mk_sample(1)):
            inserted_second.set()

    t_prod = threading.Thread(target=_blocked_put, daemon=True)
    t_prod.start()
    time.sleep(0.15)
    assert not inserted_second.is_set(), "Producer was not blocked by max_ram_gb backpressure!"

    popped = tiny_pool.pop_batch(1, random.Random(0))
    assert popped is not None and len(popped) == 1
    assert inserted_second.wait(timeout=2.0), "Producer did not unblock after consumer pop!"
    t_prod.join(timeout=2.0)
    tiny_pool.close()


def test_gdrive_uploader_list_and_stream_mock() -> None:
    """Verify GDriveAPIUploader.list_remote_files and open_remote_stream against a fake session."""
    from fp8_pipeline.config import load_config
    from fp8_pipeline.uploader import GDriveAPIUploader

    cfg = load_config(ROOT / "config.yaml")

    class _FakeResp:
        def __init__(
            self, status_code: int, payload: Any = None, chunks: list[bytes] | None = None
        ):
            self.status_code = status_code
            self._payload = payload
            self._chunks = chunks or []
            self.headers: dict[str, str] = {}
            self.text = ""

        def json(self) -> Any:
            return self._payload

        def iter_content(self, chunk_size: int = 1024):
            yield from self._chunks

        def close(self) -> None:
            pass

    class _FakeSession:
        def request(self, method: str, url: str, **kwargs: Any) -> _FakeResp:
            params = kwargs.get("params") or {}
            q = str(params.get("q", ""))
            if params.get("alt") == "media":
                return _FakeResp(200, chunks=[b"hello ", b"stream"])
            if "mimeType='application/vnd.google-apps.folder'" in q:
                return _FakeResp(
                    200, payload={"files": [{"id": "fld_1", "name": "x", "modifiedTime": "1"}]}
                )
            if "name='s0.tar'" in q:
                return _FakeResp(
                    200,
                    payload={
                        "files": [
                            {"id": "file_0", "name": "s0.tar", "size": "12", "modifiedTime": "1"}
                        ]
                    },
                )
            return _FakeResp(
                200,
                payload={
                    "files": [
                        {"id": "file_1", "name": "b.tar", "size": "100", "modifiedTime": "1"},
                        {"id": "file_0", "name": "a.tar", "size": "50", "modifiedTime": "1"},
                        {"id": "file_x", "name": "notes.txt", "size": "5", "modifiedTime": "1"},
                    ]
                },
            )

    uploader = GDriveAPIUploader(cfg, session_factory=_FakeSession)
    listed = uploader.list_remote_files("gdrive:udit_fp8_dataset/shards_512", suffix=".tar")
    assert [f["name"] for f in listed] == ["a.tar", "b.tar"]
    with uploader.open_remote_stream("gdrive:udit_fp8_dataset/shards_512/s0.tar") as fh:
        assert fh.read() == b"hello stream"


def _make_tiny_compact_sample(idx: int, hw: tuple[int, int] = (64, 64)) -> CompactFP8Sample:
    return CompactFP8Sample(
        latent_bytes=b"\x00" * 512,
        latent_shape=(32, 4, 4),
        latent_scale=1.0,
        dino_bytes=None,
        dino_shape=None,
        dino_scale=None,
        text_bytes=b"\x00" * 16,
        text_len=1,
        text_dim=16,
        text_scale=1.0,
        bucket_hw=hw,
        has_dino=False,
        orig_id=f"s_{idx}",
        source="test",
        rating="g",
        quality_tag="m",
    )


def test_bucket_shuffle_pool_reuse_factor_and_ram_accounting() -> None:
    """Verify reuse_factor=2 serves each sample twice, no in-batch dupes, frees on 2nd use."""
    pool = BucketShufflePool(
        max_ram_gb=0.05, min_warmup_samples=8, reuse_factor=2, cooldown_batches=3
    )
    n_unique = 12
    samples = [_make_tiny_compact_sample(i) for i in range(n_unique)]
    single_size = samples[0].nbytes
    for s in samples:
        assert pool.put(s) is True

    st0 = pool.stats()
    assert st0["reuse_factor"] == 2
    assert st0["unique_buffered_samples"] == n_unique
    assert pool._ram_bytes == n_unique * single_size

    rng = random.Random(123)
    seen_counts: dict[str, int] = {}
    prev_ids: set[str] = set()
    # 12 unique samples * 2 uses = 24 pops = 6 batches of size 4
    for step in range(6):
        batch = pool.pop_batch(4, rng)
        assert batch is not None and len(batch) == 4
        ids = [s.orig_id for s in batch]
        assert len(set(ids)) == 4, "Duplicate sample inside the same micro-batch!"
        if step < 3:
            # First pass draws fresh unique samples; cooldown prevents immediate repeat
            assert prev_ids.isdisjoint(ids)
            assert pool._ram_bytes == n_unique * single_size
            assert pool.stats()["unique_buffered_samples"] == n_unique
        prev_ids = set(ids)
        for oid in ids:
            seen_counts[oid] = seen_counts.get(oid, 0) + 1
        evicted_so_far = sum(1 for c in seen_counts.values() if c == 2)
        assert pool._ram_bytes == (n_unique - evicted_so_far) * single_size
        assert pool.stats()["unique_buffered_samples"] == n_unique - evicted_so_far

    assert len(seen_counts) == n_unique
    assert all(cnt == 2 for cnt in seen_counts.values())
    assert pool._ram_bytes == 0
    assert pool.stats()["unique_buffered_samples"] == 0
    assert pool.pop_batch(4, rng) is None
    pool.close()


def test_ram_server_resumable_state_and_live_refresh(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify live running server skips completed shards and splices new tars into same epoch."""
    import contextlib
    import json

    shard_dir = tmp_path / "shards_512"
    _write_synthetic_fp8_tar(shard_dir / "shard_a.tar", buckets=[(512, 512)], per_bucket=2)
    _write_synthetic_fp8_tar(shard_dir / "shard_b.tar", buckets=[(512, 512)], per_bucket=2)

    state_file = tmp_path / "ram_state.json"
    state_file.write_text(
        json.dumps({"epoch": 3, "completed_shards": ["shard_a.tar"], "res": 512}),
        encoding="utf-8",
    )

    caplog.set_level("INFO")
    server = RAMShardServer(
        source="local_dir",
        local_dir=tmp_path,
        resolution=512,
        host="0.0.0.0",
        port=0,
        max_ram_gb=0.25,
        min_warmup_samples=1,
        reuse_factor=2,
        state_file=state_file,
        refresh_shards_sec=0.05,
        max_net_mbps=9.5,
        seed=11,
    )

    b_opened = threading.Event()
    allow_b_finish = threading.Event()
    c_completed_in_epoch3 = threading.Event()
    allow_next_epoch = threading.Event()
    opened_lock = threading.Lock()
    opened_shards: list[tuple[int, str]] = []

    orig_open_stream = server._open_shard_stream
    orig_save_state = server._save_state

    @contextlib.contextmanager
    def _synced_open_stream(shard_ref: str) -> Any:
        name = Path(shard_ref).name
        with opened_lock:
            opened_shards.append((server._epoch, name))
        if name == "shard_b.tar":
            b_opened.set()
            allow_b_finish.wait(timeout=5.0)
        with orig_open_stream(shard_ref) as fh:
            yield fh

    def _synced_save_state() -> None:
        orig_save_state()
        if server._epoch == 3 and "shard_c.tar" in server._completed_shards:
            c_completed_in_epoch3.set()
            allow_next_epoch.wait(timeout=5.0)

    server._open_shard_stream = _synced_open_stream  # type: ignore[method-assign]
    server._save_state = _synced_save_state  # type: ignore[method-assign]

    server.start(background=True)
    try:
        # Log must print actual bind host (0.0.0.0), not 127.0.0.1
        assert f"http://0.0.0.0:{server.port}" in caplog.text

        # Wait until producer is actively paused inside shard_b.tar (epoch 3, shard_a skipped)
        assert b_opened.wait(timeout=5.0), "Producer never opened shard_b.tar"
        with opened_lock:
            assert opened_shards == [(3, "shard_b.tar")]

        # Drop shard_c.tar onto disk while server is running; real refresh thread must pick it up
        _write_synthetic_fp8_tar(shard_dir / "shard_c.tar", buckets=[(512, 512)], per_bucket=2)
        deadline = time.monotonic() + 5.0
        h_mid: dict[str, Any] = {}
        while time.monotonic() < deadline:
            h_mid = requests.get(f"{server.url}/health", timeout=3.0).json()
            if h_mid["epoch"] == 3 and h_mid["queued_shards_remaining"] == 1:
                break
            time.sleep(0.02)
        assert h_mid.get("epoch") == 3
        assert h_mid.get("queued_shards_remaining") == 1, f"Live refresh missed shard_c: {h_mid}"

        # Release shard_b.tar -> producer must stream shard_c.tar inside the same epoch 3
        allow_b_finish.set()
        assert c_completed_in_epoch3.wait(timeout=5.0), (
            "Producer did not ingest shard_c.tar within epoch 3"
        )

        h = requests.get(f"{server.url}/health", timeout=3.0).json()
        assert h["epoch"] == 3
        assert h["reuse_factor"] == 2
        assert h["unique_buffered_samples"] == 4
        assert h["completed_shards_in_epoch"] == 3
        assert h["queued_shards_remaining"] == 0
        assert "target_download_mb_s" in h
        assert "served_mb_s" in h

        with opened_lock:
            assert opened_shards == [(3, "shard_b.tar"), (3, "shard_c.tar")]

        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved == {
            "epoch": 3,
            "completed_shards": ["shard_a.tar", "shard_b.tar", "shard_c.tar"],
            "res": 512,
        }
    finally:
        allow_b_finish.set()
        allow_next_epoch.set()
        server.stop()


def test_ram_server_rclone_no_traverse_and_prefetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify rclone cat uses --no-traverse, prefetches the next shard, and cleans up on stop."""
    import io
    import json
    import shutil
    import subprocess

    import ram_server as ram_server_mod

    assert ram_server_mod._build_rclone_cat_cmd("gdrive:ds/shards_512/a.tar") == [
        "rclone",
        "cat",
        "--no-traverse",
        "gdrive:ds/shards_512/a.tar",
    ]
    assert ram_server_mod._build_rclone_cat_cmd("gdrive:ds/shards_512/a.tar", bwlimit="10M") == [
        "rclone",
        "cat",
        "--no-traverse",
        "gdrive:ds/shards_512/a.tar",
        "--bwlimit",
        "10M",
    ]

    shard_a = tmp_path / "shard_a.tar"
    shard_b = tmp_path / "shard_b.tar"
    _write_synthetic_fp8_tar(shard_a, buckets=[(512, 512)], per_bucket=4)
    _write_synthetic_fp8_tar(shard_b, buckets=[(512, 512)], per_bucket=4)
    payloads = {
        "shard_a.tar": shard_a.read_bytes(),
        "shard_b.tar": shard_b.read_bytes(),
    }

    first_shard_finished = threading.Event()
    second_spawned_before_first_eof = threading.Event()
    allow_first_eof = threading.Event()
    spawned_cmds: list[list[str]] = []
    spawned_procs: list[Any] = []
    spawn_lock = threading.Lock()

    class _GatedReader(io.RawIOBase):
        def __init__(self, data: bytes, gate_at: int | None, abort_ev: threading.Event) -> None:
            self._data = data
            self._pos = 0
            self._gate_at = gate_at
            self._gated = False
            self._abort_ev = abort_ev

        def readable(self) -> bool:
            return True

        def read(self, size: int = -1) -> bytes:
            if self._abort_ev.is_set() or self._pos >= len(self._data):
                return b""
            if self._gate_at is not None and not self._gated and self._pos >= self._gate_at:
                self._gated = True
                deadline = time.monotonic() + 5.0
                while (
                    not allow_first_eof.is_set()
                    and not self._abort_ev.is_set()
                    and time.monotonic() < deadline
                ):
                    allow_first_eof.wait(timeout=0.01)
                if self._abort_ev.is_set():
                    return b""
            n = len(self._data) - self._pos if size < 0 else min(size, len(self._data) - self._pos)
            chunk = self._data[self._pos : self._pos + n]
            self._pos += len(chunk)
            if self._pos >= len(self._data) and self._gate_at is not None:
                first_shard_finished.set()
            return chunk

    class _FakeProc:
        def __init__(
            self,
            cmd: list[str],
            data: bytes,
            gate_at: int | None,
            initial_rc: int | None = None,
        ) -> None:
            self.cmd = cmd
            self._abort_ev = threading.Event()
            self.stdout = _GatedReader(data, gate_at, self._abort_ev)
            self.stderr = io.BytesIO(b"prefetched error\n" if initial_rc else b"")
            self.returncode: int | None = initial_rc
            self.terminated = False

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

        def terminate(self) -> None:
            self.terminated = True
            self._abort_ev.set()
            if self.returncode is None:
                self.returncode = -15

        def kill(self) -> None:
            self.terminated = True
            self._abort_ev.set()
            if self.returncode is None:
                self.returncode = -9

    fail_first_prefetch = [False]

    def _fake_popen(cmd: list[str], *args: Any, **kwargs: Any) -> _FakeProc:
        name = cmd[-1].rsplit("/", 1)[-1]
        with spawn_lock:
            idx = len(spawned_cmds)
            spawned_cmds.append(list(cmd))
            if idx == 1 and not first_shard_finished.is_set():
                second_spawned_before_first_eof.set()
            # Gate the first shard after 60% so prefetch at 50% fires before EOF
            gate_at = int(len(payloads[name]) * 0.6) if idx == 0 else None
            initial_rc = 1 if (idx == 1 and fail_first_prefetch[0]) else None
            proc = _FakeProc(list(cmd), payloads[name], gate_at, initial_rc=initial_rc)
            spawned_procs.append(proc)
            return proc

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/rclone")
    monkeypatch.setattr(subprocess, "Popen", _fake_popen)

    server = RAMShardServer(
        source="rclone",
        remote="gdrive:udit_fp8_dataset",
        resolution=512,
        host="127.0.0.1",
        port=0,
        max_ram_gb=1.0,
        min_warmup_samples=1,
        reuse_factor=1,
        state_file=None,
        refresh_shards_sec=0.0,
        max_net_mbps=0.0,
        seed=5,
    )
    lsjson_payload = json.dumps(
        [
            {"Name": "shard_a.tar", "Size": len(payloads["shard_a.tar"]), "IsDir": False},
            {"Name": "shard_b.tar", "Size": len(payloads["shard_b.tar"]), "IsDir": False},
        ]
    )
    monkeypatch.setattr(server, "_run_rclone_lsjson", lambda _remote_dir: lsjson_payload)

    server.start(background=True)
    try:
        # Second shard must be pre-spawned while first shard is still gated before EOF
        assert second_spawned_before_first_eof.wait(timeout=5.0), (
            "Expected next rclone cat shard to be pre-spawned before first shard reached EOF"
        )
        # Live refresh while second shard is prefetched must NOT duplicate it into the queue
        assert server.refresh_shards_once() == 0
        h_mid = requests.get(f"{server.url}/health", timeout=3.0).json()
        assert h_mid["queued_shards_remaining"] == 1

        allow_first_eof.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            h = requests.get(f"{server.url}/health", timeout=3.0).json()
            if h["shards_read"] >= 2:
                break
            time.sleep(0.02)
        assert h["shards_read"] >= 2
        assert h["buffered_samples"] >= 8
    finally:
        allow_first_eof.set()
        server.stop()

    with spawn_lock:
        first_two = spawned_cmds[:2]
    assert len(first_two) == 2
    for cmd in first_two:
        assert cmd[:3] == ["rclone", "cat", "--no-traverse"]
    # The two shards in epoch 0 must be distinct (adopted without double-spawning)
    assert first_two[0][3] != first_two[1][3]
    # Zero leaked stderr or server threads after stop()
    time.sleep(0.05)
    assert not [
        t for t in threading.enumerate() if t.name.startswith(("ram-server-", "rclone-cat-"))
    ]

    # Verify stop() cleanly terminates an unconsumed prefetched process when halted mid-shard
    allow_first_eof.clear()
    first_shard_finished.clear()
    second_spawned_before_first_eof.clear()
    with spawn_lock:
        spawned_cmds.clear()
        spawned_procs.clear()

    server2 = RAMShardServer(
        source="rclone",
        remote="gdrive:udit_fp8_dataset",
        resolution=512,
        host="127.0.0.1",
        port=0,
        max_ram_gb=1.0,
        min_warmup_samples=1,
        reuse_factor=1,
        state_file=None,
        refresh_shards_sec=0.0,
        max_net_mbps=0.0,
        seed=5,
    )
    monkeypatch.setattr(server2, "_run_rclone_lsjson", lambda _remote_dir: lsjson_payload)
    server2.start(background=True)
    try:
        assert second_spawned_before_first_eof.wait(timeout=5.0)
        # Stop BEFORE releasing allow_first_eof so shard 2 is guaranteed still prefetched
        server2.stop()
    finally:
        allow_first_eof.set()
        server2.stop()

    assert len(spawned_procs) == 2
    assert spawned_procs[1].terminated is True
    time.sleep(0.05)
    assert not [
        t for t in threading.enumerate() if t.name.startswith(("ram-server-", "rclone-cat-"))
    ]

    # Verify a prefetched process that died before adoption (rc != 0) is cleanly respawned
    fail_first_prefetch[0] = True
    allow_first_eof.clear()
    first_shard_finished.clear()
    second_spawned_before_first_eof.clear()
    with spawn_lock:
        spawned_cmds.clear()
        spawned_procs.clear()

    server3 = RAMShardServer(
        source="rclone",
        remote="gdrive:udit_fp8_dataset",
        resolution=512,
        host="127.0.0.1",
        port=0,
        max_ram_gb=1.0,
        min_warmup_samples=1,
        reuse_factor=1,
        state_file=None,
        refresh_shards_sec=0.0,
        max_net_mbps=0.0,
        seed=5,
    )
    monkeypatch.setattr(server3, "_run_rclone_lsjson", lambda _remote_dir: lsjson_payload)
    server3.start(background=True)
    try:
        assert second_spawned_before_first_eof.wait(timeout=5.0)
        allow_first_eof.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            h3 = requests.get(f"{server3.url}/health", timeout=3.0).json()
            if h3["shards_read"] >= 2:
                break
            time.sleep(0.02)
        assert h3["shards_read"] >= 2
        assert h3["buffered_samples"] >= 8
    finally:
        allow_first_eof.set()
        server3.stop()

    with spawn_lock:
        # idx=0 shard 1, idx=1 dead prefetched shard 2, idx=2 respawned shard 2
        assert len(spawned_cmds) >= 3
        assert spawned_cmds[1][3] == spawned_cmds[2][3]
    time.sleep(0.05)
    assert not [
        t for t in threading.enumerate() if t.name.startswith(("ram-server-", "rclone-cat-"))
    ]


def test_adaptive_stream_pacer_curve() -> None:
    """Verify AdaptiveStreamPacer across all 4 fill zones, clamping, and unlimited mode."""
    from ram_server import AdaptiveStreamPacer

    pacer = AdaptiveStreamPacer(max_net_mbps=9.5, pace_low_fill=0.65, pace_high_fill=0.95)
    # Zone 1: fill < 0.65 -> full max_net_mbps
    assert pacer.compute_target_mb_s(0.0, 2.0) == pytest.approx(9.5)
    assert pacer.compute_target_mb_s(0.64, 2.0) == pytest.approx(9.5)

    # Zone 2: 0.65 <= fill <= 0.88 -> linear interp to clamp(served * 1.1, 1.0, max_net_mbps)
    # With served = 4.0 -> mid_target = 4.4
    assert pacer.compute_target_mb_s(0.65, 4.0) == pytest.approx(9.5)
    assert pacer.compute_target_mb_s(0.88, 4.0) == pytest.approx(4.4)
    mid_pt = 0.5 * (0.65 + 0.88)
    assert pacer.compute_target_mb_s(mid_pt, 4.0) == pytest.approx(0.5 * (9.5 + 4.4))

    # Clamp lower bound 1.0 when served is tiny, upper bound max_net_mbps when served is huge
    assert pacer.compute_target_mb_s(0.88, 0.1) == pytest.approx(1.0)
    assert pacer.compute_target_mb_s(0.88, 20.0) == pytest.approx(9.5)

    # Zone 3: 0.88 < fill < 0.95 -> linear decay down to 0.5 MiB/s
    val_high = pacer.compute_target_mb_s(0.9499, 4.0)
    assert 0.5 <= val_high < 0.6
    mid_hi = 0.5 * (0.88 + 0.95)
    assert pacer.compute_target_mb_s(mid_hi, 4.0) == pytest.approx(0.5 * (4.4 + 0.5))

    # Zone 4: fill >= 0.95 -> pause (0.0)
    assert pacer.compute_target_mb_s(0.95, 4.0) == 0.0
    assert pacer.compute_target_mb_s(1.0, 4.0) == 0.0

    # Unlimited mode when max_net_mbps == 0
    unlim = AdaptiveStreamPacer(max_net_mbps=0.0)
    assert unlim.compute_target_mb_s(0.99, 1.0) == 0.0
    assert unlim.acquire(1024 * 1024) is True


def test_lan_dataset_resilient_backoff_503_and_connection_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FP8BatchIterableDataset survives ConnectionRefused + 503 and times out cleanly."""
    from udit_train.wire import pack_fp8_batch_frame

    sample = _make_tiny_compact_sample(0, hw=(64, 64))
    good_frame = pack_fp8_batch_frame([sample])

    class _MockResp:
        def __init__(self, status_code: int, content: bytes = b"", text: str = "") -> None:
            self.status_code = status_code
            self.content = content
            self.text = text
            self.headers: dict[str, str] = {"Retry-After": "1"}

    calls = 0

    def _flaky_get(self: Any, url: str, **kwargs: Any) -> _MockResp:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionRefusedError("server restarting")
        if calls == 2:
            return _MockResp(503, text="warming up")
        return _MockResp(200, content=good_frame)

    monkeypatch.setattr(requests.Session, "get", _flaky_get)
    ds = FP8BatchIterableDataset(
        source="lan",
        micro_batch_size=1,
        resolution=64,
        lan_url="http://127.0.0.1:9",
        lan_wait_timeout_sec=30.0,
        pin_memory=False,
        _lan_backoff_steps=(0.01, 0.02, 0.05),
        _lan_log_interval_sec=0.1,
    )
    gen = iter(ds)
    try:
        batch = next(gen)
    finally:
        gen.close()
    assert calls >= 3
    assert batch["orig_ids"] == ["s_0"]

    # Verify TimeoutError is raised once lan_wait_timeout_sec expires
    fake_t = [0.0]

    def _always_503(self: Any, url: str, **kwargs: Any) -> _MockResp:
        fake_t[0] += 5.0
        return _MockResp(503, text="still down")

    monkeypatch.setattr(requests.Session, "get", _always_503)
    ds_timeout = FP8BatchIterableDataset(
        source="lan",
        micro_batch_size=1,
        resolution=64,
        lan_url="http://127.0.0.1:9",
        lan_wait_timeout_sec=10.0,
        pin_memory=False,
        _lan_backoff_steps=(0.01,),
        _clock_fn=lambda: fake_t[0],
    )
    gen_t = iter(ds_timeout)
    try:
        with pytest.raises(TimeoutError, match="Timed out waiting for LAN server"):
            next(gen_t)
    finally:
        gen_t.close()

    # Closing an active iterator while interpreter is finalizing must not raise
    monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: _MockResp(200, good_frame))
    ds_fin = FP8BatchIterableDataset(
        source="lan",
        micro_batch_size=1,
        resolution=64,
        lan_url="http://127.0.0.1:9",
        pin_memory=False,
    )
    gen_fin = iter(ds_fin)
    assert next(gen_fin)["orig_ids"] == ["s_0"]
    monkeypatch.setattr(sys, "is_finalizing", lambda: True)
    gen_fin.close()


def test_train_udit_timer_checkpoint_and_sigint_mid_accum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify save_every_minutes trigger, clean SIGINT mid-grad_accum, and exact resume."""
    import os
    import signal

    import train_udit

    ckpt_dir = tmp_path / "ckpts"
    cfg: dict[str, Any] = {
        "model": {
            "micro_test": True,
            "d_txt": 1024,
            "d_dino": 64,
            "enable_repa": True,
            "grad_checkpointing": "none",
            "compile_model": False,
        },
        "data": {
            "source": "synthetic",
            "resolution": 128,
            "prefetch_batches": 2,
            "synthetic_text_len": 8,
        },
        "train": {
            "seed": 123,
            "micro_batch_size": 2,
            "grad_accum_steps": 4,
            "max_steps": 2,
            "alpha": 2.0,
            "mask_ratio_start": 0.5,
            "mask_ratio_end": 0.5,
            "repa_weight_start": 0.5,
            "repa_weight_end": 0.5,
            "cfg_dropout": 0.0,
            "log_every": 1,
        },
        "optimizer": {
            "fp32_master_weights": False,
            "use_8bit_adamw": False,
            "muon_lr": 1e-3,
            "adamw_lr": 1e-4,
        },
        "ema": {"update_every": 1},
        "checkpoint": {
            "dir": str(ckpt_dir),
            "save_every_steps": 9999,
            "save_every_minutes": 1e-6,  # triggers immediately on step 1
            "keep_last_k": 3,
            "cloud_backup_enabled": False,
        },
        "validation": {"every_steps": 0, "every_hours": 0},
    }

    caplog.set_level("INFO")
    args = train_udit.build_arg_parser().parse_args(
        ["--config", "unused.yaml", "--device", "cpu", "--skip-val", "--no-cloud"]
    )
    summary_timer = train_udit.train(cfg, args)
    assert summary_timer["steps_completed"] == 2
    assert summary_timer["last_saved_step"] == 2
    assert "save_on_interrupt=True" in caplog.text
    assert "Checkpoint saved (timer)" in caplog.text
    assert (ckpt_dir / "ckpt_step_000001.pt").is_file()
    assert (ckpt_dir / "ckpt_step_000002.pt").is_file()

    # Now test SIGINT mid-grad_accum on step 2 (micro-batch 2 of 4)
    ckpt_dir_int = tmp_path / "ckpts_int"
    cfg["checkpoint"]["dir"] = str(ckpt_dir_int)
    cfg["checkpoint"]["save_every_minutes"] = 999.0  # only interrupt should save
    cfg["train"]["max_steps"] = 5

    orig_dequant = train_udit.dequantize_batch_on_gpu
    orig_opt_step = train_udit.HybridOptimizer.step
    call_counter = {"dequant": 0, "opt_step": 0}
    step1_muon_params: list[torch.Tensor] = []

    def _wrapped_opt_step(self_opt: Any) -> Any:
        res = orig_opt_step(self_opt)
        call_counter["opt_step"] += 1
        if call_counter["opt_step"] == 1:
            # Capture exact model weights after step 1 completes
            step1_muon_params.clear()
            for group in self_opt.muon.param_groups:
                for p in group["params"]:
                    step1_muon_params.append(p.detach().clone())
        return res

    def _wrapped_dequant(batch: dict[str, Any], device: Any, dtype: Any) -> dict[str, Any]:
        call_counter["dequant"] += 1
        if call_counter["dequant"] == 6:  # step 2, micro-batch 2 of 4
            os.kill(os.getpid(), signal.SIGINT)
        return orig_dequant(batch, device=device, dtype=dtype)

    monkeypatch.setattr(train_udit, "dequantize_batch_on_gpu", _wrapped_dequant)
    monkeypatch.setattr(train_udit.HybridOptimizer, "step", _wrapped_opt_step)

    args_int = train_udit.build_arg_parser().parse_args(
        ["--config", "unused.yaml", "--device", "cpu", "--skip-val", "--no-cloud"]
    )
    summary_int = train_udit.train(cfg, args_int)
    assert summary_int["interrupted"] is True
    assert summary_int["steps_completed"] == 1
    assert summary_int["last_saved_step"] == 1
    assert call_counter["opt_step"] == 1  # step 2 MUST NOT have called optimizer.step()
    assert "Interrupt received — aborting current accumulation and saving checkpoint..." in (
        caplog.text
    )
    assert "Checkpoint saved (interrupt)" in caplog.text

    saved_ckpt = find_latest_checkpoint(ckpt_dir_int)
    assert saved_ckpt is not None and saved_ckpt.name == "ckpt_step_000001.pt"
    ckpt_data = torch.load(saved_ckpt, map_location="cpu", weights_only=False)
    assert ckpt_data["step"] == 1
    # Verify saved weights match exact post-step-1 weights (no partial step-2 corruption)
    saved_model = UDiTModel(train_udit._build_udit_config(cfg)).to(dtype=torch.bfloat16)
    saved_model.load_state_dict(ckpt_data["model"])
    saved_opt = HybridOptimizer(saved_model, fp32_master_weights=False, use_8bit_adamw=False)
    saved_muon_params = [p for g in saved_opt.muon.param_groups for p in g["params"]]
    assert len(saved_muon_params) == len(step1_muon_params)
    for p_saved, p_step1 in zip(saved_muon_params, step1_muon_params, strict=True):
        assert torch.equal(p_saved, p_step1)

    # Resume with --resume auto -> continues cleanly from step 2 and finishes at max_steps=3
    monkeypatch.setattr(train_udit, "dequantize_batch_on_gpu", orig_dequant)
    monkeypatch.setattr(train_udit.HybridOptimizer, "step", orig_opt_step)
    cfg["train"]["max_steps"] = 3
    args_res = train_udit.build_arg_parser().parse_args(
        [
            "--config",
            "unused.yaml",
            "--device",
            "cpu",
            "--skip-val",
            "--no-cloud",
            "--resume",
            "auto",
        ]
    )
    summary_res = train_udit.train(cfg, args_res)
    assert summary_res["interrupted"] is False
    assert summary_res["steps_completed"] == 3
    assert summary_res["seen_images"] == 3 * 2 * 4


def test_dual_cpu_ema_async_matches_sync_and_barriers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DualCPUEMA(async_update=True) matches sync output, auto-syncs, and closes safely."""
    torch.manual_seed(99)
    model = UDiTModel(UDiTConfig.micro_test()).to(dtype=torch.bfloat16)
    ema_sync = DualCPUEMA(model, decays=(0.99, 0.999), update_every=1, async_update=False)
    ema_async = DualCPUEMA(model, decays=(0.99, 0.999), update_every=1, async_update=True)
    try:
        for step in (1, 2, 3):
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(0.01 * step)
            assert ema_sync.maybe_update(model, step=step) is True
            assert ema_async.maybe_update(model, step=step) is True
            ema_async.wait_for_copy()

        # state_dict() / export_ema_state_dict() / swap_to_model() must auto-wait safely
        st_async = ema_async.state_dict()
        st_sync = ema_sync.state_dict()
        assert st_async["steps_since_update"] == st_sync["steps_since_update"]
        for name in st_sync["fast"]:
            assert torch.allclose(st_async["fast"][name], st_sync["fast"][name], atol=1e-6)
            assert torch.allclose(st_async["slow"][name], st_sync["slow"][name], atol=1e-6)

        exp_sync = ema_sync.export_ema_state_dict(which="fast", dtype=torch.bfloat16)
        exp_async = ema_async.export_ema_state_dict(which="fast", dtype=torch.bfloat16)
        for name in exp_sync:
            assert torch.equal(exp_async[name], exp_sync[name])

        ref_name = "stem_conv.weight"
        live_before = dict(model.named_parameters())[ref_name].detach().clone()
        with ema_async.swap_to_model(model, which="slow"):
            swapped = dict(model.named_parameters())[ref_name].detach().clone()
            assert torch.allclose(swapped.float(), st_sync["slow"][ref_name], atol=1e-2)
        assert torch.equal(dict(model.named_parameters())[ref_name], live_before)

        # close() while interpreter is finalizing must not raise
        monkeypatch.setattr(sys, "is_finalizing", lambda: True)
        ema_async.close()
    finally:
        monkeypatch.undo()
        ema_async.close()


def test_batched_muon_and_foreach_adamw_equivalence() -> None:
    """Verify batched BF16Muon, foreach StochasticBF16AdamW, and sync-free clip_grad_norm."""
    import math

    from udit_train.optimizers import (
        StochasticBF16AdamW,
        newton_schulz_5_bf16,
    )

    # 1. BF16Muon equivalence (multi-slice + mixed shapes, both fp32_master modes)
    for fp32_master in (False, True):
        torch.manual_seed(321)
        p_a1 = torch.nn.Parameter(torch.randn(192, 64, dtype=torch.bfloat16))
        p_a2 = torch.nn.Parameter(torch.randn(192, 64, dtype=torch.bfloat16))
        p_b = torch.nn.Parameter(torch.randn(64, 128, dtype=torch.bfloat16))
        g_a1 = torch.randn_like(p_a1) * 0.1
        g_a2 = torch.randn_like(p_a2) * 0.1
        g_b = torch.randn_like(p_b) * 0.1

        params = [(p_a1, g_a1, 3), (p_a2, g_a2, 3), (p_b, g_b, 1)]
        lr, beta, wd = 1e-3, 0.95, 0.01

        # Compute exact FP32-master reference manually via unbatched newton_schulz_5_bf16
        ref_updates: list[torch.Tensor] = []
        for p, g, n_sl in params:
            gf = g.float()
            bf = gf.mul(1.0 - beta)
            u = gf.mul(1.0 - beta).add(bf, alpha=beta)
            sl_rows = p.shape[0] // n_sl
            orth = torch.cat(
                [
                    newton_schulz_5_bf16(u[s * sl_rows : (s + 1) * sl_rows], ns_steps=5).float()
                    for s in range(n_sl)
                ],
                dim=0,
            )
            pf = p.detach().float() * (1.0 - lr * wd) - lr * orth
            ref_updates.append(pf)

        for p, g, _ in params:
            p.grad = g.clone()
        opt = BF16Muon(
            [
                {"params": [p_a1], "weight_decay": wd, "muon_num_slices": 3},
                {"params": [p_a2], "weight_decay": wd, "muon_num_slices": 3},
                {"params": [p_b], "weight_decay": wd, "muon_num_slices": 1},
            ],
            lr=lr,
            momentum=beta,
            ns_steps=5,
            fp32_master_weights=fp32_master,
        )
        opt.step()

        for (p, _, _), ref_pf in zip(params, ref_updates, strict=True):
            if fp32_master:
                assert torch.allclose(opt.state[p]["master_param"], ref_pf, atol=1e-6)
                assert torch.equal(p.detach(), ref_pf.to(torch.bfloat16))
            else:
                # BF16 stochastic rounding deviates by at most 1 BF16 ULP from exact FP32 target
                assert torch.allclose(p.detach().float(), ref_pf, rtol=1e-2, atol=1e-2)

    # 2. Vectorized StochasticBF16AdamW with mixed grad=None and differing state["step"]
    torch.manual_seed(654)
    w1 = torch.nn.Parameter(torch.randn(32, dtype=torch.bfloat16))
    w2 = torch.nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
    g1_s1 = torch.randn_like(w1) * 0.2
    g1_s2 = torch.randn_like(w1) * 0.2
    g2_s2 = torch.randn_like(w2) * 0.2

    adamw_fp32 = StochasticBF16AdamW(
        [{"params": [w1, w2], "weight_decay": 0.02}],
        lr=1e-3,
        betas=(0.9, 0.95),
        eps=1e-8,
        fp32_master_weights=True,
    )
    w1_ref = w1.detach().float().clone()
    w2_ref = w2.detach().float().clone()

    # Step 1: only w1 has grad -> w1 step=1, w2 untouched
    w1.grad = g1_s1.clone()
    w2.grad = None
    adamw_fp32.step()
    assert adamw_fp32.state[w1]["step"] == 1
    assert w2 not in adamw_fp32.state

    # Step 2: both have grad -> w1 step=2, w2 step=1 (must be bucketed separately)
    w1.grad = g1_s2.clone()
    w2.grad = g2_s2.clone()
    adamw_fp32.step()
    assert adamw_fp32.state[w1]["step"] == 2
    assert adamw_fp32.state[w2]["step"] == 1

    # Reference computation for w1 (2 steps) and w2 (1 step)
    lr_a, b1, b2, eps_a, wd_a = 1e-3, 0.9, 0.95, 1e-8, 0.02
    m1 = torch.zeros_like(w1_ref)
    v1 = torch.zeros_like(w1_ref)
    for st_i, g in ((1, g1_s1.float()), (2, g1_s2.float())):
        m1 = m1 * b1 + g * (1.0 - b1)
        v1 = v1 * b2 + g * g * (1.0 - b2)
        d1 = (v1.sqrt() / math.sqrt(1.0 - b2**st_i)) + eps_a
        w1_ref = w1_ref * (1.0 - lr_a * wd_a) - (lr_a / (1.0 - b1**st_i)) * (m1 / d1)
    g2f = g2_s2.float()
    m2 = g2f * (1.0 - b1)
    v2 = g2f * g2f * (1.0 - b2)
    d2 = (v2.sqrt() / math.sqrt(1.0 - b2)) + eps_a
    w2_ref = w2_ref * (1.0 - lr_a * wd_a) - (lr_a / (1.0 - b1)) * (m2 / d2)
    assert torch.allclose(adamw_fp32.state[w1]["master_param"], w1_ref, atol=1e-6)
    assert torch.allclose(adamw_fp32.state[w2]["master_param"], w2_ref, atol=1e-6)

    # Also test BF16 SR branch (fp32_master_weights=False)
    w3 = torch.nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    w3_init = w3.detach().float().clone()
    w3.grad = torch.randn_like(w3) * 0.5
    adamw_sr = StochasticBF16AdamW(
        [{"params": [w3], "weight_decay": 0.01}],
        lr=1e-2,
        fp32_master_weights=False,
    )
    adamw_sr.step()
    assert (w3.detach().float() - w3_init).abs().mean().item() > 1e-4

    # 3. clip_grad_norm_tensors() matches clip_grad_norm()
    m_clip = UDiTModel(UDiTConfig.micro_test()).to(dtype=torch.bfloat16)
    opt_clip = HybridOptimizer(m_clip, fp32_master_weights=False, use_8bit_adamw=False)
    for p in m_clip.parameters():
        p.grad = torch.randn_like(p) * 2.0
    gn_m_t, gn_a_t = opt_clip.clip_grad_norm_tensors()
    assert isinstance(gn_m_t, torch.Tensor) and gn_m_t.dtype == torch.float32
    assert isinstance(gn_a_t, torch.Tensor) and gn_a_t.dtype == torch.float32
    # Reset grads identically and compare scalar wrapper
    for p in m_clip.parameters():
        p.grad = torch.ones_like(p) * 0.1
    gn_m_1, gn_a_1 = opt_clip.clip_grad_norm_tensors()
    for p in m_clip.parameters():
        p.grad = torch.ones_like(p) * 0.1
    gn_m_2, gn_a_2 = opt_clip.clip_grad_norm()
    assert float(gn_m_1.item()) == pytest.approx(gn_m_2, rel=1e-5)
    assert float(gn_a_1.item()) == pytest.approx(gn_a_2, rel=1e-5)


def test_decode_fp8_batch_frame_single_copy_roundtrip() -> None:
    """Verify decode_fp8_batch_frame produces exact tensors with zero warnings."""
    import warnings

    from udit_train.lan_dataset import decode_fp8_batch_frame
    from udit_train.wire import pack_fp8_batch_frame

    s0 = _make_tiny_compact_sample(0, hw=(64, 64))
    s1 = _make_tiny_compact_sample(1, hw=(64, 64))
    frame = pack_fp8_batch_frame([s0, s1])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        decoded = decode_fp8_batch_frame(frame, pin_memory=False)
    assert not any("not writable" in str(w.message) for w in caught)

    assert decoded["latent_u8"].dtype == torch.uint8
    assert decoded["latent_u8"].shape == (2, 32, 4, 4)
    assert decoded["dino_u8"] is None and decoded["dino_scales"] is None
    assert decoded["text_u8"].shape == (2, 1, 16)
    assert decoded["text_mask"].tolist() == [[1], [1]]
    assert decoded["latent_scales"].dtype == torch.float32
    assert decoded["text_scales"].dtype == torch.float32
    assert decoded["orig_ids"] == ["s_0", "s_1"]
    assert decoded["bucket_hw"] == (64, 64)
    assert torch.equal(decoded["latent_u8"], torch.zeros((2, 32, 4, 4), dtype=torch.uint8))


def test_fast_fp8_linear_parity_nonsquare_and_ckpt(tmp_path: Path) -> None:
    """Verify FastFP8Linear parity on non-square 640x416 (M%16!=0), eval exactness, & ckpt."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FastFP8Linear")

    from udit_train.fp8_linear import FastFP8Linear

    device = torch.device("cuda")
    torch.manual_seed(11)
    cfg = UDiTConfig(
        latent_channels=32,
        d_txt=512,
        c_conv=512,
        conv_expansion=2,
        n_enc_conv=1,
        n_dec_conv=1,
        d_model=512,
        n_heads=8,
        d_head=64,
        d_ffn=1024,
        n_dit_blocks=2,
        n_text_refiner=1,
        time_sin_dim=128,
        d_dino=64,
        repa_tap_block=0,
        grad_checkpointing="none",
    )
    m_bf16 = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        m_bf16.out_conv.weight.normal_(0, 0.01)
        m_bf16.adaln_dit.weight.normal_(0, 0.02)
        m_bf16.adaln_conv.weight.normal_(0, 0.02)

    m_fp8 = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    m_fp8.load_state_dict(m_bf16.state_dict())
    n_wrapped = m_fp8.enable_fp8_linear()
    assert n_wrapped > 0
    assert any(isinstance(m, FastFP8Linear) for m in m_fp8.modules())
    # Non-persistent buffers must never pollute state_dict
    sd_keys = list(m_fp8.state_dict().keys())
    assert not any("_w_fp8" in k or "_w_scale" in k for k in sd_keys)
    assert set(sd_keys) == set(m_bf16.state_dict().keys())

    # 640x416 -> stride-32 grid 20x13 = 260 tokens; with mask_ratio=0.75 -> 65 visible tokens
    # text_len=12 -> 77 tokens -> M=154 (154 % 16 != 0!) and conv M=2*40*26=2080
    bs, h, w, seq_len = 2, 640, 416, 12
    x_t = torch.randn(bs, 32, h // 8, w // 8, device=device, dtype=torch.bfloat16)
    t = torch.rand(bs, device=device, dtype=torch.float32)
    txt = torch.randn(bs, seq_len, cfg.d_txt, device=device, dtype=torch.bfloat16)
    txt_mask = torch.ones(bs, seq_len, device=device, dtype=torch.uint8)
    dino = torch.randn(bs, h // 16, w // 16, cfg.d_dino, device=device, dtype=torch.bfloat16)
    v_tgt = torch.randn_like(x_t)

    # eval() mode must fall back to exact BF16
    m_bf16.eval()
    m_fp8.eval()
    with torch.no_grad():
        g_e1 = torch.Generator(device=device).manual_seed(99)
        g_e2 = torch.Generator(device=device).manual_seed(99)
        out_eb = m_bf16(x_t, t, txt, txt_mask, mask_ratio=0.75, mask_generator=g_e1)
        out_ef = m_fp8(x_t, t, txt, txt_mask, mask_ratio=0.75, mask_generator=g_e2)
    assert torch.equal(out_eb.v_pred, out_ef.v_pred)

    # train() mode parity vs BF16
    m_bf16.train()
    m_fp8.train()
    g1 = torch.Generator(device=device).manual_seed(77)
    ob = m_bf16(x_t, t, txt, txt_mask, mask_ratio=0.75, run_repa=True, mask_generator=g1)
    lb = compute_weighted_rf_loss(
        ob.v_pred, v_tgt, ob.vis_mask_32, 0.1
    ) + 0.5 * compute_masked_repa_loss(ob.repa_pred, dino, ob.visible_indices)
    lb.backward()

    g2 = torch.Generator(device=device).manual_seed(77)
    of = m_fp8(x_t, t, txt, txt_mask, mask_ratio=0.75, run_repa=True, mask_generator=g2)
    lf = compute_weighted_rf_loss(
        of.v_pred, v_tgt, of.vis_mask_32, 0.1
    ) + 0.5 * compute_masked_repa_loss(of.repa_pred, dino, of.visible_indices)
    lf.backward()

    assert abs(float(lb.item()) - float(lf.item())) < 0.05
    checked = 0
    for (n, pb), (_, pf) in zip(m_bf16.named_parameters(), m_fp8.named_parameters(), strict=True):
        if pb.grad is not None and pf.grad is not None and float(pb.grad.float().norm()) > 1e-5:
            cos = torch.nn.functional.cosine_similarity(
                pb.grad.float().flatten(), pf.grad.float().flatten(), dim=0
            ).item()
            assert cos >= 0.99, f"Gradient cosine too low for {n}: {cos:.5f}"
            checked += 1
    assert checked > 20

    # Checkpoint save/load roundtrip with FastFP8Linear
    opt = HybridOptimizer(m_fp8, fp32_master_weights=False, use_8bit_adamw=False)
    ema = DualCPUEMA(m_fp8, update_every=10)
    wsd = WSDSchedule(warmup_steps=10)
    ckpt_p, _ = save_training_checkpoint(
        tmp_path, m_fp8, opt, ema, wsd, step=1, seen_images=2, config={}, save_ema_export=False
    )
    m_reload = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    m_reload.enable_fp8_linear()
    load_training_checkpoint(ckpt_p, m_reload)
    m_reload.refresh_fp8_weights()
    for p1, p2 in zip(m_fp8.parameters(), m_reload.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_muon_triton_ns5_accuracy() -> None:
    """Verify Triton FP16-acc batched NS-5 matches FP32 reference and handles zeros."""
    import math

    from udit_train.optimizers import _newton_schulz_5_bf16_batched

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton NS-5")

    device = torch.device("cuda")
    torch.manual_seed(23)
    for shape in ((2, 128, 256), (2, 256, 128), (2, 192, 192)):
        g = torch.randn(shape, device=device, dtype=torch.float32)
        out = _newton_schulz_5_bf16_batched(g, ns_steps=5).float()

        rows, cols = shape[1], shape[2]
        x = g.transpose(1, 2).contiguous() if rows > cols else g.clone()
        x = x / x.flatten(1).norm(dim=1).clamp_min(1e-7).view(shape[0], 1, 1)
        for _ in range(5):
            gr = torch.bmm(x, x.transpose(1, 2))
            gr2 = torch.bmm(gr, gr)
            x = 3.4445 * x + torch.bmm(-4.7750 * gr + 2.0315 * gr2, x)
        if rows > cols:
            x = x.transpose(1, 2).contiguous()
        ref = x * math.sqrt(max(1.0, float(rows) / float(cols)))

        assert torch.isfinite(out).all()
        cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        assert cos >= 0.9999, f"NS-5 cosine {cos:.6f} < 0.9999 for {shape}"

    zeros = torch.zeros((2, 128, 256), device=device, dtype=torch.float32)
    z_out = _newton_schulz_5_bf16_batched(zeros, ns_steps=5)
    assert torch.isfinite(z_out).all()
    assert float(z_out.abs().max().item()) == 0.0


def test_async_metrics_double_buffered_img_s() -> None:
    """Regression test: async CUDA event double buffering yields sane img/s on every step."""
    import train_udit

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for async CUDA event logging test")

    cfg = {
        "model": {
            "micro_test": True,
            "d_txt": 1024,
            "enable_repa": True,
            "grad_checkpointing": "none",
            "compile_model": False,
            "fp8_linear": False,
        },
        "data": {"source": "synthetic", "resolution": 128, "prefetch_batches": 4},
        "train": {
            "seed": 42,
            "micro_batch_size": 2,
            "grad_accum_steps": 2,
            "max_steps": 3,
            "mask_ratio_start": 0.5,
            "mask_ratio_end": 0.5,
            "repa_weight_start": 0.5,
            "repa_weight_end": 0.5,
            "log_every": 1,
        },
        "optimizer": {"fp32_master_weights": False, "use_8bit_adamw": False},
        "ema": {"update_every": 10},
        "checkpoint": {
            "save_every_steps": 0,
            "save_every_minutes": 0,
            "cloud_backup_enabled": False,
        },
        "validation": {"every_steps": 0, "every_hours": 0},
    }
    args = train_udit.build_arg_parser().parse_args(
        [
            "--config",
            "configs/train/stage1_512_mask75_8gb.yaml",
            "--no-save",
            "--skip-val",
            "--no-cloud",
        ]
    )
    summary = train_udit.train(cfg, args)
    assert summary["steps_completed"] == 3
    for key in ("first_step", "last_step"):
        rec = summary[key]
        assert rec is not None
        assert 0.1 < float(rec["img_s"]) < 10000.0, f"Insane img_s in {key}: {rec['img_s']}"


def test_hybrid_optimizer_adamw_backend_migration_resume() -> None:
    """Verify loading a StochasticBF16AdamW checkpoint into AdamW8bit resets AdamW cleanly."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for AdamW8bit migration test")

    device = torch.device("cuda")
    torch.manual_seed(31)
    model = UDiTModel(UDiTConfig.micro_test()).to(device=device, dtype=torch.bfloat16)

    opt_src = HybridOptimizer(model, fp32_master_weights=False, use_8bit_adamw=False)
    for p in model.parameters():
        p.grad = torch.randn_like(p) * 0.01
    opt_src.step()
    src_sd = opt_src.state_dict()
    assert src_sd["adamw_backend"] == "StochasticBF16AdamW"
    saved_muon_buf = opt_src.muon.state[opt_src.muon_params[0]]["momentum_buffer"].clone()

    opt_dst = HybridOptimizer(model, fp32_master_weights=False, use_8bit_adamw=True)
    if opt_dst.adamw_backend != "AdamW8bit":
        pytest.skip("bitsandbytes AdamW8bit unavailable in environment")

    opt_dst.load_state_dict(src_sd)
    loaded_muon_buf = opt_dst.muon.state[opt_dst.muon_params[0]]["momentum_buffer"]
    assert torch.equal(loaded_muon_buf, saved_muon_buf)
    assert len(opt_dst.adamw.state) == 0

    for p in model.parameters():
        p.grad = torch.randn_like(p) * 0.01
    opt_dst.step()
    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_fast_fp8_linear_tiny_gradients_and_e5m2_backward() -> None:
    """Verify hybrid E4M3/E5M2 FP8 preserves tiny (1e-12) gradients and exact zeros."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FastFP8Linear E5M2 test")

    from udit_train.fp8_linear import FastFP8Linear

    device = torch.device("cuda")
    torch.manual_seed(41)

    # 1. quant_fp8_e5m2_dual dtype, padding, transpose, and zero handling
    x_odd = torch.randn(53, 512, device=device, dtype=torch.bfloat16) * 1e-12
    qr, qt, sc = torch.ops.udit.quant_fp8_e5m2_dual(x_odd)
    assert qr.dtype == torch.float8_e5m2 and qt.dtype == torch.float8_e5m2
    assert qr.shape == (64, 512) and qt.shape == (512, 64)
    assert torch.equal(qr.t().contiguous(), qt)
    assert float(sc.item()) > 0.0 and float(sc.item()) < 1e-13
    assert (qr[53:].float() == 0).all()

    z_qr, z_qt, z_sc = torch.ops.udit.quant_fp8_e5m2_dual(
        torch.zeros(32, 512, device=device, dtype=torch.bfloat16)
    )
    assert torch.isfinite(z_qr.float()).all() and float(z_qr.float().abs().max().item()) == 0.0
    assert torch.isfinite(z_qt.float()).all() and float(z_sc.item()) == 1.0

    # 2. Tiny gradient parity (dY ~ 1e-12 would underflow under a 1e-12 scale floor)
    lin_ref = torch.nn.Linear(512, 512, bias=True, device=device, dtype=torch.bfloat16)
    lin_fp8 = FastFP8Linear(
        torch.nn.Linear(512, 512, bias=True, device=device, dtype=torch.bfloat16)
    )
    with torch.no_grad():
        lin_fp8.weight.copy_(lin_ref.weight)
        assert lin_fp8.bias is not None and lin_ref.bias is not None
        lin_fp8.bias.copy_(lin_ref.bias)
    lin_fp8.refresh_fp8_weight()

    x_ref = torch.randn(4, 17, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(4, 17, 512, device=device, dtype=torch.bfloat16) * 1e-12

    lin_ref(x_ref).backward(dy)
    lin_fp8(x_fp8).backward(dy)

    assert x_ref.grad is not None and x_fp8.grad is not None
    assert lin_ref.weight.grad is not None and lin_fp8.weight.grad is not None
    assert torch.isfinite(x_fp8.grad).all() and torch.isfinite(lin_fp8.weight.grad).all()
    assert float(lin_fp8.weight.grad.float().norm().item()) > 0.0
    cos_dx = torch.nn.functional.cosine_similarity(
        x_ref.grad.double().flatten(), x_fp8.grad.double().flatten(), dim=0, eps=1e-38
    ).item()
    cos_dw = torch.nn.functional.cosine_similarity(
        lin_ref.weight.grad.double().flatten(),
        lin_fp8.weight.grad.double().flatten(),
        dim=0,
        eps=1e-38,
    ).item()
    assert cos_dx >= 0.985, f"Tiny-grad dX cosine too low: {cos_dx:.5f}"
    assert cos_dw >= 0.985, f"Tiny-grad dW cosine too low: {cos_dw:.5f}"

    # 3. Zero-weight + zero-grad produces exact zeros with no NaN
    with torch.no_grad():
        lin_fp8.weight.zero_()
    lin_fp8.refresh_fp8_weight()
    x_z = torch.randn(2, 16, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    lin_fp8.zero_grad(set_to_none=True)
    lin_fp8(x_z).backward(torch.zeros(2, 16, 512, device=device, dtype=torch.bfloat16))
    assert x_z.grad is not None and torch.isfinite(x_z.grad).all()
    assert float(x_z.grad.abs().max().item()) == 0.0
    assert lin_fp8.weight.grad is not None and torch.isfinite(lin_fp8.weight.grad).all()
    assert float(lin_fp8.weight.grad.abs().max().item()) == 0.0


def test_async_adamw8bit_skips_per_param_cuda_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _AsyncAdamW8bit matches bnb.optim.AdamW8bit with zero cuda.synchronize() calls."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for _AsyncAdamW8bit sync test")

    import bitsandbytes as bnb  # type: ignore[import-not-found]
    from udit_train.optimizers import _build_adamw_optimizer

    device = torch.device("cuda")
    torch.manual_seed(55)
    p_ref = torch.nn.Parameter(torch.randn(128, device=device, dtype=torch.bfloat16))
    p_async = torch.nn.Parameter(p_ref.detach().clone())
    g = torch.randn(128, device=device, dtype=torch.bfloat16) * 0.1
    p_ref.grad = g.clone()
    p_async.grad = g.clone()

    opt_ref = bnb.optim.AdamW8bit([{"params": [p_ref]}], lr=1e-3, betas=(0.9, 0.95))
    opt_async, backend = _build_adamw_optimizer(
        [{"params": [p_async]}],
        lr=1e-3,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fp32_master_weights=False,
        use_8bit=True,
    )
    assert backend == "AdamW8bit"

    opt_ref.step()
    sync_calls = 0
    orig_sync = torch.cuda.synchronize

    def _counting_sync(*args: Any, **kwargs: Any) -> Any:
        nonlocal sync_calls
        sync_calls += 1
        return orig_sync(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "synchronize", _counting_sync)
    opt_async.step()
    assert sync_calls == 0, f"Expected 0 cuda.synchronize() calls, got {sync_calls}"
    orig_sync()
    assert torch.equal(p_ref.detach(), p_async.detach())


def test_fp8_cache_staleness_version_guard_and_bwd_dtypes(tmp_path: Path) -> None:
    """Verify FastFP8Linear & fused MLPs avoid stale/zero caches and return exact grad dtypes."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FastFP8Linear cache staleness tests")

    from udit_train.fp8_linear import (
        FastFP8Linear,
        _FastFP8LinearFn,
        fused_convnext_fp8_mlp,
        fused_convnext_fp8_mlp_and_residual,
        fused_rmsnorm_adaln,
        fused_rmsnorm_adaln_packed,
        fused_swiglu_fp8_mlp,
    )

    device = torch.device("cuda")
    torch.manual_seed(101)

    def _assert_close_cos(
        a: torch.Tensor, b: torch.Tensor, label: str, min_cos: float = 0.98
    ) -> None:
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"Non-finite in {label}"
        cos = torch.nn.functional.cosine_similarity(
            a.float().flatten(), b.float().flatten(), dim=0
        ).item()
        assert cos >= min_cos, f"{label}: cosine {cos:.5f} < {min_cos}"

    # 1. CPU -> CUDA (.to) with both cache_transposed=False and True (no manual refresh)
    for cache_t in (False, True):
        base_cpu = torch.nn.Linear(512, 512, bias=True, dtype=torch.bfloat16)
        fp8_mod = FastFP8Linear(
            torch.nn.Linear(512, 512, bias=True, dtype=torch.bfloat16), cache_transposed=cache_t
        )
        with torch.no_grad():
            fp8_mod.weight.copy_(base_cpu.weight)
            assert fp8_mod.bias is not None and base_cpu.bias is not None
            fp8_mod.bias.copy_(base_cpu.bias)

        # Move CPU -> CUDA BF16: must keep FP8/FP32 buffer dtypes and auto-refresh cache
        ref_mod = base_cpu.to(device=device, dtype=torch.bfloat16)
        fp8_mod = fp8_mod.to(device=device, dtype=torch.bfloat16)
        assert fp8_mod._w_fp8.dtype == torch.float8_e4m3fn
        assert fp8_mod._w_scale.dtype == torch.float32
        if cache_t:
            assert fp8_mod._w_fp8_t is not None
            assert fp8_mod._w_fp8_t.dtype == torch.float8_e4m3fn

        x_ref = torch.randn(3, 21, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        x_fp8 = x_ref.detach().clone().requires_grad_(True)
        dy = torch.randn(3, 21, 512, device=device, dtype=torch.bfloat16)

        y_ref = ref_mod(x_ref)
        y_fp8 = fp8_mod(x_fp8)
        _assert_close_cos(y_fp8, y_ref, f"cpu2cuda_fwd(cache_t={cache_t})")
        y_ref.backward(dy)
        y_fp8.backward(dy)
        assert x_ref.grad is not None and x_fp8.grad is not None
        assert ref_mod.weight.grad is not None and fp8_mod.weight.grad is not None
        _assert_close_cos(x_fp8.grad, x_ref.grad, f"cpu2cuda_dx(cache_t={cache_t})")
        _assert_close_cos(
            fp8_mod.weight.grad, ref_mod.weight.grad, f"cpu2cuda_dw(cache_t={cache_t})"
        )

        # 2. load_state_dict with completely different weights (no manual refresh)
        new_sd = {
            "weight": torch.randn_like(ref_mod.weight) * 0.5,
            "bias": torch.randn_like(ref_mod.bias) * 0.1,
        }
        ref_mod.load_state_dict(new_sd)
        fp8_mod.load_state_dict(new_sd)
        ref_mod.zero_grad(set_to_none=True)
        fp8_mod.zero_grad(set_to_none=True)
        x_ref = torch.randn(2, 19, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        x_fp8 = x_ref.detach().clone().requires_grad_(True)
        dy = torch.randn(2, 19, 512, device=device, dtype=torch.bfloat16)
        y_ref = ref_mod(x_ref)
        y_fp8 = fp8_mod(x_fp8)
        _assert_close_cos(y_fp8, y_ref, f"load_sd_fwd(cache_t={cache_t})")
        y_ref.backward(dy)
        y_fp8.backward(dy)
        assert x_ref.grad is not None and x_fp8.grad is not None
        assert ref_mod.weight.grad is not None and fp8_mod.weight.grad is not None
        _assert_close_cos(x_fp8.grad, x_ref.grad, f"load_sd_dx(cache_t={cache_t})")
        _assert_close_cos(
            fp8_mod.weight.grad, ref_mod.weight.grad, f"load_sd_dw(cache_t={cache_t})"
        )

        # 3. optimizer.step() without calling refresh_fp8_weight()
        opt_ref = torch.optim.SGD(ref_mod.parameters(), lr=5.0)
        opt_fp8 = torch.optim.SGD(fp8_mod.parameters(), lr=5.0)
        with torch.no_grad():
            g_w = torch.randn_like(ref_mod.weight)
            g_b = torch.randn_like(ref_mod.bias)
            ref_mod.weight.grad = g_w.clone()
            fp8_mod.weight.grad = g_w.clone()
            ref_mod.bias.grad = g_b.clone()
            fp8_mod.bias.grad = g_b.clone()
        opt_ref.step()
        opt_fp8.step()
        ref_mod.zero_grad(set_to_none=True)
        fp8_mod.zero_grad(set_to_none=True)
        x_ref = torch.randn(2, 17, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        x_fp8 = x_ref.detach().clone().requires_grad_(True)
        dy = torch.randn(2, 17, 512, device=device, dtype=torch.bfloat16)
        y_ref = ref_mod(x_ref)
        y_fp8 = fp8_mod(x_fp8)
        _assert_close_cos(y_fp8, y_ref, f"opt_step_fwd(cache_t={cache_t})")
        y_ref.backward(dy)
        y_fp8.backward(dy)
        assert x_ref.grad is not None and x_fp8.grad is not None
        _assert_close_cos(x_fp8.grad, x_ref.grad, f"opt_step_dx(cache_t={cache_t})")

        # 4. In-place refresh before backward must trigger saved-tensor version RuntimeError
        x_guard = torch.randn(2, 16, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        y_guard = fp8_mod(x_guard)
        fp8_mod.refresh_fp8_weight()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            y_guard.sum().backward()

    # 5. Fused ConvNeXt MLP + Fused SwiGLU MLP after load_state_dict, opt.step(), and EMA swap
    class _MLPPair(torch.nn.Module):
        def __init__(self, use_fp8: bool) -> None:
            super().__init__()
            pw1 = torch.nn.Linear(512, 1024, bias=True)
            pw2 = torch.nn.Linear(1024, 512, bias=True)
            gu = torch.nn.Linear(512, 1024, bias=False)
            dn = torch.nn.Linear(512, 512, bias=False)
            if use_fp8:
                self.pw1: torch.nn.Linear = FastFP8Linear(pw1, cache_transposed=True)
                self.pw2: torch.nn.Linear = FastFP8Linear(pw2, cache_transposed=True)
                self.gu: torch.nn.Linear = FastFP8Linear(gu, cache_transposed=False)
                self.dn: torch.nn.Linear = FastFP8Linear(dn, cache_transposed=False)
            else:
                self.pw1, self.pw2, self.gu, self.dn = pw1, pw2, gu, dn

    pair_ref = _MLPPair(use_fp8=False).to(device=device, dtype=torch.bfloat16)
    # Create FP8 pair on CPU first, then move to CUDA
    pair_fp8 = _MLPPair(use_fp8=True)
    pair_fp8.load_state_dict(pair_ref.state_dict())
    pair_fp8 = pair_fp8.to(device=device, dtype=torch.bfloat16)

    def _check_fused_mlps(tag: str) -> None:
        h_r = torch.randn(2, 19, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        h_f = h_r.detach().clone().requires_grad_(True)
        res_r = torch.randn_like(h_r, requires_grad=True)
        res_f = res_r.detach().clone().requires_grad_(True)
        alpha_r = torch.randn(2, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        alpha_f = alpha_r.detach().clone().requires_grad_(True)

        pair_ref.zero_grad(set_to_none=True)
        pair_fp8.zero_grad(set_to_none=True)

        y_cn_r = fused_convnext_fp8_mlp(h_r, pair_ref.pw1, pair_ref.pw2)
        y_cn_f = fused_convnext_fp8_mlp(h_f, pair_fp8.pw1, pair_fp8.pw2)
        y_res_r = fused_convnext_fp8_mlp_and_residual(
            res_r, h_r, pair_ref.pw1, pair_ref.pw2, alpha_r
        )
        y_res_f = fused_convnext_fp8_mlp_and_residual(
            res_f, h_f, pair_fp8.pw1, pair_fp8.pw2, alpha_f
        )
        y_sw_r = fused_swiglu_fp8_mlp(h_r, pair_ref.gu, pair_ref.dn)
        y_sw_f = fused_swiglu_fp8_mlp(h_f, pair_fp8.gu, pair_fp8.dn)

        _assert_close_cos(y_cn_f, y_cn_r, f"{tag}_convnext_fwd")
        _assert_close_cos(y_res_f, y_res_r, f"{tag}_convnext_res_fwd")
        _assert_close_cos(y_sw_f, y_sw_r, f"{tag}_swiglu_fwd")

        w_loss = torch.randn_like(y_cn_r)
        ((y_cn_r + y_res_r + y_sw_r) * w_loss).sum().backward()
        ((y_cn_f + y_res_f + y_sw_f) * w_loss).sum().backward()

        assert h_r.grad is not None and h_f.grad is not None
        _assert_close_cos(h_f.grad, h_r.grad, f"{tag}_dh")
        for name, pr in pair_ref.named_parameters():
            pf = dict(pair_fp8.named_parameters())[name]
            assert pr.grad is not None and pf.grad is not None
            _assert_close_cos(pf.grad, pr.grad, f"{tag}_grad_{name}")

    _check_fused_mlps("cpu2cuda")

    # Mutate via optimizer.step() without refresh
    opt_r = torch.optim.SGD(pair_ref.parameters(), lr=2.0)
    opt_f = torch.optim.SGD(pair_fp8.parameters(), lr=2.0)
    with torch.no_grad():
        for (_n, pr), (_, pf) in zip(
            pair_ref.named_parameters(), pair_fp8.named_parameters(), strict=True
        ):
            g = torch.randn_like(pr)
            pr.grad = g.clone()
            pf.grad = g.clone()
    opt_r.step()
    opt_f.step()
    _check_fused_mlps("after_opt_step")

    # EMA swap in train() mode (both inside swap and after restore)
    ema_r = DualCPUEMA(pair_ref, decays=(0.5, 0.5), update_every=1, dtype=torch.bfloat16)
    ema_f = DualCPUEMA(pair_fp8, decays=(0.5, 0.5), update_every=1, dtype=torch.bfloat16)
    with torch.no_grad():
        for pr, pf in zip(pair_ref.parameters(), pair_fp8.parameters(), strict=True):
            delta = torch.randn_like(pr) * 0.5
            pr.add_(delta)
            pf.add_(delta)
    ema_r.maybe_update(pair_ref, step=1, force=True)
    ema_f.maybe_update(pair_fp8, step=1, force=True)
    with ema_r.swap_to_model(pair_ref, "fast"), ema_f.swap_to_model(pair_fp8, "fast"):
        _check_fused_mlps("inside_ema_swap_train")
    _check_fused_mlps("after_ema_swap_restore")

    # 6. load_training_checkpoint automatically refreshes FP8 weights without manual refresh
    cfg_small = UDiTConfig(
        latent_channels=32,
        d_txt=512,
        c_conv=512,
        conv_expansion=2,
        n_enc_conv=1,
        n_dec_conv=1,
        d_model=512,
        n_heads=8,
        d_head=64,
        d_ffn=1024,
        n_dit_blocks=2,
        n_text_refiner=1,
        time_sin_dim=128,
        d_dino=64,
        repa_tap_block=0,
        grad_checkpointing="none",
    )
    m_src = UDiTModel(cfg_small).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        m_src.out_conv.weight.normal_(0, 0.02)
        m_src.adaln_dit.weight.normal_(0, 0.02)
        m_src.adaln_conv.weight.normal_(0, 0.02)
    opt_s = HybridOptimizer(m_src, fp32_master_weights=False, use_8bit_adamw=False)
    ema_s = DualCPUEMA(m_src, update_every=10, dtype=torch.bfloat16)
    wsd_s = WSDSchedule(warmup_steps=10)
    ckpt_p, _ = save_training_checkpoint(
        tmp_path,
        m_src,
        opt_s,
        ema_s,
        wsd_s,
        step=1,
        seen_images=2,
        config={},
        save_ema_export=False,
    )
    m_dst = UDiTModel(cfg_small).to(device=device, dtype=torch.bfloat16)
    m_dst.enable_fp8_linear()
    # Deliberately call load_training_checkpoint WITHOUT manual refresh_fp8_weights()
    load_training_checkpoint(ckpt_p, m_dst)
    x_t = torch.randn(2, 32, 16, 16, device=device, dtype=torch.bfloat16)
    t_in = torch.rand(2, device=device, dtype=torch.float32)
    txt = torch.randn(2, 8, 512, device=device, dtype=torch.bfloat16)
    tmask = torch.ones(2, 8, device=device, dtype=torch.uint8)
    m_src.train()
    m_dst.train()
    y_src = m_src(x_t, t_in, txt, tmask, mask_ratio=0.0).v_pred
    y_dst = m_dst(x_t, t_in, txt, tmask, mask_ratio=0.0).v_pred
    _assert_close_cos(y_dst, y_src, "ckpt_auto_refresh_fwd", min_cos=0.98)

    # 6b. Regional compile_blocks + FastFP8Linear must not recompile across optimizer steps
    m_dst.compile_blocks(dynamic=True)
    opt_dst = torch.optim.SGD(m_dst.parameters(), lr=1e-2)
    y_warm = m_dst(x_t, t_in, txt, tmask, mask_ratio=0.0).v_pred
    y_warm.sum().backward()
    opt_dst.step()
    opt_dst.zero_grad(set_to_none=True)
    m_dst.refresh_fp8_weights()
    frames_before = int(torch._dynamo.utils.counters["frames"]["total"])
    for _ in range(3):
        y_step = m_dst(x_t, t_in, txt, tmask, mask_ratio=0.0).v_pred
        y_step.sum().backward()
        opt_dst.step()
        opt_dst.zero_grad(set_to_none=True)
        m_dst.refresh_fp8_weights()
    frames_after = int(torch._dynamo.utils.counters["frames"]["total"])
    assert frames_after == frames_before, (
        f"Unexpected Dynamo recompilations across FP8 steps: {frames_before} -> {frames_after}"
    )

    # 7. Manual backward gradient dtypes (mixed gamma/beta dtypes and mixed grad_out/x/bias dtypes)
    x_n = torch.randn(2, 16, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(128, device=device, dtype=torch.bfloat16, requires_grad=True)
    gb = torch.randn(2, 128, device=device, dtype=torch.float32, requires_grad=True)
    bb = torch.randn(2, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    out_d = fused_rmsnorm_adaln(x_n, nw, gb, bb, 1e-6)
    out_d.backward(torch.randn_like(out_d))
    assert x_n.grad is not None and x_n.grad.dtype == torch.bfloat16
    assert gb.grad is not None and gb.grad.dtype == torch.float32
    assert bb.grad is not None and bb.grad.dtype == torch.bfloat16

    xp = torch.randn(20, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    nwp = torch.ones(128, device=device, dtype=torch.bfloat16, requires_grad=True)
    gbp = torch.randn(2, 128, device=device, dtype=torch.float32, requires_grad=True)
    bbp = torch.randn(2, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 8, 16], device=device, dtype=torch.int32)
    bidx = torch.tensor([0] * 8 + [1] * 8 + [0] * 4, device=device, dtype=torch.int32)
    vu8 = torch.tensor([1] * 16 + [0] * 4, device=device, dtype=torch.uint8)
    out_p = fused_rmsnorm_adaln_packed(xp, nwp, gbp, bbp, cu, bidx, vu8, 1e-6)
    out_p.backward(torch.randn_like(out_p))
    assert gbp.grad is not None and gbp.grad.dtype == torch.float32
    assert bbp.grad is not None and bbp.grad.dtype == torch.bfloat16

    lin_dt = FastFP8Linear(
        torch.nn.Linear(512, 512, bias=True, device=device, dtype=torch.bfloat16)
    )
    with torch.no_grad():
        lin_dt.bias = torch.nn.Parameter(lin_dt.bias.float())
    x_dt = torch.randn(2, 16, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    y_dt = _FastFP8LinearFn.apply(
        x_dt, lin_dt.weight, lin_dt.bias, lin_dt._w_fp8, lin_dt._w_fp8_t, lin_dt._w_scale
    )
    y_dt.backward(torch.randn_like(y_dt, dtype=torch.float32))
    assert x_dt.grad is not None and x_dt.grad.dtype == torch.bfloat16
    assert lin_dt.bias.grad is not None and lin_dt.bias.grad.dtype == torch.float32

    # 8. FastFP8Linear init & CPU->CUDA inside torch.inference_mode() must not crash
    with torch.inference_mode():
        lin_inf = FastFP8Linear(
            torch.nn.Linear(512, 512, bias=False, dtype=torch.bfloat16), cache_transposed=True
        ).to(device=device, dtype=torch.bfloat16)
        assert not lin_inf._w_fp8.is_inference()
        assert lin_inf._w_fp8_t is not None and not lin_inf._w_fp8_t.is_inference()
        y_inf = lin_inf(torch.randn(2, 16, 512, device=device, dtype=torch.bfloat16))
        assert torch.isfinite(y_inf).all().item()

    # 9. Standalone torch.compile(FastFP8Linear) auto-refreshes after opt.step() with 0 recompiles
    lin_c_ref = torch.nn.Linear(512, 512, bias=True, device=device, dtype=torch.bfloat16)
    lin_c_fp8 = FastFP8Linear(
        torch.nn.Linear(512, 512, bias=True, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    lin_c_fp8.load_state_dict(lin_c_ref.state_dict())
    compiled_lin = torch.compile(lin_c_fp8, dynamic=True, fullgraph=True)
    x_c = torch.randn(2, 16, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    y_c0 = compiled_lin(x_c)
    y_c0.sum().backward()
    opt_cr = torch.optim.SGD(lin_c_ref.parameters(), lr=5.0)
    opt_cf = torch.optim.SGD(lin_c_fp8.parameters(), lr=5.0)
    c_frames_before = int(torch._dynamo.utils.counters["frames"]["total"])
    for _ in range(3):
        with torch.no_grad():
            gw = torch.randn_like(lin_c_ref.weight)
            gb_c = torch.randn_like(lin_c_ref.bias)
            lin_c_ref.weight.grad = gw.clone()
            lin_c_fp8.weight.grad = gw.clone()
            lin_c_ref.bias.grad = gb_c.clone()
            lin_c_fp8.bias.grad = gb_c.clone()
        opt_cr.step()
        opt_cf.step()
        opt_cr.zero_grad(set_to_none=True)
        opt_cf.zero_grad(set_to_none=True)
        # Deliberately omit refresh_fp8_weight()!
        y_cf = compiled_lin(x_c)
        y_cr = lin_c_ref(x_c)
        _assert_close_cos(y_cf, y_cr, "compiled_standalone_no_refresh")
        y_cf.sum().backward()
    assert int(torch._dynamo.utils.counters["frames"]["total"]) == c_frames_before


def test_fp8_triton_nan_inf_propagation_and_gelu_staircase() -> None:
    """Verify NaN/±inf never clamp to finite ±448/±57344 and GELU amax matches on (-5.6,-5.0]."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton FP8 NaN/inf tests")

    device = torch.device("cuda")
    torch.manual_seed(102)

    # 1. Generic row / dual quantizers on NaN and ±inf
    for op in (
        torch.ops.udit.quant_fp8_e4m3_row,
        torch.ops.udit.quant_fp8_e4m3_dual,
        torch.ops.udit.quant_fp8_e5m2_dual,
    ):
        x_nan = torch.randn(37, 512, device=device, dtype=torch.bfloat16)
        x_nan[11, 23] = float("nan")
        res = op(x_nan)
        q_row, scale = res[0], res[-1]
        assert torch.isnan(scale).item(), f"{op}: NaN disappeared from scale ({scale.item()})"
        assert torch.isnan(q_row.float()).any().item(), (
            f"{op}: NaN disappeared from quantized output"
        )

        for inf_val in (float("inf"), -float("inf")):
            x_inf = torch.randn(37, 512, device=device, dtype=torch.bfloat16)
            x_inf[5, 7] = inf_val
            res_i = op(x_inf)
            q_i, sc_i = res_i[0], res_i[-1]
            assert not torch.isfinite(sc_i).item(), f"{op}: {inf_val} produced finite scale"
            assert not torch.isfinite(q_i[5, 7].float()).item(), (
                f"{op}: {inf_val} silently clamped to finite {q_i[5, 7].float().item()}"
            )

    # 2. GELU fwd & bwd on NaN, -inf, +inf
    x_g = torch.randn(37, 512, device=device, dtype=torch.bfloat16)
    b_g = torch.randn(512, device=device, dtype=torch.bfloat16) * 0.1

    x_g_nan = x_g.clone()
    x_g_nan[3, 9] = float("nan")
    gq_nan, gs_nan = torch.ops.udit.bias_gelu_quant_fp8_e4m3_row(x_g_nan, b_g)
    assert torch.isnan(gs_nan).item()
    assert torch.isnan(gq_nan.float()).any().item()

    # GELU(-inf) == 0.0 (NOT (-inf)*0 = NaN -> ±448!)
    x_g_ninf = x_g.clone()
    x_g_ninf[4, 17] = -float("inf")
    gq_ninf, gs_ninf = torch.ops.udit.bias_gelu_quant_fp8_e4m3_row(x_g_ninf, b_g)
    assert torch.isfinite(gs_ninf).item()
    assert gq_ninf[4, 17].float().item() == 0.0

    # All -inf in GELU -> exact zeros and scale == 1.0
    x_all_ninf = torch.full((32, 512), -float("inf"), device=device, dtype=torch.bfloat16)
    gq_all_ninf, gs_all_ninf = torch.ops.udit.bias_gelu_quant_fp8_e4m3_row(x_all_ninf, b_g)
    assert gs_all_ninf.item() == 1.0
    assert (gq_all_ninf.float() == 0.0).all().item()

    # GELU(+inf) -> non-finite scale & non-finite q at +inf slot
    x_g_pinf = x_g.clone()
    x_g_pinf[2, 5] = float("inf")
    gq_pinf, gs_pinf = torch.ops.udit.bias_gelu_quant_fp8_e4m3_row(x_g_pinf, b_g)
    assert not torch.isfinite(gs_pinf).item()
    assert not torch.isfinite(gq_pinf[2, 5].float()).item()

    # GELU backward on -inf (must give exact 0.0, not NaN -> ±57344 / ±448) and NaN (must stay NaN)
    dg = torch.randn(37, 512, device=device, dtype=torch.bfloat16)
    dz_q, dz_t, dz_s, g_t, db1 = torch.ops.udit.gelu_bwd_quant_fp8_e5m2_dual_and_gt(
        dg, x_g_ninf, b_g, gs_ninf
    )
    assert torch.isfinite(dz_s).item()
    assert dz_q[4, 17].float().item() == 0.0
    assert g_t[17, 4].float().item() == 0.0
    assert torch.isfinite(db1).all().item()

    dg_nan = dg.clone()
    dg_nan[6, 12] = float("nan")
    dz_q_n, _, dz_s_n, _, db1_n = torch.ops.udit.gelu_bwd_quant_fp8_e5m2_dual_and_gt(
        dg_nan, x_g, b_g, gs_ninf
    )
    assert torch.isnan(dz_s_n).item()
    assert torch.isnan(dz_q_n.float()).any().item()
    assert torch.isnan(db1_n[12]).item()

    # 3-point GELU amax accuracy on the FP32 erff staircase region (-5.6, -5.0]
    b_zero = torch.zeros(512, device=device, dtype=torch.float32)
    z_stair = torch.linspace(-5.5, -5.4, 32 * 512, device=device, dtype=torch.float32).view(32, 512)
    _, sc_stair = torch.ops.udit.bias_gelu_quant_fp8_e4m3_row(z_stair, b_zero)
    _, sc_right = torch.ops.udit.bias_gelu_quant_fp8_e4m3_row(
        z_stair.max().view(1, 1), torch.zeros(1, device=device, dtype=torch.float32)
    )
    exact_amax = (
        (0.5 * z_stair * (1.0 + torch.erf(z_stair * 0.7071067811865476))).abs().max().item()
    )
    got_amax = float(sc_stair.item()) * 448.0
    right_amax = float(sc_right.item()) * 448.0
    assert got_amax > right_amax * 1.015, (
        f"Expected staircase fallback to beat right endpoint: "
        f"got={got_amax:.9e}, right={right_amax:.9e}"
    )
    assert abs(got_amax - exact_amax) / exact_amax < 1e-4, (
        f"GELU staircase amax mismatch: got={got_amax:.9e}, exact={exact_amax:.9e}"
    )

    # 3. SwiGLU fwd & bwd on NaN, -inf, +inf
    gu = torch.randn(37, 1024, device=device, dtype=torch.bfloat16)
    gu_nan = gu.clone()
    gu_nan[5, 19] = float("nan")
    sq_n, ss_n = torch.ops.udit.swiglu_quant_fp8_e4m3_row(gu_nan)
    assert torch.isnan(ss_n).item()
    assert torch.isnan(sq_n.float()).any().item()

    # gate = -inf with finite up -> exact 0.0 (NOT (-inf)*0 = NaN -> ±448)
    gu_gninf = gu.clone()
    gu_gninf[3, 10] = -float("inf")
    sq_gn, ss_gn = torch.ops.udit.swiglu_quant_fp8_e4m3_row(gu_gninf)
    assert torch.isfinite(ss_gn).item()
    assert sq_gn[3, 10].float().item() == 0.0

    # up = -inf with positive gate -> non-finite scale & q (NOT silently finite ±448)
    gu_uninf = gu.clone()
    gu_uninf[3, 10] = 2.0
    gu_uninf[3, 512 + 10] = -float("inf")
    sq_un, ss_un = torch.ops.udit.swiglu_quant_fp8_e4m3_row(gu_uninf)
    assert not torch.isfinite(ss_un).item()
    assert not torch.isfinite(sq_un[3, 10].float()).item()

    # SwiGLU bwd: NaN propagates; gate=-inf gives 0.0; ds=NaN propagates
    ds = torch.randn(37, 512, device=device, dtype=torch.bfloat16)
    dgu_q, _, dgu_s, s_t = torch.ops.udit.swiglu_bwd_quant_fp8_e5m2_dual_and_st(ds, gu_gninf, ss_gn)
    assert torch.isfinite(dgu_s).item()
    assert dgu_q[3, 10].float().item() == 0.0
    assert dgu_q[3, 512 + 10].float().item() == 0.0
    assert s_t[10, 3].float().item() == 0.0

    ds_nan = ds.clone()
    ds_nan[7, 4] = float("nan")
    dgu_qn, _, dgu_sn, _ = torch.ops.udit.swiglu_bwd_quant_fp8_e5m2_dual_and_st(ds_nan, gu, ss_gn)
    assert torch.isnan(dgu_sn).item()
    assert torch.isnan(dgu_qn.float()).any().item()


def test_fp8_amax_zero_and_deep_negative_gelu_exact_zeros_and_finite_bwd() -> None:
    """Verify amax==0 (all-zero tensors and GELU with z <= -10) yields exact 0 fwd & finite bwd."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for amax==0 FP8 tests")

    from udit_train.fp8_linear import (
        FastFP8Linear,
        fused_convnext_fp8_mlp,
        fused_swiglu_fp8_mlp,
    )

    device = torch.device("cuda")
    torch.manual_seed(103)

    # 1. All-zero input through FastFP8Linear & fused SwiGLU MLP
    lin = FastFP8Linear(
        torch.nn.Linear(512, 512, bias=False, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    x0 = torch.zeros(2, 19, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    y0 = lin(x0)
    assert (y0 == 0.0).all().item()
    dy = torch.randn_like(y0)
    y0.backward(dy)
    assert x0.grad is not None and torch.isfinite(x0.grad).all().item()
    assert lin.weight.grad is not None and (lin.weight.grad == 0.0).all().item()

    gu = FastFP8Linear(torch.nn.Linear(512, 1024, bias=False, device=device, dtype=torch.bfloat16))
    dn = FastFP8Linear(torch.nn.Linear(512, 512, bias=False, device=device, dtype=torch.bfloat16))
    x_sw = torch.zeros(2, 17, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    y_sw = fused_swiglu_fp8_mlp(x_sw, gu, dn)
    assert (y_sw == 0.0).all().item()
    y_sw.backward(torch.randn_like(y_sw))
    assert x_sw.grad is not None and torch.isfinite(x_sw.grad).all().item()
    assert (x_sw.grad == 0.0).all().item()
    assert gu.weight.grad is not None and torch.isfinite(gu.weight.grad).all().item()
    assert dn.weight.grad is not None and torch.isfinite(dn.weight.grad).all().item()

    # 2. All z <= -10 in GELU -> amax == 0 -> exact 0.0 forward & finite backward matching BF16
    z_neg = torch.full((37, 512), -12.0, device=device, dtype=torch.bfloat16)
    b_neg = torch.full((512,), -1.0, device=device, dtype=torch.bfloat16)
    gq, gs = torch.ops.udit.bias_gelu_quant_fp8_e4m3_row(z_neg, b_neg)
    assert gs.item() == 1.0
    assert (gq.float() == 0.0).all().item()

    pw1_ref = torch.nn.Linear(512, 1024, bias=True, device=device, dtype=torch.bfloat16)
    pw2_ref = torch.nn.Linear(1024, 512, bias=True, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        pw1_ref.weight.mul_(0.01)
        pw1_ref.bias.fill_(-12.0)  # forces z = pw1(h) <= -10 everywhere
        pw2_ref.bias.zero_()
    pw1_fp8 = FastFP8Linear(
        torch.nn.Linear(512, 1024, bias=True, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    pw2_fp8 = FastFP8Linear(
        torch.nn.Linear(1024, 512, bias=True, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    pw1_fp8.load_state_dict(pw1_ref.state_dict())
    pw2_fp8.load_state_dict(pw2_ref.state_dict())

    h_r = torch.randn(2, 19, 512, device=device, dtype=torch.bfloat16, requires_grad=True) * 0.1
    h_f = h_r.detach().clone().requires_grad_(True)
    h_r.retain_grad()
    h_f.retain_grad()
    dy_c = torch.randn(2, 19, 512, device=device, dtype=torch.bfloat16)
    out_r = fused_convnext_fp8_mlp(h_r, pw1_ref, pw2_ref)
    out_f = fused_convnext_fp8_mlp(h_f, pw1_fp8, pw2_fp8)
    assert (out_f == 0.0).all().item()
    assert (out_r == 0.0).all().item()
    out_r.backward(dy_c)
    out_f.backward(dy_c)
    for tensor_name, t in [
        ("h.grad", h_f.grad),
        ("pw1.w.grad", pw1_fp8.weight.grad),
        ("pw1.b.grad", pw1_fp8.bias.grad),
        ("pw2.w.grad", pw2_fp8.weight.grad),
        ("pw2.b.grad", pw2_fp8.bias.grad),
    ]:
        assert t is not None and torch.isfinite(t).all().item(), f"Non-finite {tensor_name}"
    assert torch.allclose(
        pw2_fp8.bias.grad.float(), pw2_ref.bias.grad.float(), atol=1e-2, rtol=1e-2
    )


def test_packed_varlen_transformer_and_udit_parity_with_ckpt_accum_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify packed varlen TransformerBlock & UDiTModel match dense fwd/bwd across regimes."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for packed varlen FlashAttention parity")

    import udit_train.model as model_mod
    from udit_train.model import ConvNeXtBlock, TransformerBlock

    if not model_mod._CAN_VARLEN_FLASH:
        pytest.skip("Varlen FlashAttention unavailable")

    device = torch.device("cuda")
    torch.manual_seed(104)

    # 1. Standalone TransformerBlock packed vs dense (partial & all-empty text padding, use_ckpt)
    b, seq_len, n_vis, d, n_heads, d_ffn = 3, 14, 12, 128, 2, 256
    n_tot = seq_len + n_vis
    blk_dense = TransformerBlock(d, n_heads, d_ffn).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        blk_dense.adaln_tbl.normal_(0, 0.05)
    blk_packed = TransformerBlock(d, n_heads, d_ffn).to(device=device, dtype=torch.bfloat16)
    blk_packed.load_state_dict(blk_dense.state_dict())

    # Row 0: partial text (5 valid), Row 1: full text (14 valid), Row 2: 0 valid text (all pad!)
    text_mask = torch.zeros((b, seq_len), device=device, dtype=torch.uint8)
    text_mask[0, :5] = 1
    text_mask[1, :] = 1
    valid_k = torch.cat(
        [text_mask.bool(), torch.ones((b, n_vis), device=device, dtype=torch.bool)], dim=1
    )
    seqlens = valid_k.sum(dim=1, dtype=torch.int32)
    cu_seqlens = torch.zeros((b + 1,), device=device, dtype=torch.int32)
    torch.cumsum(seqlens, dim=0, out=cu_seqlens[1:])
    total_slots = b * n_tot
    flat_valid = valid_k.reshape(-1)
    dst_slot = torch.where(
        flat_valid, torch.cumsum(flat_valid.to(torch.int64), dim=0) - 1, total_slots
    )
    b_ids_flat = (
        torch.arange(b, device=device, dtype=torch.int32).unsqueeze(1).expand(b, n_tot).reshape(-1)
    )
    batch_idx = torch.zeros((total_slots + 1,), device=device, dtype=torch.int32).index_copy_(
        0, dst_slot, b_ids_flat
    )[:total_slots]
    valid_u8 = (torch.arange(total_slots, device=device, dtype=torch.int32) < cu_seqlens[-1]).to(
        torch.uint8
    )

    cos, sin = compute_3d_mrope_cos_sin(text_mask, b, seq_len, 3, 4, device=device)
    cos_p = (
        torch.zeros((total_slots + 1, 32), device=device, dtype=cos.dtype)
        .index_copy_(0, dst_slot, cos.squeeze(1).reshape(total_slots, 32))[:total_slots]
        .unsqueeze(1)
        .contiguous()
    )
    sin_p = (
        torch.zeros((total_slots + 1, 32), device=device, dtype=sin.dtype)
        .index_copy_(0, dst_slot, sin.squeeze(1).reshape(total_slots, 32))[:total_slots]
        .unsqueeze(1)
        .contiguous()
    )

    x_d = torch.randn(b, n_tot, d, device=device, dtype=torch.bfloat16, requires_grad=True)
    mod_d = torch.randn(b, 6, d, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_p_src = x_d.detach().clone().requires_grad_(True)
    mod_p = mod_d.detach().clone().requires_grad_(True)

    y_d = blk_dense(x_d, mod_d, cos, sin, attn_mask=valid_k.unsqueeze(1).unsqueeze(2))
    z_p_in = torch.zeros((total_slots + 1, d), device=device, dtype=torch.bfloat16).index_copy(
        0, dst_slot, x_p_src.reshape(total_slots, d)
    )[:total_slots]
    y_p = blk_packed(
        z_p_in, mod_p, cos_p, sin_p, None, False, None, cu_seqlens, n_tot, batch_idx, valid_u8
    )

    vis_packed_idx = dst_slot.view(b, n_tot)[:, seq_len:].reshape(-1)
    y_d_vis = y_d[:, seq_len:, :]
    y_p_vis = y_p.index_select(0, vis_packed_idx).view(b, n_vis, d)
    assert torch.allclose(y_d_vis.float(), y_p_vis.float(), atol=2.5e-2, rtol=2.5e-2)

    dy_vis = torch.randn_like(y_d_vis)
    (y_d_vis * dy_vis).sum().backward()
    (y_p_vis * dy_vis).sum().backward()
    for (n, pd), (_, pp) in zip(
        blk_dense.named_parameters(), blk_packed.named_parameters(), strict=True
    ):
        assert pd.grad is not None and pp.grad is not None
        cos_g = torch.nn.functional.cosine_similarity(
            pd.grad.float().flatten(), pp.grad.float().flatten(), dim=0
        ).item()
        assert cos_g >= 0.999, (
            f"TransformerBlock packed vs dense grad mismatch for {n}: {cos_g:.6f}"
        )
    assert mod_d.grad is not None and mod_p.grad is not None
    assert torch.allclose(mod_d.grad.float(), mod_p.grad.float(), atol=5e-2, rtol=3e-2)

    # 2. Full UDiTModel packed vs dense with use_ckpt=True, grad_accum=2, multiple buckets,
    #    vis_idx=None + masked, partial & all-empty text_mask, and torch.compile
    cfg = UDiTConfig.micro_test()
    cfg.grad_checkpointing = "full"
    m_dense = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        m_dense.out_conv.weight.normal_(0, 0.02)
        m_dense.adaln_dit.weight.normal_(0, 0.02)
        m_dense.adaln_conv.weight.normal_(0, 0.02)
        for g in m_dense.uskip_gates:
            g.normal_(0, 0.05)

    m_packed = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    m_packed.load_state_dict(m_dense.state_dict())

    m_compiled = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    m_compiled.load_state_dict(m_dense.state_dict())
    m_compiled.compile_blocks(dynamic=True)

    # Buckets: (B, H, W, seq_len, mask_ratio, mask_pattern)
    buckets = [
        # vis_idx=None, partial + all-zero text row
        (3, 128, 128, 16, 0.0, "mixed_empty"),
        # non-square + token masking + partial padding
        (2, 160, 96, 20, 0.5, "partial"),
        # different aspect ratio, vis_idx=None, full valid mask
        (2, 128, 160, 10, 0.0, "full"),
    ]

    m_dense.zero_grad(set_to_none=True)
    m_packed.zero_grad(set_to_none=True)
    m_compiled.zero_grad(set_to_none=True)

    for step_idx, (bs, h, w, sl, mratio, mpat) in enumerate(buckets):
        x_t = torch.randn(bs, 32, h // 8, w // 8, device=device, dtype=torch.bfloat16)
        t_in = torch.rand(bs, device=device, dtype=torch.float32)
        txt = torch.randn(bs, sl, cfg.d_txt, device=device, dtype=torch.bfloat16)
        v_tgt = torch.randn_like(x_t)
        if mpat == "mixed_empty":
            tmask = torch.zeros(bs, sl, device=device, dtype=torch.uint8)
            tmask[0, :6] = 1
            tmask[1, :] = 1
            # row 2 all zeros
        elif mpat == "partial":
            tmask = torch.zeros(bs, sl, device=device, dtype=torch.uint8)
            tmask[0, :7] = 1
            tmask[1, :13] = 1
        else:
            tmask = torch.ones(bs, sl, device=device, dtype=torch.uint8)

        seed = 500 + step_idx
        with monkeypatch.context() as mp:
            mp.setattr(model_mod, "_CAN_VARLEN_FLASH", False)
            out_d = m_dense(
                x_t,
                t_in,
                txt,
                tmask,
                mask_ratio=mratio,
                mask_generator=torch.Generator(device=device).manual_seed(seed),
            )
            loss_d = compute_weighted_rf_loss(out_d.v_pred, v_tgt, out_d.vis_mask_32) / len(buckets)
            loss_d.backward()

        out_p = m_packed(
            x_t,
            t_in,
            txt,
            tmask,
            mask_ratio=mratio,
            mask_generator=torch.Generator(device=device).manual_seed(seed),
        )
        loss_p = compute_weighted_rf_loss(out_p.v_pred, v_tgt, out_p.vis_mask_32) / len(buckets)
        loss_p.backward()

        out_c = m_compiled(
            x_t,
            t_in,
            txt,
            tmask,
            mask_ratio=mratio,
            mask_generator=torch.Generator(device=device).manual_seed(seed),
        )
        loss_c = compute_weighted_rf_loss(out_c.v_pred, v_tgt, out_c.vis_mask_32) / len(buckets)
        loss_c.backward()

        assert torch.allclose(out_d.v_pred.float(), out_p.v_pred.float(), atol=3e-2, rtol=3e-2)
        assert torch.allclose(out_d.v_pred.float(), out_c.v_pred.float(), atol=3e-2, rtol=3e-2)

    checked = 0
    for (n, pd), (_, pp), (_, pc) in zip(
        m_dense.named_parameters(),
        m_packed.named_parameters(),
        m_compiled.named_parameters(),
        strict=True,
    ):
        if pd.grad is None or float(pd.grad.float().norm().item()) < 1e-5:
            continue
        assert pp.grad is not None and pc.grad is not None
        cos_p_g = torch.nn.functional.cosine_similarity(
            pd.grad.float().flatten(), pp.grad.float().flatten(), dim=0
        ).item()
        cos_c_g = torch.nn.functional.cosine_similarity(
            pd.grad.float().flatten(), pc.grad.float().flatten(), dim=0
        ).item()
        assert cos_p_g >= 0.998, f"UDiT packed grad mismatch for {n}: {cos_p_g:.6f}"
        assert cos_c_g >= 0.998, f"UDiT compiled packed grad mismatch for {n}: {cos_c_g:.6f}"
        checked += 1
    assert checked > 20

    # 3. Broadcast cos_dit/sin_dit (shape[0]==1 when B>1) in packed path works without crash
    orig_mrope = model_mod.compute_3d_mrope_cos_sin

    def _broadcast_mrope(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        c_full, s_full = orig_mrope(*args, **kwargs)
        return c_full[:1], s_full[:1]

    x_b = torch.randn(2, 32, 16, 16, device=device, dtype=torch.bfloat16)
    t_b = torch.rand(2, device=device, dtype=torch.float32)
    txt_b = torch.randn(2, 8, cfg.d_txt, device=device, dtype=torch.bfloat16)
    tm_b = torch.ones(2, 8, device=device, dtype=torch.uint8)
    with monkeypatch.context() as mp:
        mp.setattr(model_mod, "compute_3d_mrope_cos_sin", _broadcast_mrope)
        out_bc_packed = m_packed(x_b, t_b, txt_b, tm_b, mask_ratio=0.0).v_pred
        mp.setattr(model_mod, "_CAN_VARLEN_FLASH", False)
        out_bc_dense = m_packed(x_b, t_b, txt_b, tm_b, mask_ratio=0.0).v_pred
    assert torch.allclose(out_bc_packed.float(), out_bc_dense.float(), atol=3e-2, rtol=3e-2)

    # 4. ConvNeXtBlock dilation != (1,1) or padding_mode != 'zeros' bypasses fast 7x7 NHWC op
    for conv_kwargs in (
        {"kernel_size": 7, "padding": 3, "padding_mode": "reflect"},
        {"kernel_size": 7, "padding": 6, "dilation": 2},
    ):
        cn = ConvNeXtBlock(64, expansion=2).to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            cn.adaln_tbl.normal_(0, 0.2)
        cn.dw_conv = torch.nn.Conv2d(64, 64, groups=64, bias=False, **conv_kwargs).to(
            device=device, dtype=torch.bfloat16
        )
        x_cn = torch.randn(2, 8, 8, 64, device=device, dtype=torch.bfloat16)
        mod_cn = torch.randn(2, 3, 64, device=device, dtype=torch.bfloat16)
        out_cn = cn(x_cn, mod_cn)
        # Compute exact reference using standard Conv2d path
        dw_ref = cn.dw_conv(x_cn.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).reshape(2, 64, 64)
        g0 = (mod_cn[:, 0, :] + cn.adaln_tbl[0, :]).unsqueeze(1)
        b0 = (mod_cn[:, 1, :] + cn.adaln_tbl[1, :]).unsqueeze(1)
        a2 = (mod_cn[:, 2, :] + cn.adaln_tbl[2, :]).unsqueeze(1)
        h_ref = cn.norm(dw_ref) * (1.0 + g0) + b0
        mlp_ref = cn.pw2(torch.nn.functional.gelu(cn.pw1(h_ref)))
        out_ref = (x_cn.reshape(2, 64, 64) + a2 * mlp_ref).reshape(2, 8, 8, 64)
        assert torch.allclose(out_cn.float(), out_ref.float(), atol=2e-2, rtol=2e-2)


def test_bf16_ema_checkpoint_cross_dtype_and_async_save_race(tmp_path: Path) -> None:
    """Verify BF16<->FP32 EMA checkpoint conversion, writable buffers, and race-free async save."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for async BF16 EMA checkpoint test")

    device = torch.device("cuda")
    torch.manual_seed(105)

    cfg = UDiTConfig.micro_test()
    model = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    opt = HybridOptimizer(model, fp32_master_weights=False, use_8bit_adamw=False)
    wsd = WSDSchedule(warmup_steps=10)

    # 1. Rapid async updates immediately followed by save_training_checkpoint (no manual wait)
    ema_bf16 = DualCPUEMA(
        model, decays=(0.99, 0.999), update_every=1, dtype=torch.bfloat16, async_update=True
    )
    try:
        for s in range(1, 6):
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(torch.randn_like(p) * 0.05)
            ema_bf16.maybe_update(model, step=s, force=True)
            # Save immediately without manual ema_bf16.wait() to test race protection
            ckpt_bf16, ema_export = save_training_checkpoint(
                tmp_path / "bf16_ckpt",
                model,
                opt,
                ema_bf16,
                wsd,
                step=s,
                seen_images=s * 4,
                config={},
                keep_last_k=2,
                save_ema_export=True,
            )
            assert ckpt_bf16.is_file() and ema_export is not None and ema_export.is_file()

        ema_bf16.wait()
        snap_bf16_fast = {k: v.clone() for k, v in ema_bf16.fast.items()}
        snap_bf16_slow = {k: v.clone() for k, v in ema_bf16.slow.items()}
    finally:
        ema_bf16.close()

    # 2. Load BF16 EMA checkpoint into FP32 EMA (and verify writable owned buffers, not mmap views)
    m_fp32_ema = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    ema_fp32 = DualCPUEMA(
        m_fp32_ema, decays=(0.99, 0.999), update_every=1, dtype=torch.float32, async_update=False
    )
    load_training_checkpoint(ckpt_bf16, m_fp32_ema, ema=ema_fp32)
    for k, expected in snap_bf16_fast.items():
        assert ema_fp32.fast[k].dtype == torch.float32
        assert ema_fp32.slow[k].dtype == torch.float32
        assert torch.equal(ema_fp32.fast[k], expected.float())
        assert torch.equal(ema_fp32.slow[k], snap_bf16_slow[k].float())
    # Must be writable in-place (would fail on read-only mmap view)
    ema_fp32.maybe_update(m_fp32_ema, step=6, force=True)

    # 3. Save FP32 EMA checkpoint and load it back into BF16 EMA
    opt_fp32 = HybridOptimizer(m_fp32_ema, fp32_master_weights=False, use_8bit_adamw=False)
    with torch.no_grad():
        for k in ema_fp32.fast:
            ema_fp32.fast[k].add_(0.123456)
            ema_fp32.slow[k].sub_(0.054321)
    snap_fp32_fast = {k: v.clone() for k, v in ema_fp32.fast.items()}
    snap_fp32_slow = {k: v.clone() for k, v in ema_fp32.slow.items()}
    ckpt_fp32, _ = save_training_checkpoint(
        tmp_path / "fp32_ckpt",
        m_fp32_ema,
        opt_fp32,
        ema_fp32,
        wsd,
        step=6,
        seen_images=24,
        config={},
        save_ema_export=False,
    )

    m_bf16_reload = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    ema_bf16_reload = DualCPUEMA(
        m_bf16_reload, decays=(0.99, 0.999), update_every=1, dtype=torch.bfloat16, async_update=True
    )
    try:
        load_training_checkpoint(ckpt_fp32, m_bf16_reload, ema=ema_bf16_reload)
        for k, expected_f32 in snap_fp32_fast.items():
            assert ema_bf16_reload.fast[k].dtype == torch.bfloat16
            assert ema_bf16_reload.slow[k].dtype == torch.bfloat16
            assert torch.equal(ema_bf16_reload.fast[k], expected_f32.to(torch.bfloat16))
            assert torch.equal(ema_bf16_reload.slow[k], snap_fp32_slow[k].to(torch.bfloat16))
        # Mutate in-place via async update to verify writable owned CPU storage
        ema_bf16_reload.maybe_update(m_bf16_reload, step=7, force=True)
        ema_bf16_reload.wait()
    finally:
        ema_bf16_reload.close()


def test_bf16_sr_ema_native_and_fallback_correctness() -> None:
    """Verify fused native BF16+SR EMA kernel and PyTorch fallback unbiasedness & edge cases."""
    import shutil

    from udit_train.ema import _resolve_c_compiler

    class _Box(torch.nn.Module):
        def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
            super().__init__()
            for k, v in tensors.items():
                self.register_parameter(k, torch.nn.Parameter(v, requires_grad=False))

    expect_native = sys.platform != "win32" and (_resolve_c_compiler() is not None)
    assert not expect_native or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")

    # 1. Unbiased SR under sub-ULP drift (both positive & negative, w < 0.5 and w >= 0.5)
    for use_native in (True, False):
        for src_dtype in (torch.bfloat16, torch.float32):
            m = _Box(
                {
                    "w_pos": torch.ones(200_000, dtype=src_dtype),
                    "w_neg": torch.full((200_000,), -1.0, dtype=src_dtype),
                }
            )
            ema = DualCPUEMA(
                m,
                decays=(0.99, 0.997),
                update_every=1,
                dtype=torch.bfloat16,
                use_warmup=False,
                async_update=False,
            )
            if use_native and expect_native:
                assert ema._native_bf16_lib is not None
            if not use_native:
                ema._native_bf16_lib = None
            with torch.no_grad():
                m.w_pos.fill_(2.0)
                m.w_neg.fill_(-2.0)
            for s in range(1, 21):
                ema.maybe_update(m, step=s, force=True)
            exp_fast = 2.0 - (0.99**20)
            exp_slow = 2.0 - (0.997**20)
            for sign, key in ((1.0, "w_pos"), (-1.0, "w_neg")):
                mean_fast = float(ema.fast[key].float().mean().item())
                mean_slow = float(ema.slow[key].float().mean().item())
                assert abs(mean_fast - sign * exp_fast) < 1e-3, (
                    f"fast drift mismatch ({key}, native={use_native}, src={src_dtype}): "
                    f"{mean_fast:.6f} vs {sign * exp_fast:.6f}"
                )
                assert abs(mean_slow - sign * exp_slow) < 1e-3, (
                    f"slow drift mismatch ({key}, native={use_native}, src={src_dtype}): "
                    f"{mean_slow:.6f} vs {sign * exp_slow:.6f}"
                )

        # Verify `w >= 0.5` (ge_half=1) branch numerical accuracy on contiguous native & fallback
        m_hi = _Box({"w": torch.full((200_000,), -1.0, dtype=torch.bfloat16)})
        ema_hi = DualCPUEMA(
            m_hi,
            decays=(0.25, 0.5),
            update_every=1,
            dtype=torch.bfloat16,
            use_warmup=False,
            async_update=False,
        )
        if not use_native:
            ema_hi._native_bf16_lib = None
        with torch.no_grad():
            m_hi.w.fill_(3.0)
        ema_hi.maybe_update(m_hi, step=1, force=True)
        assert abs(float(ema_hi.fast["w"].float().mean().item()) - 2.0) < 2e-3
        assert abs(float(ema_hi.slow["w"].float().mean().item()) - 1.0) < 2e-3

    # 2. Non-8-aligned lengths, empty tensor, AVX2 + scalar-tail non-finite preservation, +/-0.0
    for use_native in (True, False):
        shapes = {
            f"p_{n}": torch.full((n,), 1.0, dtype=torch.bfloat16) for n in (0, 1, 7, 8, 9, 17)
        }
        edge_avx = torch.tensor(
            [0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1.0, -1.0, 3.5, 0.25],
            dtype=torch.bfloat16,
        )
        # Length 5 (< 8) forces all edge values through the scalar C tail.
        edge_tail = torch.tensor(
            [0.0, -0.0, float("inf"), float("-inf"), float("nan")],
            dtype=torch.bfloat16,
        )
        # Start EMA shadow finite (0.0) so lerp(0, +/-inf, w) yields +/-inf, not inf - inf = nan.
        shapes["edge_avx"] = torch.zeros_like(edge_avx)
        shapes["edge_tail"] = torch.zeros_like(edge_tail)
        m = _Box(shapes)
        ema = DualCPUEMA(
            m,
            decays=(0.9, 0.99),
            update_every=1,
            dtype=torch.bfloat16,
            use_warmup=False,
            async_update=False,
        )
        if use_native and expect_native:
            assert ema._native_bf16_lib is not None
        if not use_native:
            ema._native_bf16_lib = None
        with torch.no_grad():
            for name, p in m.named_parameters():
                if name == "edge_avx":
                    p.copy_(edge_avx)
                elif name == "edge_tail":
                    p.copy_(edge_tail)
                else:
                    p.fill_(2.0)
        ema.maybe_update(m, step=1, force=True)
        for sh_dict in (ema.fast, ema.slow):
            assert sh_dict["p_0"].numel() == 0
            for e_key in ("edge_avx", "edge_tail"):
                e_out = sh_dict[e_key]
                assert float(e_out[0].item()) == 0.0
                assert float(e_out[1].item()) == 0.0
                assert torch.isposinf(e_out[2])
                assert torch.isneginf(e_out[3])
                assert torch.isnan(e_out[4])
            assert torch.isfinite(sh_dict["edge_avx"][5:]).all()

    # 3. Non-contiguous fallback safety + sync/async exact determinism for BF16 EMA
    m_nc = _Box({"mat": torch.ones((16, 16), dtype=torch.bfloat16)})
    ema_nc = DualCPUEMA(
        m_nc, decays=(0.9, 0.99), update_every=1, dtype=torch.bfloat16, use_warmup=False
    )
    src_nc = torch.full((16, 16), 3.0, dtype=torch.bfloat16).t()
    assert not src_nc.is_contiguous()
    ema_nc._lerp_from_cpu_buf("mat", src_nc, 0.5, 0.1)
    assert torch.isfinite(ema_nc.fast["mat"]).all()
    assert float(ema_nc.fast["mat"].float().mean().item()) > 1.9

    torch.manual_seed(77)
    m_det = UDiTModel(UDiTConfig.micro_test()).to(dtype=torch.bfloat16)
    ema_sync = DualCPUEMA(
        m_det, decays=(0.99, 0.999), update_every=1, dtype=torch.bfloat16, async_update=False
    )
    ema_async = DualCPUEMA(
        m_det, decays=(0.99, 0.999), update_every=1, dtype=torch.bfloat16, async_update=True
    )
    try:
        for s in (1, 2, 3):
            with torch.no_grad():
                for p in m_det.parameters():
                    p.add_(0.02 * s)
            ema_sync.maybe_update(m_det, step=s)
            ema_async.maybe_update(m_det, step=s)
            ema_async.wait_for_copy()
        ema_async.wait()
        for k in ema_sync.fast:
            assert torch.equal(ema_async.fast[k], ema_sync.fast[k])
            assert torch.equal(ema_async.slow[k], ema_sync.slow[k])
    finally:
        ema_async.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton FP8 tests")
def test_fp8_quant_tail_blocks_empty_inputs_and_cache_edge_cases() -> None:
    """Verify n_blocks > MAX_BLOCKS tail peaks/NaNs, 0-row ops, and FP8 cache freshness."""
    from udit_train.fp8_linear import (
        FastFP8Linear,
        _quant_fp8_e4m3_row_eager,
        fused_convnext_fp8_mlp,
        fused_swiglu_fp8_mlp,
    )

    device = torch.device("cuda")
    torch.manual_seed(11)

    # 1. n_blocks > MAX_BLOCKS (256k elements -> peak & NaN exclusively in the last tail block)
    n_rows, n_cols = 512, 512
    x = torch.randn((n_rows, n_cols), device=device, dtype=torch.bfloat16) * 0.1
    x[-1, -1] = 320.0
    _, s_row = torch.ops.udit.quant_fp8_e4m3_row(x)
    _, _, s_dual = torch.ops.udit.quant_fp8_e4m3_dual(x)
    _, _, s_e5 = torch.ops.udit.quant_fp8_e5m2_dual(x)
    assert abs(float(s_row.item()) - 320.0 / 448.0) < 0.05
    assert abs(float(s_dual.item()) - 320.0 / 448.0) < 0.05
    assert abs(float(s_e5.item()) - 320.0 / 57344.0) < 1e-3

    x_nan = x.clone()
    x_nan[-1, -1] = float("nan")
    assert torch.isnan(torch.ops.udit.quant_fp8_e4m3_row(x_nan)[1]).item()
    assert torch.isnan(torch.ops.udit.quant_fp8_e4m3_dual(x_nan)[2]).item()
    assert torch.isnan(torch.ops.udit.quant_fp8_e5m2_dual(x_nan)[2]).item()

    # 2. Empty 0-row tensors across all 6 quantization triton_ops + eager fallback
    z0 = torch.empty((0, 64), device=device, dtype=torch.bfloat16)
    b0 = torch.zeros((64,), device=device, dtype=torch.bfloat16)
    gu0 = torch.empty((0, 128), device=device, dtype=torch.bfloat16)
    for fn_res in (
        torch.ops.udit.quant_fp8_e4m3_row(z0),
        torch.ops.udit.quant_fp8_e4m3_dual(z0),
        torch.ops.udit.quant_fp8_e5m2_dual(z0),
        torch.ops.udit.bias_gelu_quant_fp8_e4m3_row(z0, b0),
        torch.ops.udit.swiglu_quant_fp8_e4m3_row(gu0),
        _quant_fp8_e4m3_row_eager(z0),
    ):
        scale = fn_res[-1]
        assert torch.isfinite(scale).item() and float(scale.item()) == 1.0
    dz_q, dz_t, dz_s, g_t, db = torch.ops.udit.gelu_bwd_quant_fp8_e5m2_dual_and_gt(
        z0, z0, b0, torch.ones((), device=device, dtype=torch.float32)
    )
    assert dz_q.shape == (0, 64) and dz_t.shape == (64, 0) and g_t.shape == (64, 0)
    assert float(dz_s.item()) == 1.0 and torch.equal(db, torch.zeros_like(b0))

    # 3. Stale FP8 cache protection under inference_mode() and eval() -> .data -> train()
    base = torch.nn.Linear(64, 64, bias=False, device=device, dtype=torch.bfloat16)
    lin = FastFP8Linear(base, cache_transposed=True)
    inp = torch.randn((32, 64), device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        y1 = lin(inp)
        lin.weight.mul_(-1.0)
        y2 = lin(inp)
    cos_inf = torch.nn.functional.cosine_similarity(
        y1.float().reshape(-1), (-y2).float().reshape(-1), dim=0
    ).item()
    assert cos_inf > 0.99

    lin.eval()
    lin.weight.data.neg_()
    lin.train()
    y3 = lin(inp)
    cos_tr = torch.nn.functional.cosine_similarity(
        y1.float().reshape(-1), y3.float().reshape(-1), dim=0
    ).item()
    assert cos_tr > 0.99

    # 4. Partial requires_grad=False + non-contiguous grad_output
    pw1 = FastFP8Linear(
        torch.nn.Linear(64, 128, bias=True, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    pw2 = FastFP8Linear(
        torch.nn.Linear(128, 64, bias=False, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    pw1.weight.requires_grad_(False)
    pw2.weight.requires_grad_(False)
    h = torch.randn((32, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
    dy_nc = torch.randn((64, 32), device=device, dtype=torch.bfloat16).t()
    assert not dy_nc.is_contiguous()
    y_cn = fused_convnext_fp8_mlp(h, pw1, pw2)
    y_cn.backward(dy_nc)
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert pw1.weight.grad is None and pw2.weight.grad is None
    assert pw1.bias.grad is not None and torch.isfinite(pw1.bias.grad).all()

    w_gu = FastFP8Linear(
        torch.nn.Linear(64, 128, bias=False, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    w_dn = FastFP8Linear(
        torch.nn.Linear(64, 64, bias=False, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    w_gu.weight.requires_grad_(False)
    h2 = torch.randn((32, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
    y_sw = fused_swiglu_fp8_mlp(h2, w_gu, w_dn)
    y_sw.backward(dy_nc)
    assert h2.grad is not None and torch.isfinite(h2.grad).all()
    assert w_gu.weight.grad is None and w_dn.weight.grad is not None


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for varlen FlashAttn opcheck"
)
def test_varlen_flash_opcheck_nan_pad_isolation_and_schedules() -> None:
    """Verify varlen_flash opcheck, NaN-in-pad isolation, L_valid=0, and schedules.py edge cases."""
    from udit_train.schedules import LinearSchedule, shift_timesteps

    device = torch.device("cuda")
    torch.manual_seed(19)

    # 1. opcheck on varlen_flash_fwd with trailing padded slots (cu_seqlens[-1] < T_buf)
    t_buf, n_heads, d_head = 64, 4, 64
    q = torch.randn((t_buf, n_heads, d_head), device=device, dtype=torch.bfloat16)
    k = torch.randn((t_buf, n_heads, d_head), device=device, dtype=torch.bfloat16)
    v = torch.randn((t_buf, n_heads, d_head), device=device, dtype=torch.bfloat16)
    cu = torch.tensor([0, 20, 48], device=device, dtype=torch.int32)
    torch.library.opcheck(
        torch.ops.udit.varlen_flash_fwd,
        (q, k, v, cu, 28),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    # 2. Text pad NaN/Inf isolation (fwd + bwd) and L_valid=0 / seq_len=0
    cfg = UDiTConfig.micro_test()
    model = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    x = torch.randn((2, cfg.latent_channels, 16, 16), device=device, dtype=torch.bfloat16)
    t = torch.tensor([0.3, 0.7], device=device, dtype=torch.float32)
    txt_clean = torch.randn((2, 12, cfg.d_txt), device=device, dtype=torch.bfloat16)
    mask = torch.zeros((2, 12), device=device, dtype=torch.uint8)
    mask[0, :5] = 1
    mask[1, :7] = 1
    txt_poison = txt_clean.clone()
    txt_poison[0, 5:] = float("nan")
    txt_poison[1, 7:] = float("inf")

    out_clean = model(x, t, txt_clean, mask, mask_ratio=0.0, run_repa=False)
    out_poison = model(x, t, txt_poison, mask, mask_ratio=0.0, run_repa=False)
    assert torch.isfinite(out_poison.v_pred).all()
    assert torch.allclose(out_clean.v_pred, out_poison.v_pred, atol=1e-2, rtol=1e-2)
    out_poison.v_pred.float().square().mean().backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # All-masked L_valid=0 and empty seq_len=0
    out_zero = model(x, t, txt_clean, torch.zeros_like(mask), mask_ratio=0.0, run_repa=False)
    assert torch.isfinite(out_zero.v_pred).all()
    out_empty_txt = model(
        x,
        t,
        torch.empty((2, 0, cfg.d_txt), device=device, dtype=torch.bfloat16),
        torch.empty((2, 0), device=device, dtype=torch.uint8),
        mask_ratio=0.0,
        run_repa=False,
    )
    assert torch.isfinite(out_empty_txt.v_pred).all()

    with pytest.raises(ValueError):
        model(x, t, txt_clean, mask, mask_ratio=-0.1, run_repa=False)
    with pytest.raises(ValueError):
        model(x, t, txt_clean, mask, mask_ratio=1.0, run_repa=False)

    # 3. Schedules edge cases
    wsd = WSDSchedule(warmup_steps=0, decay_steps=10, decay_start_step=5, min_lr_ratio=0.1)
    assert wsd.lr_scale(-5) == 1.0
    assert wsd.lr_scale(100) == pytest.approx(0.1)
    wsd2 = WSDSchedule()
    wsd2.load_state_dict(wsd.state_dict())
    assert wsd2.state_dict() == wsd.state_dict()
    lin = LinearSchedule(0.75, 0.25, 0)
    assert lin.value(0) == pytest.approx(0.75)
    lin2 = LinearSchedule(0.75, 0.25, 10)
    assert lin2.value(-5) == pytest.approx(0.75)
    assert lin2.value(20) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        shift_timesteps(torch.tensor([0.5]), alpha=0.0)
    t_empty = sample_stratified_logit_normal_t(0, shift_alpha=2.0, device=device)
    assert t_empty.shape == (0,)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton NS-5 & SR tests"
)
def test_muon_ns5_spiked_overflow_fp32_state_resume_and_cfg_dropout(tmp_path: Path) -> None:
    """Verify FP32-acc NS-5 on spiked/extreme inputs, FP32 opt state resume, and CFG dropout."""
    import warnings

    from train_udit import _apply_cfg_dropout
    from udit_train.optimizers import _newton_schulz_5_bf16_batched, copy_stochastic_bf16_

    device = torch.device("cuda")
    torch.manual_seed(23)

    # 1. Triton NS-5 FP32-acc on rank-1 spiked (norm-balanced 1000:1) & 1e35-scaled vs FP64 ref
    u = torch.randn((2, 1024, 1), device=device, dtype=torch.float32)
    v = torch.randn((2, 1, 1024), device=device, dtype=torch.float32)
    uv = u @ v
    uv = uv / uv.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
    noise = torch.randn((2, 1024, 1024), device=device, dtype=torch.float32)
    noise = noise / noise.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
    spiked = uv + 1e-3 * noise
    for name, mat in (
        ("spiked", spiked),
        ("huge_1e35", torch.randn((2, 1024, 1024), device=device) * 1e35),
    ):
        # FP64 reference
        x64 = mat.double()
        x64 = x64 / (x64.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1) + 1e-7)
        for _ in range(5):
            a64 = x64 @ x64.transpose(-1, -2)
            b64 = -4.7750 * a64 + 2.0315 * (a64 @ a64)
            x64 = 3.4445 * x64 + b64 @ x64
        out = _newton_schulz_5_bf16_batched(mat, ns_steps=5)
        assert torch.isfinite(out).all(), f"{name} produced non-finite output"
        cos = torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), x64.float().reshape(-1), dim=0
        ).item()
        assert cos >= (0.99 if name == "spiked" else 0.9999), f"{name} cos={cos}"

    # 2. Triton Philox stochastic rounding unbiasedness + special float preservation
    src = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1.25], device=device)
    dst = torch.empty_like(src, dtype=torch.bfloat16)
    copy_stochastic_bf16_(dst, src)
    assert torch.isposinf(dst[2]) and torch.isneginf(dst[3]) and torch.isnan(dst[4])
    assert float(dst[5].item()) == 1.25

    # 3. Optimizer load_state_dict preserves FP32 state with zero FutureWarning
    m1 = UDiTModel(UDiTConfig.micro_test()).to(device=device, dtype=torch.bfloat16)
    opt1 = HybridOptimizer(m1, fp32_master_weights=True, use_8bit_adamw=False)
    for p in m1.parameters():
        p.grad = torch.randn_like(p) * 0.01
    opt1.step()
    sd = opt1.state_dict()

    m2 = UDiTModel(UDiTConfig.micro_test()).to(device=device, dtype=torch.bfloat16)
    opt2 = HybridOptimizer(m2, fp32_master_weights=True, use_8bit_adamw=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        opt2.load_state_dict(sd)
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]
    for st in opt2.adamw.state.values():
        assert st["exp_avg"].dtype == torch.float32
        assert st["exp_avg_sq"].dtype == torch.float32
    for st in opt2.muon.state.values():
        assert st["master_param"].dtype == torch.float32

    # clip_grad_norm_tensors returns CUDA tensors even when all grads are None
    opt2.zero_grad(set_to_none=True)
    gn_m, gn_a = opt2.clip_grad_norm_tensors()
    assert gn_m.device.type == "cuda" and gn_a.device.type == "cuda"

    # 4. _apply_cfg_dropout edge cases (l_null > seq_len, l_null=0, seq_len=0, bs=0, 3D CPU null)
    txt = torch.randn((4, 6, 32), device=device, dtype=torch.bfloat16)
    msk = torch.ones((4, 6), device=device, dtype=torch.bool)
    null_long = torch.randn((1, 10, 32), device="cpu", dtype=torch.float32)
    te, tm = _apply_cfg_dropout(txt, msk, null_long, drop_prob=1.0)
    assert te.shape == (4, 10, 32) and tm.shape == (4, 10) and te.device.type == "cuda"
    te0, tm0 = _apply_cfg_dropout(
        torch.empty((0, 6, 32), device=device, dtype=torch.bfloat16),
        torch.empty((0, 6), device=device, dtype=torch.uint8),
        null_long,
        drop_prob=0.5,
    )
    assert te0.shape[0] == 0 and tm0.shape[0] == 0


def test_checkpoint_numeric_sort_rng_resume_and_cloud_deferred_delete(tmp_path: Path) -> None:
    """Verify numeric step sort >1M, RNG state resume, and AsyncCloudBackup deferred unlink."""
    from udit_train.checkpointing import AsyncCloudBackup, rotate_checkpoints

    # 1. Numeric sort across 999_999 -> 1_000_001
    for s in (999_999, 1_000_000, 1_000_001):
        (tmp_path / f"ckpt_step_{s:06d}.pt").write_bytes(b"x")
    latest = find_latest_checkpoint(tmp_path)
    assert latest is not None and latest.name == "ckpt_step_1000001.pt"

    # 2. Deferred delete while slow AsyncCloudBackup is still uploading
    started = threading.Event()
    release = threading.Event()
    read_sizes: list[int] = []

    class _SlowUploader:
        def remote_path(self, rel: str) -> str:
            return f"remote:{rel}"

        def upload_file(self, local_path: Path, dst: str) -> None:
            started.set()
            release.wait(timeout=5.0)
            read_sizes.append(len(local_path.read_bytes()))

    backup = AsyncCloudBackup(pipeline_config_path=tmp_path / "missing.yaml", enabled=True)
    backup._uploader = _SlowUploader()
    try:
        old_p = tmp_path / "ckpt_step_999999.pt"
        backup.submit(old_p, "checkpoints/ckpt_step_999999.pt")
        assert started.wait(timeout=3.0)
        rotate_checkpoints(tmp_path, "ckpt_step_", keep_last_k=1, cloud_backup=backup)
        assert old_p.exists(), "file was deleted while upload was still active"
        assert not (tmp_path / "ckpt_step_1000000.pt").exists()
        release.set()
        backup.close(timeout_sec=5.0)
        assert read_sizes == [1]
        assert not old_p.exists(), "deferred unlink did not remove file after upload"
    finally:
        release.set()
        backup.close(timeout_sec=2.0)

    # 3. RNG state save/restore exact continuation
    model = UDiTModel(UDiTConfig.micro_test()).to(dtype=torch.bfloat16)
    opt = HybridOptimizer(model, fp32_master_weights=False, use_8bit_adamw=False)
    ema = DualCPUEMA(model, update_every=1, async_update=False)
    wsd = WSDSchedule()
    torch.manual_seed(12345)
    random.seed(12345)
    ckpt_dir = tmp_path / "rng_ckpts"
    ckpt_p, _ = save_training_checkpoint(
        ckpt_dir, model, opt, ema, wsd, step=5, seen_images=40, config={}
    )
    expected_t = torch.randn(8)
    expected_r = random.random()

    # Mutate RNG then restore from checkpoint
    _ = torch.randn(100)
    _ = random.random()
    load_training_checkpoint(ckpt_p, model, optimizer=opt, ema=ema, wsd=wsd)
    assert torch.equal(torch.randn(8), expected_t)
    assert random.random() == expected_r


def test_wire_validation_lan_chaos_ram_server_quarantine_and_configs(tmp_path: Path) -> None:
    """Chaos/hardening checks for wire.py, lan_dataset.py, ram_server.py, and train configs."""
    import gc
    import socket
    import struct

    import yaml
    from train_udit import _build_udit_config
    from udit_train.wire import (
        WIRE_MAGIC,
        WIRE_VERSION,
        CompactFP8Sample,
        pack_fp8_batch_frame,
        unpack_fp8_batch_frame,
    )

    # 1. Malformed wire frames always raise ValueError
    bad_frames = [
        b"BAD!" + struct.pack("<II", WIRE_VERSION, 2) + b"{}",
        WIRE_MAGIC + struct.pack("<II", 99, 2) + b"{}",
        WIRE_MAGIC + struct.pack("<II", WIRE_VERSION, 0),
        WIRE_MAGIC + struct.pack("<II", WIRE_VERSION, 2) + b"[]",
        WIRE_MAGIC + struct.pack("<II", WIRE_VERSION, 2) + b"{}",
    ]
    for bf in bad_frames:
        with pytest.raises(ValueError):
            unpack_fp8_batch_frame(bf)

    # Zero-length text + dino_scale=0.0 exact roundtrip
    s0 = CompactFP8Sample(
        bucket_hw=(64, 64),
        latent_bytes=b"\x00" * (32 * 8 * 8),
        latent_shape=(32, 8, 8),
        latent_scale=1.0,
        dino_bytes=b"\x00" * (4 * 4 * 64),
        dino_shape=(4, 4, 64),
        dino_scale=0.0,
        text_bytes=b"",
        text_len=0,
        text_dim=16,
        text_scale=1.0,
        has_dino=True,
        orig_id="z0",
        source="s",
        rating="g",
        quality_tag="m",
    )
    frame = pack_fp8_batch_frame([s0])
    hdr, _, _, _, _ = unpack_fp8_batch_frame(frame)
    assert hdr["dino_scales"] == [0.0] and hdr["text_lengths"] == [0]

    # 2. RAMShardServer corrupt shard quarantine + epoch advance + abrupt socket drop + zero leaks
    shard_dir = tmp_path / "shards_512"
    _write_synthetic_fp8_tar(shard_dir / "good.tar", buckets=[(512, 512)], per_bucket=4)
    (shard_dir / "corrupt.tar").write_bytes(b"NOT A VALID TAR" * 64)
    server = RAMShardServer(
        source="local_dir",
        local_dir=tmp_path,
        resolution=512,
        host="127.0.0.1",
        port=0,
        max_ram_gb=0.05,
        min_warmup_samples=4,
        reuse_factor=1,
        max_shard_retries=2,
        max_connections=4,
        seed=9,
    )
    server.start(background=True)
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            h = requests.get(f"{server.url}/health", timeout=2.0).json()
            if h["warmed_up"] and h["buffered_samples"] >= 4:
                break
            time.sleep(0.05)
        assert h["warmed_up"]

        # Abrupt client disconnect mid-request must not crash or leak threads
        host_port = server.url.removeprefix("http://").split(":")
        sock = socket.create_connection((host_port[0], int(host_port[1])), timeout=2.0)
        sock.sendall(b"GET /batch?bs=2&res=512 HTTP/1.1\r\nHost: localhost\r\n\r\n")
        sock.close()

        # Pull valid batch and verify iterator GC cleans up prefetch thread
        ds = FP8BatchIterableDataset(
            source="lan",
            micro_batch_size=2,
            resolution=512,
            lan_url=server.url,
            prefetch_batches=2,
            pin_memory=False,
        )
        it = iter(ds)
        rb = next(it)
        assert rb["latent_u8"].shape == (2, 32, 64, 64)
        ds.close()
        del it, ds
        gc.collect()
        time.sleep(0.2)
        assert not [t for t in threading.enumerate() if t.name.startswith("fp8-")]
    finally:
        server.stop()
    time.sleep(0.1)
    assert not [t for t in threading.enumerate() if t.name.startswith("ram-server-")]

    # 3. Validate all 4 training stage YAML configs
    for name in (
        "stage1_512_mask75_8gb.yaml",
        "stage2a_512_mask65_8gb.yaml",
        "stage2b_512_unmasked_8gb.yaml",
        "stage3_1024_colab_a100.yaml",
    ):
        cfg = yaml.safe_load((ROOT / "configs/train" / name).read_text(encoding="utf-8"))
        uc = _build_udit_config(cfg)
        assert uc.d_txt == 1024
        assert cfg["train"]["micro_batch_size"] * cfg["train"]["grad_accum_steps"] == 256
        assert cfg["ema"]["dtype"] == "bfloat16"
        if "a100" in name:
            assert cfg["model"]["fp8_linear"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU soak test")
def test_udit_training_soak_36_steps_vram_overfit_and_resume(tmp_path: Path) -> None:
    """36-step GPU soak test: zero VRAM leak, zero NaN, mini-batch overfit, save->load->continue."""
    device = torch.device("cuda")
    torch.manual_seed(101)
    torch.cuda.manual_seed_all(101)
    torch.cuda.empty_cache()

    cfg = UDiTConfig.micro_test()
    cfg.fp8_linear = True
    model = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    model.enable_fp8_linear()
    opt = HybridOptimizer(
        model,
        muon_lr=5e-3,
        adamw_lr=5e-4,
        fp32_master_weights=False,
        use_8bit_adamw=True,
    )
    ema = DualCPUEMA(
        model, decays=(0.99, 0.999), update_every=4, dtype=torch.bfloat16, async_update=True
    )
    wsd = WSDSchedule(warmup_steps=4, decay_steps=0)

    # Fixed overfit mini-batch
    bs = 4
    x0 = torch.randn((bs, cfg.latent_channels, 16, 16), device=device, dtype=torch.bfloat16)
    eps = torch.randn_like(x0)
    t = torch.tensor([0.2, 0.4, 0.6, 0.8], device=device, dtype=torch.float32)
    t_b = t.view(bs, 1, 1, 1)
    x_t = ((1.0 - t_b) * x0.float() + t_b * eps.float()).to(torch.bfloat16)
    v_target = (eps.float() - x0.float()).to(torch.bfloat16)
    txt = torch.randn((bs, 8, cfg.d_txt), device=device, dtype=torch.bfloat16)
    txt_mask = torch.ones((bs, 8), device=device, dtype=torch.uint8)

    losses: list[float] = []
    vram_samples_mb: list[float] = []
    try:
        for step in range(1, 25):
            opt.zero_grad(set_to_none=True)
            out = model(x_t, t, txt, txt_mask, mask_ratio=0.0, run_repa=False)
            loss = compute_weighted_rf_loss(out.v_pred, v_target, out.vis_mask_32, 0.1)
            assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
            loss.backward()
            opt.clip_grad_norm_tensors()
            opt.set_lr_scale(wsd.lr_scale(step - 1))
            ema.wait_for_copy()
            opt.step()
            opt.zero_grad(set_to_none=True)
            model.refresh_fp8_weights()
            ema.maybe_update(model, step)
            losses.append(float(loss.item()))
            if step >= 8:
                vram_samples_mb.append(torch.cuda.memory_allocated() / (1024 * 1024))

        # No steady-state VRAM leak (< 8 MiB drift across steps 8..24)
        assert (max(vram_samples_mb) - min(vram_samples_mb)) < 8.0, f"VRAM drift: {vram_samples_mb}"
        # Save checkpoint at step 24
        ckpt_p, _ = save_training_checkpoint(
            tmp_path / "soak_ckpt",
            model,
            opt,
            ema,
            wsd,
            step=24,
            seen_images=24 * bs,
            config={},
        )
    finally:
        ema.close()

    # Load into fresh model/optimizer/EMA and continue steps 25..36
    model2 = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    model2.enable_fp8_linear()
    opt2 = HybridOptimizer(
        model2,
        muon_lr=5e-3,
        adamw_lr=5e-4,
        fp32_master_weights=False,
        use_8bit_adamw=True,
    )
    ema2 = DualCPUEMA(
        model2, decays=(0.99, 0.999), update_every=4, dtype=torch.bfloat16, async_update=True
    )
    wsd2 = WSDSchedule(warmup_steps=4, decay_steps=0)
    try:
        resumed = load_training_checkpoint(ckpt_p, model2, optimizer=opt2, ema=ema2, wsd=wsd2)
        assert resumed["step"] == 24 and resumed["seen_images"] == 24 * bs
        model2.refresh_fp8_weights()

        for step in range(25, 37):
            opt2.zero_grad(set_to_none=True)
            out = model2(x_t, t, txt, txt_mask, mask_ratio=0.0, run_repa=False)
            loss = compute_weighted_rf_loss(out.v_pred, v_target, out.vis_mask_32, 0.1)
            assert torch.isfinite(loss).item(), f"Non-finite loss after resume at step {step}"
            loss.backward()
            opt2.clip_grad_norm_tensors()
            opt2.set_lr_scale(wsd2.lr_scale(step - 1))
            ema2.wait_for_copy()
            opt2.step()
            opt2.zero_grad(set_to_none=True)
            model2.refresh_fp8_weights()
            ema2.maybe_update(model2, step)
            losses.append(float(loss.item()))
    finally:
        ema2.close()

    # Overfit mini-batch must clearly converge over 36 steps
    assert len(losses) == 36
    assert losses[-1] < 0.5 * losses[0], (
        f"Soak overfit did not converge: start={losses[0]:.4f}, end={losses[-1]:.4f}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Red-Team regressions")
def test_redteam_muon_version_bump_and_pinned_slab_fallback_dma_guard() -> None:
    """Lock in Red-Team P0 fixes: BF16Muon/SR _version bump & slab fallback H2D event recording."""
    from udit_train.fp8_linear import FastFP8Linear
    from udit_train.lan_dataset import decode_fp8_batch_frame
    from udit_train.optimizers import copy_stochastic_bf16_
    from udit_train.wire import CompactFP8Sample, pack_fp8_batch_frame

    device = torch.device("cuda")
    torch.manual_seed(303)

    # 1. copy_stochastic_bf16_ must bump _version on in-place Triton write
    dst = torch.zeros((128, 128), device=device, dtype=torch.bfloat16)
    v0 = dst._version
    copy_stochastic_bf16_(dst, torch.ones((128, 128), device=device, dtype=torch.float32))
    assert dst._version > v0

    # 2. BF16Muon.step() fused Triton path must auto-invalidate FastFP8Linear without manual refresh
    lin = FastFP8Linear(
        torch.nn.Linear(128, 128, bias=False, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    lin.weight._udit_optim_group = "muon"
    lin.weight._udit_muon_slices = 1
    opt = BF16Muon([lin.weight], lr=0.1, momentum=0.95, weight_decay=0.0, ns_steps=5)
    x = torch.randn((32, 128), device=device, dtype=torch.bfloat16)
    y0 = lin(x)
    y0.float().square().mean().backward()
    ver_before = lin.weight._version
    opt.step()
    assert lin.weight._version > ver_before
    # Forward WITHOUT manual refresh_fp8_weights() must track the updated weights
    y1_fp8 = lin(x)
    y1_ref = torch.nn.functional.linear(x, lin.weight)
    assert not torch.equal(y1_fp8, y0)
    cos = torch.nn.functional.cosine_similarity(
        y1_fp8.float().reshape(-1), y1_ref.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.99

    # 3. dequantize_batch_on_gpu fallback path must still record H2D event on _slab_lease
    sample = CompactFP8Sample(
        bucket_hw=(64, 64),
        latent_bytes=b"\x38" * (32 * 8 * 8),
        latent_shape=(32, 8, 8),
        latent_scale=1.0,
        dino_bytes=b"\x38" * (4 * 4 * 64),
        dino_shape=(4, 4, 64),
        dino_scale=1.0,
        text_bytes=b"\x38" * (4 * 16),
        text_len=4,
        text_dim=16,
        text_scale=1.0,
        has_dino=True,
        orig_id="rt1",
        source="s",
        rating="g",
        quality_tag="m",
    )
    raw = decode_fp8_batch_frame(pack_fp8_batch_frame([sample]), pin_memory=True)
    # Force fallback by replacing text_mask with a fresh non-slab tensor
    raw["text_mask"] = raw["text_mask"].clone()
    lease = raw.get("_slab_lease")
    assert lease is not None and not lease._has_h2d
    out_gpu = dequantize_batch_on_gpu(raw, device=device, dtype=torch.bfloat16)
    assert lease._has_h2d is True
    assert out_gpu["latent"].device.type == "cuda"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MXFP8 Triton ops")
def test_mxfp8_triton_quantizers_parity_and_edge_cases() -> None:
    """Verify single-pass MXFP8 quantizers on parity, NaN/±Inf, zeros, 1e-12 grads, non-128 M."""
    from udit_train.fp8_linear import (
        FastFP8Linear,
        fused_convnext_fp8_mlp,
        fused_swiglu_fp8_mlp,
    )
    from udit_train.native_ops import is_sm120_mxfp8_available

    if not is_sm120_mxfp8_available():
        pytest.skip("sm_120+ MXFP8 required")

    device = torch.device("cuda")
    torch.manual_seed(404)

    # 1. NaN and +/-Inf propagation
    for bad in (float("nan"), float("inf"), float("-inf")):
        x = torch.randn((37, 128), device=device, dtype=torch.bfloat16)
        x[5, 70] = bad
        qr, sfr = torch.ops.udit.quant_mxfp8_row(x)
        assert not torch.isfinite(qr[5, 64:96].float()).all()
        assert bool((sfr == 255).any().item())
        _qr2, sfr2, _qt2, sfc2 = torch.ops.udit.quant_mxfp8_dual(x)
        assert bool((sfr2 == 255).any().item()) and bool((sfc2 == 255).any().item())

    # 2. Exact zero -> exact zero outputs and sf == 127
    z0 = torch.zeros((37, 128), device=device, dtype=torch.bfloat16)
    qr, sfr, qt, sfc = torch.ops.udit.quant_mxfp8_dual(z0)
    assert bool((qr.float() == 0.0).all().item()) and bool((qt.float() == 0.0).all().item())
    assert bool((sfr == 127).all().item()) and bool((sfc == 127).all().item())

    # 3. GELU(-inf) == 0.0 and SwiGLU(gate=-inf) == 0.0
    x_ninf = torch.full((37, 128), float("-inf"), device=device, dtype=torch.bfloat16)
    b0 = torch.zeros((128,), device=device, dtype=torch.bfloat16)
    gq, gsf = torch.ops.udit.bias_gelu_quant_mxfp8_row(x_ninf, b0)
    assert torch.isfinite(gq.float()).all() and bool((gq.float() == 0.0).all().item())
    assert bool((gsf == 127).all().item())

    gu_ninf = torch.randn((37, 256), device=device, dtype=torch.bfloat16)
    gu_ninf[:, :128] = float("-inf")
    sq, ssf = torch.ops.udit.swiglu_quant_mxfp8_row(gu_ninf)
    assert torch.isfinite(sq.float()).all() and bool((sq.float() == 0.0).all().item())
    assert bool((ssf == 127).all().item())

    # 4. Tiny-gradient (1e-12) parity on non-128 M through ConvNeXt & SwiGLU MXFP8 MLPs
    pw1_ref = torch.nn.Linear(128, 256, bias=True, device=device, dtype=torch.bfloat16)
    pw2_ref = torch.nn.Linear(256, 128, bias=True, device=device, dtype=torch.bfloat16)
    pw1_mx = FastFP8Linear(
        torch.nn.Linear(128, 256, bias=True, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    pw2_mx = FastFP8Linear(
        torch.nn.Linear(256, 128, bias=True, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    pw1_mx.load_state_dict(pw1_ref.state_dict())
    pw2_mx.load_state_dict(pw2_ref.state_dict())
    h_ref = torch.randn((2, 37, 128), device=device, dtype=torch.bfloat16, requires_grad=True)
    h_mx = h_ref.detach().clone().requires_grad_(True)
    dy = torch.randn((2, 37, 128), device=device, dtype=torch.bfloat16) * 1e-12
    pw2_ref(torch.nn.functional.gelu(pw1_ref(h_ref))).backward(dy)
    fused_convnext_fp8_mlp(h_mx, pw1_mx, pw2_mx).backward(dy)
    assert h_ref.grad is not None and h_mx.grad is not None
    assert pw1_ref.weight.grad is not None and pw1_mx.weight.grad is not None
    cos_dh = torch.nn.functional.cosine_similarity(
        h_ref.grad.double().flatten(), h_mx.grad.double().flatten(), dim=0, eps=1e-38
    ).item()
    cos_dw1 = torch.nn.functional.cosine_similarity(
        pw1_ref.weight.grad.double().flatten(),
        pw1_mx.weight.grad.double().flatten(),
        dim=0,
        eps=1e-38,
    ).item()
    assert cos_dh >= 0.99 and cos_dw1 >= 0.99

    gu_ref = torch.nn.Linear(128, 256, bias=False, device=device, dtype=torch.bfloat16)
    dn_ref = torch.nn.Linear(128, 128, bias=False, device=device, dtype=torch.bfloat16)
    gu_mx = FastFP8Linear(
        torch.nn.Linear(128, 256, bias=False, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    dn_mx = FastFP8Linear(
        torch.nn.Linear(128, 128, bias=False, device=device, dtype=torch.bfloat16),
        cache_transposed=True,
    )
    gu_mx.load_state_dict(gu_ref.state_dict())
    dn_mx.load_state_dict(dn_ref.state_dict())
    hs_ref = torch.randn((2, 37, 128), device=device, dtype=torch.bfloat16, requires_grad=True)
    hs_mx = hs_ref.detach().clone().requires_grad_(True)
    g_r, u_r = gu_ref(hs_ref).chunk(2, dim=-1)
    dn_ref(torch.nn.functional.silu(g_r) * u_r).backward(dy)
    fused_swiglu_fp8_mlp(hs_mx, gu_mx, dn_mx).backward(dy)
    assert hs_ref.grad is not None and hs_mx.grad is not None
    cos_sw = torch.nn.functional.cosine_similarity(
        hs_ref.grad.double().flatten(), hs_mx.grad.double().flatten(), dim=0, eps=1e-38
    ).item()
    assert cos_sw >= 0.99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for native sm_120f ops")
def test_native_sm120_train_ops_mxfp8_and_dwconv7x7() -> None:
    """Verify native `libudit_train_ops.so` MXFP8 GEMM (beta=0/1) & dwconv7x7 (fwd/bwd/accum)."""
    from udit_train.native_ops import (
        dwconv7x7_native_bwd,
        dwconv7x7_native_bwd_accum,
        dwconv7x7_native_fwd,
        has_native_train_ops,
        mxfp8_gemm_accum_bf16,
        mxfp8_gemm_bf16,
    )

    if not has_native_train_ops():
        pytest.skip("build/libudit_train_ops.so not built on this host")

    device = torch.device("cuda")
    torch.manual_seed(505)

    # 1. MXFP8 GEMM beta=0.0 and beta=1.0 accumulation
    a = torch.randn((200, 256), device=device, dtype=torch.bfloat16) * 0.5
    b = torch.randn((128, 256), device=device, dtype=torch.bfloat16) * 0.5
    qa, sfa = torch.ops.udit.quant_mxfp8_row(a)
    qb, sfb = torch.ops.udit.quant_mxfp8_row(b)
    ref = a.float() @ b.float().t()
    out = mxfp8_gemm_bf16(qa[:200], sfa, qb, sfb)
    cos0 = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos0 > 0.998

    d_buf = torch.full((200, 128), 42.0, device=device, dtype=torch.bfloat16)
    flag = torch.tensor([0], dtype=torch.int64, device="cpu")
    mxfp8_gemm_accum_bf16(qa[:200], sfa, qb, sfb, d_buf, flag)
    assert torch.allclose(d_buf, out, atol=1e-2, rtol=1e-2)
    flag[0] = 1
    mxfp8_gemm_accum_bf16(qa[:200], sfa, qb, sfb, d_buf, flag)
    cos1 = torch.nn.functional.cosine_similarity(
        d_buf.float().flatten(), (2.0 * ref).flatten(), dim=0
    ).item()
    assert cos1 > 0.998

    # 2. Native dwconv7x7 fwd, bwd, fused dx_add, and accum_dw on square & non-square shapes
    for bs, h, w, c in ((4, 32, 32, 128), (2, 48, 84, 512)):
        x = torch.randn((bs, h, w, c), device=device, dtype=torch.bfloat16)
        wt = torch.randn((c, 1, 7, 7), device=device, dtype=torch.bfloat16)
        dy = torch.randn((bs, h, w, c), device=device, dtype=torch.bfloat16)
        dx_add = torch.randn((bs, h, w, c), device=device, dtype=torch.bfloat16)

        xf = x.float().requires_grad_(True)
        wf = wt.float().requires_grad_(True)
        yf = torch.nn.functional.conv2d(xf.permute(0, 3, 1, 2), wf, padding=3, groups=c).permute(
            0, 2, 3, 1
        )
        yf.backward(dy.float())
        assert xf.grad is not None and wf.grad is not None

        y_nat = dwconv7x7_native_fwd(x, wt)
        assert torch.equal(y_nat, yf.detach().to(torch.bfloat16))

        dx_nat, dw_nat = dwconv7x7_native_bwd(dy, x, wt, dx_add, True, True)
        cos_dx = torch.nn.functional.cosine_similarity(
            dx_nat.float().flatten(), (xf.grad + dx_add.float()).flatten(), dim=0
        ).item()
        cos_dw = torch.nn.functional.cosine_similarity(
            dw_nat.float().flatten(), wf.grad.flatten(), dim=0
        ).item()
        assert cos_dx > 0.9999 and cos_dw > 0.9999

        dw_buf = torch.full_like(wt, 99.0)
        f_dw = torch.tensor([0], dtype=torch.int64, device="cpu")
        dx_a0 = dwconv7x7_native_bwd_accum(dy, x, wt, dx_add, dw_buf, f_dw, True)
        assert torch.equal(dx_a0, dx_nat)
        f_dw[0] = 1
        dx_a1 = dwconv7x7_native_bwd_accum(dy, x, wt, dx_add, dw_buf, f_dw, True)
        assert torch.equal(dx_a1, dx_nat)
        cos_acc = torch.nn.functional.cosine_similarity(
            dw_buf.float().flatten(), (2.0 * wf.grad).flatten(), dim=0
        ).item()
        assert cos_acc > 0.9999

    # 3. Native C++20 TORCH_LIBRARY MXFP8 quantizers parity & edge cases
    from udit_train.native_ops import has_native_torch_ops

    if has_native_torch_ops():
        x_q = torch.randn((37, 128), device=device, dtype=torch.bfloat16)
        qr_t, sfr_t, qt_t, sfc_t = torch.ops.udit.quant_mxfp8_dual(x_q)
        qr_n, sfr_n, qt_n, sfc_n = torch.ops.udit.quant_mxfp8_dual_native(x_q)
        assert torch.equal(sfr_t, sfr_n) and torch.equal(sfc_t, sfc_n)
        assert torch.equal(qr_t.view(torch.uint8), qr_n.view(torch.uint8))
        assert torch.equal(qt_t.view(torch.uint8), qt_n.view(torch.uint8))

        dg_q = torch.randn((37, 128), device=device, dtype=torch.bfloat16)
        b_q = torch.randn((128,), device=device, dtype=torch.bfloat16)
        gq_t, gsf_t = torch.ops.udit.bias_gelu_quant_mxfp8_row(x_q, b_q)
        gq_n, gsf_n = torch.ops.udit.bias_gelu_quant_mxfp8_row_native(x_q, b_q)
        assert torch.equal(gsf_t, gsf_n) and torch.equal(
            gq_t.view(torch.uint8), gq_n.view(torch.uint8)
        )
        gb_n = torch.ops.udit.gelu_bwd_quant_mxfp8_dual_and_gt_native(dg_q, x_q, b_q.float())
        assert gb_n[6].dtype == torch.float32 and torch.isfinite(gb_n[6]).all()

        gu_q = torch.randn((37, 256), device=device, dtype=torch.bfloat16)
        sq_t, ssf_t = torch.ops.udit.swiglu_quant_mxfp8_row(gu_q)
        sq_n, ssf_n = torch.ops.udit.swiglu_quant_mxfp8_row_native(gu_q)
        assert torch.equal(ssf_t, ssf_n) and torch.equal(
            sq_t.view(torch.uint8), sq_n.view(torch.uint8)
        )
        sw_n = torch.ops.udit.swiglu_bwd_quant_mxfp8_dual_and_st_native(dg_q, gu_q)
        assert sw_n[0].shape == (48, 256) and sw_n[4].shape == (128, 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for direct grad accum")
def test_udit_direct_grad_accum_compiled_parity_and_zero_recompiles() -> None:
    """Verify compiled UDiTModel direct grad accum (`accum=4`) parity and 0 Dynamo recompiles."""
    import copy

    from udit_train.native_ops import is_sm120_mxfp8_available

    if not is_sm120_mxfp8_available():
        pytest.skip("sm_120+ MXFP8 required")

    device = torch.device("cuda")
    torch.manual_seed(606)
    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = max(
        64, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
    )

    cfg = UDiTConfig(
        latent_channels=32,
        d_txt=512,
        c_conv=512,
        conv_expansion=2,
        n_enc_conv=2,
        n_dec_conv=2,
        d_model=512,
        n_heads=8,
        d_head=64,
        d_ffn=512,
        n_dit_blocks=2,
        n_text_refiner=1,
        time_sin_dim=128,
        d_dino=64,
        repa_tap_block=0,
        grad_checkpointing="none",
        fp8_linear=True,
    )
    m_std = UDiTModel(cfg).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in m_std.named_parameters():
            if "adaln" in name or "out_conv" in name or "uskip" in name:
                param.normal_(0.0, 0.05)

    m_dir = copy.deepcopy(m_std)
    m_std.enable_fp8_linear()
    m_dir.enable_fp8_linear()
    assert m_dir.has_direct_grad_accum()
    m_dir.set_direct_grad_accum(True)

    m_std.compile_blocks(dynamic=True)
    m_dir.compile_blocks(dynamic=True)

    opt_std = torch.optim.SGD(m_std.parameters(), lr=1e-2)
    opt_dir = torch.optim.SGD(m_dir.parameters(), lr=1e-2)

    frames_before_s0 = int(torch._dynamo.utils.counters["frames"]["total"])
    frames_after_s0 = -1
    for step in range(3):
        opt_std.zero_grad(set_to_none=True)
        opt_dir.zero_grad(set_to_none=True)
        m_dir.clear_direct_grad_refs()
        m_dir.begin_grad_accum_step()

        for micro in range(4):
            g = torch.Generator(device=device).manual_seed(1000 * step + micro)
            x = torch.randn((2, 32, 32, 32), device=device, dtype=torch.bfloat16, generator=g)
            v_tgt = torch.randn((2, 32, 32, 32), device=device, dtype=torch.bfloat16, generator=g)
            t = torch.rand((2,), device=device, generator=g)
            txt = torch.randn((2, 32, 512), device=device, dtype=torch.bfloat16, generator=g)
            mask = torch.ones((2, 32), device=device, dtype=torch.int32)
            mask[1, 20:] = 0
            dino = torch.randn((2, 16, 16, 64), device=device, dtype=torch.bfloat16, generator=g)
            vis_idx = torch.arange(32, device=device, dtype=torch.long).unsqueeze(0).expand(2, -1)

            out_s = m_std(x, t, txt, mask, visible_indices=vis_idx, run_repa=True)
            assert out_s.repa_pred is not None
            ls = compute_weighted_rf_loss(
                out_s.v_pred, v_tgt, out_s.vis_mask_32
            ) + 0.5 * compute_masked_repa_loss(out_s.repa_pred, dino, out_s.visible_indices)
            (ls / 4.0).backward()

            out_d = m_dir(x, t, txt, mask, visible_indices=vis_idx, run_repa=True)
            assert out_d.repa_pred is not None
            ld = compute_weighted_rf_loss(
                out_d.v_pred, v_tgt, out_d.vis_mask_32
            ) + 0.5 * compute_masked_repa_loss(out_d.repa_pred, dino, out_d.visible_indices)
            (ld / 4.0).backward()
            if micro == 0:
                m_dir.mark_first_micro_done()

        if step == 0:
            for (n1, p1), (n2, p2) in zip(
                m_std.named_parameters(), m_dir.named_parameters(), strict=True
            ):
                assert n1 == n2
                if p1.grad is not None and float(p1.grad.float().norm().item()) > 1e-6:
                    assert p2.grad is not None and torch.isfinite(p2.grad).all()
                    cos = torch.nn.functional.cosine_similarity(
                        p1.grad.float().flatten(), p2.grad.float().flatten(), dim=0
                    ).item()
                    assert cos > 0.999, f"Grad mismatch on {n1}: cos={cos:.6f}"

        opt_std.step()
        opt_dir.step()
        m_std.refresh_fp8_weights()
        m_dir.refresh_fp8_weights()

        cur_frames = int(torch._dynamo.utils.counters["frames"]["total"])
        if step == 0:
            frames_after_s0 = cur_frames
            assert frames_after_s0 > frames_before_s0
        else:
            assert cur_frames == frames_after_s0, (
                f"Dynamo recompiled on step {step}: {frames_after_s0} -> {cur_frames}"
            )
