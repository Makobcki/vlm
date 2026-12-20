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
        max_ram_gb=0.25,
        min_warmup_samples=100,  # forces warmup until pool finishes? -> test 503 explicitly below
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
