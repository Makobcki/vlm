"""Comprehensive unit and integration tests for the Zero-Disk FP8 streaming pipeline (2026)."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import queue
import random
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import requests
import torch
import torch.nn.functional as F
import urllib3
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from fp8_pipeline.bucketing import (  # noqa: E402
    ANIME_BUCKETS_512,
    ANIME_BUCKETS_1024,
    assign_bucket_no_upscale,
    check_image_geometry,
    decode_and_validate_image,
    smart_crop_resize,
)
from fp8_pipeline.config import FilterConfig, load_config  # noqa: E402
from fp8_pipeline.encoders import (  # noqa: E402
    EncodedBatchItem,
    UnifiedFP8Encoder,
    _apply_weight_only_quant,
    _fast_single_chunk_gated_delta_rule,
    extract_masked_hidden_states,
    flux2_bn_denormalize,
    flux2_bn_normalize,
)
from fp8_pipeline.filtering import BooruRecord, filter_booru_records  # noqa: E402
from fp8_pipeline.fp8 import (  # noqa: E402
    dequantize_fp8_e4m3fn,
    quantize_fp8_e4m3fn,
    quantize_fp8_e4m3fn_batch,
    quantize_fp8_e4m3fn_masked_batch,
)
from fp8_pipeline.gpu_worker import ProcessIsolatedFP8Encoder  # noqa: E402
from fp8_pipeline.models import assert_flux2_vae_health, evaluate_latent_rf_stats  # noqa: E402
from fp8_pipeline.orchestrator import (  # noqa: E402
    ShardUploadJob,
    _AsyncUploadWorker,
    _BatchAssembler,
    _MicroBucketItem,
    _PostProcessWorker,
    _PrefetchProducer,
    _ShardAccumulator,
    _SmoothGPUPacer,
    run_streaming_pipeline,
)
from fp8_pipeline.packing import (  # noqa: E402
    EncodedSample,
    pack_samples_to_bytesio,
    read_webdataset_shard,
)
from fp8_pipeline.pca import FrozenDinoPCA, StreamingDinoPCABuilder, require_dino_pca  # noqa: E402
from fp8_pipeline.sources import (  # noqa: E402
    RawStreamSample,
    ResumableHTTPStream,
    compute_danbooru_global_stats,
    interleave_weighted_sources,
    stream_booru_tar_source,
    stream_hf_parquet_image_source,
)
from fp8_pipeline.state import PipelineStateDB, build_metadata_parquet_bytes  # noqa: E402
from fp8_pipeline.text_format import (  # noqa: E402
    format_booru_prompt,
    format_vlm_caption,
    strip_vlm_cliche,
    truncate_to_sentence_boundary,
)
from fp8_pipeline.uploader import (  # noqa: E402
    DailyUploadLimitReachedError,
    GDriveAPIUploader,
    RcloneRcatUploader,
    build_rclone_rcat_cmd,
    create_uploader,
    normalize_rclone_target,
)


def test_config_and_textatlas_weight_reallocation() -> None:
    """Verify config.yaml loads Zero-Disk fields and disabling TextAtlas folds 5% into danbooru."""
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.runtime.vram_ceiling_gb == 6.5
    assert cfg.runtime.save_dino_1024 is False
    assert cfg.runtime.vae_channels_last is True
    assert cfg.runtime.compile_vae is True
    assert cfg.rclone.verify_remote_hash is True

    w_on = cfg.base_pool_weights()
    assert pytest.approx(sum(w_on.values()), abs=1e-6) == 1.0
    assert pytest.approx(w_on["danbooru2026"], abs=1e-6) == 0.55
    assert pytest.approx(w_on["typography"], abs=1e-6) == 0.05

    cfg.raw["dataset_mix"]["enable_textatlas"] = False
    w_off = cfg.base_pool_weights()
    assert "typography" not in w_off
    assert pytest.approx(w_off["danbooru2026"], abs=1e-6) == 0.60


def test_resumable_http_stream_range_retry_and_tar_streaming() -> None:
    """Simulate mid-stream ChunkedEncodingError + HTTP 503 + URL refresh + Range 206 + tar r|."""
    # Build a real in-memory tar archive (~220 KB)
    tar_buf = io.BytesIO()
    expected_files: dict[str, bytes] = {}
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for i in range(5):
            name = f"sample_{i:02d}.bin"
            payload = bytes([(i * 37 + j) % 256 for j in range(40_000)])
            expected_files[name] = payload
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    full_bytes = tar_buf.getvalue()

    resolve_calls = 0

    def resolver() -> str:
        nonlocal resolve_calls
        resolve_calls += 1
        return f"https://cdn.example.invalid/signed-v{resolve_calls}/data.tar"

    class _FakeResponse:
        def __init__(
            self,
            status_code: int,
            data: bytes,
            headers: dict[str, str],
            fail_after_bytes: int | None = None,
        ) -> None:
            self.status_code = status_code
            self._data = data
            self.headers = headers
            self._fail_after = fail_after_bytes

        def iter_content(self, chunk_size: int = 16384):
            sent = 0
            while sent < len(self._data):
                if self._fail_after is not None and sent >= self._fail_after:
                    raise requests.exceptions.ChunkedEncodingError("simulated TCP drop")
                end = min(sent + chunk_size, len(self._data))
                if self._fail_after is not None:
                    end = min(end, self._fail_after)
                chunk = self._data[sent:end]
                sent = end
                yield chunk

        def close(self) -> None:
            return None

    class _FakeSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, str]]] = []
            self.attempt = 0

        def get(
            self,
            url: str,
            headers: dict[str, str],
            stream: bool,
            timeout: float,
            allow_redirects: bool,
        ) -> _FakeResponse:
            self.calls.append((url, dict(headers)))
            self.attempt += 1
            rng_hdr = headers.get("Range")
            if rng_hdr:
                assert rng_hdr.startswith("bytes=") and rng_hdr.endswith("-")
                start = int(rng_hdr[len("bytes=") : -1])
            else:
                start = 0

            # Attempt 1: drop TCP halfway through
            if self.attempt == 1:
                return _FakeResponse(
                    200,
                    full_bytes,
                    {"Content-Length": str(len(full_bytes))},
                    fail_after_bytes=65_536,
                )
            # Attempt 2: transient HTTP 503
            if self.attempt == 2:
                return _FakeResponse(503, b"", {})
            # Attempt 3: return 206 Partial Content cleanly from exact `start`
            sub = full_bytes[start:]
            return _FakeResponse(
                206,
                sub,
                {"Content-Range": f"bytes {start}-{len(full_bytes) - 1}/{len(full_bytes)}"},
            )

    fake_sess = _FakeSession()
    sleeps: list[float] = []
    stream = ResumableHTTPStream(
        url_or_resolver=resolver,
        headers={"Authorization": "Bearer test_tok"},
        chunk_size=16_384,
        max_retries=5,
        backoff_base=0.5,
        session=fake_sess,  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
    )

    recovered: dict[str, bytes] = {}
    with stream:
        assert stream.readable() and not stream.seekable()
        with tarfile.open(fileobj=stream, mode="r|") as tf:
            for member in tf:
                fobj = tf.extractfile(member)
                assert fobj is not None
                recovered[member.name] = fobj.read()

    assert recovered == expected_files
    assert stream.retries_performed == 2
    assert resolve_calls == 3  # Re-resolved fresh signed URL on every reconnect!
    assert fake_sess.calls[2][1]["Range"] == "bytes=65536-"
    assert sleeps == [0.5, 1.0]


def test_qwen_boolean_mask_extraction_left_and_right_padding() -> None:
    """Verify `extract_masked_hidden_states` works for BOTH right- and left-padded batches."""
    # Batch of 2 sequences with L_pad=6, D=4
    hs = torch.arange(2 * 6 * 4, dtype=torch.float32).reshape(2, 6, 4)

    # Right-padded: sample 0 has 3 real tokens [0,1,2], sample 1 has 5 real tokens [0..4]
    mask_right = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.long)
    out_r = extract_masked_hidden_states(hs, mask_right)
    assert torch.equal(out_r[0], hs[0, :3])
    assert torch.equal(out_r[1], hs[1, :5])

    # Left-padded: sample 0 has real tokens at [3,4,5], sample 1 at [1,2,3,4,5]
    # A naive `hs[i, :L_real]` slice would return garbage padding!
    mask_left = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 1, 1, 1, 1, 1]], dtype=torch.long)
    out_l = extract_masked_hidden_states(hs, mask_left)
    assert torch.equal(out_l[0], hs[0, 3:6])
    assert torch.equal(out_l[1], hs[1, 1:6])


def test_pixel_unshuffle_vae_bn_and_rf_health_gate() -> None:
    """Verify F.pixel_unshuffle(2) parity with Flux2KleinPipeline, bn roundtrip, and RF MSE gate."""
    from diffusers import Flux2KleinPipeline

    z = torch.randn(2, 32, 16, 16)
    assert torch.equal(F.pixel_unshuffle(z, 2), Flux2KleinPipeline._patchify_latents(z))
    assert torch.equal(
        F.pixel_shuffle(F.pixel_unshuffle(z, 2), 2),
        Flux2KleinPipeline._unpatchify_latents(Flux2KleinPipeline._patchify_latents(z)),
    )

    class _DummyVAE:
        def __init__(self) -> None:
            self.bn = torch.nn.BatchNorm2d(128)
            self.bn.running_mean.copy_(torch.randn(128) * 0.5)
            self.bn.running_var.copy_(torch.rand(128) * 1.5 + 0.5)
            self.config = type("Cfg", (), {"batch_norm_eps": 1e-4})()

    vae = _DummyVAE()
    # Construct raw latent whose 2x2-patchified channels match vae.bn mean/var
    gen = torch.Generator().manual_seed(7)
    unit_128 = torch.randn(4, 128, 16, 16, generator=gen)
    std = torch.sqrt(vae.bn.running_var.view(1, 128, 1, 1) + 1e-4)
    mean = vae.bn.running_mean.view(1, 128, 1, 1)
    raw = F.pixel_shuffle(unit_128 * std + mean, 2)

    normed = flux2_bn_normalize(raw, vae)
    denormed = flux2_bn_denormalize(normed, vae)
    assert torch.allclose(denormed, raw, atol=1e-5)

    rf = evaluate_latent_rf_stats(normed, seed=1234)
    assert abs(rf["latent_mean"]) <= 0.15
    assert 0.80 <= rf["latent_std"] <= 1.25
    assert 1.80 <= rf["sim_rf_loss"] <= 2.20
    assert_flux2_vae_health({**rf, "recon_psnr_db": 35.0, "max_channel_mean_drift": 0.005})

    # Scrambled / uncalibrated scale must FAIL assert_flux2_vae_health loudly
    bad_rf = evaluate_latent_rf_stats(normed * 3.0, seed=1234)
    with pytest.raises(RuntimeError, match="sim_rf_loss|latent_std"):
        assert_flux2_vae_health({**bad_rf, "recon_psnr_db": 35.0, "max_channel_mean_drift": 0.005})


def test_bytesio_packing_has_dino_false_and_rclone_rcat_rollback(tmp_path: Path) -> None:
    """Verify BytesIO packing (has_dino=False), rclone rcat --size, and zero-commit on failure."""
    cfg = load_config(ROOT / "config.yaml")
    cfg.rclone.retries = 3
    cfg.rclone.rcat_backoff_base_sec = 0.01

    assert normalize_rclone_target("gdrive:udit_fp8_dataset", "shards_512") == (
        "gdrive:udit_fp8_dataset/shards_512"
    )
    cmd = build_rclone_rcat_cmd("gdrive:udit_fp8_dataset/shards_512/a.tar", 12345, cfg)
    assert cmd == [
        "rclone",
        "rcat",
        "gdrive:udit_fp8_dataset/shards_512/a.tar",
        "--size",
        "12345",
        "--retries",
        "3",
        "--low-level-retries",
        "10",
    ]

    # Build 1024px samples WITHOUT DINO (`dino_pca=None`)
    samples: list[EncodedSample] = []
    for i in range(3):
        samples.append(
            EncodedSample(
                sample_uid=f"golden:dan:{i}",
                sample_key=f"k{i:03d}_1024",
                orig_id=f"id_{i}",
                source="danbooru2026_top",
                pool="golden",
                resolution_tier=1024,
                bucket_hw=(1024, 1024),
                rating="explicit",
                year=2026,
                quality_tag="masterpiece",
                original_caption="orig",
                formatted_caption="fmt",
                caption_len=8,
                latent=quantize_fp8_e4m3fn(torch.randn(32, 128, 128)),
                dino_pca=None,
                text_emb=quantize_fp8_e4m3fn(torch.randn(8, 1024)),
            )
        )

    packed = pack_samples_to_bytesio(
        samples=samples,
        shard_name="golden_1024px_000000.tar",
        pool="golden",
        resolution_tier=1024,
        shuffle_seed=42,
    )
    rows = read_webdataset_shard(packed.tar_buffer, dequantize=True)
    assert len(rows) == 3
    for r in rows:
        assert r["meta"]["has_dino"] is False
        assert "dino_pca" not in r["meta"]["tensors"]
        assert r["dino_pca"] is None
        assert tuple(r["latent"].shape) == (32, 128, 128)
        assert tuple(r["text_emb"].shape) == (8, 1024)

    # Verify partitioned metadata parquet bytes in memory
    meta_bytes = build_metadata_parquet_bytes(packed.metadata_rows)
    tbl = pq.read_table(io.BytesIO(meta_bytes))
    assert tbl.num_rows == 3
    assert tbl.column("has_dino").to_pylist() == [False, False, False]

    # Mock rclone that FAILS every attempt -> uploader raises and state.db commits NOTHING!
    rcat_calls: list[list[str]] = []

    def failing_runner(cmd_arg: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        rcat_calls.append(cmd_arg)
        return subprocess.CompletedProcess(cmd_arg, 1, b"", b"simulated GDrive 503 error")

    db = PipelineStateDB(tmp_path / "state.db")
    uploader_fail = RcloneRcatUploader(cfg, runner=failing_runner, sleep_fn=lambda _: None)
    with pytest.raises(RuntimeError, match="exhausted 3 attempts"):
        uploader_fail.upload_shard_and_metadata(
            shard_name=packed.shard_name,
            resolution_tier=1024,
            tar_buffer=packed.tar_buffer,
            metadata_part_name="part_000000.parquet",
            metadata_parquet_bytes=meta_bytes,
            state_db=db,
        )
    assert len(rcat_calls) == 3
    # Rollback verified: nothing committed to state.db
    assert not db.is_sample_complete("golden:dan:0", require_1024=True)
    assert db.next_shard_index("golden", 1024) == 0
    assert db.get_daily_uploaded_bytes() == 0

    # Mock rclone that succeeds on attempt 2 + passes lsjson size & sha256 check -> commits
    attempts = 0
    uploaded_blobs: dict[str, bytes] = {}

    def flaky_then_ok_runner(cmd_arg: list[str], **kwargs: Any) -> Any:
        nonlocal attempts
        if cmd_arg[1] == "rcat":
            attempts += 1
            if attempts == 1:
                return subprocess.CompletedProcess(cmd_arg, 1, b"", b"transient reset")
            dst = cmd_arg[2]
            expected_sz = int(cmd_arg[cmd_arg.index("--size") + 1])
            raw_in = kwargs["input"]
            assert len(raw_in) == expected_sz
            uploaded_blobs[dst] = raw_in
            return subprocess.CompletedProcess(cmd_arg, 0, b"", b"")
        if cmd_arg[1] == "lsjson":
            assert "--hash" in cmd_arg
            dst = cmd_arg[-1]
            blob = uploaded_blobs[dst]
            out = json.dumps(
                [
                    {
                        "Name": Path(dst).name,
                        "Size": len(blob),
                        "Hashes": {"sha256": hashlib.sha256(blob).hexdigest()},
                    }
                ]
            )
            return subprocess.CompletedProcess(cmd_arg, 0, out, "")
        raise AssertionError(f"Unexpected rclone cmd: {cmd_arg}")

    # Corrupt remote SHA-256 must fail verification
    def bad_hash_runner(cmd_arg: list[str], **kwargs: Any) -> Any:
        if cmd_arg[1] == "rcat":
            return subprocess.CompletedProcess(cmd_arg, 0, b"", b"")
        if cmd_arg[1] == "lsjson":
            dst = cmd_arg[-1]
            out = json.dumps(
                [{"Name": Path(dst).name, "Size": len(meta_bytes), "Hashes": {"sha256": "0" * 64}}]
            )
            return subprocess.CompletedProcess(cmd_arg, 0, out, "")
        raise AssertionError(cmd_arg)

    uploader_bad_hash = RcloneRcatUploader(cfg, runner=bad_hash_runner, sleep_fn=lambda _: None)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        uploader_bad_hash.upload_bytes(meta_bytes, "gdrive:udit_fp8_dataset/metadata/bad.parquet")

    uploader_ok = RcloneRcatUploader(cfg, runner=flaky_then_ok_runner, sleep_fn=lambda _: None)
    r_tar, r_meta = uploader_ok.upload_shard_and_metadata(
        shard_name=packed.shard_name,
        resolution_tier=1024,
        tar_buffer=packed.tar_buffer,
        metadata_part_name="part_000000.parquet",
        metadata_parquet_bytes=meta_bytes,
        state_db=db,
    )
    db.commit_uploaded_shard(
        shard_name=packed.shard_name,
        pool="golden",
        resolution_tier=1024,
        remote_path=r_tar,
        metadata_remote_path=r_meta,
        num_samples=packed.num_samples,
        size_bytes=packed.size_bytes,
        metadata_size_bytes=len(meta_bytes),
        sha256=packed.sha256,
        sample_records=packed.sample_records,
        completed_archives=[("golden", "danbooru2026_top", "original/data-0001.tar")],
    )
    assert db.next_shard_index("golden", 1024) == 1
    assert db.is_archive_completed("golden", "danbooru2026_top", "original/data-0001.tar")
    assert db.get_daily_uploaded_bytes() == packed.size_bytes + len(meta_bytes)

    # Daily 700 GB cap enforcement
    limit = cfg.rclone.daily_upload_limit_bytes
    db.commit_uploaded_shard(
        shard_name="filler.tar",
        pool="base",
        resolution_tier=512,
        remote_path="gdrive:x",
        metadata_remote_path="gdrive:m",
        num_samples=1,
        size_bytes=limit,
        metadata_size_bytes=0,
        sha256="abc",
        sample_records=[],
    )
    with pytest.raises(DailyUploadLimitReachedError):
        uploader_ok.upload_shard_and_metadata(
            shard_name="over_cap.tar",
            resolution_tier=1024,
            tar_buffer=packed.tar_buffer,
            metadata_part_name="part_000001.parquet",
            metadata_parquet_bytes=meta_bytes,
            state_db=db,
        )
    db.close()


def test_zero_disk_orchestrator_golden_dual_res_and_no_disk_artifacts(tmp_path: Path) -> None:
    """Verify Zero-Disk orchestrator writes ZERO .tar/raw files, skips DINO on 1024, commits DB."""
    cfg = load_config(ROOT / "config.yaml")
    cfg.env.state_dir = tmp_path / "state"
    cfg.runtime.batch_size_512 = 2
    cfg.runtime.batch_size_1024 = 2
    cfg.runtime.save_dino_1024 = False

    # Missing dino_pca.pt fails fast
    with pytest.raises(FileNotFoundError, match="fit_pca.py"):
        run_streaming_pipeline(cfg, pool="golden", synthetic_samples=2, local_only=True)

    pca = FrozenDinoPCA(
        mean=torch.zeros(384),
        components=torch.eye(64, 384),
        explained_variance_ratio=torch.full((64,), 1.0 / 64.0),
        d_in=384,
        d_out=64,
        n_images=10,
        n_patches=640,
        model_id="test",
    )
    pca.save(cfg.pca_path)

    class _MockUnifiedEncoder:
        def encode_batch(
            self,
            rgb_batch_u8: np.ndarray,
            prompts: list[str],
            resolution_tier: int,
            max_text_len: int,
        ) -> list[EncodedBatchItem]:
            b, bh, bw, _ = rgb_batch_u8.shape
            out: list[EncodedBatchItem] = []
            for i in range(b):
                l_real = min(max_text_len, max(1, len(prompts[i].split())))
                dino_payload = (
                    quantize_fp8_e4m3fn(torch.randn(bh // 16, bw // 16, 64))
                    if resolution_tier == 512
                    else None
                )
                out.append(
                    EncodedBatchItem(
                        latent=quantize_fp8_e4m3fn(torch.randn(32, bh // 8, bw // 8)),
                        dino_pca=dino_payload,
                        text_emb=quantize_fp8_e4m3fn(torch.randn(l_real, 1024)),
                        caption_len=l_real,
                    )
                )
            return out

        def peak_vram_gb(self) -> float:
            return 3.8

    captured_uploads: dict[str, bytes] = {}

    def capture_runner(cmd_arg: list[str], **kwargs: Any) -> Any:
        if cmd_arg[1] == "rcat":
            dst = cmd_arg[2]
            captured_uploads[dst] = kwargs["input"]
            return subprocess.CompletedProcess(cmd_arg, 0, b"", b"")
        if cmd_arg[1] == "lsjson":
            dst = cmd_arg[-1]
            blob = captured_uploads[dst]
            return subprocess.CompletedProcess(
                cmd_arg,
                0,
                json.dumps(
                    [
                        {
                            "Name": Path(dst).name,
                            "Size": len(blob),
                            "Hashes": {"sha256": hashlib.sha256(blob).hexdigest()},
                        }
                    ]
                ),
                "",
            )
        raise AssertionError(cmd_arg)

    uploader = RcloneRcatUploader(cfg, runner=capture_runner, sleep_fn=lambda _: None)
    summary = run_streaming_pipeline(
        cfg=cfg,
        pool="golden",
        synthetic_samples=4,
        encoder_override=_MockUnifiedEncoder(),
        uploader_override=uploader,
    )

    assert summary.samples_encoded_512 == 4
    assert summary.samples_encoded_1024 == 4
    assert len(summary.uploaded_shards) == 2

    # Strictly ZERO .tar or image files written anywhere under tmp_path!
    disk_files = [p.name for p in tmp_path.rglob("*") if p.is_file()]
    assert not any(name.endswith((".tar", ".png", ".webp", ".img")) for name in disk_files)

    # Inspect captured remote 512px & 1024px .tar bytes
    tar_512_key = next(k for k in captured_uploads if "shards_512/" in k)
    tar_1024_key = next(k for k in captured_uploads if "shards_1024/" in k)
    s512 = read_webdataset_shard(captured_uploads[tar_512_key])
    s1024 = read_webdataset_shard(captured_uploads[tar_1024_key])
    assert len(s512) == 4 and len(s1024) == 4
    assert all(x["meta"]["has_dino"] is True and x["dino_pca"] is not None for x in s512)
    assert all(x["meta"]["has_dino"] is False and x["dino_pca"] is None for x in s1024)

    with PipelineStateDB(cfg.state_db_path) as db:
        for i in range(4):
            assert db.is_sample_complete(f"golden:synthetic:{i}", require_1024=True)


def test_bucketing_no_upscale_and_smart_portrait_crop() -> None:
    """Verify 32px bucket tables, strict no-upscale guard, and upward-biased portrait crop."""
    for h, w in (*ANIME_BUCKETS_512, *ANIME_BUCKETS_1024):
        assert h % 32 == 0 and w % 32 == 0
        assert max(h / w, w / h) <= 2.5

    assert not check_image_geometry(480, 640, 40_000, min_short_side=512).ok
    assert not check_image_geometry(1024, 1024, 10_000, min_short_side=512).ok
    assert not check_image_geometry(3000, 1000, 100_000, min_short_side=512).ok
    assert check_image_geometry(1024, 1536, 100_000, min_short_side=1024).ok
    assert assign_bucket_no_upscale(500, 500, 512) is None

    tiny_img = Image.new("RGB", (400, 400), (10, 20, 30))
    with pytest.raises(ValueError, match="Refusing to upscale"):
        smart_crop_resize(tiny_img, 512, 512)

    arr = np.zeros((1200, 600, 3), dtype=np.uint8)
    arr[0:300, :, 0] = 255
    arr[900:1200, :, 2] = 255
    cropped = smart_crop_resize(Image.fromarray(arr, mode="RGB"), 512, 512, portrait_y_offset=0.25)
    assert cropped[:, :, 0].mean() > 20.0
    assert cropped[:, :, 2].mean() < 1.0

    img, check = decode_and_validate_image(b"not_an_image" * 5000, min_short_side=512)
    assert img is None and check.reason == "corrupt_image"


def test_uncensored_filtering_text_fp8_and_pca(tmp_path: Path) -> None:
    """Verify uncensored booru filter, text formatting, FP8 quantization, and IncrementalPCA."""
    fcfg = FilterConfig(
        technical_blacklist=["comic", "sketch", "watermark"],
        max_simple_bg_ratio=0.12,
        min_artist_character_freq=25,
    )
    ratings = ["general", "sensitive", "questionable", "explicit"]
    records = [
        BooruRecord(
            post_id=i + 1,
            source="danbooru2026",
            rating=ratings[i % 4],
            year=2024,
            score=i * 10,
            fav_count=i * 10,
            width=1024,
            height=1024,
            file_size=120_000,
            tags_general=["1girl", "solo", "blue_sky"],
            tags_character=["frequent_char" if i < 40 else f"rare_char_{i}"],
            tags_artist=["frequent_artist" if i < 30 else f"rare_artist_{i}"],
        )
        for i in range(100)
    ] + [
        BooruRecord(
            post_id=1000 + i,
            source="danbooru2026",
            rating="explicit",
            year=2024,
            score=5000 + i,
            fav_count=5000 + i,
            width=1024,
            height=1024,
            file_size=120_000,
            tags_general=["1girl", "white_background"],
        )
        for i in range(40)
    ]
    selected, stats = filter_booru_records(records, fcfg, min_short_side=512, seed=7)
    assert {r.rating for r in selected} == set(ratings)
    assert stats["simple_bg_ratio"] <= 0.12 + 1e-9
    assert {a for r in selected for a in r.tags_artist} == {"frequent_artist"}

    prompt = format_booru_prompt(
        BooruRecord(
            post_id=1,
            source="danbooru2026",
            rating="e",
            year=2025,
            score=100,
            fav_count=100,
            width=1024,
            height=1024,
            file_size=80_000,
            tags_general=["1girl", "solo"] + [f"tag_{i}" for i in range(50)],
            quality_tag="masterpiece",
        ),
        max_tokens=16,
        rng=random.Random(1),
    )
    assert prompt.startswith("explicit,") and prompt.endswith("2025, masterpiece")

    stripped = strip_vlm_cliche(
        "The image depicts a neon anime cityscape. Rain reflects purple lights.",
        rng=random.Random(0),
        prob=1.0,
    )
    assert stripped.startswith("A neon anime")
    assert truncate_to_sentence_boundary(stripped, max_tokens=8).endswith(".")
    assert format_vlm_caption(stripped, max_tokens=8, rng=random.Random(1)).endswith(".")

    # FP8 + PCA
    x = torch.randn((32, 16, 16), generator=torch.Generator().manual_seed(5)) * 2.0
    p = quantize_fp8_e4m3fn(x)
    rec = dequantize_fp8_e4m3fn(p.raw_bytes, p.shape, p.scale)
    assert float((x - rec).abs().mean() / x.abs().mean()) < 0.05

    builder = StreamingDinoPCABuilder(n_components=64, fit_batch_patches=256)
    rng = np.random.default_rng(7)
    for _ in range(4):
        builder.add_patches(rng.standard_normal((256, 384)).astype(np.float32), n_images=4)
    pca_path = tmp_path / "dino_pca.pt"
    builder.finalize().save(pca_path)
    loaded = require_dino_pca(pca_path)
    assert tuple(loaded.project(torch.randn(2, 16, 16, 384)).shape) == (2, 16, 16, 64)


def test_colab_l4_config_and_notebook_structure() -> None:
    """Verify config_colab_l4.yaml preserves 8 GB default while setting L4 24 GB & 4-cell nb."""
    cfg_8g = load_config(ROOT / "config.yaml")
    assert cfg_8g.runtime.vram_ceiling_gb == 6.5
    assert cfg_8g.runtime.batch_size_512 == 8
    assert cfg_8g.runtime.batch_size_1024 == 2
    assert cfg_8g.runtime.prefetch_queue_size == 64
    assert cfg_8g.runtime.prefetch_per_source == 0
    assert cfg_8g.runtime.decode_workers == 2
    assert cfg_8g.state_sync.enabled is False
    assert cfg_8g.rclone.backend == "rclone"
    assert isinstance(create_uploader(cfg_8g, local_only=True), RcloneRcatUploader)

    cfg_l4 = load_config(ROOT / "config_colab_l4.yaml")
    assert cfg_l4.runtime.vram_ceiling_gb == 21.0
    assert cfg_l4.runtime.batch_size_512 == 24
    assert cfg_l4.runtime.batch_size_1024 == 6
    assert cfg_l4.runtime.prefetch_queue_size == 128
    assert cfg_l4.runtime.prefetch_per_source == 24
    assert cfg_l4.runtime.decode_workers == 8
    assert cfg_l4.state_sync.enabled is True
    assert cfg_l4.rclone.backend == "gdrive_api"
    assert isinstance(create_uploader(cfg_l4, local_only=True), GDriveAPIUploader)

    nb_path = ROOT / "colab" / "colab_l4_pipeline.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 4
    sources = ["".join(c["source"]) for c in nb["cells"]]
    setup_src = sources[0]
    assert "nvidia-smi" in setup_src
    assert "google-auth" in setup_src and "requests" in setup_src
    assert "flash-linear-attention" in setup_src
    assert "hf-xet" in setup_src and "HF_XET_HIGH_PERFORMANCE" in setup_src
    assert "transformers>=5.2.0" in setup_src and "timm>=1.0.20" in setup_src
    assert "auth.authenticate_user()" in setup_src
    assert "google.auth.default" in setup_src
    assert "AuthorizedSession" in setup_src
    assert "drive.mount" not in setup_src
    assert "ThreadPoolExecutor" in setup_src
    assert "test_rclone_live.py" in setup_src and "setup_models.py" in setup_src
    assert "rclone" not in setup_src.replace("test_rclone_live.py", "")
    assert "PIPELINE_CONFIG" in setup_src and "config_colab_a100_10m.yaml" in setup_src
    assert "config_colab_l4_10m.yaml" in setup_src
    assert "${PIPELINE_CONFIG" not in "".join(sources)
    assert "fit_pca.py --config {CFG}" in sources[1]
    assert "run_fp8_pipeline.py --config {CFG} --sync-state --pool base" in sources[2]
    assert "run_fp8_pipeline.py --config {CFG} --sync-state --pool golden" in sources[3]


def test_state_db_backup_atomic_rotation_and_bak_fallback(tmp_path: Path) -> None:
    """Verify sqlite3.backup() WAL flush, state.db.new->state.db/bak rotation & .bak restore."""
    cfg = load_config(ROOT / "config_colab_l4.yaml")
    cfg.env.state_dir = tmp_path / "state_a"
    cfg.rclone.retries = 2
    cfg.rclone.rcat_backoff_base_sec = 0.01

    remote_fs: dict[str, bytes] = {}
    recorded_ops: list[tuple[str, str, str]] = []

    def mock_rclone(cmd_arg: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[Any]:
        op = cmd_arg[1]
        if op == "lsjson":
            target = cmd_arg[-1]
            if target in remote_fs:
                payload = remote_fs[target]
                out = json.dumps([{"Name": Path(target).name, "Size": len(payload)}])
                return subprocess.CompletedProcess(cmd_arg, 0, out, "")
            return subprocess.CompletedProcess(cmd_arg, 0, "[]", "")
        if op == "copyto":
            assert "--checksum" in cmd_arg
            src, dst = cmd_arg[2], cmd_arg[3]
            recorded_ops.append(("copyto", src, dst))
            if src in remote_fs:
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(remote_fs[src])
            else:
                remote_fs[dst] = Path(src).read_bytes()
            return subprocess.CompletedProcess(cmd_arg, 0, "", "")
        if op == "moveto":
            src, dst = cmd_arg[2], cmd_arg[3]
            recorded_ops.append(("moveto", src, dst))
            assert src in remote_fs, f"moveto missing source {src}"
            remote_fs[dst] = remote_fs.pop(src)
            return subprocess.CompletedProcess(cmd_arg, 0, "", "")
        raise AssertionError(f"Unexpected rclone op: {cmd_arg}")

    uploader = RcloneRcatUploader(cfg, runner=mock_rclone, sleep_fn=lambda _: None)
    r_cur = uploader.remote_state_path("state.db.gz")
    r_bak = uploader.remote_state_path("state.db.gz.bak")
    r_tmp = uploader.remote_state_path("state.db.gz.tmp")
    r_pca = uploader.remote_pca_path()

    with PipelineStateDB(cfg.state_db_path) as db:
        # Commit 1 -> first push (no prior remote state.db.gz -> no .bak yet)
        db.commit_uploaded_shard(
            shard_name="base_512px_000000.tar",
            pool="base",
            resolution_tier=512,
            remote_path="gdrive:udit_fp8_dataset/shards_512/base_512px_000000.tar",
            metadata_remote_path="gdrive:udit_fp8_dataset/metadata/part_000000.parquet",
            num_samples=2,
            size_bytes=4096,
            metadata_size_bytes=512,
            sha256="aaa",
            sample_records=[("base:s:0", "0", "s", "base"), ("base:s:1", "1", "s", "base")],
        )
        assert uploader.push_remote_state(db) is True
        assert not cfg.state_snapshot_path.exists()
        assert not cfg.state_snapshot_gz_path.exists()
        assert r_cur in remote_fs and r_tmp not in remote_fs and r_bak not in remote_fs

        # Commit 2 -> rotate state.db.gz -> state.db.gz.bak, then state.db.gz.tmp -> state.db.gz
        db.commit_uploaded_shard(
            shard_name="base_512px_000001.tar",
            pool="base",
            resolution_tier=512,
            remote_path="gdrive:udit_fp8_dataset/shards_512/base_512px_000001.tar",
            metadata_remote_path="gdrive:udit_fp8_dataset/metadata/part_000001.parquet",
            num_samples=1,
            size_bytes=2048,
            metadata_size_bytes=256,
            sha256="bbb",
            sample_records=[("base:s:2", "2", "s", "base")],
        )
        assert uploader.push_remote_state(db) is True
        assert not cfg.state_snapshot_path.exists()
        assert not cfg.state_snapshot_gz_path.exists()
        assert r_cur in remote_fs and r_bak in remote_fs and r_tmp not in remote_fs

    # Verify exact rotation sequence on second push
    assert recorded_ops[-3][0] == "copyto" and recorded_ops[-3][2] == r_tmp
    assert recorded_ops[-2] == ("moveto", r_cur, r_bak)
    assert recorded_ops[-1] == ("moveto", r_tmp, r_cur)

    # Verify standalone gzipped SQLite snapshot integrity (no WAL sidecars required)
    import gzip

    verify_db_path = tmp_path / "verify_cur.db"
    verify_db_path.write_bytes(gzip.decompress(remote_fs[r_cur]))
    conn = sqlite3.connect(str(verify_db_path))
    try:
        assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        cnt = conn.execute("SELECT COUNT(*) FROM processed_samples").fetchone()[0]
        assert cnt == 3
    finally:
        conn.close()

    # Simulate fresh Colab session where primary state.db.gz is missing -> fallback to .gz.bak!
    del remote_fs[r_cur]
    pca_tmp = tmp_path / "orig_pca.pt"
    FrozenDinoPCA(
        mean=torch.zeros(384),
        components=torch.eye(64, 384),
        explained_variance_ratio=torch.full((64,), 1.0 / 64.0),
        d_in=384,
        d_out=64,
        n_images=5,
        n_patches=320,
        model_id="test",
    ).save(pca_tmp)
    remote_fs[r_pca] = pca_tmp.read_bytes()

    cfg_b = load_config(ROOT / "config_colab_l4.yaml")
    cfg_b.env.state_dir = tmp_path / "state_b"
    uploader_b = RcloneRcatUploader(cfg_b, runner=mock_rclone, sleep_fn=lambda _: None)
    pulled = uploader_b.pull_remote_state(force=False)
    assert pulled == {"state_db_source": "state.db.gz.bak", "dino_pca_restored": True}
    assert cfg_b.state_db_path.is_file()
    assert cfg_b.pca_path.is_file()

    # Reopen restored .bak DB -> contains commit 1's 2 samples (and not commit 2's 3rd sample)
    with PipelineStateDB(cfg_b.state_db_path) as restored_db:
        assert restored_db.is_sample_complete("base:s:0")
        assert restored_db.is_sample_complete("base:s:1")
        assert not restored_db.is_sample_complete("base:s:2")


def test_background_prefetch_producer_concurrency_and_error_shutdown(tmp_path: Path) -> None:
    """Verify prefetch producer runs off the main thread and propagates producer errors cleanly."""
    cfg = load_config(ROOT / "config_colab_l4.yaml")
    cfg.env.state_dir = tmp_path / "state"
    cfg.runtime.batch_size_512 = 2
    cfg.runtime.prefetch_queue_size = 4
    cfg.state_sync.enabled = False

    FrozenDinoPCA(
        mean=torch.zeros(384),
        components=torch.eye(64, 384),
        explained_variance_ratio=torch.full((64,), 1.0 / 64.0),
        d_in=384,
        d_out=64,
        n_images=10,
        n_patches=640,
        model_id="test",
    ).save(cfg.pca_path)

    def _make_sample(idx: int) -> RawStreamSample:
        arr = np.full((512, 512, 3), (idx * 31) % 255, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return RawStreamSample(
            sample_uid=f"base:prefetch:{idx}",
            orig_id=str(idx),
            source="test_src",
            pool="base",
            raw_bytes=buf.getvalue(),
            width=512,
            height=512,
            rating="general",
            year=2026,
            quality_tag="best quality",
            original_caption=f"sample {idx}",
            formatted_caption_512=f"general, sample {idx}",
            formatted_caption_1024="",
        )

    main_tid = threading.get_ident()
    producer_tids: set[int] = set()
    encoder_tids: set[int] = set()
    produced_times: list[float] = []

    def _good_stream():
        for i in range(6):
            producer_tids.add(threading.get_ident())
            produced_times.append(time.monotonic())
            yield _make_sample(i)

    class _MockEncoder:
        def encode_batch(
            self,
            rgb_batch_u8: np.ndarray,
            prompts: list[str],
            resolution_tier: int,
            max_text_len: int,
        ) -> list[EncodedBatchItem]:
            encoder_tids.add(threading.get_ident())
            time.sleep(0.02)
            b, bh, bw, _ = rgb_batch_u8.shape
            return [
                EncodedBatchItem(
                    latent=quantize_fp8_e4m3fn(torch.randn(32, bh // 8, bw // 8)),
                    dino_pca=quantize_fp8_e4m3fn(torch.randn(bh // 16, bw // 16, 64)),
                    text_emb=quantize_fp8_e4m3fn(torch.randn(4, 1024)),
                    caption_len=4,
                )
                for _ in range(b)
            ]

        def peak_vram_gb(self) -> float:
            return 4.2

    summary = run_streaming_pipeline(
        cfg=cfg,
        pool="base",
        local_only=True,
        sync_state=False,
        encoder_override=_MockEncoder(),
        stream_override=_good_stream(),
    )
    assert summary.samples_encoded_512 == 6
    assert encoder_tids == {main_tid}
    assert len(producer_tids) == 1 and main_tid not in producer_tids

    # Producer raises mid-stream -> must propagate cleanly and not deadlock or leak threads
    threads_before = {t.name for t in threading.enumerate()}

    def _failing_stream():
        yield _make_sample(100)
        yield _make_sample(101)
        raise RuntimeError("simulated fatal HF HTTP stream error")

    with pytest.raises(RuntimeError, match="simulated fatal HF HTTP stream error"):
        run_streaming_pipeline(
            cfg=cfg,
            pool="base",
            local_only=True,
            sync_state=False,
            encoder_override=_MockEncoder(),
            stream_override=_failing_stream(),
        )

    # Confirm prefetch producer & upload worker threads exited cleanly
    remaining = {t.name for t in threading.enumerate()} - threads_before
    assert not any("prefetch" in name or "rclone-rcat" in name for name in remaining)


def test_daily_limit_triggers_final_state_push_and_live_smoke_helper(tmp_path: Path) -> None:
    """Verify final push_remote_state runs on daily quota hit and test_rclone_live round-trip."""
    from test_rclone_live import run_live_rclone_smoke_test

    cfg = load_config(ROOT / "config_colab_l4.yaml")
    cfg.env.state_dir = tmp_path / "state"
    cfg.runtime.batch_size_512 = 1
    cfg.rclone.daily_upload_limit_gb = 0.000001  # Tiny cap -> immediate DailyUploadLimitReached
    cfg.rclone.retries = 1

    FrozenDinoPCA(
        mean=torch.zeros(384),
        components=torch.eye(64, 384),
        explained_variance_ratio=torch.full((64,), 1.0 / 64.0),
        d_in=384,
        d_out=64,
        n_images=10,
        n_patches=640,
        model_id="test",
    ).save(cfg.pca_path)

    remote_fs: dict[str, bytes] = {}
    push_count = 0

    def mock_rclone(cmd_arg: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        nonlocal push_count
        op = cmd_arg[1]
        if op == "rcat":
            dst = cmd_arg[2]
            remote_fs[dst] = kwargs["input"]
            return subprocess.CompletedProcess(cmd_arg, 0, b"", b"")
        if op == "lsjson":
            dst = cmd_arg[-1]
            if dst in remote_fs:
                blob = remote_fs[dst]
                out = json.dumps(
                    [
                        {
                            "Name": Path(dst).name,
                            "Size": len(blob),
                            "Hashes": {"sha256": hashlib.sha256(blob).hexdigest()},
                        }
                    ]
                )
                return subprocess.CompletedProcess(cmd_arg, 0, out, "")
            return subprocess.CompletedProcess(cmd_arg, 0, "[]", "")
        if op == "cat":
            dst = cmd_arg[2]
            return subprocess.CompletedProcess(cmd_arg, 0, remote_fs[dst], b"")
        if op == "deletefile":
            dst = cmd_arg[2]
            remote_fs.pop(dst, None)
            return subprocess.CompletedProcess(cmd_arg, 0, "", "")
        if op == "copyto":
            src, dst = cmd_arg[2], cmd_arg[3]
            if src in remote_fs:
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(remote_fs[src])
            else:
                remote_fs[dst] = Path(src).read_bytes()
            return subprocess.CompletedProcess(cmd_arg, 0, "", "")
        if op == "moveto":
            src, dst = cmd_arg[2], cmd_arg[3]
            remote_fs[dst] = remote_fs.pop(src)
            if dst.endswith("/state/state.db.gz"):
                push_count += 1
            return subprocess.CompletedProcess(cmd_arg, 0, "", "")
        raise AssertionError(cmd_arg)

    uploader = RcloneRcatUploader(cfg, runner=mock_rclone, sleep_fn=lambda _: None)

    # 1. Verify test_rclone_live helper end-to-end (upload -> lsjson -> cat SHA-256 -> deletefile)
    smoke_res = run_live_rclone_smoke_test(cfg, size_bytes=65_536, uploader=uploader)
    assert smoke_res["roundtrip_match"] is True
    assert smoke_res["deleted"] is True
    assert smoke_res["remote_size"] == 65_536
    assert smoke_res["remote_path"] not in remote_fs

    # 2. Verify DailyUploadLimitReachedError triggers final push_remote_state
    class _FastMockEncoder:
        def encode_batch(
            self,
            rgb_batch_u8: np.ndarray,
            prompts: list[str],
            resolution_tier: int,
            max_text_len: int,
        ) -> list[EncodedBatchItem]:
            b, bh, bw, _ = rgb_batch_u8.shape
            return [
                EncodedBatchItem(
                    latent=quantize_fp8_e4m3fn(torch.randn(32, bh // 8, bw // 8)),
                    dino_pca=quantize_fp8_e4m3fn(torch.randn(bh // 16, bw // 16, 64)),
                    text_emb=quantize_fp8_e4m3fn(torch.randn(4, 1024)),
                    caption_len=4,
                )
                for _ in range(b)
            ]

    with pytest.raises(DailyUploadLimitReachedError):
        run_streaming_pipeline(
            cfg=cfg,
            pool="base",
            synthetic_samples=1,
            sync_state=True,
            encoder_override=_FastMockEncoder(),
            uploader_override=uploader,
        )
    assert push_count == 1
    assert uploader.remote_state_path("state.db.gz") in remote_fs


def test_parallel_interleave_weighted_sources_proportions_shutdown_and_errors() -> None:
    """Verify parallel per-source reader threads keep ratios, avoid stalls, stop & propagate."""

    def _sample(src: str, idx: int) -> RawStreamSample:
        return RawStreamSample(
            sample_uid=f"base:{src}:{idx}",
            orig_id=str(idx),
            source=src,
            pool="base",
            raw_bytes=b"",
            width=512,
            height=512,
            rating="general",
            year=2026,
            quality_tag="",
            original_caption="",
            formatted_caption_512="",
        )

    # 1. Proportions check with fast bounded queues
    def _gen(src: str, n: int):
        for i in range(n):
            yield _sample(src, i)

    out = list(
        interleave_weighted_sources(
            {"a": _gen("a", 400), "b": _gen("b", 400)},
            {"a": 0.75, "b": 0.25},
            seed=123,
            prefetch_per_source=16,
        )
    )
    assert len(out) == 800
    first_300 = [s.source for s in out[:300]]
    ratio_a = first_300.count("a") / len(first_300)
    assert 0.55 <= ratio_a <= 0.90, f"unexpected ratio_a={ratio_a:.3f}"

    # 2. Non-blocking failover when one source stalls + clean shutdown on early close
    release_slow = threading.Event()
    closed_flags: set[str] = set()

    def _slow_gen():
        try:
            yield _sample("slow", 0)
            release_slow.wait(timeout=2.0)
            for i in range(1, 50):
                yield _sample("slow", i)
        finally:
            closed_flags.add("slow")

    def _fast_gen():
        try:
            for i in range(50):
                yield _sample("fast", i)
        finally:
            closed_flags.add("fast")

    base_threads = {t.name for t in threading.enumerate() if t.name.startswith("src-prefetch-")}
    gen_par = interleave_weighted_sources(
        {"slow": _slow_gen(), "fast": _fast_gen()},
        {"slow": 0.9, "fast": 0.1},
        seed=7,
        prefetch_per_source=4,
    )
    t0 = time.monotonic()
    got = [next(gen_par) for _ in range(15)]
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"fast source stalled behind slow source: {elapsed:.2f}s"
    assert any(s.source == "fast" for s in got)
    release_slow.set()
    gen_par.close()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        alive = {t.name for t in threading.enumerate() if t.name.startswith("src-prefetch-")}
        if alive == base_threads:
            break
        time.sleep(0.02)
    assert closed_flags == {"slow", "fast"}
    assert {
        t.name for t in threading.enumerate() if t.name.startswith("src-prefetch-")
    } == base_threads

    # 3. Error propagation + sibling reader cleanup
    err_closed: set[str] = set()

    def _bad_gen():
        try:
            yield _sample("bad", 0)
            raise RuntimeError("source boom")
        finally:
            err_closed.add("bad")

    def _infinite_gen():
        try:
            i = 0
            while True:
                yield _sample("ok", i)
                i += 1
        finally:
            err_closed.add("ok")

    with pytest.raises(RuntimeError, match="source boom"):
        list(
            interleave_weighted_sources(
                {"bad": _bad_gen(), "ok": _infinite_gen()},
                {"bad": 0.5, "ok": 0.5},
                seed=9,
                prefetch_per_source=4,
            )
        )
    assert err_closed == {"bad", "ok"}


def test_multithreaded_prefetch_producer_pool_and_thread_local_tokenizer(tmp_path: Path) -> None:
    """Verify coordinator-only SQLite dedup, worker pool decode, and per-worker tokenizer clone."""
    arr = np.full((512, 512, 3), 120, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    png_bytes = buf.getvalue()

    samples = [
        RawStreamSample(
            sample_uid=f"base:mt:{i}",
            orig_id=str(i),
            source="mt_src",
            pool="base",
            raw_bytes=png_bytes,
            width=512,
            height=512,
            rating="general",
            year=2026,
            quality_tag="",
            original_caption=f"tag_{i}",
            formatted_caption_512="",
            format_fn_512=lambda tc, _i=i: f"fmt {_i} len={tc(f'tok_{_i}')}",
        )
        for i in range(16)
    ]

    db_tids: set[int] = set()
    clone_tids: list[int] = []
    clone_lock = threading.Lock()

    class _TrackingStateDB:
        def is_sample_complete(self, sample_uid: str, require_1024: bool = False) -> bool:
            db_tids.add(threading.get_ident())
            return sample_uid.endswith(":0")

    def _clone_tok() -> object:
        tid = threading.get_ident()
        with clone_lock:
            clone_tids.append(tid)

        class _FakeTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                time.sleep(0.01)
                return list(range(len(text.split())))

        return _FakeTok()

    stop_event = threading.Event()
    producer = _PrefetchProducer(
        stream=iter(samples),
        state_db=_TrackingStateDB(),  # type: ignore[arg-type]
        resolutions=[512],
        require_1024=False,
        max_l512=64,
        max_l1024=64,
        portrait_y_offset=0.28,
        max_samples=None,
        stop_event=stop_event,
        queue_size=8,
        pool_name="base",
        decode_workers=4,
        tokenizer_factory=_clone_tok,
    )
    collected = []
    try:
        while True:
            producer.check_error()
            item = producer.queue.get(timeout=5.0)
            if item is None:
                producer.check_error()
                break
            collected.extend(item)
    finally:
        producer.stop_and_join()

    # Sample 0 was filtered out by coordinator SQLite dedup.
    assert len(collected) == 15
    assert all(it.sample.sample_uid != "base:mt:0" for it in collected)
    # SQLite dedup ran strictly on a single coordinator thread.
    assert len(db_tids) == 1
    # Tokenizer cloned at most once per worker thread, and multiple workers were utilized.
    assert len(clone_tids) == len(set(clone_tids))
    assert 1 <= len(clone_tids) <= 4
    # Deferred formatting ran and cleared closures + raw bytes.
    assert all(it.prompt.startswith("fmt ") and "len=1" in it.prompt for it in collected)
    assert all(it.sample.raw_bytes == b"" for it in collected)
    assert all(it.sample.format_fn_512 is None for it in collected)


def test_remote_exists_not_found_vs_transient_error_and_retry() -> None:
    """Verify remote_exists returns False only on not-found, retries errors, and raises on fail."""
    cfg = load_config(ROOT / "config_colab_l4.yaml")
    cfg.rclone.retries = 3
    cfg.rclone.rcat_backoff_base_sec = 0.01

    # 1. Explicit rclone exit codes 3 (dir not found) and 4 (file not found) -> False, no retries
    for rc in (3, 4):
        calls = 0
        sleeps: list[float] = []

        def _missing_runner(
            cmd_arg: list[str], _rc: int = rc, **_kwargs: Any
        ) -> subprocess.CompletedProcess[str]:
            nonlocal calls
            calls += 1
            return subprocess.CompletedProcess(cmd_arg, _rc, "", "not found")

        up = RcloneRcatUploader(cfg, runner=_missing_runner, sleep_fn=sleeps.append)
        assert up.remote_exists("gdrive:udit_fp8_dataset/state/state.db") is False
        assert calls == 1
        assert sleeps == []

    # 2. Transient rc=1 error followed by rc=0 hit -> retries with backoff and returns True
    attempt = 0
    sleeps = []

    def _flaky_runner(cmd_arg: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return subprocess.CompletedProcess(cmd_arg, 1, "", "429 rate limit exceeded")
        return subprocess.CompletedProcess(
            cmd_arg, 0, json.dumps([{"Name": "state.db", "Size": 1234}]), ""
        )

    up_flaky = RcloneRcatUploader(cfg, runner=_flaky_runner, sleep_fn=sleeps.append)
    assert up_flaky.remote_exists("gdrive:udit_fp8_dataset/state/state.db") is True
    assert attempt == 2
    assert sleeps == [0.01]

    # 3. Persistent rc=1 network/auth error -> exhausts retries and raises RuntimeError (NOT False!)
    fail_calls = 0
    fail_sleeps: list[float] = []

    def _always_err_runner(cmd_arg: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal fail_calls
        fail_calls += 1
        return subprocess.CompletedProcess(cmd_arg, 1, "", "network timeout")

    up_err = RcloneRcatUploader(cfg, runner=_always_err_runner, sleep_fn=fail_sleeps.append)
    with pytest.raises(RuntimeError, match="exhausted 3 attempts"):
        up_err.remote_exists("gdrive:udit_fp8_dataset/state/state.db")
    assert fail_calls == 3
    assert fail_sleeps == [0.01, 0.02]


def test_decode_and_format_sample_corrupt_skip_exif_and_alpha_compositing() -> None:
    """Verify _PrefetchProducer skips corrupt samples and applies EXIF + white alpha composite."""

    def _make_raw_sample(
        uid: str,
        raw_bytes: bytes,
        format_fn: Any = None,
    ) -> RawStreamSample:
        return RawStreamSample(
            sample_uid=uid,
            orig_id=uid,
            source="test_src",
            pool="base",
            raw_bytes=raw_bytes,
            width=512,
            height=512,
            rating="general",
            year=2026,
            quality_tag="",
            original_caption="cap",
            formatted_caption_512="cap",
            format_fn_512=format_fn,
        )

    # 1. EXIF Orientation=6 (stored as 640x512 landscape, visually 512x640 portrait)
    exif_img = Image.new("RGB", (640, 512), (20, 40, 200))
    exif = exif_img.getexif()
    exif[274] = 6  # Rotate 90 CW -> width/height swap to 512x640
    buf_exif = io.BytesIO()
    exif_img.save(buf_exif, format="JPEG", exif=exif.tobytes())

    # 2. Fully transparent RGBA image -> must composite onto white (255, 255, 255)
    rgba_img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    buf_rgba = io.BytesIO()
    rgba_img.save(buf_rgba, format="PNG")

    # 3. Fully transparent LA image -> must composite onto white (255, 255, 255)
    la_img = Image.new("LA", (512, 512), (0, 0))
    buf_la = io.BytesIO()
    la_img.save(buf_la, format="PNG")

    # 4. Palette P image with transparency index 0 -> must composite onto white (255, 255, 255)
    p_img = Image.new("P", (512, 512), 0)
    p_img.putpalette([0, 0, 0] + [128] * (255 * 3))
    buf_p = io.BytesIO()
    p_img.save(buf_p, format="PNG", transparency=0)

    def _boom_fmt(_tc: Any) -> str:
        raise ValueError("broken formatter")

    samples = [
        _make_raw_sample("base:bad:corrupt", b"not_a_valid_image_bytes"),
        _make_raw_sample("base:bad:fmt", buf_rgba.getvalue(), format_fn=_boom_fmt),
        _make_raw_sample("base:ok:exif", buf_exif.getvalue()),
        _make_raw_sample("base:ok:rgba", buf_rgba.getvalue()),
        _make_raw_sample("base:ok:la", buf_la.getvalue()),
        _make_raw_sample("base:ok:p_trans", buf_p.getvalue()),
    ]

    class _EmptyStateDB:
        def is_sample_complete(self, _uid: str, require_1024: bool = False) -> bool:
            return False

    stop_event = threading.Event()
    producer = _PrefetchProducer(
        stream=iter(samples),
        state_db=_EmptyStateDB(),  # type: ignore[arg-type]
        resolutions=[512],
        require_1024=False,
        max_l512=64,
        max_l1024=64,
        portrait_y_offset=0.28,
        max_samples=None,
        stop_event=stop_event,
        queue_size=8,
        pool_name="base",
        decode_workers=2,
    )
    by_uid: dict[str, Any] = {}
    try:
        while True:
            producer.check_error()
            batch = producer.queue.get(timeout=5.0)
            if batch is None:
                producer.check_error()
                break
            for item in batch:
                by_uid[item.sample.sample_uid] = item
    finally:
        producer.stop_and_join()

    assert set(by_uid.keys()) == {"base:ok:exif", "base:ok:rgba", "base:ok:la", "base:ok:p_trans"}
    # EXIF 640x512 rotated 90 CW -> 512x640 -> portrait bucket (640, 416) or (608, 448) -> bh > bw
    exif_bh, exif_bw = by_uid["base:ok:exif"].bucket_hw
    assert exif_bh > exif_bw
    for uid in ("base:ok:rgba", "base:ok:la", "base:ok:p_trans"):
        arr = by_uid[uid].rgb_u8
        assert arr.shape == (512, 512, 3)
        assert int(arr.min()) == 255


def test_compiled_vae_runtime_fallback_to_eager_and_tokenizer_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify runtime torch.compile VAE failure falls back to eager and clone_tokenizer locks."""
    cfg = load_config(ROOT / "config.yaml")
    cfg.runtime.batch_size_512 = 2
    enc = object.__new__(UnifiedFP8Encoder)
    enc.cfg = cfg
    enc.device = "cpu"
    enc.vram_ceiling_gb = 6.5
    enc.save_dino_1024 = False
    enc.vae_channels_last = False
    enc.vae_compiled = True
    enc.hidden_idx = -2
    enc.d_txt_expected = 1024
    enc._tokenizer_dir = "dummy_dir"
    enc._tokenizer_lock = threading.Lock()
    enc._bn_mean = torch.zeros(1, 128, 1, 1)
    enc._bn_std = torch.ones(1, 128, 1, 1)

    compiled_calls = 0
    eager_calls = 0

    def _failing_compiled(_x: torch.Tensor) -> torch.Tensor:
        nonlocal compiled_calls
        compiled_calls += 1
        raise RuntimeError("simulated Inductor/Triton compile error")

    def _working_eager(x: torch.Tensor) -> torch.Tensor:
        nonlocal eager_calls
        eager_calls += 1
        b, _, h, w = x.shape
        return torch.zeros((b, 32, h // 8, w // 8), dtype=torch.float32)

    class _DummyVAE:
        def __init__(self) -> None:
            self.encoder: Any = _working_eager

        def encode(self, x: torch.Tensor) -> Any:
            out = self.encoder(x)
            dist = type("Dist", (), {"mean": out})()
            return type("Out", (), {"latent_dist": dist})()

    enc.vae = _DummyVAE()
    enc._vae_encoder_eager = _working_eager
    enc._vae_encoder_compiled = _failing_compiled

    rgb = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    items = enc.encode_batch(
        rgb_batch_u8=rgb,
        prompts=["", ""],
        resolution_tier=512,
        max_text_len=16,
        encode_dino=False,
    )
    assert len(items) == 2
    assert compiled_calls == 1
    assert eager_calls == 1
    assert enc.vae_compiled is False
    assert enc._vae_encoder_compiled is None
    assert enc.vae.encoder is _working_eager

    # Verify CUDA OOM still propagates to encode_batch split instead of disabling compile silently
    oom_calls = 0

    def _oom_compiled(x: torch.Tensor) -> torch.Tensor:
        nonlocal oom_calls
        oom_calls += 1
        raise RuntimeError("CUDA out of memory")

    enc._vae_encoder_compiled = _oom_compiled
    enc.vae_compiled = True
    items_oom = enc.encode_batch(
        rgb_batch_u8=rgb,
        prompts=["", ""],
        resolution_tier=512,
        max_text_len=16,
        encode_dino=False,
    )
    assert len(items_oom) == 2
    assert oom_calls == 1
    assert eager_calls == 3  # Split 2 -> 1 + 1 ran eager

    # Verify clone_tokenizer serializes concurrent AutoTokenizer.from_pretrained calls
    in_call = 0
    max_concurrent = 0
    check_lock = threading.Lock()

    class _FakeTok:
        padding_side = "left"
        pad_token = None
        eos_token = "<eos>"

    def _fake_from_pretrained(_path: str) -> _FakeTok:
        nonlocal in_call, max_concurrent
        with check_lock:
            in_call += 1
            max_concurrent = max(max_concurrent, in_call)
        time.sleep(0.02)
        with check_lock:
            in_call -= 1
        return _FakeTok()

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _fake_from_pretrained)
    threads = [threading.Thread(target=enc.clone_tokenizer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert max_concurrent == 1


def test_resumable_http_urllib3_identity_and_parquet_iter_batches_retry(tmp_path: Path) -> None:
    """Verify urllib3 retry + Accept-Encoding: identity and resilient Parquet batch streaming."""
    # 1. ResumableHTTPStream: Accept-Encoding: identity & urllib3.exceptions.HTTPError recovery
    payload = b"0123456789abcdef" * 2048  # 32 KB
    seen_headers: list[dict[str, str]] = []

    class _Urllib3FlakyResp:
        def __init__(self, status: int, data: bytes, headers: dict[str, str], fail_at: int | None):
            self.status_code = status
            self._data = data
            self.headers = headers
            self._fail_at = fail_at

        def iter_content(self, chunk_size: int = 16384):
            sent = 0
            while sent < len(self._data):
                if self._fail_at is not None and sent >= self._fail_at:
                    raise urllib3.exceptions.ReadTimeoutError(None, "http://example", "timed out")
                end = min(sent + chunk_size, len(self._data))
                if self._fail_at is not None:
                    end = min(end, self._fail_at)
                yield self._data[sent:end]
                sent = end

        def close(self) -> None:
            return None

    class _Urllib3Session:
        def __init__(self) -> None:
            self.n = 0

        def get(self, _url: str, headers: dict[str, str], **_kwargs: Any) -> _Urllib3FlakyResp:
            seen_headers.append(dict(headers))
            self.n += 1
            if self.n == 1:
                return _Urllib3FlakyResp(
                    200, payload, {"Content-Length": str(len(payload))}, fail_at=16_384
                )
            start = int(headers["Range"][len("bytes=") : -1])
            return _Urllib3FlakyResp(
                206,
                payload[start:],
                {"Content-Range": f"bytes {start}-{len(payload) - 1}/{len(payload)}"},
                fail_at=None,
            )

    sleeps: list[float] = []
    with ResumableHTTPStream(
        "https://example.invalid/file.tar",
        chunk_size=16_384,
        max_retries=3,
        backoff_base=0.01,
        session=_Urllib3Session(),  # type: ignore[arg-type]
        sleep_fn=sleeps.append,
    ) as stream:
        got = stream.read()
    assert got == payload
    assert seen_headers[0]["Accept-Encoding"] == "identity"
    assert sleeps == [0.01]

    # 2. stream_hf_parquet_image_source: iter_batches + transient retry resume + corrupt isolation
    cfg = load_config(ROOT / "config_colab_l4.yaml")
    cfg.http_stream.max_retries = 2
    cfg.http_stream.backoff_base_sec = 0.01
    cfg.filters.min_file_bytes = 100

    png_bytes_list: list[bytes] = []
    for i in range(5):
        arr = np.full((512, 512, 3), (i * 40 + 10) % 255, dtype=np.uint8)
        b = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(b, format="PNG")
        png_bytes_list.append(b.getvalue())

    good_tbl = pa.table(
        {
            "id": [f"id_{i}" for i in range(5)],
            "image": png_bytes_list,
            "prompt": [f"caption {i}" for i in range(5)],
        }
    )
    good_buf = io.BytesIO()
    pq.write_table(good_tbl, good_buf, row_group_size=2)
    good_parquet_bytes = good_buf.getvalue()

    class _MidStreamFailFile(io.BytesIO):
        """Fail with a transient transport error on the second row-group read."""

        def __init__(self, data: bytes) -> None:
            super().__init__(data)
            self._rg_reads = 0

        def read(self, size: int | None = -1) -> bytes:
            # Allow header/footer + first row-group, then trigger mid-shard transient error
            if size is not None and size > 10_000:
                self._rg_reads += 1
                if self._rg_reads >= 2:
                    raise requests.exceptions.ConnectionError("mid-shard transient reset")
            return super().read(size)

    open_counts: dict[str, int] = {}

    class _FlakyParquetFS:
        def open(self, path: str, _mode: str = "rb") -> io.BytesIO:
            open_counts[path] = open_counts.get(path, 0) + 1
            if path.endswith("bad.parquet"):
                return io.BytesIO(b"corrupt_not_parquet")
            if open_counts[path] == 1:
                return _MidStreamFailFile(good_parquet_bytes)
            return io.BytesIO(good_parquet_bytes)

    finished_archives: list[tuple[str, str, str]] = []
    pq_sleeps: list[float] = []
    out_samples = list(
        stream_hf_parquet_image_source(
            repo_id="org/ds",
            parquet_glob="*.parquet",
            source_name="test_pq",
            pool="base",
            cfg=cfg,
            min_short_side=512,
            max_text_len_512=64,
            max_text_len_1024=64,
            on_archive_finished=lambda p, s, a: finished_archives.append((p, s, a)),
            seed=1,
            batch_size=2,
            fs_override=_FlakyParquetFS(),
            pq_files_override=["bad.parquet", "good.parquet"],
            sleep_fn=pq_sleeps.append,
        )
    )
    # No duplicates after mid-shard retry resume; corrupt archive skipped cleanly
    assert [s.orig_id for s in out_samples] == [f"id_{i}" for i in range(5)]
    assert open_counts["datasets/org/ds/good.parquet"] == 2
    assert finished_archives == [("base", "test_pq", "good.parquet")]
    assert pq_sleeps == [0.01]


def test_prefetch_producer_closes_stream_and_stops_blocked_interleaver() -> None:
    """Verify stop_and_join wakes blocked interleave_weighted_sources and leaves no threads."""
    closed_sources: set[str] = set()
    blocker = threading.Event()

    def _blocked_infinite_gen(name: str):
        try:
            blocker.wait(timeout=5.0)
            i = 0
            while True:
                yield RawStreamSample(
                    sample_uid=f"base:{name}:{i}",
                    orig_id=str(i),
                    source=name,
                    pool="base",
                    raw_bytes=b"",
                    width=512,
                    height=512,
                    rating="general",
                    year=2026,
                    quality_tag="",
                    original_caption="",
                    formatted_caption_512="",
                )
                i += 1
        finally:
            closed_sources.add(name)

    class _EmptyStateDB:
        def is_sample_complete(self, _uid: str, require_1024: bool = False) -> bool:
            return False

    pool_stop = threading.Event()
    outer_stop = threading.Event()
    base_threads = {
        t.name
        for t in threading.enumerate()
        if t.name.startswith(("src-prefetch-", "http-pil-prefetch-"))
    }
    stream = interleave_weighted_sources(
        {"s1": _blocked_infinite_gen("s1"), "s2": _blocked_infinite_gen("s2")},
        {"s1": 0.5, "s2": 0.5},
        seed=42,
        prefetch_per_source=4,
        stop_event=pool_stop,
    )
    producer = _PrefetchProducer(
        stream=stream,
        state_db=_EmptyStateDB(),  # type: ignore[arg-type]
        resolutions=[512],
        require_1024=False,
        max_l512=64,
        max_l1024=64,
        portrait_y_offset=0.28,
        max_samples=None,
        stop_event=outer_stop,
        queue_size=4,
        pool_name="blocked",
        decode_workers=2,
        stream_stop_event=pool_stop,
    )
    time.sleep(0.1)
    # Stop producer BEFORE unblocking sources so stop_event must wake the blocked interleaver
    t0 = time.monotonic()
    unblock_timer = threading.Timer(0.15, blocker.set)
    unblock_timer.start()
    try:
        producer.stop_and_join(timeout=3.0)
    finally:
        unblock_timer.cancel()
        blocker.set()
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    assert outer_stop.is_set() is False
    assert closed_sources == {"s1", "s2"}
    alive = {
        t.name
        for t in threading.enumerate()
        if t.name.startswith(("src-prefetch-", "http-pil-prefetch-"))
    }
    assert alive == base_threads


class _FakeResponse:
    """Minimal requests.Response stand-in for Drive API v3 unit tests."""

    def __init__(
        self,
        status_code: int,
        json_body: Any = None,
        headers: dict[str, str] | None = None,
        content: bytes = b"",
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._json_body = json_body
        self.headers = dict(headers or {})
        self._content = content
        self.text = text or (json.dumps(json_body) if json_body is not None else "")
        self.closed = False

    def json(self) -> Any:
        if isinstance(self._json_body, Exception):
            raise self._json_body
        return self._json_body

    def iter_content(self, chunk_size: int = 1024 * 1024) -> Any:
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i : i + chunk_size]

    def close(self) -> None:
        self.closed = True


class _FakeDriveServer:
    """In-memory Google Drive REST API v3 simulator supporting resumable uploads & Range."""

    def __init__(self) -> None:
        self._next_id = 1
        self._clock = 1
        self.items: dict[str, dict[str, Any]] = {}
        self.sessions: dict[str, dict[str, Any]] = {}
        self.requests_log: list[tuple[str, str, dict[str, Any]]] = []
        self.credentials = type(
            "_FakeCreds",
            (),
            {
                "valid": True,
                "refresh_count": 0,
                "refresh": lambda self_c, _req: (
                    setattr(self_c, "refresh_count", self_c.refresh_count + 1),
                    setattr(self_c, "valid", True),
                ),
            },
        )()
        self.hook: Any = None

    def _alloc_id(self, prefix: str = "id") -> str:
        val = f"{prefix}_{self._next_id}"
        self._next_id += 1
        return val

    def _next_mtime(self) -> str:
        ts = f"2026-12-19T00:00:{self._clock:02d}Z"
        self._clock += 1
        return ts

    def add_item(
        self,
        name: str,
        parent_id: str,
        *,
        is_folder: bool = False,
        data: bytes = b"",
        item_id: str | None = None,
        modified_time: str | None = None,
    ) -> str:
        fid = item_id or self._alloc_id("dir" if is_folder else "file")
        self.items[fid] = {
            "id": fid,
            "name": name,
            "parents": [parent_id],
            "mimeType": "application/vnd.google-apps.folder"
            if is_folder
            else "application/octet-stream",
            "data": b"" if is_folder else bytes(data),
            "size": "0" if is_folder else str(len(data)),
            "md5Checksum": "" if is_folder else hashlib.md5(data).hexdigest(),
            "modifiedTime": modified_time or self._next_mtime(),
            "trashed": False,
        }
        return fid

    def _parse_q(self, q: str) -> list[dict[str, Any]]:
        import re

        m_name = re.search(r"name='((?:\\.|[^'])*)'", q)
        m_parent = re.search(r"'((?:\\.|[^'])*)'\s+in\s+parents", q)
        assert m_parent is not None, f"Unparseable q: {q}"
        name = m_name.group(1).replace("\\'", "'").replace("\\\\", "\\") if m_name else None
        parent = m_parent.group(1).replace("\\'", "'").replace("\\\\", "\\")
        want_folder = "mimeType='application/vnd.google-apps.folder'" in q
        exclude_folder = "mimeType!='application/vnd.google-apps.folder'" in q

        out: list[dict[str, Any]] = []
        for item in self.items.values():
            if item["trashed"] or parent not in item["parents"]:
                continue
            if name is not None and item["name"] != name:
                continue
            is_dir = item["mimeType"] == "application/vnd.google-apps.folder"
            if want_folder and not is_dir:
                continue
            if exclude_folder and is_dir:
                continue
            out.append(
                {
                    "id": item["id"],
                    "name": item["name"],
                    "size": item["size"],
                    "md5Checksum": item["md5Checksum"],
                    "modifiedTime": item["modifiedTime"],
                }
            )
        out.sort(key=lambda e: e["modifiedTime"], reverse=True)
        return out

    def request(self, method: str, url: str, **kwargs: Any) -> _FakeResponse:
        self.requests_log.append((method, url, kwargs))
        if self.hook is not None:
            override = self.hook(method, url, kwargs, self)
            if override is not None:
                return override

        params = kwargs.get("params") or {}
        headers = kwargs.get("headers") or {}

        # Resumable upload initiation
        if url.startswith("https://www.googleapis.com/upload/drive/v3/files"):
            body = kwargs.get("json") or {}
            total = int(headers["X-Upload-Content-Length"])
            sess_id = self._alloc_id("sess")
            sess_uri = f"https://www.googleapis.com/upload/session/{sess_id}"
            existing_id = None
            if method == "PATCH":
                existing_id = url.rsplit("/", 1)[-1]
            self.sessions[sess_uri] = {
                "name": body["name"],
                "parents": body.get("parents"),
                "existing_id": existing_id,
                "total": total,
                "buf": bytearray(),
            }
            return _FakeResponse(200, headers={"Location": sess_uri})

        # Resumable upload chunk / status probe
        if url.startswith("https://www.googleapis.com/upload/session/"):
            sess = self.sessions.get(url)
            if sess is None:
                return _FakeResponse(404, text="session expired")
            cr = headers.get("Content-Range", "")
            data = kwargs.get("data") or b""
            if cr.startswith("bytes */"):
                total = sess["total"]
                if total == 0 and len(sess["buf"]) == 0:
                    fid = sess["existing_id"] or self._alloc_id("file")
                    parent_id = (
                        self.items[fid]["parents"][0] if sess["existing_id"] else sess["parents"][0]
                    )
                    self.add_item(sess["name"], parent_id, data=b"", item_id=fid)
                    item = self.items[fid]
                    self.sessions.pop(url, None)
                    return _FakeResponse(
                        200,
                        json_body={
                            "id": fid,
                            "name": item["name"],
                            "size": item["size"],
                            "md5Checksum": item["md5Checksum"],
                        },
                    )
                if len(sess["buf"]) == 0:
                    return _FakeResponse(308)
                return _FakeResponse(308, headers={"Range": f"bytes=0-{len(sess['buf']) - 1}"})

            range_part = cr.split(" ", 1)[1]
            span, total_str = range_part.split("/", 1)
            start_s, end_s = span.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            total = int(total_str)
            assert end - start + 1 == len(data)
            if start <= len(sess["buf"]):
                sess["buf"][start : end + 1] = data
            else:
                raise AssertionError(
                    f"Non-contiguous upload start={start} > have={len(sess['buf'])}"
                )

            if len(sess["buf"]) < total:
                return _FakeResponse(308, headers={"Range": f"bytes=0-{len(sess['buf']) - 1}"})

            blob = bytes(sess["buf"])
            if sess["existing_id"]:
                fid = sess["existing_id"]
                parent_id = self.items[fid]["parents"][0]
            else:
                fid = self._alloc_id("file")
                parent_id = sess["parents"][0]
            self.add_item(sess["name"], parent_id, data=blob, item_id=fid)
            item = self.items[fid]
            self.sessions.pop(url, None)
            return _FakeResponse(
                200,
                json_body={
                    "id": fid,
                    "name": item["name"],
                    "size": item["size"],
                    "md5Checksum": item["md5Checksum"],
                },
            )

        # Metadata / list / create / patch / delete / download
        if url == "https://www.googleapis.com/drive/v3/files":
            if method == "GET":
                return _FakeResponse(200, json_body={"files": self._parse_q(params["q"])})
            if method == "POST":
                body = kwargs.get("json") or {}
                is_dir = body.get("mimeType") == "application/vnd.google-apps.folder"
                fid = self.add_item(body["name"], body["parents"][0], is_folder=is_dir)
                return _FakeResponse(200, json_body={"id": fid, "name": body["name"]})

        if url.startswith("https://www.googleapis.com/drive/v3/files/"):
            fid = url.rsplit("/", 1)[-1]
            item = self.items.get(fid)
            if item is None:
                return _FakeResponse(404, text="not found")
            if method == "GET" and params.get("alt") == "media":
                return _FakeResponse(200, content=item["data"])
            if method == "PATCH":
                body = kwargs.get("json") or {}
                if "name" in body:
                    item["name"] = body["name"]
                if params.get("removeParents"):
                    for rp in params["removeParents"].split(","):
                        if rp in item["parents"]:
                            item["parents"].remove(rp)
                if params.get("addParents"):
                    for ap in params["addParents"].split(","):
                        if ap not in item["parents"]:
                            item["parents"].append(ap)
                item["modifiedTime"] = self._next_mtime()
                return _FakeResponse(
                    200,
                    json_body={
                        "id": fid,
                        "name": item["name"],
                        "parents": item["parents"],
                    },
                )
            if method == "DELETE":
                self.items.pop(fid, None)
                return _FakeResponse(204)

        raise AssertionError(f"Unhandled fake Drive request: {method} {url} {kwargs}")


def test_gdrive_folder_resolve_escape_and_cache() -> None:
    """Verify folder path resolution from root, apostrophe escaping, cache, and auto-create."""
    cfg = load_config(ROOT / "config_colab_l4.yaml")
    cfg.rclone.retries = 2
    cfg.rclone.rcat_backoff_base_sec = 0.01
    srv = _FakeDriveServer()
    up = GDriveAPIUploader(cfg, session_factory=lambda: srv, sleep_fn=lambda _: None)

    # Missing folder returns False without creating anything
    assert up.remote_exists("gdrive:O'Brien's Folder/shards_512/a.tar") is False
    assert srv.items == {}
    list_qs = [
        kw["params"]["q"]
        for m, u, kw in srv.requests_log
        if m == "GET" and u.endswith("/drive/v3/files")
    ]
    assert len(list_qs) == 1
    assert "name='O\\'Brien\\'s Folder'" in list_qs[0]
    assert "'root' in parents" in list_qs[0]

    # Upload creates missing subfolders and caches them for subsequent calls
    up.upload_bytes(b"hello", "gdrive:O'Brien's Folder/shards_512/a.tar")
    assert up.remote_exists("gdrive:O'Brien's Folder/shards_512/a.tar") is True
    folder_queries_before = sum(
        1
        for m, u, kw in srv.requests_log
        if m == "GET"
        and u.endswith("/drive/v3/files")
        and "mimeType='application/vnd.google-apps.folder'" in kw["params"]["q"]
    )
    up.upload_bytes(b"world", "gdrive:O'Brien's Folder/shards_512/b.tar")
    folder_queries_after = sum(
        1
        for m, u, kw in srv.requests_log
        if m == "GET"
        and u.endswith("/drive/v3/files")
        and "mimeType='application/vnd.google-apps.folder'" in kw["params"]["q"]
    )
    assert folder_queries_after == folder_queries_before


def test_gdrive_resumable_upload_chunks_503_range_resume_md5_and_smoke() -> None:
    """Verify multi-chunk upload, 503 recovery via Range status, PATCH overwrite, and MD5 check."""
    from test_rclone_live import run_live_rclone_smoke_test

    cfg = load_config(ROOT / "config_colab_l4.yaml")
    cfg.rclone.retries = 3
    cfg.rclone.rcat_backoff_base_sec = 0.01
    srv = _FakeDriveServer()
    sleeps: list[float] = []
    chunk_size = 256 * 1024
    payload = os.urandom(600_000)  # 3 chunks: 256 KiB + 256 KiB + ~75 KiB
    partial_chunk2_bytes = 102_400
    injected_503 = False
    chunk_put_offsets: list[int] = []
    status_probes = 0

    def _hook(method: str, url: str, kwargs: dict[str, Any], s: _FakeDriveServer) -> Any:
        nonlocal injected_503, status_probes
        if method == "PUT" and "/upload/session/" in url:
            cr = kwargs.get("headers", {}).get("Content-Range", "")
            if cr.startswith("bytes */"):
                status_probes += 1
                return None
            span = cr.split(" ", 1)[1].split("/", 1)[0]
            start = int(span.split("-", 1)[0])
            chunk_put_offsets.append(start)
            if not injected_503 and start == chunk_size:
                injected_503 = True
                # Simulate Drive persisting only the first 100 KiB of chunk 2 before returning 503
                s.sessions[url]["buf"].extend(kwargs["data"][:partial_chunk2_bytes])
                return _FakeResponse(503, text="backend error")
        return None

    srv.hook = _hook
    up = GDriveAPIUploader(
        cfg,
        session_factory=lambda: srv,
        sleep_fn=sleeps.append,
        chunk_size=chunk_size,
    )

    remote = up.remote_shard_path("base_512px_000000.tar", 512)
    written = up.upload_bytes(io.BytesIO(payload), remote)
    assert written == len(payload)
    assert injected_503 is True
    assert status_probes == 1
    assert chunk_put_offsets[0] == 0
    assert chunk_put_offsets[1] == chunk_size
    # Resumed precisely at buffered byte offset (262144 + 102400 = 364544)
    assert chunk_put_offsets[2] == chunk_size + partial_chunk2_bytes
    assert sleeps == [0.01]
    assert up.cat_bytes(remote) == payload

    # Overwriting existing file uses PATCH (no duplicate file created)
    payload_v2 = b"updated-content"
    srv.hook = None
    up.upload_bytes(payload_v2, remote)
    matching = [it for it in srv.items.values() if it["name"] == "base_512px_000000.tar"]
    assert len(matching) == 1
    assert matching[0]["data"] == payload_v2
    assert any(m == "PATCH" and "/upload/drive/v3/files/" in u for m, u, _ in srv.requests_log)

    # MD5 mismatch in 200 response triggers retries and raises RuntimeError
    def _bad_md5_hook(method: str, url: str, kwargs: dict[str, Any], s: _FakeDriveServer) -> Any:
        if method == "PUT" and "/upload/session/" in url:
            cr = kwargs.get("headers", {}).get("Content-Range", "")
            if not cr.startswith("bytes */"):
                return _FakeResponse(
                    200,
                    json_body={
                        "id": "bad_id",
                        "name": "bad.bin",
                        "size": str(len(kwargs["data"])),
                        "md5Checksum": "0" * 32,
                    },
                )
        return None

    srv.hook = _bad_md5_hook
    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        up.upload_bytes(b"check-me", up.remote_path("bad.bin"))

    # Live smoke helper works end-to-end with GDriveAPIUploader (multi-chunk)
    srv.hook = None
    smoke_res = run_live_rclone_smoke_test(cfg, size_bytes=600_000, uploader=up)
    assert smoke_res["backend"] == "gdrive_api"
    assert smoke_res["exists_before_delete"] is True
    assert smoke_res["roundtrip_match"] is True
    assert smoke_res["deleted"] is True
    assert smoke_res["exists_after_delete"] is False


def test_gdrive_remote_exists_empty_vs_errors_and_retries() -> None:
    """Verify GDriveAPIUploader.remote_exists returns False only on 200 empty, retries errors."""
    cfg = load_config(ROOT / "config_colab_l4.yaml")
    cfg.rclone.retries = 3
    cfg.rclone.rcat_backoff_base_sec = 0.01

    # 1. Transient 403/429/500 followed by 200 hit -> retries and returns True
    for err_code in (403, 429, 500):
        srv = _FakeDriveServer()
        root_dir = srv.add_item("udit_fp8_dataset", "root", is_folder=True)
        state_dir = srv.add_item("state", root_dir, is_folder=True)
        srv.add_item("state.db", state_dir, data=b"sqlite")
        calls = 0
        sleeps: list[float] = []

        def _flaky(
            method: str,
            url: str,
            kwargs: dict[str, Any],
            _s: _FakeDriveServer,
            _code: int = err_code,
        ) -> Any:
            nonlocal calls
            if method == "GET" and url.endswith("/drive/v3/files"):
                calls += 1
                if calls == 1:
                    return _FakeResponse(_code, text=f"transient {_code}")
            return None

        srv.hook = _flaky
        up = GDriveAPIUploader(cfg, session_factory=lambda _s=srv: _s, sleep_fn=sleeps.append)
        assert up.remote_exists("gdrive:udit_fp8_dataset/state/state.db") is True
        assert sleeps == [0.01]

    # 2. Persistent 500 -> raises RuntimeError (never returns False!)
    srv_500 = _FakeDriveServer()
    srv_500.hook = lambda m, u, _kw, _s: _FakeResponse(500, text="server error")
    sleeps_500: list[float] = []
    up_500 = GDriveAPIUploader(cfg, session_factory=lambda: srv_500, sleep_fn=sleeps_500.append)
    with pytest.raises(RuntimeError, match="exhausted 3 attempts"):
        up_500.remote_exists("gdrive:udit_fp8_dataset/state/state.db")
    assert sleeps_500 == [0.01, 0.02]

    # 3. Persistent 401 -> refreshes credentials under lock and raises after retries
    srv_401 = _FakeDriveServer()
    srv_401.hook = lambda m, u, _kw, _s: _FakeResponse(401, text="unauthorized")
    up_401 = GDriveAPIUploader(
        cfg,
        session_factory=lambda: srv_401,
        request_factory=lambda: object(),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(RuntimeError, match="exhausted 3 attempts"):
        up_401.remote_exists("gdrive:udit_fp8_dataset/state/state.db")
    assert srv_401.credentials.refresh_count == 2


def test_gdrive_atomic_state_backup_duplicates_and_download(tmp_path: Path) -> None:
    """Verify state.db.gz.tmp -> delete old .gz.bak -> PATCH .gz->.gz.bak -> PATCH .tmp->.gz."""
    cfg = load_config(ROOT / "config_colab_l4.yaml")
    cfg.env.state_dir = tmp_path / "state"
    cfg.rclone.retries = 2
    cfg.rclone.rcat_backoff_base_sec = 0.01

    srv = _FakeDriveServer()
    root_dir = srv.add_item("udit_fp8_dataset", "root", is_folder=True)
    state_dir = srv.add_item("state", root_dir, is_folder=True)
    old_db_id = srv.add_item(
        "state.db.gz",
        state_dir,
        data=b"stale-dup-db",
        item_id="db_old",
        modified_time="2026-12-18T00:00:01Z",
    )
    cur_db_id = srv.add_item(
        "state.db.gz",
        state_dir,
        data=b"current-db-v1",
        item_id="db_cur",
        modified_time="2026-12-19T00:00:01Z",
    )
    old_bak_id = srv.add_item(
        "state.db.gz.bak",
        state_dir,
        data=b"old-bak",
        item_id="bak_old",
        modified_time="2026-12-17T00:00:01Z",
    )

    up = GDriveAPIUploader(cfg, session_factory=lambda: srv, sleep_fn=lambda _: None)
    with PipelineStateDB(cfg.state_db_path) as db:
        db.commit_uploaded_shard(
            shard_name="base_512px_000000.tar",
            pool="base",
            resolution_tier=512,
            remote_path="gdrive:udit_fp8_dataset/shards_512/base_512px_000000.tar",
            metadata_remote_path="gdrive:udit_fp8_dataset/metadata/part_000000.parquet",
            num_samples=2,
            size_bytes=1234,
            metadata_size_bytes=56,
            sha256="a" * 64,
            sample_records=[],
            completed_archives=[],
        )
        assert up.push_remote_state(db) is True

    # Local snapshot files must be deleted
    assert not cfg.state_snapshot_path.exists()
    assert not cfg.state_snapshot_gz_path.exists()
    # Old .bak must be deleted
    assert old_bak_id not in srv.items
    # Newest previous state.db.gz became state.db.gz.bak; stale dup untouched
    assert srv.items[cur_db_id]["name"] == "state.db.gz.bak"
    assert srv.items[cur_db_id]["data"] == b"current-db-v1"
    assert srv.items[old_db_id]["name"] == "state.db.gz"

    # Verify ordering: state.db.gz.tmp uploaded -> DELETE bak_old -> PATCH db_cur -> PATCH tmp
    upload_idx = next(
        i
        for i, (m, u, kw) in enumerate(srv.requests_log)
        if m == "POST"
        and "/upload/drive/v3/files" in u
        and kw.get("json", {}).get("name") == "state.db.gz.tmp"
    )
    del_bak_idx = next(
        i
        for i, (m, u, _kw) in enumerate(srv.requests_log)
        if m == "DELETE" and u.endswith(f"/{old_bak_id}")
    )
    rename_cur_idx = next(
        i
        for i, (m, u, kw) in enumerate(srv.requests_log)
        if m == "PATCH"
        and u.endswith(f"/{cur_db_id}")
        and kw.get("json", {}).get("name") == "state.db.gz.bak"
    )
    rename_tmp_idx = next(
        i
        for i, (m, u, kw) in enumerate(srv.requests_log)
        if m == "PATCH"
        and u.startswith("https://www.googleapis.com/drive/v3/files/")
        and not u.endswith(f"/{cur_db_id}")
        and kw.get("json", {}).get("name") == "state.db.gz"
    )
    assert upload_idx < del_bak_idx < rename_cur_idx < rename_tmp_idx

    # Pull into fresh directory picks newest modifiedTime (the real gzipped snapshot) & strips WAL
    cfg_b = load_config(ROOT / "config_colab_l4.yaml")
    cfg_b.env.state_dir = tmp_path / "state_b"
    cfg_b.env.state_dir.mkdir(parents=True, exist_ok=True)
    wal_path = Path(f"{cfg_b.state_db_path}-wal")
    shm_path = Path(f"{cfg_b.state_db_path}-shm")
    wal_path.write_bytes(b"stale-wal")
    shm_path.write_bytes(b"stale-shm")

    up_b = GDriveAPIUploader(cfg_b, session_factory=lambda: srv, sleep_fn=lambda _: None)
    restored = up_b.pull_remote_state(force=True)
    assert restored["state_db_source"] == "state.db.gz"
    assert not wal_path.exists() and not shm_path.exists()
    with PipelineStateDB(cfg_b.state_db_path) as db_b:
        assert db_b.get_daily_uploaded_bytes() == 1234 + 56

    # Download MD5 mismatch must fail without corrupting existing local file
    target_file = tmp_path / "keep.bin"
    target_file.write_bytes(b"original-good")
    srv.add_item("corrupt.bin", root_dir, data=b"real-bytes", item_id="corrupt_id")
    srv.items["corrupt_id"]["md5Checksum"] = "f" * 32
    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        up_b.download_file("gdrive:udit_fp8_dataset/corrupt.bin", target_file)
    assert target_file.read_bytes() == b"original-good"
    assert not list(tmp_path.glob("*.tmp"))


def test_a100_config_qwen_quantization_dino_compile_fallback_and_timing(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify A100/L4/8GB configs, qwen_quantization='none', compile_dino fallback & timing."""
    cfg_8g = load_config(ROOT / "config.yaml")
    assert cfg_8g.runtime.vram_ceiling_gb == 6.5
    assert cfg_8g.runtime.batch_size_512 == 8
    assert cfg_8g.runtime.batch_size_1024 == 2
    assert cfg_8g.runtime.qwen_quantization == "torchao_int8_wo"
    assert cfg_8g.runtime.compile_dino is False
    assert cfg_8g.runtime.cudnn_benchmark is False
    assert cfg_8g.runtime.upload_workers == 1
    assert cfg_8g.runtime.isolate_gpu_process is False
    assert cfg_8g.runtime.shard_target_mb == 256
    assert cfg_8g.runtime.shard_max_mb == 512
    assert cfg_8g.state_sync.push_every_n_shards == 15
    assert cfg_8g.state_sync.push_every_sec == 600.0

    cfg_l4 = load_config(ROOT / "config_colab_l4.yaml")
    assert cfg_l4.runtime.qwen_quantization == "none"
    assert cfg_l4.runtime.compile_dino is True
    assert cfg_l4.runtime.cudnn_benchmark is True
    assert cfg_l4.state_sync.push_every_n_shards == 15
    assert cfg_l4.state_sync.push_every_sec == 600.0

    cfg_a100 = load_config(ROOT / "config_colab_a100.yaml")
    assert cfg_a100.runtime.vram_ceiling_gb == 36.0
    assert cfg_a100.runtime.batch_size_512 == 48
    assert cfg_a100.runtime.batch_size_1024 == 12
    assert cfg_a100.runtime.prefetch_queue_size == 512
    assert cfg_a100.runtime.prefetch_per_source == 64
    assert cfg_a100.runtime.decode_workers == 12
    assert cfg_a100.runtime.danbooru_stream_workers == 8
    assert cfg_a100.runtime.max_buffered_rgb_items == 576
    assert cfg_a100.runtime.max_buffered_rgb_items >= 8 * cfg_a100.runtime.batch_size_512
    assert cfg_a100.runtime.shard_target_mb == 480
    assert cfg_a100.runtime.shard_max_mb == 512
    assert cfg_a100.runtime.qwen_quantization == "none"
    assert cfg_a100.runtime.compile_vae is True
    assert cfg_a100.runtime.compile_dino is True
    assert cfg_a100.runtime.compile_qwen is True
    assert cfg_a100.runtime.dino_compile_mode == "reduce-overhead"
    assert cfg_a100.runtime.qwen_compile_mode == "reduce-overhead"
    assert cfg_l4.runtime.dino_compile_mode == "default"
    assert cfg_l4.runtime.qwen_compile_mode == "default"
    assert cfg_l4.runtime.isolate_gpu_process is True
    assert cfg_a100.runtime.cudnn_benchmark is True
    assert cfg_a100.runtime.upload_workers == 2
    assert cfg_a100.runtime.isolate_gpu_process is True
    assert cfg_a100.runtime.gpu_pacing_enabled is False
    assert cfg_a100.runtime.resize_resample == "bicubic"
    assert cfg_a100.http_stream.chunk_size_bytes == 1_048_576
    assert cfg_a100.rclone.gdrive_chunk_mb == 256
    assert cfg_a100.rclone.retries == 8
    assert cfg_a100.state_sync.enabled is True
    assert cfg_a100.state_sync.push_every_n_shards == 15
    assert cfg_a100.state_sync.push_every_sec == 600.0
    assert cfg_a100.rclone.backend == "gdrive_api"

    # Colab notebook silences httpx spam
    nb_txt = (ROOT / "colab" / "colab_l4_pipeline.ipynb").read_text(encoding="utf-8")
    assert 'logging.getLogger(\\"httpx\\").setLevel(logging.WARNING)' in nb_txt

    # qwen_quantization='none' must skip torchao completely even on CUDA
    dummy_lin = torch.nn.Linear(8, 8)
    assert _apply_weight_only_quant(dummy_lin, "none", "cuda") == "none"

    # Verify encoders.py never uses max_autotune for vae.encoder
    enc_src = (ROOT / "scripts" / "fp8_pipeline" / "encoders.py").read_text(encoding="utf-8")
    assert '"max_autotune": True' not in enc_src
    assert 'mode="max-autotune"' not in enc_src

    # Verify compile_dino runtime fallback to eager + startup timing log (vae_ms/dino_ms/qwen_ms)
    cfg_a100.runtime.batch_size_512 = 2
    enc = object.__new__(UnifiedFP8Encoder)
    enc.cfg = cfg_a100
    enc.device = "cpu"
    enc.vram_ceiling_gb = 36.0
    enc.save_dino_1024 = False
    enc.vae_channels_last = False
    enc.vae_compiled = False
    enc.dino_compiled = True
    enc._timing_batches_logged = 0
    enc.last_batch_timing_ms = None
    enc.hidden_idx = -2
    enc.d_txt_expected = 1024
    enc._bn_mean = torch.zeros(1, 128, 1, 1)
    enc._bn_std = torch.ones(1, 128, 1, 1)
    enc.dino_backend = "timm"
    enc.dino_num_prefix = 1
    enc._dino_mean = torch.zeros(1, 3, 1, 1)
    enc._dino_std = torch.ones(1, 3, 1, 1)
    enc._pca_mean_bf16 = torch.zeros(16, dtype=torch.bfloat16)
    enc._pca_comp_t_bf16 = torch.eye(16, 64, dtype=torch.bfloat16)

    def _vae_eager(x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        return torch.zeros((b, 32, h // 8, w // 8), dtype=torch.float32)

    class _DummyVAE:
        def __init__(self) -> None:
            self.encoder: Any = _vae_eager

        def encode(self, x: torch.Tensor) -> Any:
            out = self.encoder(x)
            dist = type("Dist", (), {"mean": out})()
            return type("Out", (), {"latent_dist": dist})()

    dino_compiled_calls = 0
    dino_eager_calls = 0

    def _dino_compiled_fail(_x: torch.Tensor) -> torch.Tensor:
        nonlocal dino_compiled_calls
        dino_compiled_calls += 1
        raise RuntimeError("simulated Inductor compile error for DINO")

    def _dino_eager_ok(x: torch.Tensor) -> torch.Tensor:
        nonlocal dino_eager_calls
        dino_eager_calls += 1
        b, _, h, w = x.shape
        n_patches = (h // 16) * (w // 16)
        return torch.zeros((b, 1 + n_patches, 16), dtype=torch.bfloat16)

    enc.vae = _DummyVAE()
    enc._vae_encoder_eager = _vae_eager
    enc._vae_encoder_compiled = None
    enc._dino_fn_eager = _dino_eager_ok
    enc._dino_fn_compiled = _dino_compiled_fail

    rgb = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    with caplog.at_level(logging.INFO, logger="fp8_pipeline.encoders"):
        items = enc.encode_batch(
            rgb_batch_u8=rgb,
            prompts=["", ""],
            resolution_tier=512,
            max_text_len=16,
            encode_dino=True,
        )
    assert len(items) == 2
    assert dino_compiled_calls == 1
    assert dino_eager_calls == 1
    assert enc.dino_compiled is False
    assert enc._dino_fn_compiled is None
    assert enc.last_batch_timing_ms is not None
    assert set(enc.last_batch_timing_ms.keys()) >= {"vae_ms", "dino_ms", "qwen_ms", "total_ms"}
    assert any(
        "vae_ms=" in rec.message and "dino_ms=" in rec.message and "qwen_ms=" in rec.message
        for rec in caplog.records
    )

    # Verify CUDA OOM inside compiled DINO propagates to encode_batch split & keeps compile active
    dino_oom_calls = 0

    def _dino_oom(_x: torch.Tensor) -> torch.Tensor:
        nonlocal dino_oom_calls
        dino_oom_calls += 1
        raise RuntimeError("CUDA out of memory")

    enc._dino_fn_compiled = _dino_oom
    enc.dino_compiled = True
    items_oom = enc.encode_batch(
        rgb_batch_u8=rgb,
        prompts=["", ""],
        resolution_tier=512,
        max_text_len=16,
        encode_dino=True,
    )
    assert len(items_oom) == 2
    assert dino_oom_calls == 1
    assert enc.dino_compiled is True
    assert dino_eager_calls == 3  # 1 from fallback + 2 from split (1 + 1)


def test_periodic_state_push_and_final_flush_on_exit_and_time(tmp_path: Path) -> None:
    """Verify push_every_n_shards, push_every_sec, and guaranteed final push in finally."""
    cfg = load_config(ROOT / "config_colab_l4.yaml")
    cfg.env.state_dir = tmp_path / "state"
    cfg.state_sync.enabled = True
    cfg.state_sync.push_every_n_shards = 3
    cfg.state_sync.push_every_sec = 0.0  # test shard-count trigger deterministically
    cfg.runtime.upload_workers = 1

    push_history: list[int] = []

    class _CountingUploader:
        def __init__(self) -> None:
            self.uploaded_shards: list[str] = []

        def upload_shard_and_metadata(
            self,
            shard_name: str,
            resolution_tier: int,
            tar_buffer: io.BytesIO,
            metadata_part_name: str,
            metadata_parquet_bytes: bytes,
            state_db: PipelineStateDB,
        ) -> tuple[str, str]:
            self.uploaded_shards.append(shard_name)
            return f"gdrive:root/shards_{resolution_tier}/{shard_name}", (
                f"gdrive:root/metadata/{metadata_part_name}"
            )

        def push_remote_state(self, state_db: PipelineStateDB) -> bool:
            committed = state_db.next_metadata_part_index()
            push_history.append(committed)
            return True

    def _make_job(idx: int) -> ShardUploadJob:
        buf = io.BytesIO(f"shard-{idx}".encode())
        packed = pack_samples_to_bytesio(
            samples=[
                EncodedSample(
                    sample_uid=f"base:s:{idx}",
                    sample_key=f"k{idx:04d}_512",
                    orig_id=str(idx),
                    source="synthetic",
                    pool="base",
                    resolution_tier=512,
                    bucket_hw=(512, 512),
                    rating="general",
                    year=2026,
                    quality_tag="masterpiece",
                    original_caption="c",
                    formatted_caption="c",
                    caption_len=1,
                    latent=quantize_fp8_e4m3fn(torch.zeros(32, 4, 4)),
                    dino_pca=quantize_fp8_e4m3fn(torch.zeros(2, 2, 64)),
                    text_emb=quantize_fp8_e4m3fn(torch.zeros(1, 1024)),
                )
            ],
            shard_name=f"base_512px_{idx:06d}.tar",
            pool="base",
            resolution_tier=512,
            shuffle_seed=42,
        )
        buf.close()
        meta_bytes = build_metadata_parquet_bytes(packed.metadata_rows)
        return ShardUploadJob(
            packed=packed,
            metadata_part_name=f"part_{idx:06d}.parquet",
            metadata_parquet_bytes=meta_bytes,
        )

    uploader = _CountingUploader()
    reports: list[Any] = []
    with PipelineStateDB(cfg.state_db_path) as db:
        worker = _AsyncUploadWorker(
            cfg,
            db,
            uploader,  # type: ignore[arg-type]
            reports,
            sync_state=True,
            upload_workers=1,
        )
        for i in range(5):
            worker.submit(_make_job(i))
        worker.join_and_close()
        # Local DB must have all 5 shards committed; only shard #3 triggered periodic push so far
        assert db.next_metadata_part_index() == 5
        assert push_history == [3]
        assert worker.has_unpushed_commits() is True
        assert worker.unpushed_shard_count() == 2

        # Final flush pushes remaining 2 shards; calling again is a no-op
        assert worker.flush_remote_state() is True
        assert push_history == [3, 5]
        assert worker.has_unpushed_commits() is False
        assert worker.flush_remote_state() is False

    # Also verify time-based push_every_sec trigger with injectable clock
    push_history.clear()
    cfg_time = load_config(ROOT / "config_colab_l4.yaml")
    cfg_time.env.state_dir = tmp_path / "state_time"
    cfg_time.state_sync.enabled = True
    cfg_time.state_sync.push_every_n_shards = 100
    cfg_time.state_sync.push_every_sec = 600.0
    now_box = [1000.0]

    with PipelineStateDB(cfg_time.state_db_path) as db_t:
        worker_t = _AsyncUploadWorker(
            cfg_time,
            db_t,
            uploader,  # type: ignore[arg-type]
            [],
            sync_state=True,
            upload_workers=1,
            clock_fn=lambda: now_box[0],
        )
        worker_t.submit(_make_job(0))
        worker_t._queue.join()
        assert push_history == []
        # Advance clock beyond 600s before shard #2 commits
        now_box[0] = 1605.0
        worker_t.submit(_make_job(1))
        worker_t.join_and_close()
        assert push_history == [2]
        assert worker_t.has_unpushed_commits() is False

    # End-to-end run_streaming_pipeline: normal exit flushes final state.db when shards < N
    cfg_e2e = load_config(ROOT / "config_colab_a100.yaml")
    cfg_e2e.env.state_dir = tmp_path / "state_e2e"
    cfg_e2e.runtime.batch_size_512 = 1
    cfg_e2e.runtime.upload_workers = 1
    cfg_e2e.state_sync.push_every_n_shards = 15
    cfg_e2e.state_sync.push_every_sec = 600.0
    FrozenDinoPCA(
        mean=torch.zeros(384),
        components=torch.eye(64, 384),
        explained_variance_ratio=torch.full((64,), 1.0 / 64.0),
        d_in=384,
        d_out=64,
        n_images=10,
        n_patches=640,
        model_id="test",
    ).save(cfg_e2e.pca_path)

    e2e_pushes: list[int] = []

    class _E2EUploader(_CountingUploader):
        def pull_remote_state(self, force: bool = False) -> dict[str, Any]:
            return {"state_db_source": None, "dino_pca_restored": False}

        def push_remote_state(self, state_db: PipelineStateDB) -> bool:
            e2e_pushes.append(state_db.next_metadata_part_index())
            return True

    class _TinyEncoder:
        def encode_batch(
            self,
            rgb_batch_u8: np.ndarray,
            prompts: list[str],
            resolution_tier: int,
            max_text_len: int,
        ) -> list[EncodedBatchItem]:
            b, bh, bw, _ = rgb_batch_u8.shape
            return [
                EncodedBatchItem(
                    latent=quantize_fp8_e4m3fn(torch.zeros(32, bh // 8, bw // 8)),
                    dino_pca=quantize_fp8_e4m3fn(torch.zeros(bh // 16, bw // 16, 64)),
                    text_emb=quantize_fp8_e4m3fn(torch.zeros(4, 1024)),
                    caption_len=4,
                )
                for _ in range(b)
            ]

    summary = run_streaming_pipeline(
        cfg=cfg_e2e,
        pool="base",
        synthetic_samples=2,
        sync_state=True,
        encoder_override=_TinyEncoder(),
        uploader_override=_E2EUploader(),  # type: ignore[arg-type]
    )
    assert len(summary.uploaded_shards) == 1
    assert e2e_pushes == [1]

    # Verify SIGINT mid-run still flushes unpushed committed shards in finally
    import signal as _signal

    e2e_pushes.clear()
    cfg_sig = load_config(ROOT / "config_colab_a100.yaml")
    cfg_sig.env.state_dir = tmp_path / "state_sigint"
    cfg_sig.runtime.batch_size_512 = 1
    cfg_sig.runtime.shard_target_mb = 0  # roll every sample into a shard
    cfg_sig.runtime.shard_max_mb = 1
    cfg_sig.runtime.upload_workers = 1
    cfg_sig.state_sync.push_every_n_shards = 15
    cfg_sig.state_sync.push_every_sec = 600.0
    FrozenDinoPCA(
        mean=torch.zeros(384),
        components=torch.eye(64, 384),
        explained_variance_ratio=torch.full((64,), 1.0 / 64.0),
        d_in=384,
        d_out=64,
        n_images=10,
        n_patches=640,
        model_id="test",
    ).save(cfg_sig.pca_path)

    class _SigintAfterTwoEncoder(_TinyEncoder):
        def __init__(self) -> None:
            self.calls = 0

        def encode_batch(
            self,
            rgb_batch_u8: np.ndarray,
            prompts: list[str],
            resolution_tier: int,
            max_text_len: int,
        ) -> list[EncodedBatchItem]:
            self.calls += 1
            out = super().encode_batch(rgb_batch_u8, prompts, resolution_tier, max_text_len)
            if self.calls == 2:
                os.kill(os.getpid(), _signal.SIGINT)
            return out

    summary_sig = run_streaming_pipeline(
        cfg=cfg_sig,
        pool="base",
        synthetic_samples=20,
        sync_state=True,
        flush_tail_on_shutdown=False,
        encoder_override=_SigintAfterTwoEncoder(),
        uploader_override=_E2EUploader(),  # type: ignore[arg-type]
    )
    assert summary_sig.interrupted is True
    assert len(summary_sig.uploaded_shards) >= 1
    assert e2e_pushes == [len(summary_sig.uploaded_shards)]


def test_parallel_upload_workers_2_thread_local_sessions_and_lock(tmp_path: Path) -> None:
    """Verify upload_workers=2 runs concurrent GDrive uploads via thread-local sessions safely."""
    cfg = load_config(ROOT / "config_colab_a100.yaml")
    cfg.env.state_dir = tmp_path / "state_par"
    cfg.runtime.upload_workers = 2
    cfg.state_sync.enabled = True
    cfg.state_sync.push_every_n_shards = 2
    cfg.state_sync.push_every_sec = 0.0

    srv = _FakeDriveServer()
    srv_lock = threading.Lock()
    sessions_created: list[int] = []
    session_threads: set[int] = set()
    active_uploads = 0
    max_concurrent_uploads = 0
    active_state_pushes = 0
    max_concurrent_state_pushes = 0
    state_lock = threading.Lock()

    class _ThreadLocalFakeSession:
        def __init__(self, sid: int) -> None:
            self.sid = sid

        def request(self, method: str, url: str, **kwargs: Any) -> Any:
            nonlocal active_uploads, max_concurrent_uploads
            is_chunk_put = method.upper() == "PUT"
            if is_chunk_put:
                with state_lock:
                    active_uploads += 1
                    max_concurrent_uploads = max(max_concurrent_uploads, active_uploads)
                time.sleep(0.04)
            try:
                with srv_lock:
                    return srv.request(method, url, **kwargs)
            finally:
                if is_chunk_put:
                    with state_lock:
                        active_uploads -= 1

    def _session_factory() -> _ThreadLocalFakeSession:
        with state_lock:
            sid = len(sessions_created)
            sessions_created.append(sid)
            session_threads.add(threading.get_ident())
        return _ThreadLocalFakeSession(sid)

    uploader = GDriveAPIUploader(
        cfg,
        session_factory=_session_factory,
        sleep_fn=lambda _: None,
    )
    orig_push = uploader.push_remote_state
    push_calls = 0

    def _tracked_push(state_db: PipelineStateDB) -> bool:
        nonlocal active_state_pushes, max_concurrent_state_pushes, push_calls
        with state_lock:
            active_state_pushes += 1
            max_concurrent_state_pushes = max(max_concurrent_state_pushes, active_state_pushes)
        try:
            time.sleep(0.02)
            ok = orig_push(state_db)
            if ok:
                with state_lock:
                    push_calls += 1
            return ok
        finally:
            with state_lock:
                active_state_pushes -= 1

    uploader.push_remote_state = _tracked_push  # type: ignore[method-assign]

    reports: list[Any] = []
    with PipelineStateDB(cfg.state_db_path) as db:
        worker = _AsyncUploadWorker(
            cfg,
            db,
            uploader,
            reports,
            sync_state=True,
            upload_workers=2,
        )
        assert worker._queue.maxsize == 2
        for idx in range(5):
            packed = pack_samples_to_bytesio(
                samples=[
                    EncodedSample(
                        sample_uid=f"base:par:{idx}",
                        sample_key=f"p{idx:04d}_512",
                        orig_id=str(idx),
                        source="synthetic",
                        pool="base",
                        resolution_tier=512,
                        bucket_hw=(512, 512),
                        rating="general",
                        year=2026,
                        quality_tag="masterpiece",
                        original_caption="cap",
                        formatted_caption="cap",
                        caption_len=1,
                        latent=quantize_fp8_e4m3fn(torch.zeros(32, 4, 4)),
                        dino_pca=quantize_fp8_e4m3fn(torch.zeros(2, 2, 64)),
                        text_emb=quantize_fp8_e4m3fn(torch.zeros(1, 1024)),
                    )
                ],
                shard_name=f"base_512px_{idx:06d}.tar",
                pool="base",
                resolution_tier=512,
                shuffle_seed=42 + idx,
            )
            worker.submit(
                ShardUploadJob(
                    packed=packed,
                    metadata_part_name=f"part_{idx:06d}.parquet",
                    metadata_parquet_bytes=build_metadata_parquet_bytes(packed.metadata_rows),
                )
            )
        worker.join_and_close()
        worker.flush_remote_state()
        assert db.next_metadata_part_index() == 5

    assert len(reports) == 5
    assert len(sessions_created) >= 2
    assert len(session_threads) >= 2
    assert max_concurrent_uploads == 2
    assert max_concurrent_state_pushes == 1
    assert push_calls >= 2
    assert uploader.remote_exists(uploader.remote_state_path("state.db.gz")) is True

    # Verify out-of-order commit safety under upload_workers=2:
    # Job 1 succeeds while Job 0 fails -> next indices must not collide with Job 1,
    # and Job 1's completed_archives must NOT be committed because Job 0 failed.
    cfg_ooo = load_config(ROOT / "config_colab_a100.yaml")
    cfg_ooo.env.state_dir = tmp_path / "state_ooo"
    cfg_ooo.runtime.upload_workers = 2

    class _FailShard0Uploader:
        def upload_shard_and_metadata(
            self,
            shard_name: str,
            resolution_tier: int,
            tar_buffer: io.BytesIO,
            metadata_part_name: str,
            metadata_parquet_bytes: bytes,
            state_db: PipelineStateDB,
        ) -> tuple[str, str]:
            if shard_name.endswith("_000000.tar"):
                time.sleep(0.08)
                raise RuntimeError("simulated shard 0 network failure")
            return f"gdrive:root/shards_{resolution_tier}/{shard_name}", (
                f"gdrive:root/metadata/{metadata_part_name}"
            )

        def push_remote_state(self, state_db: PipelineStateDB) -> bool:
            return True

    def _job_for_ooo(idx: int, archives: list[tuple[str, str, str]]) -> ShardUploadJob:
        packed = pack_samples_to_bytesio(
            samples=[
                EncodedSample(
                    sample_uid=f"base:ooo:{idx}",
                    sample_key=f"o{idx:04d}_512",
                    orig_id=str(idx),
                    source="danbooru2026",
                    pool="base",
                    resolution_tier=512,
                    bucket_hw=(512, 512),
                    rating="general",
                    year=2026,
                    quality_tag="masterpiece",
                    original_caption="c",
                    formatted_caption="c",
                    caption_len=1,
                    latent=quantize_fp8_e4m3fn(torch.zeros(32, 4, 4)),
                    dino_pca=quantize_fp8_e4m3fn(torch.zeros(2, 2, 64)),
                    text_emb=quantize_fp8_e4m3fn(torch.zeros(1, 1024)),
                )
            ],
            shard_name=f"base_512px_{idx:06d}.tar",
            pool="base",
            resolution_tier=512,
            shuffle_seed=42 + idx,
        )
        return ShardUploadJob(
            packed=packed,
            metadata_part_name=f"part_{idx:06d}.parquet",
            metadata_parquet_bytes=build_metadata_parquet_bytes(packed.metadata_rows),
            completed_archives=archives,
        )

    with PipelineStateDB(cfg_ooo.state_db_path) as db_ooo:
        worker_ooo = _AsyncUploadWorker(
            cfg_ooo,
            db_ooo,
            _FailShard0Uploader(),  # type: ignore[arg-type]
            [],
            sync_state=False,
            upload_workers=2,
        )
        worker_ooo.submit(_job_for_ooo(0, []))
        worker_ooo.submit(_job_for_ooo(1, [("base", "danbooru2026", "original/data-0007.tar")]))
        with pytest.raises(RuntimeError, match="shard 0 network failure"):
            worker_ooo.join_and_close()

        # Shard 1 committed, so next indices must be 2 (no collision with 000001 on resume!)
        assert db_ooo.next_shard_index("base", 512) == 2
        assert db_ooo.next_metadata_part_index() == 2
        # Archive attached to Shard 1 must NOT be marked complete because Shard 0 failed!
        assert not db_ooo.is_archive_completed("base", "danbooru2026", "original/data-0007.tar")


def test_danbooru_high_hit_rate_and_global_stats_no_skip_spam(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify Danbooru2026 streams 100% valid posts/bucket (>50% hit_rate) with global tag stats."""
    import fp8_pipeline.sources as sources_mod

    cfg = load_config(ROOT / "config_colab_a100.yaml")
    cfg.env.state_dir = tmp_path / "state_danbooru"
    cfg.env.state_dir.mkdir(parents=True, exist_ok=True)
    cfg.filters.min_file_bytes = 100
    cfg.filters.min_artist_character_freq = 25

    # Build a 10-bucket danbooru_index_base.parquet (buckets 0..9, 40 posts/bucket = 400 rows).
    # `global_star_artist` & `global_star_char` appear 3 times per bucket -> 30 globally (>= 25),
    # even though inside a 2-bucket batch they only appear 6 times (< 25)!
    # `rare_artist` appears once per bucket -> 10 globally (< 25 -> pruned).
    rows: list[dict[str, Any]] = []
    bucket_tars: dict[int, bytes] = {}

    # Pre-encode one small valid 512x512 JPEG (~4 KB)
    img_buf = io.BytesIO()
    Image.new("RGB", (512, 512), color=(120, 180, 210)).save(img_buf, format="JPEG", quality=85)
    jpeg_bytes = img_buf.getvalue()
    assert len(jpeg_bytes) >= cfg.filters.min_file_bytes

    for bucket in range(10):
        tar_bio = io.BytesIO()
        with tarfile.open(fileobj=tar_bio, mode="w") as tf:
            for slot in range(40):
                post_id = (slot + 1) * 1000 + bucket
                assert post_id % 1000 == bucket
                is_blacklisted = slot < 4  # 10% technical trash -> filtered out
                is_simple = 4 <= slot < 12  # 20% simple_bg -> capped at 12%
                year = 2024 if slot % 2 == 0 else 2022
                fav = (slot + 1) * 10
                if is_blacklisted:
                    gen_tags = "1girl sketch monochrome"
                elif is_simple:
                    gen_tags = "1girl solo white_background"
                else:
                    gen_tags = "1girl solo scenic_sky outdoors"

                if not is_blacklisted and slot in (12, 13, 14):
                    art_tags = "global_star_artist"
                    ch_tags = "global_star_char"
                elif not is_blacklisted and slot == 15:
                    art_tags = "rare_artist"
                    ch_tags = "rare_char"
                else:
                    art_tags = ""
                    ch_tags = ""

                rows.append(
                    {
                        "id": post_id,
                        "created_at": f"{year}-06-15T12:00:00Z",
                        "score": fav,
                        "fav_count": fav,
                        "rating": "g" if slot % 3 else "s",
                        "image_width": 512,
                        "image_height": 512,
                        "file_size": len(jpeg_bytes),
                        "file_ext": "jpg",
                        "is_deleted": False,
                        "is_banned": False,
                        "tag_string_general": gen_tags,
                        "tag_string_character": ch_tags,
                        "tag_string_copyright": "original",
                        "tag_string_artist": art_tags,
                        "tag_string_meta": "highres",
                    }
                )
                ti = tarfile.TarInfo(name=f"{post_id}.jpg")
                ti.size = len(jpeg_bytes)
                tf.addfile(ti, io.BytesIO(jpeg_bytes))

            # Add 4 extra unindexed files in the tar (e.g. deleted posts)
            for extra in range(4):
                extra_id = (900 + extra) * 1000 + bucket
                ti = tarfile.TarInfo(name=f"{extra_id}.jpg")
                ti.size = len(jpeg_bytes)
                tf.addfile(ti, io.BytesIO(jpeg_bytes))
        bucket_tars[bucket] = tar_bio.getvalue()

    index_path = cfg.env.state_dir / "danbooru_index_base.parquet"
    pq.write_table(pa.Table.from_pylist(rows), index_path)

    # Verify global stats computation directly and cache persistence
    stats_cache = index_path.with_name(f"{index_path.stem}_global_stats.json")
    gstats = compute_danbooru_global_stats(index_path, cfg.filters, cache_path=stats_cache)
    assert stats_cache.is_file()
    assert "global_star_artist" in gstats.keep_artists
    assert "global_star_char" in gstats.keep_characters
    assert "rare_artist" not in gstats.keep_artists
    assert "rare_char" not in gstats.keep_characters
    assert set(gstats.year_quantiles.keys()) == {2022, 2024}

    def _fake_open_stream(
        repo_id: str,
        filename: str,
        hf_token: str | None,
        http_cfg: Any,
    ) -> io.BytesIO:
        # filename looks like original/data-0003.tar
        b_id = int(Path(filename).stem.split("-")[-1])
        return io.BytesIO(bucket_tars[b_id])

    monkeypatch.setattr(sources_mod, "open_hf_resumable_stream", _fake_open_stream)

    # With old batch_target = ceil(target_count * 2 / 1000) = 2, hit_rate would have been ~2%.
    # With 100% tech-clean + 12% simple_bg per bucket, hit_rate must exceed 50% (~70%+).
    stream_stats: dict[str, Any] = {}
    with caplog.at_level(logging.WARNING, logger="fp8_pipeline.sources"):
        samples = list(
            stream_booru_tar_source(
                repo_id="nyanko-devs/danbooru2026",
                metadata_file="metadata/posts-snapshot.parquet",
                tar_pattern="original/data-{bucket:04d}.tar",
                source_name="danbooru2026",
                pool="base",
                cfg=cfg,
                min_short_side=512,
                max_text_len_512=64,
                max_text_len_1024=128,
                priority_years=(2018, 2026),
                min_percentile=0.0,
                target_count=1000,
                state_db=None,
                seed=42,
                bucket_batch_size=2,
                stats_out=stream_stats,
            )
        )

    assert len(samples) > 250
    assert stream_stats["hit_rate"] > 0.50
    assert not any("consecutive skipped files" in rec.message for rec in caplog.records)

    # Global artist/character >= 25 preserved despite 2-bucket batches; rare tags pruned
    all_caps = [s.formatted_caption_512 for s in samples]
    assert any("global star artist" in c or "global_star_artist" in c for c in all_caps)
    assert any("global star char" in c or "global_star_char" in c for c in all_caps)
    assert not any("rare artist" in c or "rare_artist" in c for c in all_caps)
    assert not any("rare char" in c or "rare_char" in c for c in all_caps)

    # 12% simple_bg cap strictly respected
    simple_cnt = sum("white_background" in s.original_caption for s in samples)
    assert (simple_cnt / len(samples)) <= 0.12 + 1e-6

    # Resume with state_db: already-committed samples from an incomplete bucket must be skipped
    # without consuming remaining_quota (prevents wedge on restart).
    with PipelineStateDB(cfg.state_db_path) as db_res:
        first_20 = samples[:20]
        db_res.commit_uploaded_shard(
            shard_name="base_512px_000000.tar",
            pool="base",
            resolution_tier=512,
            remote_path="gdrive:root/shards_512/base_512px_000000.tar",
            metadata_remote_path="gdrive:root/metadata/part_000000.parquet",
            num_samples=len(first_20),
            size_bytes=1024,
            metadata_size_bytes=128,
            sha256="b" * 64,
            sample_records=[(s.sample_uid, s.orig_id, s.source, s.pool) for s in first_20],
            completed_archives=[],
        )
        resumed = list(
            stream_booru_tar_source(
                repo_id="nyanko-devs/danbooru2026",
                metadata_file="metadata/posts-snapshot.parquet",
                tar_pattern="original/data-{bucket:04d}.tar",
                source_name="danbooru2026",
                pool="base",
                cfg=cfg,
                min_short_side=512,
                max_text_len_512=64,
                max_text_len_1024=128,
                priority_years=(2018, 2026),
                min_percentile=0.0,
                target_count=25,  # 20 committed -> remaining_quota = 5 new samples
                state_db=db_res,
                seed=42,
                bucket_batch_size=2,
            )
        )
    committed_uids = {s.sample_uid for s in first_20}
    assert len(resumed) == 5
    assert all(s.sample_uid not in committed_uids for s in resumed)


def test_vectorized_fp8_quantization_batch_and_masked_equivalence() -> None:
    """Verify batched & masked FP8 quantization match per-sample quantize_fp8_e4m3fn bit-for-bit."""
    torch.manual_seed(123)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        lat = torch.randn(4, 32, 8, 8, device=dev, dtype=torch.float32) * 3.5
        lat[2].zero_()
        batched = quantize_fp8_e4m3fn_batch(lat)
        assert len(batched) == 4
        for i in range(4):
            ref = quantize_fp8_e4m3fn(lat[i])
            assert batched[i].shape == ref.shape
            assert batched[i].scale == pytest.approx(ref.scale, rel=1e-6, abs=1e-12)
            assert batched[i].raw_bytes == ref.raw_bytes

        # Masked sequences: right-padded, left-padded, full, and all-zero mask
        hs = torch.randn(4, 12, 32, device=dev, dtype=torch.bfloat16) * 2.0
        mask = torch.tensor(
            [
                [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],  # right-padded (len 5)
                [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # left-padded (len 9)
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # full (len 12)
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # empty (len 0)
            ],
            device=dev,
            dtype=torch.long,
        )
        payloads, lens = quantize_fp8_e4m3fn_masked_batch(
            hs, mask, attention_mask_cpu=mask.cpu().numpy()
        )
        assert lens == [5, 9, 12, 0]
        extracted = extract_masked_hidden_states(hs, mask)
        for i in range(4):
            ref = quantize_fp8_e4m3fn(extracted[i])
            assert payloads[i].shape == ref.shape
            assert payloads[i].scale == pytest.approx(ref.scale, rel=1e-6, abs=1e-12)
            assert payloads[i].raw_bytes == ref.raw_bytes

        # Zero-length sequence dim (L == 0) must not crash amax()
        empty_seq = torch.empty((2, 0, 16), device=dev, dtype=torch.bfloat16)
        empty_mask = torch.empty((2, 0), device=dev, dtype=torch.long)
        ep, el = quantize_fp8_e4m3fn_masked_batch(empty_seq, empty_mask)
        assert el == [0, 0]
        assert all(p.raw_bytes == b"" and p.shape == (0, 16) for p in ep)


def test_compiled_qwen_runtime_fallback_and_oom_split() -> None:
    """Verify compile_qwen pads to max_length, falls back on runtime error, and splits on OOM."""
    cfg = load_config(ROOT / "config_colab_a100.yaml")
    cfg.runtime.batch_size_512 = 2
    enc = object.__new__(UnifiedFP8Encoder)
    enc.cfg = cfg
    enc.device = "cpu"
    enc.vram_ceiling_gb = 36.0
    enc.save_dino_1024 = False
    enc.vae_channels_last = False
    enc.vae_compiled = False
    enc.dino_compiled = False
    enc.qwen_compiled = True
    enc._timing_batches_logged = 10
    enc._batches_encoded = 10
    enc.last_batch_timing_ms = None
    enc.hidden_idx = -2
    enc.d_txt_expected = 16
    enc._bn_mean = torch.zeros(1, 128, 1, 1)
    enc._bn_std = torch.ones(1, 128, 1, 1)

    def _vae_eager(x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        return torch.zeros((b, 32, h // 8, w // 8), dtype=torch.float32)

    class _DummyVAE:
        def __init__(self) -> None:
            self.encoder: Any = _vae_eager

        def encode(self, x: torch.Tensor) -> Any:
            out = self.encoder(x)
            dist = type("Dist", (), {"mean": out})()
            return type("Out", (), {"latent_dist": dist})()

    seen_paddings: list[Any] = []

    class _DummyTok:
        def __call__(
            self,
            prompts: list[str],
            *,
            max_length: int,
            padding: Any,
            truncation: bool,
            add_special_tokens: bool,
            return_tensors: str,
        ) -> dict[str, torch.Tensor]:
            seen_paddings.append(padding)
            seq_len = max_length if padding == "max_length" else 4
            ids = torch.ones((len(prompts), seq_len), dtype=torch.long)
            mask = torch.zeros((len(prompts), seq_len), dtype=torch.long)
            mask[:, :3] = 1
            return {"input_ids": ids, "attention_mask": mask}

    qwen_compiled_calls = 0
    qwen_eager_calls = 0

    def _lm_compiled_fail(**_kwargs: Any) -> Any:
        nonlocal qwen_compiled_calls
        qwen_compiled_calls += 1
        raise RuntimeError("simulated Inductor error for Qwen")

    def _lm_eager_ok(*, input_ids: torch.Tensor, **_kwargs: Any) -> Any:
        nonlocal qwen_eager_calls
        qwen_eager_calls += 1
        b, seq_len = input_ids.shape
        h = torch.ones((b, seq_len, 16), dtype=torch.bfloat16)
        return type("Out", (), {"hidden_states": (h, h)})()

    enc.vae = _DummyVAE()
    enc._vae_encoder_eager = _vae_eager
    enc._vae_encoder_compiled = None
    enc._dino_fn_eager = None
    enc._dino_fn_compiled = None
    enc.tokenizer = _DummyTok()
    enc.lm = _lm_eager_ok
    enc._lm_eager = _lm_eager_ok
    enc._lm_compiled = _lm_compiled_fail

    rgb = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    items = enc.encode_batch(
        rgb_batch_u8=rgb,
        prompts=["hello world", "anime girl"],
        resolution_tier=512,
        max_text_len=16,
        encode_dino=False,
    )
    assert len(items) == 2
    assert seen_paddings == ["max_length"]
    assert qwen_compiled_calls == 1
    assert qwen_eager_calls == 1
    assert enc.qwen_compiled is False
    assert enc._lm_compiled is None
    assert all(it.caption_len == 3 for it in items)

    # CUDA OOM inside compiled Qwen propagates to encode_batch split & preserves compiled handle
    qwen_oom_calls = 0

    def _lm_compiled_oom(**_kwargs: Any) -> Any:
        nonlocal qwen_oom_calls
        qwen_oom_calls += 1
        raise RuntimeError("CUDA out of memory")

    enc._lm_compiled = _lm_compiled_oom
    enc.qwen_compiled = True
    items_oom = enc.encode_batch(
        rgb_batch_u8=rgb,
        prompts=["hello", "world"],
        resolution_tier=512,
        max_text_len=16,
        encode_dino=False,
    )
    assert len(items_oom) == 2
    assert qwen_oom_calls == 1
    assert enc.qwen_compiled is True
    assert qwen_eager_calls == 3

    # Sticky OOM backoff: OOM at bs=8 steps effective_batch_size down 8 -> 4 and re-engages compile
    cfg_sticky = load_config(ROOT / "config_colab_a100.yaml")
    cfg_sticky.runtime.batch_size_512 = 8
    enc._effective_bs_512 = 8
    enc._effective_bs_1024 = 4
    enc.cfg = cfg_sticky
    compiled_bs_seen: list[int] = []

    def _lm_oom_at_8(*, input_ids: torch.Tensor, **_kwargs: Any) -> Any:
        b, seq_len = input_ids.shape
        compiled_bs_seen.append(b)
        if b > 4:
            raise RuntimeError("CUDA out of memory")
        h = torch.ones((b, seq_len, 16), dtype=torch.bfloat16)
        return type("Out", (), {"hidden_states": (h, h)})()

    enc._lm_compiled = _lm_oom_at_8
    enc.qwen_compiled = True
    rgb8 = np.zeros((8, 64, 64, 3), dtype=np.uint8)
    out8 = enc.encode_batch(
        rgb_batch_u8=rgb8,
        prompts=["p"] * 8,
        resolution_tier=512,
        max_text_len=16,
        encode_dino=False,
    )
    assert len(out8) == 8
    assert enc.effective_batch_size(512) == 4
    assert compiled_bs_seen == [8, 4, 4]


def test_fast_single_chunk_gated_delta_rule_matches_reference() -> None:
    """Verify fast single-chunk GatedDeltaNet matches transformers reference and delegates L>64."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

    ref_fn = getattr(
        qm.torch_chunk_gated_delta_rule, "__wrapped__", qm.torch_chunk_gated_delta_rule
    )
    torch.manual_seed(7)
    q = torch.randn(2, 64, 4, 32, dtype=torch.bfloat16)
    k = torch.randn(2, 64, 4, 32, dtype=torch.bfloat16)
    v = torch.randn(2, 64, 8, 32, dtype=torch.bfloat16)
    g = -torch.rand(2, 64, 8, dtype=torch.bfloat16) * 0.5
    beta = torch.sigmoid(torch.randn(2, 64, 8, dtype=torch.bfloat16))

    ref_out, ref_state = ref_fn(q, k, v, g, beta, chunk_size=64, use_qk_l2norm_in_kernel=True)
    fast_out, fast_state = _fast_single_chunk_gated_delta_rule(
        ref_fn, q, k, v, g, beta, chunk_size=64, use_qk_l2norm_in_kernel=True
    )
    assert ref_state is None and fast_state is None
    assert fast_out.dtype == q.dtype
    assert fast_out.shape == ref_out.shape
    assert float((ref_out.float() - fast_out.float()).abs().max().item()) < 5e-3

    # Multi-chunk (L > chunk_size) must delegate directly to orig_fn
    delegated = False

    def _spy_orig(*_args: Any, **_kwargs: Any) -> tuple[torch.Tensor, None]:
        nonlocal delegated
        delegated = True
        return torch.zeros(1), None

    _fast_single_chunk_gated_delta_rule(
        _spy_orig,
        torch.zeros(1, 80, 2, 8),
        torch.zeros(1, 80, 2, 8),
        torch.zeros(1, 80, 2, 8),
        torch.zeros(1, 80, 2),
        torch.zeros(1, 80, 2),
        chunk_size=64,
    )
    assert delegated is True


def test_batch_assembler_post_worker_and_pretokenized_encoder_path() -> None:
    """Verify background batch assembly, tail flush, pre-tokenization and post-processing."""

    def _raw(uid: str) -> RawStreamSample:
        return RawStreamSample(
            sample_uid=uid,
            orig_id=uid,
            source="src",
            pool="base",
            raw_bytes=b"",
            width=512,
            height=512,
            rating="general",
            year=2026,
            quality_tag="",
            original_caption="cap",
            formatted_caption_512="cap",
        )

    def _item(uid: str, bh: int, bw: int) -> _MicroBucketItem:
        return _MicroBucketItem(
            sample=_raw(uid),
            resolution_tier=512,
            bucket_hw=(bh, bw),
            rgb_u8=np.full((bh, bw, 3), 7, dtype=np.uint8),
            prompt=f"prompt {uid}",
            max_text_len=16,
        )

    class _FakeProducer:
        def __init__(self, batches: list[list[_MicroBucketItem]]) -> None:
            self.queue: queue.Queue[Any] = queue.Queue()
            for b in batches:
                self.queue.put(b)
            self.queue.put(None)

        def check_error(self) -> None:
            return None

    class _CountingTok:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        def __call__(self, prompts: list[str], *, padding: Any, **_kw: Any) -> dict[str, Any]:
            self.calls.append((len(prompts), padding))
            n = len(prompts)
            return {
                "input_ids": torch.ones((n, 4), dtype=torch.long),
                "attention_mask": torch.ones((n, 4), dtype=torch.long),
            }

    tok = _CountingTok()
    # 5 items of one bucket (bs=2 -> 2 full batches + 1 tail) and 1 item of another bucket (tail).
    producer = _FakeProducer([[_item(f"u{i}", 64, 64) for i in range(5)], [_item("v0", 32, 96)]])
    assembler = _BatchAssembler(
        producer=producer,  # type: ignore[arg-type]
        get_target_bs=lambda _res: 2,
        max_buffered_rgb_items=64,
        stop_event=threading.Event(),
        flush_tail_on_shutdown=False,
        use_pinned=False,
        tokenizer_factory=lambda: tok,
        pad_to_max_len=True,
    )
    batches: list[Any] = []
    try:
        while True:
            got = assembler.ready_queue.get(timeout=5.0)
            if got is None:
                break
            batches.append(got)
        assembler.check_error()
    finally:
        assembler.stop_and_join()
    sizes = sorted(len(b.items) for b in batches)
    assert sizes == [1, 1, 2, 2]
    assert all(b.rgb_arr.shape[0] == len(b.items) for b in batches)
    assert all(int(b.rgb_arr.min()) == 7 for b in batches)
    assert all(b.pretokenized is not None for b in batches)
    assert all(it.rgb_u8 is None for b in batches for it in b.items)
    # Full batches pad to max_length, tails pad dynamically (keeps compiled static shape intact).
    pads = {(n, p) for n, p in tok.calls}
    assert (2, "max_length") in pads and (1, True) in pads

    # Post-process worker builds EncodedSample objects off the caller thread and counts them.
    acc = _ShardAccumulator(pool="base", resolution_tier=512, start_shard_idx=0)
    rolled: list[int] = []
    post = _PostProcessWorker(
        accs={512: acc},
        maybe_roll_fn=lambda _a, _n: None,
        enqueue_shard_fn=lambda a: rolled.append(len(a.samples)),
        queue_size=2,
    )
    enc_items = [
        EncodedBatchItem(
            latent=quantize_fp8_e4m3fn(torch.zeros(32, 8, 8)),
            dino_pca=quantize_fp8_e4m3fn(torch.zeros(4, 4, 64)),
            text_emb=quantize_fp8_e4m3fn(torch.zeros(3, 1024)),
            caption_len=3,
        )
        for _ in range(3)
    ]
    post.submit(512, [_item(f"p{i}", 64, 64) for i in range(3)], enc_items)
    post.join_and_close(flush_tail=True)
    assert post.total_enc_512 == 3 and post.total_enc_1024 == 0
    assert rolled == [3]

    # Pre-tokenized inputs must bypass the encoder's own tokenizer entirely.
    cfg = load_config(ROOT / "config_colab_a100.yaml")
    enc = object.__new__(UnifiedFP8Encoder)
    enc.cfg = cfg
    enc.device = "cpu"
    enc.vram_ceiling_gb = 36.0
    enc.save_dino_1024 = False
    enc.vae_channels_last = False
    enc.vae_compiled = False
    enc.dino_compiled = False
    enc.qwen_compiled = False
    enc._timing_batches_logged = 10
    enc._batches_encoded = 10
    enc.last_batch_timing_ms = None
    enc.hidden_idx = -2
    enc.d_txt_expected = 16
    enc._bn_mean = torch.zeros(1, 128, 1, 1)
    enc._bn_std = torch.ones(1, 128, 1, 1)
    enc._dino_fn_eager = None
    enc._dino_fn_compiled = None
    enc._lm_compiled = None

    def _vae_eager(x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        return torch.zeros((b, 32, h // 8, w // 8), dtype=torch.float32)

    class _DummyVAE:
        def __init__(self) -> None:
            self.encoder: Any = _vae_eager

        def encode(self, x: torch.Tensor) -> Any:
            dist = type("Dist", (), {"mean": self.encoder(x)})()
            return type("Out", (), {"latent_dist": dist})()

    def _tok_must_not_run(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("encoder tokenizer must not be used for pretokenized batches")

    def _lm(*, input_ids: torch.Tensor, **_k: Any) -> Any:
        b, s = input_ids.shape
        h = torch.ones((b, s, 16), dtype=torch.bfloat16)
        return type("Out", (), {"hidden_states": (h, h)})()

    enc.vae = _DummyVAE()
    enc._vae_encoder_eager = _vae_eager
    enc._vae_encoder_compiled = None
    enc.tokenizer = _tok_must_not_run
    enc.lm = _lm
    enc._lm_eager = _lm
    pre = tok(["a", "b"], padding=True)
    out = enc.encode_batch(
        rgb_batch_u8=np.zeros((2, 64, 64, 3), dtype=np.uint8),
        prompts=["a", "b"],
        resolution_tier=512,
        max_text_len=16,
        encode_dino=False,
        pretokenized=pre,
    )
    assert len(out) == 2 and all(o.caption_len == 4 for o in out)


def test_defer_decode_jpeg_draft_header_rejects_and_lazy_background_pack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify JPEG draft/header rejects in _PrefetchProducer, parallel Danbooru & lazy packing."""
    import fp8_pipeline.orchestrator as orchestrator_mod
    import fp8_pipeline.sources as sources_mod

    # 1. Large 2048x1536 JPEG (exercises draft + single-pass box resize), tiny image, extreme AR,
    #    and animated GIF (rejected before pixel decode).
    big_jpg = io.BytesIO()
    Image.new("RGB", (2048, 1536), (120, 80, 40)).save(big_jpg, format="JPEG", quality=85)
    tiny_png = io.BytesIO()
    Image.new("RGB", (256, 256), (10, 20, 30)).save(tiny_png, format="PNG")
    wide_png = io.BytesIO()
    Image.new("RGB", (2000, 512), (10, 20, 30)).save(wide_png, format="PNG")
    anim_gif = io.BytesIO()
    Image.new("RGB", (512, 512), (1, 2, 3)).save(
        anim_gif,
        format="GIF",
        save_all=True,
        append_images=[Image.new("RGB", (512, 512), (4, 5, 6))],
    )

    def _raw(uid: str, raw_b: bytes) -> RawStreamSample:
        return RawStreamSample(
            sample_uid=uid,
            orig_id=uid,
            source="test_src",
            pool="base",
            raw_bytes=raw_b,
            width=0,
            height=0,
            rating="general",
            year=2026,
            quality_tag="",
            original_caption="cap",
            formatted_caption_512="cap",
        )

    class _EmptyStateDB:
        def is_sample_complete(self, _uid: str, require_1024: bool = False) -> bool:
            return False

    producer = _PrefetchProducer(
        stream=iter(
            [
                _raw("base:ok:big_jpg", big_jpg.getvalue()),
                _raw("base:bad:tiny", tiny_png.getvalue()),
                _raw("base:bad:wide", wide_png.getvalue()),
                _raw("base:bad:anim", anim_gif.getvalue()),
            ]
        ),
        state_db=_EmptyStateDB(),  # type: ignore[arg-type]
        resolutions=[512],
        require_1024=False,
        max_l512=64,
        max_l1024=64,
        portrait_y_offset=0.28,
        max_samples=None,
        stop_event=threading.Event(),
        queue_size=8,
        pool_name="base",
        decode_workers=2,
        max_aspect_ratio=2.5,
    )
    decoded: list[Any] = []
    try:
        while True:
            producer.check_error()
            got = producer.queue.get(timeout=5.0)
            if got is None:
                producer.check_error()
                break
            decoded.extend(got)
    finally:
        producer.stop_and_join()

    assert [it.sample.sample_uid for it in decoded] == ["base:ok:big_jpg"]
    assert decoded[0].bucket_hw == (448, 608)
    assert decoded[0].rgb_u8.shape == (448, 608, 3)
    assert (decoded[0].sample.width, decoded[0].sample.height) == (2048, 1536)

    # 1b. Golden dual-res [512, 1024] must enforce min_short_side=1024 (reject 832x1248).
    sub_1024_png = io.BytesIO()
    Image.new("RGB", (832, 1248), (50, 60, 70)).save(sub_1024_png, format="PNG")
    ok_1024_png = io.BytesIO()
    Image.new("RGB", (1024, 1248), (50, 60, 70)).save(ok_1024_png, format="PNG")
    prod_g = _PrefetchProducer(
        stream=iter(
            [
                _raw("golden:bad:832x1248", sub_1024_png.getvalue()),
                _raw("golden:ok:1024x1248", ok_1024_png.getvalue()),
            ]
        ),
        state_db=_EmptyStateDB(),  # type: ignore[arg-type]
        resolutions=[512, 1024],
        require_1024=True,
        max_l512=64,
        max_l1024=128,
        portrait_y_offset=0.28,
        max_samples=None,
        stop_event=threading.Event(),
        queue_size=8,
        pool_name="golden",
        decode_workers=2,
        max_aspect_ratio=2.5,
    )
    decoded_g: list[Any] = []
    try:
        while True:
            prod_g.check_error()
            got = prod_g.queue.get(timeout=5.0)
            if got is None:
                prod_g.check_error()
                break
            decoded_g.extend(got)
    finally:
        prod_g.stop_and_join()
    assert {it.sample.sample_uid for it in decoded_g} == {"golden:ok:1024x1248"}
    assert {it.resolution_tier for it in decoded_g} == {512, 1024}

    # 2. Verify lazy background packing inside _AsyncUploadWorker runs off the main thread
    #    and GDriveAPIUploader honors gdrive_chunk_mb + zero-copy BytesIO uploads.
    cfg = load_config(ROOT / "config_colab_a100.yaml")
    cfg.env.state_dir = tmp_path / "lazy_pack_state"
    cfg.runtime.upload_workers = 2
    uploader = GDriveAPIUploader(cfg, local_only=True)
    assert uploader.chunk_size == 256 * 1024 * 1024

    pack_threads: list[int] = []
    orig_pack = orchestrator_mod.pack_samples_to_bytesio

    def _spy_pack(*args: Any, **kwargs: Any) -> Any:
        pack_threads.append(threading.get_ident())
        return orig_pack(*args, **kwargs)

    monkeypatch.setattr(orchestrator_mod, "pack_samples_to_bytesio", _spy_pack)
    main_tid = threading.get_ident()
    reports: list[Any] = []
    with PipelineStateDB(cfg.state_db_path) as db:
        worker = _AsyncUploadWorker(cfg, db, uploader, reports, sync_state=False, upload_workers=2)
        sample = EncodedSample(
            sample_uid="base:lazy:0",
            sample_key="lz0000_512",
            orig_id="0",
            source="synthetic",
            pool="base",
            resolution_tier=512,
            bucket_hw=(512, 512),
            rating="general",
            year=2026,
            quality_tag="masterpiece",
            original_caption="cap",
            formatted_caption="cap",
            caption_len=1,
            latent=quantize_fp8_e4m3fn(torch.zeros(32, 4, 4)),
            dino_pca=quantize_fp8_e4m3fn(torch.zeros(2, 2, 64)),
            text_emb=quantize_fp8_e4m3fn(torch.zeros(1, 1024)),
        )
        worker.submit(
            ShardUploadJob(
                packed=None,
                metadata_part_name="part_000000.parquet",
                metadata_parquet_bytes=b"",
                raw_samples=[sample],
                shard_name="base_512px_000000.tar",
                pool="base",
                resolution_tier=512,
                shuffle_seed=42,
            )
        )
        worker.join_and_close()

    assert len(reports) == 1
    assert len(pack_threads) == 1
    assert pack_threads[0] != main_tid

    # 3. Verify parallel Danbooru archive_workers=2 with defer_decode=True + on_archive_finished
    state_dir = tmp_path / "par_booru"
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg_b = load_config(ROOT / "config_colab_a100.yaml")
    cfg_b.env.state_dir = state_dir
    cfg_b.filters.min_file_bytes = 128

    raw_png_buf = io.BytesIO()
    Image.fromarray(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)).save(
        raw_png_buf, format="PNG"
    )
    raw_png_b = raw_png_buf.getvalue()

    rows_id, rows_date, rows_score, rows_fav, rows_rat = [], [], [], [], []
    rows_w, rows_h, rows_sz, rows_ext = [], [], [], []
    rows_tg, rows_tc, rows_tr, rows_ta, rows_tm = [], [], [], [], []
    bucket_tars: dict[int, bytes] = {}
    for b_id in (0, 1):
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w") as tf:
            for k in range(5):
                pid = (k + 1) * 1000 + b_id
                rows_id.append(pid)
                rows_date.append("2024-05-01T00:00:00Z")
                rows_score.append(100)
                rows_fav.append(50)
                rows_rat.append("g")
                rows_w.append(512)
                rows_h.append(512)
                rows_sz.append(len(raw_png_b))
                rows_ext.append("png")
                rows_tg.append("1girl solo")
                rows_tc.append("")
                rows_tr.append("")
                rows_ta.append("")
                rows_tm.append("")
                ti = tarfile.TarInfo(name=f"{pid}.png")
                ti.size = len(raw_png_b)
                tf.addfile(ti, io.BytesIO(raw_png_b))
        bucket_tars[b_id] = tar_buf.getvalue()

    pq_table = pa.table(
        {
            "id": pa.array(rows_id, type=pa.int64()),
            "created_at": pa.array(rows_date, type=pa.string()),
            "score": pa.array(rows_score, type=pa.int64()),
            "fav_count": pa.array(rows_fav, type=pa.int64()),
            "rating": pa.array(rows_rat, type=pa.string()),
            "image_width": pa.array(rows_w, type=pa.int64()),
            "image_height": pa.array(rows_h, type=pa.int64()),
            "file_size": pa.array(rows_sz, type=pa.int64()),
            "file_ext": pa.array(rows_ext, type=pa.string()),
            "tag_string_general": pa.array(rows_tg, type=pa.string()),
            "tag_string_character": pa.array(rows_tc, type=pa.string()),
            "tag_string_copyright": pa.array(rows_tr, type=pa.string()),
            "tag_string_artist": pa.array(rows_ta, type=pa.string()),
            "tag_string_meta": pa.array(rows_tm, type=pa.string()),
        }
    )
    pq.write_table(pq_table, state_dir / "danbooru_index_base.parquet")

    active_streams = 0
    max_active_streams = 0
    stream_lock = threading.Lock()

    class _SlowTarStream(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            time.sleep(0.005)
            return super().read(size)

        def close(self) -> None:
            nonlocal active_streams
            if not self.closed:
                with stream_lock:
                    active_streams -= 1
            super().close()

    def _fake_par_open(
        repo_id: str, filename: str, hf_token: str | None, http_cfg: Any
    ) -> _SlowTarStream:
        nonlocal active_streams, max_active_streams
        b_id = int(Path(filename).stem.split("-")[-1])
        with stream_lock:
            active_streams += 1
            max_active_streams = max(max_active_streams, active_streams)
        return _SlowTarStream(bucket_tars[b_id])

    monkeypatch.setattr(sources_mod, "open_hf_resumable_stream", _fake_par_open)
    finished_archives: list[tuple[str, str, str]] = []
    par_stats: dict[str, Any] = {}
    par_samples = list(
        stream_booru_tar_source(
            repo_id="nyanko-devs/danbooru2026",
            metadata_file="metadata/posts-snapshot.parquet",
            tar_pattern="original/data-{bucket:04d}.tar",
            source_name="danbooru2026",
            pool="base",
            cfg=cfg_b,
            min_short_side=512,
            max_text_len_512=64,
            max_text_len_1024=128,
            priority_years=(2018, 2026),
            min_percentile=0.0,
            target_count=100,
            seed=42,
            target_buckets=[0, 1],
            bucket_batch_size=2,
            stats_out=par_stats,
            defer_decode=True,
            archive_workers=2,
            on_archive_finished=lambda p, s, a: finished_archives.append((p, s, a)),
        )
    )
    assert len(par_samples) == 10
    assert max_active_streams == 2
    assert len(finished_archives) == 2
    assert par_stats["archives_opened"] == 2
    assert par_stats["yielded_members"] == 10

    # Early quota stop under archive_workers=2 must NOT prematurely mark archives finished
    finished_early: list[tuple[str, str, str]] = []
    early_samples = list(
        stream_booru_tar_source(
            repo_id="nyanko-devs/danbooru2026",
            metadata_file="metadata/posts-snapshot.parquet",
            tar_pattern="original/data-{bucket:04d}.tar",
            source_name="danbooru2026",
            pool="base",
            cfg=cfg_b,
            min_short_side=512,
            max_text_len_512=64,
            max_text_len_1024=128,
            priority_years=(2018, 2026),
            min_percentile=0.0,
            target_count=2,
            seed=42,
            target_buckets=[0, 1],
            bucket_batch_size=2,
            defer_decode=True,
            archive_workers=2,
            on_archive_finished=lambda p, s, a: finished_early.append((p, s, a)),
        )
    )
    assert len(early_samples) == 2
    assert finished_early == []


class _SpawnTestEncoder:
    """Minimal picklable-factory encoder executed inside a real `spawn` GPU worker process."""

    def __init__(self, cfg: Any, device: str) -> None:
        self.cfg = cfg
        self.device = device
        self._eff_512 = int(cfg.runtime.batch_size_512)
        self._eff_1024 = int(cfg.runtime.batch_size_1024)
        self._peak_gb = 1.25

    def effective_batch_size(self, resolution_tier: int) -> int:
        return self._eff_1024 if resolution_tier >= 1024 else self._eff_512

    def peak_vram_gb(self) -> float:
        return self._peak_gb

    def close(self) -> float:
        return self._peak_gb

    def encode_batch(
        self,
        rgb_batch_u8: np.ndarray,
        prompts: list[str],
        resolution_tier: int,
        max_text_len: int,
        encode_dino: bool | None = None,
        return_debug: bool = False,
    ) -> list[EncodedBatchItem]:
        if any(p == "__BOOM__" for p in prompts):
            raise ValueError("simulated worker failure")
        b, h, w, _ = rgb_batch_u8.shape
        if encode_dino is None:
            encode_dino = resolution_tier == 512
        self._peak_gb = max(self._peak_gb, 2.5)
        items: list[EncodedBatchItem] = []
        for i in range(b):
            fill_val = float(rgb_batch_u8[i, 0, 0, 0])
            lat_t = torch.full((32, h // 8, w // 8), fill_val / 100.0, dtype=torch.float32)
            dino_t = torch.full((h // 16, w // 16, 64), fill_val / 200.0, dtype=torch.float32)
            l_real = max(1, min(max_text_len, len(prompts[i].split())))
            txt_t = torch.full((l_real, 1024), fill_val / 50.0, dtype=torch.float32)
            items.append(
                EncodedBatchItem(
                    latent=quantize_fp8_e4m3fn(lat_t),
                    dino_pca=quantize_fp8_e4m3fn(dino_t) if encode_dino else None,
                    text_emb=quantize_fp8_e4m3fn(txt_t),
                    caption_len=l_real,
                    debug_latent_f32=lat_t if return_debug else None,
                    debug_dino_f32=(dino_t if encode_dino else None) if return_debug else None,
                    debug_text_f32=txt_t if return_debug else None,
                )
            )
        return items


def _make_spawn_test_encoder(cfg: Any, device: str) -> _SpawnTestEncoder:
    return _SpawnTestEncoder(cfg, device)


def test_process_isolated_gpu_encoder_shm_double_buffer_and_pipeline(tmp_path: Path) -> None:
    """Verify real spawn worker, SharedMemory double buffering, error propagation & cleanup."""
    from multiprocessing import shared_memory

    cfg = load_config(ROOT / "config_colab_a100.yaml")
    cfg.env.state_dir = tmp_path / "iso_state"
    cfg.runtime.batch_size_512 = 4
    cfg.runtime.batch_size_1024 = 2
    cfg.runtime.max_buffered_rgb_items = 32
    cfg.runtime.prefetch_queue_size = 32
    cfg.runtime.decode_workers = 2
    cfg.runtime.upload_workers = 1
    cfg.runtime.shard_target_mb = 1
    cfg.runtime.shard_max_mb = 4
    cfg.state_sync.enabled = False

    pca = FrozenDinoPCA(
        mean=torch.zeros(384, dtype=torch.float32),
        components=torch.eye(64, 384, dtype=torch.float32),
        explained_variance_ratio=torch.full((64,), 1.0 / 64.0, dtype=torch.float32),
        d_in=384,
        d_out=64,
        n_images=10,
        n_patches=640,
        model_id="test_dino",
    )
    pca.save(cfg.pca_path)

    enc = ProcessIsolatedFP8Encoder(
        manifest=None,
        cfg=cfg,
        device="cpu",
        num_slots=2,
        worker_encoder_factory="test_fp8_pipeline:_make_spawn_test_encoder",
        extra_sys_paths=[str(Path(__file__).resolve().parent)],
    )
    assert enc._proc is not None and enc._proc.pid != os.getpid()
    shm_in_name = enc._shm_in.name if enc._shm_in is not None else ""
    shm_out_name = enc._shm_out.name if enc._shm_out is not None else ""
    try:
        # 1. Double-buffered submit_batch x2 -> collect_batch x2 (both slots in flight)
        rgb0 = np.full((2, 64, 64, 3), 20, dtype=np.uint8)
        rgb1 = np.full((2, 64, 64, 3), 80, dtype=np.uint8)
        h0 = enc.submit_batch(rgb0, ["a b", "c d e"], resolution_tier=512, max_text_len=16)
        h1 = enc.submit_batch(
            rgb1, ["x y", "z"], resolution_tier=1024, max_text_len=32, encode_dino=False
        )
        assert h0.slot_idx != h1.slot_idx
        out0 = enc.collect_batch(h0)
        out1 = enc.collect_batch(h1)

        assert len(out0) == 2 and all(it.dino_pca is not None for it in out0)
        assert [it.caption_len for it in out0] == [2, 3]
        rec0 = dequantize_fp8_e4m3fn(
            out0[0].latent.raw_bytes, out0[0].latent.shape, out0[0].latent.scale
        )
        assert float(rec0.mean().item()) == pytest.approx(0.20, abs=0.02)

        assert len(out1) == 2 and all(it.dino_pca is None for it in out1)
        assert [it.caption_len for it in out1] == [2, 1]
        rec1 = dequantize_fp8_e4m3fn(
            out1[0].latent.raw_bytes, out1[0].latent.shape, out1[0].latent.scale
        )
        assert float(rec1.mean().item()) == pytest.approx(0.80, abs=0.02)
        assert enc.peak_vram_gb() >= 2.5

        # 2. Worker exception propagates cleanly and releases slot
        with pytest.raises(RuntimeError, match="simulated worker failure"):
            enc.encode_batch(rgb0, ["ok", "__BOOM__"], resolution_tier=512, max_text_len=16)

        # 3. End-to-end orchestrator run via pipelined submit_batch/collect_batch path
        summary = run_streaming_pipeline(
            cfg=cfg,
            pool="base",
            synthetic_samples=10,
            device="cpu",
            local_only=True,
            encoder_override=enc,
        )
        assert summary.samples_encoded_512 == 10
        assert len(summary.uploaded_shards) >= 1
    finally:
        final_peak = enc.close()
        assert final_peak >= 2.5

    # Verify both SharedMemory segments were cleanly unlinked
    for name in (shm_in_name, shm_out_name):
        with pytest.raises(FileNotFoundError):
            shm_check = shared_memory.SharedMemory(name=name)
            shm_check.close()


def test_gdrive_rate_limit_403_no_status_probe_and_state_db_cache(tmp_path: Path) -> None:
    """Verify 403 rateLimitExceeded skips status probe, StateDB cache, and bicubic resize."""
    # 1. GDrive 403 rateLimitExceeded recovers across 4 hits without wasting quota on status probes
    cfg = load_config(ROOT / "config_colab_a100.yaml")
    cfg.rclone.retries = 2
    cfg.rclone.rcat_backoff_base_sec = 0.01
    srv = _FakeDriveServer()
    sleeps: list[float] = []
    injected_403 = 0
    status_probes = 0

    def _rate_limit_hook(method: str, url: str, kwargs: dict[str, Any], _s: Any) -> Any:
        nonlocal injected_403, status_probes
        if method == "PUT" and "/upload/session/" in url:
            cr = kwargs.get("headers", {}).get("Content-Range", "")
            if cr.startswith("bytes */"):
                status_probes += 1
                return None
            if injected_403 < 4:
                injected_403 += 1
                return _FakeResponse(
                    403,
                    text='{"error":{"code":403,"errors":[{"reason":"rateLimitExceeded"}]}}',
                )
        return None

    srv.hook = _rate_limit_hook
    up = GDriveAPIUploader(
        cfg,
        session_factory=lambda: srv,
        sleep_fn=sleeps.append,
        chunk_size=256 * 1024,
    )
    payload = os.urandom(300_000)
    remote = up.remote_shard_path("base_512px_000099.tar", 512)
    assert up.upload_bytes(io.BytesIO(payload), remote) == len(payload)
    assert injected_403 == 4
    assert status_probes == 0
    assert len(sleeps) == 4
    assert up.cat_bytes(remote) == payload

    # 2. StateDB in-memory completion cache stays exact across 512 -> 1024 upgrades and reopen
    db_path = tmp_path / "cache_state.db"
    with PipelineStateDB(db_path) as db:
        db.commit_uploaded_shard(
            shard_name="golden_512px_000000.tar",
            pool="golden",
            resolution_tier=512,
            remote_path="r/512.tar",
            metadata_remote_path="r/m0.parquet",
            num_samples=2,
            size_bytes=100,
            metadata_size_bytes=20,
            sha256="a" * 64,
            sample_records=[
                ("golden:src:1", "1", "src", "golden"),
                ("golden:src:2", "2", "src", "golden"),
            ],
        )
        assert db.is_sample_complete("golden:src:1", require_1024=False) is True
        assert db.is_sample_complete("golden:src:1", require_1024=True) is False
        assert db.get_source_counts("golden") == {}

        db.commit_uploaded_shard(
            shard_name="golden_1024px_000000.tar",
            pool="golden",
            resolution_tier=1024,
            remote_path="r/1024.tar",
            metadata_remote_path="r/m1.parquet",
            num_samples=2,
            size_bytes=200,
            metadata_size_bytes=20,
            sha256="b" * 64,
            sample_records=[
                ("golden:src:1", "1", "src", "golden"),
                ("golden:src:2", "2", "src", "golden"),
            ],
        )
        assert db.is_sample_complete("golden:src:1", require_1024=True) is True
        assert db.get_source_counts("golden") == {"src": 2}

    with PipelineStateDB(db_path) as db_reopened:
        assert db_reopened.is_sample_complete("golden:src:2", require_1024=True) is True
        assert db_reopened.is_sample_complete("golden:src:missing") is False

    # 3. smart_crop_resize bicubic mode produces valid contiguous uint8 output
    im = Image.new("RGB", (1024, 768), (10, 20, 30))
    arr_bi = smart_crop_resize(im, 448, 608, resample="bicubic")
    assert arr_bi.shape == (448, 608, 3) and arr_bi.dtype == np.uint8


def test_opencv_fast_decode_path_and_transparent_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _PrefetchProducer uses cv2 for opaque images and falls back to PIL on alpha."""
    import fp8_pipeline.orchestrator as orchestrator_mod

    cv_calls: list[int] = []

    class _FakeCV2:
        IMREAD_COLOR = 1
        IMREAD_REDUCED_COLOR_2 = 17
        IMREAD_UNCHANGED = -1
        INTER_AREA = 3
        COLOR_BGR2RGB = 4

        @staticmethod
        def imdecode(buf: np.ndarray, flags: int) -> np.ndarray:
            cv_calls.append(flags)
            with Image.open(io.BytesIO(buf.tobytes())) as im:
                im.load()
                if flags == _FakeCV2.IMREAD_UNCHANGED and im.mode == "RGBA":
                    rgba = np.asarray(im, dtype=np.uint8)
                    return rgba[:, :, [2, 1, 0, 3]].copy()
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                if flags == _FakeCV2.IMREAD_REDUCED_COLOR_2:
                    rgb = rgb[::2, ::2]
                return rgb[:, :, ::-1].copy()

        @staticmethod
        def resize(img: np.ndarray, dsize: tuple[int, int], interpolation: int) -> np.ndarray:
            assert interpolation == _FakeCV2.INTER_AREA
            w, h = dsize
            pil_im = Image.fromarray(img).resize((w, h), Image.Resampling.BILINEAR)
            return np.asarray(pil_im, dtype=np.uint8)

        @staticmethod
        def cvtColor(img: np.ndarray, code: int) -> np.ndarray:
            assert code == _FakeCV2.COLOR_BGR2RGB
            return img[:, :, ::-1].copy()

    monkeypatch.setattr(orchestrator_mod, "_CV2", _FakeCV2)

    # 1. Large 1600x1200 JPEG (RGB (10, 40, 200)) -> exercises IMREAD_REDUCED_COLOR_2 + BGR2RGB
    big_jpg = io.BytesIO()
    Image.new("RGB", (1600, 1200), (10, 40, 200)).save(big_jpg, format="JPEG", quality=95)
    # 2. Opaque RGBA PNG (alpha=255) -> exercises IMREAD_UNCHANGED fast path
    opaque_rgba = io.BytesIO()
    Image.new("RGBA", (640, 640), (30, 120, 60, 255)).save(opaque_rgba, format="PNG")
    # 3. Transparent RGBA PNG (alpha=0) -> must fall back to PIL white composite (255, 255, 255)
    trans_rgba = io.BytesIO()
    Image.new("RGBA", (512, 512), (0, 0, 0, 0)).save(trans_rgba, format="PNG")

    def _raw(uid: str, b: bytes) -> RawStreamSample:
        return RawStreamSample(
            sample_uid=uid,
            orig_id=uid,
            source="src",
            pool="base",
            raw_bytes=b,
            width=0,
            height=0,
            rating="general",
            year=2026,
            quality_tag="",
            original_caption="cap",
            formatted_caption_512="cap",
        )

    class _EmptyDB:
        def is_sample_complete(self, _uid: str, require_1024: bool = False) -> bool:
            return False

    prod = _PrefetchProducer(
        stream=iter(
            [
                _raw("base:cv:jpg", big_jpg.getvalue()),
                _raw("base:cv:opaque_rgba", opaque_rgba.getvalue()),
                _raw("base:cv:trans_rgba", trans_rgba.getvalue()),
            ]
        ),
        state_db=_EmptyDB(),  # type: ignore[arg-type]
        resolutions=[512],
        require_1024=False,
        max_l512=64,
        max_l1024=64,
        portrait_y_offset=0.28,
        max_samples=None,
        stop_event=threading.Event(),
        queue_size=8,
        pool_name="base",
        decode_workers=2,
    )
    by_uid: dict[str, Any] = {}
    try:
        while True:
            prod.check_error()
            got = prod.queue.get(timeout=5.0)
            if got is None:
                prod.check_error()
                break
            for it in got:
                by_uid[it.sample.sample_uid] = it
    finally:
        prod.stop_and_join()

    assert set(by_uid.keys()) == {"base:cv:jpg", "base:cv:opaque_rgba", "base:cv:trans_rgba"}
    assert _FakeCV2.IMREAD_REDUCED_COLOR_2 in cv_calls
    assert _FakeCV2.IMREAD_UNCHANGED in cv_calls
    # Verify RGB channel order preserved after BGR->RGB conversion
    jpg_px = by_uid["base:cv:jpg"].rgb_u8.mean(axis=(0, 1))
    assert jpg_px[0] < 25 and jpg_px[2] > 180
    # Verify transparent RGBA fell back to white composite
    assert int(by_uid["base:cv:trans_rgba"].rgb_u8.min()) == 255


def test_state_db_gzip_push_and_legacy_uncompressed_migration(tmp_path: Path) -> None:
    """Verify pull_remote_state migrates legacy uncompressed state.db(.bak) then pushes .gz."""
    # Seed a valid legacy uncompressed state.db snapshot
    legacy_dir = tmp_path / "legacy_src"
    legacy_db_path = legacy_dir / "state.db"
    with PipelineStateDB(legacy_db_path) as db:
        db.commit_uploaded_shard(
            shard_name="base_512px_000000.tar",
            pool="base",
            resolution_tier=512,
            remote_path="gdrive:udit_fp8_dataset/shards_512/base_512px_000000.tar",
            metadata_remote_path="gdrive:udit_fp8_dataset/metadata/part_000000.parquet",
            num_samples=5,
            size_bytes=5000,
            metadata_size_bytes=200,
            sha256="c" * 64,
            sample_records=[("base:danbooru2026:101", "101", "danbooru2026", "base")],
        )
        legacy_snap = legacy_dir / "snap.db"
        db.create_snapshot(legacy_snap)
    legacy_bytes = legacy_snap.read_bytes()

    # 1. GDriveAPIUploader migrates from legacy uncompressed state/state.db -> pushes state.db.gz
    srv = _FakeDriveServer()
    root_dir = srv.add_item("udit_fp8_dataset", "root", is_folder=True)
    state_dir = srv.add_item("state", root_dir, is_folder=True)
    srv.add_item("state.db", state_dir, data=legacy_bytes, item_id="legacy_1")

    cfg_g = load_config(ROOT / "config_colab_a100_10m.yaml")
    cfg_g.env.state_dir = tmp_path / "migrated_gdrive"
    cfg_g.rclone.retries = 2
    cfg_g.rclone.rcat_backoff_base_sec = 0.01
    up_g = GDriveAPIUploader(cfg_g, session_factory=lambda: srv, sleep_fn=lambda _: None)

    pulled = up_g.pull_remote_state(force=True)
    assert pulled["state_db_source"] == "state.db"
    assert cfg_g.state_db_path.is_file()

    with PipelineStateDB(cfg_g.state_db_path) as db_m:
        assert db_m.is_sample_complete("base:danbooru2026:101")
        assert db_m.next_shard_index("base", 512) == 1
        assert up_g.push_remote_state(db_m) is True

    assert not cfg_g.state_snapshot_path.exists()
    assert not cfg_g.state_snapshot_gz_path.exists()
    assert any(it["name"] == "state.db.gz" for it in srv.items.values())

    # 2. RcloneRcatUploader migrates from legacy uncompressed state/state.db.bak
    remote_fs: dict[str, bytes] = {
        "gdrive:udit_fp8_dataset/state/state.db.bak": legacy_bytes,
    }

    def mock_rclone(cmd_arg: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[Any]:
        op = cmd_arg[1]
        if op == "lsjson":
            target = cmd_arg[-1]
            if target in remote_fs:
                out = json.dumps([{"Name": Path(target).name, "Size": len(remote_fs[target])}])
                return subprocess.CompletedProcess(cmd_arg, 0, out, "")
            return subprocess.CompletedProcess(cmd_arg, 0, "[]", "")
        if op == "copyto":
            src, dst = cmd_arg[2], cmd_arg[3]
            if src in remote_fs:
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(remote_fs[src])
            else:
                remote_fs[dst] = Path(src).read_bytes()
            return subprocess.CompletedProcess(cmd_arg, 0, "", "")
        if op == "moveto":
            src, dst = cmd_arg[2], cmd_arg[3]
            remote_fs[dst] = remote_fs.pop(src)
            return subprocess.CompletedProcess(cmd_arg, 0, "", "")
        raise AssertionError(cmd_arg)

    cfg_r = load_config(ROOT / "config_colab_a100_10m.yaml")
    cfg_r.env.state_dir = tmp_path / "migrated_rclone"
    cfg_r.rclone.retries = 2
    cfg_r.rclone.rcat_backoff_base_sec = 0.01
    up_r = RcloneRcatUploader(cfg_r, runner=mock_rclone, sleep_fn=lambda _: None)

    pulled_r = up_r.pull_remote_state(force=True)
    assert pulled_r["state_db_source"] == "state.db.bak"
    with PipelineStateDB(cfg_r.state_db_path) as db_r:
        assert db_r.is_sample_complete("base:danbooru2026:101")
        assert up_r.push_remote_state(db_r) is True
    assert "gdrive:udit_fp8_dataset/state/state.db.gz" in remote_fs


def test_config_10m_weights_monet_caption_and_2m_to_10m_resume(tmp_path: Path) -> None:
    """Validate config_colab_a100_10m.yaml mix, monet JSON captions, and 2M->10M quota math."""
    from fp8_pipeline.sources import (
        _effective_stream_weights,
        _extract_caption_from_parts,
        compute_pool_source_quotas,
    )

    cfg = load_config(ROOT / "config_colab_a100_10m.yaml")
    assert cfg.state_sync.enabled is True
    assert cfg.state_sync.push_every_n_shards == 50
    assert cfg.state_sync.push_every_sec == 1200.0
    assert cfg.state_sync.compress_snapshot is True
    assert cfg.state_sync.gzip_level == 6
    assert int(cfg.raw["dataset_mix"]["base_pool"]["total_samples"]) == 10_000_000

    raw_weights = cfg.raw["dataset_mix"]["base_pool"]["weights"]
    assert sum(float(v) for v in raw_weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert "yandere2026" in raw_weights
    assert "curated_danbooru_2026" in raw_weights

    # jasperai/monet JSON schema parsing
    monet_json = json.dumps(
        {
            "caption_gemini-2.5-flash-lite": "A serene mountain sunrise over pine valleys.",
            "caption_original": "Mountain sunrise.",
        }
    ).encode("utf-8")
    assert (
        _extract_caption_from_parts({".json": monet_json})
        == "A serene mountain sunrise over pine valleys."
    )
    monet_fallback = json.dumps({"caption_original": "Fallback prompt."}).encode("utf-8")
    assert _extract_caption_from_parts({".json": monet_fallback}) == "Fallback prompt."

    # Simulate an existing 2M state.db (source_counters from the 2M config_colab_a100 run)
    db_path = tmp_path / "state_2m.db"
    prior_counts = {
        "danbooru2026": 1_100_000,
        "anime_vlm:BLIP3o-Pretrain-JourneyDB": 200_000,
        "anime_vlm:text-to-image-2M": 200_000,
        "real_photo:BLIP3o-Pretrain-Long-Caption": 200_000,
        "real_photo:BLIP3o-Pretrain-Short-Caption": 200_000,
        "typography:TextAtlas5M": 100_000,
    }
    with PipelineStateDB(db_path) as db:
        with db._lock, db._conn:
            for src_name, cnt in prior_counts.items():
                db._conn.execute(
                    "INSERT INTO source_counters (pool, source, count) VALUES (?, ?, ?)",
                    ("base", src_name, cnt),
                )

        quotas = compute_pool_source_quotas("base", cfg, state_db=db)
        assert quotas["danbooru2026"]["target"] == 6_550_000
        assert quotas["danbooru2026"]["done"] == 1_100_000
        assert quotas["danbooru2026"]["remaining"] == 5_450_000

        assert quotas["yandere2026"]["target"] == 700_000
        assert quotas["yandere2026"]["done"] == 0
        assert quotas["yandere2026"]["remaining"] == 700_000

        assert quotas["curated_danbooru_2026"]["target"] == 350_000
        assert quotas["curated_danbooru_2026"]["remaining"] == 350_000

        assert quotas["anime_vlm:monet"]["target"] == 360_000
        assert quotas["anime_vlm:monet"]["remaining"] == 360_000

        assert quotas["anime_vlm:BLIP3o-Pretrain-JourneyDB"]["target"] == 220_000
        assert quotas["anime_vlm:BLIP3o-Pretrain-JourneyDB"]["remaining"] == 20_000

        assert quotas["typography"]["target"] == 400_000
        assert quotas["typography"]["done"] == 100_000
        assert quotas["typography"]["remaining"] == 300_000

        total_target = sum(int(q["target"]) for q in quotas.values())
        total_done = sum(int(q["done"]) for q in quotas.values())
        total_rem = sum(int(q["remaining"]) for q in quotas.values())
        assert total_target == 10_000_000
        assert total_done == 2_000_000
        assert total_rem == 8_000_000

        eff_w = _effective_stream_weights(quotas)
        assert sum(eff_w.values()) == pytest.approx(1.0, abs=1e-9)
        assert all(w > 0.0 for w in eff_w.values())
        assert eff_w["danbooru2026"] == pytest.approx(5_450_000 / 8_000_000, rel=1e-6)


def test_colab_v6e_config_and_non_runtime_parity_with_a100() -> None:
    """Verify config_colab_v6e_10m.yaml runtime tuning and exact non-runtime parity with A100."""
    import yaml

    raw_a100 = yaml.safe_load((ROOT / "config_colab_a100_10m.yaml").read_text(encoding="utf-8"))
    raw_v6e = yaml.safe_load((ROOT / "config_colab_v6e_10m.yaml").read_text(encoding="utf-8"))

    assert set(raw_v6e.keys()) == set(raw_a100.keys())
    expected_non_runtime = (
        "environment",
        "models",
        "pca",
        "tensor_contract",
        "dataset_mix",
        "filters",
        "state_sync",
        "http_stream",
        "rclone",
    )
    for section in expected_non_runtime:
        assert raw_v6e[section] == raw_a100[section], (
            f"Non-runtime section '{section}' diverged between v6e and A100 configs!"
        )

    cfg_a100 = load_config(ROOT / "config_colab_a100_10m.yaml")
    cfg_v6e = load_config(ROOT / "config_colab_v6e_10m.yaml")

    assert cfg_a100.runtime.accelerator == "auto"
    assert cfg_a100.runtime.daily_upload_limit_gb is None
    assert cfg_a100.rclone.daily_upload_limit_gb == 700.0

    assert cfg_v6e.runtime.accelerator == "xla"
    assert cfg_v6e.runtime.isolate_gpu_process is False
    assert cfg_v6e.runtime.batch_size_512 == 64
    assert cfg_v6e.runtime.batch_size_1024 == 16
    assert cfg_v6e.runtime.max_buffered_rgb_items == 1024
    assert cfg_v6e.runtime.max_buffered_rgb_items == 2 * 8 * cfg_v6e.runtime.batch_size_512
    assert cfg_v6e.runtime.prefetch_queue_size == 768
    assert cfg_v6e.runtime.prefetch_per_source == 96
    assert cfg_v6e.runtime.decode_workers == 20
    assert cfg_v6e.runtime.danbooru_stream_workers == 8
    assert cfg_v6e.runtime.upload_workers == 4
    assert cfg_v6e.runtime.dino_compile_mode == "none"
    assert cfg_v6e.runtime.qwen_compile_mode == "none"
    assert cfg_v6e.runtime.compile_vae is False
    assert cfg_v6e.runtime.compile_dino is False
    assert cfg_v6e.runtime.compile_qwen is False
    assert cfg_v6e.runtime.vae_channels_last is False
    assert cfg_v6e.runtime.cudnn_benchmark is False
    assert cfg_v6e.runtime.qwen_quantization == "none"
    assert cfg_v6e.runtime.daily_upload_limit_gb == 450.0
    assert cfg_v6e.rclone.daily_upload_limit_gb == 450.0


def test_xla_static_batch_padding_slicing_and_text_contract_equivalence() -> None:
    """Verify static image/text padding + CPU slicing matches CUDA/CPU tensor_contract."""
    from fp8_pipeline.device import (
        pad_rgb_batch_static,
        prepare_static_xla_text_inputs,
        resolve_xla_static_text_len,
    )

    # 1. Static RGB padding (repeat_last, zeros, exact-size zero-copy)
    rgb_partial = np.arange(3 * 32 * 32 * 3, dtype=np.uint8).reshape(3, 32, 32, 3)
    padded_rep, n_real = pad_rgb_batch_static(rgb_partial, target_bs=8, mode="repeat_last")
    assert n_real == 3
    assert padded_rep.shape == (8, 32, 32, 3)
    assert np.array_equal(padded_rep[:3], rgb_partial)
    for i in range(3, 8):
        assert np.array_equal(padded_rep[i], rgb_partial[2])

    padded_zero, _ = pad_rgb_batch_static(rgb_partial, target_bs=8, mode="zeros")
    assert np.array_equal(padded_zero[:3], rgb_partial)
    assert int(padded_zero[3:].sum()) == 0

    exact_arr, exact_n = pad_rgb_batch_static(rgb_partial, target_bs=3)
    assert exact_n == 3 and np.array_equal(exact_arr, rgb_partial)

    with pytest.raises(ValueError):
        pad_rgb_batch_static(rgb_partial, target_bs=2)

    # 2. Static text tokenization/padding with empty prompt + larger static_text_len
    class _WordTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(
            self,
            texts: list[str],
            *,
            max_length: int,
            padding: Any,
            truncation: bool,
            add_special_tokens: bool,
            return_tensors: str,
        ) -> dict[str, torch.Tensor]:
            assert truncation is True
            assert add_special_tokens is True
            assert return_tensors == "pt"
            encoded: list[list[int]] = []
            for t in texts:
                toks = [10 + (sum(ord(ch) for ch in w) % 50) for w in t.split()][:max_length]
                encoded.append(toks)
            seq_len = max_length if padding == "max_length" else max(len(x) for x in encoded)
            ids = torch.full((len(texts), seq_len), self.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(texts), seq_len), dtype=torch.long)
            for row, toks in enumerate(encoded):
                if toks:
                    ids[row, : len(toks)] = torch.tensor(toks, dtype=torch.long)
                    mask[row, : len(toks)] = 1
            return {"input_ids": ids, "attention_mask": mask}

    tok = _WordTokenizer()
    assert resolve_xla_static_text_len(64, None) == 64
    assert resolve_xla_static_text_len(64, 64) == 64
    assert resolve_xla_static_text_len(64, 128) == 128
    # Never silently truncate below max_text_len (e.g. golden 128 with base static 64)
    assert resolve_xla_static_text_len(128, 64) == 128

    prompts = ["one two three four", "", "alpha beta"]
    static_tb = prepare_static_xla_text_inputs(
        prompts=prompts,
        tokenizer=tok,
        target_bs=8,
        max_text_len=16,
        static_text_len=24,
    )
    assert tuple(static_tb.input_ids.shape) == (8, 24)
    assert tuple(static_tb.attention_mask_xla.shape) == (8, 24)
    assert static_tb.real_attention_mask_np.shape == (3, 24)
    # Every row fed to XLA Qwen must have >= 1 active token (no all-zero softmax rows)
    assert bool((static_tb.attention_mask_xla.sum(dim=1) >= 1).all())
    # Real CPU masks: prompt 0 has 4 tokens, prompt 1 (empty) has 0, prompt 2 has 2 tokens
    assert int(static_tb.real_attention_mask_np[0].sum()) == 4
    assert int(static_tb.real_attention_mask_np[1].sum()) == 0
    assert int(static_tb.real_attention_mask_np[2].sum()) == 2

    # 3. End-to-end XLA vs Reference encoder contract parity on partial batch + empty prompt
    d_txt = 16
    seen_shapes: dict[str, list[tuple[int, ...]]] = {"vae": [], "dino": [], "qwen": []}
    qwen_use_cache_flags: list[Any] = []
    sync_calls = 0

    def _make_dummy_encoder(mode: str) -> UnifiedFP8Encoder:
        cfg = load_config(ROOT / "config_colab_v6e_10m.yaml")
        cfg.runtime.batch_size_512 = 8
        cfg.runtime.xla_static_text_len = 24
        enc = object.__new__(UnifiedFP8Encoder)
        enc.cfg = cfg
        enc.backend = mode
        enc.device = mode
        enc.torch_device = "cpu"
        enc.vram_ceiling_gb = 30.0
        enc.save_dino_1024 = False
        enc.vae_channels_last = False
        enc.vae_compiled = False
        enc.vae_fast_path = False
        enc.dino_compiled = False
        enc.qwen_compiled = False
        enc._effective_bs_512 = 8
        enc._effective_bs_1024 = 4
        enc._timing_batches_logged = 10
        enc._batches_encoded = 0
        enc.last_batch_timing_ms = None
        enc.hidden_idx = -2
        enc.d_txt_expected = d_txt
        enc._bn_mean = torch.zeros(1, 128, 1, 1)
        enc._bn_std = torch.ones(1, 128, 1, 1)
        enc.dino_backend = "timm"
        enc.dino_num_prefix = 1
        enc._dino_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        enc._dino_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        enc._pca_mean_bf16 = torch.zeros(8, dtype=torch.bfloat16)
        enc._pca_comp_t_bf16 = torch.eye(8, 64, dtype=torch.bfloat16)
        enc._vae_encoder_compiled = None
        enc._vae_fast_eager = None
        enc._vae_fast_compiled = None
        enc._dino_fn_compiled = None
        enc._lm_compiled = None
        enc._xla_compiled_buckets = set()
        enc._xla_warmup_buckets_target = 8
        enc._xla_recompile_warn_sec = 10.0
        enc._xla_recompile_warnings = 0

        def _vae_eager(x: torch.Tensor) -> torch.Tensor:
            if mode == "xla":
                seen_shapes["vae"].append(tuple(int(d) for d in x.shape))
            b, _, h, w = x.shape
            pooled = F.avg_pool2d(x.float(), kernel_size=8, stride=8)
            base = pooled.mean(dim=1, keepdim=True).repeat(1, 32, 1, 1)
            ch_offsets = torch.linspace(-0.5, 0.5, 32, dtype=torch.float32).view(1, 32, 1, 1)
            return (base + ch_offsets).to(torch.bfloat16)

        class _DummyVAE:
            def __init__(self) -> None:
                self.encoder: Any = _vae_eager

            def encode(self, x: torch.Tensor) -> Any:
                dist = type("Dist", (), {"mean": self.encoder(x)})()
                return type("Out", (), {"latent_dist": dist})()

        def _dino_eager(x: torch.Tensor) -> torch.Tensor:
            if mode == "xla":
                seen_shapes["dino"].append(tuple(int(d) for d in x.shape))
            b, _, h, w = x.shape
            n_p = (h // 16) * (w // 16)
            pooled = F.avg_pool2d(x.float(), kernel_size=16, stride=16)
            flat = pooled.permute(0, 2, 3, 1).reshape(b, n_p, 3)
            feat = torch.cat([flat, flat, flat[:, :, :2]], dim=-1)
            cls_tok = torch.zeros((b, 1, 8), dtype=torch.float32)
            return torch.cat([cls_tok, feat], dim=1).to(torch.bfloat16)

        def _lm_eager(
            *,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            output_hidden_states: bool = True,
            use_cache: bool = True,
        ) -> Any:
            assert output_hidden_states is True
            if mode == "xla":
                seen_shapes["qwen"].append(tuple(int(d) for d in input_ids.shape))
                qwen_use_cache_flags.append(use_cache)
            # Per-token deterministic causal-compatible representation
            base = (input_ids.float() / 32.0).unsqueeze(-1)
            dims = torch.linspace(0.1, 1.6, d_txt, dtype=torch.float32).view(1, 1, d_txt)
            hs = (base * dims).to(torch.bfloat16)
            return type("Out", (), {"hidden_states": (hs, hs)})()

        enc.vae = _DummyVAE()
        enc._vae_encoder_eager = _vae_eager
        enc._dino_fn_eager = _dino_eager
        enc.tokenizer = tok
        enc.lm = _lm_eager
        enc._lm_eager = _lm_eager
        if mode == "xla":

            def _count_sync() -> None:
                nonlocal sync_calls
                sync_calls += 1

            enc._xla_sync_fn = _count_sync
        return enc

    enc_xla = _make_dummy_encoder("xla")
    enc_ref = _make_dummy_encoder("cpu")

    rgb_in = np.random.default_rng(7).integers(0, 256, size=(3, 64, 64, 3), dtype=np.uint8)
    out_xla = enc_xla.encode_batch(
        rgb_batch_u8=rgb_in,
        prompts=prompts,
        resolution_tier=512,
        max_text_len=16,
        encode_dino=True,
    )
    out_ref = enc_ref.encode_batch(
        rgb_batch_u8=rgb_in,
        prompts=prompts,
        resolution_tier=512,
        max_text_len=16,
        encode_dino=True,
    )

    # XLA must have seen strictly static shapes (bs=8, text_len=24), use_cache=False, 1 sync!
    assert seen_shapes["vae"] == [(8, 3, 64, 64)]
    assert seen_shapes["dino"] == [(8, 3, 64, 64)]
    assert seen_shapes["qwen"] == [(8, 24)]
    assert qwen_use_cache_flags == [False]
    assert sync_calls == 1

    # Output count sliced back to N=3 and byte-for-byte identical tensor_contract vs reference!
    assert len(out_xla) == 3 and len(out_ref) == 3
    for i in range(3):
        assert out_xla[i].caption_len == out_ref[i].caption_len
        assert out_xla[i].latent.shape == out_ref[i].latent.shape == (32, 8, 8)
        assert out_xla[i].latent.dtype == "float8_e4m3fn"
        assert out_xla[i].latent.storage == "uint8"
        # Reference BN is FP32 while XLA transfers BF16; dequantized FP8 matches within FP8 step
        lat_xla = dequantize_fp8_e4m3fn(
            out_xla[i].latent.raw_bytes, out_xla[i].latent.shape, out_xla[i].latent.scale
        )
        lat_ref = dequantize_fp8_e4m3fn(
            out_ref[i].latent.raw_bytes, out_ref[i].latent.shape, out_ref[i].latent.scale
        )
        assert torch.allclose(lat_xla, lat_ref, atol=1e-2, rtol=1e-2)

        assert out_xla[i].dino_pca is not None and out_ref[i].dino_pca is not None
        assert out_xla[i].dino_pca.shape == out_ref[i].dino_pca.shape == (4, 4, 64)
        assert out_xla[i].dino_pca.raw_bytes == out_ref[i].dino_pca.raw_bytes
        assert out_xla[i].dino_pca.scale == pytest.approx(out_ref[i].dino_pca.scale, rel=0.0)

        assert out_xla[i].text_emb.shape == out_ref[i].text_emb.shape
        assert out_xla[i].text_emb.raw_bytes == out_ref[i].text_emb.raw_bytes
        assert out_xla[i].text_emb.scale == pytest.approx(out_ref[i].text_emb.scale, rel=0.0)

    # Empty prompt contract check
    assert out_xla[1].caption_len == 0
    assert out_xla[1].text_emb.shape == (0, d_txt)
    assert out_xla[1].text_emb.raw_bytes == b""
    assert out_xla[1].text_emb.scale == 1.0


def test_xla_device_resolution_lazy_import_recompile_warning_oom_and_smoke(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify lazy torch_xla import, recompilation warning >10s, OOM 64->48, and smoke helper."""
    import types

    from fp8_pipeline import device as dev_mod
    from fp8_pipeline import encoders as enc_mod
    from smoke_tpu_v6e import run_tpu_smoke_check

    # 1. CUDA / CPU resolution never imports torch_xla
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert dev_mod.resolve_backend_name("cuda", "auto") == "cuda"
    assert dev_mod.resolve_backend_name("auto", "auto") == "cuda"
    assert dev_mod.resolve_backend_name("cpu", "xla") == "cpu"
    assert dev_mod.resolve_backend_name("auto", "xla") == "xla"
    assert dev_mod.resolve_backend_name("tpu", "auto") == "xla"
    assert "torch_xla" not in sys.modules

    # 2. Modern torch_xla.device()/sync() and legacy xm.xla_device()/mark_step() fallbacks
    calls: list[str] = []
    fake_modern = types.ModuleType("torch_xla")
    fake_modern.device = lambda: "xla:0"  # type: ignore[attr-defined]
    fake_modern.sync = lambda: calls.append("sync")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_xla", fake_modern)
    assert dev_mod.get_xla_device() == "xla:0"
    dev_mod.xla_sync()
    assert calls == ["sync"]

    fake_legacy_root = types.ModuleType("torch_xla")
    fake_legacy_core = types.ModuleType("torch_xla.core")
    fake_legacy_xm = types.ModuleType("torch_xla.core.xla_model")
    fake_legacy_xm.xla_device = lambda: "xla:legacy"  # type: ignore[attr-defined]
    fake_legacy_xm.mark_step = lambda: calls.append("mark_step")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_xla", fake_legacy_root)
    monkeypatch.setitem(sys.modules, "torch_xla.core", fake_legacy_core)
    monkeypatch.setitem(sys.modules, "torch_xla.core.xla_model", fake_legacy_xm)
    assert dev_mod.get_xla_device() == "xla:legacy"
    dev_mod.xla_sync()
    assert calls == ["sync", "mark_step"]

    # 3. Bucket compile logging (8 buckets) + warning on post-warmup step > 10s + OOM 64->48
    cfg = load_config(ROOT / "config_colab_v6e_10m.yaml")
    cfg.runtime.batch_size_512 = 4
    cfg.runtime.xla_static_text_len = 8
    enc = object.__new__(UnifiedFP8Encoder)
    enc.cfg = cfg
    enc.backend = "xla"
    enc.device = "xla"
    enc.torch_device = "cpu"
    enc.vram_ceiling_gb = 30.0
    enc.save_dino_1024 = False
    enc.vae_channels_last = False
    enc.vae_compiled = False
    enc.vae_fast_path = False
    enc.dino_compiled = False
    enc.qwen_compiled = False
    enc._effective_bs_512 = 4
    enc._effective_bs_1024 = 2
    enc._timing_batches_logged = 0
    enc._batches_encoded = 0
    enc.last_batch_timing_ms = None
    enc.hidden_idx = -2
    enc.d_txt_expected = 16
    enc._bn_mean = torch.zeros(1, 128, 1, 1)
    enc._bn_std = torch.ones(1, 128, 1, 1)
    enc.dino_backend = "timm"
    enc.dino_num_prefix = 1
    enc._dino_mean = torch.zeros(1, 3, 1, 1)
    enc._dino_std = torch.ones(1, 3, 1, 1)
    enc._pca_mean_bf16 = torch.zeros(8, dtype=torch.bfloat16)
    enc._pca_comp_t_bf16 = torch.eye(8, 64, dtype=torch.bfloat16)
    enc._vae_encoder_compiled = None
    enc._vae_fast_eager = None
    enc._vae_fast_compiled = None
    enc._dino_fn_compiled = None
    enc._lm_compiled = None
    enc._xla_sync_fn = lambda: None
    enc._xla_compiled_buckets = set()
    enc._xla_warmup_buckets_target = 8
    enc._xla_recompile_warn_sec = 10.0
    enc._xla_recompile_warnings = 0

    def _vae_eager(x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        gen = torch.Generator().manual_seed(h * 1000 + w)
        return torch.randn((b, 32, h // 8, w // 8), generator=gen, dtype=torch.float32).to(
            torch.bfloat16
        )

    class _DummyVAE:
        def __init__(self) -> None:
            self.encoder: Any = _vae_eager

        def encode(self, x: torch.Tensor) -> Any:
            dist = type("Dist", (), {"mean": self.encoder(x)})()
            return type("Out", (), {"latent_dist": dist})()

    def _dino_eager(x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        return torch.ones((b, 1 + (h // 16) * (w // 16), 8), dtype=torch.bfloat16)

    def _tok(prompts: list[str], *, max_length: int, **_k: Any) -> dict[str, torch.Tensor]:
        n = len(prompts)
        ids = torch.ones((n, max_length), dtype=torch.long)
        mask = torch.zeros((n, max_length), dtype=torch.long)
        mask[:, :3] = 1
        return {"input_ids": ids, "attention_mask": mask}

    def _lm(*, input_ids: torch.Tensor, **_k: Any) -> Any:
        b, s = input_ids.shape
        h = torch.ones((b, s, 16), dtype=torch.bfloat16)
        return type("Out", (), {"hidden_states": (h, h)})()

    enc.vae = _DummyVAE()
    enc._vae_encoder_eager = _vae_eager
    enc._dino_fn_eager = _dino_eager
    enc.tokenizer = _tok
    enc.lm = _lm
    enc._lm_eager = _lm

    # Smoke check helper across 2 bucket shapes + repeat pass + partial tail batch
    reports = run_tpu_smoke_check(
        enc,
        shapes=[(64, 64), (64, 96)],
        batch_size=4,
        max_text_len=8,
        iters=2,
        recompile_threshold_sec=10.0,
        d_txt_expected=16,
        dino_pca_dim=64,
    )
    assert len(reports) == 2
    assert all(r.steady_img_per_sec > 0.0 for r in reports)
    assert all(0.7 <= r.latent_std <= 1.3 for r in reports)
    assert enc._xla_recompile_warnings == 0

    # Warm remaining 6 buckets (total 8) and then simulate a 12.5s parasitic recompilation!
    for idx in range(6):
        h_b = 32 * (idx + 4)
        enc.encode_batch(
            np.zeros((4, h_b, 64, 3), dtype=np.uint8),
            ["prompt"] * 4,
            resolution_tier=512,
            max_text_len=8,
            encode_dino=True,
        )
    assert len(enc._xla_compiled_buckets) == 8
    assert enc._xla_recompile_warnings == 0

    fake_clock = iter([100.0, 112.5, 112.5, 112.51])
    monkeypatch.setattr(enc_mod.time, "perf_counter", lambda: next(fake_clock))
    with caplog.at_level(logging.WARNING):
        enc.encode_batch(
            np.zeros((4, 64, 64, 3), dtype=np.uint8),
            ["prompt"] * 4,
            resolution_tier=512,
            max_text_len=8,
            encode_dino=True,
        )
    assert enc._xla_recompile_warnings == 1
    assert any("parasitic recompilation" in rec.message.lower() for rec in caplog.records)

    # Restore clock and verify XLA HBM OOM sticky step-down 64 -> 48
    monkeypatch.setattr(enc_mod.time, "perf_counter", time.perf_counter)
    enc._effective_bs_512 = 64
    oom_calls: list[int] = []

    def _oom_at_64(
        rgb_batch_u8: np.ndarray,
        prompts: list[str],
        resolution_tier: int,
        **_kw: Any,
    ) -> list[EncodedBatchItem]:
        bs_now = enc.effective_batch_size(resolution_tier)
        oom_calls.append(bs_now)
        if bs_now == 64:
            raise RuntimeError("RESOURCE_EXHAUSTED: TPU HBM out of memory")
        return [
            EncodedBatchItem(
                latent=quantize_fp8_e4m3fn(torch.zeros(32, 4, 4)),
                dino_pca=quantize_fp8_e4m3fn(torch.zeros(2, 2, 64)),
                text_emb=quantize_fp8_e4m3fn(torch.zeros(2, 16)),
                caption_len=2,
            )
            for _ in range(len(prompts))
        ]

    monkeypatch.setattr(enc, "_encode_microbatch_once_xla", _oom_at_64)
    res_oom = enc.encode_batch(
        np.zeros((50, 32, 32, 3), dtype=np.uint8),
        ["p"] * 50,
        resolution_tier=512,
        max_text_len=8,
        encode_dino=True,
    )
    assert len(res_oom) == 50
    assert enc.effective_batch_size(512) == 48
    assert oom_calls[0] == 64 and oom_calls[1:] == [48, 48]

    # Verify smoke script CLI --help works cleanly without TPU
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "smoke_tpu_v6e.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "config_colab_v6e_10m.yaml" in proc.stdout

    # 4. Additional edge-case coverage: device resolution, is_xla_oom, pretokenized XLA text,
    #    encode_dino=False + return_debug + all-empty prompts, close/shm, and Qwen3.5 static mask!
    assert dev_mod.resolve_backend_name("cuda", "xla") == "cuda"
    with pytest.raises(ValueError):
        dev_mod.resolve_backend_name("mps", "xla")
    assert dev_mod.is_xla_oom(RuntimeError("RESOURCE_EXHAUSTED: HBM allocation failed"))
    assert dev_mod.is_xla_oom(RuntimeError("Failed to allocate HBM buffer"))
    assert not dev_mod.is_xla_oom(ValueError("out of memory"))
    assert not dev_mod.is_xla_oom(RuntimeError("some unrelated error"))

    # Pretokenized zero-copy fast path + defensive all-zero row guard + partial pretokenized copy
    pre_full = {
        "input_ids": torch.ones((4, 8), dtype=torch.long),
        "attention_mask": torch.tensor(
            [[1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0], [1] * 8],
            dtype=torch.long,
        ),
    }
    tb_fast = dev_mod.prepare_static_xla_text_inputs(
        prompts=["a", "b", "c", "d"],
        tokenizer=_tok,
        target_bs=4,
        max_text_len=8,
        static_text_len=8,
        pretokenized=pre_full,
    )
    assert tuple(tb_fast.input_ids.shape) == (4, 8)
    assert bool((tb_fast.attention_mask_xla.sum(dim=1) >= 1).all())
    assert int(tb_fast.real_attention_mask_np[1].sum()) == 0

    pre_part = {
        "input_ids": torch.ones((2, 6), dtype=torch.long),
        "attention_mask": torch.ones((2, 6), dtype=torch.long),
    }
    tb_part = dev_mod.prepare_static_xla_text_inputs(
        prompts=["a", "b"],
        tokenizer=_tok,
        target_bs=4,
        max_text_len=8,
        static_text_len=8,
        pretokenized=pre_part,
    )
    assert tuple(tb_part.input_ids.shape) == (4, 8)
    assert int(tb_part.real_attention_mask_np[0].sum()) == 6
    assert int(tb_part.real_attention_mask_np[1].sum()) == 6

    # XLA encode_dino=False + return_debug=True + all-empty prompts + encode_batch_into_shm/close
    monkeypatch.undo()
    enc._effective_bs_512 = 4
    dbg_items = enc.encode_batch(
        np.zeros((2, 64, 64, 3), dtype=np.uint8),
        ["", ""],
        resolution_tier=1024,
        max_text_len=8,
        encode_dino=False,
        return_debug=True,
    )
    assert len(dbg_items) == 2
    assert all(it.dino_pca is None and it.debug_dino_f32 is None for it in dbg_items)
    assert all(it.caption_len == 0 and it.text_emb.shape == (0, 16) for it in dbg_items)
    assert all(
        it.debug_latent_f32 is not None and it.debug_text_f32 is not None for it in dbg_items
    )
    assert (
        enc.encode_batch_into_shm(
            np.zeros((2, 64, 64, 3), dtype=np.uint8),
            ["a", "b"],
            resolution_tier=512,
            max_text_len=8,
            out_slot_mv=memoryview(bytearray(1024)),
            out_slot_pinned=True,
        )
        is None
    )
    assert enc.close() == 0.0

    # Real tiny Qwen3_5TextModel parity: pre-built static XLA mask dict matches 2D attention_mask
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    torch.manual_seed(0)
    q_cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
        use_cache=False,
    )
    q_model = Qwen3_5TextModel(q_cfg).to(dtype=torch.bfloat16).eval()
    for mask_2d in (
        torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.long),
        torch.ones((2, 6), dtype=torch.long),
    ):
        ids = torch.randint(1, 60, (2, 6), dtype=torch.long)
        with torch.inference_mode():
            out_2d = q_model(
                input_ids=ids,
                attention_mask=mask_2d,
                output_hidden_states=True,
                use_cache=False,
            )
            mask_dict = dev_mod.build_static_qwen_xla_attention_mask(mask_2d, dtype=torch.bfloat16)
            out_dict = q_model(
                input_ids=ids,
                attention_mask=mask_dict,
                output_hidden_states=True,
                use_cache=False,
            )
        for row_i in range(2):
            real_l = int(mask_2d[row_i].sum().item())
            assert torch.allclose(
                out_2d.hidden_states[-2][row_i, :real_l].float(),
                out_dict.hidden_states[-2][row_i, :real_l].float(),
                atol=1e-2,
                rtol=1e-2,
            )


def test_frozen_public_contract_symbols_and_shard_format(tmp_path: Path) -> None:
    """Verify all 7 frozen public symbols and binary WebDataset shard contract."""
    import hashlib
    import inspect
    import tarfile
    import types

    from fp8_pipeline.config import load_config as _load_config
    from fp8_pipeline.encoders import flux2_bn_denormalize as _bn_denorm
    from fp8_pipeline.fp8 import dequantize_fp8_e4m3fn
    from fp8_pipeline.fp8 import quantize_fp8_e4m3fn as _q_fp8
    from fp8_pipeline.models import ModelsManifest as _Manifest
    from fp8_pipeline.models import ResolvedModel
    from fp8_pipeline.packing import EncodedSample as _Sample
    from fp8_pipeline.packing import pack_samples_to_bytesio as _pack
    from fp8_pipeline.packing import read_webdataset_shard
    from fp8_pipeline.uploader import GDriveAPIUploader as _GDrive
    from fp8_pipeline.uploader import create_uploader as _create_up

    cfg = _load_config(ROOT / "config.yaml")
    assert cfg.runtime.batch_size_512 >= 1

    # ModelsManifest roundtrip
    rm = ResolvedModel("flux2_vae", "repo/vae", "rev1", "vae", str(tmp_path))
    mf = _Manifest(flux2_vae=rm, text_encoder=rm, dino=rm)
    mf_path = mf.save(tmp_path / "manifest.json")
    assert _Manifest.load(mf_path) == mf

    # create_uploader & GDriveAPIUploader callable signatures intact
    assert "cfg" in inspect.signature(_create_up).parameters
    assert "cfg" in inspect.signature(_GDrive.__init__).parameters
    assert _create_up(cfg) is not None

    # flux2_bn_denormalize exact inverse of pixel_unshuffle -> BN -> pixel_shuffle
    x = torch.randn(2, 32, 8, 8)
    mean = torch.randn(128) * 0.5
    var = torch.rand(128) + 0.5
    eps = 1e-4
    patched = torch.nn.functional.pixel_unshuffle(x, 2)
    normed = torch.nn.functional.pixel_shuffle(
        (patched - mean.view(1, 128, 1, 1)) / torch.sqrt(var.view(1, 128, 1, 1) + eps), 2
    )
    fake_vae = types.SimpleNamespace(
        bn=types.SimpleNamespace(running_mean=mean, running_var=var),
        config=types.SimpleNamespace(batch_norm_eps=eps),
    )
    restored = _bn_denorm(normed, fake_vae)
    assert torch.allclose(restored, x, atol=1e-5, rtol=1e-5)

    # quantize_fp8_e4m3fn + 0-D scalar + NaN/Inf rejection
    t_lat = torch.randn(32, 8, 8)
    p_lat = _q_fp8(t_lat)
    rec_lat = dequantize_fp8_e4m3fn(p_lat.raw_bytes, p_lat.shape, p_lat.scale)
    assert rec_lat.shape == (32, 8, 8)
    assert (
        torch.nn.functional.cosine_similarity(t_lat.reshape(1, -1), rec_lat.reshape(1, -1)).item()
        > 0.995
    )
    p_scalar = _q_fp8(torch.tensor(3.5))
    assert p_scalar.shape == ()
    assert dequantize_fp8_e4m3fn(p_scalar.raw_bytes, p_scalar.shape, p_scalar.scale).shape == ()
    with pytest.raises(ValueError):
        _q_fp8(torch.tensor([1.0, float("nan")]))
    with pytest.raises(ValueError):
        _q_fp8(torch.tensor([1.0, float("inf")]))

    # EncodedSample + pack_samples_to_bytesio binary WebDataset .tar contract + PAX long name
    p_dino = _q_fp8(torch.randn(4, 4, 64))
    p_txt = _q_fp8(torch.randn(6, 1024))
    s1 = _Sample(
        sample_uid="danbooru2026:1",
        sample_key="danbooru2026_00000001",
        orig_id="1",
        source="danbooru2026",
        pool="base",
        resolution_tier=512,
        bucket_hw=(64, 64),
        rating="general",
        year=2025,
        quality_tag="masterpiece",
        original_caption="1girl, テスト",
        formatted_caption="general, 1girl, テスト, masterpiece",
        caption_len=6,
        latent=p_lat,
        dino_pca=p_dino,
        text_emb=p_txt,
    )
    s2 = _Sample(
        sample_uid="danbooru2026:2",
        sample_key="x" * 110,  # forces PAX header fallback (>100 chars)
        orig_id="2",
        source="danbooru2026",
        pool="golden",
        resolution_tier=1024,
        bucket_hw=(64, 64),
        rating="general",
        year=2025,
        quality_tag="",
        original_caption="solo",
        formatted_caption="general, solo",
        caption_len=6,
        latent=p_lat,
        dino_pca=None,
        text_emb=p_txt,
    )
    packed = _pack([s1, s2], shard_name="test_000000.tar", pool="base", resolution_tier=512)
    try:
        raw_bytes = packed.tar_buffer.getvalue()
        assert len(raw_bytes) == packed.size_bytes
        assert hashlib.sha256(raw_bytes).hexdigest() == packed.sha256
        assert hashlib.md5(raw_bytes).hexdigest() == packed.md5
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r") as tf:
            names = [m.name for m in tf.getmembers()]
        assert any(n.endswith(".latent.u8") for n in names)
        assert any(n.endswith(".meta.json") for n in names)
        read_back = read_webdataset_shard(packed.tar_buffer, dequantize=True)
        assert len(read_back) == 2
        by_id = {r["meta"]["orig_id"]: r for r in read_back}
        assert by_id["1"]["meta"]["has_dino"] is True
        assert by_id["1"]["dino_pca"].shape == (4, 4, 64)
        assert by_id["2"]["meta"]["has_dino"] is False
        assert by_id["2"]["dino_pca"] is None
    finally:
        packed.tar_buffer.close()


def test_vae_fast_kernels_numerical_equivalence_and_fallbacks() -> None:
    """Verify Triton VAE kernels (edges, channels, high-offset GN, attention, BF16 cos>=0.99997)."""
    import copy
    import types

    import torch.nn as nn
    from fp8_pipeline import vae_fast

    # 1. CPU fallback checks for preprocess_u8_to_vae_dino & flash_attn_d512
    x_cpu_u8 = torch.randint(0, 256, (2, 16, 16, 3), dtype=torch.uint8)
    custom_mean = torch.tensor([0.5, 0.4, 0.3], dtype=torch.float32).view(1, 3, 1, 1)
    custom_std = torch.tensor([0.25, 0.2, 0.15], dtype=torch.float32).view(1, 3, 1, 1)
    v_cpu, d_cpu = vae_fast.preprocess_u8_to_vae_dino(
        x_cpu_u8,
        encode_dino=True,
        vae_channels_last=True,
        dino_mean=custom_mean,
        dino_std=custom_std,
    )
    assert v_cpu.shape == (2, 3, 16, 16) and d_cpu is not None and d_cpu.shape == (2, 3, 16, 16)
    v_cpu_def, d_cpu_def = vae_fast.preprocess_u8_to_vae_dino(
        x_cpu_u8, encode_dino=True, vae_channels_last=False, dino_mean=None, dino_std=None
    )
    assert d_cpu_def is not None and torch.isfinite(v_cpu_def).all()

    if hasattr(torch.ops, "fp8pipe") and hasattr(torch.ops.fp8pipe, "flash_attn_d512"):
        q_cpu = torch.randn(1, 1, 8, 512, dtype=torch.bfloat16)
        o_cpu = torch.ops.fp8pipe.flash_attn_d512(q_cpu, q_cpu, q_cpu)
        o_ref_cpu = torch.nn.functional.scaled_dot_product_attention(q_cpu, q_cpu, q_cpu)
        assert torch.allclose(o_cpu.float(), o_ref_cpu.float(), atol=1e-2, rtol=1e-2)

    if not (torch.cuda.is_available() and vae_fast._HAS_TRITON):
        return

    dev = "cuda"
    torch.manual_seed(0)

    # 2. CUDA preprocess_u8_to_vae_dino custom mean/std + non-contiguous + DO_DINO=False
    x_gpu_u8 = torch.randint(0, 256, (2, 19, 23, 3), device=dev, dtype=torch.uint8)
    cm_g = custom_mean.to(dev)
    cs_g = custom_std.to(dev)
    v_tr, d_tr = vae_fast.preprocess_u8_to_vae_dino(
        x_gpu_u8, encode_dino=True, vae_channels_last=True, dino_mean=cm_g, dino_std=cs_g
    )
    xf = x_gpu_u8.permute(0, 3, 1, 2).float()
    v_ref = (xf * (1.0 / 127.5) - 1.0).to(torch.bfloat16)
    d_ref = ((xf / 255.0 - cm_g) / cs_g).to(torch.bfloat16)
    assert torch.allclose(v_tr.float(), v_ref.float(), atol=1e-2, rtol=1e-2)
    assert d_tr is not None and torch.allclose(d_tr.float(), d_ref.float(), atol=2e-2, rtol=1e-2)
    v_no_d, d_none = vae_fast.preprocess_u8_to_vae_dino(
        x_gpu_u8, encode_dino=False, vae_channels_last=True, dino_mean=cm_g, dino_std=cs_g
    )
    assert d_none is None and torch.allclose(v_no_d.float(), v_ref.float(), atol=1e-2, rtol=1e-2)

    # 3. GroupNorm + SiLU + res_add_bias_stats + pad0101 across all channels (128, 256, 512)
    #    with non-divisible HW tails (17x19) and catastrophic-cancellation offset (+1000.0)
    for c in (128, 256, 512):
        x = (torch.randn((2, c, 17, 19), device=dev, dtype=torch.bfloat16) + 1000.0).to(
            memory_format=torch.channels_last
        )
        pb = torch.randn(c, device=dev, dtype=torch.bfloat16) * 0.5
        wt = torch.randn(c, device=dev, dtype=torch.bfloat16)
        bi = torch.randn(c, device=dev, dtype=torch.bfloat16)
        y_gn = torch.ops.fp8pipe.gn_silu(x, pb, wt, bi, 32, 1e-6, True)
        y_ref = torch.nn.functional.silu(
            torch.nn.functional.group_norm(
                x.float() + pb.float().view(1, -1, 1, 1), 32, wt.float(), bi.float(), 1e-6
            )
        ).to(torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(
            y_gn.float().reshape(1, -1), y_ref.float().reshape(1, -1)
        ).item()
        assert cos >= 0.99997, f"GN cos={cos} failed for C={c}"

        res = torch.randn_like(x)
        out_r, s_buf, sq_buf = torch.ops.fp8pipe.res_add_bias_stats(x, res, pb, 32)
        y_pre = torch.ops.fp8pipe.gn_apply_prestats(out_r, s_buf, sq_buf, wt, bi, 32, 1e-6, True)
        y_pre_ref = torch.nn.functional.silu(
            torch.nn.functional.group_norm(out_r.float(), 32, wt.float(), bi.float(), 1e-6)
        ).to(torch.bfloat16)
        cos_pre = torch.nn.functional.cosine_similarity(
            y_pre.float().reshape(1, -1), y_pre_ref.float().reshape(1, -1)
        ).item()
        assert cos_pre >= 0.99997, f"Prestats GN cos={cos_pre} failed for C={c}"

        padded = torch.ops.fp8pipe.res_add_bias_pad0101(x, res, pb)
        assert tuple(padded.shape) == (2, c, 18, 20)
        assert float(padded[:, :, -1, :].abs().max().item()) == 0.0
        assert float(padded[:, :, :, -1].abs().max().item()) == 0.0

    # 4. flash_attn_d512 non-divisible N=37 & fallback on d=64 / fp32
    q_t = torch.randn(2, 1, 37, 512, device=dev, dtype=torch.bfloat16)
    k_t = torch.randn(2, 1, 37, 512, device=dev, dtype=torch.bfloat16)
    v_t = torch.randn(2, 1, 37, 512, device=dev, dtype=torch.bfloat16)
    o_t = torch.ops.fp8pipe.flash_attn_d512(q_t, k_t, v_t)
    o_ref = torch.nn.functional.scaled_dot_product_attention(
        q_t.float(), k_t.float(), v_t.float()
    ).to(torch.bfloat16)
    assert (
        torch.nn.functional.cosine_similarity(
            o_t.float().reshape(1, -1), o_ref.float().reshape(1, -1)
        ).item()
        >= 0.99997
    )
    q_64 = torch.randn(1, 1, 16, 64, device=dev, dtype=torch.bfloat16)
    assert torch.ops.fp8pipe.flash_attn_d512(q_64, q_64, q_64).shape == (1, 1, 16, 64)

    # 4b. Chunked cuBLAS + Triton softmax path (N >= 1024) equivalence
    q_lg = torch.randn(2, 1, 1024, 512, device=dev, dtype=torch.bfloat16)
    k_lg = torch.randn(2, 1, 1024, 512, device=dev, dtype=torch.bfloat16)
    v_lg = torch.randn(2, 1, 1024, 512, device=dev, dtype=torch.bfloat16)
    o_lg = torch.ops.fp8pipe.flash_attn_d512(q_lg, k_lg, v_lg)
    o_lg_ref = torch.nn.functional.scaled_dot_product_attention(
        q_lg.float(), k_lg.float(), v_lg.float()
    ).to(torch.bfloat16)
    assert (
        torch.nn.functional.cosine_similarity(
            o_lg.float().reshape(1, -1), o_lg_ref.float().reshape(1, -1)
        ).item()
        >= 0.99995
    )

    # 4c. Fused conv_in_3to128_bias_stats equivalence
    x_rgb = torch.randn(2, 3, 24, 28, device=dev, dtype=torch.bfloat16).to(
        memory_format=torch.channels_last
    )
    w_cin = torch.randn(128, 3, 3, 3, device=dev, dtype=torch.bfloat16)
    b_cin = torch.randn(128, device=dev, dtype=torch.bfloat16)
    w_pack = w_cin.permute(2, 3, 1, 0).reshape(27, 128).contiguous()
    h_f, s_f, sq_f = torch.ops.fp8pipe.conv_in_3to128_bias_stats(x_rgb, w_pack, b_cin, 32)
    h_r = torch.nn.functional.conv2d(x_rgb, w_cin, b_cin, stride=1, padding=1)
    assert (
        torch.nn.functional.cosine_similarity(
            h_f.float().reshape(1, -1), h_r.float().reshape(1, -1)
        ).item()
        >= 0.99995
    )
    assert tuple(s_f.shape) == (2, 32) and tuple(sq_f.shape) == (2, 32)

    # 4d. Strided Triton causal_conv1d_k4_silu (both contiguous [B,C,L] and transposed [B,L,C]^T)
    w_cc = torch.randn(256, 4, device=dev, dtype=torch.bfloat16)
    b_cc = torch.randn(256, device=dev, dtype=torch.bfloat16)
    for transposed in (False, True):
        if transposed:
            x_cc = torch.randn(2, 64, 256, device=dev, dtype=torch.bfloat16).transpose(1, 2)
        else:
            x_cc = torch.randn(2, 256, 64, device=dev, dtype=torch.bfloat16)
        y_cc = torch.ops.fp8pipe.causal_conv1d_k4_silu(x_cc, w_cc, b_cc, True)
        if transposed:
            assert y_cc.stride(1) == 1 and y_cc.stride(2) == 256
        y_ref = torch.nn.functional.silu(
            torch.nn.functional.conv1d(
                torch.nn.functional.pad(x_cc, (3, 0)),
                w_cc.unsqueeze(1),
                b_cc,
                groups=256,
            )
        )
        assert (
            torch.nn.functional.cosine_similarity(
                y_cc.float().reshape(1, -1), y_ref.float().reshape(1, -1)
            ).item()
            >= 0.99995
        )

    # 5. Synthetic FastFlux2EncoderModule BF16 equivalence (cos >= 0.99997) & FP8 deepcopy safety
    class _MiniRes(nn.Module):
        def __init__(self, c_in: int, c_out: int) -> None:
            super().__init__()
            self.norm1 = nn.GroupNorm(32, c_in, eps=1e-6)
            self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
            self.norm2 = nn.GroupNorm(32, c_out, eps=1e-6)
            self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
            self.conv_shortcut = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else None
            self.output_scale_factor = 1.0
            self.time_emb_proj = None

        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            h = self.conv1(torch.nn.functional.silu(self.norm1(x_in)))
            h = self.conv2(torch.nn.functional.silu(self.norm2(h)))
            res = self.conv_shortcut(x_in) if self.conv_shortcut is not None else x_in
            return h + res

    class _MiniDS(nn.Module):
        def __init__(self, c: int) -> None:
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, stride=2, padding=0)
            self.use_conv = True
            self.norm = None
            self.padding = 0

        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            return self.conv(torch.nn.functional.pad(x_in, (0, 1, 0, 1)))

    class _MiniAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.heads = 1
            self.group_norm = nn.GroupNorm(32, 512, eps=1e-6)
            self.to_q = nn.Linear(512, 512)
            self.to_k = nn.Linear(512, 512)
            self.to_v = nn.Linear(512, 512)
            self.to_out = nn.ModuleList([nn.Linear(512, 512)])
            self.rescale_output_factor = 1.0
            self.residual_connection = True

        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            b_a, c_a, h_a, w_a = x_in.shape
            h = self.group_norm(x_in).permute(0, 2, 3, 1).reshape(b_a, h_a * w_a, c_a)
            q = self.to_q(h).unsqueeze(1)
            k = self.to_k(h).unsqueeze(1)
            v = self.to_v(h).unsqueeze(1)
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v).squeeze(1)
            out = self.to_out[0](out).reshape(b_a, h_a, w_a, c_a).permute(0, 3, 1, 2)
            return out + x_in

    class _MiniEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_in = nn.Conv2d(3, 128, 3, padding=1)
            self.down_blocks = nn.ModuleList(
                [
                    nn.Module(),
                    nn.Module(),
                    nn.Module(),
                ]
            )
            self.down_blocks[0].resnets = nn.ModuleList([_MiniRes(128, 128)])
            self.down_blocks[0].downsamplers = nn.ModuleList([_MiniDS(128)])
            self.down_blocks[1].resnets = nn.ModuleList([_MiniRes(128, 256)])
            self.down_blocks[1].downsamplers = nn.ModuleList([_MiniDS(256)])
            self.down_blocks[2].resnets = nn.ModuleList([_MiniRes(256, 512)])
            self.down_blocks[2].downsamplers = nn.ModuleList([_MiniDS(512)])
            self.mid_block = nn.Module()
            self.mid_block.resnets = nn.ModuleList([_MiniRes(512, 512), _MiniRes(512, 512)])
            self.mid_block.attentions = nn.ModuleList([_MiniAttn()])
            self.conv_norm_out = nn.GroupNorm(32, 512, eps=1e-6)
            self.conv_out = nn.Conv2d(512, 64, 3, padding=1)

        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            h = self.conv_in(x_in)
            for db in self.down_blocks:
                for r in db.resnets:
                    h = r(h)
                for ds in db.downsamplers:
                    h = ds(h)
            h = self.mid_block.resnets[0](h)
            h = self.mid_block.attentions[0](h)
            h = self.mid_block.resnets[1](h)
            return self.conv_out(torch.nn.functional.silu(self.conv_norm_out(h)))

    class _MiniVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = _MiniEnc()
            self.quant_conv = nn.Conv2d(64, 64, 1)
            self.bn = nn.BatchNorm2d(128)
            self.config = types.SimpleNamespace(batch_norm_eps=1e-4)

    mini_vae = _MiniVAE().to(device=dev, dtype=torch.bfloat16).eval()
    mini_vae.encoder.to(memory_format=torch.channels_last)
    mini_vae.quant_conv.to(memory_format=torch.channels_last)
    assert vae_fast.can_use_fast_flux2_encoder(mini_vae, "cuda", True) is True

    fast_bf16 = vae_fast.FastFlux2EncoderModule(mini_vae, use_fp8=False).eval()
    x_img = (torch.rand(2, 3, 64, 64, device=dev, dtype=torch.bfloat16) * 2.0 - 1.0).to(
        memory_format=torch.channels_last
    )
    with torch.inference_mode():
        raw_ref = mini_vae.quant_conv(mini_vae.encoder(x_img))[:, :32]
        bm = mini_vae.bn.running_mean.float().view(1, 128, 1, 1)
        bs = torch.sqrt(mini_vae.bn.running_var.float().view(1, 128, 1, 1) + 1e-4)
        y_ref_vae = torch.nn.functional.pixel_shuffle(
            (torch.nn.functional.pixel_unshuffle(raw_ref.float().contiguous(), 2) - bm) / bs, 2
        )
        y_fast_bf16 = fast_bf16(x_img)
        cos_vae = torch.nn.functional.cosine_similarity(
            y_fast_bf16.float().reshape(1, -1), y_ref_vae.float().reshape(1, -1)
        ).item()
        # Synthetic random-init weights amplify BF16 ULP noise slightly vs trained FLUX.2 VAE
        assert cos_vae >= 0.9998, f"FastFlux2EncoderModule BF16 cos={cos_vae} < 0.9998"

        if vae_fast.can_use_fp8_flux2_encoder("cuda"):
            fast_fp8 = vae_fast.FastFlux2EncoderModule(mini_vae, use_fp8=True).eval()
            y_fp8 = fast_fp8(x_img)
            assert torch.isfinite(y_fp8).all()
            fast_fp8_copy = copy.deepcopy(fast_fp8)
            y_fp8_copy = fast_fp8_copy(x_img)
            assert torch.allclose(y_fp8, y_fp8_copy, atol=0.0, rtol=0.0)

    # 6. If real cached FLUX.2 VAE exists locally, assert strict cos >= 0.99997 BF16 equivalence
    real_manifest = ROOT / "pipeline_state" / "models_manifest.json"
    if real_manifest.is_file():
        from diffusers import AutoencoderKLFlux2
        from fp8_pipeline.models import ModelsManifest

        mf = ModelsManifest.load(real_manifest)
        if Path(mf.flux2_vae.local_dir).exists():
            real_vae = (
                AutoencoderKLFlux2.from_pretrained(
                    mf.flux2_vae.local_dir,
                    subfolder=mf.flux2_vae.subfolder,
                    torch_dtype=torch.bfloat16,
                )
                .to(dev)
                .eval()
            )
            real_vae.encoder.to(memory_format=torch.channels_last)
            real_vae.quant_conv.to(memory_format=torch.channels_last)
            real_fast = vae_fast.FastFlux2EncoderModule(real_vae, use_fp8=False).eval()
            x_real = (torch.rand(2, 3, 256, 256, device=dev, dtype=torch.bfloat16) * 2.0 - 1.0).to(
                memory_format=torch.channels_last
            )
            with torch.inference_mode():
                raw_r = real_vae.quant_conv(real_vae.encoder(x_real))[:, :32]
                bm_r = real_vae.bn.running_mean.float().view(1, 128, 1, 1)
                bs_r = torch.sqrt(
                    real_vae.bn.running_var.float().view(1, 128, 1, 1)
                    + float(getattr(real_vae.config, "batch_norm_eps", 1e-4))
                )
                y_ref_r = torch.nn.functional.pixel_shuffle(
                    (torch.nn.functional.pixel_unshuffle(raw_r.float().contiguous(), 2) - bm_r)
                    / bs_r,
                    2,
                )
                y_fast_r = real_fast(x_real)
                cos_real = torch.nn.functional.cosine_similarity(
                    y_fast_r.float().reshape(1, -1), y_ref_r.float().reshape(1, -1)
                ).item()
            del real_fast, real_vae, x_real, raw_r, y_ref_r, y_fast_r
            torch.cuda.empty_cache()
            assert cos_real >= 0.99997, f"Real FLUX.2 VAE BF16 cos={cos_real} < 0.99997"


def test_chaos_gpu_worker_sigkill_zero_shm_leak(tmp_path: Path) -> None:
    """Verify abrupt SIGKILL of spawned gpu_worker leaves zero leaked /dev/shm segments."""
    import os
    import signal

    cfg = load_config(ROOT / "config.yaml")
    cfg.env.state_dir = tmp_path / "state_chaos_shm"
    cfg.runtime.batch_size_512 = 2
    cfg.runtime.batch_size_1024 = 1

    enc = ProcessIsolatedFP8Encoder(
        manifest=None,
        cfg=cfg,
        device="cpu",
        num_slots=2,
        worker_encoder_factory="test_fp8_pipeline:_make_spawn_test_encoder",
        extra_sys_paths=[str(Path(__file__).resolve().parent)],
    )
    in_name = enc._shm_in.name if enc._shm_in is not None else ""
    out_name = enc._shm_out.name if enc._shm_out is not None else ""
    assert in_name and out_name
    shm_in_path = Path("/dev/shm") / in_name
    shm_out_path = Path("/dev/shm") / out_name
    assert shm_in_path.exists() and shm_out_path.exists()

    try:
        enc.wait_ready(timeout_sec=30.0)
        assert enc._proc is not None and enc._proc.pid is not None
        os.kill(enc._proc.pid, signal.SIGKILL)
        enc._proc.join(timeout=5.0)
        rgb = np.zeros((2, 64, 64, 3), dtype=np.uint8)
        with pytest.raises(RuntimeError):
            handle = enc.submit_batch(rgb, ["a", "b"], resolution_tier=512, max_text_len=8)
            enc.collect_batch(handle)
    finally:
        enc.close()

    assert not shm_in_path.exists(), f"Leaked input SHM segment: {shm_in_path}"
    assert not shm_out_path.exists(), f"Leaked output SHM segment: {shm_out_path}"


def test_chaos_sources_corrupt_wds_and_permanent_http_404(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Chaos-test WDS .json-before-.txt, corrupt images, orphan cap, and permanent HTTP 404."""
    import tarfile

    import requests
    from fp8_pipeline import sources as sources_mod
    from PIL import Image

    cfg = load_config(ROOT / "config.yaml")
    cfg.env.state_dir = tmp_path / "state_chaos_src"
    cfg.filters.min_file_bytes = 50
    cfg.http_stream.max_retries = 6
    cfg.http_stream.backoff_base_sec = 0.01

    # Build a valid 512x512 PNG
    buf = io.BytesIO()
    Image.fromarray(np.full((512, 512, 3), 120, dtype=np.uint8)).save(buf, format="PNG")
    good_png = buf.getvalue()

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        # 1) Metadata-only .json BEFORE .txt must NOT drop the image!
        for name, data in [
            ("0001.png", good_png),
            ("0001.json", b'{"width": 512, "height": 512}'),
            ("0001.txt", b"a serene anime landscape at dusk"),
            # 2) Corrupt image bytes must be skipped without crashing
            ("0002.png", b"NOT_A_VALID_PNG_FILE" * 10),
            ("0002.txt", b"corrupt image caption"),
        ]:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        # 3) 80 orphan images (> _MAX_WDS_PENDING=64) must not leak unbounded memory
        for idx in range(80):
            info = tarfile.TarInfo(name=f"orphan_{idx:04d}.png")
            info.size = len(good_png)
            tf.addfile(info, io.BytesIO(good_png))
        # 4) Valid sample after orphans still streams cleanly
        for name, data in [
            ("9999.png", good_png),
            ("9999.txt", b"final valid caption"),
        ]:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    tar_bytes = tar_buf.getvalue()

    class _FakeHfApi:
        def __init__(self, **_kw: Any) -> None:
            pass

        def list_repo_files(self, **_kw: Any) -> list[str]:
            return ["shard_000.tar"]

    monkeypatch.setattr(sources_mod, "HfApi", _FakeHfApi)
    monkeypatch.setattr(
        sources_mod,
        "open_hf_resumable_stream",
        lambda *_a, **_kw: io.BytesIO(tar_bytes),
    )

    samples = list(
        sources_mod.stream_hf_webdataset_tar_source(
            repo_id="mock/wds",
            tar_glob="*.tar",
            source_name="mock_wds",
            pool="base",
            cfg=cfg,
            min_short_side=512,
            max_text_len_512=64,
            max_text_len_1024=64,
            target_count=10,
            defer_decode=False,
        )
    )
    captions = [s.original_caption for s in samples]
    assert "a serene anime landscape at dusk" in captions
    assert "final valid caption" in captions
    assert len(samples) == 2

    # Permanent HTTP 404 must fail fast on attempt 1 (no 6x retry loop!)
    attempts = 0

    class _Resp404:
        status_code = 404
        headers: dict[str, str] = {}

        def raise_for_status(self) -> None:
            err = requests.HTTPError("404 Client Error: Not Found")
            err.response = self  # type: ignore[assignment]
            raise err

        def close(self) -> None:
            pass

    class _Sess404:
        def get(self, *_a: Any, **_kw: Any) -> _Resp404:
            nonlocal attempts
            attempts += 1
            return _Resp404()

        def close(self) -> None:
            pass

    stream = sources_mod.ResumableHTTPStream(
        url_or_resolver="https://example.invalid/missing.tar",
        max_retries=cfg.http_stream.max_retries,
        backoff_base=cfg.http_stream.backoff_base_sec,
        session=_Sess404(),  # type: ignore[arg-type]
    )
    with pytest.raises((requests.HTTPError, RuntimeError)):
        stream.read(16)
    stream.close()
    assert attempts == 1, f"Permanent 404 retried {attempts} times instead of failing fast!"


def test_chaos_uploader_bak_fallback_memoryview_and_statedb_idempotency(tmp_path: Path) -> None:
    """Chaos-test corrupt state.db.gz -> .bak fallback, zero BufferError, and StateDB recovery."""
    import gzip
    import sqlite3

    from fp8_pipeline.state import PipelineStateDB
    from fp8_pipeline.uploader import RcloneRcatUploader

    cfg = load_config(ROOT / "config.yaml")
    cfg.env.state_dir = tmp_path / "state_chaos_up"
    cfg.rclone.retries = 1
    cfg.rclone.rcat_backoff_base_sec = 0.001

    # 1. Corrupt primary state.db.gz falls back cleanly to valid state.db.gz.bak
    good_db = tmp_path / "good_src.db"
    snap_db = tmp_path / "good_snap.db"
    with PipelineStateDB(good_db) as src_db:
        src_db.set_kv("recovery_marker", "from_bak")
        src_db.create_snapshot(snap_db)
    good_gz = gzip.compress(snap_db.read_bytes())
    remote_store: dict[str, bytes] = {
        f"{cfg.env.rclone_remote}/state/state.db.gz": b"CORRUPT_GZIP_GARBAGE",
        f"{cfg.env.rclone_remote}/state/state.db.gz.bak": good_gz,
    }

    up = RcloneRcatUploader(cfg, runner=lambda *_a, **_kw: None)  # type: ignore[arg-type]
    up.remote_exists = lambda p: p in remote_store  # type: ignore[method-assign]

    def _fake_download(remote_path: str, local_path: str | Path) -> Path:
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(remote_store[remote_path])
        return dst

    up.download_file = _fake_download  # type: ignore[method-assign]
    pull_info = up.pull_remote_state(force=True)
    assert pull_info["state_db_source"] == "state.db.gz.bak"
    with PipelineStateDB(cfg.state_db_path) as restored_db:
        assert restored_db.get_kv("recovery_marker") == "from_bak"

    # 2. Failed upload_bytes must release all memoryview slices so BytesIO.close() never raises
    buf = io.BytesIO(b"A" * 8192)
    up_fail = RcloneRcatUploader(cfg, runner=lambda *_a, **_kw: None)  # type: ignore[arg-type]
    up_fail._stream_rcat_subprocess = lambda *_a, **_kw: (1, "simulated failure")  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        up_fail.upload_bytes(buf, f"{cfg.env.rclone_remote}/shards_512/fail.tar")
    buf.close()  # Must NOT raise BufferError!

    # 3. StateDB rollback safety, idempotent daily_uploads, and 1024-only golden completion
    db_path = tmp_path / "idempotent.db"
    with PipelineStateDB(db_path) as db:
        db.commit_uploaded_shard(
            shard_name="g_1024_000001.tar",
            pool="golden",
            resolution_tier=1024,
            remote_path="r/g_1024_000001.tar",
            metadata_remote_path="r/part_000001.parquet",
            num_samples=1,
            size_bytes=1000,
            metadata_size_bytes=200,
            sha256="a" * 64,
            sample_records=[("danbooru2026:77", "77", "danbooru2026", "golden")],
            require_512=False,
            utc_date="2026-12-25",
        )
        assert db.is_sample_complete("danbooru2026:77", require_1024=True, require_512=False)
        assert db.get_source_counts("golden")["danbooru2026"] == 1
        assert db.get_daily_uploaded_bytes("2026-12-25") == 1200

        # Idempotent re-commit of the same shard_name must NOT double-count daily_uploads
        db.commit_uploaded_shard(
            shard_name="g_1024_000001.tar",
            pool="golden",
            resolution_tier=1024,
            remote_path="r/g_1024_000001.tar",
            metadata_remote_path="r/part_000001.parquet",
            num_samples=1,
            size_bytes=1000,
            metadata_size_bytes=200,
            sha256="a" * 64,
            sample_records=[("danbooru2026:77", "77", "danbooru2026", "golden")],
            require_512=False,
            utc_date="2026-12-25",
        )
        assert db.get_daily_uploaded_bytes("2026-12-25") == 1200

        # Failed transaction must NOT poison in-memory _completed_512 cache
        db._conn.execute(
            "CREATE TRIGGER fail_insert BEFORE INSERT ON processed_samples "
            "WHEN NEW.sample_uid = 'danbooru2026:boom' "
            "BEGIN SELECT RAISE(ABORT, 'disk full'); END;"
        )
        with pytest.raises(sqlite3.IntegrityError):
            db.commit_uploaded_shard(
                shard_name="b_512_000002.tar",
                pool="base",
                resolution_tier=512,
                remote_path="r/b_512_000002.tar",
                metadata_remote_path="r/part_000002.parquet",
                num_samples=1,
                size_bytes=500,
                metadata_size_bytes=50,
                sha256="b" * 64,
                sample_records=[("danbooru2026:boom", "boom", "danbooru2026", "base")],
                utc_date="2026-12-25",
            )
        assert not db.is_sample_complete("danbooru2026:boom")


def test_all_repo_configs_validation_check_only_manifest_and_xla_truncation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Validate all 8 repo configs, bounds, check-only manifest safety, and XLA truncation."""
    import yaml
    from fp8_pipeline import device as dev_mod
    from fp8_pipeline import models as models_mod
    from fp8_pipeline.models import ModelsManifest, ResolvedModel

    config_files = sorted(ROOT.glob("config*.yaml"))
    assert len(config_files) == 8
    for cfg_path in config_files:
        cfg = load_config(cfg_path)
        assert cfg.runtime.batch_size_512 >= 1
        assert cfg.runtime.batch_size_1024 >= 1
        assert cfg.runtime.shard_max_mb >= cfg.runtime.shard_target_mb >= 1
        assert abs(sum(cfg.base_pool_weights().values()) - 1.0) < 1e-6
        golden_w = cfg.raw.get("dataset_mix", {}).get("golden_pool", {}).get("weights", {})
        assert abs(sum(float(v) for v in golden_w.values()) - 1.0) < 1e-6

    # Invalid configs fail fast
    bad_cfg = tmp_path / "bad_chunk.yaml"
    raw = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["rclone"]["drive_chunk_mb"] = 12  # non-power-of-2
    bad_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="power of 2"):
        load_config(bad_cfg)

    bad_shard = tmp_path / "bad_shard.yaml"
    raw2 = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw2["runtime"]["shard_target_mb"] = 600
    raw2["runtime"]["shard_max_mb"] = 512
    bad_shard.write_text(yaml.safe_dump(raw2), encoding="utf-8")
    with pytest.raises(ValueError, match="shard_max_mb"):
        load_config(bad_shard)

    # setup_and_cache_models(download=False) must NEVER overwrite existing models_manifest.json
    cfg_m = load_config(ROOT / "config.yaml")
    cfg_m.env.state_dir = tmp_path / "state_check_only"
    orig_rm = ResolvedModel("flux2_vae", "local/vae", "rev", "vae", "/local/cached/vae")
    orig_mf = ModelsManifest(flux2_vae=orig_rm, text_encoder=orig_rm, dino=orig_rm)
    orig_mf.save(cfg_m.models_manifest_path)
    monkeypatch.setattr(
        models_mod,
        "_resolve_and_download_role",
        lambda *_a, **_kw: ResolvedModel("x", "remote/id", "r", None, "remote/id"),
    )
    models_mod.setup_and_cache_models(cfg_m, download=False)
    assert ModelsManifest.load(cfg_m.models_manifest_path) == orig_mf

    # prepare_static_xla_text_inputs enforces max_text_len truncation when static_text_len > max
    pre_wide = {
        "input_ids": torch.arange(1, 129, dtype=torch.long).unsqueeze(0),
        "attention_mask": torch.ones((1, 128), dtype=torch.long),
    }

    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 0

    xla_batch = dev_mod.prepare_static_xla_text_inputs(
        prompts=["hello"],
        tokenizer=_DummyTok(),
        target_bs=2,
        max_text_len=64,
        static_text_len=128,
        pretokenized=pre_wide,
    )
    assert xla_batch.input_ids.shape == (2, 128)
    assert int(xla_batch.real_attention_mask_np[0].sum()) == 64
    assert int(xla_batch.attention_mask_xla[0, 64:].sum().item()) == 0


def test_gpu_pacing_config_and_smooth_pacer_downlink_uplink_and_fast_bypass(
    tmp_path: Path,
) -> None:
    """Verify gpu_pacing config validation and _SmoothGPUPacer across fast/slow/uplink modes."""
    import yaml

    cfg_srv = load_config(ROOT / "config_server_10m.yaml")
    assert cfg_srv.runtime.gpu_pacing_enabled is True
    assert cfg_srv.runtime.gpu_pacing_period_sec == pytest.approx(0.25)
    assert cfg_srv.runtime.gpu_pacing_min_batch_size == 1

    bad_period = tmp_path / "bad_pacing_period.yaml"
    raw = yaml.safe_load((ROOT / "config_server_10m.yaml").read_text(encoding="utf-8"))
    raw["runtime"]["gpu_pacing_period_sec"] = 0.0
    bad_period.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="gpu_pacing_period_sec"):
        load_config(bad_period)

    bad_min_bs = tmp_path / "bad_pacing_min_bs.yaml"
    raw2 = yaml.safe_load((ROOT / "config_server_10m.yaml").read_text(encoding="utf-8"))
    raw2["runtime"]["gpu_pacing_min_batch_size"] = 0
    bad_min_bs.write_text(yaml.safe_dump(raw2), encoding="utf-8")
    with pytest.raises(ValueError, match="gpu_pacing_min_batch_size"):
        load_config(bad_min_bs)

    # 1) Fast network: healthy buffers keep pacer inactive -> full target_bs & zero sleep.
    now = [0.0]
    sleeps: list[float] = []

    def _clock() -> float:
        return now[0]

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    stop_ev = threading.Event()
    pacer_fast = _SmoothGPUPacer(
        enabled=True,
        target_period_sec=0.25,
        min_sub_batch_size=1,
        max_buffered_items=192,
        prefetch_queue_maxsize=192,
        upload_queue_maxsize=6,
        clock_fn=_clock,
        sleep_fn=_sleep,
    )
    ing = 0
    for _ in range(10):
        now[0] += 0.30
        ing += 16
        pacer_fast.observe(
            ingested_items=ing,
            producer_q_items=150,
            assembler_buf_items=120,
            ready_q_items=64,
            ready_q_batches=4,
            ready_q_maxsize=6,
            producer_eof=False,
            upload_q_size=0,
            upload_rate_sps=None,
            target_bs=16,
        )
        assert not pacer_fast.is_active
        assert pacer_fast.choose_sub_batch_size(512, 16, 16) == 16
        pacer_fast.wait_for_slot(stop_ev)
        pacer_fast.record_chunk_done(512, 16, now[0], now[0] + 0.29, 16)
    assert sleeps == []

    # 2) Slow downlink (12 img/s vs ~55 img/s GPU) with a 4s blackout + recovery burst:
    #    pacer must slice into small micro-batches (~4 Hz), maintain steady spacing, and
    #    absorb the blackout using buffered cushion without dropping to 0 or bursting to 16.
    now[0] = 0.0
    sleeps.clear()
    pacer_slow = _SmoothGPUPacer(
        enabled=True,
        target_period_sec=0.25,
        min_sub_batch_size=1,
        max_buffered_items=192,
        prefetch_queue_maxsize=192,
        upload_queue_maxsize=6,
        clock_fn=_clock,
        sleep_fn=_sleep,
    )
    # Seed initial GPU speed (~55 img/s)
    pacer_slow.record_chunk_done(512, 16, 0.0, 0.29, 16)
    now[0] = 0.29

    buf_avail = 80.0
    ing_f = 80.0
    last_sim_t = now[0]
    chunk_starts: list[float] = []
    chosen_sizes: list[int] = []

    def _advance_network(t_target: float) -> None:
        nonlocal buf_avail, ing_f, last_sim_t
        if t_target <= last_sim_t:
            return
        # Steady 12 img/s, complete blackout on [10s, 14s], burst 36 img/s on [14s, 16s].
        step = 0.05
        t_cur = last_sim_t
        while t_cur < t_target:
            dt_s = min(step, t_target - t_cur)
            if 10.0 <= t_cur < 14.0:
                rate = 0.0
            elif 14.0 <= t_cur < 16.0:
                rate = 36.0
            else:
                rate = 12.0
            arr = rate * dt_s
            ing_f += arr
            buf_avail = min(192.0, buf_avail + arr)
            t_cur += dt_s
        last_sim_t = t_target

    for _ in range(70):
        if now[0] >= 20.0:
            break
        _advance_network(now[0])
        pacer_slow.observe(
            ingested_items=int(ing_f),
            producer_q_items=0,
            assembler_buf_items=int(buf_avail),
            ready_q_items=0,
            ready_q_batches=1 if buf_avail >= 16 else 0,
            ready_q_maxsize=6,
            producer_eof=False,
            upload_q_size=0,
            upload_rate_sps=None,
            target_bs=16,
        )
        sub_n = pacer_slow.choose_sub_batch_size(512, 16, 16)
        pacer_slow.wait_for_slot(stop_ev)
        _advance_network(now[0])
        t_s = now[0]
        t_exec = 0.025 + 0.018 * sub_n  # realistic RTX 5060 Ti eager/compiled scaling
        now[0] += t_exec
        buf_avail = max(0.0, buf_avail - sub_n)
        pacer_slow.record_chunk_done(512, sub_n, t_s, now[0], 16)
        chunk_starts.append(t_s)
        chosen_sizes.append(sub_n)

    assert pacer_slow.is_active
    assert buf_avail > 0.0  # Cushion absorbed the 4-second complete blackout
    steady_sizes = chosen_sizes[5:]
    assert max(steady_sizes) <= 8  # Never burst back to full bs=16 spikes
    assert min(steady_sizes) <= 4
    gaps = [chunk_starts[i + 1] - chunk_starts[i] for i in range(5, len(chunk_starts) - 1)]
    assert len(gaps) >= 20
    assert max(gaps) < 0.70  # High-frequency smooth cadence (no multi-second 0% valleys)
    assert min(gaps) >= 0.10

    # Sustained fast network recovery (>= 2s high fill) must disengage pacer back to full speed.
    for _ in range(40):
        now[0] += 0.25
        ing_f += 20.0
        pacer_slow.observe(
            ingested_items=int(ing_f),
            producer_q_items=160,
            assembler_buf_items=120,
            ready_q_items=64,
            ready_q_batches=4,
            ready_q_maxsize=6,
            producer_eof=False,
            upload_q_size=0,
            upload_rate_sps=None,
            target_bs=16,
        )
    assert not pacer_slow.is_active
    assert pacer_slow.choose_sub_batch_size(512, 16, 16) == 16

    # 3) Slow uplink: even with full download buffer, rising upload_q engages smooth throttling.
    pacer_up = _SmoothGPUPacer(
        enabled=True,
        target_period_sec=0.25,
        min_sub_batch_size=1,
        max_buffered_items=192,
        prefetch_queue_maxsize=192,
        upload_queue_maxsize=6,
        clock_fn=_clock,
        sleep_fn=_sleep,
    )
    now[0] += 0.5
    pacer_up.observe(
        ingested_items=1000,
        producer_q_items=160,
        assembler_buf_items=140,
        ready_q_items=64,
        ready_q_batches=4,
        ready_q_maxsize=6,
        producer_eof=False,
        upload_q_size=4,
        upload_rate_sps=12.0,
        target_bs=16,
    )
    assert pacer_up.is_active
    assert pacer_up.target_rate is not None
    assert pacer_up.target_rate < 12.0  # Proportional brake below upload rate at 4/6 fill
    assert pacer_up.choose_sub_batch_size(512, 16, 16) in (1, 2, 4)

    # 4) Cold start from EMPTY buffers on fast networks (RTX 5060 Ti / A100 / G4):
    #    pacer MUST stay inactive with zero sleeps and 100% full target_bs.
    for target_bs, max_buf, net_rate, gpu_rate in (
        (16, 192, 55.0, 55.0),
        (48, 576, 180.0, 120.0),
        (96, 1536, 300.0, 220.0),
    ):
        now[0] = 0.0
        sleeps.clear()
        p_cold = _SmoothGPUPacer(
            enabled=True,
            target_period_sec=0.25,
            min_sub_batch_size=1,
            max_buffered_items=max_buf,
            prefetch_queue_maxsize=max_buf,
            upload_queue_maxsize=6,
            clock_fn=_clock,
            sleep_fn=_sleep,
        )
        cold_buf = 0.0
        cold_ing = 0.0
        for _ in range(35):
            dt_step = target_bs / gpu_rate
            arr = net_rate * dt_step
            cold_ing += arr
            cold_buf = min(float(max_buf * 2), cold_buf + arr)
            now[0] += dt_step
            ready_b = min(6, int(cold_buf // target_bs))
            p_cold.observe(
                ingested_items=int(cold_ing),
                producer_q_items=int(max(0.0, cold_buf - max_buf)),
                assembler_buf_items=int(min(cold_buf, max_buf)),
                ready_q_items=ready_b * target_bs,
                ready_q_batches=ready_b,
                ready_q_maxsize=6,
                producer_eof=False,
                upload_q_size=0,
                upload_rate_sps=None,
                target_bs=target_bs,
            )
            assert not p_cold.is_active
            assert p_cold.choose_sub_batch_size(512, target_bs, target_bs) == target_bs
            p_cold.record_chunk_done(512, target_bs, now[0] - dt_step, now[0], target_bs)
            cold_buf = max(0.0, cold_buf - target_bs)
        assert sleeps == []

    # 5) Duty-cycle protection + hysteresis stability + compile-outlier immunity.
    now[0] = 0.0
    pacer_duty = _SmoothGPUPacer(
        enabled=True,
        target_period_sec=0.25,
        min_sub_batch_size=1,
        max_buffered_items=64,
        prefetch_queue_maxsize=64,
        upload_queue_maxsize=6,
        clock_fn=_clock,
        sleep_fn=_sleep,
    )
    pacer_duty.record_chunk_done(512, 16, 0.0, 0.29, 16)
    now[0] = 0.30
    pacer_duty.on_queue_empty(
        ingested_items=20,
        producer_q_items=0,
        assembler_buf_items=32,
        ready_q_items=0,
        ready_q_batches=0,
        ready_q_maxsize=6,
        producer_eof=False,
        upload_q_size=0,
        upload_rate_sps=None,
        target_bs=16,
    )
    assert pacer_duty.is_active
    pacer_duty._target_rate = 10.0  # ideal = 2.5 -> bs=2
    first_bs = pacer_duty.choose_sub_batch_size(512, 16, 16)
    assert first_bs == 2
    # Simulate a 20s torch.compile warmup outlier: must NOT poison duty or GPU rate.
    pacer_duty.record_chunk_done(512, first_bs, now[0], now[0] + 20.0, 16)
    assert pacer_duty._duty_ewma_by_tier.get(512) is None
    now[0] += 20.0
    # Sustained high duty at bs=2 promotes to bs=4, and hysteresis floor prevents 2<->4 chatter.
    history_bs: list[int] = []
    for _ in range(25):
        cur_bs = pacer_duty.choose_sub_batch_size(512, 16, 16)
        history_bs.append(cur_bs)
        t0_d = now[0]
        t_exec_d = 0.13 + 0.025 * cur_bs  # high duty at bs=2 (90%), comfortable at bs=4 (58%)
        now[0] += max(t_exec_d, cur_bs / 10.0)
        pacer_duty.record_chunk_done(512, cur_bs, t0_d, t0_d + t_exec_d, 16)
    assert max(history_bs) >= 4
    transitions = sum(1 for a, b in zip(history_bs, history_bs[1:], strict=False) if a != b)
    assert transitions <= 2  # Stable promoted size, zero limit-cycle oscillation

    # 6) _slice_ready_batch trims trailing zero-pad columns on sliced pretokenized tensors.
    from fp8_pipeline.orchestrator import _ReadyBatch, _slice_ready_batch

    ids_pad = torch.zeros((4, 128), dtype=torch.long)
    mask_pad = torch.zeros((4, 128), dtype=torch.long)
    ids_pad[0, :18] = 7
    mask_pad[0, :18] = 1
    ids_pad[1, :24] = 9
    mask_pad[1, :24] = 1
    ids_pad[2, :120] = 5
    mask_pad[2, :120] = 1
    ids_pad[3, :110] = 6
    mask_pad[3, :110] = 1
    dummy_items = [object() for _ in range(4)]
    rb = _ReadyBatch(
        res_tier=1024,
        items=dummy_items,  # type: ignore[arg-type]
        rgb_arr=np.zeros((4, 64, 64, 3), dtype=np.uint8),
        pinned_tensor=None,
        prompts=["a", "b", "c", "d"],
        max_text_len=128,
        pretokenized={"input_ids": ids_pad, "attention_mask": mask_pad},
        bucket_hw=(64, 64),
    )
    sub_rb = _slice_ready_batch(rb, 0, 2)
    assert sub_rb.pretokenized is not None
    assert tuple(sub_rb.pretokenized["input_ids"].shape) == (2, 24)
    assert tuple(sub_rb.pretokenized["attention_mask"].shape) == (2, 24)

    # 7) Re-engaging after disengage clears stale duty_floor, falling rate relaxes duty_floor,
    #    and make_stage_pacer spreads sleep across ~26 fine-grained micro-pauses (~100 Hz).
    pacer_duty._duty_floor_bs_by_tier[512] = 8
    pacer_duty._duty_floor_t_by_tier[512] = now[0]
    pacer_duty._duty_ewma_by_tier[512] = 0.68
    pacer_duty._sub_bs_by_tier[512] = 8
    pacer_duty._target_rate = 10.0  # ideal=2.5 <= 0.45*8 -> must step down 8->4
    now[0] += 6.0
    assert pacer_duty.choose_sub_batch_size(512, 16, 16) == 4

    sleeps.clear()
    sync_calls = [0]
    t_stage_0 = now[0]
    stage_fn, get_slept = pacer_duty.make_stage_pacer(
        chunk_n=2,
        encode_dino=True,
        stop_event=stop_ev,
        cuda_sync_fn=lambda: sync_calls.__setitem__(0, sync_calls[0] + 1),
    )
    assert stage_fn is not None
    # Simulate 26 weighted stages (total weight 28.1) each taking 2ms GPU compute (~52ms total)
    # inside a 200ms budget (2 items @ 10 img/s) -> each micro-pause must be ~5-10ms, never 150ms!
    stage_weights = [0.5] + [1.2] * 4 + [0.8] + [1.2] * 4 + [0.8] + [1.0] * 4 + [0.6]
    stage_weights += [0.8, 0.8, 0.6, 0.6, 0.6, 0.4, 2.0, 1.5, 1.5, 1.5, 1.5]
    for w in stage_weights:
        now[0] += 0.002  # 2ms GPU kernel burst
        stage_fn(w)
    total_wall = now[0] - t_stage_0
    assert sync_calls[0] == len(stage_weights)
    assert total_wall == pytest.approx(0.200, abs=0.01)
    assert get_slept() == pytest.approx(0.200 - 0.002 * len(stage_weights), abs=0.01)
    assert max(sleeps) <= 0.020  # Every individual sleep is <= 20ms (no 150ms thermal shock!)

    pacer_duty._duty_floor_bs_by_tier[512] = 8
    pacer_duty._disengage()
    assert pacer_duty._duty_floor_bs_by_tier == {}
    assert pacer_duty._sub_bs_by_tier == {}

    # 8) UnifiedFP8Encoder splits eager large partial batches (b=15, target_bs=16) to 8+7,
    #    releases OOM frame locals before retry, and keeps sticky effective_bs on partial OOM.
    import weakref

    enc_guard = object.__new__(UnifiedFP8Encoder)
    enc_guard.cfg = cfg_srv
    enc_guard.device = "cuda"
    enc_guard.backend = "cuda"
    enc_guard.torch_device = torch.device("cpu")
    enc_guard.vae_compiled = True
    enc_guard.save_dino_1024 = False
    enc_guard._effective_bs_512 = 16
    enc_guard._effective_bs_1024 = 4
    seen_micro_bs: list[int] = []

    def _fake_micro(rgb_batch_u8: np.ndarray, **_kw: Any) -> list[EncodedBatchItem]:
        n = int(rgb_batch_u8.shape[0])
        seen_micro_bs.append(n)
        return [
            EncodedBatchItem(
                latent=quantize_fp8_e4m3fn(torch.zeros(32, 8, 8)),
                dino_pca=None,
                text_emb=quantize_fp8_e4m3fn(torch.zeros(1, 16)),
                caption_len=1,
            )
            for _ in range(n)
        ]

    enc_guard._encode_microbatch_once = _fake_micro  # type: ignore[method-assign]
    out_15 = enc_guard.encode_batch(
        rgb_batch_u8=np.zeros((15, 64, 64, 3), dtype=np.uint8),
        prompts=["p"] * 15,
        resolution_tier=512,
        max_text_len=16,
        encode_dino=False,
    )
    assert len(out_15) == 15
    assert seen_micro_bs == [8, 7]

    # Partial-batch OOM (b=8 when target_bs=16) must free failed-frame locals before retry
    # and must NOT downgrade sticky _effective_bs_512 from 16 -> 4.
    enc_guard.device = "cpu"
    enc_guard.backend = "cpu"
    enc_guard.vae_compiled = False
    leaked_ref: list[Any] = []
    oom_retry_alive: list[bool] = []

    class _SentinelObj:
        pass

    def _oom_once_then_ok(rgb_batch_u8: np.ndarray, **_kw: Any) -> list[EncodedBatchItem]:
        n = int(rgb_batch_u8.shape[0])
        if n == 8:
            local_gpu_sentinel = _SentinelObj()
            leaked_ref.append(weakref.ref(local_gpu_sentinel))
            raise RuntimeError("CUDA out of memory")
        oom_retry_alive.append(leaked_ref[0]() is not None)
        return _fake_micro(rgb_batch_u8)

    enc_guard._encode_microbatch_once = _oom_once_then_ok  # type: ignore[method-assign]
    out_8_partial = enc_guard.encode_batch(
        rgb_batch_u8=np.zeros((8, 64, 64, 3), dtype=np.uint8),
        prompts=["p"] * 8,
        resolution_tier=512,
        max_text_len=16,
        encode_dino=False,
    )
    assert len(out_8_partial) == 8
    assert oom_retry_alive == [False, False]  # Failed-frame locals freed BEFORE retry
    assert enc_guard.effective_batch_size(512) == 16  # Sticky compiled target_bs preserved


def test_batch_assembler_starvation_flush_and_upload_busy_rate(tmp_path: Path) -> None:
    """Verify starvation flush prevents multi-bucket stalls and upload busy-clock ignores idle."""

    def _mk_item(uid: str, bh: int, bw: int) -> _MicroBucketItem:
        raw = RawStreamSample(
            sample_uid=uid,
            orig_id=uid,
            source="src",
            pool="base",
            raw_bytes=b"",
            width=bw,
            height=bh,
            rating="general",
            year=2026,
            quality_tag="",
            original_caption="cap",
            formatted_caption_512="cap",
        )
        return _MicroBucketItem(
            sample=raw,
            resolution_tier=512,
            bucket_hw=(bh, bw),
            rgb_u8=np.zeros((bh, bw, 3), dtype=np.uint8),
            prompt="cap",
            max_text_len=16,
        )

    class _ManualProducer:
        def __init__(self) -> None:
            self.queue: queue.Queue[Any] = queue.Queue()

        def check_error(self) -> None:
            return None

    prod = _ManualProducer()
    stop_ev = threading.Event()
    assembler = _BatchAssembler(
        producer=prod,  # type: ignore[arg-type]
        get_target_bs=lambda _r: 16,
        max_buffered_rgb_items=64,
        stop_event=stop_ev,
        flush_tail_on_shutdown=False,
        use_pinned=False,
        enable_starvation_flush=True,
        starvation_flush_sec=0.08,
    )
    try:
        # Push 3 items in bucket A and 2 items in bucket B (neither reaches target_bs=16).
        for i in range(3):
            prod.queue.put([_mk_item(f"a{i}", 64, 64)])
        for i in range(2):
            prod.queue.put([_mk_item(f"b{i}", 32, 96)])

        # Starvation flush must emit the largest bucket (3 items) without waiting for EOF or bs=16.
        got = assembler.ready_queue.get(timeout=2.0)
        assert got is not None
        assert len(got.items) == 3
        assert got.bucket_hw == (64, 64)
        assembler.on_ready_popped(len(got.items))
        assembler.release_batch_buffer(got)

        got2 = assembler.ready_queue.get(timeout=2.0)
        assert got2 is not None
        assert len(got2.items) == 2
        assert got2.bucket_hw == (32, 96)
        assembler.on_ready_popped(len(got2.items))
        assembler.release_batch_buffer(got2)
        assert assembler.ready_rgb_count == 0
    finally:
        prod.queue.put(None)
        assembler.stop_and_join()

    # Verify _AsyncUploadWorker.upload_rate_samples_per_sec uses active upload time only.
    cfg = load_config(ROOT / "config.yaml")
    cfg.env.state_dir = tmp_path / "up_rate_state"
    cfg.env.state_dir.mkdir(parents=True, exist_ok=True)
    clk = [100.0]

    class _FakeUp:
        def upload_shard_and_metadata(self, **kwargs: Any) -> tuple[str, str]:
            clk[0] += 10.0  # each shard takes 10s of active upload time
            return f"remote/{kwargs['shard_name']}", f"remote/{kwargs['metadata_part_name']}"

    reports: list[Any] = []
    with PipelineStateDB(cfg.state_db_path) as db:
        worker = _AsyncUploadWorker(
            cfg,
            db,
            _FakeUp(),  # type: ignore[arg-type]
            reports,
            sync_state=False,
            upload_workers=1,
            upload_queue_size=4,
            clock_fn=lambda: clk[0],
        )
        assert worker.upload_rate_samples_per_sec is None

        def _make_job(idx: int, n_samp: int) -> ShardUploadJob:
            samples = [
                EncodedSample(
                    sample_uid=f"s_{idx}_{i}",
                    sample_key=f"k_{idx}_{i}",
                    orig_id=f"{idx}_{i}",
                    source="src",
                    pool="base",
                    resolution_tier=512,
                    bucket_hw=(64, 64),
                    rating="g",
                    year=2026,
                    quality_tag="",
                    original_caption="c",
                    formatted_caption="c",
                    caption_len=1,
                    latent=quantize_fp8_e4m3fn(torch.zeros(32, 8, 8)),
                    dino_pca=quantize_fp8_e4m3fn(torch.zeros(4, 4, 64)),
                    text_emb=quantize_fp8_e4m3fn(torch.zeros(1, 1024)),
                )
                for i in range(n_samp)
            ]
            return ShardUploadJob(
                raw_samples=samples,
                shard_name=f"base_512px_{idx:06d}.tar",
                metadata_part_name=f"part_{idx:06d}.parquet",
                pool="base",
                resolution_tier=512,
            )

        worker.submit(_make_job(0, 100))
        worker._queue.join()
        rate1 = worker.upload_rate_samples_per_sec
        assert rate1 is not None
        assert rate1 == pytest.approx(10.0, rel=0.05)

        # Advance idle wall clock by 500s with zero active uploads: busy rate must NOT collapse.
        clk[0] += 500.0
        rate_after_idle = worker.upload_rate_samples_per_sec
        assert rate_after_idle == pytest.approx(10.0, rel=0.05)
        worker.join_and_close()


@pytest.mark.parametrize("pipelined_mode", [False, True])
def test_orchestrator_smooth_gpu_pacing_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pipelined_mode: bool
) -> None:
    """Verify run_streaming_pipeline slices batches smoothly on a slow stream without data loss."""
    from fp8_pipeline import orchestrator as orch_mod

    cfg = load_config(ROOT / "config_server_10m.yaml")
    cfg.env.state_dir = tmp_path / f"pace_e2e_{int(pipelined_mode)}"
    cfg.env.state_dir.mkdir(parents=True, exist_ok=True)
    cfg.runtime.batch_size_512 = 8
    cfg.runtime.max_buffered_rgb_items = 32
    cfg.runtime.prefetch_queue_size = 32
    cfg.runtime.decode_workers = 2
    cfg.runtime.upload_workers = 1
    cfg.runtime.shard_min_mb = 1
    cfg.runtime.shard_target_mb = 1
    cfg.runtime.shard_max_mb = 4
    cfg.runtime.gpu_pacing_enabled = True
    cfg.runtime.gpu_pacing_period_sec = 0.08
    cfg.runtime.gpu_pacing_min_batch_size = 1

    pca = FrozenDinoPCA(
        mean=torch.zeros(384, dtype=torch.float32),
        components=torch.eye(64, 384, dtype=torch.float32),
        explained_variance_ratio=torch.full((64,), 1.0 / 64.0, dtype=torch.float32),
        d_in=384,
        d_out=64,
        n_images=100,
        n_patches=6400,
        model_id="test/dino",
    )
    pca.save(cfg.pca_path)

    # Activate CUDA pacing path without requiring a physical GPU in unit tests.
    monkeypatch.setattr(orch_mod, "resolve_backend_name", lambda **_kw: "cuda")
    monkeypatch.setattr(
        orch_mod,
        "resolve_accelerator",
        lambda **_kw: ("cuda", torch.device("cpu")),
    )

    seen_batch_sizes: list[int] = []

    def _encode_items(rgb_batch_u8: np.ndarray) -> list[EncodedBatchItem]:
        b = int(rgb_batch_u8.shape[0])
        seen_batch_sizes.append(b)
        return [
            EncodedBatchItem(
                latent=quantize_fp8_e4m3fn(torch.zeros(32, 8, 8)),
                dino_pca=quantize_fp8_e4m3fn(torch.zeros(4, 4, 64)),
                text_emb=quantize_fp8_e4m3fn(torch.zeros(2, 1024)),
                caption_len=2,
            )
            for _ in range(b)
        ]

    class _SyncEnc:
        device = "cpu"

        def effective_batch_size(self, res: int) -> int:
            return 8 if res == 512 else 2

        def encode_batch(self, rgb_batch_u8: np.ndarray, **_kw: Any) -> list[EncodedBatchItem]:
            return _encode_items(rgb_batch_u8)

        def peak_vram_gb(self) -> float:
            return 0.0

    class _PipelinedEnc(_SyncEnc):
        max_in_flight = 2

        def submit_batch(self, rgb_batch_u8: np.ndarray, **_kw: Any) -> list[EncodedBatchItem]:
            return _encode_items(rgb_batch_u8)

        def collect_batch(self, handle: list[EncodedBatchItem]) -> list[EncodedBatchItem]:
            return handle

    # Prepare one valid 512x512 JPEG in RAM and trickle 20 copies slowly (~25 img/s).
    buf = io.BytesIO()
    Image.new("RGB", (512, 512), color=(42, 84, 126)).save(buf, format="JPEG")
    jpg_bytes = buf.getvalue()

    def _slow_stream() -> Any:
        for idx in range(28):
            if idx >= 8:
                time.sleep(0.06)
            yield RawStreamSample(
                sample_uid=f"slow_{idx}",
                orig_id=f"{idx}",
                source="test_slow",
                pool="base",
                raw_bytes=jpg_bytes,
                width=512,
                height=512,
                rating="general",
                year=2026,
                quality_tag="",
                original_caption="a test caption",
                formatted_caption_512="a test caption",
            )

    enc = _PipelinedEnc() if pipelined_mode else _SyncEnc()
    summary = run_streaming_pipeline(
        cfg=cfg,
        pool="base",
        local_only=True,
        sync_state=False,
        encoder_override=enc,
        stream_override=_slow_stream(),
    )
    assert summary.samples_encoded_512 == 28
    assert sum(seen_batch_sizes) == 28
    assert any(bs < 8 for bs in seen_batch_sizes)


def test_booru_tar_byte_cursor_binary_search_and_crash_safe_resume(tmp_path: Path) -> None:
    """Verify state.db archive byte cursors, HTTP Range binary search, and lossless tar resume."""
    from fp8_pipeline import sources as src_mod

    # 1) PipelineStateDB atomic archive_cursors save (monotonic max) + prune on completion.
    db_path = tmp_path / "cursor_state.db"
    with PipelineStateDB(db_path) as db:
        assert db.get_archive_cursors("base", "danbooru2026") == {}
        db.commit_uploaded_shard(
            shard_name="base_512px_000000.tar",
            pool="base",
            resolution_tier=512,
            remote_path="r/0.tar",
            metadata_remote_path="r/part_000000.parquet",
            num_samples=1,
            size_bytes=1024,
            metadata_size_bytes=128,
            sha256="aa",
            sample_records=[("base:danbooru2026:1001", "1001", "danbooru2026", "base")],
            archive_cursors={("base", "danbooru2026", "original/data-0001.tar"): 8192},
        )
        assert db.get_archive_cursors("base", "danbooru2026") == {
            "original/data-0001.tar": 8192,
        }
        # Smaller offset must NOT regress saved cursor; completion prunes it cleanly.
        db.commit_uploaded_shard(
            shard_name="base_512px_000001.tar",
            pool="base",
            resolution_tier=512,
            remote_path="r/1.tar",
            metadata_remote_path="r/part_000001.parquet",
            num_samples=1,
            size_bytes=1024,
            metadata_size_bytes=128,
            sha256="bb",
            sample_records=[("base:danbooru2026:2001", "2001", "danbooru2026", "base")],
            archive_cursors={("base", "danbooru2026", "original/data-0001.tar"): 4096},
        )
        assert db.get_archive_cursors("base", "danbooru2026")["original/data-0001.tar"] == 8192
        db.commit_uploaded_shard(
            shard_name="base_512px_000002.tar",
            pool="base",
            resolution_tier=512,
            remote_path="r/2.tar",
            metadata_remote_path="r/part_000002.parquet",
            num_samples=1,
            size_bytes=1024,
            metadata_size_bytes=128,
            sha256="cc",
            sample_records=[("base:danbooru2026:3001", "3001", "danbooru2026", "base")],
            completed_archives=[("base", "danbooru2026", "original/data-0001.tar")],
            archive_cursors={("base", "danbooru2026", "original/data-0001.tar"): 16384},
        )
        assert db.get_archive_cursors("base", "danbooru2026") == {}

    # 2) Build a realistic 120-member sorted USTAR tar (~2.5 MB) and verify Range binary search.
    img_buf = io.BytesIO()
    Image.new("RGB", (512, 512), color=(20, 40, 60)).save(img_buf, format="JPEG", quality=95)
    jpg_data = img_buf.getvalue()
    # Pad payload to ~20 KB so tar spans multiple 64 KB windows cleanly.
    payload = jpg_data + (b"\x00" * max(0, 20_480 - len(jpg_data)))

    tar_bio = io.BytesIO()
    member_offsets: dict[int, int] = {}
    pids_sorted = [1000 * i + 431 for i in range(1, 121)]
    with tarfile.open(fileobj=tar_bio, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for pid in pids_sorted:
            info = tarfile.TarInfo(name=f"{pid}.jpg")
            info.size = len(payload)
            member_offsets[pid] = tar_bio.tell()
            tf.addfile(info, io.BytesIO(payload))
    tar_bytes = tar_bio.getvalue()
    total_sz = len(tar_bytes)

    probes_called: list[tuple[int, int]] = []

    def _fake_range_fetch(start: int, end: int) -> tuple[bytes, int | None]:
        probes_called.append((start, end))
        return tar_bytes[start : end + 1], total_sz

    cfg = load_config(ROOT / "config_server_10m.yaml")
    target_pid = pids_sorted[95]  # 80% through the archive
    probed_off, probed_pid = src_mod._probe_booru_tar_start_offset(
        repo_id="nyanko-devs/danbooru2026",
        tar_rel="original/data-0431.tar",
        seek_target_pid=target_pid,
        hf_token=None,
        http_cfg=cfg.http_stream,
        range_fetch_fn=_fake_range_fetch,
        min_archive_bytes=1024,
        probe_window_bytes=65_536,
        stop_span_bytes=65_536,
        max_probes=7,
    )
    assert probed_off > int(total_sz * 0.65)
    assert probed_off == member_offsets[probed_pid]  # Exact verified 512-byte header boundary
    assert probed_pid is not None and probed_pid < target_pid
    assert len(probes_called) <= 8

    # Streaming tarfile directly from `probed_off` must yield target_pid and all remaining PIDs.
    resumed_pids: list[int] = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes[probed_off:]), mode="r|") as tf_res:
        for m in tf_res:
            resumed_pids.append(int(Path(m.name).stem))
    assert resumed_pids[0] == probed_pid
    assert target_pid in resumed_pids
    assert resumed_pids[-1] == pids_sorted[-1]

    # Unsorted archive must abort binary search safely and fall back to offset 0.
    unsorted_bio = io.BytesIO()
    with tarfile.open(fileobj=unsorted_bio, mode="w", format=tarfile.USTAR_FORMAT) as tf_u:
        for pid in reversed(pids_sorted[:40]):
            info = tarfile.TarInfo(name=f"{pid}.jpg")
            info.size = len(payload)
            tf_u.addfile(info, io.BytesIO(payload))
    u_bytes = unsorted_bio.getvalue()
    u_off, u_pid = src_mod._probe_booru_tar_start_offset(
        repo_id="nyanko-devs/danbooru2026",
        tar_rel="original/data-0431.tar",
        seek_target_pid=pids_sorted[25],
        hf_token=None,
        http_cfg=cfg.http_stream,
        range_fetch_fn=lambda s, e: (u_bytes[s : e + 1], len(u_bytes)),
        min_archive_bytes=1024,
        probe_window_bytes=65_536,
        stop_span_bytes=32_768,
        max_probes=7,
    )
    assert (u_off, u_pid) == (0, None)

    # 3) _stream_booru_bucket_archive resumes at exact start_offset, reports absolute offsets,
    #    and falls back to byte 0 cleanly if start_offset points to corrupt non-tar bytes.
    orig_open = src_mod.open_hf_resumable_stream
    opened_offsets: list[int] = []

    def _mock_open(
        repo_id: str,
        filename: str,
        hf_token: str | None,
        http_cfg: Any,
        stop_event: Any = None,
        start_offset: int = 0,
    ) -> io.BytesIO:
        opened_offsets.append(start_offset)
        return io.BytesIO(tar_bytes[start_offset:])

    src_mod.open_hf_resumable_stream = _mock_open  # type: ignore[assignment]
    try:
        wanted = {
            pid: BooruRecord(
                post_id=pid,
                source="danbooru2026",
                score=100,
                fav_count=50,
                rating="g",
                year=2025,
                width=512,
                height=512,
                file_size=len(payload),
                tags_general=["1girl"],
                tags_character=[],
                tags_artist=[],
                quality_tag="masterpiece",
            )
            for pid in pids_sorted[100:]
        }
        start_at = member_offsets[pids_sorted[100]]
        cfg.filters.min_file_bytes = 100
        streamed = list(
            src_mod._stream_booru_bucket_archive(
                repo_id="nyanko-devs/danbooru2026",
                tar_rel="original/data-0431.tar",
                bucket=431,
                wanted_map=wanted,
                source_name="danbooru2026",
                pool="base",
                cfg=cfg,
                min_short_side=512,
                max_text_len_512=64,
                max_text_len_1024=128,
                tok_counter=lambda s: len(s.split()),
                seed=42,
                defer_decode=True,
                start_offset=start_at,
            )
        )
        assert opened_offsets == [start_at]
        assert [int(s.orig_id) for s in streamed] == pids_sorted[100:]
        assert streamed[0].archive_offset == start_at
        assert streamed[1].archive_offset == member_offsets[pids_sorted[101]]
        assert streamed[0].archive_next_offset == member_offsets[pids_sorted[101]]

        # Corrupt non-header offset must trigger automatic fallback to byte 0 without losing data.
        opened_offsets.clear()
        streamed_fb = list(
            src_mod._stream_booru_bucket_archive(
                repo_id="nyanko-devs/danbooru2026",
                tar_rel="original/data-0431.tar",
                bucket=431,
                wanted_map={pids_sorted[119]: wanted[pids_sorted[119]]},
                source_name="danbooru2026",
                pool="base",
                cfg=cfg,
                min_short_side=512,
                max_text_len_512=64,
                max_text_len_1024=128,
                tok_counter=lambda s: len(s.split()),
                seed=42,
                defer_decode=True,
                start_offset=start_at + 17,  # misaligned corrupt offset
            )
        )
        assert opened_offsets == [start_at + 17, 0]
        assert [int(s.orig_id) for s in streamed_fb] == [pids_sorted[119]]

        # Stale offset landing on zero-block EOF (0 tar entries) must fall back to byte 0.
        opened_offsets.clear()
        zero_eof_off = len(tar_bytes) - 1024
        streamed_zero = list(
            src_mod._stream_booru_bucket_archive(
                repo_id="nyanko-devs/danbooru2026",
                tar_rel="original/data-0431.tar",
                bucket=431,
                wanted_map={pids_sorted[119]: wanted[pids_sorted[119]]},
                source_name="danbooru2026",
                pool="base",
                cfg=cfg,
                min_short_side=512,
                max_text_len_512=64,
                max_text_len_1024=128,
                tok_counter=lambda s: len(s.split()),
                seed=42,
                defer_decode=True,
                start_offset=zero_eof_off,
            )
        )
        assert opened_offsets == [zero_eof_off, 0]
        assert [int(s.orig_id) for s in streamed_zero] == [pids_sorted[119]]

        # HTTP Range rejection (e.g. server returns 200 -> HTTPError) must fall back to byte 0.
        import requests

        opened_offsets.clear()

        def _mock_open_reject_range(
            repo_id: str,
            filename: str,
            hf_token: str | None,
            http_cfg: Any,
            stop_event: Any = None,
            start_offset: int = 0,
        ) -> io.BytesIO:
            opened_offsets.append(start_offset)
            if start_offset > 0:
                raise requests.HTTPError("Expected HTTP 206, got 200")
            return io.BytesIO(tar_bytes)

        src_mod.open_hf_resumable_stream = _mock_open_reject_range  # type: ignore[assignment]
        streamed_http_fb = list(
            src_mod._stream_booru_bucket_archive(
                repo_id="nyanko-devs/danbooru2026",
                tar_rel="original/data-0431.tar",
                bucket=431,
                wanted_map={pids_sorted[119]: wanted[pids_sorted[119]]},
                source_name="danbooru2026",
                pool="base",
                cfg=cfg,
                min_short_side=512,
                max_text_len_512=64,
                max_text_len_1024=128,
                tok_counter=lambda s: len(s.split()),
                seed=42,
                defer_decode=True,
                start_offset=start_at,
            )
        )
        assert opened_offsets == [start_at, 0]
        assert [int(s.orig_id) for s in streamed_http_fb] == [pids_sorted[119]]
    finally:
        src_mod.open_hf_resumable_stream = orig_open

    # 4) End-to-end orchestrator persists crash-safe archive_cursors on shard commit and prunes
    #    on archive completion (never advancing past an uncommitted in-flight sample).
    cfg_e2e = load_config(ROOT / "config_server_10m.yaml")
    cfg_e2e.env.state_dir = tmp_path / "cursor_e2e_state"
    cfg_e2e.env.state_dir.mkdir(parents=True, exist_ok=True)
    cfg_e2e.runtime.batch_size_512 = 2
    cfg_e2e.runtime.max_buffered_rgb_items = 8
    cfg_e2e.runtime.prefetch_queue_size = 8
    cfg_e2e.runtime.decode_workers = 1
    cfg_e2e.runtime.upload_workers = 1
    cfg_e2e.runtime.shard_min_mb = 1
    cfg_e2e.runtime.shard_target_mb = 1
    cfg_e2e.runtime.shard_max_mb = 2
    cfg_e2e.runtime.gpu_pacing_enabled = False
    FrozenDinoPCA(
        mean=torch.zeros(384, dtype=torch.float32),
        components=torch.eye(64, 384, dtype=torch.float32),
        explained_variance_ratio=torch.full((64,), 1.0 / 64.0, dtype=torch.float32),
        d_in=384,
        d_out=64,
        n_images=100,
        n_patches=6400,
        model_id="test/dino",
    ).save(cfg_e2e.pca_path)

    class _DummyEnc:
        device = "cpu"

        def effective_batch_size(self, _res: int) -> int:
            return 2

        def encode_batch(self, rgb_batch_u8: np.ndarray, **_kw: Any) -> list[EncodedBatchItem]:
            return [
                EncodedBatchItem(
                    latent=quantize_fp8_e4m3fn(torch.zeros(32, 64, 64)),
                    dino_pca=quantize_fp8_e4m3fn(torch.zeros(32, 32, 64)),
                    text_emb=quantize_fp8_e4m3fn(torch.zeros(16, 1024)),
                    caption_len=16,
                )
                for _ in range(int(rgb_batch_u8.shape[0]))
            ]

        def peak_vram_gb(self) -> float:
            return 0.0

    # Stream 10 samples from one partial archive (never calling on_archive_finished):
    # shard commit must persist a positive safe byte cursor in state.db.
    samples_e2e = [
        RawStreamSample(
            sample_uid=f"base:danbooru2026:{1000 * i + 431}",
            orig_id=str(1000 * i + 431),
            source="danbooru2026",
            pool="base",
            raw_bytes=jpg_data,
            width=512,
            height=512,
            rating="g",
            year=2025,
            quality_tag="",
            original_caption="1girl",
            formatted_caption_512="1girl",
            archive_name="original/data-0431.tar",
            archive_offset=i * 32_768,
            archive_next_offset=(i + 1) * 32_768,
        )
        for i in range(10)
    ]
    run_streaming_pipeline(
        cfg=cfg_e2e,
        pool="base",
        local_only=True,
        sync_state=False,
        flush_tail_on_shutdown=True,
        encoder_override=_DummyEnc(),
        stream_override=iter(samples_e2e),
    )
    with PipelineStateDB(cfg_e2e.state_db_path) as db_chk:
        cursors = db_chk.get_archive_cursors("base", "danbooru2026")
        assert cursors.get("original/data-0431.tar") == 10 * 32_768


def test_parallel_range_http_stream_order_auth_redirect_and_errors() -> None:
    """Verify ParallelRangeHTTPStream ordering, CDN auth stripping, 403 URL refresh, and errors."""
    import random as _rnd

    from fp8_pipeline import sources as src_mod

    cfg = load_config(ROOT / "config_server_10m.yaml")
    assert cfg.http_stream.parallel_range_workers == 3
    assert cfg.http_stream.range_chunk_bytes == 524_288
    assert cfg.http_stream.socket_rcvbuf_bytes == 49_152

    # Build a synthetic ~500 KB tar so 64 KB chunks span ~8 parallel Range fetches.
    tar_bio = io.BytesIO()
    offsets: list[int] = []
    with tarfile.open(fileobj=tar_bio, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for i in range(12):
            body = bytes([(i * 31 + j) % 251 for j in range(40_960)])
            info = tarfile.TarInfo(name=f"{1000 + i}.bin")
            info.size = len(body)
            offsets.append(tar_bio.tell())
            tf.addfile(info, io.BytesIO(body))
    tar_bytes = tar_bio.getvalue()
    total_sz = len(tar_bytes)

    class _FakeResp:
        def __init__(
            self,
            status_code: int,
            data: bytes,
            headers: dict[str, str],
            url: str,
        ) -> None:
            self.status_code = status_code
            self._data = data
            self.headers = headers
            self.url = url

        def iter_content(self, chunk_size: int = 65_536) -> Any:
            for pos in range(0, len(self._data), chunk_size):
                yield self._data[pos : pos + chunk_size]

        def close(self) -> None:
            return None

    lock = threading.Lock()
    cdn_auth_leaks: list[str] = []
    resolve_calls = [0]
    injected_403 = [False]
    injected_503 = [False]
    rng = _rnd.Random(7)

    def _resolve_url() -> str:
        with lock:
            resolve_calls[0] += 1
            gen = resolve_calls[0]
        return f"https://huggingface.co/datasets/org/repo/resolve/main/a.tar?gen={gen}"

    class _MockSession:
        def get(
            self,
            url: str,
            headers: dict[str, str] | None = None,
            stream: bool = True,
            timeout: Any = None,
            allow_redirects: bool = True,
        ) -> _FakeResp:
            hdrs = headers or {}
            rng_hdr = hdrs.get("Range", "")
            assert rng_hdr.startswith("bytes=")
            s_str, e_str = rng_hdr.split("=", 1)[1].split("-", 1)
            start = int(s_str)
            end = min(total_sz - 1, int(e_str))

            # Cross-host CDN requests must NEVER receive the HF Authorization header.
            if "cdn.hf.co" in url:
                if any(k.lower() == "authorization" for k in hdrs):
                    with lock:
                        cdn_auth_leaks.append(url)
                with lock:
                    if not injected_403[0] and start >= 65_536 * 2:
                        injected_403[0] = True
                        return _FakeResp(403, b"", {}, url)
                    if not injected_503[0] and start >= 65_536 * 3:
                        injected_503[0] = True
                        return _FakeResp(503, b"", {"Retry-After": "0"}, url)

            # Induce out-of-order completion across workers.
            time.sleep(rng.uniform(0.0, 0.015))
            chunk = tar_bytes[start : end + 1]
            final_u = (
                "https://us.aws.cdn.hf.co/signed/a.tar?sig=fresh"
                if "huggingface.co" in url
                else url
            )
            return _FakeResp(
                206,
                chunk,
                {
                    "Content-Range": f"bytes {start}-{start + len(chunk) - 1}/{total_sz}",
                    "ETag": '"etag-v1"',
                },
                final_u,
            )

        def close(self) -> None:
            return None

    # 1) Full parallel tar stream from byte 0 with redirect auth stripping + 403/503 recovery.
    with src_mod.ParallelRangeHTTPStream(
        url_or_resolver=_resolve_url,
        headers={"Authorization": "Bearer hf_secret"},
        range_workers=3,
        range_chunk_bytes=65_536,
        max_retries=4,
        backoff_base=0.0,
        backoff_max=0.0,
        sleep_fn=lambda _s: None,
        session_factory=_MockSession,  # type: ignore[arg-type]
    ) as st:
        names: list[str] = []
        with tarfile.open(fileobj=st, mode="r|", bufsize=65_536) as tf:
            for m in tf:
                names.append(m.name)
                f = tf.extractfile(m)
                assert f is not None and len(f.read()) == 40_960
        assert names == [f"{1000 + i}.bin" for i in range(12)]
        assert st.pos == total_sz
        assert st.retries_performed >= 2
    assert cdn_auth_leaks == []
    assert resolve_calls[0] >= 2  # initial resolve + refresh after 403

    # 2) Resume from exact non-zero tar header offset.
    resume_off = offsets[5]
    with src_mod.ParallelRangeHTTPStream(
        url_or_resolver=_resolve_url,
        headers={"Authorization": "Bearer hf_secret"},
        start_offset=resume_off,
        range_workers=3,
        range_chunk_bytes=65_536,
        max_retries=2,
        backoff_base=0.0,
        backoff_max=0.0,
        sleep_fn=lambda _s: None,
        session_factory=_MockSession,  # type: ignore[arg-type]
    ) as st_res:
        res_names: list[str] = []
        with tarfile.open(fileobj=st_res, mode="r|", bufsize=65_536) as tf_res:
            for m in tf_res:
                res_names.append(m.name)
        assert res_names == [f"{1000 + i}.bin" for i in range(5, 12)]

    # 3) Server ignoring Range (200 OK): sequential fallback at offset 0, error at offset > 0.
    class _NoRangeSession:
        def get(self, url: str, **_kw: Any) -> _FakeResp:
            return _FakeResp(200, tar_bytes, {"Content-Length": str(total_sz)}, url)

        def close(self) -> None:
            return None

    with src_mod.ParallelRangeHTTPStream(
        url_or_resolver="https://example.invalid/a.tar",
        start_offset=0,
        range_workers=3,
        range_chunk_bytes=65_536,
        session_factory=_NoRangeSession,  # type: ignore[arg-type]
    ) as st_200:
        assert st_200.read() == tar_bytes

    with pytest.raises(src_mod._PermanentHTTPError):
        with src_mod.ParallelRangeHTTPStream(
            url_or_resolver="https://example.invalid/a.tar",
            start_offset=resume_off,
            range_workers=3,
            range_chunk_bytes=65_536,
            session_factory=_NoRangeSession,  # type: ignore[arg-type]
        ) as st_200_bad:
            st_200_bad.read(16)

    # 4) Mid-stream ETag mismatch raises _PermanentHTTPError cleanly.
    class _MutatingEtagSession:
        def get(self, url: str, headers: dict[str, str] | None = None, **_kw: Any) -> _FakeResp:
            rng_hdr = (headers or {}).get("Range", "bytes=0-65535")
            s_str, e_str = rng_hdr.split("=", 1)[1].split("-", 1)
            start = int(s_str)
            end = min(total_sz - 1, int(e_str))
            chunk = tar_bytes[start : end + 1]
            etag = '"v1"' if start == 0 else '"v2-changed"'
            return _FakeResp(
                206,
                chunk,
                {
                    "Content-Range": f"bytes {start}-{start + len(chunk) - 1}/{total_sz}",
                    "ETag": etag,
                },
                url,
            )

        def close(self) -> None:
            return None

    with pytest.raises(src_mod._PermanentHTTPError):
        with src_mod.ParallelRangeHTTPStream(
            url_or_resolver="https://example.invalid/a.tar",
            range_workers=2,
            range_chunk_bytes=65_536,
            max_retries=1,
            sleep_fn=lambda _s: None,
            session_factory=_MutatingEtagSession,  # type: ignore[arg-type]
        ) as st_etag:
            st_etag.read()

    # 5) Server capping Range size below requested range_chunk_bytes (no gap or duplication).
    class _CappedRangeSession:
        def get(self, url: str, headers: dict[str, str] | None = None, **_kw: Any) -> _FakeResp:
            rng_hdr = (headers or {}).get("Range", "bytes=0-65535")
            s_str, e_str = rng_hdr.split("=", 1)[1].split("-", 1)
            start = int(s_str)
            end = min(total_sz - 1, int(e_str), start + 32_768 - 1)
            chunk = tar_bytes[start : end + 1]
            return _FakeResp(
                206,
                chunk,
                {"Content-Range": f"bytes {start}-{start + len(chunk) - 1}/{total_sz}"},
                url,
            )

        def close(self) -> None:
            return None

    with src_mod.ParallelRangeHTTPStream(
        url_or_resolver="https://example.invalid/a.tar",
        range_workers=3,
        range_chunk_bytes=65_536,
        session_factory=_CappedRangeSession,  # type: ignore[arg-type]
    ) as st_cap:
        assert st_cap.read() == tar_bytes

    # 6) 0-byte file at start_offset=0 (416 bytes */0) returns clean EOF; truncated 200 raises.
    class _ZeroByteSession:
        def get(self, url: str, **_kw: Any) -> _FakeResp:
            return _FakeResp(416, b"", {"Content-Range": "bytes */0"}, url)

        def close(self) -> None:
            return None

    with src_mod.ParallelRangeHTTPStream(
        url_or_resolver="https://example.invalid/empty.tar",
        start_offset=0,
        range_workers=2,
        range_chunk_bytes=65_536,
        session_factory=_ZeroByteSession,  # type: ignore[arg-type]
    ) as st_zero:
        assert st_zero.read() == b""

    import requests

    class _Truncated200Session:
        def get(self, url: str, **_kw: Any) -> _FakeResp:
            return _FakeResp(200, tar_bytes[:1024], {"Content-Length": str(total_sz)}, url)

        def close(self) -> None:
            return None

    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        with src_mod.ParallelRangeHTTPStream(
            url_or_resolver="https://example.invalid/trunc.tar",
            start_offset=0,
            range_workers=2,
            range_chunk_bytes=65_536,
            session_factory=_Truncated200Session,  # type: ignore[arg-type]
        ) as st_trunc:
            st_trunc.read()

    # 7) open_hf_resumable_stream dispatches cleanly based on parallel_range_workers.
    st_par = src_mod.open_hf_resumable_stream(
        "nyanko-devs/danbooru2026", "original/data-0001.tar", None, cfg.http_stream
    )
    assert isinstance(st_par, src_mod.ParallelRangeHTTPStream)
    st_par.close()
    import copy as _copy

    single_cfg = _copy.copy(cfg.http_stream)
    single_cfg.parallel_range_workers = 1
    st_seq = src_mod.open_hf_resumable_stream(
        "nyanko-devs/danbooru2026", "original/data-0001.tar", None, single_cfg
    )
    assert isinstance(st_seq, src_mod.ResumableHTTPStream)
    st_seq.close()


def test_gdrive_rate_limit_403_truncated_qpm_retries_on_post(tmp_path: Path) -> None:
    """Verify 403 QPM rateLimitExceeded (>500-char JSON body) retries cleanly on POST initiate."""
    from fp8_pipeline.uploader import GDriveAPIUploader, _is_rate_limit_403

    qpm_body = (
        '{\n  "error": {\n    "code": 403,\n'
        '    "message": "Quota exceeded for quota metric \'Queries\' and limit '
        "'Previous quota: Requests per minute' of service 'drive.googleapis.com' "
        "for consumer 'project_number:522309567947'.\",\n"
        '    "errors": [\n      {\n'
        '        "message": "Quota exceeded for quota metric \'Queries\' and limit '
        "'Previous quota: Requests per minute' of service 'drive.googleapis.com' "
        "for consumer 'project_number:522309567947'.\",\n"
        '        "domain": "usageLimits",\n'
        '        "reason": "rateLimitExceeded"\n      }\n    ]\n  }\n}'
    )
    assert _is_rate_limit_403(403, qpm_body) is True
    # Even if pre-truncated at 500 chars mid-word ("rateLimitExceede..."), QPM is still retryable
    assert _is_rate_limit_403(403, qpm_body[:500] + "...") is True
    assert _is_rate_limit_403(403, '{"reason": "storageQuotaExceeded"}') is False
    assert _is_rate_limit_403(403, '{"reason": "dailyLimitExceeded"}') is False

    cfg = load_config(ROOT / "config_colab_a100_10m.yaml")
    cfg.env.state_dir = tmp_path / "st_403"
    cfg.rclone.retries = 3
    calls = {"post": 0}

    class _Fake403Resp:
        def __init__(self, status_code: int, text: str = "", headers: dict[str, str] | None = None):
            self.status_code = status_code
            self.text = text
            self.headers = headers or {}

        def close(self) -> None:
            return None

    class _Fake403Session:
        def request(self, method: str, url: str, **_kw: Any) -> _Fake403Resp:
            if (
                method == "POST"
                and "uploadType=resumable" in url
                or (method == "POST" and _kw.get("params", {}).get("uploadType") == "resumable")
            ):
                calls["post"] += 1
                if calls["post"] == 1:
                    return _Fake403Resp(403, qpm_body)
                return _Fake403Resp(200, "", {"Location": "https://upload.example/session-1"})
            return _Fake403Resp(200, "{}")

    uploader = GDriveAPIUploader(
        cfg,
        session_factory=_Fake403Session,  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )
    session_uri = uploader._initiate_resumable_upload(
        parent_id="parent123",
        filename="base_512px_005718.tar",
        total_size=1024,
    )
    assert session_uri == "https://upload.example/session-1"
    assert calls["post"] == 2


def test_fast_webp_header_and_fused_libwebp_decode() -> None:
    """Verify 0-GIL RIFF/WEBP header parser and fused libwebp decode+crop+scale accuracy."""
    from fp8_pipeline.bucketing import (
        decode_webp_crop_resize_rgb,
        parse_webp_header,
        smart_crop_resize,
    )

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(960, 1280, 3), dtype=np.uint8)
    # Smooth gradient so lossy/area comparison is meaningful
    yy, xx = np.meshgrid(
        np.linspace(0, 255, 960, dtype=np.float32),
        np.linspace(0, 255, 1280, dtype=np.float32),
        indexing="ij",
    )
    arr[:, :, 0] = yy.astype(np.uint8)
    arr[:, :, 1] = xx.astype(np.uint8)
    arr[:, :, 2] = ((xx + yy) * 0.5).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB")

    # 1. Lossy VP8 WebP
    buf_lossy = io.BytesIO()
    im.save(buf_lossy, format="WEBP", quality=95)
    raw_lossy = buf_lossy.getvalue()
    hdr_lossy = parse_webp_header(raw_lossy)
    assert hdr_lossy == (1280, 960, False, False, False)

    # 2. Lossless VP8L WebP (opaque & RGBA)
    buf_ll = io.BytesIO()
    im.save(buf_ll, format="WEBP", lossless=True)
    hdr_ll = parse_webp_header(buf_ll.getvalue())
    assert hdr_ll == (1280, 960, False, False, False)

    rgba_arr = np.concatenate([arr, np.full((960, 1280, 1), 128, dtype=np.uint8)], axis=2)
    buf_rgba = io.BytesIO()
    Image.fromarray(rgba_arr, mode="RGBA").save(buf_rgba, format="WEBP", lossless=True)
    hdr_rgba = parse_webp_header(buf_rgba.getvalue())
    assert hdr_rgba is not None
    assert hdr_rgba[:2] == (1280, 960) and hdr_rgba[2] is True

    # 3. Fused libwebp decode+crop+scale vs PIL reference (when libwebp is available)
    out_fast = decode_webp_crop_resize_rgb(
        raw_lossy, src_w=1280, src_h=960, target_h=448, target_w=608
    )
    if out_fast is not None:
        assert out_fast.shape == (448, 608, 3) and out_fast.dtype == np.uint8
        with Image.open(io.BytesIO(raw_lossy)) as opened:
            ref = smart_crop_resize(opened.convert("RGB"), target_h=448, target_w=608)
        mae = float(np.abs(out_fast.astype(np.float32) - ref.astype(np.float32)).mean())
        assert mae < 2.0, f"libwebp fused decode MAE too high: {mae:.2f}"


def test_gdrive_poisoned_session_uri_403_restarts_session_and_quota_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify poisoned session_uri (cached 403) restarts cleanly and quota_project is honored."""
    import sys
    import types

    from fp8_pipeline.uploader import _default_credentials_factory

    cfg = load_config(ROOT / "config_colab_a100.yaml")
    cfg.env.state_dir = tmp_path / "st_poison"
    cfg.rclone.retries = 2
    cfg.rclone.rcat_backoff_base_sec = 0.01

    # 1. Multi-chunk upload where the 1st session_uri is permanently poisoned on its final chunk
    #    (replaying a frozen window_start_time 403 forever); uploader must restart with a fresh URI.
    srv = _FakeDriveServer()
    poisoned_uris: set[str] = set()
    put_uris: list[str] = []
    sleeps: list[float] = []
    frozen_403 = (
        '{"error":{"code":403,"errors":[{"reason":"rateLimitExceeded"}],'
        '"details":[{"metadata":{"window_start_time":"1798482068",'
        '"quota_limit":"defaultPerMinutePerProject"}}]}}'
    )

    def _poison_first_session(method: str, url: str, kwargs: dict[str, Any], _s: Any) -> Any:
        if method == "PUT" and "/upload/session/" in url:
            put_uris.append(url)
            if url in poisoned_uris:
                return _FakeResponse(403, text=frozen_403)
            cr = kwargs.get("headers", {}).get("Content-Range", "")
            # Poison the very first session on its finalizing chunk (offset 262144)
            if not poisoned_uris and cr.startswith("bytes 262144-"):
                poisoned_uris.add(url)
                return _FakeResponse(403, text=frozen_403)
        return None

    srv.hook = _poison_first_session
    up = GDriveAPIUploader(
        cfg,
        session_factory=lambda: srv,
        sleep_fn=sleeps.append,
        chunk_size=256 * 1024,
    )
    payload_multi = os.urandom(300_000)
    remote_multi = up.remote_shard_path("base_512px_005748.tar", 512)
    assert up.upload_bytes(io.BytesIO(payload_multi), remote_multi) == len(payload_multi)
    assert len(set(put_uris)) == 2, f"Expected fresh session_uri after poison, got {put_uris}"
    assert up.cat_bytes(remote_multi) == payload_multi

    # 2. Single-chunk upload (e.g. metadata parquet) restarts immediately on 1st 403
    poisoned_uris.clear()
    put_uris.clear()
    sleeps.clear()

    def _poison_single_chunk(method: str, url: str, kwargs: dict[str, Any], _s: Any) -> Any:
        if method == "PUT" and "/upload/session/" in url:
            put_uris.append(url)
            if not poisoned_uris:
                poisoned_uris.add(url)
                return _FakeResponse(403, text=frozen_403)
            if url in poisoned_uris:
                return _FakeResponse(403, text=frozen_403)
        return None

    srv.hook = _poison_single_chunk
    payload_small = os.urandom(16_384)
    remote_small = up.remote_metadata_part_path("part_005754.parquet")
    assert up.upload_bytes(io.BytesIO(payload_small), remote_small) == len(payload_small)
    assert len(put_uris) == 2 and len(set(put_uris)) == 2
    assert up.cat_bytes(remote_small) == payload_small

    # 3. _default_credentials_factory honors GDRIVE_QUOTA_PROJECT
    class _FakeCreds:
        def __init__(self, qp: str | None = None) -> None:
            self.quota_project_id = qp

        def with_quota_project(self, qp: str) -> _FakeCreds:
            return _FakeCreds(qp)

    seen_calls: list[dict[str, Any]] = []
    fake_google = types.ModuleType("google")
    fake_auth = types.ModuleType("google.auth")

    def _fake_default(scopes: list[str] | None = None, quota_project_id: str | None = None) -> Any:
        seen_calls.append({"scopes": scopes, "quota_project_id": quota_project_id})
        return _FakeCreds(None), quota_project_id

    fake_auth.default = _fake_default  # type: ignore[attr-defined]
    fake_google.auth = fake_auth  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.auth", fake_auth)
    monkeypatch.setenv("GDRIVE_QUOTA_PROJECT", "my-custom-gcp-proj")
    creds = _default_credentials_factory(["https://www.googleapis.com/auth/drive"])
    assert creds.quota_project_id == "my-custom-gcp-proj"
    assert seen_calls[-1]["quota_project_id"] == "my-custom-gcp-proj"


def test_multi_machine_worker_partitioning_state_isolation_and_merge(tmp_path: Path) -> None:
    """Verify multi-machine worker quotas, disjoint archives, isolated state_wXX, and merge."""
    from fp8_pipeline.orchestrator import merge_worker_states
    from fp8_pipeline.sources import compute_pool_source_quotas

    cfg = load_config(ROOT / "config_colab_a100_10m.yaml")
    cfg.env.state_dir = tmp_path / "state"
    cfg.state_sync.enabled = True
    cfg.rclone.retries = 2
    cfg.rclone.rcat_backoff_base_sec = 0.01
    cfg.runtime.shard_target_mb = 1
    cfg.runtime.shard_max_mb = 2
    cfg.runtime.upload_workers = 1
    cfg.runtime.batch_size_512 = 2
    cfg.runtime.decode_workers = 1
    cfg.runtime.prefetch_queue_size = 8
    cfg.runtime.max_buffered_rgb_items = 8
    cfg.runtime.flush_tail_on_shutdown = True

    # 1. Seed a shared remote state.db.gz with pre-existing single-machine progress + dino_pca.pt
    srv = _FakeDriveServer()
    base_uploader = GDriveAPIUploader(
        cfg,
        session_factory=lambda: srv,
        sleep_fn=lambda _s: None,
        chunk_size=256 * 1024,
    )
    pca_path = cfg.pca_path
    pca_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mean": torch.zeros(1024, dtype=torch.float32),
            "components": torch.eye(64, 1024, dtype=torch.float32),
            "explained_variance_ratio": torch.full((64,), 1.0 / 64.0, dtype=torch.float32),
            "n_components": 64,
            "input_dim": 1024,
        },
        pca_path,
    )
    base_uploader.upload_bytes(io.BytesIO(pca_path.read_bytes()), base_uploader.remote_pca_path())

    with PipelineStateDB(cfg.state_db_path) as seed_db:
        seed_db.commit_uploaded_shard(
            shard_name="base_512px_000000.tar",
            pool="base",
            resolution_tier=512,
            remote_path=base_uploader.remote_shard_path("base_512px_000000.tar", 512),
            metadata_remote_path=base_uploader.remote_metadata_part_path("part_000000.parquet"),
            num_samples=2,
            size_bytes=2048,
            metadata_size_bytes=512,
            sha256="0" * 64,
            sample_records=[
                ("base:danbooru2026:100", "100", "danbooru2026", "base"),
                ("base:danbooru2026:101", "101", "danbooru2026", "base"),
            ],
            completed_archives=[("base", "danbooru2026", "original/data-0001.tar")],
            archive_cursors={("base", "danbooru2026", "original/data-0002.tar"): 1024},
            utc_date="2026-12-28",
        )
        assert base_uploader.push_remote_state(seed_db) is True

    # 2. Verify exact quota split across N=3 workers + invariance across restart + mismatch guard
    q_total = compute_pool_source_quotas("base", cfg, state_db=None)
    base_counts = {"danbooru2026": 3_737_461, "curated_danbooru_2026": 323_617}
    rems_danbooru = []
    rems_curated = []
    for wid in range(3):
        w_db_path = tmp_path / f"quota_w{wid}.db"
        with PipelineStateDB(w_db_path) as wdb:
            with wdb._conn:
                wdb._conn.executemany(
                    "INSERT INTO source_counters (pool, source, count) VALUES (?, ?, ?)",
                    [("base", k, v) for k, v in base_counts.items()],
                )
            b_src, _ = wdb.get_or_init_worker_partition("base", worker_id=wid, num_workers=3)
            q_w = compute_pool_source_quotas(
                "base", cfg, state_db=wdb, worker_id=wid, num_workers=3, base_source_counts=b_src
            )
            rems_danbooru.append(q_w["danbooru2026"]["remaining"])
            rems_curated.append(q_w["curated_danbooru_2026"]["remaining"])
            if wid == 0:
                # Simulate progress + restart: remaining must decrease by exact delta (1000)
                with wdb._conn:
                    wdb._conn.execute(
                        "UPDATE source_counters SET count = count + 1000 "
                        "WHERE pool = 'base' AND source = 'danbooru2026'"
                    )
                b_src2, _ = wdb.get_or_init_worker_partition("base", worker_id=0, num_workers=3)
                q_w2 = compute_pool_source_quotas(
                    "base", cfg, state_db=wdb, worker_id=0, num_workers=3, base_source_counts=b_src2
                )
                assert q_w2["danbooru2026"]["remaining"] == q_w["danbooru2026"]["remaining"] - 1000
                # Changing num_workers on an existing worker DB must fail fast
                with pytest.raises(ValueError, match="--merge-worker-states"):
                    wdb.get_or_init_worker_partition("base", worker_id=0, num_workers=4)

    assert sum(rems_danbooru) == q_total["danbooru2026"]["target"] - base_counts["danbooru2026"]
    assert sum(rems_curated) == (
        q_total["curated_danbooru_2026"]["target"] - base_counts["curated_danbooru_2026"]
    )

    # 3. Run 2 independent machines (separate local state_dirs, same remote Drive server)
    def _make_stream(prefix: str, archive: str, cursor_off: int) -> list[RawStreamSample]:
        out_samples: list[RawStreamSample] = []
        for idx in range(2):
            img_arr = np.full((512, 512, 3), 40 + idx * 30, dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(img_arr, mode="RGB").save(buf, format="PNG")
            out_samples.append(
                RawStreamSample(
                    sample_uid=f"base:danbooru2026:{prefix}_{idx}",
                    orig_id=f"{prefix}_{idx}",
                    source="danbooru2026",
                    pool="base",
                    raw_bytes=buf.getvalue(),
                    width=512,
                    height=512,
                    rating="general",
                    year=2025,
                    quality_tag="masterpiece",
                    original_caption=f"caption {prefix} {idx}",
                    formatted_caption_512=f"caption {prefix} {idx}",
                    archive_name=archive,
                    archive_offset=cursor_off + idx * 512,
                    archive_next_offset=cursor_off + (idx + 1) * 512,
                )
            )
        return out_samples

    class _StubWorkerEncoder:
        def encode_batch(
            self,
            rgb_batch_u8: np.ndarray,
            prompts: list[str],
            resolution_tier: int,
            max_text_len: int,
        ) -> list[EncodedBatchItem]:
            b, bh, bw, _ = rgb_batch_u8.shape
            out: list[EncodedBatchItem] = []
            for i in range(b):
                l_real = min(max_text_len, max(1, len(prompts[i].split())))
                out.append(
                    EncodedBatchItem(
                        latent=quantize_fp8_e4m3fn(torch.zeros(32, bh // 8, bw // 8)),
                        dino_pca=quantize_fp8_e4m3fn(torch.zeros(bh // 16, bw // 16, 64)),
                        text_emb=quantize_fp8_e4m3fn(torch.zeros(l_real, 1024)),
                        caption_len=l_real,
                    )
                )
            return out

        def peak_vram_gb(self) -> float:
            return 1.0

    def _run_machine(wid: int, samples: list[RawStreamSample]) -> list[str]:
        m_cfg = load_config(ROOT / "config_colab_a100_10m.yaml")
        m_cfg.env.state_dir = tmp_path / f"machine_{wid}"
        m_cfg.state_sync.enabled = True
        m_cfg.rclone.retries = 2
        m_cfg.rclone.rcat_backoff_base_sec = 0.01
        m_cfg.runtime.shard_target_mb = 1
        m_cfg.runtime.shard_max_mb = 2
        m_cfg.runtime.upload_workers = 1
        m_cfg.runtime.batch_size_512 = 2
        m_cfg.runtime.decode_workers = 1
        m_cfg.runtime.prefetch_queue_size = 8
        m_cfg.runtime.max_buffered_rgb_items = 8
        m_cfg.runtime.flush_tail_on_shutdown = True
        m_up = GDriveAPIUploader(
            m_cfg,
            session_factory=lambda: srv,
            sleep_fn=lambda _s: None,
            chunk_size=256 * 1024,
        )
        summary = run_streaming_pipeline(
            cfg=m_cfg,
            pool="base",
            sync_state=True,
            flush_tail_on_shutdown=True,
            encoder_override=_StubWorkerEncoder(),
            uploader_override=m_up,
            stream_override=iter(samples),
            worker_id=wid,
            num_workers=2,
        )
        return [r.shard_name for r in summary.uploaded_shards]

    w0_shards = _run_machine(0, _make_stream("m0a", "original/data-0010.tar", 2048))
    w1_shards = _run_machine(1, _make_stream("m1a", "original/data-0011.tar", 4096))
    # Resume machine 0: must pull state_w00.db.gz and continue at w00_000001
    w0_shards_resume = _run_machine(0, _make_stream("m0b", "original/data-0012.tar", 6144))

    assert w0_shards == ["base_512px_w00_000000.tar"]
    assert w1_shards == ["base_512px_w01_000000.tar"]
    assert w0_shards_resume == ["base_512px_w00_000001.tar"]

    # Remote state/ must contain untouched base state.db.gz plus isolated state_w00/w01.db.gz
    state_files = {
        e["name"]
        for e in base_uploader.list_remote_files(base_uploader.remote_state_path(""), suffix=".gz")
    }
    assert {"state.db.gz", "state_w00.db.gz", "state_w01.db.gz"}.issubset(state_files)

    # 4. Merge all remote worker states back into shared state.db.gz (and verify idempotency)
    merge_cfg = load_config(ROOT / "config_colab_a100_10m.yaml")
    merge_cfg.env.state_dir = tmp_path / "merge_host"
    merge_cfg.state_sync.enabled = True
    merge_up = GDriveAPIUploader(
        merge_cfg,
        session_factory=lambda: srv,
        sleep_fn=lambda _s: None,
        chunk_size=256 * 1024,
    )
    res1 = merge_worker_states(merge_cfg, sync_state=True, uploader_override=merge_up)
    assert res1["pushed_remote"] is True
    assert res1["shards_added"] == 3
    assert set(res1["merged_workers"]) == {"remote:state_w00.db.gz", "remote:state_w01.db.gz"}

    with PipelineStateDB(merge_cfg.state_db_path) as merged_db:
        # 2 seed + 2 (w0a) + 2 (w1a) + 2 (w0b) = 8 exact samples (zero double-counting!)
        assert merged_db.get_source_counts("base") == {"danbooru2026": 8}
        assert merged_db.is_sample_complete("base:danbooru2026:100")
        assert merged_db.is_sample_complete("base:danbooru2026:m0a_0")
        assert merged_db.is_sample_complete("base:danbooru2026:m1a_1")
        assert merged_db.is_sample_complete("base:danbooru2026:m0b_1")
        assert merged_db.get_completed_archives("base", "danbooru2026") == {
            "original/data-0001.tar",
        }
        assert merged_db.get_archive_cursors("base", "danbooru2026") == {
            "original/data-0002.tar": 1024,
            "original/data-0010.tar": 3072,
            "original/data-0011.tar": 5120,
            "original/data-0012.tar": 7168,
        }

    # Verify union of completed_archives and max of archive_cursors during direct merge_from
    extra_w = tmp_path / "extra_w.db"
    with PipelineStateDB(extra_w) as edb:
        edb.mark_archive_completed("base", "danbooru2026", "original/data-0010.tar")
        edb._upsert_archive_cursors_unlocked(
            "base", "danbooru2026", {"original/data-0002.tar": 9999}
        )
        edb._conn.commit()
    with PipelineStateDB(merge_cfg.state_db_path) as merged_db:
        merged_db.merge_from(extra_w)
        assert merged_db.get_completed_archives("base", "danbooru2026") == {
            "original/data-0001.tar",
            "original/data-0010.tar",
        }
        assert merged_db.get_archive_cursors("base", "danbooru2026") == {
            "original/data-0002.tar": 9999,
            "original/data-0011.tar": 5120,
            "original/data-0012.tar": 7168,
        }

    # Re-running merge_worker_states must be 100% idempotent (0 new shards added)
    res2 = merge_worker_states(merge_cfg, sync_state=True, uploader_override=merge_up)
    assert res2["shards_added"] == 0
    with PipelineStateDB(merge_cfg.state_db_path) as merged_db2:
        assert merged_db2.get_source_counts("base") == {"danbooru2026": 8}


def test_kaggle_tpu_v5e8_config_parity_and_headless_oauth_creds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Kaggle TPU v5e-8 config non-runtime parity and headless OAuth refresh credentials."""
    import sys
    import types

    from fp8_pipeline.uploader import _default_credentials_factory

    cfg_tpu = load_config(ROOT / "config_kaggle_tpu_v5e8_10m.yaml")
    cfg_a100 = load_config(ROOT / "config_colab_a100_10m.yaml")
    for sec in ("environment", "models", "pca", "tensor_contract", "dataset_mix", "filters"):
        assert cfg_tpu.raw[sec] == cfg_a100.raw[sec], f"Section {sec} drifted from A100 10M config"
    assert cfg_tpu.runtime.accelerator == "xla"
    assert cfg_tpu.runtime.batch_size_512 == 32
    assert cfg_tpu.runtime.vram_ceiling_gb <= 16.0
    assert cfg_tpu.runtime.isolate_gpu_process is False

    # Verify headless OAuth refresh-token branch in _default_credentials_factory
    captured: dict[str, Any] = {}

    class _FakeOAuthCreds:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    fake_google = types.ModuleType("google")
    fake_oauth2 = types.ModuleType("google.oauth2")
    fake_oauth2_creds = types.ModuleType("google.oauth2.credentials")
    fake_oauth2_creds.Credentials = _FakeOAuthCreds  # type: ignore[attr-defined]
    fake_oauth2.credentials = fake_oauth2_creds  # type: ignore[attr-defined]
    fake_google.oauth2 = fake_oauth2  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.oauth2", fake_oauth2)
    monkeypatch.setitem(sys.modules, "google.oauth2.credentials", fake_oauth2_creds)
    monkeypatch.setenv("GDRIVE_OAUTH_CLIENT_ID", "cid-test.apps.googleusercontent.com")
    monkeypatch.setenv("GDRIVE_OAUTH_CLIENT_SECRET", "secret-test")
    monkeypatch.setenv("GDRIVE_OAUTH_REFRESH_TOKEN", "1//refresh-test")
    monkeypatch.delenv("GDRIVE_QUOTA_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_QUOTA_PROJECT", raising=False)

    creds = _default_credentials_factory(["https://www.googleapis.com/auth/drive"])
    assert isinstance(creds, _FakeOAuthCreds)
    assert captured["client_id"] == "cid-test.apps.googleusercontent.com"
    assert captured["client_secret"] == "secret-test"
    assert captured["refresh_token"] == "1//refresh-test"
    assert captured["token_uri"] == "https://oauth2.googleapis.com/token"
