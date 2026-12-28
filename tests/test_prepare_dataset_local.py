"""Unit tests for config_server_10m.yaml and scripts/prepare_dataset_local.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import prepare_dataset_local as launcher  # noqa: E402
from fp8_pipeline.config import load_config  # noqa: E402


def test_config_server_10m_parity_and_rclone_backend() -> None:
    """config_server_10m.yaml must match 10M dataset/contract parity and use rclone backend."""
    raw_server = yaml.safe_load((ROOT / "config_server_10m.yaml").read_text(encoding="utf-8"))
    raw_l4 = yaml.safe_load((ROOT / "config_colab_l4_10m.yaml").read_text(encoding="utf-8"))

    assert set(raw_server.keys()) == set(raw_l4.keys())
    for section in ("environment", "tensor_contract", "dataset_mix", "filters"):
        assert raw_server[section] == raw_l4[section], (
            f"Section '{section}' diverged between config_server_10m.yaml and L4 10M config"
        )
    for key in ("timeout_sec", "max_retries", "backoff_base_sec", "backoff_max_sec"):
        assert raw_server["http_stream"][key] == raw_l4["http_stream"][key]

    assert raw_server["models"]["flux2_vae"] == raw_l4["models"]["flux2_vae"]
    assert raw_server["models"]["dino"] == raw_l4["models"]["dino"]
    assert (
        raw_server["models"]["text_encoder"]["primary_repo"]
        == (raw_l4["models"]["text_encoder"]["primary_repo"])
    )

    cfg = load_config(ROOT / "config_server_10m.yaml")
    assert cfg.rclone.backend == "rclone"
    assert cfg.rclone.drive_chunk_mb == 64
    assert cfg.state_sync.enabled is True
    assert cfg.state_sync.compress_snapshot is True
    assert cfg.runtime.batch_size_512 == 16
    assert cfg.runtime.batch_size_1024 == 4
    assert cfg.runtime.vae_fp8 is True
    assert cfg.runtime.qwen_quantization == "none"
    assert cfg.runtime.decode_workers == 6
    assert cfg.runtime.danbooru_stream_workers == 8
    assert cfg.runtime.prefetch_per_source == 24
    assert cfg.runtime.upload_workers == 4
    assert cfg.runtime.upload_queue_size == 6
    assert cfg.state_sync.push_every_n_shards == 30
    assert cfg.state_sync.push_every_sec == 1200.0
    assert cfg.http_stream.chunk_size_bytes == 262_144
    assert cfg.http_stream.parallel_range_workers == 3
    assert cfg.http_stream.range_chunk_bytes == 524_288
    assert cfg.http_stream.socket_rcvbuf_bytes == 49_152
    assert cfg.raw["dataset_mix"]["base_pool"]["total_samples"] == 10_000_000


def test_detect_hardware_respects_cuda_visible_devices_and_cpu() -> None:
    """Verify nvidia-smi parsing, CUDA_VISIBLE_DEVICES selection, and CPU override."""
    smi_out = (
        "0, GPU-aaaa-1111, NVIDIA GeForce RTX 5060 Ti, 8151\n"
        "1, GPU-bbbb-2222, NVIDIA A100-SXM4-80GB, 81920\n"
    )

    def _fake_smi(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stdout=smi_out, stderr="")

    hw_default = launcher.detect_hardware(nvidia_smi_runner=_fake_smi, env={})
    assert hw_default.cuda_available is True
    assert hw_default.gpu_name == "NVIDIA GeForce RTX 5060 Ti"
    assert hw_default.gpu_vram_gb == pytest.approx(8151 / 1024.0, abs=0.02)

    hw_idx1 = launcher.detect_hardware(
        nvidia_smi_runner=_fake_smi, env={"CUDA_VISIBLE_DEVICES": "1"}
    )
    assert hw_idx1.gpu_name == "NVIDIA A100-SXM4-80GB"
    assert hw_idx1.gpu_vram_gb == pytest.approx(80.0, abs=0.05)

    hw_uuid = launcher.detect_hardware(
        nvidia_smi_runner=_fake_smi, env={"CUDA_VISIBLE_DEVICES": "GPU-bbbb-2222"}
    )
    assert hw_uuid.gpu_name == "NVIDIA A100-SXM4-80GB"

    hw_masked = launcher.detect_hardware(
        nvidia_smi_runner=_fake_smi, env={"CUDA_VISIBLE_DEVICES": ""}
    )
    assert hw_masked.cuda_available is False
    assert hw_masked.gpu_name is None

    hw_cpu = launcher.detect_hardware(requested_device="cpu", nvidia_smi_runner=_fake_smi, env={})
    assert hw_cpu.cuda_available is False


@pytest.mark.parametrize(
    ("hw", "exp_name", "exp_bs512", "exp_bs1024", "exp_quant", "exp_upload_max", "exp_vae_fp8"),
    [
        (
            launcher.HardwareInfo("RTX 5060 Ti", 7.96, 8, 16.0, True, (12, 0)),
            "gpu_8gb",
            16,
            4,
            "none",
            4,
            True,
        ),
        (
            launcher.HardwareInfo("RTX 3070", 8.0, 8, 16.0, True, (8, 6)),
            "gpu_8gb",
            8,
            2,
            "torchao_int8_wo",
            1,
            False,
        ),
        (
            launcher.HardwareInfo("RTX 4070", 12.0, 12, 32.0, True),
            "gpu_12gb",
            16,
            4,
            "torchao_int8_wo",
            1,
            True,
        ),
        (
            launcher.HardwareInfo("RTX 4080", 16.0, 16, 32.0, True),
            "gpu_16gb",
            24,
            6,
            "none",
            4,
            False,
        ),
        (
            launcher.HardwareInfo("NVIDIA L4", 22.5, 12, 53.0, True),
            "gpu_24gb",
            32,
            8,
            "none",
            4,
            False,
        ),
        (
            launcher.HardwareInfo("RTX 5090", 32.0, 16, 64.0, True),
            "gpu_32gb",
            40,
            10,
            "none",
            4,
            False,
        ),
        (
            launcher.HardwareInfo("NVIDIA A100-40GB", 40.0, 16, 84.0, True),
            "gpu_40_48gb",
            48,
            12,
            "none",
            4,
            False,
        ),
        (
            launcher.HardwareInfo("NVIDIA H100 80GB", 80.0, 32, 128.0, True),
            "gpu_80gb",
            80,
            20,
            "none",
            4,
            False,
        ),
        (
            launcher.HardwareInfo("RTX PRO 6000 Blackwell", 95.6, 48, 176.0, True),
            "gpu_96gb_plus",
            96,
            24,
            "none",
            4,
            False,
        ),
        (
            launcher.HardwareInfo(None, 0.0, 8, 16.0, False),
            "cpu_fallback",
            2,
            1,
            "none",
            1,
            False,
        ),
    ],
)
def test_select_hardware_profile_tiers(
    hw: launcher.HardwareInfo,
    exp_name: str,
    exp_bs512: int,
    exp_bs1024: int,
    exp_quant: str,
    exp_upload_max: int,
    exp_vae_fp8: bool,
    tmp_path: Path,
) -> None:
    """Verify VRAM tiers materialize into configs that pass canonical `load_config`."""
    prof = launcher.select_hardware_profile(hw)
    assert prof.name == exp_name
    assert prof.batch_size_512 == exp_bs512
    assert prof.batch_size_1024 == exp_bs1024
    assert prof.qwen_quantization == exp_quant
    assert prof.vae_fp8 is exp_vae_fp8
    assert prof.upload_workers == exp_upload_max
    assert prof.upload_queue_size >= prof.upload_workers
    assert prof.decode_workers >= 1
    assert prof.decode_workers <= max(2, hw.cpu_count - 1)

    # Every profile (including cpu_fallback) must pass canonical `load_config()`.
    out_path, _, _ = launcher.materialize_effective_config(
        base_config_path=ROOT / "config_server_10m.yaml",
        profile=prof,
        state_dir_override=tmp_path / prof.name,
    )
    loaded = load_config(out_path)
    assert loaded.rclone.backend == "rclone"
    assert loaded.runtime.batch_size_512 == exp_bs512
    assert loaded.runtime.batch_size_1024 == exp_bs1024
    assert loaded.runtime.vae_fp8 is exp_vae_fp8
    assert loaded.runtime.upload_workers == prof.upload_workers
    assert loaded.runtime.upload_queue_size == prof.upload_queue_size


def test_select_hardware_profile_clamps_monotonically_with_ram() -> None:
    """RAM clamping must be monotonic and avoid low-RAM OOM while keeping 32GB+ buffers healthy."""
    p16 = launcher.select_hardware_profile(
        launcher.HardwareInfo("NVIDIA H100", 80.0, 32, 16.0, True)
    )
    p32 = launcher.select_hardware_profile(
        launcher.HardwareInfo("NVIDIA H100", 80.0, 32, 32.0, True)
    )
    p128 = launcher.select_hardware_profile(
        launcher.HardwareInfo("NVIDIA H100", 80.0, 32, 128.0, True)
    )
    assert p16.max_buffered_rgb_items <= p32.max_buffered_rgb_items <= p128.max_buffered_rgb_items
    assert p16.prefetch_queue_size <= p32.prefetch_queue_size <= p128.prefetch_queue_size
    assert p16.upload_workers <= p32.upload_workers <= p128.upload_workers
    assert p16.upload_queue_size <= p32.upload_queue_size <= p128.upload_queue_size
    # 32 GB RAM with 80 GB GPU keeps >= 8 * batch_size_512 buffered items for CUDA Graphs.
    assert p32.max_buffered_rgb_items >= 8 * p32.batch_size_512


def test_select_hardware_profile_clamps_on_low_ram_host() -> None:
    """High-VRAM GPU on 16 GB RAM clamps shard size and buffers while keeping 4 uploaders."""
    hw = launcher.HardwareInfo("NVIDIA RTX 4090", 24.0, 6, 15.5, True)
    prof = launcher.select_hardware_profile(hw)
    assert prof.name == "gpu_24gb"
    assert prof.upload_workers == 4
    assert prof.upload_queue_size == 6
    assert prof.shard_target_mb == 256
    assert prof.booru_bucket_batch_size == 10
    assert prof.isolate_gpu_process is False
    assert prof.decode_workers == 4


def test_materialize_effective_config_forces_rclone_without_mutating_source(
    tmp_path: Path,
) -> None:
    """Passing a gdrive_api Colab config overrides backend -> rclone in state_dir only."""
    src_path = ROOT / "config_colab_l4_10m.yaml"
    src_before = src_path.read_text(encoding="utf-8")

    out_path, eff_raw, notes = launcher.materialize_effective_config(
        base_config_path=src_path,
        profile=None,
        remote_override="mygdrive:custom_dataset",
        state_dir_override=tmp_path / "state",
    )

    assert src_path.read_text(encoding="utf-8") == src_before
    assert out_path == tmp_path / "state" / "effective_server_config.yaml"
    assert out_path.is_file()
    assert eff_raw["rclone"]["backend"] == "rclone"
    assert any("gdrive_api -> rclone" in note for note in notes)

    loaded = load_config(out_path)
    assert loaded.rclone.backend == "rclone"
    assert loaded.runtime.batch_size_512 == 32


def test_check_rclone_ready_success_and_failures() -> None:
    """check_rclone_ready validates both rclone presence and configured remote prefix."""
    with pytest.raises(RuntimeError, match="rclone` not found"):
        launcher.check_rclone_ready("gdrive:udit_fp8_dataset", which_fn=lambda _: None)

    def _ok_runner(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stdout="gdrive:\ns3backup:\n", stderr="")

    assert (
        launcher.check_rclone_ready(
            "gdrive:udit_fp8_dataset",
            which_fn=lambda _: "/usr/bin/rclone",
            runner=_ok_runner,
        )
        == "gdrive:"
    )

    with pytest.raises(RuntimeError, match="not configured"):
        launcher.check_rclone_ready(
            "missing_remote:dataset",
            which_fn=lambda _: "/usr/bin/rclone",
            runner=_ok_runner,
        )


def test_main_orchestrates_all_phases_and_respects_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End-to-end mocked run verifies phase ordering, resolved cuda device, and CLI flags."""
    recorded_captured: list[tuple[str, list[str]]] = []
    recorded_streamed: list[tuple[str, list[str]]] = []

    monkeypatch.delenv("RCLONE_REMOTE", raising=False)
    monkeypatch.delenv("STATE_DIR", raising=False)
    monkeypatch.setattr(
        launcher,
        "detect_hardware",
        lambda **_kw: launcher.HardwareInfo("NVIDIA L4", 22.5, 12, 53.0, True),
    )
    monkeypatch.setattr(launcher, "check_rclone_ready", lambda remote: "gdrive:")

    def _fake_captured(
        name: str,
        cmd: list[str],
        cwd: Path,
        env: dict[str, str],
        _active_procs: Any = None,
    ) -> tuple[str, float, str]:
        assert cwd == ROOT
        assert env["RCLONE_REMOTE"] == "gdrive:test_target"
        recorded_captured.append((name, cmd))
        return name, 0.1, "ok"

    def _fake_streamed(name: str, cmd: list[str], cwd: Path, env: dict[str, str]) -> int:
        assert cwd == ROOT
        assert env["RCLONE_REMOTE"] == "gdrive:test_target"
        recorded_streamed.append((name, cmd))
        return 0

    monkeypatch.setattr(launcher, "_run_captured_step", _fake_captured)
    monkeypatch.setattr(launcher, "_run_streaming_step", _fake_streamed)

    rc = launcher.main(
        [
            "--state-dir",
            str(tmp_path / "state"),
            "--remote",
            "gdrive:test_target",
            "--pool",
            "base",
            "--max-samples",
            "100",
        ]
    )
    assert rc == 0

    captured_names = {name for name, _ in recorded_captured}
    assert captured_names == {"rclone_smoke", "setup_models"}
    for name, cmd in recorded_captured:
        if name == "setup_models":
            assert "--verify-vae" in cmd
            assert "--device" in cmd and cmd[cmd.index("--device") + 1] == "cuda"

    assert [name for name, _ in recorded_streamed] == ["fit_pca", "run_pipeline"]
    pca_cmd = recorded_streamed[0][1]
    assert "--device" in pca_cmd and pca_cmd[pca_cmd.index("--device") + 1] == "cuda"
    assert "--skip-if-remote-exists" in pca_cmd

    pipe_cmd = recorded_streamed[1][1]
    assert "--sync-state" in pipe_cmd
    assert "--pool" in pipe_cmd and pipe_cmd[pipe_cmd.index("--pool") + 1] == "base"
    assert "--max-samples" in pipe_cmd and pipe_cmd[pipe_cmd.index("--max-samples") + 1] == "100"

    # Verify --setup-only stops before run_pipeline
    recorded_captured.clear()
    recorded_streamed.clear()
    rc_setup = launcher.main(
        [
            "--state-dir",
            str(tmp_path / "state"),
            "--remote",
            "gdrive:test_target",
            "--setup-only",
            "--skip-rclone-smoke",
        ]
    )
    assert rc_setup == 0
    assert [name for name, _ in recorded_captured] == ["setup_models"]
    assert [name for name, _ in recorded_streamed] == ["fit_pca"]

    # Verify --no-sync-state disables state_sync.enabled in the materialized config
    recorded_captured.clear()
    recorded_streamed.clear()
    no_sync_state_dir = tmp_path / "no_sync_state"
    rc_nosync = launcher.main(
        [
            "--state-dir",
            str(no_sync_state_dir),
            "--remote",
            "gdrive:test_target",
            "--no-sync-state",
            "--setup-only",
            "--skip-rclone-smoke",
            "--skip-models",
        ]
    )
    assert rc_nosync == 0
    nosync_cfg = load_config(no_sync_state_dir / "effective_server_config.yaml")
    assert nosync_cfg.state_sync.enabled is False
    assert "--skip-if-remote-exists" not in recorded_streamed[0][1]

    # Nonexistent --env-file fails fast with exit code 1
    rc_bad_env = launcher.main(["--env-file", str(tmp_path / "missing.env"), "--print-config"])
    assert rc_bad_env == 1


def test_cli_print_config_does_not_write_files(tmp_path: Path) -> None:
    """Real subprocess invocation with --print-config returns valid JSON without disk writes."""
    state_dir = tmp_path / "readonly_state"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "prepare_dataset_local.py"),
            "--print-config",
            "--device",
            "cpu",
            "--state-dir",
            str(state_dir),
            "--remote",
            "gdrive:smoke_preview",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert not state_dir.exists()
    payload = json.loads(proc.stdout)
    assert payload["resolved_device"] == "cpu"
    assert payload["rclone_backend"] == "rclone"
    assert payload["rclone_remote"] == "gdrive:smoke_preview"
    assert payload["profile"]["name"] == "cpu_fallback"
    assert payload["commands"]["run_pipeline"][-1] == "--sync-state"


def test_rclone_drive_chunk_and_vae_fp8_compile_cache_name(tmp_path: Path) -> None:
    """drive_chunk_mb appends --drive-chunk-size and vae_fp8 separates Inductor cache keys."""
    from fp8_pipeline.encoders import build_compile_cache_filename
    from fp8_pipeline.uploader import build_rclone_rcat_cmd

    cfg = load_config(ROOT / "config_server_10m.yaml")
    cmd = build_rclone_rcat_cmd("gdrive:udit_fp8_dataset/shards_512/a.tar", 1024, cfg)
    assert "--drive-chunk-size" in cmd
    assert cmd[cmd.index("--drive-chunk-size") + 1] == "64M"

    cfg.rclone.drive_chunk_mb = 0
    cmd_default = build_rclone_rcat_cmd("gdrive:udit_fp8_dataset/shards_512/a.tar", 1024, cfg)
    assert "--drive-chunk-size" not in cmd_default

    cfg.runtime.vae_fp8 = True
    name_fp8 = build_compile_cache_filename(cfg, device="cuda")
    cfg.runtime.vae_fp8 = False
    name_bf16 = build_compile_cache_filename(cfg, device="cuda")
    if name_fp8 is not None and name_bf16 is not None:
        assert "v1fp8" in name_fp8
        assert "v1fp8" not in name_bf16
        assert name_fp8 != name_bf16


def test_async_upload_worker_decoupled_queue_size_and_4_parallel_uploaders(
    tmp_path: Path,
) -> None:
    """Verify upload_queue_size decouples ready-shard buffer from 4 parallel upload threads."""
    import io
    import threading
    import time

    import torch
    from fp8_pipeline.fp8 import quantize_fp8_e4m3fn
    from fp8_pipeline.orchestrator import ShardUploadJob, _AsyncUploadWorker
    from fp8_pipeline.packing import EncodedSample, pack_samples_to_bytesio
    from fp8_pipeline.state import PipelineStateDB, build_metadata_parquet_bytes

    cfg = load_config(ROOT / "config_server_10m.yaml")
    cfg.env.state_dir = tmp_path / "state_u4_q6"
    assert cfg.runtime.upload_workers == 4
    assert cfg.runtime.upload_queue_size == 6

    all_workers_busy = threading.Event()
    release_uploads = threading.Event()
    lock = threading.Lock()
    active = 0
    max_active = 0

    class _BlockingUploader:
        def upload_shard_and_metadata(
            self,
            shard_name: str,
            resolution_tier: int,
            tar_buffer: io.BytesIO,
            metadata_part_name: str,
            metadata_parquet_bytes: bytes,
            state_db: PipelineStateDB,
        ) -> tuple[str, str]:
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
                if active == 4:
                    all_workers_busy.set()
            release_uploads.wait(timeout=5.0)
            with lock:
                active -= 1
            return (
                f"gdrive:test/shards_{resolution_tier}/{shard_name}",
                f"gdrive:test/metadata/{metadata_part_name}",
            )

        def push_remote_state(self, state_db: PipelineStateDB) -> bool:
            return True

    def _make_job(idx: int) -> ShardUploadJob:
        packed = pack_samples_to_bytesio(
            samples=[
                EncodedSample(
                    sample_uid=f"base:u4:{idx}",
                    sample_key=f"u{idx:04d}_512",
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
            shuffle_seed=42 + idx,
        )
        return ShardUploadJob(
            packed=packed,
            metadata_part_name=f"part_{idx:06d}.parquet",
            metadata_parquet_bytes=build_metadata_parquet_bytes(packed.metadata_rows),
        )

    reports: list[Any] = []
    with PipelineStateDB(cfg.state_db_path) as db:
        worker = _AsyncUploadWorker(
            cfg,
            db,
            _BlockingUploader(),  # type: ignore[arg-type]
            reports,
            sync_state=False,
        )
        assert worker.queue_maxsize == 6
        assert len(worker._threads) == 4

        # First 4 shards occupy all 4 active upload threads.
        for idx in range(4):
            worker.submit(_make_job(idx))
        assert all_workers_busy.wait(timeout=5.0), "Expected all 4 uploaders to run concurrently"

        # Next 6 ready shards must enqueue without blocking while all 4 uploaders are busy.
        t0 = time.monotonic()
        for idx in range(4, 10):
            worker.submit(_make_job(idx))
        assert (time.monotonic() - t0) < 1.0
        assert worker.queue_size == 6

        release_uploads.set()
        worker.join_and_close()

    assert max_active == 4
    assert len(reports) == 10

    # Backward compatibility: upload_queue_size=None defaults queue maxsize to upload_workers.
    cfg_default = load_config(ROOT / "config.yaml")
    cfg_default.env.state_dir = tmp_path / "state_default_q"
    assert cfg_default.runtime.upload_queue_size is None
    with PipelineStateDB(cfg_default.state_db_path) as db_def:
        worker_def = _AsyncUploadWorker(
            cfg_default,
            db_def,
            _BlockingUploader(),  # type: ignore[arg-type]
            [],
            sync_state=False,
            upload_workers=2,
        )
        assert worker_def.queue_maxsize == 2
        worker_def.join_and_close()


def test_rolling_booru_skip_committed_wds_parallel_and_parquet_rg_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify rolling booru feeder, committed-bucket skip, parallel WDS, and Parquet RG skip."""
    import io
    import tarfile
    import threading
    import time

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from fp8_pipeline import sources as sources_mod
    from fp8_pipeline.sources import (
        RawStreamSample,
        interleave_weighted_sources,
        stream_booru_tar_source,
        stream_hf_parquet_image_source,
        stream_hf_webdataset_tar_source,
    )
    from fp8_pipeline.state import PipelineStateDB
    from PIL import Image

    cfg = load_config(ROOT / "config_server_10m.yaml")
    cfg.env.state_dir = tmp_path / "state_stream"
    cfg.filters.min_file_bytes = 100
    cfg.filters.min_artist_character_freq = 1

    arr = np.full((512, 512, 3), 128, dtype=np.uint8)
    img_buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(img_buf, format="PNG")
    png_bytes = img_buf.getvalue()

    # 1. Build 3 Danbooru buckets (0, 1, 2) with 2 posts each + tail noise entry to test early break
    ids = [1000, 2000, 1001, 2001, 1002, 2002]
    idx_tbl = pa.table(
        {
            "id": ids,
            "created_at": ["2024-01-01"] * len(ids),
            "score": [50] * len(ids),
            "fav_count": [50] * len(ids),
            "rating": ["g"] * len(ids),
            "image_width": [512] * len(ids),
            "image_height": [512] * len(ids),
            "file_size": [len(png_bytes)] * len(ids),
            "file_ext": ["png"] * len(ids),
            "is_deleted": [False] * len(ids),
            "is_banned": [False] * len(ids),
            "tag_string_general": ["1girl solo"] * len(ids),
            "tag_string_character": ["hero"] * len(ids),
            "tag_string_copyright": ["orig"] * len(ids),
            "tag_string_artist": ["art1"] * len(ids),
            "tag_string_meta": [""] * len(ids),
        }
    )
    cfg.env.state_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(idx_tbl, cfg.env.state_dir / "danbooru_index_base.parquet")

    bucket_tars: dict[int, bytes] = {}
    for b_id, b_pids in ((0, [1000, 2000]), (1, [1001, 2001]), (2, [1002, 2002])):
        tb = io.BytesIO()
        with tarfile.open(fileobj=tb, mode="w") as tf:
            for pid in b_pids:
                info = tarfile.TarInfo(name=f"{pid}.png")
                info.size = len(png_bytes)
                tf.addfile(info, io.BytesIO(png_bytes))
            # Trailing noise file that should NOT be scanned once all wanted PIDs are matched.
            tail = tarfile.TarInfo(name="9999999.png")
            tail.size = len(png_bytes)
            tf.addfile(tail, io.BytesIO(png_bytes))
        bucket_tars[b_id] = tb.getvalue()

    opened_buckets: list[int] = []
    open_lock = threading.Lock()

    def _fake_open_booru(
        repo_id: str, filename: str, hf_token: str | None, http_cfg: Any
    ) -> io.BytesIO:
        b_id = int(Path(filename).stem.split("-")[-1])
        with open_lock:
            opened_buckets.append(b_id)
        return io.BytesIO(bucket_tars[b_id])

    monkeypatch.setattr(sources_mod, "open_hf_resumable_stream", _fake_open_booru)

    with PipelineStateDB(cfg.state_db_path) as db:
        # Mark bucket 0's posts (1000, 2000) as already committed without completed_archives entry.
        db.commit_uploaded_shard(
            shard_name="base_512px_000000.tar",
            pool="base",
            resolution_tier=512,
            remote_path="gdrive:test/shards_512/base_512px_000000.tar",
            metadata_remote_path="gdrive:test/metadata/part_000000.parquet",
            num_samples=2,
            size_bytes=2048,
            metadata_size_bytes=128,
            sha256="a" * 64,
            sample_records=[
                ("base:danbooru2026:1000", "1000", "danbooru2026", "base"),
                ("base:danbooru2026:2000", "2000", "danbooru2026", "base"),
            ],
            completed_archives=[],
        )
        finished_b: list[str] = []
        b_stats: dict[str, Any] = {}
        got_b = list(
            stream_booru_tar_source(
                repo_id="nyanko-devs/danbooru2026",
                metadata_file="metadata/posts-snapshot.parquet",
                tar_pattern="original/data-{bucket:04d}.tar",
                source_name="danbooru2026",
                pool="base",
                cfg=cfg,
                min_short_side=512,
                max_text_len_512=64,
                max_text_len_1024=64,
                priority_years=(2018, 2026),
                min_percentile=0.0,
                target_count=100,
                state_db=db,
                seed=42,
                target_buckets=[0, 1, 2],
                bucket_batch_size=1,  # crosses multiple batches continuously via rolling feeder
                archive_workers=2,
                defer_decode=True,
                stats_out=b_stats,
                on_archive_finished=lambda _p, _s, a: finished_b.append(a),
            )
        )

    assert sorted(int(s.orig_id) for s in got_b) == [1001, 1002, 2001, 2002]
    assert 0 not in opened_buckets  # 100%-committed bucket skipped without HTTP open!
    assert sorted(opened_buckets) == [1, 2]
    assert b_stats["scanned_members"] == 4  # stopped before scanning trailing 9999999.png!
    assert len(finished_b) == 3

    # 2. Parallel WebDataset tar streaming (archive_workers=2)
    wds_tars: dict[str, bytes] = {}
    for name in ("a.tar", "b.tar"):
        wb = io.BytesIO()
        with tarfile.open(fileobj=wb, mode="w") as tf:
            for j in range(3):
                im = tarfile.TarInfo(name=f"s{j}.png")
                im.size = len(png_bytes)
                tf.addfile(im, io.BytesIO(png_bytes))
                txt_b = f"caption {name} {j}".encode()
                tx = tarfile.TarInfo(name=f"s{j}.txt")
                tx.size = len(txt_b)
                tf.addfile(tx, io.BytesIO(txt_b))
        wds_tars[name] = wb.getvalue()

    class _FakeHfApi:
        def __init__(self, **_kw: Any) -> None:
            pass

        def list_repo_files(self, **_kw: Any) -> list[str]:
            return ["a.tar", "b.tar"]

    wds_active = 0
    wds_max_active = 0
    wds_lock = threading.Lock()

    class _SlowBytesIO(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            time.sleep(0.01)
            return super().read(size)

        def close(self) -> None:
            nonlocal wds_active
            with wds_lock:
                wds_active -= 1
            super().close()

    def _fake_open_wds(
        repo_id: str, filename: str, hf_token: str | None, http_cfg: Any
    ) -> _SlowBytesIO:
        nonlocal wds_active, wds_max_active
        with wds_lock:
            wds_active += 1
            wds_max_active = max(wds_max_active, wds_active)
        return _SlowBytesIO(wds_tars[filename])

    monkeypatch.setattr(sources_mod, "HfApi", _FakeHfApi)
    monkeypatch.setattr(sources_mod, "open_hf_resumable_stream", _fake_open_wds)
    wds_done: list[str] = []
    wds_samples = list(
        stream_hf_webdataset_tar_source(
            repo_id="org/wds",
            tar_glob="*.tar",
            source_name="anime_vlm:wds",
            pool="base",
            cfg=cfg,
            min_short_side=512,
            max_text_len_512=64,
            max_text_len_1024=64,
            defer_decode=True,
            archive_workers=2,
            on_archive_finished=lambda _p, _s, a: wds_done.append(a),
        )
    )
    assert len(wds_samples) == 6
    assert wds_max_active == 2
    assert sorted(wds_done) == ["a.tar", "b.tar"]

    # 3. Parquet columnar RG skip when RG 0 is already 100% committed in state_db
    pq_tbl = pa.table(
        {
            "id": ["p0", "p1", "p2", "p3"],
            "image": [png_bytes] * 4,
            "prompt": [f"cap {i}" for i in range(4)],
        }
    )
    pq_buf = io.BytesIO()
    pq.write_table(pq_tbl, pq_buf, row_group_size=2)
    pq_bytes = pq_buf.getvalue()

    class _MemFS:
        def open(self, _path: str, _mode: str = "rb") -> io.BytesIO:
            return io.BytesIO(pq_bytes)

    with PipelineStateDB(tmp_path / "state_pq" / "state.db") as db_pq:
        db_pq.commit_uploaded_shard(
            shard_name="base_512px_000000.tar",
            pool="base",
            resolution_tier=512,
            remote_path="gdrive:test/s0.tar",
            metadata_remote_path="gdrive:test/p0.parquet",
            num_samples=2,
            size_bytes=1024,
            metadata_size_bytes=64,
            sha256="c" * 64,
            sample_records=[
                ("base:pq_src:p0", "p0", "pq_src", "base"),
                ("base:pq_src:p1", "p1", "pq_src", "base"),
            ],
            completed_archives=[],
        )
        pq_out = list(
            stream_hf_parquet_image_source(
                repo_id="org/pq",
                parquet_glob="*.parquet",
                source_name="pq_src",
                pool="base",
                cfg=cfg,
                min_short_side=512,
                max_text_len_512=64,
                max_text_len_1024=64,
                state_db=db_pq,
                defer_decode=True,
                fs_override=_MemFS(),
                pq_files_override=["shard_0.parquet"],
            )
        )
    assert [s.orig_id for s in pq_out] == ["p2", "p3"]

    # 4. interleave_weighted_sources wakes immediately when a non-chosen source becomes ready
    release_b = threading.Event()
    stop_a = threading.Event()

    def _stalled_a():
        stop_a.wait(timeout=2.0)
        if False:
            yield

    def _delayed_b():
        release_b.wait(timeout=2.0)
        yield RawStreamSample(
            sample_uid="base:b:0",
            orig_id="0",
            source="b",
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

    gen = interleave_weighted_sources(
        {"a": _stalled_a(), "b": _delayed_b()},
        {"a": 0.99, "b": 0.01},
        seed=42,
        prefetch_per_source=4,
    )
    threading.Timer(0.01, release_b.set).start()
    t0 = time.monotonic()
    first = next(gen)
    elapsed = time.monotonic() - t0
    stop_a.set()
    gen.close()
    assert first.source == "b"
    assert elapsed < 0.045  # woke via Event rather than sleeping full 50ms timeout

    # 5. Rolling booru feeder exceptions must propagate (not be swallowed as clean EOF)
    def _boom_load(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("corrupt parquet index")

    monkeypatch.setattr(sources_mod, "load_booru_parquet_records", _boom_load)
    with pytest.raises(RuntimeError, match="corrupt parquet index"):
        list(
            stream_booru_tar_source(
                repo_id="nyanko-devs/danbooru2026",
                metadata_file="metadata/posts-snapshot.parquet",
                tar_pattern="original/data-{bucket:04d}.tar",
                source_name="danbooru2026",
                pool="base",
                cfg=cfg,
                min_short_side=512,
                max_text_len_512=64,
                max_text_len_1024=64,
                priority_years=(2018, 2026),
                min_percentile=0.0,
                target_count=100,
                seed=42,
                target_buckets=[0, 1],
                bucket_batch_size=1,
                archive_workers=2,
            )
        )


def test_bucket_sorted_danbooru_index_pruning_and_legacy_fallback(tmp_path: Path) -> None:
    """Verify bucket-sorted Danbooru index prunes row groups via footer stats cleanly."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from fp8_pipeline.sources import build_danbooru_index_parquet, load_booru_parquet_records

    cfg = load_config(ROOT / "config_server_10m.yaml")
    cfg.env.state_dir = tmp_path / "state_bucket_idx"
    cfg.filters.min_file_bytes = 100

    # Build a raw posts-snapshot parquet spanning 40 buckets (ids 0..3999)
    n = 4000
    raw_pq = tmp_path / "raw_posts.parquet"
    raw_tbl = pa.table(
        {
            "id": list(range(n)),
            "created_at": ["2024-05-01"] * n,
            "score": [100] * n,
            "fav_count": [100] * n,
            "rating": ["g"] * n,
            "image_width": [1024] * n,
            "image_height": [1024] * n,
            "file_size": [50000] * n,
            "file_ext": ["jpg"] * n,
            "is_deleted": [False] * n,
            "is_banned": [False] * n,
            "tag_string_general": ["1girl solo"] * n,
            "tag_string_character": [""] * n,
            "tag_string_copyright": [""] * n,
            "tag_string_artist": [""] * n,
            "tag_string_meta": [""] * n,
        }
    )
    pq.write_table(raw_tbl, raw_pq)

    idx_pq = cfg.env.state_dir / "danbooru_index_base.parquet"
    build_danbooru_index_parquet(
        raw_pq,
        idx_pq,
        min_short_side=512,
        min_file_bytes=cfg.filters.min_file_bytes,
        max_aspect_ratio=cfg.filters.max_aspect_ratio,
    )
    pf = pq.ParquetFile(idx_pq)
    assert "bucket" in pf.schema_arrow.names
    assert pf.num_row_groups > 1

    recs = load_booru_parquet_records(
        idx_pq,
        source_name="danbooru2026",
        min_short_side=512,
        min_file_bytes=cfg.filters.min_file_bytes,
        max_aspect_ratio=cfg.filters.max_aspect_ratio,
        target_buckets=[7, 42],
    )
    assert len(recs) == 8  # 4 posts per bucket across 0..3999
    assert {r.post_id % 1000 for r in recs} == {7, 42}
