#!/usr/bin/env python3
"""Local / server runner for Zero-Disk FP8 dataset preparation over rclone (no Colab)."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

# Keep allocator, HF Xet, and TorchInductor caches aligned with the streaming pipeline.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config_server_10m.yaml"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fp8_pipeline.config import load_config, load_dotenv  # noqa: E402

logger = logging.getLogger("prepare_dataset_local")


@dataclass(frozen=True)
class HardwareInfo:
    """Detected host GPU, CPU, and system RAM specifications."""

    gpu_name: str | None
    gpu_vram_gb: float
    cpu_count: int
    ram_gb: float
    cuda_available: bool
    gpu_sm: tuple[int, int] | None = None


@dataclass(frozen=True)
class HardwareProfile:
    """Calibrated FP8 pipeline runtime and PCA settings for a hardware tier."""

    name: str
    accelerator: str
    vram_ceiling_gb: float
    batch_size_512: int
    batch_size_1024: int
    pca_batch_size: int
    qwen_quantization: str
    text_weight_only_quant: str
    compile_vae: bool
    compile_dino: bool
    compile_qwen: bool
    dino_compile_mode: str
    qwen_compile_mode: str
    cudnn_benchmark: bool
    isolate_gpu_process: bool
    shard_target_mb: int
    shard_max_mb: int
    max_buffered_rgb_items: int
    prefetch_queue_size: int
    prefetch_per_source: int
    decode_workers: int
    danbooru_stream_workers: int
    upload_workers: int
    push_every_n_shards: int
    push_every_sec: int
    upload_queue_size: int = 6
    vae_fp8: bool = False
    booru_bucket_batch_size: int = 25
    drive_chunk_mb: int = 64


def _supports_native_fp8(hw: HardwareInfo) -> bool:
    """Return True if the GPU supports native FP8 E4M3 Tensor Cores (Ada/Hopper/Blackwell)."""
    if hw.gpu_sm is not None:
        return hw.gpu_sm >= (8, 9)
    name = (hw.gpu_name or "").upper()
    return any(
        tok in name
        for tok in (
            "RTX 50",
            "RTX 40",
            "RTX PRO 6000",
            "RTX PRO 5000",
            "RTX PRO 4000",
            "BLACKWELL",
            "B100",
            "B200",
            "H100",
            "H200",
            "L40",
            "L4",
        )
    )


def _parse_sm_token(token: str) -> tuple[int, int] | None:
    """Parse `nvidia-smi` compute_cap strings like `'12.0'` or `'8.9'`."""
    text = token.strip()
    if "." not in text:
        return None
    parts = text.split(".", 1)
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _parse_nvidia_smi_rows(
    stdout: str,
) -> list[tuple[str, str, str, float, tuple[int, int] | None]]:
    """Parse `nvidia-smi --query-gpu=index,uuid,name,memory.total[,compute_cap]` CSV rows."""
    rows: list[tuple[str, str, str, float, tuple[int, int] | None]] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        idx, uuid = parts[0], parts[1]
        sm: tuple[int, int] | None = None
        if len(parts) >= 5 and _parse_sm_token(parts[-1]) is not None:
            sm = _parse_sm_token(parts[-1])
            mem_str = parts[-2]
            name = ", ".join(parts[2:-2]).strip()
        else:
            mem_str = parts[-1]
            name = ", ".join(parts[2:-1]).strip()
        try:
            mem_mib = float(mem_str.split()[0])
        except ValueError:
            continue
        rows.append((idx, uuid, name, mem_mib / 1024.0, sm))
    return rows


def _select_visible_gpu(
    rows: list[tuple[str, str, str, float, tuple[int, int] | None]],
    cuda_visible_devices: str | None,
) -> tuple[str, float, tuple[int, int] | None] | None:
    """Pick the GPU that maps to `cuda:0` under `CUDA_VISIBLE_DEVICES`."""
    if not rows:
        return None
    if cuda_visible_devices is None:
        _, _, name, vram_gb, sm = rows[0]
        return name, vram_gb, sm

    tokens = [tok.strip() for tok in cuda_visible_devices.split(",") if tok.strip()]
    if not tokens or tokens[0] in {"-1", "NoDevFiles", "none"}:
        return None
    first = tokens[0]
    for idx, uuid, name, vram_gb, sm in rows:
        if idx == first or uuid == first or uuid.startswith(first):
            return name, vram_gb, sm
    # Fall back to GPU 0 if CUDA_VISIBLE_DEVICES uses a MIG or non-matching alias.
    _, _, name, vram_gb, sm = rows[0]
    return name, vram_gb, sm


def detect_ram_gb(meminfo_path: Path = Path("/proc/meminfo")) -> float:
    """Detect total host system RAM in GiB from `/proc/meminfo` or POSIX `sysconf`."""
    try:
        if meminfo_path.is_file():
            for line in meminfo_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return float(pages * page_size) / (1024.0**3)
    except (AttributeError, OSError, ValueError):
        pass
    return 16.0


def detect_hardware(
    *,
    requested_device: str = "auto",
    nvidia_smi_runner: Any = subprocess.run,
    env: dict[str, str] | None = None,
) -> HardwareInfo:
    """Detect GPU name/VRAM, CPU cores, and system RAM without requiring Colab."""
    env_map = os.environ if env is None else env
    cpu_count = max(1, int(os.cpu_count() or 4))
    ram_gb = detect_ram_gb()
    req = requested_device.strip().lower()

    if req == "cpu":
        return HardwareInfo(
            gpu_name=None,
            gpu_vram_gb=0.0,
            cpu_count=cpu_count,
            ram_gb=ram_gb,
            cuda_available=False,
        )

    cuda_visible = env_map.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible is not None and cuda_visible.strip() in {"", "-1", "NoDevFiles", "none"}:
        return HardwareInfo(
            gpu_name=None,
            gpu_vram_gb=0.0,
            cpu_count=cpu_count,
            ram_gb=ram_gb,
            cuda_available=False,
        )

    gpu_name: str | None = None
    gpu_vram_gb = 0.0
    gpu_sm: tuple[int, int] | None = None
    if shutil.which("nvidia-smi") is not None or nvidia_smi_runner is not subprocess.run:
        try:
            proc = nvidia_smi_runner(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,name,memory.total,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            if proc.returncode == 0 and proc.stdout:
                picked = _select_visible_gpu(_parse_nvidia_smi_rows(proc.stdout), cuda_visible)
                if picked is not None:
                    gpu_name, gpu_vram_gb, gpu_sm = picked
        except Exception as exc:
            logger.debug("nvidia-smi probe failed (%s); trying torch.cuda fallback.", exc)

    if gpu_name is None:
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                gpu_name = str(props.name)
                gpu_vram_gb = float(props.total_memory) / (1024.0**3)
                gpu_sm = (int(props.major), int(props.minor))
        except Exception as exc:
            logger.debug("torch.cuda probe failed: %s", exc)

    return HardwareInfo(
        gpu_name=gpu_name,
        gpu_vram_gb=round(gpu_vram_gb, 2),
        cpu_count=cpu_count,
        ram_gb=round(ram_gb, 2),
        cuda_available=gpu_name is not None and gpu_vram_gb > 0.0,
        gpu_sm=gpu_sm,
    )


def select_hardware_profile(hw: HardwareInfo) -> HardwareProfile:
    """Choose a calibrated GPU/CPU profile and clamp CPU/RAM workers for rclone safety."""
    if not hw.cuda_available:
        decode_w = max(1, min(4, hw.cpu_count - 1)) if hw.cpu_count > 1 else 1
        return HardwareProfile(
            name="cpu_fallback",
            accelerator="auto",
            vram_ceiling_gb=4.0,
            batch_size_512=2,
            batch_size_1024=1,
            pca_batch_size=4,
            qwen_quantization="none",
            text_weight_only_quant="none",
            compile_vae=False,
            compile_dino=False,
            compile_qwen=False,
            dino_compile_mode="none",
            qwen_compile_mode="none",
            cudnn_benchmark=False,
            isolate_gpu_process=False,
            shard_target_mb=256,
            shard_max_mb=512,
            max_buffered_rgb_items=32,
            prefetch_queue_size=32,
            prefetch_per_source=8,
            decode_workers=decode_w,
            danbooru_stream_workers=1,
            upload_workers=1,
            upload_queue_size=2,
            push_every_n_shards=10,
            push_every_sec=900,
        )

    vram = hw.gpu_vram_gb
    if vram >= 90.0:
        base = HardwareProfile(
            name="gpu_96gb_plus",
            accelerator="cuda",
            vram_ceiling_gb=88.0,
            batch_size_512=96,
            batch_size_1024=24,
            pca_batch_size=128,
            qwen_quantization="none",
            text_weight_only_quant="none",
            compile_vae=True,
            compile_dino=True,
            compile_qwen=True,
            dino_compile_mode="reduce-overhead",
            qwen_compile_mode="reduce-overhead",
            cudnn_benchmark=True,
            isolate_gpu_process=True,
            shard_target_mb=480,
            shard_max_mb=512,
            max_buffered_rgb_items=1536,
            prefetch_queue_size=1536,
            prefetch_per_source=192,
            decode_workers=32,
            danbooru_stream_workers=14,
            upload_workers=4,
            push_every_n_shards=50,
            push_every_sec=1200,
        )
    elif vram >= 72.0:
        base = HardwareProfile(
            name="gpu_80gb",
            accelerator="cuda",
            vram_ceiling_gb=72.0,
            batch_size_512=80,
            batch_size_1024=20,
            pca_batch_size=96,
            qwen_quantization="none",
            text_weight_only_quant="none",
            compile_vae=True,
            compile_dino=True,
            compile_qwen=True,
            dino_compile_mode="reduce-overhead",
            qwen_compile_mode="reduce-overhead",
            cudnn_benchmark=True,
            isolate_gpu_process=True,
            shard_target_mb=480,
            shard_max_mb=512,
            max_buffered_rgb_items=1024,
            prefetch_queue_size=1024,
            prefetch_per_source=128,
            decode_workers=24,
            danbooru_stream_workers=10,
            upload_workers=4,
            push_every_n_shards=50,
            push_every_sec=1200,
        )
    elif vram >= 38.0:
        ceiling = 43.0 if vram >= 46.0 else 36.0
        base = HardwareProfile(
            name="gpu_40_48gb",
            accelerator="cuda",
            vram_ceiling_gb=ceiling,
            batch_size_512=48,
            batch_size_1024=12,
            pca_batch_size=64,
            qwen_quantization="none",
            text_weight_only_quant="none",
            compile_vae=True,
            compile_dino=True,
            compile_qwen=True,
            dino_compile_mode="reduce-overhead",
            qwen_compile_mode="reduce-overhead",
            cudnn_benchmark=True,
            isolate_gpu_process=True,
            shard_target_mb=480,
            shard_max_mb=512,
            max_buffered_rgb_items=576,
            prefetch_queue_size=512,
            prefetch_per_source=64,
            decode_workers=12,
            danbooru_stream_workers=8,
            upload_workers=4,
            upload_queue_size=6,
            push_every_n_shards=50,
            push_every_sec=1200,
        )
    elif vram >= 30.0:
        base = HardwareProfile(
            name="gpu_32gb",
            accelerator="cuda",
            vram_ceiling_gb=28.0,
            batch_size_512=40,
            batch_size_1024=10,
            pca_batch_size=48,
            qwen_quantization="none",
            text_weight_only_quant="none",
            compile_vae=True,
            compile_dino=True,
            compile_qwen=True,
            dino_compile_mode="reduce-overhead",
            qwen_compile_mode="reduce-overhead",
            cudnn_benchmark=True,
            isolate_gpu_process=True,
            shard_target_mb=480,
            shard_max_mb=512,
            max_buffered_rgb_items=480,
            prefetch_queue_size=480,
            prefetch_per_source=56,
            decode_workers=12,
            danbooru_stream_workers=8,
            upload_workers=4,
            upload_queue_size=6,
            push_every_n_shards=40,
            push_every_sec=1200,
        )
    elif vram >= 20.0:
        base = HardwareProfile(
            name="gpu_24gb",
            accelerator="cuda",
            vram_ceiling_gb=21.0,
            batch_size_512=32,
            batch_size_1024=8,
            pca_batch_size=32,
            qwen_quantization="none",
            text_weight_only_quant="none",
            compile_vae=True,
            compile_dino=True,
            compile_qwen=True,
            dino_compile_mode="reduce-overhead",
            qwen_compile_mode="reduce-overhead",
            cudnn_benchmark=True,
            isolate_gpu_process=True,
            shard_target_mb=480,
            shard_max_mb=512,
            max_buffered_rgb_items=384,
            prefetch_queue_size=384,
            prefetch_per_source=48,
            decode_workers=10,
            danbooru_stream_workers=8,
            upload_workers=4,
            upload_queue_size=6,
            push_every_n_shards=50,
            push_every_sec=1200,
        )
    elif vram >= 14.5:
        base = HardwareProfile(
            name="gpu_16gb",
            accelerator="cuda",
            vram_ceiling_gb=14.0,
            batch_size_512=24,
            batch_size_1024=6,
            pca_batch_size=24,
            qwen_quantization="none",
            text_weight_only_quant="none",
            compile_vae=True,
            compile_dino=True,
            compile_qwen=True,
            dino_compile_mode="default",
            qwen_compile_mode="default",
            cudnn_benchmark=True,
            isolate_gpu_process=True,
            shard_target_mb=480,
            shard_max_mb=512,
            max_buffered_rgb_items=256,
            prefetch_queue_size=256,
            prefetch_per_source=32,
            decode_workers=8,
            danbooru_stream_workers=8,
            upload_workers=4,
            upload_queue_size=6,
            push_every_n_shards=30,
            push_every_sec=1200,
        )
    elif vram >= 11.0:
        base = HardwareProfile(
            name="gpu_12gb",
            accelerator="cuda",
            vram_ceiling_gb=10.0,
            batch_size_512=16,
            batch_size_1024=4,
            pca_batch_size=16,
            qwen_quantization="torchao_int8_wo",
            text_weight_only_quant="int8",
            compile_vae=True,
            compile_dino=True,
            compile_qwen=False,
            dino_compile_mode="default",
            qwen_compile_mode="default",
            cudnn_benchmark=True,
            isolate_gpu_process=False,
            shard_target_mb=384,
            shard_max_mb=512,
            max_buffered_rgb_items=192,
            prefetch_queue_size=192,
            prefetch_per_source=32,
            decode_workers=6,
            danbooru_stream_workers=4,
            upload_workers=1,
            upload_queue_size=4,
            push_every_n_shards=25,
            push_every_sec=1200,
        )
    else:
        fp8_capable = _supports_native_fp8(hw)
        if fp8_capable:
            # Native FP8 Tensor Core tier (e.g. RTX 5060 Ti 8 GB / RTX 4060 8 GB):
            # Fused FP8 VAE + compiled BF16 DINOv3/Qwen3.5 runs ~55 img/s in ~4.1 GB peak VRAM.
            base = HardwareProfile(
                name="gpu_8gb",
                accelerator="cuda",
                vram_ceiling_gb=round(min(6.5, max(4.5, vram * 0.82)), 2),
                batch_size_512=16,
                batch_size_1024=4,
                pca_batch_size=16,
                qwen_quantization="none",
                text_weight_only_quant="none",
                compile_vae=True,
                compile_dino=True,
                compile_qwen=True,
                dino_compile_mode="reduce-overhead",
                qwen_compile_mode="reduce-overhead",
                cudnn_benchmark=True,
                isolate_gpu_process=False,
                shard_target_mb=256,
                shard_max_mb=512,
                max_buffered_rgb_items=192,
                prefetch_queue_size=192,
                prefetch_per_source=24,
                decode_workers=6,
                danbooru_stream_workers=8,
                upload_workers=4,
                upload_queue_size=6,
                push_every_n_shards=30,
                push_every_sec=1200,
                vae_fp8=True,
                booru_bucket_batch_size=10,
                drive_chunk_mb=64,
            )
        else:
            base = HardwareProfile(
                name="gpu_8gb",
                accelerator="cuda",
                vram_ceiling_gb=round(min(6.5, max(4.0, vram * 0.82)), 2),
                batch_size_512=8,
                batch_size_1024=2,
                pca_batch_size=8,
                qwen_quantization="torchao_int8_wo",
                text_weight_only_quant="int8",
                compile_vae=True,
                compile_dino=False,
                compile_qwen=False,
                dino_compile_mode="default",
                qwen_compile_mode="default",
                cudnn_benchmark=False,
                isolate_gpu_process=False,
                shard_target_mb=256,
                shard_max_mb=512,
                max_buffered_rgb_items=96,
                prefetch_queue_size=96,
                prefetch_per_source=16,
                decode_workers=4,
                danbooru_stream_workers=2,
                upload_workers=1,
                upload_queue_size=4,
                push_every_n_shards=25,
                push_every_sec=1200,
                vae_fp8=False,
                booru_bucket_batch_size=10,
                drive_chunk_mb=64,
            )

    # Clamp CPU threads and RAM-bound buffers for local desktops and memory-constrained servers.
    # Zero-copy streaming `rclone rcat` avoids duplicating 256 MB shards in RAM, so 4 uploaders
    # with up to 6 queued 256 MB shards (~3.5-4.5 GiB peak incl. rclone chunks & packing) fit on
    # 16 GB RAM hosts while keeping Google Drive uplink saturated across `.parquet`/commit pauses.
    # HTTP tar streaming threads are network I/O-bound, so allow > cpu_count // 2 to keep
    # downlink saturated across slow HF CDN streams and per-archive transitions.
    decode_workers = min(base.decode_workers, max(2, hw.cpu_count - 2))
    danbooru_workers = min(base.danbooru_stream_workers, max(4, hw.cpu_count * 2))

    upload_workers = base.upload_workers
    upload_queue_size = base.upload_queue_size
    shard_target_mb = base.shard_target_mb
    max_buf = base.max_buffered_rgb_items
    prefetch_q = base.prefetch_queue_size
    prefetch_src = base.prefetch_per_source
    isolate_gpu = base.isolate_gpu_process
    booru_bucket_batch_size = base.booru_bucket_batch_size
    vae_fp8 = base.vae_fp8 or (_supports_native_fp8(hw) and vram < 14.5)

    if hw.ram_gb <= 20.0:
        upload_workers = min(upload_workers, 4)
        upload_queue_size = min(upload_queue_size, 6)
        shard_target_mb = min(shard_target_mb, 256)
        max_buf = min(max_buf, 256)
        prefetch_q = min(prefetch_q, max_buf)
        prefetch_src = min(prefetch_src, 24)
        isolate_gpu = False
        booru_bucket_batch_size = min(booru_bucket_batch_size, 10)
    elif hw.ram_gb <= 40.0:
        upload_workers = min(upload_workers, 4)
        upload_queue_size = min(upload_queue_size, 6)
        cap_buf = max(512, base.batch_size_512 * 8)
        max_buf = min(max_buf, cap_buf)
        prefetch_q = min(prefetch_q, max_buf)
        prefetch_src = min(prefetch_src, 64)
    elif hw.ram_gb <= 80.0:
        upload_workers = min(upload_workers, 4)
        upload_queue_size = min(upload_queue_size, 6)

    return HardwareProfile(
        name=base.name,
        accelerator=base.accelerator,
        vram_ceiling_gb=base.vram_ceiling_gb,
        batch_size_512=base.batch_size_512,
        batch_size_1024=base.batch_size_1024,
        pca_batch_size=base.pca_batch_size,
        qwen_quantization=base.qwen_quantization,
        text_weight_only_quant=base.text_weight_only_quant,
        compile_vae=base.compile_vae,
        compile_dino=base.compile_dino,
        compile_qwen=base.compile_qwen,
        dino_compile_mode=base.dino_compile_mode,
        qwen_compile_mode=base.qwen_compile_mode,
        cudnn_benchmark=base.cudnn_benchmark,
        isolate_gpu_process=isolate_gpu,
        shard_target_mb=shard_target_mb,
        shard_max_mb=base.shard_max_mb,
        max_buffered_rgb_items=max_buf,
        prefetch_queue_size=prefetch_q,
        prefetch_per_source=prefetch_src,
        decode_workers=decode_workers,
        danbooru_stream_workers=danbooru_workers,
        upload_workers=upload_workers,
        upload_queue_size=upload_queue_size,
        push_every_n_shards=base.push_every_n_shards,
        push_every_sec=base.push_every_sec,
        vae_fp8=vae_fp8,
        booru_bucket_batch_size=booru_bucket_batch_size,
        drive_chunk_mb=base.drive_chunk_mb,
    )


def build_effective_config_dict(
    base_raw: dict[str, Any],
    *,
    base_config_path: Path,
    profile: HardwareProfile | None,
    remote_override: str | None = None,
    state_dir_override: Path | None = None,
    env_file_override: Path | None = None,
    sync_state_override: bool | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build a validated config dictionary forcing `rclone` backend and optional auto-tuning."""
    cfg_raw: dict[str, Any] = copy.deepcopy(base_raw)
    notes: list[str] = []

    env_sec = cfg_raw.setdefault("environment", {})
    if env_file_override is not None:
        resolved_env = env_file_override.resolve()
        env_sec["env_file"] = str(resolved_env)
    else:
        raw_env_file = Path(str(env_sec.get("env_file", ".env")))
        if not raw_env_file.is_absolute():
            candidate = (base_config_path.resolve().parent / raw_env_file).resolve()
            env_sec["env_file"] = str(candidate)

    if remote_override:
        env_sec["rclone_remote"] = remote_override
        notes.append(f"rclone_remote={remote_override}")
    if state_dir_override is not None:
        env_sec["state_dir"] = str(state_dir_override)
        notes.append(f"state_dir={state_dir_override}")

    rclone_sec = cfg_raw.setdefault("rclone", {})
    prev_backend = str(rclone_sec.get("backend", "rclone")).strip().lower()
    if prev_backend != "rclone":
        rclone_sec["backend"] = "rclone"
        notes.append(f"rclone.backend overridden: {prev_backend} -> rclone")

    if profile is not None:
        models_txt = cfg_raw.setdefault("models", {}).setdefault("text_encoder", {})
        models_txt["weight_only_quant"] = profile.text_weight_only_quant

        pca_sec = cfg_raw.setdefault("pca", {})
        pca_sec["batch_size"] = profile.pca_batch_size

        rt = cfg_raw.setdefault("runtime", {})
        rt["accelerator"] = profile.accelerator
        rt["vram_ceiling_gb"] = profile.vram_ceiling_gb
        rt["batch_size_512"] = profile.batch_size_512
        rt["batch_size_1024"] = profile.batch_size_1024
        rt["vae_fp8"] = profile.vae_fp8
        rt["compile_vae"] = profile.compile_vae
        rt["compile_dino"] = profile.compile_dino
        rt["compile_qwen"] = profile.compile_qwen
        rt["dino_compile_mode"] = profile.dino_compile_mode
        rt["qwen_compile_mode"] = profile.qwen_compile_mode
        rt["cudnn_benchmark"] = profile.cudnn_benchmark
        rt["qwen_quantization"] = profile.qwen_quantization
        rt["shard_target_mb"] = profile.shard_target_mb
        rt["shard_max_mb"] = profile.shard_max_mb
        rt["max_buffered_rgb_items"] = profile.max_buffered_rgb_items
        rt["prefetch_queue_size"] = profile.prefetch_queue_size
        rt["prefetch_per_source"] = profile.prefetch_per_source
        rt["decode_workers"] = profile.decode_workers
        rt["danbooru_stream_workers"] = profile.danbooru_stream_workers
        rt["booru_bucket_batch_size"] = profile.booru_bucket_batch_size
        rt["upload_workers"] = profile.upload_workers
        rt["upload_queue_size"] = profile.upload_queue_size
        rt["isolate_gpu_process"] = profile.isolate_gpu_process

        rclone_sec["drive_chunk_mb"] = profile.drive_chunk_mb

        ss = cfg_raw.setdefault("state_sync", {})
        ss["push_every_n_shards"] = profile.push_every_n_shards
        ss["push_every_sec"] = profile.push_every_sec
        notes.append(f"auto-tuned profile={profile.name}")

    if sync_state_override is not None:
        ss = cfg_raw.setdefault("state_sync", {})
        if bool(ss.get("enabled", False)) != sync_state_override:
            ss["enabled"] = sync_state_override
            notes.append(f"state_sync.enabled={sync_state_override}")

    return cfg_raw, notes


def materialize_effective_config(
    *,
    base_config_path: Path,
    profile: HardwareProfile | None,
    remote_override: str | None = None,
    state_dir_override: Path | None = None,
    env_file_override: Path | None = None,
    sync_state_override: bool | None = None,
    write_file: bool = True,
) -> tuple[Path, dict[str, Any], list[str]]:
    """Load base YAML, apply rclone/hardware overrides, and write resolved YAML if changed."""
    if not base_config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {base_config_path}")

    base_raw = yaml.safe_load(base_config_path.read_text(encoding="utf-8")) or {}
    eff_raw, notes = build_effective_config_dict(
        base_raw,
        base_config_path=base_config_path,
        profile=profile,
        remote_override=remote_override,
        state_dir_override=state_dir_override,
        env_file_override=env_file_override,
        sync_state_override=sync_state_override,
    )

    needs_materialized_file = bool(notes) or env_file_override is not None
    if not needs_materialized_file:
        load_config(base_config_path)
        return base_config_path.resolve(), eff_raw, notes

    state_dir = Path(
        os.environ.get(
            "STATE_DIR",
            str(eff_raw.get("environment", {}).get("state_dir", "pipeline_state")),
        )
    )
    if state_dir_override is not None:
        state_dir = state_dir_override
    if not state_dir.is_absolute():
        state_dir = REPO_ROOT / state_dir

    out_path = state_dir / "effective_server_config.yaml"
    if not write_file:
        return out_path, eff_raw, notes

    state_dir.mkdir(parents=True, exist_ok=True)
    header = (
        "# Auto-generated by scripts/prepare_dataset_local.py — do not commit.\n"
        f"# Source config: {base_config_path}\n"
    )
    rendered = header + yaml.safe_dump(eff_raw, sort_keys=False, allow_unicode=True)
    tmp_path = state_dir / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp_path.write_text(rendered, encoding="utf-8")
        # Validate through the canonical loader before atomically swapping into place.
        load_config(tmp_path)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return out_path, eff_raw, notes


def check_rclone_ready(
    remote_target: str,
    *,
    which_fn: Any = shutil.which,
    runner: Any = subprocess.run,
) -> str:
    """Verify `rclone` binary exists and the target remote (e.g. `gdrive:`) is configured."""
    if which_fn("rclone") is None:
        raise RuntimeError(
            "`rclone` not found on PATH. Install rclone and configure your Google Drive remote "
            "with `rclone config` before running this script."
        )

    remote_name = (
        remote_target.split(":", 1)[0].strip() if ":" in remote_target else remote_target.strip()
    )
    if not remote_name:
        raise RuntimeError(
            f"Invalid rclone_remote {remote_target!r}: expected '<remote>:<folder>' "
            "(for example 'gdrive:udit_fp8_dataset')."
        )
    expected_prefix = f"{remote_name}:"

    try:
        proc = runner(
            ["rclone", "listremotes"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("`rclone listremotes` timed out after 15s.") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to execute `rclone listremotes`: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(
            f"`rclone listremotes` failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    remotes = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    if expected_prefix not in remotes:
        configured = ", ".join(remotes) if remotes else "<none>"
        raise RuntimeError(
            f"rclone remote '{expected_prefix}' (from {remote_target!r}) is not configured. "
            f"Configured remotes: {configured}. "
            "Run `rclone config` or pass `--remote <name>:<path>`."
        )
    return expected_prefix


class _ActiveProcessRegistry:
    """Thread-safe tracker for parallel Phase-1 child processes with atomic cancellation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._procs: list[subprocess.Popen[str]] = []
        self._proc_new_session: dict[int, bool] = {}
        self.cancelled = threading.Event()

    def register(self, proc: subprocess.Popen[str], *, in_new_session: bool = False) -> bool:
        """Register `proc`; return False (without registering) if already cancelled."""
        with self._lock:
            if self.cancelled.is_set():
                return False
            self._procs.append(proc)
            self._proc_new_session[id(proc)] = bool(in_new_session)
            return True

    def unregister(self, proc: subprocess.Popen[str]) -> None:
        with self._lock:
            if proc in self._procs:
                self._procs.remove(proc)
            self._proc_new_session.pop(id(proc), None)

    def terminate_all(self, grace_sec: float = 5.0) -> None:
        """Mark cancelled, terminate all tracked processes/groups, and force-kill survivors."""
        self.cancelled.set()
        with self._lock:
            snapshot = [(p, self._proc_new_session.get(id(p), False)) for p in self._procs]
        for p, in_new_session in snapshot:
            use_pg = (
                in_new_session
                and os.name == "posix"
                and isinstance(p, subprocess.Popen)
                and getattr(p, "pid", None) is not None
            )
            if use_pg:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except OSError:
                    if p.poll() is None:
                        try:
                            p.terminate()
                        except OSError:
                            pass
            elif p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass
        deadline = time.monotonic() + max(0.0, grace_sec)
        for p, in_new_session in snapshot:
            use_pg = (
                in_new_session
                and os.name == "posix"
                and isinstance(p, subprocess.Popen)
                and getattr(p, "pid", None) is not None
            )
            if p.poll() is None:
                rem = max(0.0, deadline - time.monotonic())
                try:
                    p.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    if use_pg:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        except OSError:
                            try:
                                p.kill()
                            except OSError:
                                pass
                    else:
                        try:
                            p.kill()
                        except OSError:
                            pass
                    try:
                        p.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
            if use_pg:
                pg_deadline = max(deadline, time.monotonic() + 0.1)
                pg_deadline = min(pg_deadline, time.monotonic() + min(0.5, max(0.0, grace_sec)))
                while True:
                    try:
                        os.killpg(p.pid, 0)
                    except (ProcessLookupError, OSError):
                        break
                    if time.monotonic() >= pg_deadline:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except (ProcessLookupError, OSError):
                            pass
                        break
                    time.sleep(0.05)


def _terminate_then_kill(
    proc: subprocess.Popen[str],
    grace_sec: float = 5.0,
    *,
    in_new_session: bool = False,
) -> None:
    """Terminate a child process (or its POSIX process group), escalating to SIGKILL."""
    use_pg = (
        in_new_session
        and os.name == "posix"
        and isinstance(proc, subprocess.Popen)
        and getattr(proc, "pid", None) is not None
    )
    if not use_pg and proc.poll() is not None:
        return
    if use_pg:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            if proc.poll() is not None:
                return
            try:
                proc.terminate()
            except OSError:
                return
    else:
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=grace_sec)
    except subprocess.TimeoutExpired:
        if use_pg:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
        else:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
    else:
        if use_pg:
            # Child exited, but grandchildren may still linger in the process group holding pipes.
            pg_deadline = time.monotonic() + min(0.5, max(0.0, grace_sec))
            while True:
                try:
                    os.killpg(proc.pid, 0)
                except (ProcessLookupError, OSError):
                    break
                if time.monotonic() >= pg_deadline:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, OSError):
                        pass
                    break
                time.sleep(0.05)


def _run_captured_step(
    name: str,
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    active_procs: _ActiveProcessRegistry | list[subprocess.Popen[str]] | None = None,
    *,
    timeout_sec: float | None = 3600.0,
) -> tuple[str, float, str]:
    """Run a setup subprocess capturing merged output so parallel steps stay readable."""
    t0 = time.monotonic()
    if isinstance(active_procs, _ActiveProcessRegistry) and active_procs.cancelled.is_set():
        raise RuntimeError(f"Step [{name}] cancelled before start.")

    popen_kwargs: dict[str, Any] = {
        "cwd": cwd,
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
    }
    in_new_session = False
    if os.name == "posix":
        try:
            proc = subprocess.Popen(cmd, start_new_session=True, **popen_kwargs)
            in_new_session = True
        except TypeError as exc:
            if "start_new_session" not in str(exc):
                raise
            proc = subprocess.Popen(cmd, **popen_kwargs)
    else:
        proc = subprocess.Popen(cmd, **popen_kwargs)

    registered = False
    try:
        if isinstance(active_procs, _ActiveProcessRegistry):
            if not active_procs.register(proc, in_new_session=in_new_session):
                _terminate_then_kill(proc, in_new_session=in_new_session)
                raise RuntimeError(f"Step [{name}] cancelled after sibling failure.")
            registered = True
        elif active_procs is not None:
            active_procs.append(proc)
            registered = True

        try:
            stdout, _ = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired as exc:
            _terminate_then_kill(proc, in_new_session=in_new_session)
            partial = ""
            if proc.stdout is not None:
                try:
                    partial = proc.stdout.read() or ""
                except Exception:
                    partial = ""
            raise RuntimeError(
                f"Step [{name}] timed out after {timeout_sec:.1f}s:\n{partial}"
            ) from exc
        except BaseException:
            _terminate_then_kill(proc, in_new_session=in_new_session)
            raise
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if registered:
            if isinstance(active_procs, _ActiveProcessRegistry):
                active_procs.unregister(proc)
            elif active_procs is not None and proc in active_procs:
                active_procs.remove(proc)

    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Step [{name}] failed with exit code {proc.returncode} after {elapsed:.1f}s:\n{stdout}"
        )
    return name, elapsed, stdout


def _run_streaming_step(name: str, cmd: list[str], cwd: Path, env: dict[str, str]) -> int:
    """Run a long-running child process with live terminal output and clean signal forwarding."""
    t0 = time.monotonic()
    logger.info("Starting [%s]: %s", name, " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=cwd, env=env)

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    in_main_thread = True
    received_signals: list[int] = []

    def _on_sigint(_signum: int, _frame: Any) -> None:
        # On interactive terminal Ctrl+C the kernel delivers SIGINT to the foreground process
        # group directly; when non-interactive (nohup/systemd/docker/kill -INT), forward SIGINT.
        received_signals.append(signal.SIGINT)
        try:
            is_tty = sys.stdin is not None and sys.stdin.isatty()
        except Exception:
            is_tty = False
        if not is_tty and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        received_signals.append(signal.SIGTERM)
        if proc.poll() is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass

    try:
        signal.signal(signal.SIGINT, _on_sigint)
        signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:
        in_main_thread = False

    try:
        rc = proc.wait()
    finally:
        if in_main_thread:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)

    elapsed = time.monotonic() - t0
    if received_signals:
        logger.warning(
            "Step [%s] stopped after signal(s) %s with exit code %d in %.1fs.",
            name,
            sorted(set(received_signals)),
            rc,
            elapsed,
        )
    else:
        logger.info("Step [%s] exited with code %d in %.1fs.", name, rc, elapsed)
    return rc


def build_step_commands(
    *,
    python_exe: str,
    config_path: Path,
    resolved_device: str,
    pool: str,
    sync_state: bool,
    verify_vae: bool,
    skip_rclone_smoke: bool,
    skip_models: bool,
    skip_pca: bool,
    max_samples: int | None,
    synthetic_samples: int | None,
    flush_tail_on_shutdown: bool,
    dry_run: bool,
    local_only: bool,
) -> dict[str, list[str] | None]:
    """Construct exact subprocess commands for every pipeline phase."""
    cfg_str = str(config_path)

    smoke_cmd: list[str] | None = None
    if not skip_rclone_smoke and not dry_run and not local_only:
        smoke_cmd = [python_exe, "scripts/test_rclone_live.py", "--config", cfg_str]

    models_cmd: list[str] | None = None
    if not skip_models:
        models_cmd = [
            python_exe,
            "scripts/setup_models.py",
            "--config",
            cfg_str,
            "--device",
            resolved_device,
        ]
        if verify_vae:
            models_cmd.append("--verify-vae")

    pca_cmd: list[str] | None = None
    if not skip_pca:
        pca_cmd = [
            python_exe,
            "scripts/fit_pca.py",
            "--config",
            cfg_str,
            "--device",
            resolved_device,
        ]
        if local_only:
            pca_cmd.append("--no-upload")
        else:
            if sync_state:
                pca_cmd.append("--skip-if-remote-exists")
            if dry_run:
                pca_cmd.append("--dry-run")

    pipeline_cmd = [
        python_exe,
        "scripts/run_fp8_pipeline.py",
        "--config",
        cfg_str,
        "--pool",
        pool,
        "--device",
        resolved_device,
    ]
    if sync_state and not local_only:
        pipeline_cmd.append("--sync-state")
    if max_samples is not None:
        pipeline_cmd.extend(["--max-samples", str(max_samples)])
    if synthetic_samples is not None:
        pipeline_cmd.extend(["--synthetic-samples", str(synthetic_samples)])
    if flush_tail_on_shutdown:
        pipeline_cmd.append("--flush-tail-on-shutdown")
    if dry_run:
        pipeline_cmd.append("--dry-run")
    if local_only:
        pipeline_cmd.append("--local-only")

    return {
        "rclone_smoke": smoke_cmd,
        "setup_models": models_cmd,
        "fit_pca": pca_cmd,
        "run_pipeline": pipeline_cmd,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the local/server dataset preparation launcher."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Zero-Disk FP8 dataset preparation locally or on a GPU server over rclone "
            "(10M mix with GPU/CPU/RAM auto-tuning; no Google Colab dependency)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Optional YAML config path. Defaults to config_server_10m.yaml with automatic "
            "hardware tuning. Passing --config disables auto-tuning unless --auto-tune is set."
        ),
    )
    auto_group = parser.add_mutually_exclusive_group()
    auto_group.add_argument(
        "--auto-tune",
        action="store_true",
        default=None,
        help="Force GPU/CPU/RAM hardware auto-tuning even when --config is explicitly specified.",
    )
    auto_group.add_argument(
        "--no-auto-tune",
        action="store_false",
        dest="auto_tune",
        help="Disable hardware auto-tuning and use the YAML runtime settings verbatim.",
    )
    parser.add_argument(
        "--pool",
        choices=("base", "golden", "both"),
        default="both",
        help="Dataset pool to prepare: base (512px), golden (512px+1024px), or both (default).",
    )
    parser.add_argument(
        "--remote",
        type=str,
        default=None,
        help="Override rclone target (e.g. 'gdrive:udit_fp8_dataset').",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Override local state directory (default: from config, usually 'pipeline_state').",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to .env file containing HF_TOKEN / RCLONE_REMOTE.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Compute device: auto (CUDA if available else CPU), cuda, or cpu.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on total ingested samples per pool.",
    )
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=None,
        help="Run pipeline on N synthetic images in RAM (smoke test without HF streaming).",
    )
    sync_group = parser.add_mutually_exclusive_group()
    sync_group.add_argument(
        "--sync-state",
        action="store_true",
        dest="sync_state",
        default=None,
        help="Force pulling/pushing state.db.gz and dino_pca.pt on the rclone remote.",
    )
    sync_group.add_argument(
        "--no-sync-state",
        action="store_false",
        dest="sync_state",
        help="Disable pulling/pushing state.db.gz and dino_pca.pt on the rclone remote.",
    )
    parser.add_argument(
        "--flush-tail-on-shutdown",
        action="store_true",
        help="Flush partial tail shard on Ctrl+C / SIGTERM.",
    )
    parser.add_argument(
        "--skip-rclone-smoke",
        action="store_true",
        help="Skip the 20 MiB rclone round-trip smoke test (`scripts/test_rclone_live.py`).",
    )
    parser.add_argument(
        "--skip-verify-vae",
        action="store_true",
        help="Skip `--verify-vae` during model setup (still resolves/downloads models).",
    )
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Skip `scripts/setup_models.py` (assumes models_manifest.json is ready).",
    )
    parser.add_argument(
        "--skip-pca",
        action="store_true",
        help="Skip `scripts/fit_pca.py` (note: fit_pca already skips if dino_pca.pt exists).",
    )
    parser.add_argument(
        "--setup-only",
        action="store_true",
        help="Stop after preflight, rclone smoke, model setup, and PCA check/fit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pass --dry-run to rclone uploads (skips live rclone smoke test).",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Skip rclone checks and uploads (for local benchmarking or smoke tests).",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print detected hardware, resolved profile, and effective commands, then exit 0.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for local/server Zero-Disk FP8 dataset preparation over rclone."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    t_total = time.monotonic()

    base_config_path = args.config if args.config is not None else DEFAULT_CONFIG_PATH
    if not base_config_path.is_absolute():
        base_config_path = (Path.cwd() / base_config_path).resolve()
        if not base_config_path.is_file() and args.config is not None:
            candidate = (REPO_ROOT / args.config).resolve()
            if candidate.is_file():
                base_config_path = candidate

    env_file = args.env_file
    if env_file is not None:
        if not env_file.is_absolute():
            env_file = (Path.cwd() / env_file).resolve()
        if not env_file.is_file():
            logger.error("--env-file not found: %s", env_file)
            return 1
        loaded_env = load_dotenv(env_file)
        if loaded_env:
            logger.info("Loaded %d variable(s) from %s", len(loaded_env), env_file)
    elif base_config_path.is_file():
        raw_peek = yaml.safe_load(base_config_path.read_text(encoding="utf-8")) or {}
        cfg_env_file = Path(str(raw_peek.get("environment", {}).get("env_file", ".env")))
        if not cfg_env_file.is_absolute():
            candidate = (base_config_path.parent / cfg_env_file).resolve()
            cfg_env_file = candidate if candidate.is_file() else (REPO_ROOT / cfg_env_file)
        if cfg_env_file.is_file():
            loaded_env = load_dotenv(cfg_env_file)
            if loaded_env:
                logger.info("Loaded %d variable(s) from %s", len(loaded_env), cfg_env_file)

    resolved_state_dir: Path | None = None
    if args.state_dir is not None:
        resolved_state_dir = (
            args.state_dir
            if args.state_dir.is_absolute()
            else (Path.cwd() / args.state_dir).resolve()
        )
        os.environ["STATE_DIR"] = str(resolved_state_dir)
    if args.remote:
        os.environ["RCLONE_REMOTE"] = args.remote

    if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        logger.warning(
            "HF_TOKEN is not set in environment or .env; public HF datasets still stream, "
            "but rate limits may be lower."
        )

    hw = detect_hardware(requested_device=args.device)
    if args.device == "cuda" and not hw.cuda_available:
        logger.error("--device cuda was requested, but no CUDA GPU was detected.")
        return 1
    resolved_device = "cuda" if hw.cuda_available and args.device != "cpu" else "cpu"

    should_auto_tune = (args.config is None) if args.auto_tune is None else bool(args.auto_tune)
    profile = select_hardware_profile(hw) if should_auto_tune else None

    eff_config_path, eff_raw, notes = materialize_effective_config(
        base_config_path=base_config_path,
        profile=profile,
        remote_override=args.remote,
        state_dir_override=resolved_state_dir,
        env_file_override=env_file,
        sync_state_override=args.sync_state,
        write_file=not args.print_config,
    )
    sync_state = (
        bool(eff_raw.get("state_sync", {}).get("enabled", False))
        if args.sync_state is None
        else bool(args.sync_state)
    )
    eff_remote = os.environ.get(
        "RCLONE_REMOTE",
        str(eff_raw.get("environment", {}).get("rclone_remote", "gdrive:udit_fp8_dataset")),
    )
    eff_state_dir = Path(
        os.environ.get(
            "STATE_DIR",
            str(eff_raw.get("environment", {}).get("state_dir", "pipeline_state")),
        )
    )
    if not eff_state_dir.is_absolute():
        eff_state_dir = REPO_ROOT / eff_state_dir
    eff_backend = str(eff_raw.get("rclone", {}).get("backend", "rclone")).strip().lower()
    if not args.print_config:
        cfg = load_config(eff_config_path)
        eff_remote = cfg.env.rclone_remote
        eff_state_dir = (
            cfg.env.state_dir
            if cfg.env.state_dir.is_absolute()
            else (REPO_ROOT / cfg.env.state_dir)
        )
        eff_backend = cfg.rclone.backend
    commands = build_step_commands(
        python_exe=sys.executable,
        config_path=eff_config_path,
        resolved_device=resolved_device,
        pool=args.pool,
        sync_state=sync_state,
        verify_vae=not args.skip_verify_vae,
        skip_rclone_smoke=args.skip_rclone_smoke,
        skip_models=args.skip_models,
        skip_pca=args.skip_pca,
        max_samples=args.max_samples,
        synthetic_samples=args.synthetic_samples,
        flush_tail_on_shutdown=args.flush_tail_on_shutdown,
        dry_run=args.dry_run,
        local_only=args.local_only,
    )

    rt_view = eff_raw.get("runtime", {})
    logger.info(
        "Hardware: gpu=%s (%.2f GB VRAM) | cpu=%d | ram=%.1f GB | device=%s",
        hw.gpu_name or "none",
        hw.gpu_vram_gb,
        hw.cpu_count,
        hw.ram_gb,
        resolved_device,
    )
    logger.info(
        "Config: %s (backend=%s, remote=%s, state_dir=%s, bs512=%s, bs1024=%s, "
        "decode_w=%s, danbooru_w=%s, upload_w=%s, upload_q=%s, shard=%s-%sMB)%s",
        eff_config_path,
        eff_backend,
        eff_remote,
        eff_state_dir,
        rt_view.get("batch_size_512"),
        rt_view.get("batch_size_1024"),
        rt_view.get("decode_workers"),
        rt_view.get("danbooru_stream_workers"),
        rt_view.get("upload_workers"),
        rt_view.get("upload_queue_size", rt_view.get("upload_workers")),
        rt_view.get("shard_target_mb", rt_view.get("shard_min_mb")),
        rt_view.get("shard_max_mb"),
        f" | overrides: {', '.join(notes)}" if notes else "",
    )

    if args.print_config:
        summary = {
            "hardware": asdict(hw),
            "resolved_device": resolved_device,
            "profile": asdict(profile) if profile is not None else None,
            "effective_config_path": str(eff_config_path),
            "rclone_remote": eff_remote,
            "rclone_backend": eff_backend,
            "state_dir": str(eff_state_dir),
            "overrides": notes,
            "commands": commands,
            "runtime": rt_view,
            "pca_batch_size": eff_raw.get("pca", {}).get("batch_size"),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if not args.local_only:
        try:
            checked_prefix = check_rclone_ready(eff_remote)
            logger.info("rclone remote check PASSED (%s -> %s)", checked_prefix, eff_remote)
        except RuntimeError as exc:
            logger.error("%s", exc)
            return 1

    child_env = os.environ.copy()
    child_env["RCLONE_REMOTE"] = eff_remote
    child_env["STATE_DIR"] = str(eff_state_dir)

    # Phase 1: Parallel rclone smoke test + model download/verification.
    phase1_steps: list[tuple[str, list[str]]] = []
    if commands["rclone_smoke"] is not None:
        phase1_steps.append(("rclone_smoke", commands["rclone_smoke"]))
    if commands["setup_models"] is not None:
        phase1_steps.append(("setup_models", commands["setup_models"]))

    if phase1_steps:
        logger.info(
            "Phase 1: running %s...",
            " + ".join(name for name, _ in phase1_steps),
        )
        active_procs = _ActiveProcessRegistry()

        def _terminate_phase1(_signum: int = 0, _frame: Any = None) -> None:
            active_procs.terminate_all()

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        in_main_thread = True
        try:
            signal.signal(signal.SIGTERM, _terminate_phase1)
        except ValueError:
            in_main_thread = False

        phase1_failed = False
        try:
            with ThreadPoolExecutor(max_workers=len(phase1_steps)) as pool_exec:
                futs: list[Any] = []
                try:
                    futs = [
                        pool_exec.submit(
                            _run_captured_step, name, cmd, REPO_ROOT, child_env, active_procs
                        )
                        for name, cmd in phase1_steps
                    ]
                    for fut in as_completed(futs):
                        try:
                            name, elapsed, output = fut.result()
                        except RuntimeError as exc:
                            logger.error("%s", exc)
                            phase1_failed = True
                            _terminate_phase1()
                            break
                        logger.info("Step [%s] PASSED in %.1fs", name, elapsed)
                        if output.strip():
                            print(f"\n--- [{name}] ---\n{output.rstrip()}\n", flush=True)
                finally:
                    if phase1_failed or not futs or not all(f.done() for f in futs):
                        active_procs.terminate_all()
        finally:
            if in_main_thread:
                signal.signal(signal.SIGTERM, prev_sigterm)

        if phase1_failed:
            return 1

    # Phase 2: Frozen DINOv3 PCA (auto-skips if local or remote dino_pca.pt already exists).
    if commands["fit_pca"] is not None:
        rc = _run_streaming_step("fit_pca", commands["fit_pca"], REPO_ROOT, child_env)
        if rc != 0:
            logger.error("fit_pca failed with exit code %d.", rc)
            return rc

    if args.setup_only:
        logger.info("Setup-only mode complete in %.1fs.", time.monotonic() - t_total)
        return 0

    # Phase 3: Streaming Zero-Disk FP8 dataset generation & rclone upload.
    assert commands["run_pipeline"] is not None
    rc = _run_streaming_step("run_pipeline", commands["run_pipeline"], REPO_ROOT, child_env)
    if rc != 0:
        logger.error("Pipeline failed with exit code %d.", rc)
        return rc

    logger.info("Dataset preparation finished cleanly in %.1fs.", time.monotonic() - t_total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
