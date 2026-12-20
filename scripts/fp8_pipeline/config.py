"""Configuration loader for the Zero-Disk FP8 streaming dataset pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .device import parse_accelerator


def load_dotenv(env_path: str | Path = ".env") -> dict[str, str]:
    """Load simple KEY=VALUE pairs from a local .env file without overriding OS env."""
    path = Path(env_path)
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            loaded[key] = val
            os.environ.setdefault(key, val)
    return loaded


@dataclass
class EnvironmentConfig:
    """Persistent state directory, remote target, and HF token."""

    rclone_remote: str = "gdrive:udit_fp8_dataset"
    state_dir: Path = Path("pipeline_state")
    env_file: Path = Path(".env")
    hf_token: str | None = None


@dataclass
class RuntimeConfig:
    """Simultaneous 3-encoder accelerator batching, VRAM cap, and in-memory shard bounds."""

    accelerator: str = "auto"
    vram_ceiling_gb: float = 6.5
    batch_size_512: int = 8
    batch_size_1024: int = 2
    xla_static_text_len: int | None = None
    xla_recompile_warn_sec: float = 10.0
    vae_channels_last: bool = True
    compile_vae: bool = True
    compile_dino: bool = False
    compile_qwen: bool = False
    dino_compile_mode: str = "default"
    qwen_compile_mode: str = "default"
    cudnn_benchmark: bool = False
    qwen_quantization: str = "torchao_int8_wo"
    shard_min_mb: int = 256
    shard_target_mb: int = 256
    shard_max_mb: int = 512
    max_buffered_rgb_items: int = 64
    prefetch_queue_size: int = 64
    prefetch_per_source: int = 0
    decode_workers: int = 2
    danbooru_stream_workers: int = 1
    upload_workers: int = 1
    isolate_gpu_process: bool = False
    resize_resample: str = "lanczos"
    shuffle_seed: int = 42
    flush_tail_on_shutdown: bool = False
    save_dino_1024: bool = False
    daily_upload_limit_gb: float | None = None


@dataclass
class StateSyncConfig:
    """Remote sync & atomic backup settings for ephemeral environments (e.g. Colab)."""

    enabled: bool = False
    remote_state_subdir: str = "state"
    snapshot_filename: str = "state.snapshot.db"
    push_every_n_shards: int = 15
    push_every_sec: float = 600.0
    compress_snapshot: bool = True
    gzip_level: int = 6


@dataclass
class HttpStreamConfig:
    """Resumable HTTP Range streaming parameters for Hugging Face Hub."""

    chunk_size_bytes: int = 131_072
    timeout_sec: float = 30.0
    max_retries: int = 8
    backoff_base_sec: float = 1.0
    backoff_max_sec: float = 60.0


@dataclass
class RcloneConfig:
    """Upload backend settings (`rclone` or `gdrive_api`), verification, and daily GDrive cap."""

    backend: str = "rclone"
    retries: int = 5
    low_level_retries: int = 10
    rcat_backoff_base_sec: float = 2.0
    verify_remote_size: bool = True
    verify_remote_hash: bool = True
    daily_upload_limit_gb: float = 700.0
    shards_512_subdir: str = "shards_512"
    shards_1024_subdir: str = "shards_1024"
    metadata_subdir: str = "metadata"
    save_local_metadata_parts: bool = False
    gdrive_chunk_mb: int = 16

    @property
    def daily_upload_limit_bytes(self) -> int:
        """Return the daily upload budget in bytes."""
        return int(self.daily_upload_limit_gb * (1024**3))


@dataclass
class FilterConfig:
    """Technical-only filter settings (zero censorship)."""

    allow_all_ratings: bool = True
    min_file_bytes: int = 25_600
    max_aspect_ratio: float = 2.5
    portrait_crop_y_offset: float = 0.28
    max_simple_bg_ratio: float = 0.12
    simple_bg_tags: list[str] = field(
        default_factory=lambda: ["white_background", "simple_background"]
    )
    min_artist_character_freq: int = 25
    masterpiece_min: float = 0.90
    best_quality_min: float = 0.65
    low_quality_max: float = 0.10
    technical_blacklist: list[str] = field(default_factory=list)
    vlm_cliche_strip_prob: float = 0.50
    cfg_dropout_prob: float = 0.0


@dataclass
class PipelineConfig:
    """Top-level validated pipeline configuration."""

    raw: dict[str, Any]
    env: EnvironmentConfig
    runtime: RuntimeConfig
    http_stream: HttpStreamConfig
    rclone: RcloneConfig
    filters: FilterConfig
    state_sync: StateSyncConfig = field(default_factory=StateSyncConfig)

    @property
    def models_manifest_path(self) -> Path:
        """Path to the persistent resolved-models manifest JSON."""
        fname = str(self.raw.get("models", {}).get("manifest_filename", "models_manifest.json"))
        return self.env.state_dir / fname

    @property
    def pca_path(self) -> Path:
        """Path to the local frozen DINOv3 PCA artifact."""
        fname = str(self.raw.get("pca", {}).get("artifact_filename", "dino_pca.pt"))
        return self.env.state_dir / fname

    @property
    def state_db_path(self) -> Path:
        """Path to the SQLite resumability database."""
        return self.env.state_dir / "state.db"

    @property
    def state_snapshot_path(self) -> Path:
        """Path to the temporary consistent SQLite snapshot created before remote backup."""
        return self.env.state_dir / self.state_sync.snapshot_filename

    @property
    def state_snapshot_gz_path(self) -> Path:
        """Path to the temporary gzipped SQLite snapshot uploaded as `state.db.gz`."""
        return self.env.state_dir / f"{self.state_sync.snapshot_filename}.gz"

    @property
    def local_metadata_dir(self) -> Path:
        """Optional directory for tiny local copies of partitioned metadata parquet files."""
        return self.env.state_dir / self.rclone.metadata_subdir

    def base_pool_weights(self) -> dict[str, float]:
        """Return effective base-pool source weights, folding typography into danbooru if off."""
        mix = self.raw.get("dataset_mix", {})
        enable_textatlas = bool(mix.get("enable_textatlas", True))
        weights = dict(mix.get("base_pool", {}).get("weights", {}))
        if not enable_textatlas:
            typo_w = float(weights.pop("typography", 0.0))
            weights["danbooru2026"] = float(weights.get("danbooru2026", 0.55)) + typo_w
        total = sum(float(v) for v in weights.values())
        if total <= 0:
            raise ValueError("Base pool weights must sum to a positive value.")
        return {k: float(v) / total for k, v in weights.items() if float(v) > 0}


_VALID_COMPILE_MODES = ("none", "default", "reduce-overhead")
_VALID_RESIZE_RESAMPLES = ("lanczos", "bicubic")


def _parse_compile_mode(value: Any) -> str:
    """Validate `torch.compile` mode for DINOv3/Qwen (`none`, `default`, or `reduce-overhead`)."""
    mode = str(value).strip().lower()
    if mode not in _VALID_COMPILE_MODES:
        raise ValueError(
            f"Unsupported compile mode {value!r}; expected one of {_VALID_COMPILE_MODES}."
        )
    return mode


def _parse_resize_resample(value: Any) -> str:
    """Validate PIL downscale filter name (`lanczos` or `bicubic`)."""
    name = str(value).strip().lower()
    if name not in _VALID_RESIZE_RESAMPLES:
        raise ValueError(
            f"Unsupported resize_resample {value!r}; expected one of {_VALID_RESIZE_RESAMPLES}."
        )
    return name


def load_config(config_path: str | Path = "config.yaml") -> PipelineConfig:
    """Load pipeline configuration from YAML and apply .env / OS environment variables."""
    cfg_file = Path(config_path)
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_file}")

    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    env_sec = raw.get("environment", {})
    env_file = Path(env_sec.get("env_file", ".env"))
    if not env_file.is_absolute():
        candidate = cfg_file.parent / env_file
        if candidate.is_file():
            env_file = candidate
    load_dotenv(env_file)

    rclone_remote = os.environ.get(
        "RCLONE_REMOTE", str(env_sec.get("rclone_remote", "gdrive:udit_fp8_dataset"))
    )
    state_dir = Path(os.environ.get("STATE_DIR", str(env_sec.get("state_dir", "pipeline_state"))))
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    env_cfg = EnvironmentConfig(
        rclone_remote=rclone_remote,
        state_dir=state_dir,
        env_file=env_file,
        hf_token=hf_token,
    )

    rt = raw.get("runtime", {})
    tc = raw.get("tensor_contract", {})
    txt_sec = raw.get("models", {}).get("text_encoder", {})

    raw_qwen_quant = (
        rt.get("qwen_quantization")
        if "qwen_quantization" in rt
        else txt_sec.get("qwen_quantization", txt_sec.get("weight_only_quant", "torchao_int8_wo"))
    )
    qwen_quant_norm = str(raw_qwen_quant).strip().lower()
    if qwen_quant_norm in ("torchao_int8_wo", "int8"):
        qwen_quantization = "torchao_int8_wo"
    elif qwen_quant_norm in ("torchao_fp8_wo", "fp8"):
        qwen_quantization = "torchao_fp8_wo"
    elif qwen_quant_norm in ("none", "bf16", "off"):
        qwen_quantization = "none"
    else:
        raise ValueError(
            f"Unsupported qwen_quantization '{raw_qwen_quant}'; "
            "expected 'torchao_int8_wo' or 'none'."
        )

    if "shard_target_mb" in rt:
        shard_target_mb = int(rt["shard_target_mb"])
        shard_min_mb = int(rt["shard_min_mb"]) if "shard_min_mb" in rt else shard_target_mb
    else:
        shard_min_mb = int(rt.get("shard_min_mb", 256))
        shard_target_mb = shard_min_mb

    raw_xla_text_len = rt.get("xla_static_text_len")
    xla_static_text_len = max(1, int(raw_xla_text_len)) if raw_xla_text_len is not None else None
    raw_rt_daily_limit = rt.get("daily_upload_limit_gb")
    rt_daily_upload_limit_gb = (
        float(raw_rt_daily_limit) if raw_rt_daily_limit is not None else None
    )

    runtime_cfg = RuntimeConfig(
        accelerator=parse_accelerator(rt.get("accelerator", "auto")),
        vram_ceiling_gb=float(rt.get("vram_ceiling_gb", 6.5)),
        batch_size_512=int(rt.get("batch_size_512", 8)),
        batch_size_1024=int(rt.get("batch_size_1024", 2)),
        xla_static_text_len=xla_static_text_len,
        xla_recompile_warn_sec=max(0.1, float(rt.get("xla_recompile_warn_sec", 10.0))),
        vae_channels_last=bool(rt.get("vae_channels_last", True)),
        compile_vae=bool(rt.get("compile_vae", True)),
        compile_dino=bool(rt.get("compile_dino", False)),
        compile_qwen=bool(rt.get("compile_qwen", False)),
        dino_compile_mode=_parse_compile_mode(rt.get("dino_compile_mode", "default")),
        qwen_compile_mode=_parse_compile_mode(rt.get("qwen_compile_mode", "default")),
        cudnn_benchmark=bool(rt.get("cudnn_benchmark", False)),
        qwen_quantization=qwen_quantization,
        shard_min_mb=shard_min_mb,
        shard_target_mb=shard_target_mb,
        shard_max_mb=int(rt.get("shard_max_mb", 512)),
        max_buffered_rgb_items=int(rt.get("max_buffered_rgb_items", 64)),
        prefetch_queue_size=int(rt.get("prefetch_queue_size", 64)),
        prefetch_per_source=max(0, int(rt.get("prefetch_per_source", 0))),
        decode_workers=max(1, int(rt.get("decode_workers", 2))),
        danbooru_stream_workers=max(1, int(rt.get("danbooru_stream_workers", 1))),
        upload_workers=max(1, int(rt.get("upload_workers", 1))),
        isolate_gpu_process=bool(rt.get("isolate_gpu_process", False)),
        resize_resample=_parse_resize_resample(rt.get("resize_resample", "lanczos")),
        shuffle_seed=int(rt.get("shuffle_seed", 42)),
        flush_tail_on_shutdown=bool(rt.get("flush_tail_on_shutdown", False)),
        save_dino_1024=bool(tc.get("save_dino_1024", False)),
        daily_upload_limit_gb=rt_daily_upload_limit_gb,
    )

    hs = raw.get("http_stream", {})
    http_cfg = HttpStreamConfig(
        chunk_size_bytes=int(hs.get("chunk_size_bytes", 131_072)),
        timeout_sec=float(hs.get("timeout_sec", 30.0)),
        max_retries=int(hs.get("max_retries", 8)),
        backoff_base_sec=float(hs.get("backoff_base_sec", 1.0)),
        backoff_max_sec=float(hs.get("backoff_max_sec", 60.0)),
    )

    rc = raw.get("rclone", {})
    backend = str(rc.get("backend", "rclone")).strip().lower()
    if backend not in {"rclone", "gdrive_api"}:
        raise ValueError(
            f"Unsupported rclone.backend '{backend}'; expected 'rclone' or 'gdrive_api'."
        )
    effective_daily_limit_gb = (
        rt_daily_upload_limit_gb
        if rt_daily_upload_limit_gb is not None
        else float(rc.get("daily_upload_limit_gb", 700.0))
    )
    rclone_cfg = RcloneConfig(
        backend=backend,
        retries=int(rc.get("retries", 5)),
        low_level_retries=int(rc.get("low_level_retries", 10)),
        rcat_backoff_base_sec=float(rc.get("rcat_backoff_base_sec", 2.0)),
        verify_remote_size=bool(rc.get("verify_remote_size", True)),
        verify_remote_hash=bool(rc.get("verify_remote_hash", True)),
        daily_upload_limit_gb=effective_daily_limit_gb,
        shards_512_subdir=str(rc.get("shards_512_subdir", "shards_512")),
        shards_1024_subdir=str(rc.get("shards_1024_subdir", "shards_1024")),
        metadata_subdir=str(rc.get("metadata_subdir", "metadata")),
        save_local_metadata_parts=bool(rc.get("save_local_metadata_parts", False)),
        gdrive_chunk_mb=max(1, int(rc.get("gdrive_chunk_mb", 16))),
    )

    fl = raw.get("filters", {})
    qp = fl.get("quality_percentiles", {})
    filter_cfg = FilterConfig(
        allow_all_ratings=bool(fl.get("allow_all_ratings", True)),
        min_file_bytes=int(fl.get("min_file_bytes", 25_600)),
        max_aspect_ratio=float(fl.get("max_aspect_ratio", 2.5)),
        portrait_crop_y_offset=float(fl.get("portrait_crop_y_offset", 0.28)),
        max_simple_bg_ratio=float(fl.get("max_simple_bg_ratio", 0.12)),
        simple_bg_tags=list(fl.get("simple_bg_tags", ["white_background", "simple_background"])),
        min_artist_character_freq=int(fl.get("min_artist_character_freq", 25)),
        masterpiece_min=float(qp.get("masterpiece_min", 0.90)),
        best_quality_min=float(qp.get("best_quality_min", 0.65)),
        low_quality_max=float(qp.get("low_quality_max", 0.10)),
        technical_blacklist=list(fl.get("technical_blacklist", [])),
        vlm_cliche_strip_prob=float(fl.get("vlm_cliche_strip_prob", 0.50)),
        cfg_dropout_prob=float(fl.get("cfg_dropout_prob", 0.0)),
    )

    ss = raw.get("state_sync", {})
    state_sync_cfg = StateSyncConfig(
        enabled=bool(ss.get("enabled", False)),
        remote_state_subdir=str(ss.get("remote_state_subdir", "state")),
        snapshot_filename=str(ss.get("snapshot_filename", "state.snapshot.db")),
        push_every_n_shards=max(1, int(ss.get("push_every_n_shards", 15))),
        push_every_sec=max(0.0, float(ss.get("push_every_sec", 600.0))),
        compress_snapshot=bool(ss.get("compress_snapshot", True)),
        gzip_level=max(1, min(9, int(ss.get("gzip_level", 6)))),
    )

    return PipelineConfig(
        raw=raw,
        env=env_cfg,
        runtime=runtime_cfg,
        http_stream=http_cfg,
        rclone=rclone_cfg,
        filters=filter_cfg,
        state_sync=state_sync_cfg,
    )
