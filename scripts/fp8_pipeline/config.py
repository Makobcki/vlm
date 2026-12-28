"""Configuration loader for the Zero-Disk FP8 streaming dataset pipeline."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .device import parse_accelerator

logger = logging.getLogger(__name__)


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
    vae_fp8: bool = False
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
    booru_bucket_batch_size: int = 25
    upload_workers: int = 1
    upload_queue_size: int | None = None
    isolate_gpu_process: bool = False
    resize_resample: str = "lanczos"
    shuffle_seed: int = 42
    flush_tail_on_shutdown: bool = False
    save_dino_1024: bool = False
    daily_upload_limit_gb: float | None = None
    gpu_pacing_enabled: bool = True
    gpu_pacing_period_sec: float = 0.25
    gpu_pacing_min_batch_size: int = 1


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
    parallel_range_workers: int = 1
    range_chunk_bytes: int = 524_288
    socket_rcvbuf_bytes: int = 0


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
    drive_chunk_mb: int = 0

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
        models_sec = self.raw.get("models") or {}
        fname = str(models_sec.get("manifest_filename") or "models_manifest.json")
        return self.env.state_dir / fname

    @property
    def pca_path(self) -> Path:
        """Path to the local frozen DINOv3 PCA artifact."""
        pca_sec = self.raw.get("pca") or {}
        fname = str(pca_sec.get("artifact_filename") or "dino_pca.pt")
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
        mix = self.raw.get("dataset_mix") or {}
        enable_textatlas = bool(mix.get("enable_textatlas", True))
        base_pool = mix.get("base_pool") or {}
        raw_weights = dict(base_pool.get("weights") or {})
        weights: dict[str, float] = {}
        for k, v in raw_weights.items():
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(
                    f"Base pool weight for '{k}' must be finite and non-negative, got {v!r}."
                )
            weights[k] = fv
        if not enable_textatlas:
            typo_w = weights.pop("typography", 0.0)
            weights["danbooru2026"] = weights.get("danbooru2026", 0.0) + typo_w
        total = sum(weights.values())
        if total <= 0.0:
            raise ValueError("Base pool weights must sum to a positive value.")
        return {k: v / total for k, v in weights.items() if v > 0.0}


_VALID_COMPILE_MODES = ("none", "default", "reduce-overhead")
_VALID_RESIZE_RESAMPLES = ("lanczos", "bicubic")
_KNOWN_TOP_LEVEL_KEYS = frozenset(
    {
        "environment",
        "models",
        "pca",
        "tensor_contract",
        "dataset_mix",
        "filters",
        "runtime",
        "state_sync",
        "http_stream",
        "rclone",
    }
)
_KNOWN_SECTION_KEYS: dict[str, frozenset[str]] = {
    "environment": frozenset({"rclone_remote", "state_dir", "env_file"}),
    "models": frozenset({"manifest_filename", "flux2_vae", "text_encoder", "dino"}),
    "pca": frozenset(
        {
            "artifact_filename",
            "remote_subpath",
            "n_components",
            "sample_images",
            "patches_per_image",
            "batch_size",
            "fit_batch_patches",
            "seed",
        }
    ),
    "tensor_contract": frozenset(
        {
            "latent_layout",
            "latent_channels",
            "latent_downsample",
            "dino_layout",
            "dino_pca_dim",
            "dino_downsample",
            "save_dino_1024",
            "text_hidden_dim",
            "fp8_dtype",
            "fp8_max",
            "fp8_scale_min",
            "shard_storage",
        }
    ),
    "dataset_mix": frozenset({"enable_textatlas", "base_pool", "golden_pool"}),
    "filters": frozenset(
        {
            "allow_all_ratings",
            "min_file_bytes",
            "max_aspect_ratio",
            "portrait_crop_y_offset",
            "max_simple_bg_ratio",
            "simple_bg_tags",
            "min_artist_character_freq",
            "quality_percentiles",
            "technical_blacklist",
            "vlm_cliche_strip_prob",
            "cfg_dropout_prob",
        }
    ),
    "quality_percentiles": frozenset({"masterpiece_min", "best_quality_min", "low_quality_max"}),
    "runtime": frozenset(
        {
            "accelerator",
            "vram_ceiling_gb",
            "batch_size_512",
            "batch_size_1024",
            "xla_static_text_len",
            "xla_recompile_warn_sec",
            "vae_channels_last",
            "vae_fp8",
            "compile_vae",
            "compile_dino",
            "compile_qwen",
            "dino_compile_mode",
            "qwen_compile_mode",
            "cudnn_benchmark",
            "qwen_quantization",
            "shard_min_mb",
            "shard_target_mb",
            "shard_max_mb",
            "max_buffered_rgb_items",
            "prefetch_queue_size",
            "prefetch_per_source",
            "decode_workers",
            "danbooru_stream_workers",
            "booru_bucket_batch_size",
            "upload_workers",
            "upload_queue_size",
            "isolate_gpu_process",
            "resize_resample",
            "shuffle_seed",
            "flush_tail_on_shutdown",
            "daily_upload_limit_gb",
            "gpu_pacing_enabled",
            "gpu_pacing_period_sec",
            "gpu_pacing_min_batch_size",
        }
    ),
    "state_sync": frozenset(
        {
            "enabled",
            "remote_state_subdir",
            "snapshot_filename",
            "push_every_n_shards",
            "push_every_sec",
            "compress_snapshot",
            "gzip_level",
        }
    ),
    "http_stream": frozenset(
        {
            "chunk_size_bytes",
            "timeout_sec",
            "max_retries",
            "backoff_base_sec",
            "backoff_max_sec",
            "parallel_range_workers",
            "range_chunk_bytes",
            "socket_rcvbuf_bytes",
        }
    ),
    "rclone": frozenset(
        {
            "backend",
            "retries",
            "low_level_retries",
            "rcat_backoff_base_sec",
            "verify_remote_size",
            "verify_remote_hash",
            "daily_upload_limit_gb",
            "shards_512_subdir",
            "shards_1024_subdir",
            "metadata_subdir",
            "save_local_metadata_parts",
            "gdrive_chunk_mb",
            "drive_chunk_mb",
        }
    ),
}


def _mapping_section(parent: dict[str, Any], key: str, *, context: str = "root") -> dict[str, Any]:
    """Return a mapping for YAML section `key`, treating `null`/missing as `{}`."""
    val = parent.get(key)
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise ValueError(
            f"Config section '{context}.{key}' must be a mapping or null, got {type(val).__name__}."
        )
    return val


def _warn_unknown_keys(section: dict[str, Any], known: frozenset[str], name: str) -> None:
    """Log a warning for unrecognized YAML keys (helps catch typos safely)."""
    unknown = sorted(str(k) for k in section if k not in known)
    if unknown:
        logger.warning("Unknown key(s) in config section '%s': %s", name, ", ".join(unknown))


def _validate_ratio(name: str, value: float) -> float:
    """Validate that a probability/ratio config field is finite and within `[0.0, 1.0]`."""
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"Config '{name}' must be in [0.0, 1.0], got {value!r}.")
    return value


def _validate_positive_float(name: str, value: float) -> float:
    """Validate that a numeric config field is finite and strictly positive."""
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"Config '{name}' must be finite and > 0, got {value!r}.")
    return value


def _validate_tensor_contract(tc: dict[str, Any]) -> None:
    """Reject unsupported overrides of immutable `tensor_contract` invariants."""
    expected_str = {
        "latent_layout": "NCHW",
        "dino_layout": "NHWC",
        "fp8_dtype": "float8_e4m3fn",
        "shard_storage": "raw_u8",
    }
    for key, exp in expected_str.items():
        if key in tc and tc[key] is not None:
            actual = str(tc[key]).strip()
            if actual != exp:
                raise ValueError(
                    f"Unsupported tensor_contract.{key}={tc[key]!r}; "
                    f"immutable contract requires {exp!r}."
                )

    expected_int = {
        "latent_channels": 32,
        "latent_downsample": 8,
        "dino_pca_dim": 64,
        "dino_downsample": 16,
        "text_hidden_dim": 1024,
    }
    for key, exp_i in expected_int.items():
        if key in tc and tc[key] is not None:
            actual_i = int(tc[key])
            if actual_i != exp_i:
                raise ValueError(
                    f"Unsupported tensor_contract.{key}={tc[key]!r}; "
                    f"immutable contract requires {exp_i}."
                )

    if "fp8_max" in tc and tc["fp8_max"] is not None:
        fp8_max = float(tc["fp8_max"])
        if not math.isfinite(fp8_max) or not math.isclose(
            fp8_max, 448.0, rel_tol=0.0, abs_tol=1e-6
        ):
            raise ValueError(
                f"Unsupported tensor_contract.fp8_max={tc['fp8_max']!r}; "
                "immutable contract requires 448.0."
            )

    if "fp8_scale_min" in tc and tc["fp8_scale_min"] is not None:
        scale_min = float(tc["fp8_scale_min"])
        if not math.isfinite(scale_min) or not (0.0 < scale_min < 1.0):
            raise ValueError(
                f"Unsupported tensor_contract.fp8_scale_min={tc['fp8_scale_min']!r}; "
                "must be finite and in (0, 1)."
            )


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

    loaded_raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    if loaded_raw is None:
        raw: dict[str, Any] = {}
    elif isinstance(loaded_raw, dict):
        raw = loaded_raw
    else:
        raise ValueError(
            f"Config root in {cfg_file} must be a YAML mapping, got {type(loaded_raw).__name__}."
        )

    _warn_unknown_keys(raw, _KNOWN_TOP_LEVEL_KEYS, "root")

    env_sec = _mapping_section(raw, "environment")
    _warn_unknown_keys(env_sec, _KNOWN_SECTION_KEYS["environment"], "environment")

    env_file = Path(str(env_sec.get("env_file") or ".env"))
    if not env_file.is_absolute():
        candidate = cfg_file.parent / env_file
        if candidate.is_file():
            env_file = candidate
    load_dotenv(env_file)

    default_remote = str(env_sec.get("rclone_remote") or "gdrive:udit_fp8_dataset")
    rclone_remote = (os.environ.get("RCLONE_REMOTE") or "").strip() or default_remote
    default_state_dir = str(env_sec.get("state_dir") or "pipeline_state")
    state_dir = Path((os.environ.get("STATE_DIR") or "").strip() or default_state_dir)
    hf_token = (
        (os.environ.get("HF_TOKEN") or "").strip()
        or (os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
        or None
    )

    env_cfg = EnvironmentConfig(
        rclone_remote=rclone_remote,
        state_dir=state_dir,
        env_file=env_file,
        hf_token=hf_token,
    )

    rt = _mapping_section(raw, "runtime")
    _warn_unknown_keys(rt, _KNOWN_SECTION_KEYS["runtime"], "runtime")

    tc = _mapping_section(raw, "tensor_contract")
    _warn_unknown_keys(tc, _KNOWN_SECTION_KEYS["tensor_contract"], "tensor_contract")
    _validate_tensor_contract(tc)

    models_sec = _mapping_section(raw, "models")
    _warn_unknown_keys(models_sec, _KNOWN_SECTION_KEYS["models"], "models")
    txt_sec = _mapping_section(models_sec, "text_encoder", context="models")

    pca_sec = _mapping_section(raw, "pca")
    _warn_unknown_keys(pca_sec, _KNOWN_SECTION_KEYS["pca"], "pca")

    mix_sec = _mapping_section(raw, "dataset_mix")
    _warn_unknown_keys(mix_sec, _KNOWN_SECTION_KEYS["dataset_mix"], "dataset_mix")

    if rt.get("qwen_quantization") is not None:
        raw_qwen_quant = rt["qwen_quantization"]
    elif txt_sec.get("qwen_quantization") is not None:
        raw_qwen_quant = txt_sec["qwen_quantization"]
    elif txt_sec.get("weight_only_quant") is not None:
        raw_qwen_quant = txt_sec["weight_only_quant"]
    else:
        raw_qwen_quant = "torchao_int8_wo"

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
            "expected 'torchao_int8_wo', 'torchao_fp8_wo', or 'none'."
        )

    if rt.get("shard_target_mb") is not None:
        shard_target_mb = int(rt["shard_target_mb"])
        shard_min_mb = (
            int(rt["shard_min_mb"]) if rt.get("shard_min_mb") is not None else shard_target_mb
        )
    else:
        shard_min_mb = int(rt.get("shard_min_mb", 256))
        shard_target_mb = shard_min_mb
    shard_max_mb = int(rt.get("shard_max_mb", 512))

    vram_ceiling_gb = _validate_positive_float(
        "runtime.vram_ceiling_gb", float(rt.get("vram_ceiling_gb", 6.5))
    )
    batch_size_512 = int(rt.get("batch_size_512", 8))
    if batch_size_512 < 1:
        raise ValueError(f"Config 'runtime.batch_size_512' must be >= 1, got {batch_size_512}.")
    batch_size_1024 = int(rt.get("batch_size_1024", 2))
    if batch_size_1024 < 1:
        raise ValueError(f"Config 'runtime.batch_size_1024' must be >= 1, got {batch_size_1024}.")
    if shard_min_mb < 1:
        raise ValueError(f"Config 'runtime.shard_min_mb' must be >= 1, got {shard_min_mb}.")
    if shard_target_mb < 1:
        raise ValueError(f"Config 'runtime.shard_target_mb' must be >= 1, got {shard_target_mb}.")
    if shard_max_mb < shard_target_mb or shard_max_mb < shard_min_mb:
        raise ValueError(
            f"Config 'runtime.shard_max_mb' ({shard_max_mb}) must be >= "
            f"shard_target_mb ({shard_target_mb}) and shard_min_mb ({shard_min_mb})."
        )
    max_buffered_rgb_items = int(rt.get("max_buffered_rgb_items", 64))
    if max_buffered_rgb_items < 1:
        raise ValueError(
            f"Config 'runtime.max_buffered_rgb_items' must be >= 1, got {max_buffered_rgb_items}."
        )
    prefetch_queue_size = int(rt.get("prefetch_queue_size", 64))
    if prefetch_queue_size < 1:
        raise ValueError(
            f"Config 'runtime.prefetch_queue_size' must be >= 1, got {prefetch_queue_size}."
        )

    raw_xla_text_len = rt.get("xla_static_text_len")
    xla_static_text_len = max(1, int(raw_xla_text_len)) if raw_xla_text_len is not None else None
    raw_rt_daily_limit = rt.get("daily_upload_limit_gb")
    rt_daily_upload_limit_gb = (
        _validate_positive_float("runtime.daily_upload_limit_gb", float(raw_rt_daily_limit))
        if raw_rt_daily_limit is not None
        else None
    )
    raw_upload_queue_size = rt.get("upload_queue_size")
    upload_queue_size = (
        max(1, int(raw_upload_queue_size)) if raw_upload_queue_size is not None else None
    )
    gpu_pacing_period_sec = _validate_positive_float(
        "runtime.gpu_pacing_period_sec",
        float(rt.get("gpu_pacing_period_sec", 0.25)),
    )
    gpu_pacing_min_batch_size = int(rt.get("gpu_pacing_min_batch_size", 1))
    if gpu_pacing_min_batch_size < 1:
        raise ValueError(
            "Config 'runtime.gpu_pacing_min_batch_size' must be >= 1, "
            f"got {gpu_pacing_min_batch_size}."
        )

    runtime_cfg = RuntimeConfig(
        accelerator=parse_accelerator(rt.get("accelerator", "auto")),
        vram_ceiling_gb=vram_ceiling_gb,
        batch_size_512=batch_size_512,
        batch_size_1024=batch_size_1024,
        xla_static_text_len=xla_static_text_len,
        xla_recompile_warn_sec=max(0.1, float(rt.get("xla_recompile_warn_sec", 10.0))),
        vae_channels_last=bool(rt.get("vae_channels_last", True)),
        vae_fp8=bool(rt.get("vae_fp8", False)),
        compile_vae=bool(rt.get("compile_vae", True)),
        compile_dino=bool(rt.get("compile_dino", False)),
        compile_qwen=bool(rt.get("compile_qwen", False)),
        dino_compile_mode=_parse_compile_mode(rt.get("dino_compile_mode", "default")),
        qwen_compile_mode=_parse_compile_mode(rt.get("qwen_compile_mode", "default")),
        cudnn_benchmark=bool(rt.get("cudnn_benchmark", False)),
        qwen_quantization=qwen_quantization,
        shard_min_mb=shard_min_mb,
        shard_target_mb=shard_target_mb,
        shard_max_mb=shard_max_mb,
        max_buffered_rgb_items=max_buffered_rgb_items,
        prefetch_queue_size=prefetch_queue_size,
        prefetch_per_source=max(0, int(rt.get("prefetch_per_source", 0))),
        decode_workers=max(1, int(rt.get("decode_workers", 2))),
        danbooru_stream_workers=max(1, int(rt.get("danbooru_stream_workers", 1))),
        booru_bucket_batch_size=max(1, int(rt.get("booru_bucket_batch_size", 25))),
        upload_workers=max(1, int(rt.get("upload_workers", 1))),
        upload_queue_size=upload_queue_size,
        isolate_gpu_process=bool(rt.get("isolate_gpu_process", False)),
        resize_resample=_parse_resize_resample(rt.get("resize_resample", "lanczos")),
        shuffle_seed=int(rt.get("shuffle_seed", 42)),
        flush_tail_on_shutdown=bool(rt.get("flush_tail_on_shutdown", False)),
        save_dino_1024=bool(tc.get("save_dino_1024", False)),
        daily_upload_limit_gb=rt_daily_upload_limit_gb,
        gpu_pacing_enabled=bool(rt.get("gpu_pacing_enabled", True)),
        gpu_pacing_period_sec=gpu_pacing_period_sec,
        gpu_pacing_min_batch_size=gpu_pacing_min_batch_size,
    )

    hs = _mapping_section(raw, "http_stream")
    _warn_unknown_keys(hs, _KNOWN_SECTION_KEYS["http_stream"], "http_stream")
    chunk_size_bytes = int(hs.get("chunk_size_bytes", 131_072))
    if chunk_size_bytes < 1:
        raise ValueError(
            f"Config 'http_stream.chunk_size_bytes' must be >= 1, got {chunk_size_bytes}."
        )
    timeout_sec = _validate_positive_float(
        "http_stream.timeout_sec", float(hs.get("timeout_sec", 30.0))
    )
    max_retries = int(hs.get("max_retries", 8))
    if max_retries < 0:
        raise ValueError(f"Config 'http_stream.max_retries' must be >= 0, got {max_retries}.")
    backoff_base_sec = float(hs.get("backoff_base_sec", 1.0))
    backoff_max_sec = float(hs.get("backoff_max_sec", 60.0))
    if not math.isfinite(backoff_base_sec) or backoff_base_sec < 0.0:
        raise ValueError(
            "Config 'http_stream.backoff_base_sec' must be finite and >= 0, "
            f"got {backoff_base_sec}."
        )
    if not math.isfinite(backoff_max_sec) or backoff_max_sec < backoff_base_sec:
        raise ValueError(
            f"Config 'http_stream.backoff_max_sec' ({backoff_max_sec}) must be finite and >= "
            f"backoff_base_sec ({backoff_base_sec})."
        )
    parallel_range_workers = int(hs.get("parallel_range_workers", 1))
    if parallel_range_workers < 1:
        raise ValueError(
            "Config 'http_stream.parallel_range_workers' must be >= 1, "
            f"got {parallel_range_workers}."
        )
    range_chunk_bytes = int(hs.get("range_chunk_bytes", 524_288))
    if range_chunk_bytes < 65_536:
        raise ValueError(
            f"Config 'http_stream.range_chunk_bytes' must be >= 65536, got {range_chunk_bytes}."
        )
    socket_rcvbuf_bytes = int(hs.get("socket_rcvbuf_bytes", 0))
    if socket_rcvbuf_bytes < 0:
        raise ValueError(
            f"Config 'http_stream.socket_rcvbuf_bytes' must be >= 0, got {socket_rcvbuf_bytes}."
        )
    http_cfg = HttpStreamConfig(
        chunk_size_bytes=chunk_size_bytes,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        backoff_base_sec=backoff_base_sec,
        backoff_max_sec=backoff_max_sec,
        parallel_range_workers=parallel_range_workers,
        range_chunk_bytes=range_chunk_bytes,
        socket_rcvbuf_bytes=socket_rcvbuf_bytes,
    )

    rc = _mapping_section(raw, "rclone")
    _warn_unknown_keys(rc, _KNOWN_SECTION_KEYS["rclone"], "rclone")
    backend = str(rc.get("backend", "rclone")).strip().lower()
    if backend not in {"rclone", "gdrive_api"}:
        raise ValueError(
            f"Unsupported rclone.backend '{backend}'; expected 'rclone' or 'gdrive_api'."
        )
    rc_daily_limit_raw = rc.get("daily_upload_limit_gb")
    rc_daily_limit_gb = (
        _validate_positive_float("rclone.daily_upload_limit_gb", float(rc_daily_limit_raw))
        if rc_daily_limit_raw is not None
        else 700.0
    )
    if (
        rt_daily_upload_limit_gb is not None
        and rc_daily_limit_raw is not None
        and not math.isclose(
            rt_daily_upload_limit_gb, rc_daily_limit_gb, rel_tol=1e-9, abs_tol=1e-9
        )
    ):
        logger.warning(
            "Config specifies both runtime.daily_upload_limit_gb=%s and "
            "rclone.daily_upload_limit_gb=%s; using runtime value (%s GB).",
            rt_daily_upload_limit_gb,
            rc_daily_limit_gb,
            rt_daily_upload_limit_gb,
        )
    effective_daily_limit_gb = (
        rt_daily_upload_limit_gb if rt_daily_upload_limit_gb is not None else rc_daily_limit_gb
    )
    drive_chunk_mb = int(rc.get("drive_chunk_mb", 0))
    if drive_chunk_mb < 0 or (drive_chunk_mb != 0 and (drive_chunk_mb & (drive_chunk_mb - 1)) != 0):
        raise ValueError(
            f"Config 'rclone.drive_chunk_mb' must be 0 or a power of 2, got {drive_chunk_mb}."
        )
    rc_retries = int(rc.get("retries", 5))
    if rc_retries < 1:
        raise ValueError(f"Config 'rclone.retries' must be >= 1, got {rc_retries}.")
    rc_low_retries = int(rc.get("low_level_retries", 10))
    if rc_low_retries < 0:
        raise ValueError(f"Config 'rclone.low_level_retries' must be >= 0, got {rc_low_retries}.")
    rc_backoff = float(rc.get("rcat_backoff_base_sec", 2.0))
    if not math.isfinite(rc_backoff) or rc_backoff < 0.0:
        raise ValueError(
            f"Config 'rclone.rcat_backoff_base_sec' must be finite and >= 0, got {rc_backoff}."
        )
    rclone_cfg = RcloneConfig(
        backend=backend,
        retries=rc_retries,
        low_level_retries=rc_low_retries,
        rcat_backoff_base_sec=rc_backoff,
        verify_remote_size=bool(rc.get("verify_remote_size", True)),
        verify_remote_hash=bool(rc.get("verify_remote_hash", True)),
        daily_upload_limit_gb=effective_daily_limit_gb,
        shards_512_subdir=str(rc.get("shards_512_subdir", "shards_512")),
        shards_1024_subdir=str(rc.get("shards_1024_subdir", "shards_1024")),
        metadata_subdir=str(rc.get("metadata_subdir", "metadata")),
        save_local_metadata_parts=bool(rc.get("save_local_metadata_parts", False)),
        gdrive_chunk_mb=max(1, int(rc.get("gdrive_chunk_mb", 16))),
        drive_chunk_mb=drive_chunk_mb,
    )

    fl = _mapping_section(raw, "filters")
    _warn_unknown_keys(fl, _KNOWN_SECTION_KEYS["filters"], "filters")
    qp = _mapping_section(fl, "quality_percentiles", context="filters")
    _warn_unknown_keys(
        qp, _KNOWN_SECTION_KEYS["quality_percentiles"], "filters.quality_percentiles"
    )
    min_file_bytes = int(fl.get("min_file_bytes", 25_600))
    if min_file_bytes < 0:
        raise ValueError(f"Config 'filters.min_file_bytes' must be >= 0, got {min_file_bytes}.")
    max_aspect_ratio = float(fl.get("max_aspect_ratio", 2.5))
    if not math.isfinite(max_aspect_ratio) or max_aspect_ratio < 1.0:
        raise ValueError(
            f"Config 'filters.max_aspect_ratio' must be finite and >= 1.0, got {max_aspect_ratio}."
        )
    min_artist_character_freq = int(fl.get("min_artist_character_freq", 25))
    if min_artist_character_freq < 0:
        raise ValueError(
            "Config 'filters.min_artist_character_freq' must be >= 0, "
            f"got {min_artist_character_freq}."
        )
    filter_cfg = FilterConfig(
        allow_all_ratings=bool(fl.get("allow_all_ratings", True)),
        min_file_bytes=min_file_bytes,
        max_aspect_ratio=max_aspect_ratio,
        portrait_crop_y_offset=_validate_ratio(
            "filters.portrait_crop_y_offset", float(fl.get("portrait_crop_y_offset", 0.28))
        ),
        max_simple_bg_ratio=_validate_ratio(
            "filters.max_simple_bg_ratio", float(fl.get("max_simple_bg_ratio", 0.12))
        ),
        simple_bg_tags=list(fl.get("simple_bg_tags") or ["white_background", "simple_background"]),
        min_artist_character_freq=min_artist_character_freq,
        masterpiece_min=_validate_ratio(
            "filters.quality_percentiles.masterpiece_min",
            float(qp.get("masterpiece_min", 0.90)),
        ),
        best_quality_min=_validate_ratio(
            "filters.quality_percentiles.best_quality_min",
            float(qp.get("best_quality_min", 0.65)),
        ),
        low_quality_max=_validate_ratio(
            "filters.quality_percentiles.low_quality_max",
            float(qp.get("low_quality_max", 0.10)),
        ),
        technical_blacklist=list(fl.get("technical_blacklist") or []),
        vlm_cliche_strip_prob=_validate_ratio(
            "filters.vlm_cliche_strip_prob", float(fl.get("vlm_cliche_strip_prob", 0.50))
        ),
        cfg_dropout_prob=_validate_ratio(
            "filters.cfg_dropout_prob", float(fl.get("cfg_dropout_prob", 0.0))
        ),
    )

    ss = _mapping_section(raw, "state_sync")
    _warn_unknown_keys(ss, _KNOWN_SECTION_KEYS["state_sync"], "state_sync")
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
