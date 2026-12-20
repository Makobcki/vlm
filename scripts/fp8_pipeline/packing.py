"""In-memory WebDataset .tar shard packing (BytesIO, zero disk I/O) and roundtrip reader."""

from __future__ import annotations

import hashlib
import io
import json
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .fp8 import FP8TensorPayload, dequantize_fp8_e4m3fn


@dataclass
class EncodedSample:
    """Fully encoded FP8 training sample held in RAM before in-memory `.tar` packing."""

    sample_uid: str
    sample_key: str
    orig_id: str
    source: str
    pool: str
    resolution_tier: int  # 512 or 1024
    bucket_hw: tuple[int, int]
    rating: str
    year: int
    quality_tag: str
    original_caption: str
    formatted_caption: str
    caption_len: int
    latent: FP8TensorPayload  # NCHW [32, H/8, W/8]
    dino_pca: FP8TensorPayload | None  # NHWC [H/16, W/16, 64] or None when save_dino_1024=false
    text_emb: FP8TensorPayload  # LD [L_real, 1024]

    @property
    def has_dino(self) -> bool:
        """Return True if DINOv3 PCA tensor is included for this sample."""
        return self.dino_pca is not None

    def build_meta_dict(self) -> dict[str, Any]:
        """Build the self-describing meta.json contract for U-DiT-0.4B."""
        tensors: dict[str, Any] = {
            "latent": {
                "file_ext": "latent.u8",
                "dtype": self.latent.dtype,
                "storage": self.latent.storage,
                "layout": "NCHW",
                "udit_contract": (
                    "U-DiT-0.4B Input Stem PixelUnshuffle(2) input "
                    "[32, H/8, W/8] after FLUX.2 128-ch vae.bn"
                ),
                "shape": list(self.latent.shape),
                "scale": self.latent.scale,
                "bn_normalized": True,
            },
            "text_emb": {
                "file_ext": "text.u8",
                "dtype": self.text_emb.dtype,
                "storage": self.text_emb.storage,
                "layout": "LD",
                "udit_contract": (
                    "Qwen3.5-0.8B hidden_states[-2] unpadded real tokens [L_real, 1024]"
                ),
                "shape": list(self.text_emb.shape),
                "scale": self.text_emb.scale,
                "hidden_layer": -2,
            },
        }
        if self.dino_pca is not None:
            tensors["dino_pca"] = {
                "file_ext": "dino.u8",
                "dtype": self.dino_pca.dtype,
                "storage": self.dino_pca.storage,
                "layout": "NHWC",
                "udit_contract": (
                    "U-DiT-0.4B REPA target [H/16, W/16, 64] projected "
                    "from DINOv3-Small via frozen dino_pca.pt"
                ),
                "shape": list(self.dino_pca.shape),
                "scale": self.dino_pca.scale,
                "pca_dim": int(self.dino_pca.shape[-1]),
            }

        return {
            "schema_version": 2,
            "orig_id": self.orig_id,
            "source": self.source,
            "pool": self.pool,
            "resolution_tier": self.resolution_tier,
            "bucket_hw": [int(self.bucket_hw[0]), int(self.bucket_hw[1])],
            "has_dino": self.has_dino,
            "rating": self.rating,
            "year": int(self.year),
            "quality_tag": self.quality_tag,
            "caption_len": int(self.caption_len),
            "original_caption": self.original_caption,
            "formatted_caption": self.formatted_caption,
            "tensors": tensors,
        }

    def estimated_tar_bytes(self) -> int:
        """Fast upper-bound estimate of this sample's byte footprint inside a WebDataset `.tar`."""
        n_members = 4 if self.dino_pca is not None else 3
        total = n_members * 512
        total += ((self.latent.nbytes + 511) // 512) * 512
        if self.dino_pca is not None:
            total += ((self.dino_pca.nbytes + 511) // 512) * 512
        total += ((self.text_emb.nbytes + 511) // 512) * 512
        meta_est = 1024 + len(self.original_caption) + len(self.formatted_caption)
        total += ((meta_est + 511) // 512) * 512
        return total


@dataclass
class PackedShardBuffer:
    """In-memory finalized WebDataset `.tar` shard ready for `rclone rcat --size`."""

    shard_name: str
    pool: str
    resolution_tier: int
    tar_buffer: io.BytesIO
    size_bytes: int
    sha256: str
    num_samples: int
    sample_records: list[tuple[str, str, str, str]]  # (sample_uid, orig_id, source, pool)
    metadata_rows: list[dict[str, Any]]
    md5: str = ""


def _add_bytes_member(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def pack_samples_to_bytesio(
    samples: list[EncodedSample],
    shard_name: str,
    pool: str,
    resolution_tier: int,
    shuffle_seed: int = 42,
) -> PackedShardBuffer:
    """Shuffle encoded samples in memory and pack into a WebDataset `.tar` inside `io.BytesIO`.

    Writes zero bytes to disk. Omits `<prefix>.dino.u8` whenever `sample.dino_pca is None`
    (marking `"has_dino": false` in `.meta.json`).
    """
    if not samples:
        raise ValueError("Cannot pack an empty sample list into a shard.")

    ordered = list(samples)
    rng = random.Random(shuffle_seed)
    rng.shuffle(ordered)

    tar_buf = io.BytesIO()
    sample_records: list[tuple[str, str, str, str]] = []
    metadata_rows: list[dict[str, Any]] = []

    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for idx, sample in enumerate(ordered):
            meta_bytes = json.dumps(sample.build_meta_dict(), ensure_ascii=False).encode("utf-8")
            prefix = f"{idx:06d}_{sample.sample_key}"
            _add_bytes_member(tf, f"{prefix}.latent.u8", sample.latent.raw_bytes)
            if sample.dino_pca is not None:
                _add_bytes_member(tf, f"{prefix}.dino.u8", sample.dino_pca.raw_bytes)
            _add_bytes_member(tf, f"{prefix}.text.u8", sample.text_emb.raw_bytes)
            _add_bytes_member(tf, f"{prefix}.meta.json", meta_bytes)

            sample_records.append((sample.sample_uid, sample.orig_id, sample.source, sample.pool))
            metadata_rows.append(
                {
                    "sample_uid": sample.sample_uid,
                    "orig_id": sample.orig_id,
                    "source": sample.source,
                    "pool": sample.pool,
                    "resolution_tier": resolution_tier,
                    "bucket_h": sample.bucket_hw[0],
                    "bucket_w": sample.bucket_hw[1],
                    "has_dino": sample.has_dino,
                    "rating": sample.rating,
                    "year": sample.year,
                    "quality_tag": sample.quality_tag,
                    "caption_len": sample.caption_len,
                    "original_caption": sample.original_caption,
                    "formatted_caption": sample.formatted_caption,
                    "shard_name": shard_name,
                }
            )

    raw_view = tar_buf.getbuffer()
    size_bytes = len(raw_view)
    h_sha256 = hashlib.sha256()
    h_md5 = hashlib.md5()
    # Single cache-warm pass over 4 MiB chunks computes both SHA-256 (state.db) and MD5 (GDrive).
    chunk_step = 4 * 1024 * 1024
    for pos in range(0, size_bytes, chunk_step):
        chunk = raw_view[pos : pos + chunk_step]
        h_sha256.update(chunk)
        h_md5.update(chunk)
    sha256 = h_sha256.hexdigest()
    md5_hex = h_md5.hexdigest()
    raw_view.release()
    tar_buf.seek(0)

    return PackedShardBuffer(
        shard_name=shard_name,
        pool=pool,
        resolution_tier=resolution_tier,
        tar_buffer=tar_buf,
        size_bytes=size_bytes,
        sha256=sha256,
        num_samples=len(ordered),
        sample_records=sample_records,
        metadata_rows=metadata_rows,
        md5=md5_hex,
    )


def read_webdataset_shard(
    source: str | Path | bytes | io.BytesIO,
    dequantize: bool = True,
) -> list[dict[str, Any]]:
    """Read and optionally dequantize samples from a WebDataset `.tar` path or BytesIO buffer."""
    grouped: dict[str, dict[str, bytes]] = {}
    if isinstance(source, (bytes, bytearray)):
        stream: io.BytesIO | None = io.BytesIO(source)
        tf_ctx = tarfile.open(fileobj=stream, mode="r")
    elif isinstance(source, io.BytesIO):
        source.seek(0)
        tf_ctx = tarfile.open(fileobj=source, mode="r")
    else:
        tf_ctx = tarfile.open(source, mode="r")

    with tf_ctx as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw = fobj.read()
            name = member.name
            for ext in (".latent.u8", ".dino.u8", ".text.u8", ".meta.json"):
                if name.endswith(ext):
                    prefix = name[: -len(ext)]
                    grouped.setdefault(prefix, {})[ext] = raw
                    break

    samples: list[dict[str, Any]] = []
    for prefix in sorted(grouped):
        files = grouped[prefix]
        meta = json.loads(files[".meta.json"].decode("utf-8"))
        tinfo = meta["tensors"]
        has_dino = bool(meta.get("has_dino", "dino_pca" in tinfo and ".dino.u8" in files))

        if dequantize:
            latent: Any = dequantize_fp8_e4m3fn(
                files[".latent.u8"], tinfo["latent"]["shape"], tinfo["latent"]["scale"]
            )
            dino: Any = (
                dequantize_fp8_e4m3fn(
                    files[".dino.u8"], tinfo["dino_pca"]["shape"], tinfo["dino_pca"]["scale"]
                )
                if has_dino and ".dino.u8" in files
                else None
            )
            text: Any = dequantize_fp8_e4m3fn(
                files[".text.u8"], tinfo["text_emb"]["shape"], tinfo["text_emb"]["scale"]
            )
        else:
            latent = files[".latent.u8"]
            dino = files.get(".dino.u8") if has_dino else None
            text = files[".text.u8"]

        samples.append(
            {
                "prefix": prefix,
                "meta": meta,
                "latent": latent,
                "dino_pca": dino,
                "text_emb": text,
            }
        )
    return samples
