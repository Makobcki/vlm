"""In-memory WebDataset .tar shard packing (BytesIO, zero disk I/O) and roundtrip reader."""

from __future__ import annotations

import hashlib
import io
import json
import random
import tarfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .fp8 import FP8TensorPayload, dequantize_fp8_e4m3fn

_USTAR_TEMPLATE = bytearray(512)
_USTAR_TEMPLATE[100:108] = b"0000644\x00"  # mode
_USTAR_TEMPLATE[108:116] = b"0000000\x00"  # uid
_USTAR_TEMPLATE[116:124] = b"0000000\x00"  # gid
_USTAR_TEMPLATE[136:148] = b"00000000000\x00"  # mtime
_USTAR_TEMPLATE[148:156] = b"        "  # checksum placeholder (8 spaces)
_USTAR_TEMPLATE[156:157] = b"0"  # REGTYPE
_USTAR_TEMPLATE[257:263] = b"ustar\x00"  # POSIX USTAR magic
_USTAR_TEMPLATE[263:265] = b"00"  # USTAR version
_USTAR_BASE_CHKSUM = sum(_USTAR_TEMPLATE)
_USTAR_MAX_SIZE = 0o100000000000  # 8 GiB (11 octal digits)
_ZERO_PADS: tuple[bytes, ...] = tuple(b"\x00" * i for i in range(512))
_TAR_EOF_BLOCKS = b"\x00" * 1024
_PARALLEL_HASH_MIN_BYTES = 1024 * 1024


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
        meta_est = (
            1024
            + len(self.original_caption.encode("utf-8"))
            + len(self.formatted_caption.encode("utf-8"))
        )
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


def _build_tar_header(name: str, size: int) -> bytes:
    """Encode a 512-byte POSIX USTAR header, falling back to PAX for long/non-ASCII names."""
    name_bytes = name.encode("utf-8")
    if len(name_bytes) <= 100 and name.isascii() and 0 <= size < _USTAR_MAX_SIZE:
        hdr = bytearray(_USTAR_TEMPLATE)
        hdr[: len(name_bytes)] = name_bytes
        size_bytes = f"{size:011o}\x00".encode("ascii")
        hdr[124:136] = size_bytes
        chksum = _USTAR_BASE_CHKSUM + sum(name_bytes) + sum(size_bytes)
        hdr[148:156] = f"{chksum:06o}\x00 ".encode("ascii")
        return bytes(hdr)
    info = tarfile.TarInfo(name=name)
    info.size = size
    return info.tobuf(format=tarfile.PAX_FORMAT)


def _append_tar_member(parts: list[bytes], name: str, data: bytes) -> int:
    """Append header, raw payload, and 512-byte alignment padding to `parts`; return total bytes."""
    hdr = _build_tar_header(name, len(data))
    parts.append(hdr)
    data_len = len(data)
    if data_len:
        parts.append(data)
        rem = data_len & 511
        if rem:
            pad_len = 512 - rem
            parts.append(_ZERO_PADS[pad_len])
            return len(hdr) + data_len + pad_len
    return len(hdr) + data_len


def pack_samples_to_bytesio(
    samples: list[EncodedSample],
    shard_name: str,
    pool: str,
    resolution_tier: int,
    shuffle_seed: int = 42,
) -> PackedShardBuffer:
    """Shuffle encoded samples in memory and pack into a WebDataset `.tar` inside `io.BytesIO`.

    Writes zero bytes to disk. Omits `<prefix>.dino.u8` whenever `sample.dino_pca is None`
    (marking `"has_dino": false` in `.meta.json`). Encodes POSIX USTAR headers directly (with
    PAX fallback for names > 100 bytes or non-ASCII), assembles the shard in one contiguous
    `bytes` allocation wrapped zero-copy by `io.BytesIO`, and overlaps incremental MD5 hashing
    with shard join + SHA-256 hashing.
    """
    if not samples:
        raise ValueError("Cannot pack an empty sample list into a shard.")

    ordered = list(samples)
    rng = random.Random(shuffle_seed)
    rng.shuffle(ordered)

    parts: list[bytes] = []
    size_bytes = 0
    sample_records: list[tuple[str, str, str, str]] = []
    metadata_rows: list[dict[str, Any]] = []

    for idx, sample in enumerate(ordered):
        meta_bytes = json.dumps(sample.build_meta_dict(), ensure_ascii=False).encode("utf-8")
        prefix = f"{idx:06d}_{sample.sample_key}"
        size_bytes += _append_tar_member(parts, f"{prefix}.latent.u8", sample.latent.raw_bytes)
        if sample.dino_pca is not None:
            size_bytes += _append_tar_member(parts, f"{prefix}.dino.u8", sample.dino_pca.raw_bytes)
        size_bytes += _append_tar_member(parts, f"{prefix}.text.u8", sample.text_emb.raw_bytes)
        size_bytes += _append_tar_member(parts, f"{prefix}.meta.json", meta_bytes)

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

    parts.append(_TAR_EOF_BLOCKS)
    size_bytes += len(_TAR_EOF_BLOCKS)

    if size_bytes >= _PARALLEL_HASH_MIN_BYTES:
        # Overlap incremental MD5 across `parts` with contiguous join + SHA-256 on main thread;
        # both OpenSSL digest implementations release the GIL.
        md5_result: list[str] = [""]
        md5_err: list[BaseException | None] = [None]

        def _compute_md5(chunks: list[bytes]) -> None:
            try:
                h_md5 = hashlib.md5()
                update = h_md5.update
                for chunk in chunks:
                    update(chunk)
                md5_result[0] = h_md5.hexdigest()
            except BaseException as exc:
                md5_err[0] = exc

        md5_thread = threading.Thread(
            target=_compute_md5,
            args=(parts,),
            name="shard-md5",
            daemon=True,
        )
        md5_thread.start()
        try:
            raw_tar = b"".join(parts)
            sha256 = hashlib.sha256(raw_tar).hexdigest()
        finally:
            md5_thread.join()
        if md5_err[0] is not None:
            raise md5_err[0]
        md5_hex = md5_result[0]
    else:
        raw_tar = b"".join(parts)
        sha256 = hashlib.sha256(raw_tar).hexdigest()
        md5_hex = hashlib.md5(raw_tar).hexdigest()

    del parts
    tar_buf = io.BytesIO(raw_tar)
    del raw_tar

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
    stream: io.BytesIO | None = None
    if isinstance(source, (bytes, bytearray)):
        stream = io.BytesIO(source)
        tf_ctx = tarfile.open(fileobj=stream, mode="r")
    elif isinstance(source, io.BytesIO):
        source.seek(0)
        tf_ctx = tarfile.open(fileobj=source, mode="r")
    else:
        tf_ctx = tarfile.open(source, mode="r")

    try:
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
    finally:
        if stream is not None:
            stream.close()

    samples: list[dict[str, Any]] = []
    for prefix in sorted(grouped):
        files = grouped[prefix]
        for req_ext in (".meta.json", ".latent.u8", ".text.u8"):
            if req_ext not in files:
                raise ValueError(
                    f"WebDataset shard sample {prefix!r} is missing required member {req_ext!r}."
                )
        meta = json.loads(files[".meta.json"].decode("utf-8"))
        tinfo = meta["tensors"]
        has_dino = bool(meta.get("has_dino", "dino_pca" in tinfo and ".dino.u8" in files))
        if has_dino and ".dino.u8" not in files:
            raise ValueError(
                f"WebDataset shard sample {prefix!r} declares has_dino=True "
                "but is missing '.dino.u8'."
            )

        if dequantize:
            latent: Any = dequantize_fp8_e4m3fn(
                files[".latent.u8"], tinfo["latent"]["shape"], tinfo["latent"]["scale"]
            )
            dino: Any = (
                dequantize_fp8_e4m3fn(
                    files[".dino.u8"], tinfo["dino_pca"]["shape"], tinfo["dino_pca"]["scale"]
                )
                if has_dino
                else None
            )
            text: Any = dequantize_fp8_e4m3fn(
                files[".text.u8"], tinfo["text_emb"]["shape"], tinfo["text_emb"]["scale"]
            )
        else:
            latent = files[".latent.u8"]
            dino = files[".dino.u8"] if has_dino else None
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
