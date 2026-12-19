"""Zero-torch FP8 wire protocol, streaming `.tar` reader, and RAM bucket shuffle pool.

Shared by `scripts/ram_server.py` (running on the lightweight i3-12100 Linux PC without PyTorch)
and `scripts/udit_train/lan_dataset.py` (running on the RTX 5060 Ti training PC).
"""

from __future__ import annotations

import collections
import json
import math
import random
import struct
import tarfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, BinaryIO

WIRE_MAGIC = b"UDITFP8B"
WIRE_VERSION = 1
_WIRE_PREFIX_STRUCT = struct.Struct("<8sII")
_SAMPLE_OVERHEAD_BYTES = 512
_KNOWN_EXTS = (".latent.u8", ".dino.u8", ".text.u8", ".meta.json")


@dataclass(slots=True)
class CompactFP8Sample:
    """Compact raw-FP8 (`uint8`) training sample stored inside the RAM shuffle pool."""

    latent_bytes: bytes
    latent_shape: tuple[int, int, int]  # (C=32, H/8, W/8)
    latent_scale: float
    dino_bytes: bytes | None
    dino_shape: tuple[int, int, int] | None  # (H/16, W/16, 64) or None
    dino_scale: float | None
    text_bytes: bytes
    text_len: int
    text_dim: int
    text_scale: float
    bucket_hw: tuple[int, int]
    has_dino: bool
    orig_id: str
    source: str
    rating: str
    quality_tag: str

    @property
    def bucket_key(self) -> tuple[int, int, bool]:
        """Pool bucket key ensuring homogeneous `(H, W, has_dino)` within every micro-batch."""
        return (self.bucket_hw[0], self.bucket_hw[1], self.has_dino)

    @property
    def nbytes(self) -> int:
        """Approximate resident RAM usage of this sample in bytes."""
        dino_len = len(self.dino_bytes) if self.dino_bytes is not None else 0
        return len(self.latent_bytes) + dino_len + len(self.text_bytes) + _SAMPLE_OVERHEAD_BYTES


def _split_member_name(name: str) -> tuple[str, str] | None:
    for ext in _KNOWN_EXTS:
        if name.endswith(ext):
            return name[: -len(ext)], ext
    return None


def _build_compact_sample(prefix: str, files: dict[str, bytes]) -> CompactFP8Sample | None:
    """Build and validate a `CompactFP8Sample` once all required members for `prefix` arrive."""
    meta_raw = files.get(".meta.json")
    latent_raw = files.get(".latent.u8")
    text_raw = files.get(".text.u8")
    if meta_raw is None or latent_raw is None or text_raw is None:
        return None

    meta = json.loads(meta_raw.decode("utf-8"))
    tinfo = meta["tensors"]
    lat_info = tinfo["latent"]
    txt_info = tinfo["text_emb"]

    lat_shape = tuple(int(d) for d in lat_info["shape"])
    if len(lat_shape) != 3:
        raise ValueError(f"Expected 3D latent shape for {prefix}, got {lat_shape}")
    if len(latent_raw) != math.prod(lat_shape):
        raise ValueError(
            f"Latent byte size mismatch for {prefix}: {len(latent_raw)} != {math.prod(lat_shape)}"
        )

    txt_shape = tuple(int(d) for d in txt_info["shape"])
    if len(txt_shape) != 2:
        raise ValueError(f"Expected 2D text shape for {prefix}, got {txt_shape}")
    text_len, text_dim = txt_shape
    if len(text_raw) != text_len * text_dim:
        raise ValueError(
            f"Text byte size mismatch for {prefix}: {len(text_raw)} != {text_len * text_dim}"
        )

    has_dino_meta = bool(meta.get("has_dino", "dino_pca" in tinfo))
    dino_raw: bytes | None = None
    dino_shape: tuple[int, int, int] | None = None
    dino_scale: float | None = None
    has_dino = False
    if has_dino_meta and "dino_pca" in tinfo:
        if ".dino.u8" not in files:
            return None
        dino_info = tinfo["dino_pca"]
        dino_raw = files[".dino.u8"]
        ds = tuple(int(d) for d in dino_info["shape"])
        if len(ds) != 3:
            raise ValueError(f"Expected 3D dino shape for {prefix}, got {ds}")
        if len(dino_raw) != math.prod(ds):
            raise ValueError(
                f"DINO byte size mismatch for {prefix}: {len(dino_raw)} != {math.prod(ds)}"
            )
        dino_shape = (ds[0], ds[1], ds[2])
        dino_scale = float(dino_info["scale"])
        has_dino = True

    bh, bw = int(meta["bucket_hw"][0]), int(meta["bucket_hw"][1])
    if bh % 32 != 0 or bw % 32 != 0:
        raise ValueError(f"Bucket hw must be divisible by 32 for {prefix}, got {(bh, bw)}")

    return CompactFP8Sample(
        latent_bytes=latent_raw,
        latent_shape=(lat_shape[0], lat_shape[1], lat_shape[2]),
        latent_scale=float(lat_info["scale"]),
        dino_bytes=dino_raw,
        dino_shape=dino_shape,
        dino_scale=dino_scale,
        text_bytes=text_raw,
        text_len=int(text_len),
        text_dim=int(text_dim),
        text_scale=float(txt_info["scale"]),
        bucket_hw=(bh, bw),
        has_dino=has_dino,
        orig_id=str(meta.get("orig_id", "")),
        source=str(meta.get("source", "")),
        rating=str(meta.get("rating", "")),
        quality_tag=str(meta.get("quality_tag", "")),
    )


def _is_entry_ready(files: dict[str, bytes]) -> bool:
    meta_raw = files.get(".meta.json")
    if meta_raw is None or ".latent.u8" not in files or ".text.u8" not in files:
        return False
    meta = json.loads(meta_raw.decode("utf-8"))
    if bool(meta.get("has_dino", "dino_pca" in meta.get("tensors", {}))):
        return ".dino.u8" in files
    return True


def iter_tar_fp8_samples(fileobj: BinaryIO) -> Iterator[CompactFP8Sample]:
    """Stream-parse a WebDataset `.tar` (`mode="r|"`) yielding compact FP8 samples on the fly.

    Pops each sample prefix immediately once all of its members arrive, keeping temporary
    demux memory O(1) relative to the total shard size.
    """
    pending: dict[str, dict[str, bytes]] = {}
    with tarfile.open(fileobj=fileobj, mode="r|") as tf:
        for member in tf:
            if not member.isfile():
                continue
            split = _split_member_name(member.name)
            if split is None:
                continue
            prefix, ext = split
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            data = extracted.read()
            bucket = pending.setdefault(prefix, {})
            bucket[ext] = data

            if ".meta.json" in bucket and _is_entry_ready(bucket):
                pending.pop(prefix)
                sample = _build_compact_sample(prefix, bucket)
                if sample is not None:
                    yield sample

    # Flush any remaining complete prefixes (defensive against unusual tar member orderings).
    for prefix in sorted(list(pending.keys())):
        files = pending.pop(prefix)
        sample = _build_compact_sample(prefix, files)
        if sample is not None:
            yield sample


def pack_fp8_batch_frame(samples: list[CompactFP8Sample]) -> bytes:
    """Pack a homogeneous-bucket list of FP8 samples into a compact binary HTTP frame.

    Wire layout:
        - `8s`: magic `b"UDITFP8B"`
        - `I`: version (`1`)
        - `I`: UTF-8 JSON header byte length
        - `<header_len>s`: JSON metadata + byte offsets/lengths
        - `latent_u8`: contiguous `[B, 32, H/8, W/8]` uint8 bytes
        - `dino_u8`: optional contiguous `[B, H/16, W/16, 64]` uint8 bytes (omitted if no dino)
        - `text_u8`: dynamically right-padded `[B, max_L, D_txt]` uint8 bytes (`0x00` pad)
        - `text_mask_u8`: `[B, max_L]` uint8 (`1` real token, `0` pad)
    """
    if not samples:
        raise ValueError("Cannot pack an empty micro-batch.")

    bs = len(samples)
    first = samples[0]
    bucket_hw = first.bucket_hw
    lat_shape = first.latent_shape
    has_dino = first.has_dino
    dino_shape = first.dino_shape
    text_dim = first.text_dim

    for s in samples[1:]:
        if s.bucket_hw != bucket_hw:
            raise ValueError(f"Mixed bucket_hw in micro-batch: {s.bucket_hw} != {bucket_hw}")
        if s.latent_shape != lat_shape:
            raise ValueError(f"Mixed latent_shape in micro-batch: {s.latent_shape} != {lat_shape}")
        if s.has_dino != has_dino:
            raise ValueError("Mixed has_dino flags in micro-batch.")
        if has_dino and s.dino_shape != dino_shape:
            raise ValueError(f"Mixed dino_shape in micro-batch: {s.dino_shape} != {dino_shape}")
        if s.text_dim != text_dim:
            raise ValueError(f"Mixed text_dim in micro-batch: {s.text_dim} != {text_dim}")

    max_text_len = max(1, max(s.text_len for s in samples))
    lat_nbytes_each = math.prod(lat_shape)
    dino_nbytes_each = math.prod(dino_shape) if (has_dino and dino_shape is not None) else 0
    txt_row_bytes = max_text_len * text_dim

    total_payload = (
        bs * lat_nbytes_each + bs * dino_nbytes_each + bs * txt_row_bytes + bs * max_text_len
    )

    header = {
        "batch_size": bs,
        "bucket_hw": [bucket_hw[0], bucket_hw[1]],
        "latent_shape": list(lat_shape),
        "latent_scales": [s.latent_scale for s in samples],
        "has_dino": has_dino,
        "dino_shape": list(dino_shape) if dino_shape is not None else None,
        "dino_scales": [float(s.dino_scale or 1.0) for s in samples] if has_dino else None,
        "max_text_len": max_text_len,
        "text_dim": text_dim,
        "text_lengths": [s.text_len for s in samples],
        "text_scales": [s.text_scale for s in samples],
        "orig_ids": [s.orig_id for s in samples],
        "sources": [s.source for s in samples],
        "ratings": [s.rating for s in samples],
        "quality_tags": [s.quality_tag for s in samples],
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    out = bytearray(_WIRE_PREFIX_STRUCT.size + len(header_bytes) + total_payload)
    _WIRE_PREFIX_STRUCT.pack_into(out, 0, WIRE_MAGIC, WIRE_VERSION, len(header_bytes))
    cursor = _WIRE_PREFIX_STRUCT.size
    out[cursor : cursor + len(header_bytes)] = header_bytes
    cursor += len(header_bytes)

    for s in samples:
        out[cursor : cursor + lat_nbytes_each] = s.latent_bytes
        cursor += lat_nbytes_each

    if has_dino:
        for s in samples:
            assert s.dino_bytes is not None
            out[cursor : cursor + dino_nbytes_each] = s.dino_bytes
            cursor += dino_nbytes_each

    txt_base = cursor
    for i, s in enumerate(samples):
        if s.text_len > 0:
            row_start = txt_base + i * txt_row_bytes
            n_copy = s.text_len * text_dim
            out[row_start : row_start + n_copy] = s.text_bytes
    cursor += bs * txt_row_bytes

    mask_base = cursor
    for i, s in enumerate(samples):
        if s.text_len > 0:
            row_start = mask_base + i * max_text_len
            out[row_start : row_start + s.text_len] = b"\x01" * s.text_len

    return bytes(out)


def unpack_fp8_batch_frame(
    data: bytes | bytearray | memoryview,
) -> tuple[dict[str, Any], memoryview, memoryview | None, memoryview, memoryview]:
    """Parse a binary FP8 micro-batch frame into header metadata and zero-copy byte views."""
    mv = memoryview(data)
    if len(mv) < _WIRE_PREFIX_STRUCT.size:
        raise ValueError(f"Truncated FP8 frame: {len(mv)} bytes")
    magic, version, header_len = _WIRE_PREFIX_STRUCT.unpack_from(mv, 0)
    if magic != WIRE_MAGIC:
        raise ValueError(f"Invalid FP8 frame magic: {magic!r}")
    if version != WIRE_VERSION:
        raise ValueError(f"Unsupported FP8 frame version: {version}")

    cursor = _WIRE_PREFIX_STRUCT.size
    if cursor + header_len > len(mv):
        raise ValueError("Truncated FP8 frame header.")
    header = json.loads(bytes(mv[cursor : cursor + header_len]).decode("utf-8"))
    cursor += header_len

    bs = int(header["batch_size"])
    lat_nbytes = bs * math.prod(int(d) for d in header["latent_shape"])
    has_dino = bool(header["has_dino"])
    dino_nbytes = (
        bs * math.prod(int(d) for d in header["dino_shape"])
        if has_dino and header.get("dino_shape") is not None
        else 0
    )
    max_text_len = int(header["max_text_len"])
    text_dim = int(header["text_dim"])
    txt_nbytes = bs * max_text_len * text_dim
    mask_nbytes = bs * max_text_len

    expected_end = cursor + lat_nbytes + dino_nbytes + txt_nbytes + mask_nbytes
    if expected_end != len(mv):
        raise ValueError(
            f"FP8 frame payload mismatch: got {len(mv)} bytes, expected {expected_end}"
        )

    lat_view = mv[cursor : cursor + lat_nbytes]
    cursor += lat_nbytes
    dino_view: memoryview | None = None
    if has_dino:
        dino_view = mv[cursor : cursor + dino_nbytes]
        cursor += dino_nbytes
    txt_view = mv[cursor : cursor + txt_nbytes]
    cursor += txt_nbytes
    mask_view = mv[cursor : cursor + mask_nbytes]

    return header, lat_view, dino_view, txt_view, mask_view


@dataclass(slots=True)
class _PoolEntry:
    """Resident sample wrapper tracking remaining reuse passes in `BucketShufflePool`."""

    sample: CompactFP8Sample
    remaining_uses: int


class BucketShufflePool:
    """Thread-safe bounded RAM pool that mixes samples across shards and groups by `bucket_hw`.

    Producer calls `put()` (blocks when `ram_bytes >= max_ram_bytes` for strict backpressure).
    HTTP handler threads call `pop_batch()` to retrieve uniform random micro-batches of a single
    `(bucket_h, bucket_w, has_dino)` key in O(batch_size) time.

    When `reuse_factor > 1`, each popped sample has its `remaining_uses` decremented and is
    placed into a short per-bucket cooldown deque before being randomly re-inserted into the
    active bucket, preventing immediate back-to-back repeats while freeing `ram_bytes` only once
    `remaining_uses` reaches zero.
    """

    def __init__(
        self,
        max_ram_gb: float = 10.0,
        min_warmup_samples: int = 4000,
        reuse_factor: int = 1,
        cooldown_batches: int = 2,
    ) -> None:
        if max_ram_gb <= 0:
            raise ValueError(f"max_ram_gb must be positive, got {max_ram_gb}")
        if int(reuse_factor) < 1:
            raise ValueError(f"reuse_factor must be >= 1, got {reuse_factor}")
        self.max_ram_gb = float(max_ram_gb)
        self.max_ram_bytes = max(1, int(self.max_ram_gb * (1024**3)))
        self.min_warmup_samples = max(1, int(min_warmup_samples))
        self.reuse_factor = int(reuse_factor)
        self._cooldown_depth = max(1, int(cooldown_batches))

        self._cond = threading.Condition()
        self._buckets: dict[tuple[int, int, bool], list[_PoolEntry]] = {}
        self._cooldown: dict[tuple[int, int, bool], collections.deque[list[_PoolEntry]]] = {}
        self._cooldown_counts: dict[tuple[int, int, bool], int] = {}
        self._ram_bytes = 0
        self._total_samples = 0
        self._warmed_up = False
        self._closed = False

    def close(self) -> None:
        """Wake all blocked producers/consumers during server shutdown."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def fill_ratio(self) -> float:
        """Return current RAM pool occupancy as `ram_used_bytes / max_ram_bytes`."""
        with self._cond:
            return self._ram_bytes / float(self.max_ram_bytes)

    def _promote_oldest_cooldown(self, key: tuple[int, int, bool], rng: random.Random) -> bool:
        """Move the oldest deferred-return batch for `key` into random active bucket positions."""
        dq = self._cooldown.get(key)
        if not dq:
            return False
        group = dq.popleft()
        new_count = self._cooldown_counts.get(key, 0) - len(group)
        if new_count > 0:
            self._cooldown_counts[key] = new_count
        else:
            self._cooldown_counts.pop(key, None)
        if not dq:
            del self._cooldown[key]

        bucket = self._buckets.setdefault(key, [])
        for entry in group:
            bucket.append(entry)
            swap_idx = rng.randrange(len(bucket))
            if swap_idx != len(bucket) - 1:
                bucket[swap_idx], bucket[-1] = bucket[-1], bucket[swap_idx]
        return True

    def put(self, sample: CompactFP8Sample, stop_event: threading.Event | None = None) -> bool:
        """Insert one sample into the RAM pool, blocking when memory ceiling is reached.

        Returns False if aborted by `stop_event` or `close()`.
        """
        size = sample.nbytes
        key = sample.bucket_key
        entry = _PoolEntry(sample=sample, remaining_uses=self.reuse_factor)
        with self._cond:
            while self._ram_bytes >= self.max_ram_bytes and not self._closed:
                if stop_event is not None and stop_event.is_set():
                    return False
                # Avoid deadlock if the RAM cap is hit before min_warmup_samples is reached.
                if not self._warmed_up and self._total_samples > 0:
                    self._warmed_up = True
                    self._cond.notify_all()
                self._cond.wait(timeout=0.5)
            if self._closed or (stop_event is not None and stop_event.is_set()):
                return False

            bucket = self._buckets.setdefault(key, [])
            bucket.append(entry)
            self._ram_bytes += size
            self._total_samples += 1
            if not self._warmed_up and (
                self._total_samples >= self.min_warmup_samples
                or self._ram_bytes >= self.max_ram_bytes
            ):
                self._warmed_up = True
            self._cond.notify_all()
            return True

    def mark_warmed_up(self) -> None:
        """Force warm-up completion (e.g. when a finite local corpus finishes loading)."""
        with self._cond:
            if self._total_samples > 0 and not self._warmed_up:
                self._warmed_up = True
                self._cond.notify_all()

    def pop_batch(self, batch_size: int, rng: random.Random) -> list[CompactFP8Sample] | None:
        """Pop `batch_size` unique random samples sharing a single `(H, W, has_dino)` bucket."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        with self._cond:
            if not self._warmed_up:
                return None

            for key in list(self._cooldown.keys()):
                if len(self._cooldown[key]) >= self._cooldown_depth:
                    self._promote_oldest_cooldown(key, rng)

            all_keys = self._buckets.keys() | self._cooldown.keys()
            eligible: list[tuple[tuple[int, int, bool], int]] = []
            for key in all_keys:
                total_unique = len(self._buckets.get(key, ())) + self._cooldown_counts.get(key, 0)
                if total_unique >= batch_size:
                    eligible.append((key, total_unique))
            if not eligible:
                return None

            weights = [count for _, count in eligible]
            chosen_key, _ = rng.choices(eligible, weights=weights, k=1)[0]

            while len(self._buckets.get(chosen_key, ())) < batch_size:
                if not self._promote_oldest_cooldown(chosen_key, rng):
                    break

            bucket = self._buckets.get(chosen_key)
            if not bucket or len(bucket) < batch_size:
                return None

            out: list[CompactFP8Sample] = []
            requeue: list[_PoolEntry] = []
            freed = 0
            evicted = 0
            for _ in range(batch_size):
                idx = rng.randrange(len(bucket))
                last_idx = len(bucket) - 1
                entry = bucket[idx]
                if idx != last_idx:
                    bucket[idx] = bucket[last_idx]
                bucket.pop()
                out.append(entry.sample)
                entry.remaining_uses -= 1
                if entry.remaining_uses > 0:
                    requeue.append(entry)
                else:
                    freed += entry.sample.nbytes
                    evicted += 1

            if requeue:
                dq = self._cooldown.setdefault(chosen_key, collections.deque())
                dq.append(requeue)
                self._cooldown_counts[chosen_key] = self._cooldown_counts.get(chosen_key, 0) + len(
                    requeue
                )

            if not bucket:
                self._buckets.pop(chosen_key, None)

            if freed > 0:
                self._ram_bytes = max(0, self._ram_bytes - freed)
            if evicted > 0:
                self._total_samples -= evicted
                self._cond.notify_all()
            return out

    def stats(self) -> dict[str, Any]:
        """Return thread-safe pool occupancy and bucket counts for `/health`."""
        with self._cond:
            buckets_ready: dict[str, int] = {}
            all_keys = sorted(self._buckets.keys() | self._cooldown_counts.keys())
            for bh, bw, has_dino in all_keys:
                key = (bh, bw, has_dino)
                count = len(self._buckets.get(key, ())) + self._cooldown_counts.get(key, 0)
                if count <= 0:
                    continue
                label = f"{bh}x{bw}" if has_dino else f"{bh}x{bw}_nodino"
                buckets_ready[label] = count
            return {
                "ram_used_gb": round(self._ram_bytes / (1024**3), 4),
                "max_ram_gb": round(self.max_ram_gb, 4),
                "buffered_samples": self._total_samples,
                "unique_buffered_samples": self._total_samples,
                "reuse_factor": self.reuse_factor,
                "buckets_ready": buckets_ready,
                "warmed_up": self._warmed_up,
            }
