"""Zero-Disk streaming orchestrator: micro-buffer + dual RAM-buffer + background rclone rcat."""

from __future__ import annotations

import gzip
import hashlib
import inspect
import io
import logging
import math
import queue
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from .bucketing import (
    assign_bucket_no_upscale,
    decode_webp_crop_resize_rgb,
    parse_webp_header,
    pil_to_rgb_white_bg,
    smart_crop_resize,
    smart_crop_resize_bgr_cv2,
)
from .config import PipelineConfig
from .device import resolve_accelerator, resolve_backend_name
from .encoders import (
    UnifiedFP8Encoder,
    build_compile_cache_filename,
    load_torch_compile_cache,
    save_torch_compile_cache,
)
from .gpu_worker import ProcessIsolatedFP8Encoder
from .models import ModelsManifest
from .packing import EncodedSample, PackedShardBuffer, pack_samples_to_bytesio
from .pca import require_dino_pca
from .sources import (
    RawStreamSample,
    build_pool_stream_iterators,
    generate_synthetic_stream,
    interleave_weighted_sources,
)
from .state import PipelineStateDB, build_metadata_parquet_bytes
from .text_format import make_token_counter
from .uploader import (
    DailyUploadLimitReachedError,
    GDriveAPIUploader,
    RcloneRcatUploader,
    create_uploader,
)

logger = logging.getLogger(__name__)

_CV2_FAST_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP"})
try:
    import cv2 as _CV2  # type: ignore[import-not-found]

    # Prevent OpenCV's internal threadpool from oversubscribing our ThreadPoolExecutor workers.
    _CV2.setNumThreads(1)
except Exception:
    _CV2 = None


@dataclass
class _MicroBucketItem:
    sample: RawStreamSample
    resolution_tier: int
    bucket_hw: tuple[int, int]
    rgb_u8: np.ndarray | None
    prompt: str
    max_text_len: int


@dataclass
class _ReadyBatch:
    """Pre-stacked (optionally pinned) and pre-tokenized micro-batch ready for immediate GPU run."""

    res_tier: int
    items: list[_MicroBucketItem]
    rgb_arr: np.ndarray
    pinned_tensor: torch.Tensor | None
    prompts: list[str]
    max_text_len: int
    pretokenized: dict[str, torch.Tensor] | None = None
    bucket_hw: tuple[int, int] = (0, 0)


@dataclass
class ShardUploadJob:
    """In-memory shard + partitioned metadata payload queued for background pack & upload."""

    packed: PackedShardBuffer | None = None
    metadata_part_name: str = ""
    metadata_parquet_bytes: bytes = b""
    completed_archives: list[tuple[str, str, str]] = field(default_factory=list)
    archive_offsets: dict[tuple[str, str, str], list[tuple[int, int]]] = field(default_factory=dict)
    seq: int = -1
    raw_samples: list[EncodedSample] | None = None
    shard_name: str = ""
    pool: str = ""
    resolution_tier: int = 512
    shuffle_seed: int = 42
    require_512: bool = True


@dataclass
class UploadedShardReport:
    """Summary of one confirmed zero-disk uploaded shard."""

    shard_name: str
    pool: str
    resolution_tier: int
    num_samples: int
    size_bytes: int
    remote_path: str
    metadata_remote_path: str


@dataclass
class PipelineRunSummary:
    """Aggregated telemetry returned by `run_streaming_pipeline`."""

    pool: str
    samples_encoded_512: int
    samples_encoded_1024: int
    uploaded_shards: list[UploadedShardReport]
    peak_vram_gb: float
    elapsed_sec: float
    interrupted: bool = False


def _short_uid_hash(uid: str) -> str:
    return hashlib.blake2b(uid.encode("utf-8"), digest_size=8).hexdigest()


class _ShardAccumulator:
    """In-memory FP8 sample accumulator for a single resolution tier (256-512 MB target)."""

    def __init__(
        self,
        pool: str,
        resolution_tier: int,
        start_shard_idx: int,
        require_512: bool = True,
        worker_id: int | None = None,
    ) -> None:
        self.pool = pool
        self.resolution_tier = resolution_tier
        self.shard_idx = start_shard_idx
        self.require_512 = bool(require_512)
        self.worker_id = worker_id
        self.samples: list[EncodedSample] = []
        self.archive_counts: dict[tuple[str, str, str], int] = {}
        self.archive_offsets: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
        self.est_bytes: int = 1024

    def add(
        self,
        sample: EncodedSample,
        archive_key: tuple[str, str, str] | None = None,
        archive_offset: int = 0,
        archive_next_offset: int = 0,
    ) -> int:
        """Append one encoded sample and return updated estimated `.tar` size."""
        self.samples.append(sample)
        if archive_key is not None:
            self.archive_counts[archive_key] = self.archive_counts.get(archive_key, 0) + 1
            if archive_next_offset > 0:
                self.archive_offsets.setdefault(archive_key, []).append(
                    (int(archive_offset), int(archive_next_offset))
                )
        self.est_bytes += sample.estimated_tar_bytes()
        return self.est_bytes

    def pop_archive_counts(self) -> dict[tuple[str, str, str], int]:
        """Detach and clear per-archive sample counts accumulated in this shard."""
        counts = self.archive_counts
        self.archive_counts = {}
        return counts

    def pop_archive_offsets(self) -> dict[tuple[str, str, str], list[tuple[int, int]]]:
        """Detach and clear per-archive `(offset, next_offset)` tuples accumulated in this shard."""
        offsets = self.archive_offsets
        self.archive_offsets = {}
        return offsets

    def pop_packed(self, shuffle_seed: int) -> PackedShardBuffer:
        """Pack accumulated samples into `io.BytesIO`, advance shard index, and clear RAM list."""
        shard_name, samples, eff_seed = self.pop_raw_samples(shuffle_seed=shuffle_seed)
        return pack_samples_to_bytesio(
            samples=samples,
            shard_name=shard_name,
            pool=self.pool,
            resolution_tier=self.resolution_tier,
            shuffle_seed=eff_seed,
        )

    def pop_raw_samples(self, shuffle_seed: int) -> tuple[str, list[EncodedSample], int]:
        """Detach accumulated samples in O(1) for asynchronous background packing."""
        if self.worker_id is not None:
            shard_name = (
                f"{self.pool}_{self.resolution_tier}px_w{self.worker_id:02d}_"
                f"{self.shard_idx:06d}.tar"
            )
            eff_seed = (
                shuffle_seed
                + (self.worker_id + 1) * 1_000_003
                + self.shard_idx * 17
                + self.resolution_tier
            )
        else:
            shard_name = f"{self.pool}_{self.resolution_tier}px_{self.shard_idx:06d}.tar"
            eff_seed = shuffle_seed + self.shard_idx * 17 + self.resolution_tier
        samples = self.samples
        self.samples = []
        self.archive_counts = {}
        self.archive_offsets = {}
        self.shard_idx += 1
        self.est_bytes = 1024
        return shard_name, samples, eff_seed


class _PrefetchProducer:
    """Background HTTP + multi-threaded PIL decode/crop/tokenize producer.

    A single coordinator thread pulls from `stream` and performs SQLite deduplication
    (`state_db.is_sample_complete`) before submitting raw bytes to a bounded
    `ThreadPoolExecutor(max_workers=decode_workers)`. Each worker thread lazily creates its own
    tokenizer via `threading.local()` + `tokenizer_factory` (e.g. `encoder.clone_tokenizer`) so
    Rust tokenizer state is never shared across threads.
    """

    def __init__(
        self,
        stream: Any,
        state_db: PipelineStateDB,
        resolutions: list[int],
        require_1024: bool,
        max_l512: int,
        max_l1024: int,
        portrait_y_offset: float,
        max_samples: int | None,
        stop_event: threading.Event,
        queue_size: int = 64,
        pool_name: str = "base",
        decode_workers: int = 2,
        tokenizer_factory: Callable[[], Any] | None = None,
        stream_stop_event: threading.Event | None = None,
        max_aspect_ratio: float = 2.5,
        resize_resample: str = "lanczos",
        require_512: bool = True,
        on_sample_dropped: Callable[[RawStreamSample], None] | None = None,
    ) -> None:
        self._stream = stream
        self._state_db = state_db
        self._resolutions = list(resolutions)
        self._min_short_side = max(self._resolutions) if self._resolutions else 0
        self._max_aspect_ratio = float(max_aspect_ratio)
        self._resize_resample = str(resize_resample)
        self._require_1024 = require_1024
        self._require_512 = bool(require_512)
        self._on_sample_dropped = on_sample_dropped
        self._max_l512 = max_l512
        self._max_l1024 = max_l1024
        self._portrait_y_offset = portrait_y_offset
        self._max_samples = max_samples
        self._stop_event = stop_event
        self._local_stop = stream_stop_event if stream_stop_event is not None else threading.Event()
        self._decode_workers = max(1, int(decode_workers))
        self._max_in_flight = max(4, self._decode_workers * 4)
        self._tokenizer_factory = tokenizer_factory
        self._tls = threading.local()
        self.queue: queue.Queue[list[_MicroBucketItem] | None] = queue.Queue(
            maxsize=max(1, int(queue_size))
        )
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()
        self.ingested_count = 0
        self.in_flight_count = 0
        self.eof = False
        self._thread = threading.Thread(
            target=self._producer_loop,
            name=f"http-pil-prefetch-{pool_name}",
            daemon=True,
        )
        logger.info(
            "PrefetchProducer(%s) started (decode_workers=%d, decode_backend=%s, "
            "resize_resample=%s, queue_size=%d)",
            pool_name,
            self._decode_workers,
            "cv2" if _CV2 is not None else "pil",
            self._resize_resample,
            self.queue.maxsize,
        )
        self._thread.start()

    def _should_stop(self) -> bool:
        return self._stop_event.is_set() or self._local_stop.is_set()

    def _set_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._error is None:
                self._error = exc

    def check_error(self) -> None:
        """Re-raise any exception encountered inside the background prefetch producer."""
        with self._error_lock:
            err = self._error
        if err is not None:
            raise err

    def _get_worker_token_counter(self) -> Callable[[str], int]:
        tc: Callable[[str], int] | None = getattr(self._tls, "token_counter", None)
        if tc is None:
            tok = self._tokenizer_factory() if self._tokenizer_factory is not None else None
            self._tls.tokenizer = tok
            tc = make_token_counter(tok)
            self._tls.token_counter = tc
        return tc

    def _decode_and_format_sample(self, sample: RawStreamSample) -> list[_MicroBucketItem] | None:
        """Decode bytes with PIL (EXIF + alpha composite), smart-crop, and format captions."""
        fn_512 = sample.format_fn_512
        fn_1024 = sample.format_fn_1024
        tok_counter = (
            self._get_worker_token_counter()
            if (fn_512 is not None or fn_1024 is not None)
            else None
        )
        accepted = False
        fatal = False
        try:
            # Zero-PIL fast path for opaque non-EXIF WebP (98%+ of Danbooru2026):
            # parses the 30-byte RIFF/WEBP header without GIL contention, then decodes directly
            # into the cropped+downscaled RGB bucket via libwebp (~2.4x faster than PIL+cv2).
            raw_b = sample.raw_bytes
            if len(raw_b) >= 30 and raw_b[:4] == b"RIFF" and raw_b[8:12] == b"WEBP":
                webp_hdr = parse_webp_header(raw_b)
                if webp_hdr is not None:
                    rw_w, rh_w, has_alpha_w, has_exif_w, is_anim_w = webp_hdr
                    if is_anim_w:
                        return None
                    if min(rw_w, rh_w) < self._min_short_side:
                        return None
                    if max(rw_w / rh_w, rh_w / rw_w) > self._max_aspect_ratio:
                        return None
                    if not has_alpha_w and not has_exif_w:
                        assigned_w: dict[int, tuple[int, int]] = {}
                        for res in self._resolutions:
                            b_hw = assign_bucket_no_upscale(rw_w, rh_w, base_res=res)
                            if b_hw is None:
                                return None
                            assigned_w[res] = b_hw

                        decoded_tiers_w: dict[int, np.ndarray] | None = None
                        if len(self._resolutions) == 1:
                            res0 = self._resolutions[0]
                            bh0, bw0 = assigned_w[res0]
                            rgb_w = decode_webp_crop_resize_rgb(
                                raw_b,
                                src_w=rw_w,
                                src_h=rh_w,
                                target_h=bh0,
                                target_w=bw0,
                                portrait_y_offset=self._portrait_y_offset,
                            )
                            if rgb_w is not None:
                                decoded_tiers_w = {res0: rgb_w}
                        if decoded_tiers_w is None and _CV2 is not None:
                            dec_w = _CV2.imdecode(
                                np.frombuffer(raw_b, dtype=np.uint8), _CV2.IMREAD_COLOR
                            )
                            if (
                                dec_w is not None
                                and dec_w.ndim == 3
                                and dec_w.shape[2] == 3
                                and dec_w.dtype == np.uint8
                                and all(
                                    dec_w.shape[0] >= bh and dec_w.shape[1] >= bw
                                    for bh, bw in assigned_w.values()
                                )
                            ):
                                decoded_tiers_w = {
                                    res: smart_crop_resize_bgr_cv2(
                                        dec_w,
                                        target_h=assigned_w[res][0],
                                        target_w=assigned_w[res][1],
                                        portrait_y_offset=self._portrait_y_offset,
                                        cv2_module=_CV2,
                                    )
                                    for res in self._resolutions
                                }

                        if decoded_tiers_w is not None:
                            if sample.width <= 0 or sample.height <= 0:
                                sample.width = rw_w
                                sample.height = rh_w
                            cap_512 = sample.formatted_caption_512
                            cap_1024 = sample.formatted_caption_1024
                            if tok_counter is not None:
                                if fn_512 is not None:
                                    cap_512 = fn_512(tok_counter)
                                    sample.formatted_caption_512 = cap_512
                                if fn_1024 is not None:
                                    cap_1024 = fn_1024(tok_counter)
                                    sample.formatted_caption_1024 = cap_1024
                            cropped_items_w: list[_MicroBucketItem] = []
                            for res in self._resolutions:
                                bh, bw = assigned_w[res]
                                prompt = cap_1024 if (res == 1024 and cap_1024) else cap_512
                                l_max = self._max_l1024 if res == 1024 else self._max_l512
                                cropped_items_w.append(
                                    _MicroBucketItem(
                                        sample=sample,
                                        resolution_tier=res,
                                        bucket_hw=(bh, bw),
                                        rgb_u8=decoded_tiers_w[res],
                                        prompt=prompt,
                                        max_text_len=l_max,
                                    )
                                )
                            accepted = True
                            return cropped_items_w

            with Image.open(io.BytesIO(raw_b)) as opened:
                if getattr(opened, "is_animated", False) and getattr(opened, "n_frames", 1) > 1:
                    return None
                raw_w, raw_h = opened.size
                if raw_w <= 0 or raw_h <= 0:
                    return None
                # Rotation-invariant early header filter avoids decoding pixels of rejected images.
                if min(raw_w, raw_h) < self._min_short_side:
                    return None
                if max(raw_w / raw_h, raw_h / raw_w) > self._max_aspect_ratio:
                    return None

                assigned: dict[int, tuple[int, int]] | None = None
                orig_w, orig_h = raw_w, raw_h
                img_fmt = str(opened.format or "").upper()
                img_mode = str(opened.mode or "")
                has_trns = "transparency" in opened.info
                orientation = 1
                if img_fmt in ("JPEG", "WEBP", "TIFF"):
                    try:
                        orientation = int(opened.getexif().get(274, 1))
                    except Exception:
                        orientation = 1

                # Fast OpenCV path (~45-50% faster than PIL on multi-core Xeon CPUs):
                # handles opaque RGB/L/YCbCr (incl. EXIF rotation via IMREAD_COLOR) and opaque
                # RGBA PNGs; falls back cleanly to PIL for transparent alpha, tRNS, or palette.
                cv2_mod = _CV2
                bgr_cv: np.ndarray | None = None
                if cv2_mod is not None and img_fmt in _CV2_FAST_FORMATS:
                    if img_mode in ("RGB", "L", "YCbCr") and not has_trns:
                        im_flags = cv2_mod.IMREAD_COLOR
                        if img_fmt == "JPEG" and orientation == 1:
                            pre_assigned_cv: dict[int, tuple[int, int]] = {}
                            for res in self._resolutions:
                                b_hw = assign_bucket_no_upscale(raw_w, raw_h, base_res=res)
                                if b_hw is None:
                                    return None
                                pre_assigned_cv[res] = b_hw
                            assigned = pre_assigned_cv
                            max_bw = max(bw for _, bw in assigned.values())
                            max_bh = max(bh for bh, _ in assigned.values())
                            if raw_w >= max_bw * 8 + 8 and raw_h >= max_bh * 8 + 8:
                                im_flags = cv2_mod.IMREAD_REDUCED_COLOR_8
                            elif raw_w >= max_bw * 4 + 4 and raw_h >= max_bh * 4 + 4:
                                im_flags = cv2_mod.IMREAD_REDUCED_COLOR_4
                            elif raw_w >= max_bw * 2 + 2 and raw_h >= max_bh * 2 + 2:
                                im_flags = cv2_mod.IMREAD_REDUCED_COLOR_2
                        decoded = cv2_mod.imdecode(
                            np.frombuffer(sample.raw_bytes, dtype=np.uint8), im_flags
                        )
                        if (
                            decoded is not None
                            and decoded.ndim == 3
                            and decoded.shape[2] == 3
                            and decoded.dtype == np.uint8
                        ):
                            bgr_cv = decoded
                    elif img_mode == "RGBA" and orientation == 1:
                        decoded = cv2_mod.imdecode(
                            np.frombuffer(sample.raw_bytes, dtype=np.uint8),
                            cv2_mod.IMREAD_UNCHANGED,
                        )
                        if (
                            decoded is not None
                            and decoded.ndim == 3
                            and decoded.shape[2] == 4
                            and decoded.dtype == np.uint8
                            and int(decoded[:, :, 3].min()) == 255
                        ):
                            bgr_cv = decoded[:, :, :3]

                if bgr_cv is not None:
                    if assigned is None:
                        cv_h, cv_w = int(bgr_cv.shape[0]), int(bgr_cv.shape[1])
                        orig_w, orig_h = cv_w, cv_h
                        assigned = {}
                        for res in self._resolutions:
                            b_hw = assign_bucket_no_upscale(cv_w, cv_h, base_res=res)
                            if b_hw is None:
                                return None
                            assigned[res] = b_hw
                    # Verify decoded array satisfies strict no-upscale guard for every tier
                    if all(
                        bgr_cv.shape[0] >= bh and bgr_cv.shape[1] >= bw
                        for bh, bw in assigned.values()
                    ):
                        if sample.width <= 0 or sample.height <= 0:
                            sample.width = orig_w
                            sample.height = orig_h

                        cap_512 = sample.formatted_caption_512
                        cap_1024 = sample.formatted_caption_1024
                        if tok_counter is not None:
                            if fn_512 is not None:
                                cap_512 = fn_512(tok_counter)
                                sample.formatted_caption_512 = cap_512
                            if fn_1024 is not None:
                                cap_1024 = fn_1024(tok_counter)
                                sample.formatted_caption_1024 = cap_1024

                        cropped_items_cv: list[_MicroBucketItem] = []
                        for res in self._resolutions:
                            bh, bw = assigned[res]
                            cropped = smart_crop_resize_bgr_cv2(
                                bgr_cv,
                                target_h=bh,
                                target_w=bw,
                                portrait_y_offset=self._portrait_y_offset,
                                cv2_module=cv2_mod,
                            )
                            prompt = cap_1024 if (res == 1024 and cap_1024) else cap_512
                            l_max = self._max_l1024 if res == 1024 else self._max_l512
                            cropped_items_cv.append(
                                _MicroBucketItem(
                                    sample=sample,
                                    resolution_tier=res,
                                    bucket_hw=(bh, bw),
                                    rgb_u8=cropped,
                                    prompt=prompt,
                                    max_text_len=l_max,
                                )
                            )
                        accepted = True
                        return cropped_items_cv
                    assigned = None

                drafted = False
                max_bw = 0
                max_bh = 0
                if img_fmt == "JPEG" and orientation == 1:
                    if assigned is None:
                        pre_assigned: dict[int, tuple[int, int]] = {}
                        for res in self._resolutions:
                            b_hw = assign_bucket_no_upscale(raw_w, raw_h, base_res=res)
                            if b_hw is None:
                                return None
                            pre_assigned[res] = b_hw
                        assigned = pre_assigned
                    max_bw = max(bw for _, bw in assigned.values())
                    max_bh = max(bh for bh, _ in assigned.values())
                    if raw_w >= max_bw * 2 and raw_h >= max_bh * 2:
                        opened.draft("RGB", (max_bw, max_bh))
                        drafted = True

                # Post-draft no-upscale guard: if libjpeg IDCT scaling undershot required bucket
                # dimensions, reopen cleanly at full resolution without draft().
                if drafted and (opened.width < max_bw or opened.height < max_bh):
                    with Image.open(io.BytesIO(sample.raw_bytes)) as full_opened:
                        ImageOps.exif_transpose(full_opened, in_place=True)
                        rgb_im = pil_to_rgb_white_bg(full_opened, copy_rgb=True)
                else:
                    ImageOps.exif_transpose(opened, in_place=True)
                    rgb_im = pil_to_rgb_white_bg(opened, copy_rgb=False)

                if assigned is None:
                    w, h = rgb_im.size
                    orig_w, orig_h = w, h
                    assigned = {}
                    for res in self._resolutions:
                        b_hw = assign_bucket_no_upscale(w, h, base_res=res)
                        if b_hw is None:
                            return None
                        assigned[res] = b_hw
                elif any(rgb_im.height < bh or rgb_im.width < bw for bh, bw in assigned.values()):
                    return None

                if sample.width <= 0 or sample.height <= 0:
                    sample.width = orig_w
                    sample.height = orig_h

                cap_512 = sample.formatted_caption_512
                cap_1024 = sample.formatted_caption_1024
                if tok_counter is not None:
                    if fn_512 is not None:
                        cap_512 = fn_512(tok_counter)
                        sample.formatted_caption_512 = cap_512
                    if fn_1024 is not None:
                        cap_1024 = fn_1024(tok_counter)
                        sample.formatted_caption_1024 = cap_1024

                cropped_items: list[_MicroBucketItem] = []
                for res in self._resolutions:
                    bh, bw = assigned[res]
                    cropped = smart_crop_resize(
                        rgb_im,
                        target_h=bh,
                        target_w=bw,
                        portrait_y_offset=self._portrait_y_offset,
                        resample=self._resize_resample,
                    )
                    prompt = cap_1024 if (res == 1024 and cap_1024) else cap_512
                    l_max = self._max_l1024 if res == 1024 else self._max_l512
                    cropped_items.append(
                        _MicroBucketItem(
                            sample=sample,
                            resolution_tier=res,
                            bucket_hw=(bh, bw),
                            rgb_u8=cropped,
                            prompt=prompt,
                            max_text_len=l_max,
                        )
                    )
                accepted = True
                return cropped_items
        except Exception as exc:
            logger.warning(
                "Skipping corrupt/undecodable sample %s (%s: %s).",
                sample.sample_uid,
                type(exc).__name__,
                exc,
            )
            return None
        except BaseException:
            fatal = True
            raise
        finally:
            sample.raw_bytes = b""
            sample.format_fn_512 = None
            sample.format_fn_1024 = None
            if not accepted and not fatal and self._on_sample_dropped is not None:
                self._on_sample_dropped(sample)

    def _put_item(self, item: list[_MicroBucketItem]) -> bool:
        """Enqueue a cropped item list while remaining responsive to shutdown signals."""
        while not self._should_stop():
            try:
                self.queue.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _push_sentinel(self) -> None:
        """Signal EOF to consumer without ever deadlocking on a full queue."""
        while True:
            try:
                self.queue.put(None, timeout=0.1)
                return
            except queue.Full:
                if self._should_stop():
                    try:
                        self.queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self.queue.put_nowait(None)
                    except queue.Full:
                        pass
                    return

    def _drain_completed(
        self,
        in_flight: set[Future[list[_MicroBucketItem] | None]],
        *,
        block_for_one: bool,
    ) -> bool:
        """Collect finished futures and enqueue decoded items. Returns False when stopped."""
        if not in_flight:
            return True
        if block_for_one:
            done, _ = wait(in_flight, timeout=0.05, return_when=FIRST_COMPLETED)
        else:
            done = {f for f in in_flight if f.done()}
        for fut in done:
            in_flight.remove(fut)
            self.in_flight_count = len(in_flight)
            if self._should_stop():
                return False
            res_items = fut.result()
            if res_items is None:
                continue
            if self._max_samples is not None and self.ingested_count >= self._max_samples:
                return False
            self.ingested_count += 1
            if not self._put_item(res_items):
                return False
        self.in_flight_count = len(in_flight)
        return True

    def _producer_loop(self) -> None:
        in_flight: set[Future[list[_MicroBucketItem] | None]] = set()
        executor = ThreadPoolExecutor(
            max_workers=self._decode_workers,
            thread_name_prefix="pil-decode",
        )
        try:
            for sample in self._stream:
                if self._should_stop():
                    break
                if self._max_samples is not None and self.ingested_count >= self._max_samples:
                    break
                if not self._drain_completed(in_flight, block_for_one=False):
                    break
                if self._max_samples is not None and self.ingested_count >= self._max_samples:
                    break
                # Keep SQLite deduplication strictly on the single coordinator thread.
                if self._require_512:
                    already_done = self._state_db.is_sample_complete(
                        sample.sample_uid, require_1024=self._require_1024
                    )
                else:
                    already_done = self._state_db.is_sample_complete(
                        sample.sample_uid,
                        require_1024=self._require_1024,
                        require_512=False,
                    )
                if already_done:
                    if self._on_sample_dropped is not None:
                        self._on_sample_dropped(sample)
                    continue

                while len(in_flight) >= self._max_in_flight and not self._should_stop():
                    if not self._drain_completed(in_flight, block_for_one=True):
                        break
                if self._should_stop():
                    break
                if self._max_samples is not None and self.ingested_count >= self._max_samples:
                    break

                fut = executor.submit(self._decode_and_format_sample, sample)
                in_flight.add(fut)
                self.in_flight_count = len(in_flight)

            while in_flight and not self._should_stop():
                if not self._drain_completed(in_flight, block_for_one=True):
                    break
        except BaseException as exc:
            self._set_error(exc)
        finally:
            self._local_stop.set()
            close_fn = getattr(self._stream, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            for fut in in_flight:
                fut.cancel()
            in_flight.clear()
            self.in_flight_count = 0
            executor.shutdown(wait=True, cancel_futures=True)
            self.eof = True
            self._push_sentinel()

    def stop_and_join(self, timeout: float = 10.0) -> None:
        """Signal the producer to stop, drain its queue to prevent blocking, and join cleanly."""
        self._local_stop.set()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=timeout)


class _BatchAssembler:
    """Background batch assembler: drains `producer.queue`, stacks into pinned RAM, tokenizes.

    Eliminates inter-batch CPU bubbles (`producer.queue.get`, `micro_queues` bucketing,
    38 MB `np.stack` + pinned copy, and Rust prompt tokenization) from the main GPU thread.
    """

    def __init__(
        self,
        producer: _PrefetchProducer,
        get_target_bs: Callable[[int], int],
        max_buffered_rgb_items: int,
        stop_event: threading.Event,
        flush_tail_on_shutdown: bool,
        use_pinned: bool,
        tokenizer_factory: Callable[[], Any] | None = None,
        pad_to_max_len: bool = False,
        pool_name: str = "base",
        ready_queue_size: int = 6,
        enable_starvation_flush: bool = False,
        should_starvation_flush: Callable[[], bool] | None = None,
        starvation_flush_sec: float = 0.20,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._producer = producer
        self._get_target_bs = get_target_bs
        self._max_buffered_rgb_items = max(1, int(max_buffered_rgb_items))
        self._stop_event = stop_event
        self._local_stop = threading.Event()
        self._flush_tail_on_shutdown = bool(flush_tail_on_shutdown)
        self._use_pinned = bool(use_pinned)
        self._tokenizer_factory = tokenizer_factory
        self._pad_to_max_len = bool(pad_to_max_len)
        self._enable_starvation_flush = bool(enable_starvation_flush)
        self._should_starvation_flush = should_starvation_flush
        self._starvation_flush_sec = max(0.01, float(starvation_flush_sec))
        self._clock = clock_fn
        self.ready_queue: queue.Queue[_ReadyBatch | None] = queue.Queue(
            maxsize=max(1, int(ready_queue_size))
        )
        self._free_pinned: dict[tuple[int, int, int], list[torch.Tensor]] = {}
        self._free_np_bufs: dict[tuple[int, int, int], list[np.ndarray]] = {}
        self._pinned_lock = threading.Lock()
        self._ready_count_lock = threading.Lock()
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()
        self.buffered_rgb_count = 0
        self._ready_pushed_rgb = 0
        self._ready_popped_rgb = 0
        self._thread = threading.Thread(
            target=self._loop,
            name=f"batch-assembler-{pool_name}",
            daemon=True,
        )
        self._thread.start()

    @property
    def ready_rgb_count(self) -> int:
        """Approximate count of decoded RGB items currently waiting inside `ready_queue`."""
        with self._ready_count_lock:
            return max(0, self._ready_pushed_rgb - self._ready_popped_rgb)

    def on_ready_popped(self, num_items: int) -> None:
        """Record that `num_items` were dequeued from `ready_queue` by the GPU consumer."""
        if num_items > 0:
            with self._ready_count_lock:
                self._ready_popped_rgb += int(num_items)

    def _should_stop(self) -> bool:
        return self._stop_event.is_set() or self._local_stop.is_set()

    def _set_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._error is None:
                self._error = exc

    def check_error(self) -> None:
        """Re-raise any exception encountered in the batch assembler thread."""
        with self._error_lock:
            err = self._error
        if err is not None:
            raise err

    def release_pinned(self, tensor: torch.Tensor | None) -> None:
        """Return a pinned staging tensor to the bounded per-shape reuse pool."""
        if tensor is None or not self._use_pinned:
            return
        key = (int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2]))
        with self._pinned_lock:
            bucket = self._free_pinned.setdefault(key, [])
            if len(bucket) < 2:
                bucket.append(tensor)

    def release_np_buf(self, arr: np.ndarray | None) -> None:
        """Return a pre-allocated uint8 numpy staging array to avoid mmap/page-fault storms."""
        if arr is None or self._use_pinned or arr.ndim != 4 or arr.shape[0] == 0:
            return
        key = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
        with self._pinned_lock:
            bucket = self._free_np_bufs.setdefault(key, [])
            if len(bucket) < 2:
                bucket.append(arr)

    def release_batch_buffer(self, batch: _ReadyBatch) -> None:
        """Release whichever staging buffer (pinned tensor or reusable numpy) backs `batch`."""
        if batch.pinned_tensor is not None:
            self.release_pinned(batch.pinned_tensor)
            batch.pinned_tensor = None
        elif batch.rgb_arr is not None and batch.rgb_arr.size > 0:
            self.release_np_buf(batch.rgb_arr)
            batch.rgb_arr = np.empty((0, 0, 0, 3), dtype=np.uint8)

    def _acquire_pinned(self, b: int, bh: int, bw: int) -> torch.Tensor:
        key = (b, bh, bw)
        with self._pinned_lock:
            bucket = self._free_pinned.get(key)
            if bucket:
                return bucket.pop()
        return torch.empty((b, bh, bw, 3), dtype=torch.uint8, pin_memory=True)

    def _acquire_np_buf(self, b: int, bh: int, bw: int) -> np.ndarray:
        key = (b, bh, bw)
        with self._pinned_lock:
            bucket = self._free_np_bufs.get(key)
            if bucket:
                return bucket.pop()
        return np.empty((b, bh, bw, 3), dtype=np.uint8)

    def _put_ready(self, batch: _ReadyBatch) -> bool:
        n_items = len(batch.items)
        while not self._local_stop.is_set():
            try:
                self.ready_queue.put(batch, timeout=0.1)
                with self._ready_count_lock:
                    self._ready_pushed_rgb += n_items
                return True
            except queue.Full:
                if self._stop_event.is_set() and not self._flush_tail_on_shutdown:
                    return False
                continue
        return False

    def _push_sentinel(self) -> None:
        while True:
            try:
                self.ready_queue.put(None, timeout=0.1)
                return
            except queue.Full:
                if self._local_stop.is_set() or self._stop_event.is_set():
                    try:
                        dropped = self.ready_queue.get_nowait()
                        if dropped is not None:
                            self.on_ready_popped(len(dropped.items))
                    except queue.Empty:
                        pass
                    try:
                        self.ready_queue.put_nowait(None)
                    except queue.Full:
                        pass
                    return

    def _loop(self) -> None:
        micro_queues: dict[tuple[int, int, int], list[_MicroBucketItem]] = {}
        tok = self._tokenizer_factory() if self._tokenizer_factory is not None else None

        def _flush_key(key: tuple[int, int, int]) -> bool:
            items = micro_queues.get(key)
            if not items:
                return True
            res_tier, bh, bw = key
            b = len(items)
            self.buffered_rgb_count -= b
            micro_queues[key] = []

            pinned_t: torch.Tensor | None = None
            if self._use_pinned:
                pinned_t = self._acquire_pinned(b, bh, bw)
                rgb_arr = pinned_t.numpy()
                for i, it in enumerate(items):
                    assert it.rgb_u8 is not None
                    rgb_arr[i] = it.rgb_u8
                    it.rgb_u8 = None
            else:
                rgb_arr = self._acquire_np_buf(b, bh, bw)
                for i, it in enumerate(items):
                    assert it.rgb_u8 is not None
                    rgb_arr[i] = it.rgb_u8
                    it.rgb_u8 = None

            prompts = [it.prompt for it in items]
            l_max = items[0].max_text_len
            pretoks: dict[str, torch.Tensor] | None = None
            if tok is not None and all(prompts):
                target_bs = max(1, int(self._get_target_bs(res_tier)))
                use_max_pad = self._pad_to_max_len and b == target_bs
                pretoks = tok(
                    prompts,
                    max_length=l_max,
                    padding="max_length" if use_max_pad else True,
                    truncation=True,
                    add_special_tokens=True,
                    return_tensors="pt",
                )

            batch = _ReadyBatch(
                res_tier=res_tier,
                items=items,
                rgb_arr=rgb_arr,
                pinned_tensor=pinned_t,
                prompts=prompts,
                max_text_len=l_max,
                pretokenized=pretoks,
                bucket_hw=(bh, bw),
            )
            ok = self._put_ready(batch)
            if not ok:
                self.release_batch_buffer(batch)
            return ok

        empty_since: float | None = None

        def _starvation_flush_allowed() -> bool:
            if self._should_starvation_flush is not None:
                return bool(self._should_starvation_flush())
            return self._enable_starvation_flush

        def _maybe_starvation_flush() -> bool:
            nonlocal empty_since
            if not _starvation_flush_allowed():
                empty_since = None
                return True
            q_empty = self.ready_queue.empty()
            low_ready = (
                self._should_starvation_flush is not None
                and self.ready_queue.qsize() < 2
                and self.buffered_rgb_count >= 8
            )
            if (q_empty and self.buffered_rgb_count > 0) or low_ready:
                now_t = self._clock()
                wait_thresh = (
                    min(self._starvation_flush_sec, 0.04)
                    if (q_empty and self._should_starvation_flush is not None)
                    else self._starvation_flush_sec
                )
                if empty_since is None:
                    empty_since = now_t
                elif (now_t - empty_since) >= wait_thresh:
                    best_key = max(
                        micro_queues,
                        key=lambda k: (
                            len(micro_queues[k]) / max(1, int(self._get_target_bs(k[0]))),
                            len(micro_queues[k]),
                        ),
                    )
                    if micro_queues.get(best_key):
                        empty_since = None
                        return _flush_key(best_key)
            else:
                empty_since = None
            return True

        try:
            while not self._should_stop():
                poll_timeout = (
                    0.02 if (_starvation_flush_allowed() and self.buffered_rgb_count > 0) else 0.1
                )
                try:
                    cropped_items = self._producer.queue.get(timeout=poll_timeout)
                except queue.Empty:
                    self._producer.check_error()
                    if not _maybe_starvation_flush():
                        return
                    continue
                if cropped_items is None:
                    self._producer.check_error()
                    break

                for item in cropped_items:
                    res = item.resolution_tier
                    bh, bw = item.bucket_hw
                    bkey = (res, bh, bw)
                    micro_queues.setdefault(bkey, []).append(item)
                    self.buffered_rgb_count += 1

                    target_bs = max(1, int(self._get_target_bs(res)))
                    if len(micro_queues[bkey]) >= target_bs:
                        empty_since = None
                        if not _flush_key(bkey):
                            return

                while self.buffered_rgb_count >= self._max_buffered_rgb_items:
                    largest = max(micro_queues, key=lambda k: len(micro_queues[k]))
                    if not micro_queues[largest]:
                        break
                    empty_since = None
                    if not _flush_key(largest):
                        return

                if not _maybe_starvation_flush():
                    return

            # End of stream or graceful shutdown: flush remaining partial micro-buckets if allowed.
            if (not self._local_stop.is_set()) and (
                (not self._stop_event.is_set()) or self._flush_tail_on_shutdown
            ):
                for bkey in list(micro_queues.keys()):
                    if not _flush_key(bkey):
                        break
            else:
                micro_queues.clear()
                self.buffered_rgb_count = 0
        except BaseException as exc:
            self._set_error(exc)
        finally:
            self._push_sentinel()

    def stop_and_join(self, timeout: float = 10.0) -> None:
        """Stop the batch assembler cleanly and release any queued staging buffers."""
        self._local_stop.set()
        while True:
            try:
                item = self.ready_queue.get_nowait()
                if item is not None:
                    self.on_ready_popped(len(item.items))
                    self.release_batch_buffer(item)
            except queue.Empty:
                break
        self._thread.join(timeout=timeout)
        with self._pinned_lock:
            self._free_pinned.clear()
            self._free_np_bufs.clear()


class _PostProcessWorker:
    """Background post-processor: builds `EncodedSample`s and rolls shards off the GPU thread."""

    def __init__(
        self,
        accs: dict[int, _ShardAccumulator],
        maybe_roll_fn: Callable[[_ShardAccumulator, int], None],
        enqueue_shard_fn: Callable[[_ShardAccumulator], None],
        pool_name: str = "base",
        queue_size: int = 4,
    ) -> None:
        self._accs = accs
        self._maybe_roll = maybe_roll_fn
        self._enqueue_shard = enqueue_shard_fn
        self._queue: queue.Queue[tuple[int, list[_MicroBucketItem], list[Any]] | None] = (
            queue.Queue(maxsize=max(1, int(queue_size)))
        )
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()
        self._closed = False
        self._flush_tail_on_close = False
        self.total_enc_512 = 0
        self.total_enc_1024 = 0
        self._thread = threading.Thread(
            target=self._loop,
            name=f"post-process-{pool_name}",
            daemon=False,
        )
        self._thread.start()

    def _set_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._error is None:
                self._error = exc

    def _has_error(self) -> bool:
        with self._error_lock:
            return self._error is not None

    def check_error(self) -> None:
        """Re-raise any exception encountered during sample packaging or shard submission."""
        with self._error_lock:
            err = self._error
        if err is not None:
            raise err

    def submit(
        self,
        res_tier: int,
        items: list[_MicroBucketItem],
        encoded_list: list[Any],
    ) -> None:
        """Enqueue one encoded GPU batch for background `EncodedSample` accumulation."""
        while True:
            self.check_error()
            try:
                self._queue.put((res_tier, items, encoded_list), timeout=0.1)
                return
            except queue.Full:
                continue

    def _loop(self) -> None:
        while True:
            entry = self._queue.get()
            if entry is None:
                try:
                    if not self._has_error():
                        if self._flush_tail_on_close:
                            for acc in self._accs.values():
                                if acc.samples:
                                    self._enqueue_shard(acc)
                        else:
                            for acc in self._accs.values():
                                acc.samples.clear()
                                acc.archive_counts.clear()
                                acc.archive_offsets.clear()
                except BaseException as exc:
                    self._set_error(exc)
                finally:
                    self._queue.task_done()
                return

            res_tier, items, encoded_list = entry
            try:
                if self._has_error():
                    continue
                acc = self._accs[res_tier]
                for it, enc in zip(items, encoded_list, strict=True):
                    uid_short = _short_uid_hash(it.sample.sample_uid)
                    enc_sample = EncodedSample(
                        sample_uid=it.sample.sample_uid,
                        sample_key=f"{uid_short}_{res_tier}",
                        orig_id=it.sample.orig_id,
                        source=it.sample.source,
                        pool=it.sample.pool,
                        resolution_tier=res_tier,
                        bucket_hw=it.bucket_hw,
                        rating=it.sample.rating,
                        year=it.sample.year,
                        quality_tag=it.sample.quality_tag,
                        original_caption=it.sample.original_caption,
                        formatted_caption=it.prompt,
                        caption_len=enc.caption_len,
                        latent=enc.latent,
                        dino_pca=enc.dino_pca,
                        text_emb=enc.text_emb,
                    )
                    arch_name = getattr(it.sample, "archive_name", "")
                    arch_key = (it.sample.pool, it.sample.source, arch_name) if arch_name else None
                    self._maybe_roll(acc, enc_sample.estimated_tar_bytes())
                    acc.add(
                        enc_sample,
                        archive_key=arch_key,
                        archive_offset=int(getattr(it.sample, "archive_offset", 0)),
                        archive_next_offset=int(getattr(it.sample, "archive_next_offset", 0)),
                    )
                    if res_tier == 512:
                        self.total_enc_512 += 1
                    else:
                        self.total_enc_1024 += 1
            except BaseException as exc:
                self._set_error(exc)
            finally:
                self._queue.task_done()

    def join_and_close(self, *, flush_tail: bool) -> None:
        """Drain all pending post-process batches, optionally flush tail shards, and join."""
        if not self._closed:
            self._closed = True
            self._flush_tail_on_close = bool(flush_tail)
            self._queue.put(None)
            self._thread.join()
        self.check_error()


class _AsyncUploadWorker:
    """Background uploader pool backed by a bounded shard queue and batched state push.

    Uploads `.tar` shards and `part_*.parquet` metadata in parallel across `upload_workers`
    threads (each using its own thread-local `AuthorizedSession` in `GDriveAPIUploader`), while
    decoupling GPU shard production via `Queue(maxsize=upload_queue_size)` (defaulting to
    `upload_workers`) and serializing SQLite commits and periodic `push_remote_state` rotations
    under locks.
    """

    def __init__(
        self,
        cfg: PipelineConfig,
        state_db: PipelineStateDB,
        uploader: RcloneRcatUploader | GDriveAPIUploader,
        on_shard_uploaded: list[UploadedShardReport],
        sync_state: bool = False,
        upload_workers: int | None = None,
        upload_queue_size: int | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        compute_archive_cursors_fn: Callable[
            [list[dict[tuple[str, str, str], list[tuple[int, int]]]]],
            dict[tuple[str, str, str], int],
        ]
        | None = None,
        apply_archive_cursors_fn: Callable[
            [list[dict[tuple[str, str, str], list[tuple[int, int]]]]], None
        ]
        | None = None,
        worker_id: int | None = None,
        daily_limit_bytes_fn: Callable[[str], int] | None = None,
    ) -> None:
        self.cfg = cfg
        self.state_db = state_db
        self.uploader = uploader
        self.reports = on_shard_uploaded
        self.sync_state = sync_state
        self._worker_id = worker_id
        self._daily_limit_bytes_fn = daily_limit_bytes_fn
        self._upload_workers = max(
            1, int(cfg.runtime.upload_workers if upload_workers is None else upload_workers)
        )
        raw_queue_size = (
            cfg.runtime.upload_queue_size if upload_queue_size is None else upload_queue_size
        )
        self._upload_queue_size = (
            self._upload_workers if raw_queue_size is None else max(1, int(raw_queue_size))
        )
        self._push_every_n = max(1, int(cfg.state_sync.push_every_n_shards))
        self._push_every_sec = max(0.0, float(cfg.state_sync.push_every_sec))
        self._clock = clock_fn
        self._queue: queue.Queue[ShardUploadJob | None] = queue.Queue(
            maxsize=self._upload_queue_size
        )
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()
        self._commit_lock = threading.Lock()
        self._commit_seq = 0
        self._pushed_seq = 0
        self._last_push_t = self._clock()
        self._push_in_progress = False
        self._next_submit_seq = 0
        self._committed_seqs: set[int] = set()
        self._contiguous_committed_seq = -1
        self._pending_archives_by_seq: dict[int, list[tuple[str, str, str]]] = {}
        self._pending_offsets_by_seq: dict[
            int, dict[tuple[str, str, str], list[tuple[int, int]]]
        ] = {}
        self._compute_archive_cursors = compute_archive_cursors_fn
        self._apply_archive_cursors = apply_archive_cursors_fn
        self._in_flight_uploads = 0
        self._busy_accum_sec = 0.0
        self._busy_start_t: float | None = None
        self._upload_window: deque[tuple[float, int, int]] = deque()
        self._upload_window_origin_busy_t = 0.0
        self._upload_window_min_sec = 300.0
        self._max_shard_upload_sec = 0.0
        self._tier_bytes_per_sample: dict[int, float] = {}
        self._closed = False
        self._threads: list[threading.Thread] = []
        for idx in range(self._upload_workers):
            t_name = (
                "rclone-rcat-worker" if self._upload_workers == 1 else f"rclone-rcat-worker-{idx}"
            )
            t = threading.Thread(target=self._worker_loop, name=t_name, daemon=False)
            t.start()
            self._threads.append(t)

    def _set_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._error is None:
                self._error = exc

    def _has_error(self) -> bool:
        with self._error_lock:
            return self._error is not None

    def check_error(self) -> None:
        """Re-raise any background upload failure (e.g. DailyUploadLimitReachedError)."""
        with self._error_lock:
            err = self._error
        if err is not None:
            raise err

    @property
    def queue_size(self) -> int:
        """Return approximate number of packed/ready shards waiting in the upload queue."""
        return self._queue.qsize()

    @property
    def queue_maxsize(self) -> int:
        """Return configured maximum capacity of the ready-shard upload queue."""
        return self._queue.maxsize

    @property
    def in_flight_uploads(self) -> int:
        """Return number of shard uploads currently executing across worker threads."""
        with self._commit_lock:
            return self._in_flight_uploads

    @property
    def upload_workers(self) -> int:
        """Return configured number of concurrent upload worker threads."""
        return self._upload_workers

    def _busy_now_unlocked(self, now: float) -> float:
        """Return cumulative seconds with at least one active shard upload in flight."""
        extra = max(0.0, now - self._busy_start_t) if self._busy_start_t is not None else 0.0
        return self._busy_accum_sec + extra

    def _evict_upload_window_unlocked(self, busy_now: float) -> None:
        win_sec = max(self._upload_window_min_sec, 2.5 * self._max_shard_upload_sec)
        min_keep = max(4, self._upload_workers)
        cutoff = busy_now - win_sec
        while len(self._upload_window) > min_keep and self._upload_window[0][0] < cutoff:
            old_t, _, _ = self._upload_window.popleft()
            if old_t > self._upload_window_origin_busy_t:
                self._upload_window_origin_busy_t = old_t

    @property
    def upload_rate_samples_per_sec(self) -> float | None:
        """Return sustained upload throughput (samples/sec) over active upload intervals."""
        with self._commit_lock:
            if not self._upload_window:
                return None
            busy_now = self._busy_now_unlocked(self._clock())
            self._evict_upload_window_unlocked(busy_now)
            span = max(1.0, busy_now - self._upload_window_origin_busy_t)
            if len(self._tier_bytes_per_sample) > 1:
                total_bytes = sum(b for _, _, b in self._upload_window)
                avg_bps_per_item = sum(self._tier_bytes_per_sample.values()) / len(
                    self._tier_bytes_per_sample
                )
                if total_bytes > 0 and avg_bps_per_item > 0.0:
                    return (total_bytes / span) / avg_bps_per_item
            total_samples = sum(n for _, n, _ in self._upload_window)
            return total_samples / span

    def has_unpushed_commits(self) -> bool:
        """Return True if local `state.db` has committed shards not yet pushed remotely."""
        with self._commit_lock:
            return self._commit_seq > self._pushed_seq

    def unpushed_shard_count(self) -> int:
        """Return count of shards committed locally since the last remote `state.db` push."""
        with self._commit_lock:
            return max(0, self._commit_seq - self._pushed_seq)

    def _push_remote_state(self) -> bool:
        if self._worker_id is not None:
            return bool(self.uploader.push_remote_state(self.state_db, worker_id=self._worker_id))
        return bool(self.uploader.push_remote_state(self.state_db))

    def flush_remote_state(self, force: bool = False) -> bool:
        """Push final atomic `state.db` backup if unpushed commits exist or `force=True`."""
        if not self.sync_state:
            return False
        with self._commit_lock:
            if not force and self._commit_seq <= self._pushed_seq:
                return False
            target_seq = self._commit_seq
        pushed = self._push_remote_state()
        if pushed:
            with self._commit_lock:
                self._pushed_seq = max(self._pushed_seq, target_seq)
                self._last_push_t = self._clock()
        return pushed

    def submit(self, job: ShardUploadJob) -> None:
        """Enqueue a packed shard (blocks when queue is full -> bounded RAM backpressure)."""
        self.check_error()
        if job.seq < 0:
            job.seq = self._next_submit_seq
            self._next_submit_seq += 1
        while True:
            self.check_error()
            try:
                self._queue.put(job, timeout=0.25)
                return
            except queue.Full:
                continue

    def _worker_loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                self._queue.task_done()
                return
            try:
                if self._has_error():
                    continue
                if job.packed is None:
                    if not job.raw_samples:
                        continue
                    packed = pack_samples_to_bytesio(
                        samples=job.raw_samples,
                        shard_name=job.shard_name,
                        pool=job.pool,
                        resolution_tier=job.resolution_tier,
                        shuffle_seed=job.shuffle_seed,
                    )
                    job.raw_samples = None
                    job.packed = packed
                    job.metadata_parquet_bytes = build_metadata_parquet_bytes(packed.metadata_rows)

                t_shard_up_0 = self._clock()
                with self._commit_lock:
                    if self._in_flight_uploads == 0:
                        self._busy_start_t = t_shard_up_0
                    self._in_flight_uploads += 1
                try:
                    if isinstance(self.uploader, (GDriveAPIUploader, RcloneRcatUploader)):
                        eff_daily_limit = (
                            self._daily_limit_bytes_fn(datetime.now(UTC).strftime("%Y-%m-%d"))
                            if self._daily_limit_bytes_fn is not None
                            else None
                        )
                        remote_tar, remote_meta = self.uploader.upload_shard_and_metadata(
                            shard_name=job.packed.shard_name,
                            resolution_tier=job.packed.resolution_tier,
                            tar_buffer=job.packed.tar_buffer,
                            metadata_part_name=job.metadata_part_name,
                            metadata_parquet_bytes=job.metadata_parquet_bytes,
                            state_db=self.state_db,
                            tar_md5=job.packed.md5 or None,
                            tar_sha256=job.packed.sha256 or None,
                            daily_limit_bytes=eff_daily_limit,
                        )
                    else:
                        remote_tar, remote_meta = self.uploader.upload_shard_and_metadata(
                            shard_name=job.packed.shard_name,
                            resolution_tier=job.packed.resolution_tier,
                            tar_buffer=job.packed.tar_buffer,
                            metadata_part_name=job.metadata_part_name,
                            metadata_parquet_bytes=job.metadata_parquet_bytes,
                            state_db=self.state_db,
                        )
                finally:
                    with self._commit_lock:
                        now_up = self._clock()
                        shard_dur = max(0.0, now_up - t_shard_up_0)
                        if shard_dur > self._max_shard_upload_sec:
                            self._max_shard_upload_sec = shard_dur
                        self._in_flight_uploads = max(0, self._in_flight_uploads - 1)
                        if self._in_flight_uploads == 0 and self._busy_start_t is not None:
                            self._busy_accum_sec += max(0.0, now_up - self._busy_start_t)
                            self._busy_start_t = None

                # Optional tiny local copy of partitioned metadata parquet
                if self.cfg.rclone.save_local_metadata_parts:
                    self.cfg.local_metadata_dir.mkdir(parents=True, exist_ok=True)
                    (self.cfg.local_metadata_dir / job.metadata_part_name).write_bytes(
                        job.metadata_parquet_bytes
                    )

                # Atomic SQLite commit + periodic state push scheduling protected by _commit_lock.
                # Only mark `completed_archives` as finished once all earlier-submitted shards
                # (`seq <= contiguous_committed_seq`) have also committed, preventing data loss
                # if an earlier sibling worker fails under `upload_workers > 1`.
                # Compute read-only before commit so failed commits never mutate tracking state.
                push_target_seq: int | None = None
                with self._commit_lock:
                    ready_archives: list[tuple[str, str, str]] = []
                    ready_offsets: list[dict[tuple[str, str, str], list[tuple[int, int]]]] = []
                    next_contiguous = self._contiguous_committed_seq
                    seqs_to_pop: list[int] = []
                    if job.seq >= 0:
                        probe_seq = next_contiguous + 1
                        while probe_seq == job.seq or probe_seq in self._committed_seqs:
                            next_contiguous = probe_seq
                            if probe_seq == job.seq:
                                if job.completed_archives:
                                    ready_archives.extend(job.completed_archives)
                                if job.archive_offsets:
                                    ready_offsets.append(job.archive_offsets)
                            else:
                                if probe_seq in self._pending_archives_by_seq:
                                    ready_archives.extend(self._pending_archives_by_seq[probe_seq])
                                if probe_seq in self._pending_offsets_by_seq:
                                    ready_offsets.append(self._pending_offsets_by_seq[probe_seq])
                                seqs_to_pop.append(probe_seq)
                            probe_seq += 1
                    else:
                        ready_archives = list(job.completed_archives)
                        if job.archive_offsets:
                            ready_offsets.append(job.archive_offsets)

                    safe_cursors: dict[tuple[str, str, str], int] = (
                        self._compute_archive_cursors(ready_offsets)
                        if (self._compute_archive_cursors is not None and ready_offsets)
                        else {}
                    )

                    commit_kwargs: dict[str, Any] = {}
                    if not job.require_512:
                        commit_kwargs["require_512"] = False
                    if safe_cursors:
                        commit_kwargs["archive_cursors"] = safe_cursors
                    self.state_db.commit_uploaded_shard(
                        shard_name=job.packed.shard_name,
                        pool=job.packed.pool,
                        resolution_tier=job.packed.resolution_tier,
                        remote_path=remote_tar,
                        metadata_remote_path=remote_meta,
                        num_samples=job.packed.num_samples,
                        size_bytes=job.packed.size_bytes,
                        metadata_size_bytes=len(job.metadata_parquet_bytes),
                        sha256=job.packed.sha256,
                        sample_records=job.packed.sample_records,
                        completed_archives=ready_archives,
                        **commit_kwargs,
                    )

                    if self._apply_archive_cursors is not None and ready_offsets:
                        self._apply_archive_cursors(ready_offsets)

                    if job.seq >= 0:
                        self._committed_seqs.add(job.seq)
                        if job.completed_archives and job.seq > next_contiguous:
                            self._pending_archives_by_seq[job.seq] = list(job.completed_archives)
                        if job.archive_offsets and job.seq > next_contiguous:
                            self._pending_offsets_by_seq[job.seq] = job.archive_offsets
                        for popped_seq in seqs_to_pop:
                            self._pending_archives_by_seq.pop(popped_seq, None)
                            self._pending_offsets_by_seq.pop(popped_seq, None)
                        self._contiguous_committed_seq = next_contiguous

                    self.reports.append(
                        UploadedShardReport(
                            shard_name=job.packed.shard_name,
                            pool=job.packed.pool,
                            resolution_tier=job.packed.resolution_tier,
                            num_samples=job.packed.num_samples,
                            size_bytes=job.packed.size_bytes,
                            remote_path=remote_tar,
                            metadata_remote_path=remote_meta,
                        )
                    )
                    self._commit_seq += 1
                    busy_commit_t = self._busy_now_unlocked(self._clock())
                    n_s = int(job.packed.num_samples)
                    sz_b = int(job.packed.size_bytes)
                    if n_s > 0 and sz_b > 0:
                        tier_k = int(job.packed.resolution_tier)
                        inst_bps = sz_b / n_s
                        prev_bps = self._tier_bytes_per_sample.get(tier_k)
                        self._tier_bytes_per_sample[tier_k] = (
                            inst_bps if prev_bps is None else (0.75 * prev_bps + 0.25 * inst_bps)
                        )
                    self._upload_window.append((busy_commit_t, n_s, sz_b))
                    self._evict_upload_window_unlocked(busy_commit_t)
                    if self.sync_state and not self._push_in_progress:
                        unpushed = self._commit_seq - self._pushed_seq
                        elapsed_since_push = self._clock() - self._last_push_t
                        due_by_count = unpushed >= self._push_every_n
                        due_by_time = (
                            self._push_every_sec > 0.0
                            and elapsed_since_push >= self._push_every_sec
                        )
                        if due_by_count or due_by_time:
                            self._push_in_progress = True
                            push_target_seq = self._commit_seq

                # Remote state.db backup runs outside _commit_lock (serialized by
                # _push_in_progress and uploader._state_push_lock) so sibling workers
                # aren't blocked from committing locally while snapshot uploads.
                if push_target_seq is not None:
                    try:
                        pushed = self._push_remote_state()
                        if pushed:
                            with self._commit_lock:
                                self._pushed_seq = max(self._pushed_seq, push_target_seq)
                                self._last_push_t = self._clock()
                    finally:
                        with self._commit_lock:
                            self._push_in_progress = False

                logger.info(
                    "Confirmed upload & committed %s (%d samples, %.2f MB) -> %s",
                    job.packed.shard_name,
                    job.packed.num_samples,
                    job.packed.size_bytes / (1024**2),
                    remote_tar,
                )
            except BaseException as exc:
                self._set_error(exc)
            finally:
                try:
                    # Immediately free BytesIO and raw sample buffers
                    job.raw_samples = None
                    if job.packed is not None:
                        try:
                            job.packed.tar_buffer.close()
                        except BufferError as buf_exc:
                            logger.warning(
                                "Could not close tar_buffer for %s (%s); GC will release it.",
                                job.packed.shard_name,
                                buf_exc,
                            )
                finally:
                    self._queue.task_done()

    def join_and_close(self) -> None:
        """Wait for all active upload worker threads to finish cleanly, then check errors."""
        if not self._closed:
            self._closed = True
            for _ in self._threads:
                while any(t.is_alive() for t in self._threads):
                    try:
                        self._queue.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        continue
            for t in self._threads:
                t.join()
        self.check_error()


def _slice_ready_batch(ready: _ReadyBatch, start: int, end: int) -> _ReadyBatch:
    """Return a zero-copy slice `[start:end]` of a `_ReadyBatch` (or `ready` itself if full)."""
    n_full = len(ready.items)
    if start == 0 and end == n_full:
        return ready
    sub_pinned = ready.pinned_tensor[start:end] if ready.pinned_tensor is not None else None
    sub_pretok: dict[str, torch.Tensor] | None = None
    if ready.pretokenized is not None:
        sliced = {
            k: v[start:end]
            for k, v in ready.pretokenized.items()
            if isinstance(v, torch.Tensor) and int(v.shape[0]) == n_full
        }
        if sliced:
            mask_t = sliced.get("attention_mask")
            if mask_t is not None and mask_t.ndim == 2 and int(mask_t.shape[1]) > 1:
                nz = mask_t.bool().any(dim=0).nonzero(as_tuple=False)
                trim_l = int(nz[-1].item()) + 1 if int(nz.numel()) > 0 else 1
                if 0 < trim_l < int(mask_t.shape[1]):
                    sliced = {k: (v[:, :trim_l] if v.ndim == 2 else v) for k, v in sliced.items()}
            sub_pretok = sliced
    return _ReadyBatch(
        res_tier=ready.res_tier,
        items=ready.items[start:end],
        rgb_arr=ready.rgb_arr[start:end],
        pinned_tensor=sub_pinned,
        prompts=ready.prompts[start:end],
        max_text_len=ready.max_text_len,
        pretokenized=sub_pretok,
        bucket_hw=ready.bucket_hw,
    )


class _SmoothGPUPacer:
    """Adaptive GPU load smoother for network-bottlenecked (downlink or uplink) streaming.

    Tracks smoothed downlink arrival rate (EWMA), input buffer cushion, and uploader queue
    throughput. When the network cannot saturate the GPU, slices ready batches into evenly
    spaced micro-batches at a steady cadence (default ~4 Hz, faster than GPU die thermal time
    constants) with a slew-rate-limited ramp so SM utilization, power draw, and core temperature
    stay smooth instead of oscillating sharply between 0% and 100%.

    When input buffers and upload headroom are healthy, pacing disengages completely so the GPU
    runs full compiled batches with zero added latency.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        target_period_sec: float = 0.25,
        min_sub_batch_size: int = 1,
        max_buffered_items: int = 192,
        prefetch_queue_maxsize: int = 192,
        upload_queue_maxsize: int = 6,
        upload_workers: int = 1,
        n_tiers: int = 1,
        max_sleep_sec: float = 2.0,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.enabled = bool(enabled)
        self._target_period_sec = max(0.05, float(target_period_sec))
        self._min_sub_batch_size = max(1, int(min_sub_batch_size))
        self._max_buffered_items = max(1, int(max_buffered_items))
        self._prefetch_queue_maxsize = max(1, int(prefetch_queue_maxsize))
        self._upload_queue_maxsize = max(1, int(upload_queue_maxsize))
        self._upload_workers = max(1, int(upload_workers))
        self._n_tiers = max(1, int(n_tiers))
        self._max_sleep_sec = max(0.1, float(max_sleep_sec))
        self._clock = clock_fn
        self._sleep = sleep_fn

        self._first_item_t: float | None = None
        self._last_sample_t: float | None = None
        self._last_ingested_items = 0
        self._in_rate_ewma: float | None = None
        self._gpu_rate_by_tier: dict[int, float] = {}
        self._target_rate: float | None = None
        self._last_rate_update_t: float | None = None
        self._next_deadline: float | None = None
        self._active = False
        self._upload_pressured = False
        self._high_fill_since: float | None = None
        self._low_rate_since: float | None = None
        self._starved_events = 0
        self._chunks_done = 0
        self._sub_bs_by_tier: dict[int, int] = {}
        self._last_sub_bs_change_t: dict[int, float] = {}
        self._duty_ewma_by_tier: dict[int, float] = {}
        self._duty_floor_bs_by_tier: dict[int, int] = {}
        self._duty_floor_t_by_tier: dict[int, float] = {}

    @property
    def is_active(self) -> bool:
        """Return True when smooth network-starvation pacing is currently engaged."""
        return self.enabled and self._active

    @property
    def target_rate(self) -> float | None:
        """Return current smoothed target dispatch rate (items/sec) when pacing is active."""
        return self._target_rate if self.is_active else None

    def _effective_gpu_rate(self, res_tier: int | None = None) -> float | None:
        """Return aggregate GPU throughput estimate (items/sec) across active tiers."""
        if not self._gpu_rate_by_tier:
            return None
        if self._n_tiers > 1 and len(self._gpu_rate_by_tier) >= 2:
            # Dual-res processes 1 item of each tier per image; harmonic mean gives true item/s.
            inv_sum = sum(1.0 / max(1e-3, r) for r in self._gpu_rate_by_tier.values())
            return len(self._gpu_rate_by_tier) / inv_sum
        if res_tier is not None and res_tier in self._gpu_rate_by_tier:
            return self._gpu_rate_by_tier[res_tier]
        return next(iter(self._gpu_rate_by_tier.values()))

    def format_status(self, res_tier: int = 512) -> str:
        """Return compact telemetry tag for periodic pipeline progress logs."""
        if not self.is_active or self._target_rate is None:
            return "off"
        sub_bs = self._sub_bs_by_tier.get(res_tier)
        if sub_bs is not None:
            return f"{self._target_rate:.1f}/s(bs={sub_bs})"
        return f"{self._target_rate:.1f}/s"

    def _disengage(self) -> None:
        self._active = False
        self._next_deadline = None
        self._high_fill_since = None
        self._low_rate_since = None
        self._starved_events = 0
        self._sub_bs_by_tier.clear()
        self._last_sub_bs_change_t.clear()
        self._duty_ewma_by_tier.clear()
        self._duty_floor_bs_by_tier.clear()
        self._duty_floor_t_by_tier.clear()

    def on_queue_empty(self, **observe_kwargs: Any) -> None:
        """Record a `ready_queue` starvation wait (after streaming starts) and refresh state."""
        if not self.enabled:
            return
        if int(observe_kwargs.get("ingested_items", 0)) > 0:
            self._starved_events += 1
        self.observe(**observe_kwargs)

    def observe(
        self,
        *,
        ingested_items: int,
        producer_q_items: int,
        assembler_buf_items: int,
        ready_q_items: int,
        ready_q_batches: int,
        ready_q_maxsize: int,
        producer_eof: bool,
        upload_q_size: int,
        upload_rate_sps: float | None,
        target_bs: int,
        remaining_in_batch: int = 0,
        res_tier: int = 512,
        upload_in_flight: int = 0,
    ) -> None:
        """Update rate estimators, cushion feedback, and pacing engage/disengage state."""
        if not self.enabled:
            return
        now = self._clock()
        t_bs = max(1, int(target_bs))
        ing_now = int(ingested_items)
        if ing_now > 0 and self._first_item_t is None:
            self._first_item_t = now

        b_avail = max(
            0,
            int(producer_q_items)
            + int(assembler_buf_items)
            + int(ready_q_items)
            + int(remaining_in_batch),
        )
        b_cap = max(t_bs * 2, self._max_buffered_items)
        b_mid = max(float(t_bs) * 1.5, 0.50 * b_cap)
        b_high = max(float(t_bs) * 2.0, 0.85 * b_cap)
        b_disengage = max(b_high, float(b_cap))

        producer_backpressured = int(producer_q_items) >= max(
            t_bs, int(0.50 * self._prefetch_queue_maxsize * self._n_tiers)
        )

        # 1. Update downlink arrival rate EWMA (tau=25s absorbs multi-second tar/HTTP jitter).
        if self._last_sample_t is None or (self._in_rate_ewma is None and ing_now == 0):
            # Ignore pre-first-sample HTTP handshake latency before streaming begins.
            self._last_sample_t = now
            self._last_ingested_items = ing_now
        elif not producer_eof:
            dt = now - self._last_sample_t
            if dt >= 0.25:
                delta = max(0, ing_now - self._last_ingested_items)
                inst_in = delta / dt
                updated = False
                if producer_backpressured:
                    if self._in_rate_ewma is not None and inst_in > self._in_rate_ewma:
                        alpha = 1.0 - math.exp(-dt / 25.0)
                        self._in_rate_ewma = (1.0 - alpha) * self._in_rate_ewma + alpha * inst_in
                    updated = True
                elif self._in_rate_ewma is None:
                    if delta > 0:
                        self._in_rate_ewma = inst_in
                        updated = True
                else:
                    alpha = 1.0 - math.exp(-dt / 25.0)
                    self._in_rate_ewma = (1.0 - alpha) * self._in_rate_ewma + alpha * inst_in
                    updated = True
                if updated:
                    self._last_sample_t = now
                    self._last_ingested_items = ing_now

        gpu_rate = self._effective_gpu_rate(res_tier)

        # 2. Upload queue backpressure controller (prevents slamming into upload_q hard-block).
        u_max = max(1, self._upload_queue_maxsize)
        u_size = max(0, int(upload_q_size))
        u_inflight = max(0, int(upload_in_flight))
        u_engage = max(1, (u_max + 1) // 2)
        u_release = max(0, u_max // 3)
        if u_size >= u_engage:
            self._upload_pressured = True
        elif u_size <= u_release and (
            u_max > 1
            or u_inflight == 0
            or upload_rate_sps is None
            or gpu_rate is None
            or upload_rate_sps >= 0.85 * gpu_rate
        ):
            self._upload_pressured = False

        r_up_target: float | None = None
        if self._upload_pressured:
            if u_max == 1:
                eff_cap = float(u_max + self._upload_workers)
                u_fill = min(1.0, (u_size + u_inflight) / eff_cap)
            else:
                u_fill = min(1.0, u_size / u_max)
            if upload_rate_sps is not None and upload_rate_sps > 0.0:
                u_gain = max(0.25, min(1.50, (1.0 - u_fill) / 0.50))
                r_up_target = max(0.5, float(upload_rate_sps) * u_gain)
            else:
                fallback_base = (
                    gpu_rate if gpu_rate is not None else (t_bs / self._target_period_sec)
                )
                brake_ratio = max(0.20, min(0.55, 0.70 - 0.50 * u_fill))
                r_up_target = max(0.5, brake_ratio * fallback_base)

        # 3. Engage / disengage hysteresis so fast networks pay zero cold-start or steady latency.
        ready_healthy = int(ready_q_batches) >= max(2, int(ready_q_maxsize) // 2)
        downlink_healthy = producer_backpressured or (b_avail >= b_disengage and ready_healthy)

        if not self._active:
            should_engage = False
            if self._upload_pressured and r_up_target is not None:
                should_engage = True
            elif not producer_eof and not downlink_healthy:
                if self._chunks_done >= 1 and self._starved_events >= 1 and b_avail < b_high:
                    # GPU actively ran out of queued batches mid-stream.
                    should_engage = True
                elif (
                    self._in_rate_ewma is not None
                    and gpu_rate is not None
                    and self._in_rate_ewma < 0.78 * gpu_rate
                    and b_avail < b_high
                ):
                    if self._low_rate_since is None:
                        self._low_rate_since = now
                    elif (now - self._low_rate_since) >= 1.0:
                        should_engage = True
                else:
                    self._low_rate_since = None

                if (
                    not should_engage
                    and self._chunks_done == 0
                    and self._first_item_t is not None
                    and (now - self._first_item_t) >= 1.5
                    and int(ready_q_batches) == 0
                    and b_avail < min(b_high, float(max(t_bs * 4, 32)))
                ):
                    # Slow initial network trickle unable to fill even one bucket within 1.5s.
                    should_engage = True

            if should_engage:
                self._active = True
                self._high_fill_since = None
                self._low_rate_since = None
                self._last_rate_update_t = now
        else:
            if r_up_target is None:
                if producer_eof:
                    self._disengage()
                    return
                if downlink_healthy:
                    if self._high_fill_since is None:
                        self._high_fill_since = now
                    elif (now - self._high_fill_since) >= 2.0 and (
                        gpu_rate is None
                        or self._target_rate is None
                        or self._target_rate >= 0.85 * gpu_rate
                    ):
                        self._disengage()
                        return
                else:
                    self._high_fill_since = None
            else:
                self._high_fill_since = None

        if not self._active:
            return

        # 4. Combine downlink proportional-cushion target and uplink target, then slew-smooth.
        r_down: float | None = None
        if not downlink_healthy and not producer_eof:
            if self._in_rate_ewma is not None:
                level_gain = max(0.15, min(1.35, b_avail / b_mid))
                r_down = max(0.5, self._in_rate_ewma * level_gain)
            elif gpu_rate is not None:
                r_down = max(0.5, 0.50 * gpu_rate)

        limits = [r for r in (r_down, r_up_target) if r is not None]
        if limits:
            raw_target = min(limits)
        else:
            raw_target = (
                gpu_rate * 1.15 if gpu_rate is not None else (t_bs / self._target_period_sec)
            )

        if self._target_rate is None:
            self._target_rate = raw_target
        else:
            dt_r = max(0.0, now - (self._last_rate_update_t or now))
            if dt_r > 0.0:
                beta = 1.0 - math.exp(-dt_r / 8.0)
                self._target_rate = (1.0 - beta) * self._target_rate + beta * raw_target
        self._last_rate_update_t = now

    def choose_sub_batch_size(self, res_tier: int, remaining: int, target_bs: int) -> int:
        """Select micro-batch size for high-frequency intra-layer GPU pacing."""
        rem = max(1, int(remaining))
        t_bs = max(1, int(target_bs))
        if not self.is_active or self._target_rate is None or rem <= 1 or t_bs <= 1:
            return rem

        # While actively pacing in eager mode, cap micro-batches at target_bs // 2 (when >= 4)
        # so eager activations never collide with resident compiled CUDA Graph pools on 8 GB GPUs.
        max_paced_bs = max(1, t_bs // 2) if t_bs >= 4 else t_bs
        min_bs = min(max_paced_bs, self._min_sub_batch_size)
        cands: list[int] = []
        v = 1
        while v < max_paced_bs:
            if v >= min_bs:
                cands.append(v)
            v *= 2
        if not cands or cands[-1] != max_paced_bs:
            cands.append(max_paced_bs)

        tier_rate = self._target_rate / self._n_tiers
        ideal = max(float(cands[0]), tier_rate * self._target_period_sec)
        desired = cands[0]
        for idx, cand in enumerate(cands):
            if idx + 1 >= len(cands):
                desired = cand
                break
            midpoint = math.sqrt(float(cand) * float(cands[idx + 1]))
            if ideal <= midpoint:
                desired = cand
                break

        now = self._clock()
        prev_bs = self._sub_bs_by_tier.get(res_tier)
        duty = self._duty_ewma_by_tier.get(res_tier)
        duty_floor = self._duty_floor_bs_by_tier.get(res_tier)
        promoted = False

        if prev_bs is not None and duty is not None and duty >= 0.80 and prev_bs in cands:
            prev_idx = cands.index(prev_bs)
            if prev_idx + 1 < len(cands):
                new_floor = cands[prev_idx + 1]
                if duty_floor is None or new_floor > duty_floor:
                    duty_floor = new_floor
                    self._duty_floor_bs_by_tier[res_tier] = duty_floor
                    self._duty_floor_t_by_tier[res_tier] = now
                    self._duty_ewma_by_tier.pop(res_tier, None)
                    promoted = True
        elif (
            duty_floor is not None
            and duty_floor in cands
            and desired < duty_floor
            and ((duty is not None and duty < 0.45) or ideal <= 0.45 * float(duty_floor))
        ):
            floor_t = self._duty_floor_t_by_tier.get(res_tier, 0.0)
            if (now - floor_t) >= 5.0:
                f_idx = cands.index(duty_floor)
                if f_idx > 0:
                    duty_floor = cands[f_idx - 1]
                    self._duty_floor_bs_by_tier[res_tier] = duty_floor
                    self._duty_floor_t_by_tier[res_tier] = now
                    self._duty_ewma_by_tier.pop(res_tier, None)
                else:
                    self._duty_floor_bs_by_tier.pop(res_tier, None)
                    self._duty_ewma_by_tier.pop(res_tier, None)
                    duty_floor = None

        if duty_floor is not None and desired < duty_floor:
            desired = duty_floor

        if prev_bs is not None and prev_bs in cands and desired != prev_bs and not promoted:
            last_chg = self._last_sub_bs_change_t.get(res_tier, 0.0)
            if (now - last_chg) < 1.5:
                desired = prev_bs
            else:
                self._last_sub_bs_change_t[res_tier] = now
        elif desired != prev_bs:
            self._last_sub_bs_change_t[res_tier] = now

        self._sub_bs_by_tier[res_tier] = desired
        return min(rem, desired)

    def chunk_budget_sec(self, chunk_n: int) -> float:
        """Return target wall-clock budget (seconds) for one paced micro-batch."""
        if not self.is_active or self._target_rate is None or self._target_rate <= 0.0:
            return 0.0
        return min(self._max_sleep_sec, max(1, int(chunk_n)) / self._target_rate)

    def make_stage_pacer(
        self,
        *,
        chunk_n: int,
        encode_dino: bool,
        stop_event: threading.Event,
        cuda_sync_fn: Callable[[], None] | None = None,
    ) -> tuple[Callable[[float], None] | None, Callable[[], float]]:
        """Build a ~100 Hz intra-forward stage pause callback spreading sleep across GPU layers."""
        budget_sec = self.chunk_budget_sec(chunk_n)
        if budget_sec <= 0.0:
            return None, (lambda: 0.0)
        total_w = 20.1 + (2.0 if encode_dino else 0.0) + 6.0
        now_0 = self._clock()
        anchor_t = (
            self._next_deadline
            if (self._next_deadline is not None and self._next_deadline >= (now_0 - 0.05))
            else now_0
        )
        cum_w = [0.0]
        slept_total = [0.0]

        def _pause(weight: float) -> None:
            cum_w[0] += float(weight)
            if cuda_sync_fn is not None:
                cuda_sync_fn()
            if stop_event.is_set():
                return
            stage_target = anchor_t + budget_sec * min(1.0, cum_w[0] / total_w)
            while not stop_event.is_set():
                rem = stage_target - self._clock()
                if rem <= 0.0005:
                    break
                t_sl0 = self._clock()
                self._sleep(min(0.02, rem, self._max_sleep_sec))
                slept_total[0] += max(0.0, self._clock() - t_sl0)

        return _pause, (lambda: slept_total[0])

    def wait_for_slot(
        self,
        stop_event: threading.Event,
        check_errors: Callable[[], None] | None = None,
    ) -> None:
        """Sleep in short interruptible slices until the next evenly spaced GPU dispatch slot."""
        if not self.is_active or self._next_deadline is None:
            return
        while not stop_event.is_set():
            rem = self._next_deadline - self._clock()
            if rem <= 0.001:
                return
            if check_errors is not None:
                check_errors()
            self._sleep(min(0.02, rem, self._max_sleep_sec))

    def record_chunk_done(
        self,
        res_tier: int,
        chunk_n: int,
        t_start: float,
        t_end: float,
        target_bs: int,
        *,
        schedule_deadline: bool = True,
        compute_sec: float | None = None,
    ) -> None:
        """Record GPU chunk execution time and schedule the next drift-free dispatch deadline."""
        n = max(1, int(chunk_n))
        t_wall = max(1e-4, float(t_end) - float(t_start))
        t_exec = max(1e-4, float(compute_sec)) if compute_sec is not None else t_wall
        self._chunks_done += 1

        # Ignore multi-second TorchInductor compile/graph-capture spikes in throughput/duty stats.
        is_compile_outlier = t_exec > 3.0 and n <= int(target_bs)
        if not is_compile_outlier:
            inst_gpu_rate = n / t_exec
            prev_r = self._gpu_rate_by_tier.get(res_tier)
            if n >= int(target_bs) or prev_r is None:
                self._gpu_rate_by_tier[res_tier] = (
                    inst_gpu_rate if prev_r is None else (0.80 * prev_r + 0.20 * inst_gpu_rate)
                )
            elif inst_gpu_rate > prev_r:
                self._gpu_rate_by_tier[res_tier] = 0.80 * prev_r + 0.20 * inst_gpu_rate

        if (
            schedule_deadline
            and self.is_active
            and self._target_rate is not None
            and self._target_rate > 0.0
        ):
            interval = min(self._max_sleep_sec + t_exec, n / self._target_rate)
            if not is_compile_outlier:
                inst_duty = min(1.25, t_exec / max(1e-4, interval))
                prev_duty = self._duty_ewma_by_tier.get(res_tier)
                self._duty_ewma_by_tier[res_tier] = (
                    inst_duty if prev_duty is None else (0.70 * prev_duty + 0.30 * inst_duty)
                )
            if self._next_deadline is None or self._next_deadline < (t_start - 0.05):
                base_t = t_start
            else:
                base_t = min(t_end, self._next_deadline)
            self._next_deadline = max(t_end, base_t + interval)
        elif not self.is_active:
            self._next_deadline = None


def run_streaming_pipeline(
    cfg: PipelineConfig,
    pool: str = "base",
    max_samples: int | None = None,
    synthetic_samples: int | None = None,
    device: str = "auto",
    dry_run: bool = False,
    local_only: bool = False,
    flush_tail_on_shutdown: bool | None = None,
    sync_state: bool | None = None,
    encoder_override: Any | None = None,
    uploader_override: RcloneRcatUploader | GDriveAPIUploader | None = None,
    stream_override: Any | None = None,
    worker_id: int = 0,
    num_workers: int = 1,
) -> PipelineRunSummary:
    """Run Zero-Disk streaming FP8 pipeline with prefetch thread, dual RAM-buffer & `rclone rcat`.

    Guarantees:
      - Zero raw images, remote `.tar` archives, or packed FP8 shards written to local disk.
      - Optional remote state restore (`pull_remote_state`) before opening `state.db` / `dino_pca`.
      - Fails fast if frozen `dino_pca.pt` is missing.
      - All 3 encoders stay resident simultaneously on GPU (`UnifiedFP8Encoder`).
      - Background HTTP + PIL prefetch producer (`Queue(maxsize=prefetch_queue_size)`) feeds GPU.
      - Golden pool dual-encodes every image in RAM into BOTH `acc_512` and `acc_1024`.
      - Strict `Queue(maxsize=1)` backpressure bounds upload RAM to 1 uploading + 1 building shard.
      - Atomic `state.db` commit + optional `push_remote_state` run ONLY AFTER confirmed upload.
      - Graceful `SIGINT`/`SIGTERM` waits for active `rclone rcat` and drops un-uploaded tails.
    """
    t0 = time.monotonic()
    if int(num_workers) < 1 or not (0 <= int(worker_id) < int(num_workers)):
        raise ValueError(
            f"Invalid worker_id/num_workers: worker_id={worker_id}, num_workers={num_workers} "
            "(require num_workers >= 1 and 0 <= worker_id < num_workers)."
        )
    worker_id = int(worker_id)
    num_workers = int(num_workers)
    active_worker_id: int | None = worker_id if num_workers > 1 else None
    local_state_db_path = (
        cfg.state_db_path
        if active_worker_id is None
        else cfg.env.state_dir / f"state_w{active_worker_id:02d}.db"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg.env.state_dir.mkdir(parents=True, exist_ok=True)
    sync_enabled = cfg.state_sync.enabled if sync_state is None else bool(sync_state)
    force_pull = sync_state is True

    backend_name = resolve_backend_name(
        requested_device=device,
        accelerator=cfg.runtime.accelerator,
    )
    if backend_name == "cuda":
        _, torch_device = resolve_accelerator(
            requested_device=device,
            accelerator=cfg.runtime.accelerator,
        )
        effective_device = str(torch_device)
    else:
        effective_device = backend_name
    uploader = uploader_override or create_uploader(cfg, dry_run=dry_run, local_only=local_only)
    compile_cache_name = (
        build_compile_cache_filename(cfg, device=effective_device)
        if encoder_override is None
        else None
    )
    compile_cache_path = (
        cfg.env.state_dir / compile_cache_name if compile_cache_name is not None else None
    )
    pulled_compile_cache = False
    encoder: Any | None = None
    owns_encoder = False
    pushed_compile_cache_size = 0
    cache_push_lock = threading.Lock()
    cache_push_threads: list[threading.Thread] = []
    stop_event = threading.Event()
    active_pool_stop: list[threading.Event] = []
    prev_sigint: Any = None
    prev_sigterm: Any = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    prev_switch_interval = sys.getswitchinterval()
    switch_interval_changed = False
    uploaded_reports: list[UploadedShardReport] = []
    total_enc_512 = 0
    total_enc_1024 = 0
    peak_vram = 0.0

    def _maybe_push_compile_cache(async_push: bool = True) -> None:
        nonlocal pushed_compile_cache_size
        if (
            not sync_enabled
            or compile_cache_path is None
            or compile_cache_name is None
            or not compile_cache_path.is_file()
            or not hasattr(uploader, "push_state_artifact")
        ):
            return
        if not async_push:
            for t in list(cache_push_threads):
                t.join(timeout=30.0)
            cache_push_threads.clear()
        cur_size = compile_cache_path.stat().st_size
        with cache_push_lock:
            if cur_size <= 0 or cur_size <= pushed_compile_cache_size:
                return

        def _do_push(expected_size: int) -> None:
            nonlocal pushed_compile_cache_size
            try:
                ok = uploader.push_state_artifact(
                    compile_cache_path, compile_cache_name, gzip_compress=False
                )
                if ok:
                    with cache_push_lock:
                        pushed_compile_cache_size = max(pushed_compile_cache_size, expected_size)
            except Exception as exc:
                logger.warning("Failed to push TorchInductor compile cache (%s).", exc)

        if async_push:
            t = threading.Thread(
                target=_do_push,
                args=(cur_size,),
                name="push-inductor-cache",
                daemon=False,
            )
            cache_push_threads.append(t)
            t.start()
        else:
            _do_push(cur_size)

    def _pull_state() -> dict[str, Any]:
        if active_worker_id is not None:
            return uploader.pull_remote_state(
                force=force_pull,
                worker_id=active_worker_id,
                local_db_path=local_state_db_path,
            )
        return uploader.pull_remote_state(force=force_pull)

    try:
        if sync_enabled:
            if (
                compile_cache_name is not None
                and compile_cache_path is not None
                and not compile_cache_path.is_file()
                and hasattr(uploader, "pull_state_artifact")
            ):
                with ThreadPoolExecutor(
                    max_workers=2, thread_name_prefix="state-pull"
                ) as pull_pool:
                    fut_state = pull_pool.submit(_pull_state)
                    fut_cache = pull_pool.submit(
                        uploader.pull_state_artifact,
                        compile_cache_name,
                        compile_cache_path,
                        gunzip=False,
                    )
                    fut_state.result()
                    try:
                        pulled_compile_cache = bool(fut_cache.result())
                    except Exception as cache_exc:
                        logger.warning(
                            "Optional TorchInductor compile cache pull failed (%s); "
                            "continuing without cached graphs.",
                            cache_exc,
                        )
                        pulled_compile_cache = False
            else:
                _pull_state()
        prev_compile_cache_size = (
            compile_cache_path.stat().st_size
            if (compile_cache_path is not None and compile_cache_path.is_file())
            else 0
        )
        pushed_compile_cache_size = prev_compile_cache_size if pulled_compile_cache else 0

        pca = require_dino_pca(cfg.pca_path)
        shard_target_bytes = cfg.runtime.shard_target_mb * 1024 * 1024
        shard_max_bytes = cfg.runtime.shard_max_mb * 1024 * 1024
        max_l512 = int(cfg.raw["dataset_mix"]["base_pool"]["max_text_len"])
        max_l1024 = int(cfg.raw["dataset_mix"]["golden_pool"]["max_text_len"])

        if encoder_override is None:
            manifest = ModelsManifest.load(cfg.models_manifest_path)
            if backend_name == "xla" and cfg.runtime.isolate_gpu_process:
                logger.info(
                    "Disabling isolate_gpu_process on XLA backend "
                    "(PJRT runtime runs single-process without fork/spawn)."
                )
            if (
                cfg.runtime.isolate_gpu_process
                and backend_name == "cuda"
                and torch.cuda.is_available()
            ):
                # Non-blocking spawn: GPU worker loads Inductor cache & weights concurrently with
                # state.db open, parquet metadata download/indexing, and PrefetchProducer startup.
                encoder = ProcessIsolatedFP8Encoder(
                    manifest=manifest,
                    cfg=cfg,
                    device=effective_device,
                    compile_cache_path=compile_cache_path,
                    defer_ready=True,
                )
            else:
                if compile_cache_path is not None:
                    load_torch_compile_cache(compile_cache_path)
                encoder = UnifiedFP8Encoder(manifest=manifest, pca=pca, cfg=cfg, device=device)
            owns_encoder = True
        else:
            encoder = encoder_override
            owns_encoder = False

        flush_tail = (
            cfg.runtime.flush_tail_on_shutdown
            if flush_tail_on_shutdown is None
            else flush_tail_on_shutdown
        )

        if prev_switch_interval > 0.001:
            sys.setswitchinterval(0.001)
            switch_interval_changed = True

        def _handle_signal(signum: int, _frame: Any) -> None:
            logger.warning("Received signal %d — stopping ingestion gracefully...", signum)
            stop_event.set()
            for ev in list(active_pool_stop):
                ev.set()

        if in_main_thread:
            prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

        pools_to_run = ["base", "golden"] if pool == "both" else [pool]

        # Per-archive in-flight reference counting so an archive is promoted to
        # `_ready_completed_archives` ONLY when its source reached EOF AND zero samples from it
        # remain buffered/in-flight across prefetch, assembly, GPU, or un-rolled shard accumulators.
        _ready_completed_archives: list[tuple[str, str, str]] = []
        _archive_inflight: dict[tuple[str, str, str], int] = {}
        _archive_eof: set[tuple[str, str, str]] = set()
        _archive_promoted: set[tuple[str, str, str]] = set()
        _archive_live_offsets: dict[tuple[str, str, str], dict[int, int]] = {}
        _archive_max_done_next: dict[tuple[str, str, str], int] = {}
        archive_lock = threading.Lock()

        def _maybe_promote_archive_unlocked(key: tuple[str, str, str]) -> None:
            if (
                key in _archive_eof
                and _archive_inflight.get(key, 0) <= 0
                and key not in _archive_promoted
            ):
                _archive_promoted.add(key)
                _archive_inflight.pop(key, None)
                if key not in _archive_live_offsets:
                    _archive_max_done_next.pop(key, None)
                _ready_completed_archives.append(key)

        def _archive_inc(
            key: tuple[str, str, str],
            delta: int,
            *,
            offset: int = 0,
            next_offset: int = 0,
        ) -> None:
            if delta <= 0:
                return
            with archive_lock:
                _archive_inflight[key] = _archive_inflight.get(key, 0) + delta
                if next_offset > 0:
                    live = _archive_live_offsets.setdefault(key, {})
                    live[offset] = live.get(offset, 0) + delta

        def _archive_dec(
            key: tuple[str, str, str],
            delta: int,
            *,
            dropped_offset: int | None = None,
            dropped_next_offset: int = 0,
        ) -> None:
            if delta <= 0:
                return
            with archive_lock:
                cur = _archive_inflight.get(key, 0)
                nxt = max(0, cur - delta)
                if nxt == 0:
                    _archive_inflight.pop(key, None)
                else:
                    _archive_inflight[key] = nxt
                if dropped_offset is not None and dropped_next_offset > 0:
                    live = _archive_live_offsets.get(key)
                    if live is not None and dropped_offset in live:
                        rem_c = live[dropped_offset] - delta
                        if rem_c <= 0:
                            del live[dropped_offset]
                        else:
                            live[dropped_offset] = rem_c
                        if not live:
                            _archive_live_offsets.pop(key, None)
                    prev_max = _archive_max_done_next.get(key, 0)
                    if dropped_next_offset > prev_max:
                        _archive_max_done_next[key] = dropped_next_offset
                _maybe_promote_archive_unlocked(key)

        def _compute_safe_archive_cursors(
            offset_batches: list[dict[tuple[str, str, str], list[tuple[int, int]]]],
        ) -> dict[tuple[str, str, str], int]:
            """Compute crash-safe resume offsets after committing `offset_batches` (read-only)."""
            by_key: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
            for batch_map in offset_batches:
                for k, pairs in batch_map.items():
                    by_key.setdefault(k, []).extend(pairs)
            out: dict[tuple[str, str, str], int] = {}
            with archive_lock:
                for k, pairs in by_key.items():
                    live_copy = dict(_archive_live_offsets.get(k, {}))
                    max_next = _archive_max_done_next.get(k, 0)
                    for off, next_off in pairs:
                        if off in live_copy:
                            rem_c = live_copy[off] - 1
                            if rem_c <= 0:
                                del live_copy[off]
                            else:
                                live_copy[off] = rem_c
                        if next_off > max_next:
                            max_next = next_off
                    safe_off = min(live_copy) if live_copy else max_next
                    if safe_off > 0:
                        out[k] = safe_off
            return out

        def _apply_committed_archive_offsets(
            offset_batches: list[dict[tuple[str, str, str], list[tuple[int, int]]]],
        ) -> None:
            """Apply committed sample offsets to live tracking AFTER SQLite commit succeeds."""
            with archive_lock:
                for batch_map in offset_batches:
                    for k, pairs in batch_map.items():
                        live = _archive_live_offsets.get(k)
                        max_next = _archive_max_done_next.get(k, 0)
                        for off, next_off in pairs:
                            if live is not None and off in live:
                                rem_c = live[off] - 1
                                if rem_c <= 0:
                                    del live[off]
                                else:
                                    live[off] = rem_c
                            if next_off > max_next:
                                max_next = next_off
                        if live is not None and not live:
                            _archive_live_offsets.pop(k, None)
                            if k in _archive_promoted:
                                _archive_max_done_next.pop(k, None)
                                continue
                        if max_next > 0:
                            _archive_max_done_next[k] = max_next

        def _on_archive_finished(c_pool: str, c_source: str, c_archive: str) -> None:
            key = (c_pool, c_source, c_archive)
            with archive_lock:
                _archive_eof.add(key)
                _maybe_promote_archive_unlocked(key)

        def _pop_completed_archives() -> list[tuple[str, str, str]]:
            with archive_lock:
                out = list(_ready_completed_archives)
                _ready_completed_archives.clear()
                return out

        def _track_archive_iter(
            src_it: Iterator[RawStreamSample],
            n_tiers: int,
        ) -> Iterator[RawStreamSample]:
            try:
                for raw_sample in src_it:
                    arch_name = getattr(raw_sample, "archive_name", "")
                    if arch_name:
                        _archive_inc(
                            (raw_sample.pool, raw_sample.source, arch_name),
                            n_tiers,
                            offset=int(getattr(raw_sample, "archive_offset", 0)),
                            next_offset=int(getattr(raw_sample, "archive_next_offset", 0)),
                        )
                    yield raw_sample
            finally:
                close_fn = getattr(src_it, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

        with PipelineStateDB(local_state_db_path) as state_db:
            base_source_counts_by_pool: dict[str, dict[str, int]] = {}
            base_daily_uploads: dict[str, int] = {}
            daily_limit_bytes_fn: Callable[[str], int] | None = None
            if active_worker_id is not None:
                for p_name in pools_to_run:
                    b_src, b_daily = state_db.get_or_init_worker_partition(
                        p_name,
                        worker_id=active_worker_id,
                        num_workers=num_workers,
                    )
                    base_source_counts_by_pool[p_name] = b_src
                    for day_k, day_v in b_daily.items():
                        base_daily_uploads[day_k] = max(base_daily_uploads.get(day_k, 0), day_v)

                def _worker_daily_limit_bytes(utc_day: str) -> int:
                    global_cap = cfg.rclone.daily_upload_limit_bytes
                    base_used = int(base_daily_uploads.get(utc_day, 0))
                    rem = max(0, global_cap - base_used)
                    return base_used + (rem // num_workers)

                daily_limit_bytes_fn = _worker_daily_limit_bytes
                today_cap_gb = _worker_daily_limit_bytes(datetime.now(UTC).strftime("%Y-%m-%d")) / (
                    1024**3
                )
                logger.info(
                    "Multi-machine worker mode active: worker=%d/%d (local_db=%s, "
                    "remote_state=state_w%02d.db.gz, shard_tag=w%02d, daily_cap_today=%.1f GB)",
                    active_worker_id,
                    num_workers,
                    local_state_db_path,
                    active_worker_id,
                    active_worker_id,
                    today_cap_gb,
                )

            worker = _AsyncUploadWorker(
                cfg,
                state_db,
                uploader,
                uploaded_reports,
                sync_state=sync_enabled,
                upload_workers=cfg.runtime.upload_workers,
                upload_queue_size=cfg.runtime.upload_queue_size,
                compute_archive_cursors_fn=_compute_safe_archive_cursors,
                apply_archive_cursors_fn=_apply_committed_archive_offsets,
                worker_id=active_worker_id,
                daily_limit_bytes_fn=daily_limit_bytes_fn,
            )
            meta_part_prefix = (
                f"part_w{active_worker_id:02d}_" if active_worker_id is not None else None
            )
            meta_part_idx = state_db.next_metadata_part_index(part_prefix=meta_part_prefix)

            def _enqueue_shard(acc: _ShardAccumulator) -> None:
                nonlocal meta_part_idx
                if not acc.samples:
                    return
                shard_archive_counts = acc.pop_archive_counts()
                shard_archive_offsets = acc.pop_archive_offsets()
                shard_name, raw_samples, eff_seed = acc.pop_raw_samples(
                    shuffle_seed=cfg.runtime.shuffle_seed
                )
                for arch_key, arch_cnt in shard_archive_counts.items():
                    _archive_dec(arch_key, arch_cnt)
                part_name = (
                    f"{meta_part_prefix}{meta_part_idx:06d}.parquet"
                    if meta_part_prefix is not None
                    else f"part_{meta_part_idx:06d}.parquet"
                )
                meta_part_idx += 1
                job = ShardUploadJob(
                    packed=None,
                    metadata_part_name=part_name,
                    metadata_parquet_bytes=b"",
                    completed_archives=_pop_completed_archives(),
                    archive_offsets=shard_archive_offsets,
                    raw_samples=raw_samples,
                    shard_name=shard_name,
                    pool=acc.pool,
                    resolution_tier=acc.resolution_tier,
                    shuffle_seed=eff_seed,
                    require_512=acc.require_512,
                )
                worker.submit(job)

            def _maybe_roll_accumulator(acc: _ShardAccumulator, next_est: int) -> None:
                if acc.samples and (
                    acc.est_bytes + next_est > shard_max_bytes
                    or acc.est_bytes >= shard_target_bytes
                ):
                    _enqueue_shard(acc)

            hit_daily_limit = False
            try:
                try:
                    for cur_pool in pools_to_run:
                        if stop_event.is_set():
                            break
                        dual_res = cur_pool == "golden" and bool(
                            cfg.raw.get("dataset_mix", {})
                            .get("golden_pool", {})
                            .get("dual_encode_512", True)
                        )
                        resolutions = (
                            [512, 1024] if dual_res else ([1024] if cur_pool == "golden" else [512])
                        )
                        require_1024 = 1024 in resolutions
                        require_512 = 512 in resolutions
                        n_tiers = len(resolutions)

                        accs: dict[int, _ShardAccumulator] = {
                            r: _ShardAccumulator(
                                pool=cur_pool,
                                resolution_tier=r,
                                start_shard_idx=state_db.next_shard_index(
                                    cur_pool,
                                    r,
                                    shard_prefix=(
                                        f"{cur_pool}_{r}px_w{active_worker_id:02d}_"
                                        if active_worker_id is not None
                                        else None
                                    ),
                                ),
                                require_512=require_512,
                                worker_id=active_worker_id,
                            )
                            for r in resolutions
                        }

                        # Construct zero-disk source stream
                        pool_stop_event = threading.Event()
                        active_pool_stop[:] = [pool_stop_event]
                        can_clone_tok = hasattr(encoder, "clone_tokenizer") and (
                            not isinstance(encoder, ProcessIsolatedFP8Encoder)
                            or encoder.has_tokenizer
                        )
                        tok_factory: Callable[[], Any] | None = (
                            encoder.clone_tokenizer if can_clone_tok else None
                        )
                        if stream_override is not None:
                            stream: Any = _track_archive_iter(stream_override, n_tiers)
                        elif synthetic_samples is not None:
                            syn_res = 1024 if cur_pool == "golden" else 512
                            stream = _track_archive_iter(
                                generate_synthetic_stream(
                                    pool=cur_pool,
                                    count=synthetic_samples,
                                    resolution=syn_res,
                                    seed=cfg.runtime.shuffle_seed,
                                ),
                                n_tiers,
                            )
                        else:
                            # Defer tokenization to _PrefetchProducer's thread-local workers so
                            # HTTP reader threads never block on Rust tokenizer work or share state.
                            iters, weights = build_pool_stream_iterators(
                                pool=cur_pool,
                                cfg=cfg,
                                state_db=state_db,
                                on_archive_finished=_on_archive_finished,
                                tokenizer=(
                                    None
                                    if tok_factory is not None
                                    else getattr(encoder, "tokenizer", None)
                                ),
                                seed=cfg.runtime.shuffle_seed,
                                defer_formatting=(tok_factory is not None),
                                defer_decode=True,
                                stop_event=pool_stop_event,
                                uploader=uploader if sync_enabled else None,
                                worker_id=worker_id,
                                num_workers=num_workers,
                                base_source_counts=base_source_counts_by_pool.get(cur_pool),
                            )
                            tracked_iters = {
                                src_k: _track_archive_iter(src_it, n_tiers)
                                for src_k, src_it in iters.items()
                            }
                            stream = interleave_weighted_sources(
                                tracked_iters,
                                weights,
                                seed=cfg.runtime.shuffle_seed,
                                prefetch_per_source=cfg.runtime.prefetch_per_source,
                                stop_event=pool_stop_event,
                            )

                        def _on_sample_dropped(
                            dropped: RawStreamSample,
                            _n_tiers: int = n_tiers,
                        ) -> None:
                            arch_name = getattr(dropped, "archive_name", "")
                            if arch_name:
                                _archive_dec(
                                    (dropped.pool, dropped.source, arch_name),
                                    _n_tiers,
                                    dropped_offset=int(getattr(dropped, "archive_offset", 0)),
                                    dropped_next_offset=int(
                                        getattr(dropped, "archive_next_offset", 0)
                                    ),
                                )

                        producer = _PrefetchProducer(
                            stream=stream,
                            state_db=state_db,
                            resolutions=resolutions,
                            require_1024=require_1024,
                            max_l512=max_l512,
                            max_l1024=max_l1024,
                            portrait_y_offset=cfg.filters.portrait_crop_y_offset,
                            max_samples=max_samples,
                            stop_event=stop_event,
                            queue_size=cfg.runtime.prefetch_queue_size,
                            pool_name=cur_pool,
                            decode_workers=cfg.runtime.decode_workers,
                            tokenizer_factory=tok_factory,
                            stream_stop_event=pool_stop_event,
                            max_aspect_ratio=cfg.filters.max_aspect_ratio,
                            resize_resample=cfg.runtime.resize_resample,
                            require_512=require_512,
                            on_sample_dropped=_on_sample_dropped,
                        )

                        def _get_target_bs(res_tier: int) -> int:
                            if hasattr(encoder, "effective_batch_size"):
                                return int(encoder.effective_batch_size(res_tier))
                            return (
                                cfg.runtime.batch_size_1024
                                if res_tier == 1024
                                else cfg.runtime.batch_size_512
                            )

                        is_unified_enc = isinstance(encoder, UnifiedFP8Encoder)
                        is_isolated_enc = isinstance(encoder, ProcessIsolatedFP8Encoder)
                        is_pipelined_enc = hasattr(encoder, "submit_batch") and hasattr(
                            encoder, "collect_batch"
                        )
                        submit_accepts_pretok = False
                        if is_pipelined_enc:
                            if is_isolated_enc:
                                submit_accepts_pretok = True
                            else:
                                try:
                                    sig = inspect.signature(encoder.submit_batch)
                                    submit_accepts_pretok = "pretokenized" in sig.parameters or any(
                                        p.kind == inspect.Parameter.VAR_KEYWORD
                                        for p in sig.parameters.values()
                                    )
                                except (TypeError, ValueError):
                                    submit_accepts_pretok = False
                        max_gpu_in_flight = (
                            max(1, int(getattr(encoder, "max_in_flight", 2)))
                            if is_pipelined_enc
                            else 1
                        )
                        use_pinned_staging = bool(
                            is_unified_enc
                            and str(getattr(encoder, "device", "cpu")).startswith("cuda")
                            and torch.cuda.is_available()
                        )
                        assembler_tok_factory = (
                            tok_factory
                            if (is_unified_enc or (is_pipelined_enc and submit_accepts_pretok))
                            else None
                        )
                        assembler_pad_max = bool(
                            (
                                is_unified_enc
                                and (
                                    getattr(encoder, "_lm_compiled", None) is not None
                                    or getattr(encoder, "backend", None) == "xla"
                                )
                            )
                            or (
                                is_isolated_enc
                                and cfg.runtime.compile_qwen
                                and cfg.runtime.qwen_compile_mode != "none"
                                and str(getattr(encoder, "device", "cpu")).startswith("cuda")
                            )
                        )
                        pacing_enabled = bool(
                            cfg.runtime.gpu_pacing_enabled and backend_name == "cuda"
                        )
                        pacer = _SmoothGPUPacer(
                            enabled=pacing_enabled,
                            target_period_sec=cfg.runtime.gpu_pacing_period_sec,
                            min_sub_batch_size=cfg.runtime.gpu_pacing_min_batch_size,
                            max_buffered_items=cfg.runtime.max_buffered_rgb_items,
                            prefetch_queue_maxsize=cfg.runtime.prefetch_queue_size,
                            upload_queue_maxsize=worker.queue_maxsize,
                            upload_workers=worker.upload_workers,
                            n_tiers=n_tiers,
                        )
                        assembler = _BatchAssembler(
                            producer=producer,
                            get_target_bs=_get_target_bs,
                            max_buffered_rgb_items=cfg.runtime.max_buffered_rgb_items,
                            stop_event=stop_event,
                            flush_tail_on_shutdown=flush_tail,
                            use_pinned=use_pinned_staging,
                            tokenizer_factory=assembler_tok_factory,
                            pad_to_max_len=assembler_pad_max,
                            pool_name=cur_pool,
                            ready_queue_size=6,
                            should_starvation_flush=(
                                (lambda _p=pacer: _p.is_active) if pacing_enabled else None
                            ),
                            starvation_flush_sec=min(
                                0.25, max(0.10, cfg.runtime.gpu_pacing_period_sec * 0.8)
                            ),
                        )
                        post_worker = _PostProcessWorker(
                            accs=accs,
                            maybe_roll_fn=_maybe_roll_accumulator,
                            enqueue_shard_fn=_enqueue_shard,
                            pool_name=cur_pool,
                            queue_size=4,
                        )
                        pool_had_error = False
                        last_prog_t = time.monotonic()
                        pool_enc_512 = 0
                        pool_enc_1024 = 0
                        last_prog_count = total_enc_512 + total_enc_1024
                        win_gpu_s = 0.0
                        pending_gpu: deque[tuple[_ReadyBatch, Any, float]] = deque()
                        last_collect_end_t: float | None = None
                        eof_seen = False
                        seen_compiled_shapes: set[tuple[int, int, int]] = set()
                        compile_cache_saved_live = False

                        def _check_pipeline_errors(
                            _worker: _AsyncUploadWorker = worker,
                            _post_worker: _PostProcessWorker = post_worker,
                            _assembler: _BatchAssembler = assembler,
                            _producer: _PrefetchProducer = producer,
                        ) -> None:
                            _worker.check_error()
                            _post_worker.check_error()
                            _assembler.check_error()
                            _producer.check_error()

                        def _pacer_snapshot(
                            res_tier: int,
                            remaining_in_batch: int = 0,
                            _producer: _PrefetchProducer = producer,
                            _assembler: _BatchAssembler = assembler,
                            _worker: _AsyncUploadWorker = worker,
                            _n_tiers: int = n_tiers,
                        ) -> dict[str, Any]:
                            return {
                                "ingested_items": _producer.ingested_count * _n_tiers,
                                "producer_q_items": _producer.queue.qsize() * _n_tiers,
                                "assembler_buf_items": _assembler.buffered_rgb_count,
                                "ready_q_items": _assembler.ready_rgb_count,
                                "ready_q_batches": _assembler.ready_queue.qsize(),
                                "ready_q_maxsize": _assembler.ready_queue.maxsize,
                                "producer_eof": _producer.eof,
                                "upload_q_size": _worker.queue_size,
                                "upload_rate_sps": _worker.upload_rate_samples_per_sec,
                                "target_bs": _get_target_bs(res_tier),
                                "remaining_in_batch": remaining_in_batch,
                                "res_tier": res_tier,
                                "upload_in_flight": _worker.in_flight_uploads,
                            }

                        def _record_encoded_batch(
                            done_ready: _ReadyBatch,
                            encoded_list: list[Any],
                            _post_worker: _PostProcessWorker = post_worker,
                            _cur_pool: str = cur_pool,
                            _base_512: int = total_enc_512,
                            _base_1024: int = total_enc_1024,
                            _assembler: _BatchAssembler = assembler,
                            _producer: _PrefetchProducer = producer,
                            _pacer: _SmoothGPUPacer = pacer,
                            _seen_shapes: set[tuple[int, int, int]] = seen_compiled_shapes,
                        ) -> None:
                            nonlocal pool_enc_512, pool_enc_1024, last_prog_t
                            nonlocal last_prog_count, win_gpu_s
                            batch_n = len(done_ready.items)
                            if batch_n > 0 and batch_n == _get_target_bs(done_ready.res_tier):
                                sh_h, sh_w = done_ready.bucket_hw
                                if sh_h <= 0 and done_ready.rgb_arr.ndim == 4:
                                    _, sh_h, sh_w, _ = done_ready.rgb_arr.shape
                                if sh_h > 0 and sh_w > 0:
                                    _seen_shapes.add((done_ready.res_tier, int(sh_h), int(sh_w)))
                            _post_worker.submit(done_ready.res_tier, done_ready.items, encoded_list)
                            if done_ready.res_tier == 512:
                                pool_enc_512 += batch_n
                            else:
                                pool_enc_1024 += batch_n

                            now_t = time.monotonic()
                            cur_512 = _base_512 + pool_enc_512
                            cur_1024 = _base_1024 + pool_enc_1024
                            total_enc = cur_512 + cur_1024
                            if (total_enc - last_prog_count) >= 256 or (
                                now_t - last_prog_t
                            ) >= 15.0:
                                elapsed_s = max(1e-6, now_t - t0)
                                win_s = max(1e-6, now_t - last_prog_t)
                                win_imgs = total_enc - last_prog_count
                                gpu_pct = min(100.0, 100.0 * win_gpu_s / win_s)
                                logger.info(
                                    "Pool %s progress: enc_512=%d enc_1024=%d "
                                    "(inst=%.1f img/s, avg=%.2f img/s, gpu=%.0f%%, pace=%s) | "
                                    "ready_q=%d/%d prefetch_q=%d/%d upload_q=%d/%d in_flight=%d "
                                    "buf_rgb=%d shards=%d",
                                    _cur_pool,
                                    cur_512,
                                    cur_1024,
                                    win_imgs / win_s,
                                    total_enc / elapsed_s,
                                    gpu_pct,
                                    _pacer.format_status(done_ready.res_tier),
                                    _assembler.ready_queue.qsize(),
                                    _assembler.ready_queue.maxsize,
                                    _producer.queue.qsize(),
                                    _producer.queue.maxsize,
                                    worker.queue_size,
                                    worker.queue_maxsize,
                                    _producer.in_flight_count,
                                    _assembler.buffered_rgb_count,
                                    len(uploaded_reports),
                                )
                                last_prog_t = now_t
                                last_prog_count = total_enc
                                win_gpu_s = 0.0

                        def _maybe_save_compile_cache_live(
                            *,
                            pipelined: bool,
                            _seen_shapes: set[tuple[int, int, int]] = seen_compiled_shapes,
                            _resolutions: list[int] = resolutions,
                            _pending_gpu: deque[tuple[_ReadyBatch, Any, float]] = pending_gpu,
                            _record_fn: Callable[[_ReadyBatch, list[Any]], None] = (
                                _record_encoded_batch
                            ),
                        ) -> None:
                            nonlocal compile_cache_saved_live, win_gpu_s, last_collect_end_t
                            if (
                                compile_cache_saved_live
                                or compile_cache_path is None
                                or len(_seen_shapes) < (8 * len(_resolutions))
                                or (pulled_compile_cache and 1024 not in _resolutions)
                            ):
                                return
                            if pipelined:
                                if not hasattr(encoder, "save_compile_cache"):
                                    return
                                while _pending_gpu:
                                    drain_ready, drain_handle, _ = _pending_gpu.popleft()
                                    t_col_d = time.monotonic()
                                    drain_encoded = encoder.collect_batch(drain_handle)
                                    t_col_d_end = time.monotonic()
                                    win_gpu_s += t_col_d_end - t_col_d
                                    last_collect_end_t = t_col_d_end
                                    _record_fn(drain_ready, drain_encoded)
                                compile_cache_saved_live = True
                                try:
                                    if encoder.save_compile_cache():
                                        _maybe_push_compile_cache(async_push=True)
                                except Exception as cache_exc:
                                    logger.warning(
                                        "Optional live TorchInductor compile cache save "
                                        "failed (%s); continuing pipeline.",
                                        cache_exc,
                                    )
                            else:
                                compile_cache_saved_live = True
                                try:
                                    if save_torch_compile_cache(compile_cache_path):
                                        _maybe_push_compile_cache(async_push=True)
                                except Exception as cache_exc:
                                    logger.warning(
                                        "Optional live TorchInductor compile cache save "
                                        "failed (%s); continuing pipeline.",
                                        cache_exc,
                                    )

                        try:
                            primary_res = resolutions[0]
                            if is_pipelined_enc:
                                while True:
                                    _check_pipeline_errors()
                                    if stop_event.is_set() and not flush_tail:
                                        break

                                    pacer.observe(**_pacer_snapshot(primary_res))
                                    if pacer.is_active:
                                        while pending_gpu:
                                            drain_ready, drain_handle, drain_sub_t = (
                                                pending_gpu.popleft()
                                            )
                                            t_col_d = time.monotonic()
                                            drain_encoded = encoder.collect_batch(drain_handle)
                                            t_col_end = time.monotonic()
                                            win_gpu_s += t_col_end - t_col_d
                                            svc_start = (
                                                max(drain_sub_t, last_collect_end_t)
                                                if last_collect_end_t is not None
                                                else drain_sub_t
                                            )
                                            last_collect_end_t = t_col_end
                                            pacer.record_chunk_done(
                                                drain_ready.res_tier,
                                                len(drain_ready.items),
                                                svc_start,
                                                t_col_end,
                                                _get_target_bs(drain_ready.res_tier),
                                                schedule_deadline=False,
                                            )
                                            _record_encoded_batch(drain_ready, drain_encoded)
                                        if eof_seen:
                                            break
                                        try:
                                            ready = assembler.ready_queue.get(timeout=0.25)
                                        except queue.Empty:
                                            pacer.on_queue_empty(**_pacer_snapshot(primary_res))
                                            continue
                                        if ready is None:
                                            assembler.check_error()
                                            producer.check_error()
                                            eof_seen = True
                                            break
                                        assembler.on_ready_popped(len(ready.items))
                                        try:
                                            b_total = len(ready.items)
                                            start_idx = 0
                                            while start_idx < b_total:
                                                _check_pipeline_errors()
                                                if stop_event.is_set() and not flush_tail:
                                                    break
                                                t_bs = _get_target_bs(ready.res_tier)
                                                pacer.observe(
                                                    **_pacer_snapshot(
                                                        ready.res_tier,
                                                        remaining_in_batch=b_total - start_idx,
                                                    )
                                                )
                                                sub_n = pacer.choose_sub_batch_size(
                                                    ready.res_tier, b_total - start_idx, t_bs
                                                )
                                                pacer.wait_for_slot(
                                                    stop_event=stop_event,
                                                    check_errors=_check_pipeline_errors,
                                                )
                                                if stop_event.is_set() and not flush_tail:
                                                    break
                                                sub_ready = _slice_ready_batch(
                                                    ready, start_idx, start_idx + sub_n
                                                )
                                                t_sub_0 = time.monotonic()
                                                pace_budget = (
                                                    pacer.chunk_budget_sec(len(sub_ready.items))
                                                    if is_isolated_enc
                                                    else 0.0
                                                )
                                                if submit_accepts_pretok:
                                                    sub_kw: dict[str, Any] = {
                                                        "rgb_batch_u8": sub_ready.rgb_arr,
                                                        "prompts": sub_ready.prompts,
                                                        "resolution_tier": sub_ready.res_tier,
                                                        "max_text_len": sub_ready.max_text_len,
                                                        "pretokenized": sub_ready.pretokenized,
                                                    }
                                                    if is_isolated_enc and pace_budget > 0.0:
                                                        sub_kw["pace_budget_sec"] = pace_budget
                                                    handle = encoder.submit_batch(**sub_kw)
                                                else:
                                                    handle = encoder.submit_batch(
                                                        rgb_batch_u8=sub_ready.rgb_arr,
                                                        prompts=sub_ready.prompts,
                                                        resolution_tier=sub_ready.res_tier,
                                                        max_text_len=sub_ready.max_text_len,
                                                    )
                                                encoded_list = encoder.collect_batch(handle)
                                                t_sub_end = time.monotonic()
                                                t_sub_wall = max(1e-4, t_sub_end - t_sub_0)
                                                if pace_budget > 0.0:
                                                    est_gpu_r = pacer._effective_gpu_rate(
                                                        sub_ready.res_tier
                                                    )
                                                    t_sub_comp = (
                                                        min(
                                                            t_sub_wall,
                                                            len(sub_ready.items)
                                                            / max(1.0, est_gpu_r),
                                                        )
                                                        if est_gpu_r is not None
                                                        else t_sub_wall
                                                    )
                                                else:
                                                    t_sub_comp = t_sub_wall
                                                win_gpu_s += t_sub_comp
                                                pacer.record_chunk_done(
                                                    sub_ready.res_tier,
                                                    len(sub_ready.items),
                                                    t_sub_0,
                                                    t_sub_end,
                                                    t_bs,
                                                    compute_sec=(
                                                        t_sub_comp if pace_budget > 0.0 else None
                                                    ),
                                                )
                                                _record_encoded_batch(sub_ready, encoded_list)
                                                _maybe_save_compile_cache_live(pipelined=True)
                                                start_idx += sub_n
                                        finally:
                                            assembler.release_batch_buffer(ready)
                                        continue

                                    while (not eof_seen) and len(pending_gpu) < max_gpu_in_flight:
                                        try:
                                            if not pending_gpu:
                                                ready = assembler.ready_queue.get(timeout=0.25)
                                            else:
                                                ready = assembler.ready_queue.get_nowait()
                                        except queue.Empty:
                                            if not pending_gpu:
                                                pacer.on_queue_empty(**_pacer_snapshot(primary_res))
                                            break
                                        if ready is None:
                                            assembler.check_error()
                                            producer.check_error()
                                            eof_seen = True
                                            break
                                        assembler.on_ready_popped(len(ready.items))
                                        t_sub_0 = time.monotonic()
                                        try:
                                            if submit_accepts_pretok:
                                                handle = encoder.submit_batch(
                                                    rgb_batch_u8=ready.rgb_arr,
                                                    prompts=ready.prompts,
                                                    resolution_tier=ready.res_tier,
                                                    max_text_len=ready.max_text_len,
                                                    pretokenized=ready.pretokenized,
                                                )
                                            else:
                                                handle = encoder.submit_batch(
                                                    rgb_batch_u8=ready.rgb_arr,
                                                    prompts=ready.prompts,
                                                    resolution_tier=ready.res_tier,
                                                    max_text_len=ready.max_text_len,
                                                )
                                        finally:
                                            assembler.release_batch_buffer(ready)
                                        win_gpu_s += time.monotonic() - t_sub_0
                                        pending_gpu.append((ready, handle, t_sub_0))

                                    if not pending_gpu:
                                        if eof_seen:
                                            break
                                        continue

                                    done_ready, done_handle, done_sub_t = pending_gpu.popleft()
                                    t_col_0 = time.monotonic()
                                    encoded_list = encoder.collect_batch(done_handle)
                                    t_col_end = time.monotonic()
                                    win_gpu_s += t_col_end - t_col_0
                                    svc_start = (
                                        max(done_sub_t, last_collect_end_t)
                                        if last_collect_end_t is not None
                                        else done_sub_t
                                    )
                                    last_collect_end_t = t_col_end
                                    pacer.record_chunk_done(
                                        done_ready.res_tier,
                                        len(done_ready.items),
                                        svc_start,
                                        t_col_end,
                                        _get_target_bs(done_ready.res_tier),
                                    )
                                    _record_encoded_batch(done_ready, encoded_list)
                                    _maybe_save_compile_cache_live(pipelined=True)
                            else:
                                while True:
                                    _check_pipeline_errors()
                                    if stop_event.is_set() and not flush_tail:
                                        break
                                    try:
                                        ready = assembler.ready_queue.get(timeout=0.25)
                                    except queue.Empty:
                                        if stop_event.is_set() and not flush_tail:
                                            break
                                        pacer.on_queue_empty(**_pacer_snapshot(primary_res))
                                        continue
                                    if ready is None:
                                        assembler.check_error()
                                        producer.check_error()
                                        break
                                    assembler.on_ready_popped(len(ready.items))

                                    try:
                                        b_total = len(ready.items)
                                        start_idx = 0
                                        while start_idx < b_total:
                                            _check_pipeline_errors()
                                            if stop_event.is_set() and not flush_tail:
                                                break
                                            t_bs = _get_target_bs(ready.res_tier)
                                            pacer.observe(
                                                **_pacer_snapshot(
                                                    ready.res_tier,
                                                    remaining_in_batch=b_total - start_idx,
                                                )
                                            )
                                            sub_n = pacer.choose_sub_batch_size(
                                                ready.res_tier, b_total - start_idx, t_bs
                                            )
                                            pacer.wait_for_slot(
                                                stop_event=stop_event,
                                                check_errors=_check_pipeline_errors,
                                            )
                                            if stop_event.is_set() and not flush_tail:
                                                break
                                            sub_ready = _slice_ready_batch(
                                                ready, start_idx, start_idx + sub_n
                                            )
                                            t_gpu_0 = time.monotonic()
                                            stage_pause_fn: Callable[[float], None] | None = None
                                            get_slept_fn: Callable[[], float] | None = None
                                            if is_unified_enc and pacer.is_active:
                                                enc_dino_flag = (
                                                    True
                                                    if sub_ready.res_tier == 512
                                                    else bool(cfg.runtime.save_dino_1024)
                                                )
                                                sync_cb: Callable[[], None] | None = None
                                                if (
                                                    str(getattr(encoder, "device", "")).startswith(
                                                        "cuda"
                                                    )
                                                    and torch.cuda.is_available()
                                                ):
                                                    _enc_dev = encoder._torch_device()

                                                    def _sync_cuda(_d: Any = _enc_dev) -> None:
                                                        torch.cuda.current_stream(_d).synchronize()

                                                    sync_cb = _sync_cuda
                                                stage_pause_fn, get_slept_fn = (
                                                    pacer.make_stage_pacer(
                                                        chunk_n=len(sub_ready.items),
                                                        encode_dino=enc_dino_flag,
                                                        stop_event=stop_event,
                                                        cuda_sync_fn=sync_cb,
                                                    )
                                                )
                                            if is_unified_enc:
                                                encoded_list = encoder.encode_batch(
                                                    rgb_batch_u8=sub_ready.rgb_arr,
                                                    prompts=sub_ready.prompts,
                                                    resolution_tier=sub_ready.res_tier,
                                                    max_text_len=sub_ready.max_text_len,
                                                    pinned_rgb_tensor=sub_ready.pinned_tensor,
                                                    pretokenized=sub_ready.pretokenized,
                                                    stage_pause_fn=stage_pause_fn,
                                                )
                                            else:
                                                encoded_list = encoder.encode_batch(
                                                    rgb_batch_u8=sub_ready.rgb_arr,
                                                    prompts=sub_ready.prompts,
                                                    resolution_tier=sub_ready.res_tier,
                                                    max_text_len=sub_ready.max_text_len,
                                                )
                                            t_gpu_end = time.monotonic()
                                            slept_s = (
                                                get_slept_fn() if get_slept_fn is not None else 0.0
                                            )
                                            t_compute = max(1e-4, (t_gpu_end - t_gpu_0) - slept_s)
                                            win_gpu_s += t_compute
                                            pacer.record_chunk_done(
                                                sub_ready.res_tier,
                                                len(sub_ready.items),
                                                t_gpu_0,
                                                t_gpu_end,
                                                t_bs,
                                                compute_sec=(
                                                    t_compute
                                                    if stage_pause_fn is not None
                                                    else None
                                                ),
                                            )
                                            _record_encoded_batch(sub_ready, encoded_list)
                                            _maybe_save_compile_cache_live(pipelined=False)
                                            start_idx += sub_n
                                    finally:
                                        assembler.release_batch_buffer(ready)
                        except BaseException:
                            pool_had_error = True
                            raise
                        finally:
                            # Drain any remaining in-flight GPU batches so SharedMemory slots
                            # are never leaked on early stop_event break or error.
                            if is_pipelined_enc and pending_gpu:
                                while pending_gpu:
                                    _, drain_handle, _ = pending_gpu.popleft()
                                    if getattr(encoder, "_closed", False):
                                        break
                                    try:
                                        encoder.collect_batch(drain_handle)
                                    except Exception as drain_exc:
                                        logger.debug(
                                            "Ignoring error while draining in-flight GPU batch: %s",
                                            drain_exc,
                                        )
                            producer.stop_and_join()
                            assembler.stop_and_join()
                            active_pool_stop.clear()
                            should_flush_tail = (
                                (not stop_event.is_set()) or flush_tail
                            ) and not pool_had_error
                            if not should_flush_tail and not pool_had_error:
                                logger.info(
                                    "Shutdown requested (flush_tail_on_shutdown=False): "
                                    "discarding un-uploaded tail without committing to state.db."
                                )
                            try:
                                post_worker.join_and_close(flush_tail=should_flush_tail)
                            except BaseException:
                                if not pool_had_error:
                                    raise
                            finally:
                                total_enc_512 += post_worker.total_enc_512
                                total_enc_1024 += post_worker.total_enc_1024
                except DailyUploadLimitReachedError:
                    hit_daily_limit = True
                    raise
                finally:
                    # Wait for all active & queued uploads to complete before final state push
                    uploads_ok = False
                    leftover_archives: list[tuple[str, str, str]] = []
                    try:
                        worker.join_and_close()
                        uploads_ok = True
                    except DailyUploadLimitReachedError:
                        hit_daily_limit = True
                        raise
                    finally:
                        if uploads_ok and not stop_event.is_set() and not hit_daily_limit:
                            leftover_archives = _pop_completed_archives()
                            for c_pool, c_source, c_archive in leftover_archives:
                                state_db.mark_archive_completed(c_pool, c_source, c_archive)
                        if sync_enabled and (
                            worker.has_unpushed_commits()
                            or hit_daily_limit
                            or bool(leftover_archives)
                        ):
                            logger.info(
                                "Pushing final atomic state.db backup "
                                "(unpushed_shards=%d, daily_limit=%s, interrupted=%s)...",
                                worker.unpushed_shard_count(),
                                hit_daily_limit,
                                stop_event.is_set(),
                            )
                            try:
                                worker.flush_remote_state(
                                    force=hit_daily_limit or bool(leftover_archives)
                                )
                            except Exception as push_exc:
                                logger.error("Final push_remote_state failed: %s", push_exc)
                                if not hit_daily_limit and not stop_event.is_set():
                                    raise
            except DailyUploadLimitReachedError:
                raise
    finally:
        try:
            if encoder is not None:
                if hasattr(encoder, "peak_vram_gb"):
                    peak_vram = float(encoder.peak_vram_gb())
                if owns_encoder and compile_cache_path is not None:
                    if not hasattr(encoder, "save_compile_cache"):
                        save_torch_compile_cache(compile_cache_path)
                if owns_encoder and hasattr(encoder, "close"):
                    peak_vram = max(peak_vram, float(encoder.close()))
                if owns_encoder and compile_cache_path is not None:
                    _maybe_push_compile_cache(async_push=False)
            for t in list(cache_push_threads):
                t.join(timeout=30.0)
            cache_push_threads.clear()
        finally:
            try:
                if uploader_override is None and hasattr(uploader, "close"):
                    uploader.close()
            except Exception as close_exc:
                logger.warning("Failed to close uploader cleanly: %s", close_exc)
            if switch_interval_changed:
                sys.setswitchinterval(prev_switch_interval)
            if in_main_thread:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)

    return PipelineRunSummary(
        pool=pool,
        samples_encoded_512=total_enc_512,
        samples_encoded_1024=total_enc_1024,
        uploaded_shards=uploaded_reports,
        peak_vram_gb=peak_vram,
        elapsed_sec=time.monotonic() - t0,
        interrupted=stop_event.is_set(),
    )


_WORKER_REMOTE_STATE_RE = re.compile(r"^state_w(\d+)\.db\.gz$")
_WORKER_LOCAL_STATE_RE = re.compile(r"^state_w(\d+)\.db$")


def merge_worker_states(
    cfg: PipelineConfig,
    *,
    sync_state: bool | None = None,
    dry_run: bool = False,
    local_only: bool = False,
    uploader_override: RcloneRcatUploader | GDriveAPIUploader | None = None,
) -> dict[str, Any]:
    """Consolidate per-worker `state_w*.db(.gz)` databases into the shared `state.db(.gz)`.

    Safe and idempotent: leaves per-worker backup files untouched on remote storage, recomputes
    `source_counters` accurately from deduplicated `processed_samples`, unions completed archives,
    takes max archive byte cursors, and atomically publishes the merged `state.db.gz` when
    remote state sync is enabled.
    """
    cfg.env.state_dir.mkdir(parents=True, exist_ok=True)
    sync_enabled = cfg.state_sync.enabled if sync_state is None else bool(sync_state)
    force_pull = sync_state is True
    uploader = uploader_override or create_uploader(cfg, dry_run=dry_run, local_only=local_only)
    golden_require_512 = bool(
        cfg.raw.get("dataset_mix", {}).get("golden_pool", {}).get("dual_encode_512", True)
    )

    merged_workers: list[str] = []
    total_shards_added = 0
    total_samples_merged = 0
    total_archives_merged = 0
    pushed_remote = False

    try:
        if sync_enabled and not local_only and not dry_run:
            uploader.pull_remote_state(force=force_pull)

        remote_worker_files: list[str] = []
        if sync_enabled and not local_only and not dry_run:
            state_dir_remote = uploader.remote_state_path("")
            for entry in uploader.list_remote_files(state_dir_remote, suffix=".db.gz"):
                fname = str(entry.get("Name") or entry.get("name") or "").rsplit("/", 1)[-1]
                if _WORKER_REMOTE_STATE_RE.match(fname):
                    remote_worker_files.append(fname)
            remote_worker_files = sorted(set(remote_worker_files))

        local_worker_paths = sorted(
            p
            for p in cfg.env.state_dir.glob("state_w*.db")
            if p.is_file() and _WORKER_LOCAL_STATE_RE.match(p.name)
        )

        with PipelineStateDB(cfg.state_db_path) as base_db:
            with tempfile.TemporaryDirectory(
                prefix=".merge_workers_", dir=str(cfg.env.state_dir)
            ) as tmp_dir:
                tmp_root = Path(tmp_dir)
                for fname in remote_worker_files:
                    remote_path = uploader.remote_state_path(fname)
                    tmp_gz = tmp_root / fname
                    tmp_db = tmp_root / fname[:-3]
                    uploader.download_file(remote_path, tmp_gz)
                    with gzip.open(tmp_gz, "rb") as src_fh, tmp_db.open("wb") as dst_fh:
                        shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
                    stats = base_db.merge_from(tmp_db, golden_require_512=golden_require_512)
                    merged_workers.append(f"remote:{fname}")
                    total_shards_added += stats["shards_added"]
                    total_samples_merged += stats["samples_merged"]
                    total_archives_merged += stats["archives_merged"]
                    logger.info(
                        "Merged remote worker state %s (shards_added=%d, samples=%d, archives=%d)",
                        fname,
                        stats["shards_added"],
                        stats["samples_merged"],
                        stats["archives_merged"],
                    )

                for local_p in local_worker_paths:
                    stats = base_db.merge_from(local_p, golden_require_512=golden_require_512)
                    merged_workers.append(f"local:{local_p.name}")
                    total_shards_added += stats["shards_added"]
                    total_samples_merged += stats["samples_merged"]
                    total_archives_merged += stats["archives_merged"]
                    logger.info(
                        "Merged local worker state %s (shards_added=%d, samples=%d, archives=%d)",
                        local_p.name,
                        stats["shards_added"],
                        stats["samples_merged"],
                        stats["archives_merged"],
                    )

            if sync_enabled and not local_only and not dry_run and merged_workers:
                pushed_remote = bool(uploader.push_remote_state(base_db))
    finally:
        if uploader_override is None and hasattr(uploader, "close"):
            try:
                uploader.close()
            except Exception as close_exc:
                logger.warning("Failed to close uploader after merge: %s", close_exc)

    return {
        "state_db_path": str(cfg.state_db_path),
        "merged_workers": merged_workers,
        "shards_added": total_shards_added,
        "samples_merged": total_samples_merged,
        "archives_merged": total_archives_merged,
        "pushed_remote": pushed_remote,
    }
