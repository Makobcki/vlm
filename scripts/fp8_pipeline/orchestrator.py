"""Zero-Disk streaming orchestrator: micro-buffer + dual RAM-buffer + background rclone rcat."""

from __future__ import annotations

import hashlib
import io
import logging
import queue
import signal
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from .bucketing import assign_bucket_no_upscale, smart_crop_resize, smart_crop_resize_bgr_cv2
from .config import PipelineConfig
from .device import resolve_backend_name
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
    seq: int = -1
    raw_samples: list[EncodedSample] | None = None
    shard_name: str = ""
    pool: str = ""
    resolution_tier: int = 512
    shuffle_seed: int = 42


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

    def __init__(self, pool: str, resolution_tier: int, start_shard_idx: int) -> None:
        self.pool = pool
        self.resolution_tier = resolution_tier
        self.shard_idx = start_shard_idx
        self.samples: list[EncodedSample] = []
        self.est_bytes: int = 1024

    def add(self, sample: EncodedSample) -> int:
        """Append one encoded sample and return updated estimated `.tar` size."""
        self.samples.append(sample)
        self.est_bytes += sample.estimated_tar_bytes()
        return self.est_bytes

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
        shard_name = f"{self.pool}_{self.resolution_tier}px_{self.shard_idx:06d}.tar"
        eff_seed = shuffle_seed + self.shard_idx * 17 + self.resolution_tier
        samples = self.samples
        self.samples = []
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
    ) -> None:
        self._stream = stream
        self._state_db = state_db
        self._resolutions = list(resolutions)
        self._min_short_side = max(self._resolutions) if self._resolutions else 0
        self._max_aspect_ratio = float(max_aspect_ratio)
        self._resize_resample = str(resize_resample)
        self._require_1024 = require_1024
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
        try:
            with Image.open(io.BytesIO(sample.raw_bytes)) as opened:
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
                orientation = 1
                if img_fmt in ("JPEG", "WEBP", "TIFF"):
                    try:
                        orientation = int(opened.getexif().get(274, 1))
                    except Exception:
                        orientation = 1

                # Fast OpenCV path (~45-50% faster than PIL on multi-core Xeon CPUs):
                # handles opaque RGB/L/YCbCr (incl. EXIF rotation via IMREAD_COLOR) and opaque
                # RGBA PNGs; falls back cleanly to PIL for transparent alpha or palette modes.
                cv2_mod = _CV2
                bgr_cv: np.ndarray | None = None
                if cv2_mod is not None and img_fmt in _CV2_FAST_FORMATS:
                    if img_mode in ("RGB", "L", "YCbCr"):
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
                            if raw_w >= max_bw * 2 + 2 and raw_h >= max_bh * 2 + 2:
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
                        return cropped_items_cv
                    assigned = None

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

                ImageOps.exif_transpose(opened, in_place=True)
                img: Image.Image = opened
                if img.mode == "P" and "transparency" in img.info:
                    img = img.convert("RGBA")
                elif img.mode in ("LA", "PA"):
                    img = img.convert("RGBA")
                if img.mode == "RGBA":
                    bg = Image.new("RGB", img.size, (255, 255, 255))
                    bg.paste(img, mask=img.split()[-1])
                    rgb_im = bg
                elif img.mode != "RGB":
                    rgb_im = img.convert("RGB")
                else:
                    rgb_im = img

                if assigned is None:
                    w, h = rgb_im.size
                    orig_w, orig_h = w, h
                    assigned = {}
                    for res in self._resolutions:
                        b_hw = assign_bucket_no_upscale(w, h, base_res=res)
                        if b_hw is None:
                            return None
                        assigned[res] = b_hw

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
                return cropped_items
        except Exception as exc:
            logger.warning(
                "Skipping corrupt/undecodable sample %s (%s: %s).",
                sample.sample_uid,
                type(exc).__name__,
                exc,
            )
            return None
        finally:
            sample.raw_bytes = b""
            sample.format_fn_512 = None
            sample.format_fn_1024 = None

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
                if self._state_db.is_sample_complete(
                    sample.sample_uid, require_1024=self._require_1024
                ):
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
        ready_queue_size: int = 3,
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
        self.ready_queue: queue.Queue[_ReadyBatch | None] = queue.Queue(
            maxsize=max(1, int(ready_queue_size))
        )
        self._free_pinned: dict[tuple[int, int, int], list[torch.Tensor]] = {}
        self._free_np_bufs: dict[tuple[int, int, int], list[np.ndarray]] = {}
        self._pinned_lock = threading.Lock()
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()
        self.buffered_rgb_count = 0
        self._thread = threading.Thread(
            target=self._loop,
            name=f"batch-assembler-{pool_name}",
            daemon=True,
        )
        self._thread.start()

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
        while not self._local_stop.is_set():
            try:
                self.ready_queue.put(batch, timeout=0.1)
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
                        self.ready_queue.get_nowait()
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

        try:
            while not self._should_stop():
                try:
                    cropped_items = self._producer.queue.get(timeout=0.1)
                except queue.Empty:
                    self._producer.check_error()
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
                        if not _flush_key(bkey):
                            return

                while self.buffered_rgb_count >= self._max_buffered_rgb_items:
                    largest = max(micro_queues, key=lambda k: len(micro_queues[k]))
                    if not micro_queues[largest]:
                        break
                    if not _flush_key(largest):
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
                    self._maybe_roll(acc, enc_sample.estimated_tar_bytes())
                    acc.add(enc_sample)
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
    """Background uploader pool backed by `Queue(maxsize=upload_workers)` and batched state push.

    Uploads `.tar` shards and `part_*.parquet` metadata in parallel across `upload_workers`
    threads (each using its own thread-local `AuthorizedSession` in `GDriveAPIUploader`), while
    serializing SQLite commits and periodic `push_remote_state` rotations under locks.
    """

    def __init__(
        self,
        cfg: PipelineConfig,
        state_db: PipelineStateDB,
        uploader: RcloneRcatUploader | GDriveAPIUploader,
        on_shard_uploaded: list[UploadedShardReport],
        sync_state: bool = False,
        upload_workers: int | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg
        self.state_db = state_db
        self.uploader = uploader
        self.reports = on_shard_uploaded
        self.sync_state = sync_state
        self._upload_workers = max(
            1, int(cfg.runtime.upload_workers if upload_workers is None else upload_workers)
        )
        self._push_every_n = max(1, int(cfg.state_sync.push_every_n_shards))
        self._push_every_sec = max(0.0, float(cfg.state_sync.push_every_sec))
        self._clock = clock_fn
        self._queue: queue.Queue[ShardUploadJob | None] = queue.Queue(maxsize=self._upload_workers)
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

    def has_unpushed_commits(self) -> bool:
        """Return True if local `state.db` has committed shards not yet pushed remotely."""
        with self._commit_lock:
            return self._commit_seq > self._pushed_seq

    def unpushed_shard_count(self) -> int:
        """Return count of shards committed locally since the last remote `state.db` push."""
        with self._commit_lock:
            return max(0, self._commit_seq - self._pushed_seq)

    def flush_remote_state(self, force: bool = False) -> bool:
        """Push final atomic `state.db` backup if unpushed commits exist or `force=True`."""
        if not self.sync_state:
            return False
        with self._commit_lock:
            if not force and self._commit_seq <= self._pushed_seq:
                return False
            target_seq = self._commit_seq
        pushed = self.uploader.push_remote_state(self.state_db)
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

                if isinstance(self.uploader, (GDriveAPIUploader, RcloneRcatUploader)):
                    remote_tar, remote_meta = self.uploader.upload_shard_and_metadata(
                        shard_name=job.packed.shard_name,
                        resolution_tier=job.packed.resolution_tier,
                        tar_buffer=job.packed.tar_buffer,
                        metadata_part_name=job.metadata_part_name,
                        metadata_parquet_bytes=job.metadata_parquet_bytes,
                        state_db=self.state_db,
                        tar_md5=job.packed.md5 or None,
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
                push_target_seq: int | None = None
                with self._commit_lock:
                    if job.completed_archives:
                        self._pending_archives_by_seq[job.seq] = list(job.completed_archives)
                    ready_archives: list[tuple[str, str, str]] = []
                    if job.seq >= 0:
                        self._committed_seqs.add(job.seq)
                        while (self._contiguous_committed_seq + 1) in self._committed_seqs:
                            self._contiguous_committed_seq += 1
                            ready_archives.extend(
                                self._pending_archives_by_seq.pop(
                                    self._contiguous_committed_seq, []
                                )
                            )
                    else:
                        ready_archives = list(job.completed_archives)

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
                    )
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
                        pushed = self.uploader.push_remote_state(self.state_db)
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
                # Immediately free BytesIO and raw sample buffers
                job.raw_samples = None
                if job.packed is not None:
                    job.packed.tar_buffer.close()
                self._queue.task_done()

    def join_and_close(self) -> None:
        """Wait for all active upload worker threads to finish cleanly, then check errors."""
        if not self._closed:
            self._closed = True
            for _ in self._threads:
                self._queue.put(None)
            for t in self._threads:
                t.join()
        self.check_error()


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
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg.env.state_dir.mkdir(parents=True, exist_ok=True)
    sync_enabled = cfg.state_sync.enabled if sync_state is None else bool(sync_state)
    force_pull = sync_state is True

    backend_name = resolve_backend_name(
        requested_device=device,
        accelerator=cfg.runtime.accelerator,
    )
    uploader = uploader_override or create_uploader(cfg, dry_run=dry_run, local_only=local_only)
    compile_cache_name = (
        build_compile_cache_filename(cfg, device=backend_name) if encoder_override is None else None
    )
    compile_cache_path = (
        cfg.env.state_dir / compile_cache_name if compile_cache_name is not None else None
    )
    pulled_compile_cache = False
    if sync_enabled:
        if (
            compile_cache_name is not None
            and compile_cache_path is not None
            and not compile_cache_path.is_file()
            and hasattr(uploader, "pull_state_artifact")
        ):
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="state-pull") as pull_pool:
                fut_state = pull_pool.submit(uploader.pull_remote_state, force_pull)
                fut_cache = pull_pool.submit(
                    uploader.pull_state_artifact,
                    compile_cache_name,
                    compile_cache_path,
                    gunzip=False,
                )
                fut_state.result()
                pulled_compile_cache = bool(fut_cache.result())
        else:
            uploader.pull_remote_state(force=force_pull)
    prev_compile_cache_size = (
        compile_cache_path.stat().st_size
        if (compile_cache_path is not None and compile_cache_path.is_file())
        else 0
    )

    pca = require_dino_pca(cfg.pca_path)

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
            encoder: Any = ProcessIsolatedFP8Encoder(
                manifest=manifest,
                cfg=cfg,
                device=backend_name,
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

    compile_cache_pushed = False

    def _maybe_push_compile_cache(async_push: bool = True) -> None:
        nonlocal compile_cache_pushed
        if (
            compile_cache_pushed
            or not sync_enabled
            or compile_cache_path is None
            or compile_cache_name is None
            or not compile_cache_path.is_file()
            or not hasattr(uploader, "push_state_artifact")
        ):
            return
        cur_size = compile_cache_path.stat().st_size
        if cur_size <= 0 or (pulled_compile_cache and cur_size <= prev_compile_cache_size):
            compile_cache_pushed = True
            return
        compile_cache_pushed = True
        if async_push:
            threading.Thread(
                target=uploader.push_state_artifact,
                args=(compile_cache_path, compile_cache_name),
                kwargs={"gzip_compress": False},
                name="push-inductor-cache",
                daemon=True,
            ).start()
        else:
            uploader.push_state_artifact(
                compile_cache_path, compile_cache_name, gzip_compress=False
            )

    flush_tail = (
        cfg.runtime.flush_tail_on_shutdown
        if flush_tail_on_shutdown is None
        else flush_tail_on_shutdown
    )

    stop_event = threading.Event()
    active_pool_stop: list[threading.Event] = []
    prev_sigint = None
    prev_sigterm = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    prev_switch_interval = sys.getswitchinterval()
    if prev_switch_interval > 0.001:
        sys.setswitchinterval(0.001)

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.warning("Received signal %d — stopping ingestion gracefully...", signum)
        stop_event.set()
        for ev in list(active_pool_stop):
            ev.set()

    if in_main_thread:
        prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

    pools_to_run = ["base", "golden"] if pool == "both" else [pool]
    uploaded_reports: list[UploadedShardReport] = []
    total_enc_512 = 0
    total_enc_1024 = 0
    peak_vram = 0.0

    # Completed remote archives waiting to be committed atomically with the next uploaded shard
    pending_archives: list[tuple[str, str, str]] = []
    archive_lock = threading.Lock()

    def _on_archive_finished(c_pool: str, c_source: str, c_archive: str) -> None:
        with archive_lock:
            pending_archives.append((c_pool, c_source, c_archive))

    def _pop_completed_archives() -> list[tuple[str, str, str]]:
        with archive_lock:
            out = list(pending_archives)
            pending_archives.clear()
            return out

    shard_target_bytes = cfg.runtime.shard_target_mb * 1024 * 1024
    shard_max_bytes = cfg.runtime.shard_max_mb * 1024 * 1024
    max_l512 = int(cfg.raw["dataset_mix"]["base_pool"]["max_text_len"])
    max_l1024 = int(cfg.raw["dataset_mix"]["golden_pool"]["max_text_len"])

    try:
        with PipelineStateDB(cfg.state_db_path) as state_db:
            worker = _AsyncUploadWorker(
                cfg,
                state_db,
                uploader,
                uploaded_reports,
                sync_state=sync_enabled,
                upload_workers=cfg.runtime.upload_workers,
            )
            meta_part_idx = state_db.next_metadata_part_index()

            def _enqueue_shard(acc: _ShardAccumulator) -> None:
                nonlocal meta_part_idx
                if not acc.samples:
                    return
                shard_name, raw_samples, eff_seed = acc.pop_raw_samples(
                    shuffle_seed=cfg.runtime.shuffle_seed
                )
                part_name = f"part_{meta_part_idx:06d}.parquet"
                meta_part_idx += 1
                job = ShardUploadJob(
                    packed=None,
                    metadata_part_name=part_name,
                    metadata_parquet_bytes=b"",
                    completed_archives=_pop_completed_archives(),
                    raw_samples=raw_samples,
                    shard_name=shard_name,
                    pool=acc.pool,
                    resolution_tier=acc.resolution_tier,
                    shuffle_seed=eff_seed,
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

                        accs: dict[int, _ShardAccumulator] = {
                            r: _ShardAccumulator(
                                pool=cur_pool,
                                resolution_tier=r,
                                start_shard_idx=state_db.next_shard_index(cur_pool, r),
                            )
                            for r in resolutions
                        }

                        # Construct zero-disk source stream
                        pool_stop_event = threading.Event()
                        active_pool_stop[:] = [pool_stop_event]
                        tok_factory: Callable[[], Any] | None = (
                            encoder.clone_tokenizer if hasattr(encoder, "clone_tokenizer") else None
                        )
                        if stream_override is not None:
                            stream: Any = stream_override
                        elif synthetic_samples is not None:
                            syn_res = 1024 if cur_pool == "golden" else 512
                            stream = generate_synthetic_stream(
                                pool=cur_pool,
                                count=synthetic_samples,
                                resolution=syn_res,
                                seed=cfg.runtime.shuffle_seed,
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
                            )
                            stream = interleave_weighted_sources(
                                iters,
                                weights,
                                seed=cfg.runtime.shuffle_seed,
                                prefetch_per_source=cfg.runtime.prefetch_per_source,
                                stop_event=pool_stop_event,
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
                        is_pipelined_enc = hasattr(encoder, "submit_batch") and hasattr(
                            encoder, "collect_batch"
                        )
                        max_gpu_in_flight = (
                            max(1, int(getattr(encoder, "max_in_flight", 2)))
                            if is_pipelined_enc
                            else 1
                        )
                        use_pinned_staging = bool(
                            is_unified_enc
                            and getattr(encoder, "device", "cpu") == "cuda"
                            and torch.cuda.is_available()
                        )
                        assembler = _BatchAssembler(
                            producer=producer,
                            get_target_bs=_get_target_bs,
                            max_buffered_rgb_items=cfg.runtime.max_buffered_rgb_items,
                            stop_event=stop_event,
                            flush_tail_on_shutdown=flush_tail,
                            use_pinned=use_pinned_staging,
                            tokenizer_factory=tok_factory if is_unified_enc else None,
                            pad_to_max_len=bool(
                                is_unified_enc
                                and (
                                    getattr(encoder, "_lm_compiled", None) is not None
                                    or getattr(encoder, "backend", None) == "xla"
                                )
                            ),
                            pool_name=cur_pool,
                            ready_queue_size=3,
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
                        pending_gpu: deque[tuple[_ReadyBatch, Any]] = deque()
                        eof_seen = False
                        seen_compiled_shapes: set[tuple[int, int, int]] = set()
                        compile_cache_saved_live = False

                        def _record_encoded_batch(
                            done_ready: _ReadyBatch,
                            encoded_list: list[Any],
                            _post_worker: _PostProcessWorker = post_worker,
                            _cur_pool: str = cur_pool,
                            _base_512: int = total_enc_512,
                            _base_1024: int = total_enc_1024,
                            _assembler: _BatchAssembler = assembler,
                            _producer: _PrefetchProducer = producer,
                            _seen_shapes: set[tuple[int, int, int]] = seen_compiled_shapes,
                        ) -> None:
                            nonlocal pool_enc_512, pool_enc_1024, last_prog_t
                            nonlocal last_prog_count, win_gpu_s
                            batch_n = len(done_ready.items)
                            if batch_n > 0:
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
                                    "(inst=%.1f img/s, avg=%.2f img/s, gpu=%.0f%%) | "
                                    "ready_q=%d/%d prefetch_q=%d/%d in_flight=%d "
                                    "buf_rgb=%d shards=%d",
                                    _cur_pool,
                                    cur_512,
                                    cur_1024,
                                    win_imgs / win_s,
                                    total_enc / elapsed_s,
                                    gpu_pct,
                                    _assembler.ready_queue.qsize(),
                                    _assembler.ready_queue.maxsize,
                                    _producer.queue.qsize(),
                                    _producer.queue.maxsize,
                                    _producer.in_flight_count,
                                    _assembler.buffered_rgb_count,
                                    len(uploaded_reports),
                                )
                                last_prog_t = now_t
                                last_prog_count = total_enc
                                win_gpu_s = 0.0

                        try:
                            if is_pipelined_enc:
                                while True:
                                    worker.check_error()
                                    post_worker.check_error()
                                    assembler.check_error()
                                    producer.check_error()
                                    if stop_event.is_set() and not flush_tail:
                                        break

                                    while (not eof_seen) and len(pending_gpu) < max_gpu_in_flight:
                                        try:
                                            if not pending_gpu:
                                                ready = assembler.ready_queue.get(timeout=0.25)
                                            else:
                                                ready = assembler.ready_queue.get_nowait()
                                        except queue.Empty:
                                            break
                                        if ready is None:
                                            assembler.check_error()
                                            producer.check_error()
                                            eof_seen = True
                                            break
                                        t_sub_0 = time.monotonic()
                                        try:
                                            handle = encoder.submit_batch(
                                                rgb_batch_u8=ready.rgb_arr,
                                                prompts=ready.prompts,
                                                resolution_tier=ready.res_tier,
                                                max_text_len=ready.max_text_len,
                                            )
                                        finally:
                                            assembler.release_batch_buffer(ready)
                                        win_gpu_s += time.monotonic() - t_sub_0
                                        pending_gpu.append((ready, handle))

                                    if not pending_gpu:
                                        if eof_seen:
                                            break
                                        continue

                                    done_ready, done_handle = pending_gpu.popleft()
                                    t_col_0 = time.monotonic()
                                    encoded_list = encoder.collect_batch(done_handle)
                                    win_gpu_s += time.monotonic() - t_col_0
                                    _record_encoded_batch(done_ready, encoded_list)
                                    if (
                                        not compile_cache_saved_live
                                        and compile_cache_path is not None
                                        and len(seen_compiled_shapes) >= (8 * len(resolutions))
                                        and (not pulled_compile_cache or 1024 in resolutions)
                                        and hasattr(encoder, "save_compile_cache")
                                    ):
                                        compile_cache_saved_live = True
                                        if encoder.save_compile_cache():
                                            _maybe_push_compile_cache(async_push=True)
                            else:
                                while True:
                                    worker.check_error()
                                    post_worker.check_error()
                                    assembler.check_error()
                                    producer.check_error()
                                    try:
                                        ready = assembler.ready_queue.get(timeout=0.25)
                                    except queue.Empty:
                                        if stop_event.is_set() and not flush_tail:
                                            break
                                        continue
                                    if ready is None:
                                        assembler.check_error()
                                        producer.check_error()
                                        break

                                    t_gpu_0 = time.monotonic()
                                    try:
                                        if is_unified_enc:
                                            encoded_list = encoder.encode_batch(
                                                rgb_batch_u8=ready.rgb_arr,
                                                prompts=ready.prompts,
                                                resolution_tier=ready.res_tier,
                                                max_text_len=ready.max_text_len,
                                                pinned_rgb_tensor=ready.pinned_tensor,
                                                pretokenized=ready.pretokenized,
                                            )
                                        else:
                                            encoded_list = encoder.encode_batch(
                                                rgb_batch_u8=ready.rgb_arr,
                                                prompts=ready.prompts,
                                                resolution_tier=ready.res_tier,
                                                max_text_len=ready.max_text_len,
                                            )
                                    finally:
                                        assembler.release_batch_buffer(ready)
                                    win_gpu_s += time.monotonic() - t_gpu_0
                                    _record_encoded_batch(ready, encoded_list)
                                    if (
                                        not compile_cache_saved_live
                                        and compile_cache_path is not None
                                        and not pulled_compile_cache
                                        and len(seen_compiled_shapes) >= 8
                                    ):
                                        compile_cache_saved_live = True
                                        if save_torch_compile_cache(compile_cache_path):
                                            _maybe_push_compile_cache(async_push=True)
                        except BaseException:
                            pool_had_error = True
                            raise
                        finally:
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
                    # Wait for all active uploads in Queue(maxsize=upload_workers) to complete
                    try:
                        worker.join_and_close()
                    except DailyUploadLimitReachedError:
                        hit_daily_limit = True
                        raise
                    finally:
                        if sync_enabled and (worker.has_unpushed_commits() or hit_daily_limit):
                            logger.info(
                                "Pushing final atomic state.db backup "
                                "(unpushed_shards=%d, daily_limit=%s, interrupted=%s)...",
                                worker.unpushed_shard_count(),
                                hit_daily_limit,
                                stop_event.is_set(),
                            )
                            try:
                                worker.flush_remote_state(force=hit_daily_limit)
                            except Exception as push_exc:
                                logger.error("Final push_remote_state failed: %s", push_exc)
                                if not hit_daily_limit and not stop_event.is_set():
                                    raise
            except DailyUploadLimitReachedError:
                raise
    finally:
        sys.setswitchinterval(prev_switch_interval)
        if in_main_thread:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        if hasattr(encoder, "peak_vram_gb"):
            peak_vram = float(encoder.peak_vram_gb())
        if owns_encoder and compile_cache_path is not None and not compile_cache_pushed:
            if not hasattr(encoder, "save_compile_cache"):
                save_torch_compile_cache(compile_cache_path)
        if owns_encoder and hasattr(encoder, "close"):
            peak_vram = max(peak_vram, float(encoder.close()))
        if owns_encoder and compile_cache_path is not None and not compile_cache_pushed:
            _maybe_push_compile_cache(async_push=False)

    return PipelineRunSummary(
        pool=pool,
        samples_encoded_512=total_enc_512,
        samples_encoded_1024=total_enc_1024,
        uploaded_shards=uploaded_reports,
        peak_vram_gb=peak_vram,
        elapsed_sec=time.monotonic() - t0,
        interrupted=stop_event.is_set(),
    )
