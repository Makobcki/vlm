"""Zero-Disk HTTP Range streaming (`ResumableHTTPStream`) and 2026 HF dataset source adapters."""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import http.client
import io
import json
import logging
import math
import os
import queue
import random
import re
import tarfile
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
import urllib3
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download, hf_hub_url
from PIL import Image

from .bucketing import decode_and_validate_image
from .config import FilterConfig, HttpStreamConfig, PipelineConfig
from .filtering import (
    BooruGlobalStats,
    BooruRecord,
    filter_booru_records,
    normalize_booru_rating,
)
from .state import PipelineStateDB
from .text_format import format_booru_prompt, format_vlm_caption, make_token_counter

logger = logging.getLogger(__name__)

_IMAGE_EXTS = (".webp", ".jpg", ".jpeg", ".png", ".bmp")
_BOORU_ALLOWED_EXTS = tuple(ext.lstrip(".") for ext in _IMAGE_EXTS)
_VALID_BOORU_RATINGS = ("g", "s", "q", "e", "general", "sensitive", "questionable", "explicit")
_DANBOORU_WANTED_COLS = (
    "id",
    "created_at",
    "score",
    "fav_count",
    "rating",
    "image_width",
    "image_height",
    "file_size",
    "file_ext",
    "is_deleted",
    "is_banned",
    "tag_string_general",
    "tag_string_character",
    "tag_string_copyright",
    "tag_string_artist",
    "tag_string_meta",
)
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


class ResumableHTTPStream(io.RawIOBase):
    """Forward-only in-memory HTTP Range stream with automatic reconnect and URL re-resolution.

    Reads remote files (such as Hugging Face `.tar` shards) in 64-256 KB chunks strictly in RAM,
    tracking `self.pos`. On any network interruption, timeout, incomplete read, or HTTP 429/5xx,
    applies exponential backoff, re-resolves the URL via `url_resolver` (refreshing expired signed
    CDN/Xet redirect links), and resumes with `Range: bytes={self.pos}-` verifying `206`.
    """

    def __init__(
        self,
        url_or_resolver: str | Callable[[], str],
        headers: dict[str, str] | None = None,
        chunk_size: int = 131_072,
        timeout: float = 30.0,
        max_retries: int = 8,
        backoff_base: float = 1.0,
        backoff_max: float = 60.0,
        session: requests.Session | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__()
        self._url_resolver: Callable[[], str] = (
            url_or_resolver if callable(url_or_resolver) else (lambda: str(url_or_resolver))
        )
        self._base_headers = dict(headers or {})
        if not any(k.lower() == "accept-encoding" for k in self._base_headers):
            self._base_headers["Accept-Encoding"] = "identity"
        self.chunk_size = max(16_384, int(chunk_size))
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base = float(backoff_base)
        self.backoff_max = float(backoff_max)
        self._owns_session = session is None
        self._session = session or requests.Session()
        self._sleep = sleep_fn

        self.pos: int = 0
        self.total_size: int | None = None
        self.retries_performed: int = 0
        self._resp: requests.Response | None = None
        self._iter: Iterator[bytes] | None = None
        self._buf = bytearray()
        self._buf_pos: int = 0
        self._eof = False

    def readable(self) -> bool:
        """Stream is readable."""
        return True

    def seekable(self) -> bool:
        """Forward-only stream (compatible with tarfile mode='r|')."""
        return False

    def _close_response(self) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
        self._resp = None
        self._iter = None

    def close(self) -> None:
        """Close active HTTP response and owned session."""
        self._close_response()
        if self._owns_session:
            try:
                self._session.close()
            except Exception:
                pass
        super().close()

    def _parse_total_size(self, resp: requests.Response) -> None:
        if self.total_size is not None:
            return
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            tail = cr.rsplit("/", 1)[-1].strip()
            if tail.isdigit():
                self.total_size = int(tail)
                return
        if resp.status_code == 200:
            cl = resp.headers.get("Content-Length", "")
            if cl.isdigit():
                self.total_size = int(cl)

    def _open_stream_at_pos(self) -> None:
        """Open (or reopen) the HTTP connection starting at exact byte offset `self.pos`."""
        self._close_response()
        url = self._url_resolver()
        req_headers = dict(self._base_headers)
        if self.pos > 0:
            req_headers["Range"] = f"bytes={self.pos}-"

        resp = self._session.get(
            url,
            headers=req_headers,
            stream=True,
            timeout=self.timeout,
            allow_redirects=True,
        )

        if resp.status_code == 416 and self.pos > 0:
            # Range not satisfiable: reached exact EOF
            resp.close()
            self._eof = True
            return

        if resp.status_code in _RETRYABLE_STATUS:
            code = resp.status_code
            resp.close()
            raise requests.HTTPError(f"Retryable HTTP status {code} at pos={self.pos}")

        if self.pos > 0 and resp.status_code != 206:
            code = resp.status_code
            resp.close()
            raise requests.HTTPError(
                f"Expected HTTP 206 Partial Content for Range bytes={self.pos}-, got {code}"
            )

        if self.pos == 0 and resp.status_code not in (200, 206):
            code = resp.status_code
            resp.close()
            raise requests.HTTPError(f"Unexpected HTTP status {code} for {url}")

        self._parse_total_size(resp)
        self._resp = resp
        self._iter = resp.iter_content(chunk_size=self.chunk_size)

    def _backoff_sleep(self, attempt: int) -> None:
        delay = min(self.backoff_max, self.backoff_base * (2 ** (attempt - 1)))
        self._sleep(delay)

    def _fill_buffer(self) -> bool:
        """Fetch next non-empty chunk into `self._buf` with automatic Range-resume on failures."""
        if self._eof:
            return False

        attempt = 0
        while True:
            try:
                if self._iter is None:
                    self._open_stream_at_pos()
                    if self._eof:
                        return False
                assert self._iter is not None
                for chunk in self._iter:
                    if chunk:
                        if self._buf_pos >= len(self._buf):
                            self._buf.clear()
                            self._buf_pos = 0
                        self._buf.extend(chunk)
                        return True
                # Iterator exhausted: verify whether full Content-Length was received
                if self.total_size is not None and self.pos < self.total_size:
                    raise requests.exceptions.ChunkedEncodingError(
                        f"Premature EOF at {self.pos}/{self.total_size} bytes"
                    )
                self._eof = True
                self._close_response()
                return False
            except (
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.HTTPError,
                urllib3.exceptions.HTTPError,
                http.client.IncompleteRead,
                OSError,
            ) as exc:
                self._close_response()
                attempt += 1
                if attempt > self.max_retries:
                    raise ConnectionError(
                        f"ResumableHTTPStream failed at byte {self.pos} after "
                        f"{self.max_retries} retries: {exc}"
                    ) from exc
                self.retries_performed += 1
                logger.warning(
                    "HTTP stream interrupted at byte %d (retry %d/%d): %s",
                    self.pos,
                    attempt,
                    self.max_retries,
                    exc,
                )
                self._backoff_sleep(attempt)

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        """Read up to `len(b)` bytes into buffer `b`, advancing `self.pos`."""
        if self.closed:
            raise ValueError("I/O operation on closed ResumableHTTPStream.")
        avail = len(self._buf) - self._buf_pos
        if avail <= 0:
            if not self._fill_buffer():
                return 0
            avail = len(self._buf) - self._buf_pos
        n = min(len(b), avail)
        end = self._buf_pos + n
        b[:n] = self._buf[self._buf_pos : end]
        self._buf_pos = end
        if self._buf_pos >= len(self._buf):
            self._buf.clear()
            self._buf_pos = 0
        self.pos += n
        return n


def _build_transient_stream_errors() -> tuple[type[BaseException], ...]:
    """Collect transient network/transport error types across requests, urllib3, and httpx."""
    errs: list[type[BaseException]] = [
        requests.exceptions.RequestException,
        urllib3.exceptions.HTTPError,
        http.client.IncompleteRead,
        OSError,
        EOFError,
    ]
    for mod_name in ("httpx", "httpx2"):
        try:
            mod = __import__(mod_name)
            http_err = getattr(mod, "HTTPError", None)
            if isinstance(http_err, type) and issubclass(http_err, BaseException):
                errs.append(http_err)
        except Exception:
            continue
    return tuple(errs)


_TRANSIENT_STREAM_ERRORS = _build_transient_stream_errors()


def _retry_http_op(
    fn: Callable[[], Any],
    http_cfg: HttpStreamConfig,
    op_label: str,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Execute a transient-prone HF Hub / HTTP call with exponential backoff retries."""
    max_retries = max(0, int(http_cfg.max_retries))
    attempt = 0
    while True:
        try:
            return fn()
        except _TRANSIENT_STREAM_ERRORS as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            delay = min(
                float(http_cfg.backoff_max_sec),
                float(http_cfg.backoff_base_sec) * (2 ** (attempt - 1)),
            )
            logger.warning(
                "%s failed (retry %d/%d): %s; retrying in %.1fs...",
                op_label,
                attempt,
                max_retries,
                exc,
                delay,
            )
            sleep_fn(delay)


def open_hf_resumable_stream(
    repo_id: str,
    filename: str,
    hf_token: str | None,
    http_cfg: HttpStreamConfig,
) -> ResumableHTTPStream:
    """Create a `ResumableHTTPStream` backed by Hugging Face Hub dataset file URL."""
    headers: dict[str, str] = {}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    def _resolve() -> str:
        return hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")

    return ResumableHTTPStream(
        url_or_resolver=_resolve,
        headers=headers,
        chunk_size=http_cfg.chunk_size_bytes,
        timeout=http_cfg.timeout_sec,
        max_retries=http_cfg.max_retries,
        backoff_base=http_cfg.backoff_base_sec,
        backoff_max=http_cfg.backoff_max_sec,
    )


@dataclass
class RawStreamSample:
    """Single validated raw image + metadata held briefly in RAM before micro-batch encoding."""

    sample_uid: str
    orig_id: str
    source: str
    pool: str
    raw_bytes: bytes
    width: int
    height: int
    rating: str
    year: int
    quality_tag: str
    original_caption: str
    formatted_caption_512: str
    formatted_caption_1024: str = ""
    archive_name: str = ""
    format_fn_512: Callable[[Callable[[str], int]], str] | None = None
    format_fn_1024: Callable[[Callable[[str], int]], str] | None = None


def _extract_year(ts: Any) -> int:
    if ts is None:
        return 0
    if isinstance(ts, datetime):
        return int(ts.year)
    s = str(ts).strip()
    if len(s) >= 4 and s[:4].isdigit():
        return int(s[:4])
    return 0


def _split_tag_field(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [str(t).strip() for t in val if str(t).strip()]
    return [t.strip() for t in str(val).split() if t.strip()]


def _and_mask(current: pa.Array | None, cond: pa.Array) -> pa.Array:
    """Combine boolean Arrow filter masks safely."""
    return cond if current is None else pc.and_(current, cond)


def select_danbooru_buckets(
    num_buckets: int,
    seed: int = 42,
    exclude: set[int] | None = None,
) -> list[int]:
    """Select deterministic Danbooru2026 `.tar` bucket IDs (`post_id % 1000`, 0..999)."""
    excl = exclude or set()
    pool = [b for b in range(1000) if b not in excl]
    rng = random.Random(seed)
    rng.shuffle(pool)
    return sorted(pool[: max(0, min(num_buckets, len(pool)))])


def _buckets_cache_tag(buckets: list[int]) -> str:
    """Stable short cache suffix identifying an exact bucket subset."""
    joined = ",".join(str(b) for b in sorted(buckets))
    digest = hashlib.sha1(joined.encode("ascii")).hexdigest()[:8]
    return f"b{len(buckets)}_{digest}"


def _filter_danbooru_table_vectorized(
    table: pa.Table,
    *,
    min_short_side: int | None = None,
    min_file_bytes: int | None = None,
    max_aspect_ratio: float | None = None,
    min_score: int | None = None,
    target_buckets: set[int] | list[int] | tuple[int, ...] | None = None,
) -> pa.Table:
    """Filter a Danbooru row-group Table vectorized in PyArrow before Python conversion.

    Preserves ALL booru ratings (g, s, q, e) — zero censorship policy.
    When `target_buckets` is set, restricts rows to `id % 1000 in target_buckets` so every
    opened `.tar` archive receives 100% of its valid posts.
    """
    if table.num_rows == 0:
        return table

    col_names = set(table.column_names)
    mask: pa.Array | None = None

    if "id" in col_names:
        id_col = table.column("id")
        mask = _and_mask(mask, pc.is_valid(id_col))
        if target_buckets is not None:
            norm_buckets = sorted({int(b) % 1000 for b in target_buckets})
            if not norm_buckets:
                return table.slice(0, 0)
            id_i64 = pc.cast(id_col, pa.int64())
            non_neg = pc.fill_null(pc.greater_equal(id_i64, 0), False)
            id_filled = pc.fill_null(id_i64, 0)
            # Compute `id % 1000` using divide/multiply/subtract for older PyArrow compatibility
            # (Colab versions lack `pc.remainder` / `pc.modulo`).
            bucket_arr = pc.subtract(id_filled, pc.multiply(pc.divide(id_filled, 1000), 1000))
            bucket_ok = pc.is_in(bucket_arr, value_set=pa.array(norm_buckets, type=pa.int64()))
            mask = _and_mask(mask, pc.and_(non_neg, pc.fill_null(bucket_ok, False)))

    for flag_col in ("is_deleted", "is_banned"):
        if flag_col in col_names:
            flags = pc.fill_null(pc.cast(table.column(flag_col), pa.bool_()), False)
            mask = _and_mask(mask, pc.invert(flags))

    if "file_ext" in col_names:
        ext_lower = pc.utf8_ltrim(
            pc.utf8_lower(pc.cast(table.column("file_ext"), pa.string())),
            characters=".",
        )
        ext_ok = pc.is_in(ext_lower, value_set=pa.array(_BOORU_ALLOWED_EXTS, type=pa.string()))
        mask = _and_mask(mask, pc.fill_null(ext_ok, False))

    if "rating" in col_names:
        rating_lower = pc.fill_null(
            pc.utf8_lower(pc.cast(table.column("rating"), pa.string())),
            "g",
        )
        rating_ok = pc.is_in(
            rating_lower,
            value_set=pa.array(_VALID_BOORU_RATINGS, type=pa.string()),
        )
        mask = _and_mask(mask, pc.fill_null(rating_ok, False))

    if "image_width" in col_names and "image_height" in col_names:
        w = pc.fill_null(pc.cast(table.column("image_width"), pa.int64()), 0)
        h = pc.fill_null(pc.cast(table.column("image_height"), pa.int64()), 0)
        geo_ok = pc.and_(pc.greater(w, 0), pc.greater(h, 0))
        if min_short_side is not None and min_short_side > 0:
            geo_ok = pc.and_(
                geo_ok,
                pc.and_(
                    pc.greater_equal(w, int(min_short_side)),
                    pc.greater_equal(h, int(min_short_side)),
                ),
            )
        if max_aspect_ratio is not None and max_aspect_ratio > 0:
            wf = pc.cast(w, pa.float64())
            hf = pc.cast(h, pa.float64())
            ar = float(max_aspect_ratio)
            ar_ok = pc.and_(
                pc.less_equal(wf, pc.multiply(hf, ar)),
                pc.less_equal(hf, pc.multiply(wf, ar)),
            )
            geo_ok = pc.and_(geo_ok, ar_ok)
        mask = _and_mask(mask, pc.fill_null(geo_ok, False))

    if "file_size" in col_names and min_file_bytes is not None and min_file_bytes > 0:
        fs = pc.fill_null(pc.cast(table.column("file_size"), pa.int64()), 0)
        mask = _and_mask(mask, pc.greater_equal(fs, int(min_file_bytes)))

    if "score" in col_names and min_score is not None:
        sc = pc.fill_null(pc.cast(table.column("score"), pa.int64()), 0)
        mask = _and_mask(mask, pc.greater_equal(sc, int(min_score)))

    if mask is None:
        return table
    return table.filter(mask)


def _local_parquet_compression() -> str:
    """Choose fast scratch compression (`lz4` -> `snappy`) for ephemeral local Parquet indexes."""
    for codec in ("lz4", "snappy"):
        try:
            if pa.Codec.is_available(codec):
                return codec
        except Exception:
            continue
    return "snappy"


def _fast_split_tags(raw: Any) -> list[str]:
    """Fast path for space-separated tag strings before falling back to `_split_tag_field`."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return raw.split() if raw else []
    return _split_tag_field(raw)


_DANBOORU_RATING_LUT: dict[str, str] = {
    "g": "general",
    "general": "general",
    "s": "sensitive",
    "sensitive": "sensitive",
    "safe": "sensitive",
    "q": "questionable",
    "questionable": "questionable",
    "e": "explicit",
    "explicit": "explicit",
}
_YANDERE_RATING_LUT: dict[str, str] = {
    "g": "general",
    "general": "general",
    "s": "general",
    "sensitive": "general",
    "safe": "general",
    "q": "questionable",
    "questionable": "questionable",
    "e": "explicit",
    "explicit": "explicit",
}


def _fast_normalize_rating(raw: Any, is_yandere: bool) -> str:
    """Fast O(1) rating normalization matching `normalize_booru_rating`."""
    if not raw:
        return "general"
    lut = _YANDERE_RATING_LUT if is_yandere else _DANBOORU_RATING_LUT
    val = lut.get(raw)
    if val is not None:
        return val
    return normalize_booru_rating(str(raw), source="yandere2026" if is_yandere else "danbooru2026")


def build_danbooru_index_parquet(
    parquet_path: Path,
    index_output_path: Path,
    *,
    min_short_side: int | None = None,
    min_file_bytes: int | None = None,
    max_aspect_ratio: float | None = None,
    min_score: int | None = None,
    target_buckets: set[int] | list[int] | tuple[int, ...] | None = None,
    max_candidates: int | None = None,
) -> Path:
    """Stream `posts-snapshot.parquet` row-group by row-group and save a lightweight index.

    Applies vectorized `pyarrow.compute` filtering across parallel worker threads with a bounded
    in-flight row-group window before writing via `ParquetWriter` (`lz4`/`snappy`), keeping peak
    RAM bounded while saturating multi-core CPUs.
    When `target_buckets` is set, ALWAYS scans all row-groups so the selected `.tar` buckets
    receive 100% of their valid posts (preventing low hit-rate streaming).
    """
    pf = pq.ParquetFile(parquet_path)
    col_names = set(pf.schema_arrow.names)
    present = [c for c in _DANBOORU_WANTED_COLS if c in col_names]
    compression = _local_parquet_compression()

    index_output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = index_output_path.with_suffix(".parquet.tmp")
    tmp_path.unlink(missing_ok=True)

    writer: pq.ParquetWriter | None = None
    total_rows_read = 0
    written_rows = 0
    num_rgs = pf.metadata.num_row_groups
    schema_out: pa.Schema | None = None
    effective_cap = None if target_buckets is not None else max_candidates
    n_workers = min(8, max(1, os.cpu_count() or 4), max(1, num_rgs))

    def _read_and_filter_rg(rg_idx: int, local_pf: pq.ParquetFile) -> tuple[int, pa.Table]:
        table = local_pf.read_row_group(rg_idx, columns=present)
        n_raw = table.num_rows
        filtered = _filter_danbooru_table_vectorized(
            table,
            min_short_side=min_short_side,
            min_file_bytes=min_file_bytes,
            max_aspect_ratio=max_aspect_ratio,
            min_score=min_score,
            target_buckets=target_buckets,
        )
        del table
        return n_raw, filtered

    try:
        if n_workers <= 1 or num_rgs <= 2:
            for rg_idx in range(num_rgs):
                n_raw, filtered = _read_and_filter_rg(rg_idx, pf)
                total_rows_read += n_raw
                if schema_out is None:
                    schema_out = filtered.schema
                if effective_cap is not None and written_rows + filtered.num_rows > effective_cap:
                    filtered = filtered.slice(0, max(0, effective_cap - written_rows))
                if filtered.num_rows > 0:
                    if writer is None:
                        writer = pq.ParquetWriter(
                            tmp_path, filtered.schema, compression=compression
                        )
                    writer.write_table(filtered)
                    written_rows += filtered.num_rows
                del filtered
                if effective_cap is not None and written_rows >= effective_cap:
                    logger.info(
                        "Reached max_candidates=%d after row-group %d/%d (scanned %d rows); "
                        "stopping early.",
                        effective_cap,
                        rg_idx + 1,
                        num_rgs,
                        total_rows_read,
                    )
                    break
        else:
            tls = threading.local()

            def _worker_rg(rg_idx: int) -> tuple[int, pa.Table]:
                w_pf = getattr(tls, "pf", None)
                if w_pf is None:
                    w_pf = pq.ParquetFile(parquet_path)
                    tls.pf = w_pf
                return _read_and_filter_rg(rg_idx, w_pf)

            window = n_workers * 2
            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="danbooru-idx") as ex:
                pending: list[tuple[int, Any]] = []
                next_rg = 0
                while next_rg < num_rgs and len(pending) < window:
                    pending.append((next_rg, ex.submit(_worker_rg, next_rg)))
                    next_rg += 1

                while pending:
                    rg_idx, fut = pending.pop(0)
                    n_raw, filtered = fut.result()
                    total_rows_read += n_raw
                    if schema_out is None:
                        schema_out = filtered.schema
                    if (
                        effective_cap is not None
                        and written_rows + filtered.num_rows > effective_cap
                    ):
                        filtered = filtered.slice(0, max(0, effective_cap - written_rows))
                    if filtered.num_rows > 0:
                        if writer is None:
                            writer = pq.ParquetWriter(
                                tmp_path, filtered.schema, compression=compression
                            )
                        writer.write_table(filtered)
                        written_rows += filtered.num_rows
                    del filtered

                    if effective_cap is not None and written_rows >= effective_cap:
                        logger.info(
                            "Reached max_candidates=%d after row-group %d/%d (scanned %d rows); "
                            "stopping early.",
                            effective_cap,
                            rg_idx + 1,
                            num_rgs,
                            total_rows_read,
                        )
                        for _, rem_fut in pending:
                            rem_fut.cancel()
                        break

                    if next_rg < num_rgs:
                        pending.append((next_rg, ex.submit(_worker_rg, next_rg)))
                        next_rg += 1

        if writer is None:
            empty_schema = schema_out or pa.schema([pf.schema_arrow.field(c) for c in present])
            empty_tbl = empty_schema.empty_table()
            writer = pq.ParquetWriter(tmp_path, empty_schema, compression=compression)
            writer.write_table(empty_tbl)
    finally:
        if writer is not None:
            writer.close()

    tmp_path.replace(index_output_path)
    logger.info(
        "Saved Danbooru filtered index to %s (%d kept / %d scanned rows, %d row-groups, codec=%s).",
        index_output_path,
        written_rows,
        total_rows_read,
        num_rgs,
        compression,
    )
    return index_output_path


_DANBOORU_STATS_TAG_COLS = (
    "tag_string_general",
    "tag_string_character",
    "tag_string_copyright",
    "tag_string_artist",
    "tag_string_meta",
)
_DANBOORU_STATS_COLS = (
    "created_at",
    "score",
    "fav_count",
    *_DANBOORU_STATS_TAG_COLS,
)


def _danbooru_stats_fingerprint(index_path: Path, filter_cfg: FilterConfig) -> str:
    """Stable cache fingerprint tying global stats to index row count + filter settings.

    Uses Parquet footer metadata (`num_rows`) instead of file mtime/size so a stats cache synced
    from Google Drive stays valid across ephemeral Colab runtimes and codec changes.
    """
    num_rows = int(pq.ParquetFile(index_path).metadata.num_rows)
    payload = {
        "num_rows": num_rows,
        "min_freq": int(filter_cfg.min_artist_character_freq),
        "blacklist": sorted({t.strip().lower() for t in filter_cfg.technical_blacklist if t}),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def compute_danbooru_global_stats(
    index_parquet_path: Path,
    filter_cfg: FilterConfig,
    cache_path: Path | None = None,
) -> BooruGlobalStats:
    """Compute global artist/character tag frequencies and per-year ranking quantiles once.

    Streams ``index_parquet_path`` row-group by row-group across parallel worker threads with
    vectorized PyArrow blacklist filtering so full-index (~8M+ rows) stats run fast and stay well
    bounded in RAM.
    """
    fingerprint = _danbooru_stats_fingerprint(index_parquet_path, filter_cfg)
    if cache_path is not None and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fingerprint:
                stats = BooruGlobalStats(
                    keep_artists=set(cached.get("keep_artists", [])),
                    keep_characters=set(cached.get("keep_characters", [])),
                    year_quantiles={
                        int(k): [float(v) for v in vals]
                        for k, vals in cached.get("year_quantiles", {}).items()
                    },
                    total_clean_rows=int(cached.get("total_clean_rows", 0)),
                )
                logger.info(
                    "Reusing cached global Danbooru stats %s (rows=%d, artists=%d, chars=%d, "
                    "years=%d)",
                    cache_path,
                    stats.total_clean_rows,
                    len(stats.keep_artists),
                    len(stats.keep_characters),
                    len(stats.year_quantiles),
                )
                return stats
        except Exception as exc:
            logger.warning(
                "Failed to load cached Danbooru stats %s (%s); recomputing.",
                cache_path,
                exc,
            )

    pf = pq.ParquetFile(index_parquet_path)
    col_names = set(pf.schema_arrow.names)
    present = [c for c in _DANBOORU_STATS_COLS if c in col_names]
    present_tag_cols = [c for c in _DANBOORU_STATS_TAG_COLS if c in col_names]
    num_rgs = pf.metadata.num_row_groups

    blacklist = sorted({t.strip().lower() for t in filter_cfg.technical_blacklist if t.strip()})
    blacklist_set = set(blacklist)
    blacklist_regex = (
        r"(?:^|\s)(?:" + "|".join(re.escape(t) for t in blacklist) + r")(?:$|\s)"
        if blacklist
        else None
    )

    def _scan_rg(
        rg_idx: int, local_pf: pq.ParquetFile
    ) -> tuple[int, Counter[str], Counter[str], dict[int, np.ndarray]]:
        table = local_pf.read_row_group(rg_idx, columns=present)
        if table.num_rows == 0:
            return 0, Counter(), Counter(), {}

        if blacklist_regex is not None and present_tag_cols:
            bl_mask: pa.Array | None = None
            non_str_tag_cols: list[str] = []
            for tc in present_tag_cols:
                col = table.column(tc)
                if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
                    hit = pc.fill_null(
                        pc.match_substring_regex(col, blacklist_regex, ignore_case=True),
                        False,
                    )
                    bl_mask = hit if bl_mask is None else pc.or_(bl_mask, hit)
                else:
                    non_str_tag_cols.append(tc)

            if non_str_tag_cols:
                row_hits = [False] * table.num_rows
                for tc in non_str_tag_cols:
                    for i, raw_val in enumerate(table.column(tc).to_pylist()):
                        if row_hits[i]:
                            continue
                        if any(t.lower() in blacklist_set for t in _split_tag_field(raw_val)):
                            row_hits[i] = True
                py_hit = pa.array(row_hits, type=pa.bool_())
                bl_mask = py_hit if bl_mask is None else pc.or_(bl_mask, py_hit)

            if bl_mask is not None:
                table = table.filter(pc.invert(bl_mask))

        n_rows = table.num_rows
        if n_rows == 0:
            return 0, Counter(), Counter(), {}

        local_artists: Counter[str] = Counter()
        local_chars: Counter[str] = Counter()

        if "tag_string_artist" in col_names:
            art_col = table.column("tag_string_artist")
            if pa.types.is_string(art_col.type) or pa.types.is_large_string(art_col.type):
                art_vals = art_col.to_pylist()
                local_artists.update(" ".join(s for s in art_vals if s).split())
            else:
                for raw_val in art_col.to_pylist():
                    local_artists.update(_split_tag_field(raw_val))

        if "tag_string_character" in col_names:
            ch_col = table.column("tag_string_character")
            if pa.types.is_string(ch_col.type) or pa.types.is_large_string(ch_col.type):
                ch_vals = ch_col.to_pylist()
                local_chars.update(" ".join(s for s in ch_vals if s).split())
            else:
                for raw_val in ch_col.to_pylist():
                    local_chars.update(_split_tag_field(raw_val))

        if "fav_count" in col_names:
            fav_arr = pc.fill_null(pc.cast(table.column("fav_count"), pa.int64(), safe=False), 0)
        else:
            fav_arr = pa.array([0] * n_rows, type=pa.int64())

        if "score" in col_names:
            score_arr = pc.fill_null(pc.cast(table.column("score"), pa.int64(), safe=False), 0)
        else:
            score_arr = pa.array([0] * n_rows, type=pa.int64())

        metric_arr = pc.if_else(pc.greater(fav_arr, 0), fav_arr, score_arr)
        metric_np = metric_arr.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

        if "created_at" in col_names:
            c_col = table.column("created_at")
            if pa.types.is_timestamp(c_col.type) or pa.types.is_date(c_col.type):
                y_arr = pc.fill_null(pc.cast(pc.year(c_col), pa.int32(), safe=False), 0)
                years_np = y_arr.to_numpy(zero_copy_only=False)
            else:
                years_np = np.fromiter(
                    (_extract_year(v) for v in c_col.to_pylist()),
                    dtype=np.int32,
                    count=n_rows,
                )
        else:
            years_np = np.zeros(n_rows, dtype=np.int32)

        local_years: dict[int, np.ndarray] = {}
        for y_val in np.unique(years_np):
            local_years[int(y_val)] = metric_np[years_np == y_val]

        del table
        return n_rows, local_artists, local_chars, local_years

    artist_counts: Counter[str] = Counter()
    char_counts: Counter[str] = Counter()
    year_chunks: dict[int, list[np.ndarray]] = defaultdict(list)
    total_clean = 0

    n_workers = min(8, max(1, os.cpu_count() or 4), max(1, num_rgs))
    if n_workers <= 1 or num_rgs <= 2:
        for rg_idx in range(num_rgs):
            n_r, la, lc, ly = _scan_rg(rg_idx, pf)
            total_clean += n_r
            artist_counts.update(la)
            char_counts.update(lc)
            for y_val, arr in ly.items():
                year_chunks[y_val].append(arr)
    else:
        tls = threading.local()

        def _worker_scan(
            rg_idx: int,
        ) -> tuple[int, Counter[str], Counter[str], dict[int, np.ndarray]]:
            w_pf = getattr(tls, "pf", None)
            if w_pf is None:
                w_pf = pq.ParquetFile(index_parquet_path)
                tls.pf = w_pf
            return _scan_rg(rg_idx, w_pf)

        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="danbooru-stats") as ex:
            for n_r, la, lc, ly in ex.map(_worker_scan, range(num_rgs)):
                total_clean += n_r
                artist_counts.update(la)
                char_counts.update(lc)
                for y_val, arr in ly.items():
                    year_chunks[y_val].append(arr)

    min_freq = int(filter_cfg.min_artist_character_freq)
    keep_artists = {t for t, c in artist_counts.items() if c >= min_freq}
    keep_characters = {t for t, c in char_counts.items() if c >= min_freq}

    year_quantiles: dict[int, list[float]] = {}
    q_grid = np.linspace(0.0, 1.0, 1001)
    for y_val, chunks in sorted(year_chunks.items()):
        vals = np.concatenate(chunks)
        if vals.size == 0:
            continue
        if vals.size <= 1001:
            year_quantiles[y_val] = np.sort(vals).astype(float).tolist()
        else:
            year_quantiles[y_val] = np.quantile(vals, q_grid).astype(float).tolist()

    stats = BooruGlobalStats(
        keep_artists=keep_artists,
        keep_characters=keep_characters,
        year_quantiles=year_quantiles,
        total_clean_rows=total_clean,
    )
    logger.info(
        "Computed global Danbooru stats over %d tech-clean rows: artists(>=%d)=%d, "
        "characters(>=%d)=%d, years=%d",
        total_clean,
        min_freq,
        len(keep_artists),
        min_freq,
        len(keep_characters),
        len(year_quantiles),
    )

    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_cache = cache_path.with_suffix(".json.tmp")
            payload = {
                "fingerprint": fingerprint,
                "total_clean_rows": total_clean,
                "keep_artists": sorted(keep_artists),
                "keep_characters": sorted(keep_characters),
                "year_quantiles": {str(k): v for k, v in year_quantiles.items()},
            }
            tmp_cache.write_text(json.dumps(payload), encoding="utf-8")
            tmp_cache.replace(cache_path)
        except Exception as exc:
            logger.warning("Failed to write Danbooru global stats cache %s: %s", cache_path, exc)

    return stats


def _danbooru_table_to_records(
    filtered: pa.Table,
    present: list[str],
    source_name: str,
) -> list[BooruRecord]:
    """Convert a filtered Danbooru PyArrow table into `BooruRecord` objects quickly."""
    n = filtered.num_rows
    if n == 0:
        return []
    cols = {c: filtered.column(c).to_pylist() for c in present}
    ids = cols["id"]
    ratings = cols.get("rating")
    created = cols.get("created_at")
    scores = cols.get("score")
    favs = cols.get("fav_count")
    widths = cols.get("image_width")
    heights = cols.get("image_height")
    sizes = cols.get("file_size")
    t_gen = cols.get("tag_string_general")
    t_char = cols.get("tag_string_character")
    t_copy = cols.get("tag_string_copyright")
    t_art = cols.get("tag_string_artist")
    t_meta = cols.get("tag_string_meta")

    if created is not None:
        c_col = filtered.column("created_at")
        if pa.types.is_timestamp(c_col.type) or pa.types.is_date(c_col.type):
            years_list = pc.fill_null(
                pc.cast(pc.year(c_col), pa.int32(), safe=False), 0
            ).to_pylist()
        else:
            years_list = [_extract_year(v) for v in created]
    else:
        years_list = [0] * n

    out: list[BooruRecord] = []
    append = out.append
    for i in range(n):
        pid = ids[i]
        if pid is None:
            continue
        append(
            BooruRecord(
                post_id=int(pid),
                source=source_name,
                rating=_fast_normalize_rating(
                    ratings[i] if ratings is not None else "g", is_yandere=False
                ),
                year=int(years_list[i]),
                score=int((scores[i] if scores is not None else 0) or 0),
                fav_count=int((favs[i] if favs is not None else 0) or 0),
                width=int((widths[i] if widths is not None else 0) or 0),
                height=int((heights[i] if heights is not None else 0) or 0),
                file_size=int((sizes[i] if sizes is not None else 0) or 0),
                tags_general=_fast_split_tags(t_gen[i] if t_gen is not None else None),
                tags_character=_fast_split_tags(t_char[i] if t_char is not None else None),
                tags_copyright=_fast_split_tags(t_copy[i] if t_copy is not None else None),
                tags_artist=_fast_split_tags(t_art[i] if t_art is not None else None),
                tags_meta=_fast_split_tags(t_meta[i] if t_meta is not None else None),
            )
        )
    return out


def load_booru_parquet_records(
    parquet_path: Path,
    source_name: str,
    max_rows: int | None = None,
    *,
    min_short_side: int | None = None,
    min_file_bytes: int | None = None,
    max_aspect_ratio: float | None = None,
    min_score: int | None = None,
    target_buckets: set[int] | list[int] | tuple[int, ...] | None = None,
    index_output_path: Path | None = None,
) -> list[BooruRecord]:
    """Parse Danbooru2026 (`posts-snapshot.parquet`) or Yandere2026 (`metadata.parquet`).

    For Danbooru, reads strictly row-group by row-group (in parallel when streaming) and applies
    vectorized `pyarrow.compute` filtering BEFORE converting surviving rows into `BooruRecord`s.
    For Yandere, extracts only the needed fields directly from the Arrow `extra` struct without
    materializing full 30-key Python dicts per row.
    """
    pf = pq.ParquetFile(parquet_path)
    col_names = set(pf.schema_arrow.names)
    is_yandere = "extra" in col_names and "image_id" in col_names

    records: list[BooruRecord] = []
    if is_yandere:
        needed = ["image_id", "image_created_at", "extra"]
        extra_field = pf.schema_arrow.field("extra")
        extra_is_struct = pa.types.is_struct(extra_field.type)
        struct_names = (
            {extra_field.type[i].name for i in range(extra_field.type.num_fields)}
            if extra_is_struct
            else set()
        )

        def _struct_col_pylist(ext_arr: pa.Array, name: str, n_rows: int) -> list[Any]:
            if name in struct_names:
                return pc.struct_field(ext_arr, name).to_pylist()
            return [None] * n_rows

        append_rec = records.append
        for batch in pf.iter_batches(batch_size=32_768, columns=needed):
            n_rows = batch.num_rows
            if n_rows == 0:
                continue
            ids = batch.column("image_id").to_pylist()
            c_col = batch.column("image_created_at")
            if pa.types.is_timestamp(c_col.type) or pa.types.is_date(c_col.type):
                years = pc.fill_null(pc.cast(pc.year(c_col), pa.int32(), safe=False), 0).to_pylist()
            else:
                years = [_extract_year(v) for v in c_col.to_pylist()]

            ext_col = batch.column("extra")
            if extra_is_struct:
                ext_valid = pc.is_valid(ext_col).to_pylist()
                ratings = _struct_col_pylist(ext_col, "rating", n_rows)
                scores = _struct_col_pylist(ext_col, "score", n_rows)
                favs = _struct_col_pylist(ext_col, "fav_count", n_rows)
                widths = _struct_col_pylist(ext_col, "width", n_rows)
                heights = _struct_col_pylist(ext_col, "height", n_rows)
                sizes = _struct_col_pylist(ext_col, "file_size", n_rows)
                t_all_col = _struct_col_pylist(ext_col, "tags", n_rows)
                t_char_col = _struct_col_pylist(ext_col, "tags_character", n_rows)
                t_copy_col = _struct_col_pylist(ext_col, "tags_copyright", n_rows)
                t_art_col = _struct_col_pylist(ext_col, "tags_artist", n_rows)
                for i in range(n_rows):
                    img_id = ids[i]
                    if img_id is None or not ext_valid[i]:
                        continue
                    tags_all = _fast_split_tags(t_all_col[i])
                    tags_char = _fast_split_tags(t_char_col[i])
                    tags_copy = _fast_split_tags(t_copy_col[i])
                    tags_art = _fast_split_tags(t_art_col[i])
                    if tags_char or tags_copy or tags_art:
                        special = set(tags_char)
                        if tags_copy:
                            special.update(tags_copy)
                        if tags_art:
                            special.update(tags_art)
                        tags_gen = [t for t in tags_all if t not in special]
                    else:
                        tags_gen = tags_all
                    sc = int(scores[i] or 0)
                    fv = int(favs[i] or sc or 0)
                    append_rec(
                        BooruRecord(
                            post_id=int(img_id),
                            source=source_name,
                            rating=_fast_normalize_rating(ratings[i], is_yandere=True),
                            year=int(years[i]),
                            score=sc,
                            fav_count=fv,
                            width=int(widths[i] or 0),
                            height=int(heights[i] or 0),
                            file_size=int(sizes[i] or 0),
                            tags_general=tags_gen,
                            tags_character=tags_char,
                            tags_copyright=tags_copy,
                            tags_artist=tags_art,
                        )
                    )
                    if max_rows is not None and len(records) >= max_rows:
                        return records
            else:
                extras = ext_col.to_pylist()
                for i in range(n_rows):
                    img_id = ids[i]
                    ext = extras[i]
                    if ext is None or img_id is None:
                        continue
                    tags_all = _fast_split_tags(ext.get("tags"))
                    tags_char = _fast_split_tags(ext.get("tags_character"))
                    tags_copy = _fast_split_tags(ext.get("tags_copyright"))
                    tags_art = _fast_split_tags(ext.get("tags_artist"))
                    if tags_char or tags_copy or tags_art:
                        special = set(tags_char)
                        if tags_copy:
                            special.update(tags_copy)
                        if tags_art:
                            special.update(tags_art)
                        tags_gen = [t for t in tags_all if t not in special]
                    else:
                        tags_gen = tags_all
                    append_rec(
                        BooruRecord(
                            post_id=int(img_id),
                            source=source_name,
                            rating=_fast_normalize_rating(ext.get("rating"), is_yandere=True),
                            year=int(years[i]),
                            score=int(ext.get("score") or 0),
                            fav_count=int(ext.get("fav_count") or ext.get("score") or 0),
                            width=int(ext.get("width") or 0),
                            height=int(ext.get("height") or 0),
                            file_size=int(ext.get("file_size") or 0),
                            tags_general=tags_gen,
                            tags_character=tags_char,
                            tags_copyright=tags_copy,
                            tags_artist=tags_art,
                        )
                    )
                    if max_rows is not None and len(records) >= max_rows:
                        return records
        return records

    present = [c for c in _DANBOORU_WANTED_COLS if c in col_names]
    num_rgs = pf.metadata.num_row_groups
    compression = _local_parquet_compression()

    # Fast parallel read + vectorized filter path when streaming bucket batches (no disk write).
    if index_output_path is None and max_rows is None and num_rgs > 2:
        n_workers = min(8, max(1, os.cpu_count() or 4), num_rgs)
        tls = threading.local()

        def _worker_load_rg(rg_idx: int) -> list[BooruRecord]:
            w_pf = getattr(tls, "pf", None)
            if w_pf is None:
                w_pf = pq.ParquetFile(parquet_path)
                tls.pf = w_pf
            table = w_pf.read_row_group(rg_idx, columns=present)
            filtered = _filter_danbooru_table_vectorized(
                table,
                min_short_side=min_short_side,
                min_file_bytes=min_file_bytes,
                max_aspect_ratio=max_aspect_ratio,
                min_score=min_score,
                target_buckets=target_buckets,
            )
            del table
            return _danbooru_table_to_records(filtered, present, source_name)

        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="danbooru-load") as ex:
            for chunk in ex.map(_worker_load_rg, range(num_rgs)):
                if chunk:
                    records.extend(chunk)
        return records

    writer: pq.ParquetWriter | None = None
    tmp_index_path: Path | None = None
    if index_output_path is not None:
        index_output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_index_path = index_output_path.with_suffix(".parquet.tmp")
        tmp_index_path.unlink(missing_ok=True)

    schema_out: pa.Schema | None = None
    try:
        for rg_idx in range(num_rgs):
            table = pf.read_row_group(rg_idx, columns=present)
            if schema_out is None:
                schema_out = table.schema

            filtered = _filter_danbooru_table_vectorized(
                table,
                min_short_side=min_short_side,
                min_file_bytes=min_file_bytes,
                max_aspect_ratio=max_aspect_ratio,
                min_score=min_score,
                target_buckets=target_buckets,
            )
            del table

            if max_rows is not None and len(records) + filtered.num_rows > max_rows:
                filtered = filtered.slice(0, max(0, max_rows - len(records)))

            if filtered.num_rows == 0:
                continue

            if tmp_index_path is not None:
                if writer is None:
                    writer = pq.ParquetWriter(
                        tmp_index_path, filtered.schema, compression=compression
                    )
                writer.write_table(filtered)

            records.extend(_danbooru_table_to_records(filtered, present, source_name))
            del filtered

            if max_rows is not None and len(records) >= max_rows:
                break

        if tmp_index_path is not None and writer is None:
            empty_schema = schema_out or pa.schema([pf.schema_arrow.field(c) for c in present])
            writer = pq.ParquetWriter(tmp_index_path, empty_schema, compression=compression)
            writer.write_table(empty_schema.empty_table())
    finally:
        if writer is not None:
            writer.close()

    if tmp_index_path is not None and index_output_path is not None:
        tmp_index_path.replace(index_output_path)

    return records


def _update_stream_stats(
    stats_out: dict[str, Any] | None,
    base_scanned: int,
    base_matched: int,
    base_yielded: int,
    scanned: int,
    matched: int,
    yielded: int,
) -> None:
    """Update cumulative hit-rate counters in `stats_out` without double-counting."""
    if stats_out is None:
        return
    tot_s = base_scanned + scanned
    tot_m = base_matched + matched
    tot_y = base_yielded + yielded
    stats_out["scanned_members"] = tot_s
    stats_out["matched_members"] = tot_m
    stats_out["yielded_members"] = tot_y
    stats_out["hit_rate"] = (tot_m / tot_s) if tot_s > 0 else 0.0


def _make_booru_formatter(
    rec: BooruRecord,
    max_tokens: int,
    seed: int,
    source_name: str,
    pid: int,
) -> Callable[[Callable[[str], int]], str]:
    """Create a deferred booru prompt formatter capturing immutable sample values."""

    def _format(tok_counter: Callable[[str], int]) -> str:
        sample_rng = random.Random(hash((seed, source_name, pid)))
        return format_booru_prompt(rec, max_tokens, sample_rng, tok_counter)

    return _format


def _make_vlm_formatter(
    caption: str,
    max_tokens: int,
    cliche_strip_prob: float,
    seed: int,
    source_name: str,
    item_key: tuple[str, ...],
) -> Callable[[Callable[[str], int]], str]:
    """Create a deferred VLM caption formatter capturing immutable sample values."""

    def _format(tok_counter: Callable[[str], int]) -> str:
        sample_rng = random.Random(hash((seed, source_name, *item_key)))
        return format_vlm_caption(
            caption,
            max_tokens=max_tokens,
            rng=sample_rng,
            cliche_strip_prob=cliche_strip_prob,
            token_counter=tok_counter,
        )

    return _format


def _stream_booru_bucket_archive(
    repo_id: str,
    tar_rel: str,
    bucket: int,
    wanted_map: dict[int, BooruRecord],
    source_name: str,
    pool: str,
    cfg: PipelineConfig,
    min_short_side: int,
    max_text_len_512: int,
    max_text_len_1024: int,
    tok_counter: Callable[[str], int],
    seed: int,
    stats_out: dict[str, Any] | None = None,
    miss_warn_interval: int = 1000,
    defer_formatting: bool = False,
    defer_decode: bool = False,
    state_db: PipelineStateDB | None = None,
    require_1024: bool = False,
    stop_event: threading.Event | None = None,
) -> Iterator[RawStreamSample]:
    """Stream one booru `.tar` archive with per-archive hit-rate & consecutive-miss logging."""
    scanned = 0
    matched = 0
    yielded = 0
    consecutive_misses = 0
    next_warn_at = miss_warn_interval
    base_scanned = int(stats_out.get("scanned_members", 0)) if stats_out is not None else 0
    base_matched = int(stats_out.get("matched_members", 0)) if stats_out is not None else 0
    base_yielded = int(stats_out.get("yielded_members", 0)) if stats_out is not None else 0

    logger.info(
        "Opening %s archive %s (bucket=%04d, wanted=%d posts)...",
        source_name,
        tar_rel,
        bucket,
        len(wanted_map),
    )
    if stats_out is not None:
        stats_out["archives_opened"] = int(stats_out.get("archives_opened", 0)) + 1

    tar_bufsize = max(65_536, int(cfg.http_stream.chunk_size_bytes))
    try:
        with open_hf_resumable_stream(
            repo_id=repo_id,
            filename=tar_rel,
            hf_token=cfg.env.hf_token,
            http_cfg=cfg.http_stream,
        ) as http_stream:
            with tarfile.open(fileobj=http_stream, mode="r|", bufsize=tar_bufsize) as tf:
                for member in tf:
                    if stop_event is not None and stop_event.is_set():
                        break
                    if not member.isfile():
                        continue
                    scanned += 1
                    stem = Path(member.name).stem
                    if not stem.isdigit():
                        consecutive_misses += 1
                        _update_stream_stats(
                            stats_out,
                            base_scanned,
                            base_matched,
                            base_yielded,
                            scanned,
                            matched,
                            yielded,
                        )
                        continue
                    pid = int(stem)
                    rec = wanted_map.get(pid)
                    if rec is None:
                        consecutive_misses += 1
                        _update_stream_stats(
                            stats_out,
                            base_scanned,
                            base_matched,
                            base_yielded,
                            scanned,
                            matched,
                            yielded,
                        )
                        if consecutive_misses >= next_warn_at:
                            logger.warning(
                                "Source %s archive %s: %d consecutive skipped files "
                                "(scanned=%d, matched=%d, wanted=%d). "
                                "Check bucket/index alignment!",
                                source_name,
                                tar_rel,
                                consecutive_misses,
                                scanned,
                                matched,
                                len(wanted_map),
                            )
                            next_warn_at += miss_warn_interval
                        continue

                    matched += 1
                    consecutive_misses = 0
                    next_warn_at = miss_warn_interval

                    sample_uid = f"{pool}:{source_name}:{pid}"
                    if state_db is not None and state_db.is_sample_complete(
                        sample_uid, require_1024=require_1024
                    ):
                        _update_stream_stats(
                            stats_out,
                            base_scanned,
                            base_matched,
                            base_yielded,
                            scanned,
                            matched,
                            yielded,
                        )
                        continue

                    fobj = tf.extractfile(member)
                    if fobj is None:
                        _update_stream_stats(
                            stats_out,
                            base_scanned,
                            base_matched,
                            base_yielded,
                            scanned,
                            matched,
                            yielded,
                        )
                        continue
                    raw_bytes = fobj.read()
                    if defer_decode:
                        if len(raw_bytes) < cfg.filters.min_file_bytes:
                            _update_stream_stats(
                                stats_out,
                                base_scanned,
                                base_matched,
                                base_yielded,
                                scanned,
                                matched,
                                yielded,
                            )
                            continue
                        sample_w = int(rec.width)
                        sample_h = int(rec.height)
                    else:
                        img, check = decode_and_validate_image(
                            raw_bytes=raw_bytes,
                            min_short_side=min_short_side,
                            min_file_bytes=cfg.filters.min_file_bytes,
                            max_aspect_ratio=cfg.filters.max_aspect_ratio,
                        )
                        if img is None:
                            _update_stream_stats(
                                stats_out,
                                base_scanned,
                                base_matched,
                                base_yielded,
                                scanned,
                                matched,
                                yielded,
                            )
                            continue
                        img.close()
                        sample_w = check.width
                        sample_h = check.height

                    yielded += 1
                    _update_stream_stats(
                        stats_out,
                        base_scanned,
                        base_matched,
                        base_yielded,
                        scanned,
                        matched,
                        yielded,
                    )
                    orig_cap = ", ".join(rec.tags_general + rec.tags_character + rec.tags_artist)
                    if defer_formatting:
                        fmt_512 = ""
                        fmt_1024 = ""
                        fn_512: Callable[[Callable[[str], int]], str] | None = (
                            _make_booru_formatter(rec, max_text_len_512, seed, source_name, pid)
                        )
                        fn_1024: Callable[[Callable[[str], int]], str] | None = (
                            _make_booru_formatter(rec, max_text_len_1024, seed, source_name, pid)
                            if pool == "golden"
                            else None
                        )
                    else:
                        sample_rng = random.Random(hash((seed, source_name, pid)))
                        fmt_512 = format_booru_prompt(
                            rec, max_text_len_512, sample_rng, tok_counter
                        )
                        fmt_1024 = (
                            format_booru_prompt(
                                rec,
                                max_text_len_1024,
                                random.Random(hash((seed, source_name, pid))),
                                tok_counter,
                            )
                            if pool == "golden"
                            else ""
                        )
                        fn_512 = None
                        fn_1024 = None
                    yield RawStreamSample(
                        sample_uid=sample_uid,
                        orig_id=str(pid),
                        source=source_name,
                        pool=pool,
                        raw_bytes=raw_bytes,
                        width=sample_w,
                        height=sample_h,
                        rating=rec.rating,
                        year=rec.year,
                        quality_tag=rec.quality_tag,
                        original_caption=orig_cap,
                        formatted_caption_512=fmt_512,
                        formatted_caption_1024=fmt_1024,
                        archive_name=tar_rel,
                        format_fn_512=fn_512,
                        format_fn_1024=fn_1024,
                    )
    finally:
        _update_stream_stats(
            stats_out,
            base_scanned,
            base_matched,
            base_yielded,
            scanned,
            matched,
            yielded,
        )
        hit_rate = (matched / scanned) if scanned > 0 else 0.0
        logger.info(
            "Finished %s archive %s: scanned=%d matched=%d yielded=%d hit_rate=%.1f%%",
            source_name,
            tar_rel,
            scanned,
            matched,
            yielded,
            hit_rate * 100.0,
        )


def stream_booru_tar_source(
    repo_id: str,
    metadata_file: str,
    tar_pattern: str,
    source_name: str,
    pool: str,
    cfg: PipelineConfig,
    min_short_side: int,
    max_text_len_512: int,
    max_text_len_1024: int,
    priority_years: tuple[int, int],
    min_percentile: float,
    target_count: int,
    state_db: PipelineStateDB | None = None,
    on_archive_finished: Callable[[str, str, str], None] | None = None,
    tokenizer: Any | None = None,
    seed: int = 42,
    max_candidates: int | None = None,
    target_buckets: list[int] | tuple[int, ...] | None = None,
    bucket_batch_size: int = 25,
    stats_out: dict[str, Any] | None = None,
    defer_formatting: bool = False,
    defer_decode: bool = False,
    archive_workers: int = 1,
    stop_event: threading.Event | None = None,
    uploader: Any | None = None,
) -> Iterator[RawStreamSample]:
    """Filter cached Parquet metadata aligned to `.tar` buckets, then HTTP-stream (`mode='r|'`).

    For Danbooru2026 (`post_id % 1000` buckets 0000..0999):
      - **Limited mode** (`target_buckets` or `max_candidates`): chooses a small set of `.tar`
        buckets first, scans ALL row-groups of `posts-snapshot.parquet` vectorized via PyArrow,
        and keeps 100% of valid posts for those chosen buckets so opened `.tar` archives achieve
        high hit-rate (~40-70% in base pool) instead of discarding >99% of entries.
      - **Full mode** (`max_candidates=None` and `target_buckets=None`): builds/reuses the full
        lightweight `pipeline_state/danbooru_index_<pool>.parquet` row-group by row-group, then
        loads and streams uncompleted buckets in bounded batches of `bucket_batch_size` to avoid
        5+ GB RAM spikes.
    """
    completed = state_db.get_completed_archives(pool, source_name) if state_db else set()
    completed_buckets = {b for b in range(1000) if tar_pattern.format(bucket=b) in completed}
    tok_counter = make_token_counter(tokenizer)
    is_danbooru = "danbooru" in source_name.lower() or "posts-snapshot" in metadata_file.lower()

    if is_danbooru:
        if target_buckets is not None:
            chosen_buckets: list[int] | None = sorted(
                {int(b) % 1000 for b in target_buckets if (int(b) % 1000) not in completed_buckets}
            )
        elif max_candidates is not None:
            # Each Danbooru2026 bucket holds ~1/1000 of the dataset (~3.5k-8k valid posts).
            est_valid_per_bucket = 3500
            num_buckets = max(1, min(1000, math.ceil(max_candidates / est_valid_per_bucket)))
            chosen_buckets = select_danbooru_buckets(
                num_buckets=num_buckets,
                seed=seed,
                exclude=completed_buckets,
            )
        else:
            chosen_buckets = None

        full_index_path = cfg.env.state_dir / f"danbooru_index_{pool}.parquet"
        if chosen_buckets is not None:
            scoped_index_path = (
                cfg.env.state_dir
                / f"danbooru_index_{pool}_{_buckets_cache_tag(chosen_buckets)}.parquet"
            )
        else:
            scoped_index_path = full_index_path

        if full_index_path.is_file() and full_index_path.stat().st_size > 0:
            index_to_load = full_index_path
            logger.info("Reusing cached %s full index %s", source_name, index_to_load)
        elif (
            chosen_buckets is not None
            and scoped_index_path.is_file()
            and scoped_index_path.stat().st_size > 0
        ):
            index_to_load = scoped_index_path
            logger.info(
                "Reusing cached %s bucket-aligned index %s (%d buckets)",
                source_name,
                index_to_load,
                len(chosen_buckets),
            )
        else:
            meta_local = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=metadata_file,
                    repo_type="dataset",
                    token=cfg.env.hf_token,
                )
            )
            logger.info(
                "Building bucket-aligned %s index from %s (buckets=%s)...",
                source_name,
                meta_local,
                f"{len(chosen_buckets)} selected" if chosen_buckets is not None else "all 1000",
            )
            index_to_load = build_danbooru_index_parquet(
                parquet_path=meta_local,
                index_output_path=scoped_index_path,
                min_short_side=min_short_side,
                min_file_bytes=cfg.filters.min_file_bytes,
                max_aspect_ratio=cfg.filters.max_aspect_ratio,
                target_buckets=chosen_buckets,
            )

        rng = random.Random(seed)
        if chosen_buckets is not None:
            pending_buckets = list(chosen_buckets)
            rng.shuffle(pending_buckets)
        else:
            # Shuffle all 1000 buckets deterministically by seed before excluding completed ones
            # so resume order stays strictly deterministic across restarts.
            all_buckets = list(range(1000))
            rng.shuffle(all_buckets)
            pending_buckets = [b for b in all_buckets if b not in completed_buckets]

        # Compute (or reuse cached) global artist/character frequencies & per-year percentiles
        # once over the entire Danbooru index so reading only a subset of buckets never shrinks
        # artist/character vocabularies or skews per-year quality thresholds.
        stats_cache_path = index_to_load.with_name(f"{index_to_load.stem}_global_stats.json")
        remote_stats_name = f"{stats_cache_path.name}.gz"
        pulled_remote_stats = False
        if (
            chosen_buckets is None
            and not stats_cache_path.is_file()
            and uploader is not None
            and hasattr(uploader, "pull_state_artifact")
        ):
            pulled_remote_stats = bool(
                uploader.pull_state_artifact(
                    remote_stats_name, stats_cache_path, gunzip=True
                )
            )
        prev_stats_mtime = (
            stats_cache_path.stat().st_mtime_ns if stats_cache_path.is_file() else -1
        )
        global_stats = compute_danbooru_global_stats(
            index_parquet_path=index_to_load,
            filter_cfg=cfg.filters,
            cache_path=stats_cache_path,
        )
        if (
            chosen_buckets is None
            and uploader is not None
            and hasattr(uploader, "push_state_artifact")
            and stats_cache_path.is_file()
            and (
                (not pulled_remote_stats)
                or stats_cache_path.stat().st_mtime_ns != prev_stats_mtime
            )
        ):
            threading.Thread(
                target=uploader.push_state_artifact,
                args=(stats_cache_path, remote_stats_name),
                kwargs={"gzip_compress": True},
                name="push-danbooru-stats",
                daemon=True,
            ).start()

        already_done = (
            state_db.get_source_counts(pool).get(source_name, 0) if state_db is not None else 0
        )
        require_1024 = pool == "golden" and bool(
            cfg.raw.get("dataset_mix", {}).get("golden_pool", {}).get("dual_encode_512", True)
        )
        remaining_quota = (
            max(0, int(target_count) - already_done) if int(target_count) > 0 else None
        )
        if remaining_quota is not None and remaining_quota <= 0:
            logger.info(
                "Source %s already reached target_count=%d (committed=%d); skipping.",
                source_name,
                target_count,
                already_done,
            )
            return
        yielded_total = 0

        step = max(1, int(bucket_batch_size))
        for start in range(0, len(pending_buckets), step):
            batch_buckets = pending_buckets[start : start + step]
            batch_records = load_booru_parquet_records(
                index_to_load,
                source_name=source_name,
                min_short_side=min_short_side,
                min_file_bytes=cfg.filters.min_file_bytes,
                max_aspect_ratio=cfg.filters.max_aspect_ratio,
                target_buckets=batch_buckets,
            )
            if not batch_records:
                logger.info(
                    "No valid %s records found for bucket batch %d..%d (%d buckets).",
                    source_name,
                    start,
                    start + len(batch_buckets),
                    len(batch_buckets),
                )
                continue

            # Keep 100% of records passing tech filters (+ 12% simple_bg cap and min_percentile)
            # inside every opened .tar archive rather than subsampling ~10% per bucket.
            selected, stats = filter_booru_records(
                records=batch_records,
                filter_cfg=cfg.filters,
                min_short_side=min_short_side,
                priority_years=priority_years,
                min_percentile=min_percentile,
                target_count=None,
                seed=seed + start,
                global_stats=global_stats,
            )
            del batch_records
            logger.info(
                "Filtered %s bucket batch (%d..%d/%d, %d buckets): %s",
                source_name,
                start + 1,
                min(start + step, len(pending_buckets)),
                len(pending_buckets),
                len(batch_buckets),
                stats,
            )

            by_bucket: dict[int, dict[int, BooruRecord]] = defaultdict(dict)
            for rec in selected:
                by_bucket[rec.post_id % 1000][rec.post_id] = rec
            del selected

            n_archive_workers = max(1, int(archive_workers))
            if n_archive_workers == 1:
                for bucket in batch_buckets:
                    wanted_map = by_bucket.get(bucket)
                    if not wanted_map:
                        continue
                    tar_rel = tar_pattern.format(bucket=bucket)
                    if tar_rel in completed:
                        logger.debug("Skipping completed archive %s for %s", tar_rel, source_name)
                        continue
                    quota_reached = False
                    try:
                        with contextlib.closing(
                            _stream_booru_bucket_archive(
                                repo_id=repo_id,
                                tar_rel=tar_rel,
                                bucket=bucket,
                                wanted_map=wanted_map,
                                source_name=source_name,
                                pool=pool,
                                cfg=cfg,
                                min_short_side=min_short_side,
                                max_text_len_512=max_text_len_512,
                                max_text_len_1024=max_text_len_1024,
                                tok_counter=tok_counter,
                                seed=seed,
                                stats_out=stats_out,
                                defer_formatting=defer_formatting,
                                defer_decode=defer_decode,
                                state_db=state_db,
                                require_1024=require_1024,
                            )
                        ) as bucket_gen:
                            for sample in bucket_gen:
                                yield sample
                                yielded_total += 1
                                if remaining_quota is not None and yielded_total >= remaining_quota:
                                    quota_reached = True
                                    break
                    except Exception as exc:
                        logger.warning(
                            "Skipping failed %s archive %s (%s: %s); archive left uncommitted.",
                            source_name,
                            tar_rel,
                            type(exc).__name__,
                            exc,
                        )
                        continue
                    if quota_reached:
                        return
                    if on_archive_finished is not None:
                        on_archive_finished(pool, source_name, tar_rel)
            else:
                active_buckets: list[int] = []
                for bucket in batch_buckets:
                    if not by_bucket.get(bucket):
                        continue
                    tar_rel = tar_pattern.format(bucket=bucket)
                    if tar_rel in completed:
                        logger.debug("Skipping completed archive %s for %s", tar_rel, source_name)
                        continue
                    active_buckets.append(bucket)

                if active_buckets:
                    worker_count = min(n_archive_workers, len(active_buckets))
                    bucket_q: queue.Queue[int] = queue.Queue()
                    for b_id in active_buckets:
                        bucket_q.put(b_id)
                    sample_q: queue.Queue[Any] = queue.Queue(maxsize=max(32, worker_count * 16))
                    batch_stop = threading.Event()
                    tok_lock = threading.Lock()
                    rem_lock = threading.Lock()
                    rem_workers = worker_count
                    batch_done_sentinel = object()
                    archive_done_tag = object()

                    def _is_batch_stopped(
                        _batch_stop: threading.Event = batch_stop,
                        _ext_stop: threading.Event | None = stop_event,
                    ) -> bool:
                        return _batch_stop.is_set() or (
                            _ext_stop is not None and _ext_stop.is_set()
                        )

                    if defer_formatting:
                        worker_tok_counter = tok_counter
                    else:

                        def _locked_tok_counter(
                            text: str,
                            _tc: Callable[[str], int] = tok_counter,
                            _lk: threading.Lock = tok_lock,
                        ) -> int:
                            with _lk:
                                return _tc(text)

                        worker_tok_counter = _locked_tok_counter

                    def _bucket_worker(
                        _by_bucket: dict[int, dict[int, BooruRecord]] = by_bucket,
                        _bucket_q: queue.Queue[int] = bucket_q,
                        _sample_q: queue.Queue[Any] = sample_q,
                        _batch_stop: threading.Event = batch_stop,
                        _rem_lock: threading.Lock = rem_lock,
                        _done_sentinel: object = batch_done_sentinel,
                        _arch_tag: object = archive_done_tag,
                        _tok_c: Callable[[str], int] = worker_tok_counter,
                    ) -> None:
                        nonlocal rem_workers
                        try:
                            while not _is_batch_stopped():
                                try:
                                    b_id = _bucket_q.get_nowait()
                                except queue.Empty:
                                    break
                                w_map = _by_bucket.get(b_id)
                                if not w_map:
                                    continue
                                t_rel = tar_pattern.format(bucket=b_id)
                                local_stats: dict[str, Any] | None = (
                                    {} if stats_out is not None else None
                                )
                                archive_ok = False
                                try:
                                    with contextlib.closing(
                                        _stream_booru_bucket_archive(
                                            repo_id=repo_id,
                                            tar_rel=t_rel,
                                            bucket=b_id,
                                            wanted_map=w_map,
                                            source_name=source_name,
                                            pool=pool,
                                            cfg=cfg,
                                            min_short_side=min_short_side,
                                            max_text_len_512=max_text_len_512,
                                            max_text_len_1024=max_text_len_1024,
                                            tok_counter=_tok_c,
                                            seed=seed,
                                            stats_out=local_stats,
                                            defer_formatting=defer_formatting,
                                            defer_decode=defer_decode,
                                            state_db=state_db,
                                            require_1024=require_1024,
                                            stop_event=_batch_stop,
                                        )
                                    ) as b_gen:
                                        for smp in b_gen:
                                            while not _is_batch_stopped():
                                                try:
                                                    _sample_q.put(smp, timeout=0.1)
                                                    break
                                                except queue.Full:
                                                    continue
                                            if _is_batch_stopped():
                                                break
                                    archive_ok = not _is_batch_stopped()
                                except Exception as exc:
                                    logger.warning(
                                        "Skipping failed %s archive %s (%s: %s); "
                                        "archive left uncommitted.",
                                        source_name,
                                        t_rel,
                                        type(exc).__name__,
                                        exc,
                                    )
                                # Enqueue completion marker AFTER all samples of this archive so
                                # on_archive_finished & stats_out only fire on the consumer thread
                                # once every sample from the archive has actually been yielded.
                                if not _is_batch_stopped():
                                    marker = (_arch_tag, t_rel, archive_ok, local_stats)
                                    while not _is_batch_stopped():
                                        try:
                                            _sample_q.put(marker, timeout=0.1)
                                            break
                                        except queue.Full:
                                            continue
                        finally:
                            with _rem_lock:
                                rem_workers -= 1
                                is_last = rem_workers == 0
                            if is_last:
                                _put_source_control(_sample_q, _done_sentinel, _is_batch_stopped)

                    workers = [
                        threading.Thread(
                            target=_bucket_worker,
                            name=f"booru-tar-{source_name}-{i}",
                            daemon=True,
                        )
                        for i in range(worker_count)
                    ]
                    for w_t in workers:
                        w_t.start()
                    try:
                        while not _is_batch_stopped():
                            try:
                                item = sample_q.get(timeout=0.1)
                            except queue.Empty:
                                continue
                            if item is batch_done_sentinel:
                                break
                            if isinstance(item, tuple) and item and item[0] is archive_done_tag:
                                _, done_rel, done_ok, done_stats = item
                                if stats_out is not None and done_stats is not None:
                                    for k in (
                                        "archives_opened",
                                        "scanned_members",
                                        "matched_members",
                                        "yielded_members",
                                    ):
                                        stats_out[k] = int(stats_out.get(k, 0)) + int(
                                            done_stats.get(k, 0)
                                        )
                                    sc = int(stats_out.get("scanned_members", 0))
                                    mc = int(stats_out.get("matched_members", 0))
                                    stats_out["hit_rate"] = (mc / sc) if sc > 0 else 0.0
                                if done_ok and on_archive_finished is not None:
                                    on_archive_finished(pool, source_name, done_rel)
                                continue
                            yield item
                            yielded_total += 1
                            if remaining_quota is not None and yielded_total >= remaining_quota:
                                batch_stop.set()
                                return
                    finally:
                        batch_stop.set()
                        while True:
                            try:
                                sample_q.get_nowait()
                            except queue.Empty:
                                break
                        deadline = time.monotonic() + 2.0
                        for w_t in workers:
                            w_t.join(timeout=max(0.0, deadline - time.monotonic()))
            del by_bucket
        return

    # Non-Danbooru booru source (e.g. Yandere2026)
    already_done = (
        state_db.get_source_counts(pool).get(source_name, 0) if state_db is not None else 0
    )
    require_1024 = pool == "golden" and bool(
        cfg.raw.get("dataset_mix", {}).get("golden_pool", {}).get("dual_encode_512", True)
    )
    remaining_quota = max(0, int(target_count) - already_done) if int(target_count) > 0 else None
    if remaining_quota is not None and remaining_quota <= 0:
        logger.info(
            "Source %s already reached target_count=%d (committed=%d); skipping.",
            source_name,
            target_count,
            already_done,
        )
        return

    meta_local = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=metadata_file,
            repo_type="dataset",
            token=cfg.env.hf_token,
        )
    )
    logger.info("Filtering %s metadata from %s...", source_name, meta_local)
    all_records = load_booru_parquet_records(
        meta_local, source_name=source_name, max_rows=max_candidates
    )
    selected, stats = filter_booru_records(
        records=all_records,
        filter_cfg=cfg.filters,
        min_short_side=min_short_side,
        priority_years=priority_years,
        min_percentile=min_percentile,
        target_count=None,
        seed=seed,
    )
    del all_records
    logger.info("Filtered %s metadata stats: %s", source_name, stats)

    by_bucket_other: dict[int, dict[int, BooruRecord]] = defaultdict(dict)
    for rec in selected:
        by_bucket_other[rec.post_id % 1000][rec.post_id] = rec
    del selected

    rng = random.Random(seed)
    bucket_keys = sorted(by_bucket_other.keys())
    rng.shuffle(bucket_keys)
    yielded_other = 0

    for bucket in bucket_keys:
        if stop_event is not None and stop_event.is_set():
            return
        tar_rel = tar_pattern.format(bucket=bucket)
        if tar_rel in completed:
            logger.debug("Skipping completed archive %s for %s", tar_rel, source_name)
            continue
        wanted_map = by_bucket_other[bucket]
        quota_reached = False
        try:
            with contextlib.closing(
                _stream_booru_bucket_archive(
                    repo_id=repo_id,
                    tar_rel=tar_rel,
                    bucket=bucket,
                    wanted_map=wanted_map,
                    source_name=source_name,
                    pool=pool,
                    cfg=cfg,
                    min_short_side=min_short_side,
                    max_text_len_512=max_text_len_512,
                    max_text_len_1024=max_text_len_1024,
                    tok_counter=tok_counter,
                    seed=seed,
                    stats_out=stats_out,
                    defer_formatting=defer_formatting,
                    defer_decode=defer_decode,
                    state_db=state_db,
                    require_1024=require_1024,
                    stop_event=stop_event,
                )
            ) as bucket_gen:
                for sample in bucket_gen:
                    yield sample
                    yielded_other += 1
                    if remaining_quota is not None and yielded_other >= remaining_quota:
                        quota_reached = True
                        break
        except Exception as exc:
            logger.warning(
                "Skipping failed %s archive %s (%s: %s); archive left uncommitted.",
                source_name,
                tar_rel,
                type(exc).__name__,
                exc,
            )
            continue
        if quota_reached or (stop_event is not None and stop_event.is_set()):
            return
        if on_archive_finished is not None:
            on_archive_finished(pool, source_name, tar_rel)


_JSON_CAPTION_KEYS = (
    "prompt",
    "caption",
    "text",
    "caption_gemini-2.5-flash-lite",
    "caption_original",
    "caption_internvl-3-8b",
    "caption_sharegpt4v-7b",
    "caption_florence-2-large",
)


def _extract_caption_from_parts(parts: dict[str, bytes]) -> str:
    if ".txt" in parts:
        return parts[".txt"].decode("utf-8", errors="ignore").strip()
    if ".json" in parts:
        try:
            meta_j = json.loads(parts[".json"].decode("utf-8", errors="ignore"))
            if isinstance(meta_j, dict):
                for key in _JSON_CAPTION_KEYS:
                    val = meta_j.get(key)
                    if val is not None:
                        text = str(val).strip()
                        if text:
                            return text
            return ""
        except Exception:
            return ""
    return ""


def _match_any_glob(path: str, patterns: str | list[str] | tuple[str, ...]) -> bool:
    if isinstance(patterns, str):
        return fnmatch.fnmatch(path, patterns)
    return any(fnmatch.fnmatch(path, pat) for pat in patterns)


def stream_hf_webdataset_tar_source(
    repo_id: str,
    tar_glob: str | list[str] | tuple[str, ...],
    source_name: str,
    pool: str,
    cfg: PipelineConfig,
    min_short_side: int,
    max_text_len_512: int,
    max_text_len_1024: int,
    state_db: PipelineStateDB | None = None,
    on_archive_finished: Callable[[str, str, str], None] | None = None,
    tokenizer: Any | None = None,
    seed: int = 42,
    defer_formatting: bool = False,
    defer_decode: bool = False,
    target_count: int | None = None,
    stop_event: threading.Event | None = None,
) -> Iterator[RawStreamSample]:
    """Zero-disk forward streaming (`tarfile mode='r|'`) of WebDataset `.tar` shards from HF Hub.

    Pairs adjacent WebDataset members sharing the same sample stem in RAM (emitting as soon as
    the key changes so memory stays O(1) per sample, never buffering an entire archive!).
    """
    already_done = (
        state_db.get_source_counts(pool).get(source_name, 0) if state_db is not None else 0
    )
    require_1024 = pool == "golden" and bool(
        cfg.raw.get("dataset_mix", {}).get("golden_pool", {}).get("dual_encode_512", True)
    )
    remaining_quota = (
        max(0, int(target_count) - already_done)
        if target_count is not None and int(target_count) > 0
        else None
    )
    if remaining_quota is not None and remaining_quota <= 0:
        logger.info(
            "Source %s already reached target_count=%d (committed=%d); skipping.",
            source_name,
            target_count,
            already_done,
        )
        return

    api = HfApi(token=cfg.env.hf_token)
    try:
        files = _retry_http_op(
            lambda: api.list_repo_files(repo_id=repo_id, repo_type="dataset"),
            cfg.http_stream,
            f"list_repo_files({repo_id})",
        )
    except Exception as exc:
        logger.error(
            "Failed to list files for %s (%s: %s); skipping source %s.",
            repo_id,
            type(exc).__name__,
            exc,
            source_name,
        )
        return
    tar_files = [f for f in files if _match_any_glob(f, tar_glob) and f.endswith(".tar")]
    rng = random.Random(seed)
    rng.shuffle(tar_files)

    completed = state_db.get_completed_archives(pool, source_name) if state_db else set()
    tok_counter = make_token_counter(tokenizer)

    def _maybe_yield_group(
        tar_rel: str, key: str, parts: dict[str, bytes]
    ) -> RawStreamSample | None:
        raw_bytes = parts.get("image")
        if not raw_bytes:
            return None
        caption = _extract_caption_from_parts(parts)
        if not caption:
            return None

        orig_id = f"{Path(tar_rel).stem}_{key.replace('/', '_')}"
        sample_uid = f"{pool}:{source_name}:{orig_id}"
        if state_db is not None and state_db.is_sample_complete(
            sample_uid, require_1024=require_1024
        ):
            return None

        if defer_decode:
            if len(raw_bytes) < cfg.filters.min_file_bytes:
                return None
            sample_w = 0
            sample_h = 0
        else:
            img, check = decode_and_validate_image(
                raw_bytes=raw_bytes,
                min_short_side=min_short_side,
                min_file_bytes=cfg.filters.min_file_bytes,
                max_aspect_ratio=cfg.filters.max_aspect_ratio,
            )
            if img is None:
                return None
            img.close()
            sample_w = check.width
            sample_h = check.height

        if defer_formatting:
            fmt_512 = ""
            fmt_1024 = ""
            prob = cfg.filters.vlm_cliche_strip_prob
            fn_512: Callable[[Callable[[str], int]], str] | None = _make_vlm_formatter(
                caption, max_text_len_512, prob, seed, source_name, (tar_rel, key)
            )
            fn_1024: Callable[[Callable[[str], int]], str] | None = (
                _make_vlm_formatter(
                    caption, max_text_len_1024, prob, seed, source_name, (tar_rel, key)
                )
                if pool == "golden"
                else None
            )
        else:
            sample_rng = random.Random(hash((seed, source_name, tar_rel, key)))
            fmt_512 = format_vlm_caption(
                caption,
                max_tokens=max_text_len_512,
                rng=sample_rng,
                cliche_strip_prob=cfg.filters.vlm_cliche_strip_prob,
                token_counter=tok_counter,
            )
            fmt_1024 = (
                format_vlm_caption(
                    caption,
                    max_tokens=max_text_len_1024,
                    rng=random.Random(hash((seed, source_name, tar_rel, key))),
                    cliche_strip_prob=cfg.filters.vlm_cliche_strip_prob,
                    token_counter=tok_counter,
                )
                if pool == "golden"
                else ""
            )
            fn_512 = None
            fn_1024 = None
        return RawStreamSample(
            sample_uid=sample_uid,
            orig_id=orig_id,
            source=source_name,
            pool=pool,
            raw_bytes=raw_bytes,
            width=sample_w,
            height=sample_h,
            rating="general",
            year=0,
            quality_tag="",
            original_caption=caption,
            formatted_caption_512=fmt_512,
            formatted_caption_1024=fmt_1024,
            archive_name=tar_rel,
            format_fn_512=fn_512,
            format_fn_1024=fn_1024,
        )

    yielded_total = 0
    for tar_rel in tar_files:
        if stop_event is not None and stop_event.is_set():
            return
        if tar_rel in completed:
            continue
        pending: dict[str, dict[str, bytes]] = {}
        quota_reached = False
        stopped_early = False
        try:
            with open_hf_resumable_stream(
                repo_id=repo_id,
                filename=tar_rel,
                hf_token=cfg.env.hf_token,
                http_cfg=cfg.http_stream,
            ) as http_stream:
                with tarfile.open(
                    fileobj=http_stream,
                    mode="r|",
                    bufsize=max(65_536, int(cfg.http_stream.chunk_size_bytes)),
                ) as tf:
                    for member in tf:
                        if stop_event is not None and stop_event.is_set():
                            stopped_early = True
                            break
                        if not member.isfile():
                            continue
                        p = Path(member.name)
                        ext = p.suffix.lower()
                        if ext not in _IMAGE_EXTS and ext not in (".txt", ".json"):
                            continue
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        key = str(p.with_suffix(""))
                        entry = pending.setdefault(key, {})
                        if ext in _IMAGE_EXTS:
                            entry["image"] = fobj.read()
                        else:
                            entry[ext] = fobj.read()

                        # Emit immediately once both image and caption arrive (O(1) RAM!)
                        if "image" in entry and (".txt" in entry or ".json" in entry):
                            parts = pending.pop(key)
                            sample = _maybe_yield_group(tar_rel, key, parts)
                            if sample is not None:
                                yield sample
                                yielded_total += 1
                                if remaining_quota is not None and yielded_total >= remaining_quota:
                                    quota_reached = True
                                    break

            if not quota_reached and not stopped_early:
                # Drain any trailing unpaired entries cleanly
                for key in list(pending.keys()):
                    if stop_event is not None and stop_event.is_set():
                        stopped_early = True
                        break
                    parts = pending.pop(key)
                    sample = _maybe_yield_group(tar_rel, key, parts)
                    if sample is not None:
                        yield sample
                        yielded_total += 1
                        if remaining_quota is not None and yielded_total >= remaining_quota:
                            quota_reached = True
                            break
        except Exception as exc:
            logger.warning(
                "Skipping failed WebDataset archive %s/%s (%s: %s); archive left uncommitted.",
                repo_id,
                tar_rel,
                type(exc).__name__,
                exc,
            )
            continue

        if quota_reached or stopped_early:
            return
        if on_archive_finished is not None:
            on_archive_finished(pool, source_name, tar_rel)


def stream_hf_parquet_image_source(
    repo_id: str,
    parquet_glob: str,
    source_name: str,
    pool: str,
    cfg: PipelineConfig,
    min_short_side: int,
    max_text_len_512: int,
    max_text_len_1024: int,
    state_db: PipelineStateDB | None = None,
    on_archive_finished: Callable[[str, str, str], None] | None = None,
    tokenizer: Any | None = None,
    seed: int = 42,
    defer_formatting: bool = False,
    defer_decode: bool = False,
    *,
    target_count: int | None = None,
    stop_event: threading.Event | None = None,
    batch_size: int = 256,
    fs_override: Any | None = None,
    pq_files_override: list[str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Iterator[RawStreamSample]:
    """Stream remote HF Parquet image-caption shards in bounded batches with retries (zero disk)."""
    already_done = (
        state_db.get_source_counts(pool).get(source_name, 0) if state_db is not None else 0
    )
    require_1024 = pool == "golden" and bool(
        cfg.raw.get("dataset_mix", {}).get("golden_pool", {}).get("dual_encode_512", True)
    )
    remaining_quota = (
        max(0, int(target_count) - already_done)
        if target_count is not None and int(target_count) > 0
        else None
    )
    if remaining_quota is not None and remaining_quota <= 0:
        logger.info(
            "Source %s already reached target_count=%d (committed=%d); skipping.",
            source_name,
            target_count,
            already_done,
        )
        return

    if pq_files_override is not None:
        pq_files = list(pq_files_override)
    else:
        api = HfApi(token=cfg.env.hf_token)
        try:
            files = _retry_http_op(
                lambda: api.list_repo_files(repo_id=repo_id, repo_type="dataset"),
                cfg.http_stream,
                f"list_repo_files({repo_id})",
                sleep_fn=sleep_fn,
            )
        except Exception as exc:
            logger.error(
                "Failed to list parquet files for %s (%s: %s); skipping source %s.",
                repo_id,
                type(exc).__name__,
                exc,
                source_name,
            )
            return
        pq_files = [f for f in files if fnmatch.fnmatch(f, parquet_glob) and f.endswith(".parquet")]
    rng = random.Random(seed)
    rng.shuffle(pq_files)

    completed = state_db.get_completed_archives(pool, source_name) if state_db else set()
    tok_counter = make_token_counter(tokenizer)
    fs = fs_override if fs_override is not None else HfFileSystem(token=cfg.env.hf_token)
    max_retries = max(0, int(cfg.http_stream.max_retries))
    iter_bs = max(1, int(batch_size))
    yielded_total = 0

    for pq_rel in pq_files:
        if stop_event is not None and stop_event.is_set():
            return
        if pq_rel in completed:
            continue
        hf_path = f"datasets/{repo_id}/{pq_rel}"
        resume_row_idx = 0
        attempt = 0
        shard_completed = False
        quota_reached = False
        stopped_early = False

        while True:
            try:
                with fs.open(hf_path, "rb") as fobj:
                    pf = pq.ParquetFile(fobj)
                    cols = set(pf.schema_arrow.names)
                    cap_col = next(
                        (c for c in ("prompt", "annotation", "caption", "text") if c in cols), None
                    )
                    id_col = next((c for c in ("booru_id", "id", "image_path") if c in cols), None)
                    if "image" not in cols or cap_col is None:
                        shard_completed = True
                        break

                    read_cols = ["image", cap_col] + ([id_col] if id_col else [])
                    row_idx = 0
                    for batch in pf.iter_batches(batch_size=iter_bs, columns=read_cols):
                        if stop_event is not None and stop_event.is_set():
                            stopped_early = True
                            break
                        batch_rows = batch.num_rows
                        if row_idx + batch_rows <= resume_row_idx:
                            row_idx += batch_rows
                            continue

                        img_list = batch.column("image").to_pylist()
                        cap_list = batch.column(cap_col).to_pylist()
                        id_list = (
                            batch.column(id_col).to_pylist() if id_col else [None] * len(img_list)
                        )
                        for img_cell, cap_val, raw_id in zip(
                            img_list, cap_list, id_list, strict=True
                        ):
                            if stop_event is not None and stop_event.is_set():
                                stopped_early = True
                                break
                            row_idx += 1
                            if row_idx <= resume_row_idx:
                                continue
                            resume_row_idx = row_idx

                            if isinstance(img_cell, dict) and img_cell.get("bytes"):
                                raw_bytes = bytes(img_cell["bytes"])
                            elif isinstance(img_cell, (bytes, bytearray)):
                                raw_bytes = bytes(img_cell)
                            else:
                                continue
                            caption = str(cap_val or "").strip()
                            if not caption:
                                continue

                            orig_id = (
                                str(raw_id)
                                if raw_id is not None
                                else f"{Path(pq_rel).stem}_{row_idx}"
                            )
                            sample_uid = f"{pool}:{source_name}:{orig_id}"
                            if state_db is not None and state_db.is_sample_complete(
                                sample_uid, require_1024=require_1024
                            ):
                                continue

                            if defer_decode:
                                if len(raw_bytes) < cfg.filters.min_file_bytes:
                                    continue
                                sample_w = 0
                                sample_h = 0
                            else:
                                img, check = decode_and_validate_image(
                                    raw_bytes=raw_bytes,
                                    min_short_side=min_short_side,
                                    min_file_bytes=cfg.filters.min_file_bytes,
                                    max_aspect_ratio=cfg.filters.max_aspect_ratio,
                                )
                                if img is None:
                                    continue
                                img.close()
                                sample_w = check.width
                                sample_h = check.height

                            if defer_formatting:
                                fmt_512 = ""
                                fmt_1024 = ""
                                prob = cfg.filters.vlm_cliche_strip_prob
                                fn_512: Callable[[Callable[[str], int]], str] | None = (
                                    _make_vlm_formatter(
                                        caption,
                                        max_text_len_512,
                                        prob,
                                        seed,
                                        source_name,
                                        (orig_id,),
                                    )
                                )
                                fn_1024: Callable[[Callable[[str], int]], str] | None = (
                                    _make_vlm_formatter(
                                        caption,
                                        max_text_len_1024,
                                        prob,
                                        seed,
                                        source_name,
                                        (orig_id,),
                                    )
                                    if pool == "golden"
                                    else None
                                )
                            else:
                                sample_rng = random.Random(hash((seed, source_name, orig_id)))
                                fmt_512 = format_vlm_caption(
                                    caption,
                                    max_tokens=max_text_len_512,
                                    rng=sample_rng,
                                    cliche_strip_prob=cfg.filters.vlm_cliche_strip_prob,
                                    token_counter=tok_counter,
                                )
                                fmt_1024 = (
                                    format_vlm_caption(
                                        caption,
                                        max_tokens=max_text_len_1024,
                                        rng=random.Random(hash((seed, source_name, orig_id))),
                                        cliche_strip_prob=cfg.filters.vlm_cliche_strip_prob,
                                        token_counter=tok_counter,
                                    )
                                    if pool == "golden"
                                    else ""
                                )
                                fn_512 = None
                                fn_1024 = None
                            yield RawStreamSample(
                                sample_uid=sample_uid,
                                orig_id=orig_id,
                                source=source_name,
                                pool=pool,
                                raw_bytes=raw_bytes,
                                width=sample_w,
                                height=sample_h,
                                rating="general",
                                year=0,
                                quality_tag="",
                                original_caption=caption,
                                formatted_caption_512=fmt_512,
                                formatted_caption_1024=fmt_1024,
                                archive_name=pq_rel,
                                format_fn_512=fn_512,
                                format_fn_1024=fn_1024,
                            )
                            yielded_total += 1
                            if remaining_quota is not None and yielded_total >= remaining_quota:
                                quota_reached = True
                                break
                        if quota_reached or stopped_early:
                            break
                shard_completed = not quota_reached and not stopped_early
                break
            except _TRANSIENT_STREAM_ERRORS as exc:
                attempt += 1
                if attempt > max_retries:
                    logger.warning(
                        "Skipping remote Parquet %s/%s after %d retries (%s: %s); "
                        "archive left uncommitted.",
                        repo_id,
                        pq_rel,
                        max_retries,
                        type(exc).__name__,
                        exc,
                    )
                    break
                delay = min(
                    float(cfg.http_stream.backoff_max_sec),
                    float(cfg.http_stream.backoff_base_sec) * (2 ** (attempt - 1)),
                )
                logger.warning(
                    "Parquet stream %s/%s interrupted at row %d (retry %d/%d): %s; "
                    "retrying in %.1fs...",
                    repo_id,
                    pq_rel,
                    resume_row_idx,
                    attempt,
                    max_retries,
                    exc,
                    delay,
                )
                if fs_override is None:
                    fs = HfFileSystem(token=cfg.env.hf_token)
                sleep_fn(delay)
            except Exception as exc:
                logger.warning(
                    "Skipping corrupt/unreadable Parquet %s/%s (%s: %s); archive left uncommitted.",
                    repo_id,
                    pq_rel,
                    type(exc).__name__,
                    exc,
                )
                break

        if quota_reached or stopped_early:
            return
        if shard_completed and on_archive_finished is not None:
            on_archive_finished(pool, source_name, pq_rel)


def generate_synthetic_stream(
    pool: str,
    count: int,
    resolution: int = 512,
    seed: int = 42,
) -> Iterator[RawStreamSample]:
    """Generate realistic multi-frequency RGB samples (>25 KB) for offline/GPU smoke tests."""
    rng = np.random.default_rng(seed)
    ratings = ("general", "sensitive", "questionable", "explicit")
    shapes = (
        (resolution, resolution),
        (int(resolution * 1.25), resolution),
        (resolution, int(resolution * 1.25)),
    )
    for i in range(count):
        h, w = shapes[i % len(shapes)]
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        phase = float(i) * 0.7
        # Multi-frequency natural-like structure (edges, shapes, textures) for realistic VAE stats
        r = 128.0 + 70.0 * np.sin(3.0 * xx + phase) * np.cos(2.0 * yy)
        g = 128.0 + 70.0 * np.cos(4.0 * yy - phase) * np.sin(2.5 * xx)
        b = 128.0 + 70.0 * np.sin(3.5 * (xx + yy) + phase)
        # Add sharp geometric patches and fine grain
        for _ in range(6):
            cy = int(rng.integers(0, h))
            cx = int(rng.integers(0, w))
            rad = int(rng.integers(max(16, h // 16), max(32, h // 4)))
            mask = ((np.arange(h)[:, None] - cy) ** 2 + (np.arange(w)[None, :] - cx) ** 2) < rad**2
            r[mask] = float(rng.uniform(20, 240))
            g[mask] = float(rng.uniform(20, 240))
            b[mask] = float(rng.uniform(20, 240))
        noise = rng.normal(0.0, 14.0, (h, w, 3))
        rgb = np.clip(np.stack([r, g, b], axis=-1) + noise, 0, 255).astype(np.uint8)

        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        raw_bytes = buf.getvalue()
        rating = ratings[i % len(ratings)]
        cap_512 = f"{rating}, 1girl, solo, anime illustration, vibrant lighting, 2026, masterpiece"
        cap_1024 = (
            f"{rating}, 1girl, solo, detailed anime illustration, dynamic pose, "
            f"soft cinematic rim light, scenic sky background, 2026, masterpiece"
        )
        yield RawStreamSample(
            sample_uid=f"{pool}:synthetic:{i}",
            orig_id=f"syn_{i:06d}",
            source="synthetic",
            pool=pool,
            raw_bytes=raw_bytes,
            width=w,
            height=h,
            rating=rating,
            year=2026,
            quality_tag="masterpiece",
            original_caption=cap_1024,
            formatted_caption_512=cap_512,
            formatted_caption_1024=cap_1024 if pool == "golden" else "",
            archive_name=f"synthetic_{i // 100:04d}.tar",
        )


def compute_pool_source_quotas(
    pool: str,
    cfg: PipelineConfig,
    state_db: PipelineStateDB | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-source target, committed count, and remaining quota for `base` or `golden`.

    Uses concrete `source_name` keys stored in `state_db.source_counters` (for example
    `"typography:TextAtlas5M"`, `"anime_vlm:BLIP3o-Pretrain-JourneyDB"`) so resuming from a
    smaller target (e.g. 2M -> 10M) computes exact `remaining = new_target - already_done`.
    """
    mix = cfg.raw["dataset_mix"]
    committed = state_db.get_source_counts(pool) if state_db is not None else {}

    def _entry(source_name: str, weight: float, total_target: int) -> dict[str, Any]:
        target = int(round(total_target * weight))
        done = int(committed.get(source_name, 0))
        return {
            "source_name": source_name,
            "weight": float(weight),
            "target": target,
            "done": done,
            "remaining": max(0, target - done),
        }

    quotas: dict[str, dict[str, Any]] = {}
    if pool == "base":
        pool_cfg = mix["base_pool"]
        group_weights = cfg.base_pool_weights()
        total_target = int(pool_cfg["total_samples"])
        srcs = pool_cfg["sources"]

        for single_key in ("danbooru2026", "yandere2026", "curated_danbooru_2026"):
            if single_key in group_weights and single_key in srcs:
                quotas[single_key] = _entry(single_key, group_weights[single_key], total_target)
        for group_key in ("anime_vlm", "real_photo"):
            if group_key in group_weights and group_key in srcs:
                entries = list(srcs[group_key])
                sub_total = sum(float(e.get("weight", 1.0)) for e in entries) or float(len(entries))
                for entry in entries:
                    src_key = f"{group_key}:{entry['repo_id'].split('/')[-1]}"
                    w = group_weights[group_key] * float(entry.get("weight", 1.0)) / sub_total
                    quotas[src_key] = _entry(src_key, w, total_target)
        if "typography" in group_weights and "typography" in srcs:
            quotas["typography"] = _entry(
                "typography:TextAtlas5M", group_weights["typography"], total_target
            )
        return quotas

    if pool == "golden":
        pool_cfg = mix["golden_pool"]
        raw_w = dict(pool_cfg["weights"])
        total_w = sum(float(v) for v in raw_w.values())
        group_weights = {k: float(v) / total_w for k, v in raw_w.items() if float(v) > 0}
        total_target = int(pool_cfg["total_samples"])
        srcs = pool_cfg["sources"]

        for single_key in ("danbooru2026_top", "yandere2026", "curated_danbooru_2026"):
            if single_key in group_weights and single_key in srcs:
                quotas[single_key] = _entry(single_key, group_weights[single_key], total_target)
        for group_key in ("highres_art", "highres_photo"):
            if group_key in group_weights and group_key in srcs:
                entries = list(srcs[group_key])
                sub_total = sum(float(e.get("weight", 1.0)) for e in entries) or float(len(entries))
                for entry in entries:
                    src_key = f"{group_key}:{entry['repo_id'].split('/')[-1]}"
                    w = group_weights[group_key] * float(entry.get("weight", 1.0)) / sub_total
                    quotas[src_key] = _entry(src_key, w, total_target)
        return quotas

    raise ValueError(f"Unknown pool '{pool}'; expected 'base' or 'golden'.")


def _effective_stream_weights(quotas: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Use config weights on fresh runs; rebalance by remaining quota on resumed runs."""
    has_progress = any(int(q["done"]) > 0 for q in quotas.values())
    if not has_progress:
        return {k: float(q["weight"]) for k, q in quotas.items() if float(q["weight"]) > 0}
    total_rem = sum(int(q["remaining"]) for q in quotas.values())
    if total_rem <= 0:
        return {}
    return {
        k: float(q["remaining"]) / float(total_rem)
        for k, q in quotas.items()
        if int(q["remaining"]) > 0
    }


def build_pool_stream_iterators(
    pool: str,
    cfg: PipelineConfig,
    state_db: PipelineStateDB | None = None,
    on_archive_finished: Callable[[str, str, str], None] | None = None,
    tokenizer: Any | None = None,
    seed: int = 42,
    max_booru_candidates: int | None = None,
    defer_formatting: bool = False,
    defer_decode: bool = False,
    stop_event: threading.Event | None = None,
    uploader: Any | None = None,
) -> tuple[dict[str, Iterator[RawStreamSample]], dict[str, float]]:
    """Construct zero-disk weighted streaming iterators for all sources in `base` or `golden`."""
    mix = cfg.raw["dataset_mix"]
    danbooru_workers = max(1, int(cfg.runtime.danbooru_stream_workers))
    quotas = compute_pool_source_quotas(pool, cfg, state_db=state_db)
    eff_weights = _effective_stream_weights(quotas)
    has_progress = any(int(q["done"]) > 0 for q in quotas.values())
    if quotas:
        summary = ", ".join(
            f"{q['source_name']}:{q['done']}/{q['target']} (rem={q['remaining']})"
            for q in quotas.values()
        )
        logger.info("Pool %s source quotas (resumed=%s): %s", pool, has_progress, summary)

    if pool == "base":
        pool_cfg = mix["base_pool"]
        res = int(pool_cfg["resolution"])
        max_l512 = int(pool_cfg["max_text_len"])
        max_l1024 = max_l512
        srcs = pool_cfg["sources"]

        iters: dict[str, Iterator[RawStreamSample]] = {}
        if "danbooru2026" in eff_weights:
            dc = srcs["danbooru2026"]
            iters["danbooru2026"] = stream_booru_tar_source(
                repo_id=dc["repo_id"],
                metadata_file=dc["metadata_file"],
                tar_pattern=dc["tar_pattern"],
                source_name="danbooru2026",
                pool="base",
                cfg=cfg,
                min_short_side=res,
                max_text_len_512=max_l512,
                max_text_len_1024=max_l1024,
                priority_years=tuple(dc.get("priority_years", [2018, 2026])),
                min_percentile=float(dc.get("min_percentile", 0.0)),
                target_count=int(quotas["danbooru2026"]["target"]),
                state_db=state_db,
                on_archive_finished=on_archive_finished,
                tokenizer=tokenizer,
                seed=seed,
                max_candidates=max_booru_candidates,
                defer_formatting=defer_formatting,
                defer_decode=defer_decode,
                archive_workers=danbooru_workers,
                stop_event=stop_event,
                uploader=uploader,
            )
        if "yandere2026" in eff_weights:
            yc = srcs["yandere2026"]
            iters["yandere2026"] = stream_booru_tar_source(
                repo_id=yc["repo_id"],
                metadata_file=yc["metadata_file"],
                tar_pattern=yc["tar_pattern"],
                source_name="yandere2026",
                pool="base",
                cfg=cfg,
                min_short_side=res,
                max_text_len_512=max_l512,
                max_text_len_1024=max_l1024,
                priority_years=tuple(yc.get("priority_years", [2018, 2026])),
                min_percentile=float(yc.get("min_percentile", 0.0)),
                target_count=int(quotas["yandere2026"]["target"]),
                state_db=state_db,
                on_archive_finished=on_archive_finished,
                tokenizer=tokenizer,
                seed=seed + 1,
                max_candidates=max_booru_candidates,
                defer_formatting=defer_formatting,
                defer_decode=defer_decode,
                stop_event=stop_event,
            )
        if "curated_danbooru_2026" in eff_weights:
            cc = srcs["curated_danbooru_2026"]
            iters["curated_danbooru_2026"] = stream_hf_parquet_image_source(
                repo_id=cc["repo_id"],
                parquet_glob=cc["parquet_glob"],
                source_name="curated_danbooru_2026",
                pool="base",
                cfg=cfg,
                min_short_side=res,
                max_text_len_512=max_l512,
                max_text_len_1024=max_l1024,
                state_db=state_db,
                on_archive_finished=on_archive_finished,
                tokenizer=tokenizer,
                seed=seed + 2,
                defer_formatting=defer_formatting,
                defer_decode=defer_decode,
                target_count=int(quotas["curated_danbooru_2026"]["target"]),
                stop_event=stop_event,
            )
        if "anime_vlm" in srcs:
            for idx, entry in enumerate(list(srcs["anime_vlm"])):
                src_key = f"anime_vlm:{entry['repo_id'].split('/')[-1]}"
                if src_key not in eff_weights:
                    continue
                iters[src_key] = stream_hf_webdataset_tar_source(
                    repo_id=entry["repo_id"],
                    tar_glob=entry["tar_glob"],
                    source_name=src_key,
                    pool="base",
                    cfg=cfg,
                    min_short_side=res,
                    max_text_len_512=max_l512,
                    max_text_len_1024=max_l1024,
                    state_db=state_db,
                    on_archive_finished=on_archive_finished,
                    tokenizer=tokenizer,
                    seed=seed + idx,
                    defer_formatting=defer_formatting,
                    defer_decode=defer_decode,
                    target_count=int(quotas[src_key]["target"]),
                    stop_event=stop_event,
                )
        if "real_photo" in srcs:
            for idx, entry in enumerate(list(srcs["real_photo"])):
                src_key = f"real_photo:{entry['repo_id'].split('/')[-1]}"
                if src_key not in eff_weights:
                    continue
                iters[src_key] = stream_hf_webdataset_tar_source(
                    repo_id=entry["repo_id"],
                    tar_glob=entry["tar_glob"],
                    source_name=src_key,
                    pool="base",
                    cfg=cfg,
                    min_short_side=res,
                    max_text_len_512=max_l512,
                    max_text_len_1024=max_l1024,
                    state_db=state_db,
                    on_archive_finished=on_archive_finished,
                    tokenizer=tokenizer,
                    seed=seed + 10 + idx,
                    defer_formatting=defer_formatting,
                    defer_decode=defer_decode,
                    target_count=int(quotas[src_key]["target"]),
                    stop_event=stop_event,
                )
        if "typography" in eff_weights:
            tc = srcs["typography"]
            iters["typography"] = stream_hf_parquet_image_source(
                repo_id=tc["repo_id"],
                parquet_glob=tc["parquet_glob"],
                source_name="typography:TextAtlas5M",
                pool="base",
                cfg=cfg,
                min_short_side=res,
                max_text_len_512=max_l512,
                max_text_len_1024=max_l1024,
                state_db=state_db,
                on_archive_finished=on_archive_finished,
                tokenizer=tokenizer,
                seed=seed + 20,
                defer_formatting=defer_formatting,
                defer_decode=defer_decode,
                target_count=int(quotas["typography"]["target"]),
                stop_event=stop_event,
            )
        return iters, {k: eff_weights[k] for k in iters}

    if pool == "golden":
        pool_cfg = mix["golden_pool"]
        res = int(pool_cfg["resolution"])
        max_l1024 = int(pool_cfg["max_text_len"])
        max_l512 = int(pool_cfg.get("max_text_len_512", 64))
        srcs = pool_cfg["sources"]

        iters = {}
        if "danbooru2026_top" in eff_weights:
            dc = srcs["danbooru2026_top"]
            iters["danbooru2026_top"] = stream_booru_tar_source(
                repo_id=dc["repo_id"],
                metadata_file=dc["metadata_file"],
                tar_pattern=dc["tar_pattern"],
                source_name="danbooru2026_top",
                pool="golden",
                cfg=cfg,
                min_short_side=res,
                max_text_len_512=max_l512,
                max_text_len_1024=max_l1024,
                priority_years=tuple(dc.get("priority_years", [2020, 2026])),
                min_percentile=float(dc.get("min_percentile", 0.85)),
                target_count=int(quotas["danbooru2026_top"]["target"]),
                state_db=state_db,
                on_archive_finished=on_archive_finished,
                tokenizer=tokenizer,
                seed=seed + 100,
                max_candidates=max_booru_candidates,
                defer_formatting=defer_formatting,
                defer_decode=defer_decode,
                archive_workers=danbooru_workers,
                stop_event=stop_event,
                uploader=uploader,
            )
        if "yandere2026" in eff_weights:
            yc = srcs["yandere2026"]
            iters["yandere2026"] = stream_booru_tar_source(
                repo_id=yc["repo_id"],
                metadata_file=yc["metadata_file"],
                tar_pattern=yc["tar_pattern"],
                source_name="yandere2026",
                pool="golden",
                cfg=cfg,
                min_short_side=res,
                max_text_len_512=max_l512,
                max_text_len_1024=max_l1024,
                priority_years=tuple(yc.get("priority_years", [2018, 2026])),
                min_percentile=float(yc.get("min_percentile", 0.50)),
                target_count=int(quotas["yandere2026"]["target"]),
                state_db=state_db,
                on_archive_finished=on_archive_finished,
                tokenizer=tokenizer,
                seed=seed + 101,
                max_candidates=max_booru_candidates,
                defer_formatting=defer_formatting,
                defer_decode=defer_decode,
                stop_event=stop_event,
            )
        if "curated_danbooru_2026" in eff_weights:
            cc = srcs["curated_danbooru_2026"]
            iters["curated_danbooru_2026"] = stream_hf_parquet_image_source(
                repo_id=cc["repo_id"],
                parquet_glob=cc["parquet_glob"],
                source_name="curated_danbooru_2026",
                pool="golden",
                cfg=cfg,
                min_short_side=res,
                max_text_len_512=max_l512,
                max_text_len_1024=max_l1024,
                state_db=state_db,
                on_archive_finished=on_archive_finished,
                tokenizer=tokenizer,
                seed=seed + 102,
                defer_formatting=defer_formatting,
                defer_decode=defer_decode,
                target_count=int(quotas["curated_danbooru_2026"]["target"]),
                stop_event=stop_event,
            )
        if "highres_art" in srcs:
            for idx, entry in enumerate(list(srcs["highres_art"])):
                src_key = f"highres_art:{entry['repo_id'].split('/')[-1]}"
                if src_key not in eff_weights:
                    continue
                iters[src_key] = stream_hf_webdataset_tar_source(
                    repo_id=entry["repo_id"],
                    tar_glob=entry["tar_glob"],
                    source_name=src_key,
                    pool="golden",
                    cfg=cfg,
                    min_short_side=res,
                    max_text_len_512=max_l512,
                    max_text_len_1024=max_l1024,
                    state_db=state_db,
                    on_archive_finished=on_archive_finished,
                    tokenizer=tokenizer,
                    seed=seed + 110 + idx,
                    defer_formatting=defer_formatting,
                    defer_decode=defer_decode,
                    target_count=int(quotas[src_key]["target"]),
                    stop_event=stop_event,
                )
        if "highres_photo" in srcs:
            for idx, entry in enumerate(list(srcs["highres_photo"])):
                src_key = f"highres_photo:{entry['repo_id'].split('/')[-1]}"
                if src_key not in eff_weights:
                    continue
                iters[src_key] = stream_hf_webdataset_tar_source(
                    repo_id=entry["repo_id"],
                    tar_glob=entry["tar_glob"],
                    source_name=src_key,
                    pool="golden",
                    cfg=cfg,
                    min_short_side=res,
                    max_text_len_512=max_l512,
                    max_text_len_1024=max_l1024,
                    state_db=state_db,
                    on_archive_finished=on_archive_finished,
                    tokenizer=tokenizer,
                    seed=seed + 120 + idx,
                    defer_formatting=defer_formatting,
                    defer_decode=defer_decode,
                    target_count=int(quotas[src_key]["target"]),
                    stop_event=stop_event,
                )
        return iters, {k: eff_weights[k] for k in iters}

    raise ValueError(f"Unknown pool '{pool}'; expected 'base' or 'golden'.")


def _round_robin_iters(iters: list[Iterator[RawStreamSample]]) -> Iterator[RawStreamSample]:
    active = list(iters)
    while active:
        next_active: list[Iterator[RawStreamSample]] = []
        for it in active:
            try:
                yield next(it)
                next_active.append(it)
            except StopIteration:
                continue
        active = next_active


_SOURCE_EOF = object()


@dataclass(frozen=True)
class _SourceError:
    exc: BaseException


def _put_source_control(
    src_q: queue.Queue[Any],
    sentinel: Any,
    is_stopped: Callable[[], bool],
) -> None:
    """Enqueue EOF/error sentinel without deadlocking if the source queue is full."""
    while True:
        try:
            src_q.put(sentinel, timeout=0.05)
            return
        except queue.Full:
            if is_stopped():
                try:
                    src_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    src_q.put_nowait(sentinel)
                except queue.Full:
                    pass
                return


def interleave_weighted_sources(
    iters: dict[str, Iterator[RawStreamSample]],
    weights: dict[str, float],
    seed: int = 42,
    prefetch_per_source: int = 0,
    stop_event: threading.Event | None = None,
) -> Iterator[RawStreamSample]:
    """Yield samples across active sources proportionally to their configured mix weights.

    When `prefetch_per_source > 0`, launches one lightweight daemon reader thread per active
    source backed by a bounded `Queue(maxsize=prefetch_per_source)`. While one source blocks on
    HTTP Range reads or skipped `.tar` entries, the remaining sources keep buffering and can be
    consumed immediately via non-blocking failover.
    """
    rng = random.Random(seed)
    if prefetch_per_source <= 0:
        active = dict(iters)
        try:
            while active:
                if stop_event is not None and stop_event.is_set():
                    break
                names = list(active.keys())
                probs = [weights.get(n, 1.0) for n in names]
                chosen = rng.choices(names, weights=probs, k=1)[0]
                try:
                    yield next(active[chosen])
                except StopIteration:
                    del active[chosen]
        finally:
            for src_it in active.values():
                close_fn = getattr(src_it, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
        return

    if not iters:
        return

    q_cap = max(1, int(prefetch_per_source))
    local_stop = threading.Event()
    queues: dict[str, queue.Queue[Any]] = {}
    threads: list[threading.Thread] = []

    def _is_stopped() -> bool:
        return local_stop.is_set() or (stop_event is not None and stop_event.is_set())

    def _reader_worker(
        src_name: str,
        src_it: Iterator[RawStreamSample],
        src_q: queue.Queue[Any],
    ) -> None:
        try:
            for item in src_it:
                while not _is_stopped():
                    try:
                        src_q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if _is_stopped():
                    break
        except BaseException as exc:
            _put_source_control(src_q, _SourceError(exc), _is_stopped)
        finally:
            close_fn = getattr(src_it, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            _put_source_control(src_q, _SOURCE_EOF, _is_stopped)

    for src_name, src_it in iters.items():
        src_q: queue.Queue[Any] = queue.Queue(maxsize=q_cap)
        queues[src_name] = src_q
        t = threading.Thread(
            target=_reader_worker,
            args=(src_name, src_it, src_q),
            name=f"src-prefetch-{src_name}",
            daemon=True,
        )
        threads.append(t)
        t.start()

    active_qs = dict(queues)
    try:
        while active_qs and not _is_stopped():
            names = list(active_qs.keys())
            probs = [weights.get(n, 1.0) for n in names]
            chosen = rng.choices(names, weights=probs, k=1)[0]

            got_name: str | None = None
            got_item: Any = None
            try:
                # Brief grace wait lets a healthy reader thread refill across a GIL slice,
                # preserving mix weights while still failing over quickly from stalled HTTP.
                got_item = active_qs[chosen].get(timeout=0.002)
                got_name = chosen
            except queue.Empty:
                # Chosen source is busy waiting on HTTP/tar; consume any other ready source.
                others = [n for n in names if n != chosen]
                rng.shuffle(others)
                for other in others:
                    try:
                        got_item = active_qs[other].get_nowait()
                        got_name = other
                        break
                    except queue.Empty:
                        continue

            if got_name is None:
                try:
                    got_item = active_qs[chosen].get(timeout=0.05)
                    got_name = chosen
                except queue.Empty:
                    continue

            if _is_stopped():
                break
            if got_item is _SOURCE_EOF:
                del active_qs[got_name]
                continue
            if isinstance(got_item, _SourceError):
                raise got_item.exc
            yield got_item
    finally:
        local_stop.set()
        for src_q in queues.values():
            while True:
                try:
                    src_q.get_nowait()
                except queue.Empty:
                    break
        deadline = time.monotonic() + 2.0
        for t in threads:
            remaining = max(0.0, deadline - time.monotonic())
            t.join(timeout=remaining)
