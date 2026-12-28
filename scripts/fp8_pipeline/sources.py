"""Zero-Disk HTTP Range streaming (`ResumableHTTPStream`) and 2026 HF dataset source adapters."""

from __future__ import annotations

import atexit
import bisect
import contextlib
import email.utils
import fnmatch
import hashlib
import http.client
import inspect
import io
import json
import logging
import math
import os
import queue
import random
import re
import shutil
import socket
import tarfile
import threading
import time
import weakref
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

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
_MAX_WDS_PENDING = 64
_ARCHIVE_DONE_SINK = threading.local()


@dataclass(frozen=True)
class _ArchiveFinishedMarker:
    """In-band queue marker deferring `on_archive_finished` until all archive samples are read."""

    callback: Callable[[str, str, str], None]
    pool: str
    source: str
    archive: str


def _emit_archive_finished(
    on_archive_finished: Callable[[str, str, str], None] | None,
    pool: str,
    source: str,
    archive: str,
) -> None:
    """Invoke `on_archive_finished`, or defer it in-order through the interleaver prefetch queue."""
    if on_archive_finished is None:
        return
    sink = getattr(_ARCHIVE_DONE_SINK, "put_marker", None)
    if sink is not None:
        sink(_ArchiveFinishedMarker(on_archive_finished, pool, source, archive))
    else:
        on_archive_finished(pool, source, archive)


class _PermanentHTTPError(requests.HTTPError):
    """Non-retryable HTTP error (e.g. 400/401/403/404, ETag mismatch, invalid 416)."""


class _RetryableHTTPError(requests.HTTPError):
    """Retryable HTTP error carrying an optional parsed `Retry-After` delay in seconds."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _parse_retry_after_header(headers: Any) -> float | None:
    """Parse HTTP `Retry-After` header (numeric seconds or HTTP-date) into positive seconds."""
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        secs = float(text)
        return secs if math.isfinite(secs) and secs > 0.0 else None
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return delta if delta > 0.0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _is_permanent_http_error(exc: BaseException) -> bool:
    """Return True if `exc` represents a permanent HTTP 4xx status (400/401/403/404, etc.)."""
    if isinstance(exc, _PermanentHTTPError):
        return True
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None) if resp is not None else None
    if status is not None:
        try:
            code = int(status)
            return 400 <= code < 500 and code not in _RETRYABLE_STATUS
        except (TypeError, ValueError):
            pass
    return False


def _extract_retry_after_from_exc(exc: BaseException) -> float | None:
    """Extract optional `Retry-After` seconds from a retryable HTTP exception."""
    if isinstance(exc, _RetryableHTTPError):
        return exc.retry_after
    resp = getattr(exc, "response", None)
    if resp is not None:
        return _parse_retry_after_header(getattr(resp, "headers", None))
    return None


def _compute_backoff_delay(
    attempt: int,
    backoff_base: float,
    backoff_max: float,
    *,
    retry_after: float | None = None,
    apply_jitter: bool = False,
) -> float:
    """Compute bounded exponential backoff with optional full jitter and `Retry-After` floor."""
    delay = min(float(backoff_max), float(backoff_base) * (2 ** (attempt - 1)))
    if apply_jitter:
        delay *= random.uniform(0.5, 1.0)
    if retry_after is not None and retry_after > delay:
        delay = min(max(float(backoff_max), 120.0), float(retry_after))
    return max(0.0, delay)


def _sleep_or_stop(
    delay: float,
    sleep_fn: Callable[[float], None],
    stop_event: threading.Event | None = None,
) -> bool:
    """Sleep `delay` seconds (interruptible via `stop_event` when using `time.sleep`).

    Returns:
        True if stopped early via `stop_event`, else False.
    """
    if stop_event is not None and sleep_fn is time.sleep:
        return bool(stop_event.wait(delay))
    sleep_fn(delay)
    return stop_event is not None and stop_event.is_set()


def _close_parquet_file(pf: Any) -> None:
    """Safely close a `pyarrow.parquet.ParquetFile` handle if supported."""
    close_fn = getattr(pf, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _close_hf_filesystem(fs: Any) -> None:
    """Best-effort close of an `HfFileSystem` instance / underlying HTTP session."""
    for attr in ("close", "clear_instance_cache"):
        fn = getattr(fs, attr, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    session = getattr(fs, "_session", None)
    if session is not None and hasattr(session, "close"):
        try:
            session.close()
        except Exception:
            pass


def _pool_completion_flags(pool: str, cfg: PipelineConfig) -> tuple[bool, bool]:
    """Return `(require_1024, require_512)` completion requirements for `pool`."""
    if pool != "golden":
        return False, True
    dual_512 = bool(
        cfg.raw.get("dataset_mix", {}).get("golden_pool", {}).get("dual_encode_512", True)
    )
    return True, dual_512


def _is_sample_complete(
    state_db: PipelineStateDB,
    sample_uid: str,
    *,
    require_1024: bool,
    require_512: bool = True,
) -> bool:
    """Check sample completion in `state_db`, passing `require_512=False` only when needed."""
    if require_512:
        return state_db.is_sample_complete(sample_uid, require_1024=require_1024)
    try:
        return state_db.is_sample_complete(  # type: ignore[call-arg]
            sample_uid, require_1024=require_1024, require_512=False
        )
    except TypeError:
        completed_1024 = getattr(state_db, "_completed_1024", None)
        if completed_1024 is not None and require_1024:
            return sample_uid in completed_1024
        return state_db.is_sample_complete(sample_uid, require_1024=require_1024)


def _deterministic_sample_rng(seed: int, source_name: str, *parts: Any) -> random.Random:
    """Create a cross-process deterministic RNG seeded via string (never Python `hash()`)."""
    key = ":".join((str(seed), str(source_name), *(str(p) for p in parts)))
    return random.Random(key)


def _parse_content_range(header_val: str | None) -> tuple[int | None, int | None, int | None]:
    """Parse `Content-Range: bytes <start>-<end>/<total|*>` -> `(start, end, total)`."""
    if not header_val:
        return None, None, None
    text = header_val.strip()
    if text.lower().startswith("bytes "):
        text = text[6:].strip()
    if "/" not in text:
        return None, None, None
    span, total_str = text.split("/", 1)
    total = int(total_str.strip()) if total_str.strip().isdigit() else None
    if "-" not in span:
        return None, None, total
    start_s, end_s = span.split("-", 1)
    start = int(start_s.strip()) if start_s.strip().isdigit() else None
    end = int(end_s.strip()) if end_s.strip().isdigit() else None
    return start, end, total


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
        stop_event: threading.Event | None = None,
        start_offset: int = 0,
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
        self._stop_event = stop_event

        self._start_offset: int = max(0, int(start_offset))
        self.pos: int = self._start_offset
        self.total_size: int | None = None
        self._etag: str | None = None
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
        resp = getattr(self, "_resp", None)
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        self._resp = None
        self._iter = None

    def close(self) -> None:
        """Close active HTTP response and owned session."""
        self._close_response()
        if getattr(self, "_owns_session", False):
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

        if resp.status_code == 416:
            self._parse_total_size(resp)
            resp.close()
            if self.pos > 0:
                if self.total_size is not None and self.pos == self.total_size:
                    # Range not satisfiable at exact EOF
                    self._eof = True
                    return
                if self.total_size is None and self.pos > self._start_offset:
                    # Reconnect after already reading bytes reached EOF without Content-Range total
                    self._eof = True
                    return
            raise _PermanentHTTPError(
                f"HTTP 416 Range Not Satisfiable at pos={self.pos} "
                f"(expected total_size={self.total_size}) for {url}"
            )

        if resp.status_code in _RETRYABLE_STATUS:
            code = resp.status_code
            ra = _parse_retry_after_header(getattr(resp, "headers", None))
            resp.close()
            raise _RetryableHTTPError(
                f"Retryable HTTP status {code} at pos={self.pos}",
                retry_after=ra,
            )

        if 400 <= resp.status_code < 500:
            code = resp.status_code
            resp.close()
            raise _PermanentHTTPError(f"Permanent HTTP {code} at pos={self.pos} for {url}")

        if self.pos > 0 and resp.status_code != 206:
            code = resp.status_code
            resp.close()
            raise _PermanentHTTPError(
                f"Expected HTTP 206 Partial Content for Range bytes={self.pos}-, got {code}"
            )

        if self.pos == 0 and resp.status_code not in (200, 206):
            code = resp.status_code
            resp.close()
            raise requests.HTTPError(f"Unexpected HTTP status {code} for {url}")

        if resp.status_code == 206 and self.pos > 0:
            cr_start, _cr_end, cr_total = _parse_content_range(resp.headers.get("Content-Range"))
            if cr_start is None or cr_start != self.pos:
                cr_raw = resp.headers.get("Content-Range", "")
                resp.close()
                raise requests.HTTPError(
                    f"Content-Range start mismatch on resume: expected {self.pos}, got {cr_raw!r}"
                )
            if self.total_size is not None and cr_total is not None and cr_total != self.total_size:
                resp.close()
                raise _PermanentHTTPError(
                    f"Remote file size changed mid-stream: expected {self.total_size}, "
                    f"got {cr_total} for {url}"
                )

        raw_etag = (resp.headers.get("ETag") or resp.headers.get("etag") or "").strip()
        if raw_etag:
            if self._etag is None:
                self._etag = raw_etag
            elif raw_etag != self._etag:
                resp.close()
                raise _PermanentHTTPError(
                    f"Remote ETag changed mid-stream at pos={self.pos}: "
                    f"{self._etag!r} != {raw_etag!r} for {url}"
                )

        self._parse_total_size(resp)
        self._resp = resp
        self._iter = resp.iter_content(chunk_size=self.chunk_size)

    def _backoff_sleep(self, attempt: int, retry_after: float | None = None) -> bool:
        delay = _compute_backoff_delay(
            attempt,
            self.backoff_base,
            self.backoff_max,
            retry_after=retry_after,
            apply_jitter=(self._sleep is time.sleep),
        )
        return _sleep_or_stop(delay, self._sleep, self._stop_event)

    def _fill_buffer(self) -> bool:
        """Fetch next non-empty chunk into `self._buf` with automatic Range-resume on failures."""
        if self._eof:
            return False

        attempt = 0
        while True:
            if self._stop_event is not None and self._stop_event.is_set():
                self._close_response()
                return False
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
            except _PermanentHTTPError:
                self._close_response()
                raise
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
                if _is_permanent_http_error(exc):
                    raise
                attempt += 1
                if attempt > self.max_retries:
                    raise ConnectionError(
                        f"ResumableHTTPStream failed at byte {self.pos} after "
                        f"{self.max_retries} retries: {exc}"
                    ) from exc
                self.retries_performed += 1
                ra = _extract_retry_after_from_exc(exc)
                logger.warning(
                    "HTTP stream interrupted at byte %d (retry %d/%d): %s",
                    self.pos,
                    attempt,
                    self.max_retries,
                    exc,
                )
                if self._backoff_sleep(attempt, retry_after=ra):
                    return False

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
    stop_event: threading.Event | None = None,
) -> Any:
    """Execute a transient-prone HF Hub / HTTP call with exponential backoff retries."""
    max_retries = max(0, int(http_cfg.max_retries))
    attempt = 0
    while True:
        try:
            return fn()
        except _TRANSIENT_STREAM_ERRORS as exc:
            if _is_permanent_http_error(exc):
                raise
            attempt += 1
            if attempt > max_retries:
                raise
            ra = _extract_retry_after_from_exc(exc)
            delay = _compute_backoff_delay(
                attempt,
                float(http_cfg.backoff_base_sec),
                float(http_cfg.backoff_max_sec),
                retry_after=ra,
                apply_jitter=(sleep_fn is time.sleep),
            )
            logger.warning(
                "%s failed (retry %d/%d): %s; retrying in %.1fs...",
                op_label,
                attempt,
                max_retries,
                exc,
                delay,
            )
            if _sleep_or_stop(delay, sleep_fn, stop_event):
                raise InterruptedError(f"{op_label} cancelled during retry backoff") from exc


_HTTP_SESSION_TLS = threading.local()
_ACTIVE_TLS_HTTP_SESSIONS: set[requests.Session] = set()
_ACTIVE_TLS_HTTP_SESSIONS_LOCK = threading.Lock()


def _safe_close_http_session(session: requests.Session) -> None:
    """Close a pooled `requests.Session` and remove it from the active registry."""
    with _ACTIVE_TLS_HTTP_SESSIONS_LOCK:
        _ACTIVE_TLS_HTTP_SESSIONS.discard(session)
    try:
        session.close()
    except Exception:
        pass


def _close_all_tls_http_sessions() -> None:
    """Close any remaining thread-local HTTP sessions at interpreter exit."""
    with _ACTIVE_TLS_HTTP_SESSIONS_LOCK:
        sessions = list(_ACTIVE_TLS_HTTP_SESSIONS)
        _ACTIVE_TLS_HTTP_SESSIONS.clear()
    for sess in sessions:
        try:
            sess.close()
        except Exception:
            pass


atexit.register(_close_all_tls_http_sessions)


def _get_thread_local_http_session(socket_rcvbuf_bytes: int = 0) -> requests.Session:
    """Return a thread-local `requests.Session` with keep-alive pooling and optional `SO_RCVBUF`."""
    rcvbuf = max(0, int(socket_rcvbuf_bytes))
    sessions: dict[int, requests.Session] | None = getattr(_HTTP_SESSION_TLS, "sessions", None)
    if sessions is None:
        sessions = {}
        _HTTP_SESSION_TLS.sessions = sessions
    sess = sessions.get(rcvbuf)
    if sess is not None:
        return sess
    sess = _make_http_session(pool_connections=4, pool_maxsize=4, socket_rcvbuf_bytes=rcvbuf)
    sessions[rcvbuf] = sess
    with _ACTIVE_TLS_HTTP_SESSIONS_LOCK:
        _ACTIVE_TLS_HTTP_SESSIONS.add(sess)
    try:
        weakref.finalize(threading.current_thread(), _safe_close_http_session, sess)
    except TypeError:
        pass
    return sess


def _close_thread_local_http_session() -> None:
    """Explicitly close and detach the calling thread's pooled `requests.Session` instances."""
    sessions: dict[int, requests.Session] | None = getattr(_HTTP_SESSION_TLS, "sessions", None)
    if sessions:
        to_close = list(sessions.values())
        sessions.clear()
        for sess in to_close:
            _safe_close_http_session(sess)


def _make_http_session(
    *,
    pool_connections: int = 4,
    pool_maxsize: int = 4,
    socket_rcvbuf_bytes: int = 0,
) -> requests.Session:
    """Create a pooled `requests.Session` with optional TCP `SO_RCVBUF` shaping."""
    sess = requests.Session()
    rcvbuf = max(0, int(socket_rcvbuf_bytes))
    if rcvbuf > 0:
        base_opts = list(
            getattr(urllib3.connection.HTTPConnection, "default_socket_options", ()) or ()
        )
        sock_opts = base_opts + [(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)]

        class _RcvBufHTTPAdapter(requests.adapters.HTTPAdapter):
            def init_poolmanager(self, *args: Any, **kwargs: Any) -> Any:
                kwargs["socket_options"] = sock_opts
                return super().init_poolmanager(*args, **kwargs)

            def proxy_manager_for(self, proxy: str, **proxy_kwargs: Any) -> Any:
                proxy_kwargs["socket_options"] = sock_opts
                return super().proxy_manager_for(proxy, **proxy_kwargs)

        adapter: requests.adapters.HTTPAdapter = _RcvBufHTTPAdapter(
            pool_connections=pool_connections,
            pool_maxsize=pool_maxsize,
        )
    else:
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=pool_connections,
            pool_maxsize=pool_maxsize,
        )
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


class ParallelRangeHTTPStream(io.RawIOBase):
    """Zero-disk forward-only HTTP stream backed by parallel bounded Range chunks in RAM.

    Replaces a single long-lived TCP flow with `range_workers` concurrent keep-alive short
    Range fetches (default 512 KB each) and optional `SO_RCVBUF` shaping, feeding an ordered
    bounded in-memory window to `tarfile.open(..., mode='r|')`. This avoids single-flow TCP
    sawtooth drops on policed/high-jitter WAN links while preserving `start_offset` resume,
    ETag/size verification, signed CDN redirect URL refresh, and strict zero-disk memory bounds.
    """

    def __init__(
        self,
        url_or_resolver: str | Callable[[], str],
        headers: dict[str, str] | None = None,
        chunk_size: int = 262_144,
        timeout: float = 30.0,
        max_retries: int = 8,
        backoff_base: float = 1.0,
        backoff_max: float = 60.0,
        stop_event: threading.Event | None = None,
        start_offset: int = 0,
        range_workers: int = 3,
        range_chunk_bytes: int = 524_288,
        socket_rcvbuf_bytes: int = 0,
        sleep_fn: Callable[[float], None] = time.sleep,
        session_factory: Callable[[], requests.Session] | None = None,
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
        self._stop_event = stop_event
        self._local_stop = threading.Event()
        self._sleep = sleep_fn

        self._start_offset: int = max(0, int(start_offset))
        self.pos: int = self._start_offset
        self.total_size: int | None = None
        self._etag: str | None = None
        self.retries_performed: int = 0

        self._range_workers = max(1, int(range_workers))
        self._range_chunk = max(65_536, int(range_chunk_bytes))
        self._socket_rcvbuf_bytes = max(0, int(socket_rcvbuf_bytes))
        self._max_ahead = max(self._range_workers * 3, 6)
        self._session_factory = session_factory

        self._url_lock = threading.Lock()
        self._resolved_url: str | None = None
        self._cdn_headers: dict[str, str] = dict(self._base_headers)
        self._url_gen: int = 0

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._initialized = False
        self._eof = False
        self._error: BaseException | None = None
        self._next_dispatch: int = 0
        self._next_consume: int = 0
        self._worker_base_offset: int = self._start_offset
        self._ready: dict[int, bytes] = {}
        self._cur: bytes = b""
        self._cur_pos: int = 0
        self._threads: list[threading.Thread] = []
        self._active_lock = threading.Lock()
        self._active_resps: set[Any] = set()

        # Sequential fallback state if server ignores Range at start_offset == 0 (HTTP 200)
        # or omits `/total` in Content-Range.
        self._fallback_session: requests.Session | None = None
        self._fallback_resp: requests.Response | None = None
        self._fallback_iter: Iterator[bytes] | None = None
        self._fallback_stream: ResumableHTTPStream | None = None

    def readable(self) -> bool:
        """Stream is readable."""
        return True

    def seekable(self) -> bool:
        """Forward-only stream (compatible with tarfile mode='r|')."""
        return False

    def _is_stopped(self) -> bool:
        return self._local_stop.is_set() or (
            self._stop_event is not None and self._stop_event.is_set()
        )

    def _new_session(self) -> requests.Session:
        if self._session_factory is not None:
            return self._session_factory()
        return _make_http_session(
            pool_connections=2,
            pool_maxsize=2,
            socket_rcvbuf_bytes=self._socket_rcvbuf_bytes,
        )

    def _backoff_sleep(self, attempt: int, retry_after: float | None = None) -> bool:
        delay = _compute_backoff_delay(
            attempt,
            self.backoff_base,
            self.backoff_max,
            retry_after=retry_after,
            apply_jitter=(self._sleep is time.sleep),
        )
        end_t = time.monotonic() + max(0.0, delay)
        if self._sleep is not time.sleep:
            self._sleep(delay)
            return self._is_stopped()
        while True:
            if self._is_stopped():
                return True
            rem = end_t - time.monotonic()
            if rem <= 0.0:
                return False
            self._local_stop.wait(timeout=min(0.1, rem))

    def _read_resp_body(self, resp: requests.Response, *, max_bytes: int | None = None) -> bytes:
        if self._is_stopped():
            return b""
        buf = bytearray()
        with self._active_lock:
            self._active_resps.add(resp)
        try:
            for piece in resp.iter_content(chunk_size=65_536):
                if self._is_stopped():
                    break
                if piece:
                    buf.extend(piece)
                    if max_bytes is not None and len(buf) > max_bytes:
                        raise requests.exceptions.ChunkedEncodingError(
                            f"Oversized HTTP 206 body: received > {max_bytes} bytes"
                        )
        finally:
            with self._active_lock:
                self._active_resps.discard(resp)
        return bytes(buf)

    def _update_resolved_url(self, base_url: str, final_url: str) -> None:
        clean_final = str(final_url or base_url)
        base_p = urlsplit(base_url)
        fin_p = urlsplit(clean_final)
        same_origin = fin_p.netloc.lower() == base_p.netloc.lower() and (
            fin_p.scheme.lower() == base_p.scheme.lower() or fin_p.scheme.lower() == "https"
        )
        hdrs = (
            dict(self._base_headers)
            if same_origin
            else {k: v for k, v in self._base_headers.items() if k.lower() != "authorization"}
        )
        with self._url_lock:
            self._resolved_url = clean_final
            self._cdn_headers = hdrs
            self._url_gen += 1

    def _invalidate_resolved_url(self, failed_gen: int) -> None:
        with self._url_lock:
            if self._url_gen == failed_gen:
                self._resolved_url = None

    def _validate_etag_and_total(
        self, resp: requests.Response, cr_total: int | None, url: str
    ) -> None:
        with self._lock:
            if cr_total is not None:
                if self.total_size is None:
                    self.total_size = cr_total
                elif cr_total != self.total_size:
                    raise _PermanentHTTPError(
                        f"Remote file size changed mid-stream: expected {self.total_size}, "
                        f"got {cr_total} for {url}"
                    )
            raw_etag = (resp.headers.get("ETag") or resp.headers.get("etag") or "").strip()
            if raw_etag:
                if self._etag is None:
                    self._etag = raw_etag
                elif raw_etag != self._etag:
                    raise _PermanentHTTPError(
                        f"Remote ETag changed mid-stream: {self._etag!r} != {raw_etag!r} for {url}"
                    )

    def _init_stream(self) -> None:
        """Fetch the initial Range chunk, resolve CDN URL/total_size, and start Range workers."""
        self._initialized = True
        sess = self._new_session()
        keep_sess_for_fallback = False
        try:
            start = self._start_offset
            end = start + self._range_chunk - 1
            attempt = 0
            while True:
                if self._is_stopped():
                    self._eof = True
                    return
                base_url = self._url_resolver()
                req_headers = dict(self._base_headers)
                req_headers["Range"] = f"bytes={start}-{end}"
                resp: requests.Response | None = None
                try:
                    resp = sess.get(
                        base_url,
                        headers=req_headers,
                        stream=True,
                        timeout=(min(15.0, self.timeout), self.timeout),
                        allow_redirects=True,
                    )
                    code = resp.status_code
                    if code == 416:
                        cr = resp.headers.get("Content-Range", "")
                        if "/" in cr:
                            tail = cr.rsplit("/", 1)[-1].strip()
                            if tail.isdigit():
                                self.total_size = int(tail)
                        resp.close()
                        if self.total_size is not None and start == self.total_size:
                            self._eof = True
                            return
                        raise _PermanentHTTPError(
                            f"HTTP 416 Range Not Satisfiable at pos={start} "
                            f"(expected total_size={self.total_size}) for {base_url}"
                        )
                    if code in _RETRYABLE_STATUS:
                        ra = _parse_retry_after_header(getattr(resp, "headers", None))
                        resp.close()
                        raise _RetryableHTTPError(
                            f"Retryable HTTP status {code} at pos={start}",
                            retry_after=ra,
                        )
                    if 400 <= code < 500:
                        resp.close()
                        raise _PermanentHTTPError(
                            f"Permanent HTTP {code} at pos={start} for {base_url}"
                        )
                    if code == 200:
                        if start > 0:
                            resp.close()
                            raise _PermanentHTTPError(
                                f"Expected HTTP 206 Partial Content for Range bytes={start}-{end}, "
                                f"got 200"
                            )
                        cl = resp.headers.get("Content-Length", "")
                        if cl.isdigit():
                            self.total_size = int(cl)
                        self._fallback_session = sess
                        self._fallback_resp = resp
                        self._fallback_iter = resp.iter_content(chunk_size=self.chunk_size)
                        keep_sess_for_fallback = True
                        return
                    if code != 206:
                        resp.close()
                        raise requests.HTTPError(f"Unexpected HTTP status {code} for {base_url}")

                    cr_start, cr_end, cr_total = _parse_content_range(
                        resp.headers.get("Content-Range")
                    )
                    if cr_start is None or cr_start != start:
                        cr_raw = resp.headers.get("Content-Range", "")
                        resp.close()
                        raise requests.HTTPError(
                            f"Content-Range start mismatch on init: "
                            f"expected {start}, got {cr_raw!r}"
                        )
                    self._validate_etag_and_total(resp, cr_total, base_url)
                    self._update_resolved_url(base_url, str(getattr(resp, "url", "") or base_url))
                    max_init_cap = max(
                        self._range_chunk * 2,
                        (cr_end - cr_start + 1) if cr_end is not None else self._range_chunk * 2,
                    )
                    data = self._read_resp_body(resp, max_bytes=max_init_cap)
                    resp.close()
                    if self._is_stopped():
                        self._eof = True
                        return
                    if cr_end is not None:
                        expected_len = cr_end - cr_start + 1
                    elif self.total_size is not None:
                        expected_len = min(self._range_chunk, max(0, self.total_size - start))
                    else:
                        expected_len = len(data)
                    if not data or len(data) != expected_len:
                        raise requests.exceptions.ChunkedEncodingError(
                            f"Incomplete initial Range chunk at {start}: "
                            f"got {len(data)}/{expected_len} bytes"
                        )
                    self._cur = data
                    self._cur_pos = 0
                    self._worker_base_offset = start + len(data)
                    self._next_dispatch = 1
                    self._next_consume = 1
                    if self.total_size is None:
                        # Server omitted `/total` in Content-Range: seamlessly continue remaining
                        # bytes via sequential `ResumableHTTPStream` rather than truncating.
                        self._fallback_stream = ResumableHTTPStream(
                            url_or_resolver=self._url_resolver,
                            headers=self._base_headers,
                            chunk_size=self.chunk_size,
                            timeout=self.timeout,
                            max_retries=self.max_retries,
                            backoff_base=self.backoff_base,
                            backoff_max=self.backoff_max,
                            session=self._new_session(),
                            sleep_fn=self._sleep,
                            stop_event=self._stop_event,
                            start_offset=self._worker_base_offset,
                        )
                        self._fallback_stream._owns_session = True
                        return
                    remaining = self.total_size - self._worker_base_offset
                    if remaining <= 0:
                        return
                    requested_span = min(self._range_chunk, max(0, self.total_size - start))
                    if 0 < len(data) < requested_span:
                        # Server capped individual Range responses below range_chunk_bytes;
                        # align worker chunk size so subsequent Range requests match cleanly.
                        self._range_chunk = max(1, len(data))
                    rem_chunks = (remaining + self._range_chunk - 1) // self._range_chunk
                    n_spawn = min(self._range_workers, rem_chunks)
                    for idx in range(n_spawn):
                        t = threading.Thread(
                            target=self._range_worker,
                            name=f"hf-range-{idx}",
                            daemon=True,
                        )
                        t.start()
                        self._threads.append(t)
                    return
                except _PermanentHTTPError as exc:
                    if resp is not None:
                        with contextlib.suppress(Exception):
                            resp.close()
                    self._error = exc
                    raise
                except (
                    requests.exceptions.RequestException,
                    urllib3.exceptions.HTTPError,
                    http.client.IncompleteRead,
                    OSError,
                ) as exc:
                    if resp is not None:
                        with contextlib.suppress(Exception):
                            resp.close()
                    if _is_permanent_http_error(exc):
                        self._error = exc
                        raise
                    attempt += 1
                    if attempt > self.max_retries:
                        conn_err = ConnectionError(
                            f"ParallelRangeHTTPStream init failed at byte {start} after "
                            f"{self.max_retries} retries: {exc}"
                        )
                        self._error = conn_err
                        raise conn_err from exc
                    with self._lock:
                        self.retries_performed += 1
                    ra = _extract_retry_after_from_exc(exc)
                    if self._backoff_sleep(attempt, retry_after=ra):
                        self._eof = True
                        return
                except BaseException as exc:
                    if resp is not None:
                        with contextlib.suppress(Exception):
                            resp.close()
                    self._error = exc
                    raise
        finally:
            if not keep_sess_for_fallback:
                with contextlib.suppress(Exception):
                    sess.close()

    def _fetch_one_chunk(self, sess: requests.Session, start: int, end: int) -> bytes | None:
        expected_len = end - start + 1
        attempt = 0
        req_timeout = (min(15.0, self.timeout), self.timeout)
        while True:
            if self._is_stopped():
                return None
            with self._url_lock:
                cached_url = self._resolved_url
                cached_gen = self._url_gen
                cached_hdrs = dict(self._cdn_headers)
            use_cached = cached_url is not None
            target_url = cached_url if use_cached else self._url_resolver()
            req_headers = cached_hdrs if use_cached else dict(self._base_headers)
            req_headers["Range"] = f"bytes={start}-{end}"
            resp: requests.Response | None = None
            try:
                resp = sess.get(
                    target_url,
                    headers=req_headers,
                    stream=True,
                    timeout=req_timeout,
                    allow_redirects=True,
                )
                code = resp.status_code
                if code in (401, 403, 404) and use_cached:
                    # Signed CDN redirect URL likely expired; re-resolve from url_resolver().
                    resp.close()
                    self._invalidate_resolved_url(cached_gen)
                    attempt += 1
                    if attempt > self.max_retries:
                        raise _PermanentHTTPError(
                            f"Permanent HTTP {code} at byte {start} after URL refresh"
                        )
                    with self._lock:
                        self.retries_performed += 1
                    continue
                if code in _RETRYABLE_STATUS:
                    ra = _parse_retry_after_header(getattr(resp, "headers", None))
                    resp.close()
                    raise _RetryableHTTPError(
                        f"Retryable HTTP status {code} at byte {start}",
                        retry_after=ra,
                    )
                if 400 <= code < 500:
                    resp.close()
                    raise _PermanentHTTPError(
                        f"Permanent HTTP {code} at byte {start} for {target_url}"
                    )
                if code != 206:
                    resp.close()
                    raise requests.HTTPError(
                        f"Expected HTTP 206 for Range bytes={start}-{end}, got {code}"
                    )
                cr_start, _cr_end, cr_total = _parse_content_range(
                    resp.headers.get("Content-Range")
                )
                if cr_start is None or cr_start != start:
                    cr_raw = resp.headers.get("Content-Range", "")
                    resp.close()
                    raise requests.HTTPError(
                        f"Content-Range start mismatch: expected {start}, got {cr_raw!r}"
                    )
                self._validate_etag_and_total(resp, cr_total, target_url)
                if not use_cached:
                    self._update_resolved_url(
                        target_url, str(getattr(resp, "url", "") or target_url)
                    )
                data = self._read_resp_body(resp, max_bytes=expected_len + 65_536)
                resp.close()
                if self._is_stopped():
                    return None
                if len(data) != expected_len:
                    raise requests.exceptions.ChunkedEncodingError(
                        f"Incomplete Range chunk at {start}-{end}: "
                        f"got {len(data)}/{expected_len} bytes"
                    )
                return data
            except _PermanentHTTPError:
                if resp is not None:
                    with contextlib.suppress(Exception):
                        resp.close()
                raise
            except (
                requests.exceptions.RequestException,
                urllib3.exceptions.HTTPError,
                http.client.IncompleteRead,
                OSError,
            ) as exc:
                if resp is not None:
                    with contextlib.suppress(Exception):
                        resp.close()
                if _is_permanent_http_error(exc):
                    raise
                if use_cached:
                    self._invalidate_resolved_url(cached_gen)
                attempt += 1
                if attempt > self.max_retries:
                    raise ConnectionError(
                        f"ParallelRangeHTTPStream failed at byte {start} after "
                        f"{self.max_retries} retries: {exc}"
                    ) from exc
                with self._lock:
                    self.retries_performed += 1
                ra = _extract_retry_after_from_exc(exc)
                if self._backoff_sleep(attempt, retry_after=ra):
                    return None

    def _range_worker(self) -> None:
        sess: requests.Session | None = None
        try:
            sess = self._new_session()
            assert self.total_size is not None
            total = self.total_size
            while not self._is_stopped():
                with self._cond:
                    while (
                        not self._is_stopped()
                        and self._error is None
                        and (self._next_dispatch - self._next_consume) >= self._max_ahead
                    ):
                        self._cond.wait(timeout=0.1)
                    if self._is_stopped() or self._error is not None:
                        return
                    seq = self._next_dispatch
                    start = self._worker_base_offset + (seq - 1) * self._range_chunk
                    if start >= total:
                        return
                    self._next_dispatch += 1
                    end = min(total - 1, start + self._range_chunk - 1)
                data = self._fetch_one_chunk(sess, start, end)
                if data is None:
                    return
                with self._cond:
                    if not self._is_stopped() and self._error is None:
                        self._ready[seq] = data
                    self._cond.notify_all()
        except BaseException as exc:
            with self._cond:
                if self._error is None:
                    self._error = exc
                self._local_stop.set()
                self._cond.notify_all()
        finally:
            if sess is not None:
                with contextlib.suppress(Exception):
                    sess.close()

    def _read_fallback_chunk(self) -> bool:
        if self._fallback_iter is None or self._is_stopped():
            self._eof = True
            return False
        for piece in self._fallback_iter:
            if self._is_stopped():
                self._eof = True
                return False
            if piece:
                self._cur = piece
                self._cur_pos = 0
                return True
        if self.total_size is not None and self.pos < self.total_size:
            raise requests.exceptions.ChunkedEncodingError(
                f"Premature EOF at {self.pos}/{self.total_size} bytes"
            )
        self._eof = True
        return False

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        """Read up to `len(b)` sequential bytes into buffer `b`, advancing `self.pos`."""
        if self.closed:
            raise ValueError("I/O operation on closed ParallelRangeHTTPStream.")
        if len(b) == 0:
            return 0
        if not self._initialized:
            self._init_stream()
        if self._error is not None:
            raise self._error
        if self._cur_pos >= len(self._cur):
            if self._eof or self._is_stopped():
                self._eof = True
                return 0
            if self._fallback_stream is not None:
                n_fb = self._fallback_stream.readinto(b)
                if n_fb > 0:
                    self.pos += n_fb
                else:
                    self._eof = True
                return n_fb
            if self._fallback_iter is not None:
                if not self._read_fallback_chunk():
                    return 0
            else:
                with self._cond:
                    while self._next_consume not in self._ready:
                        if self._error is not None:
                            raise self._error
                        if self._is_stopped():
                            self._eof = True
                            return 0
                        if (
                            self.total_size is not None
                            and self._worker_base_offset
                            + (self._next_consume - 1) * self._range_chunk
                            >= self.total_size
                        ):
                            self._eof = True
                            return 0
                        self._cond.wait(timeout=0.1)
                    self._cur = self._ready.pop(self._next_consume)
                    self._cur_pos = 0
                    self._next_consume += 1
                    self._cond.notify_all()
        avail = len(self._cur) - self._cur_pos
        if avail <= 0:
            return 0
        n = min(len(b), avail)
        end = self._cur_pos + n
        b[:n] = self._cur[self._cur_pos : end]
        self._cur_pos = end
        if self._cur_pos >= len(self._cur):
            self._cur = b""
            self._cur_pos = 0
        self.pos += n
        return n

    def close(self) -> None:
        """Stop background Range workers, release buffered chunks, and close HTTP sessions."""
        self._local_stop.set()
        with self._cond:
            self._cond.notify_all()
        with self._active_lock:
            active_now = list(self._active_resps)
        for r_obj in active_now:
            with contextlib.suppress(Exception):
                r_obj.close()
        deadline = time.monotonic() + 3.0
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=max(0.0, deadline - time.monotonic()))
        self._threads.clear()
        with self._cond:
            self._ready.clear()
            self._cur = b""
            self._cur_pos = 0
        if self._fallback_stream is not None:
            with contextlib.suppress(Exception):
                self._fallback_stream.close()
            self._fallback_stream = None
        if self._fallback_resp is not None:
            with contextlib.suppress(Exception):
                self._fallback_resp.close()
            self._fallback_resp = None
            self._fallback_iter = None
        if self._fallback_session is not None:
            with contextlib.suppress(Exception):
                self._fallback_session.close()
            self._fallback_session = None
        super().close()


def open_hf_resumable_stream(
    repo_id: str,
    filename: str,
    hf_token: str | None,
    http_cfg: HttpStreamConfig,
    stop_event: threading.Event | None = None,
    session: requests.Session | None = None,
    start_offset: int = 0,
) -> ResumableHTTPStream | ParallelRangeHTTPStream:
    """Create a resumable HTTP stream backed by Hugging Face Hub dataset file URL.

    When `http_cfg.parallel_range_workers > 1` (and no explicit `session` override is given),
    uses `ParallelRangeHTTPStream` with bounded keep-alive short Range chunks and optional
    `SO_RCVBUF` shaping to eliminate single-flow TCP sawtooth drops. Otherwise reuses a
    thread-local pooled `requests.Session` with `ResumableHTTPStream`.
    """
    headers: dict[str, str] = {}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    def _resolve() -> str:
        return hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")

    parallel_workers = max(1, int(getattr(http_cfg, "parallel_range_workers", 1)))
    rcvbuf_bytes = max(0, int(getattr(http_cfg, "socket_rcvbuf_bytes", 0)))
    if session is None and parallel_workers > 1:
        return ParallelRangeHTTPStream(
            url_or_resolver=_resolve,
            headers=headers,
            chunk_size=http_cfg.chunk_size_bytes,
            timeout=http_cfg.timeout_sec,
            max_retries=http_cfg.max_retries,
            backoff_base=http_cfg.backoff_base_sec,
            backoff_max=http_cfg.backoff_max_sec,
            stop_event=stop_event,
            start_offset=start_offset,
            range_workers=parallel_workers,
            range_chunk_bytes=int(getattr(http_cfg, "range_chunk_bytes", 524_288)),
            socket_rcvbuf_bytes=rcvbuf_bytes,
        )

    use_session = (
        session
        if session is not None
        else _get_thread_local_http_session(socket_rcvbuf_bytes=rcvbuf_bytes)
    )

    return ResumableHTTPStream(
        url_or_resolver=_resolve,
        headers=headers,
        chunk_size=http_cfg.chunk_size_bytes,
        timeout=http_cfg.timeout_sec,
        max_retries=http_cfg.max_retries,
        backoff_base=http_cfg.backoff_base_sec,
        backoff_max=http_cfg.backoff_max_sec,
        session=use_session,
        stop_event=stop_event,
        start_offset=start_offset,
    )


_DEFAULT_OPEN_HF_RESUMABLE_STREAM = open_hf_resumable_stream


def _open_hf_stream_at_offset(
    repo_id: str,
    filename: str,
    hf_token: str | None,
    http_cfg: HttpStreamConfig,
    stop_event: threading.Event | None = None,
    start_offset: int = 0,
) -> tuple[Any, int]:
    """Open HF stream with optional `stop_event`/`start_offset`; return `(stream, offset)`."""
    req_off = max(0, int(start_offset))
    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "hf_token": hf_token,
        "http_cfg": http_cfg,
    }
    eff_off = 0
    try:
        sig = inspect.signature(open_hf_resumable_stream)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if stop_event is not None and ("stop_event" in sig.parameters or has_var_kw):
            kwargs["stop_event"] = stop_event
        if req_off > 0 and ("start_offset" in sig.parameters or has_var_kw):
            kwargs["start_offset"] = req_off
            eff_off = req_off
    except (TypeError, ValueError):
        pass
    return open_hf_resumable_stream(**kwargs), eff_off


def _open_hf_stream_compat(
    repo_id: str,
    filename: str,
    hf_token: str | None,
    http_cfg: HttpStreamConfig,
    stop_event: threading.Event | None = None,
) -> Any:
    """Call `open_hf_resumable_stream`, forwarding `stop_event` when accepted."""
    stream, _ = _open_hf_stream_at_offset(
        repo_id=repo_id,
        filename=filename,
        hf_token=hf_token,
        http_cfg=http_cfg,
        stop_event=stop_event,
        start_offset=0,
    )
    return stream


def _parse_tar_octal_or_base256(field: bytes) -> int | None:
    """Parse a 12-byte POSIX USTAR octal or GNU base-256 integer field."""
    if not field:
        return None
    if field[0] & 0x80:
        if field[0] & 0x40:
            return None  # Reject negative GNU base-256 values
        # GNU base-256 big-endian non-negative integer (high bit marks base-256).
        val = field[0] & 0x7F
        for b in field[1:]:
            val = (val << 8) | b
        return val
    raw = field.split(b"\x00", 1)[0].strip()
    if not raw:
        return 0
    try:
        return int(raw, 8)
    except ValueError:
        return None


def _scan_tar_headers_in_chunk(chunk: bytes, base_offset: int) -> list[tuple[int, int]]:
    """Scan 512-byte boundaries in `chunk` for verified USTAR/GNU image headers `(abs_off, pid)`."""
    n = len(chunk)
    if n < 512:
        return []
    found: list[tuple[int, int]] = []
    for rel in range(0, n - 511, 512):
        hdr = chunk[rel : rel + 512]
        if hdr[257:262] != b"ustar":
            continue
        typeflag = hdr[156:157]
        if typeflag not in (b"0", b"\x00"):
            continue
        chk_raw = hdr[148:156].split(b"\x00", 1)[0].strip()
        if not chk_raw:
            continue
        try:
            expected_chk = int(chk_raw, 8)
        except ValueError:
            continue
        actual_chk = sum(hdr[:148]) + 256 + sum(hdr[156:512])
        if actual_chk != expected_chk:
            continue
        size = _parse_tar_octal_or_base256(hdr[124:136])
        if size is None or size < 0:
            continue
        # If the next 512-byte header boundary also lies within `chunk`, cross-check it as either
        # EOF zero-block or another valid tar header to eliminate false positives completely.
        next_rel = rel + 512 + (((size + 511) // 512) * 512)
        if next_rel + 512 <= n:
            nxt = chunk[next_rel : next_rel + 512]
            if any(nxt) and nxt[257:262] != b"ustar":
                continue
        name_b = hdr[:100].split(b"\x00", 1)[0]
        # POSIX USTAR ("ustar\x00") uses bytes 345:500 as prefix; GNU tar stores timestamps there.
        prefix_b = hdr[345:500].split(b"\x00", 1)[0] if hdr[257:263] == b"ustar\x00" else b""
        try:
            name_s = name_b.decode("utf-8", errors="strict")
            if prefix_b:
                name_s = f"{prefix_b.decode('utf-8', errors='strict')}/{name_s}"
        except UnicodeDecodeError:
            continue
        mp = Path(name_s)
        if not mp.stem.isdigit() or mp.suffix.lower() not in _IMAGE_EXTS:
            continue
        found.append((base_offset + rel, int(mp.stem)))
    return found


def _probe_booru_tar_start_offset(
    *,
    repo_id: str,
    tar_rel: str,
    seek_target_pid: int,
    hf_token: str | None,
    http_cfg: HttpStreamConfig,
    stop_event: threading.Event | None = None,
    range_fetch_fn: Callable[[int, int], tuple[bytes, int | None]] | None = None,
    min_archive_bytes: int = 16 * 1024 * 1024,
    probe_window_bytes: int = 2 * 1024 * 1024,
    stop_span_bytes: int = 24 * 1024 * 1024,
    max_probes: int = 7,
) -> tuple[int, int | None]:
    """Binary-search a sorted remote booru `.tar` via HTTP Range to find a safe resume offset.

    Returns `(safe_header_offset, header_pid)` where `safe_header_offset` is a verified 512-byte
    USTAR header with `header_pid < seek_target_pid`, or `(0, None)` on any uncertainty or
    non-monotonic archive ordering.
    """
    if seek_target_pid <= 0:
        return 0, None

    if range_fetch_fn is None:
        headers: dict[str, str] = {"Accept-Encoding": "identity"}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
        url = hf_hub_url(repo_id=repo_id, filename=tar_rel, repo_type="dataset")
        sess = _get_thread_local_http_session()

        def _http_fetch(start: int, end: int) -> tuple[bytes, int | None]:
            req_h = dict(headers)
            req_h["Range"] = f"bytes={start}-{end}"
            resp = sess.get(
                url,
                headers=req_h,
                timeout=min(15.0, float(http_cfg.timeout_sec)),
                allow_redirects=True,
            )
            try:
                if resp.status_code != 206:
                    return b"", None
                cr_start, _cr_end, cr_total = _parse_content_range(
                    resp.headers.get("Content-Range")
                )
                if cr_start is None or cr_start != start:
                    return b"", None
                return resp.content, cr_total
            finally:
                resp.close()

        fetch = _http_fetch
    else:
        fetch = range_fetch_fn

    try:
        if stop_event is not None and stop_event.is_set():
            return 0, None
        head_chunk, total_size = fetch(0, min(131_071, max(4095, probe_window_bytes - 1)))
        if total_size is None or total_size < min_archive_bytes or not head_chunk:
            return 0, None
        head_hdrs = _scan_tar_headers_in_chunk(head_chunk, 0)
        if not head_hdrs:
            return 0, None
        if any(head_hdrs[i][1] < head_hdrs[i - 1][1] for i in range(1, len(head_hdrs))):
            return 0, None
        first_off, first_pid = head_hdrs[0]
        if first_pid >= seek_target_pid:
            return 0, None

        lo = first_off
        hi = total_size
        best_off = first_off
        best_pid = first_pid
        hi_off = total_size
        hi_pid: int | None = None
        win = max(65_536, int(probe_window_bytes))

        for _ in range(max(1, int(max_probes))):
            if stop_event is not None and stop_event.is_set():
                break
            if (hi - lo) <= stop_span_bytes:
                break
            mid = ((lo + hi) // 2) & ~511
            if mid <= lo or mid >= hi:
                break
            end = min(total_size - 1, mid + win - 1)
            buf, _ = fetch(mid, end)
            if not buf:
                break
            hdrs = _scan_tar_headers_in_chunk(buf, mid)
            if not hdrs:
                # Landed inside an image larger than `win`; try one adjacent window forward.
                alt_mid = (mid + win) & ~511
                if alt_mid >= hi:
                    break
                buf2, _ = fetch(alt_mid, min(total_size - 1, alt_mid + win - 1))
                hdrs = _scan_tar_headers_in_chunk(buf2, alt_mid) if buf2 else []
                if not hdrs:
                    break

            # Abort immediately if archive order is not monotonically non-decreasing in post_id.
            if any(hdrs[i][1] < hdrs[i - 1][1] for i in range(1, len(hdrs))):
                return 0, None
            for h_off, h_pid in hdrs:
                if h_off > best_off and h_pid < best_pid:
                    return 0, None
                if hi_pid is not None and h_off < hi_off and h_pid > hi_pid:
                    return 0, None
                if hi_pid is not None and h_off > hi_off and h_pid < hi_pid:
                    return 0, None
            f_off, f_pid = hdrs[0]
            l_off, l_pid = hdrs[-1]

            if l_pid < seek_target_pid:
                best_off, best_pid = l_off, l_pid
                if l_off <= lo:
                    break
                lo = l_off
            elif f_pid >= seek_target_pid:
                if f_off < hi_off:
                    hi_off, hi_pid = f_off, f_pid
                hi = f_off if f_off < hi else mid
            else:
                for h_off, h_pid in hdrs:
                    if h_pid < seek_target_pid:
                        best_off, best_pid = h_off, h_pid
                    else:
                        break
                break
        return (best_off, best_pid) if best_off > 0 else (0, None)
    except Exception as exc:
        logger.debug("HTTP Range binary-search probe skipped for %s (%s).", tar_rel, exc)
        return 0, None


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
    archive_offset: int = 0
    archive_next_offset: int = 0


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
            if "bucket" in col_names:
                bucket_col = pc.cast(table.column("bucket"), pa.int16())
                bucket_ok = pc.is_in(bucket_col, value_set=pa.array(norm_buckets, type=pa.int16()))
                mask = _and_mask(mask, pc.fill_null(bucket_ok, False))
            else:
                id_i64 = pc.cast(id_col, pa.int64())
                non_neg = pc.fill_null(pc.greater_equal(id_i64, 0), False)
                id_filled = pc.fill_null(id_i64, 0)
                # Compute `id % 1000` using divide/multiply/subtract for older PyArrow
                # compatibility (Colab versions lack `pc.remainder` / `pc.modulo`).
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
    "sensitive": "sensitive",
    "safe": "sensitive",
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


_DANBOORU_INDEX_BUCKETS_PER_RG = 10
_DANBOORU_INDEX_MAX_RG_ROWS = 250_000
_DANBOORU_INDEX_INMEM_SORT_MAX_ROWS = 1_000_000
_DANBOORU_INDEX_SPILL_BUCKETS_PER_PART = 50


def _append_bucket_column(table: pa.Table) -> pa.Table:
    """Append an `int16` `bucket = id % 1000` column if `"id"` is present and `"bucket"` is not."""
    if "bucket" in table.column_names or "id" not in table.column_names:
        return table
    id_i64 = pc.fill_null(pc.cast(table.column("id"), pa.int64()), 0)
    rem = pc.subtract(id_i64, pc.multiply(pc.divide(id_i64, 1000), 1000))
    rem = pc.if_else(pc.less(rem, 0), pc.add(rem, 1000), rem)
    return table.append_column("bucket", pc.cast(rem, pa.int16()))


def _write_bucket_sorted_table(
    writer: pq.ParquetWriter,
    table: pa.Table,
    *,
    buckets_per_rg: int = _DANBOORU_INDEX_BUCKETS_PER_RG,
    max_rg_rows: int = _DANBOORU_INDEX_MAX_RG_ROWS,
) -> None:
    """Sort `table` by `bucket` and emit bucket-aligned row groups for Parquet footer pruning."""
    if table.num_rows == 0:
        return
    if "bucket" not in table.column_names:
        writer.write_table(table, row_group_size=max_rg_rows)
        return
    sorted_tbl = table.sort_by([("bucket", "ascending")])
    b_np = sorted_tbl.column("bucket").to_numpy(zero_copy_only=False)
    start_b = (int(b_np[0]) // buckets_per_rg) * buckets_per_rg
    end_b = ((int(b_np[-1]) // buckets_per_rg) + 1) * buckets_per_rg
    edges = np.arange(start_b, end_b + 1, buckets_per_rg, dtype=np.int16)
    bounds = np.searchsorted(b_np, edges, side="left")
    for idx in range(len(bounds) - 1):
        s = int(bounds[idx])
        e = int(bounds[idx + 1])
        if e > s:
            writer.write_table(sorted_tbl.slice(s, e - s), row_group_size=max_rg_rows)


def _find_parquet_column_index(pf: pq.ParquetFile, col_name: str) -> int | None:
    """Locate the physical Parquet column index for `col_name` (or None if absent)."""
    meta = pf.metadata
    if meta is None or meta.num_row_groups <= 0:
        return None
    rg0 = meta.row_group(0)
    for col_idx in range(rg0.num_columns):
        if rg0.column(col_idx).path_in_schema == col_name:
            return col_idx
    return None


def _prune_row_groups_by_bucket(
    pf: pq.ParquetFile,
    norm_target_buckets: list[int],
) -> tuple[list[int], bool]:
    """Prune Parquet row groups via `bucket` column min/max footer statistics.

    Returns:
        `(candidate_row_groups, used_bucket_stats)` where `used_bucket_stats` is True when the
        Parquet file contains a `bucket` column and footer min/max pruning was applied.
    """
    num_rgs = pf.metadata.num_row_groups
    if not norm_target_buckets:
        return [], True
    bucket_col_idx = _find_parquet_column_index(pf, "bucket")
    if bucket_col_idx is None:
        return list(range(num_rgs)), False

    meta = pf.metadata
    candidates: list[int] = []
    n_targets = len(norm_target_buckets)
    for rg_idx in range(num_rgs):
        stats = meta.row_group(rg_idx).column(bucket_col_idx).statistics
        if stats is not None and stats.has_min_max:
            rg_min = int(stats.min)
            rg_max = int(stats.max)
            pos = bisect.bisect_left(norm_target_buckets, rg_min)
            if pos >= n_targets or norm_target_buckets[pos] > rg_max:
                continue
        candidates.append(rg_idx)
    return candidates, True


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
    """Stream `posts-snapshot.parquet` row-group by row-group and save a bucket-sorted index.

    Applies vectorized `pyarrow.compute` filtering across parallel worker threads, appends an
    `int16` `bucket = id % 1000` column, and writes rows sorted by `bucket` into compact
    bucket-aligned row groups so downstream `load_booru_parquet_records(target_buckets=...)`
    prunes non-matching row groups directly via Parquet footer min/max statistics. Keeps peak
    RAM bounded via partitioned spilling when kept rows exceed 1M.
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
    spill_dir = index_output_path.parent / (
        f".{index_output_path.name}.spill_{os.getpid()}_{threading.get_ident()}"
    )

    writer: pq.ParquetWriter | None = None
    total_rows_read = 0
    written_rows = 0
    num_rgs = pf.metadata.num_row_groups
    schema_out: pa.Schema | None = None
    effective_cap = None if target_buckets is not None else max_candidates
    n_workers = min(8, max(1, os.cpu_count() or 4), max(1, num_rgs))
    worker_pfs: list[pq.ParquetFile] = []
    worker_pfs_lock = threading.Lock()
    buffered_tables: list[pa.Table] = []
    spill_writers: dict[int, pq.ParquetWriter] = {}
    spill_paths: dict[int, Path] = {}
    spilled = False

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
        filtered = _append_bucket_column(filtered)
        return n_raw, filtered

    def _spill_table(tbl: pa.Table) -> None:
        if tbl.num_rows == 0:
            return
        if "bucket" not in tbl.column_names:
            part_id = 0
            p_writer = spill_writers.get(part_id)
            if p_writer is None:
                spill_dir.mkdir(parents=True, exist_ok=True)
                p_path = spill_dir / f"part_{part_id:03d}.parquet"
                spill_paths[part_id] = p_path
                p_writer = pq.ParquetWriter(p_path, tbl.schema, compression=compression)
                spill_writers[part_id] = p_writer
            p_writer.write_table(tbl)
            return

        sorted_chunk = tbl.sort_by([("bucket", "ascending")])
        b_np = sorted_chunk.column("bucket").to_numpy(zero_copy_only=False)
        part_step = _DANBOORU_INDEX_SPILL_BUCKETS_PER_PART
        start_p = int(b_np[0]) // part_step
        end_p = (int(b_np[-1]) // part_step) + 1
        edges = np.arange(start_p * part_step, (end_p + 1) * part_step, part_step, dtype=np.int16)
        bounds = np.searchsorted(b_np, edges, side="left")
        spill_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(len(bounds) - 1):
            s = int(bounds[idx])
            e = int(bounds[idx + 1])
            if e <= s:
                continue
            part_id = start_p + idx
            p_writer = spill_writers.get(part_id)
            if p_writer is None:
                p_path = spill_dir / f"part_{part_id:03d}.parquet"
                spill_paths[part_id] = p_path
                p_writer = pq.ParquetWriter(p_path, sorted_chunk.schema, compression=compression)
                spill_writers[part_id] = p_writer
            p_writer.write_table(sorted_chunk.slice(s, e - s))

    def _accept_filtered(filtered: pa.Table) -> None:
        nonlocal schema_out, written_rows, spilled
        if schema_out is None:
            schema_out = filtered.schema
        if effective_cap is not None and written_rows + filtered.num_rows > effective_cap:
            filtered = filtered.slice(0, max(0, effective_cap - written_rows))
        if filtered.num_rows <= 0:
            return
        written_rows += filtered.num_rows
        if spilled:
            _spill_table(filtered)
            return
        buffered_tables.append(filtered)
        if written_rows > _DANBOORU_INDEX_INMEM_SORT_MAX_ROWS:
            spilled = True
            for prev_tbl in buffered_tables:
                _spill_table(prev_tbl)
            buffered_tables.clear()

    replaced = False
    try:
        if n_workers <= 1 or num_rgs <= 2:
            for rg_idx in range(num_rgs):
                n_raw, filtered = _read_and_filter_rg(rg_idx, pf)
                total_rows_read += n_raw
                _accept_filtered(filtered)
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
                    with worker_pfs_lock:
                        worker_pfs.append(w_pf)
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
                    _accept_filtered(filtered)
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

        out_schema = schema_out
        if out_schema is None:
            fields = [pf.schema_arrow.field(c) for c in present]
            if "id" in col_names and "bucket" not in col_names:
                fields.append(pa.field("bucket", pa.int16()))
            out_schema = pa.schema(fields)

        writer = pq.ParquetWriter(tmp_path, out_schema, compression=compression)
        if spilled:
            for p_writer in spill_writers.values():
                p_writer.close()
            spill_writers.clear()
            for part_id in sorted(spill_paths):
                p_path = spill_paths[part_id]
                part_tbl = pq.read_table(p_path)
                _write_bucket_sorted_table(writer, part_tbl)
                del part_tbl
                p_path.unlink(missing_ok=True)
        elif buffered_tables:
            combined = (
                buffered_tables[0]
                if len(buffered_tables) == 1
                else pa.concat_tables(buffered_tables)
            )
            buffered_tables.clear()
            _write_bucket_sorted_table(writer, combined)
            del combined
        else:
            writer.write_table(out_schema.empty_table())

        writer.close()
        writer = None
        tmp_path.replace(index_output_path)
        replaced = True
    finally:
        for p_writer in spill_writers.values():
            try:
                p_writer.close()
            except Exception:
                pass
        spill_writers.clear()
        if spill_dir.exists():
            shutil.rmtree(spill_dir, ignore_errors=True)
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        for w_pf in worker_pfs:
            _close_parquet_file(w_pf)
        _close_parquet_file(pf)
        if not replaced:
            tmp_path.unlink(missing_ok=True)
    logger.info(
        "Saved bucket-sorted Danbooru index to %s (%d kept / %d scanned rows, codec=%s).",
        index_output_path,
        written_rows,
        total_rows_read,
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
    pf_meta = pq.ParquetFile(index_path)
    try:
        num_rows = int(pf_meta.metadata.num_rows)
    finally:
        _close_parquet_file(pf_meta)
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
    stats_worker_pfs: list[pq.ParquetFile] = []
    stats_worker_pfs_lock = threading.Lock()
    try:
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
                    with stats_worker_pfs_lock:
                        stats_worker_pfs.append(w_pf)
                return _scan_rg(rg_idx, w_pf)

            with ThreadPoolExecutor(
                max_workers=n_workers, thread_name_prefix="danbooru-stats"
            ) as ex:
                for n_r, la, lc, ly in ex.map(_worker_scan, range(num_rgs)):
                    total_clean += n_r
                    artist_counts.update(la)
                    char_counts.update(lc)
                    for y_val, arr in ly.items():
                        year_chunks[y_val].append(arr)
    finally:
        for w_pf in stats_worker_pfs:
            _close_parquet_file(w_pf)
        _close_parquet_file(pf)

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
        tmp_cache = cache_path.with_suffix(".json.tmp")
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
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
            tmp_cache.unlink(missing_ok=True)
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
    try:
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
                    years = pc.fill_null(
                        pc.cast(pc.year(c_col), pa.int32(), safe=False), 0
                    ).to_pylist()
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
        has_bucket_col = "bucket" in col_names
        read_cols = (
            [*present, "bucket"] if (has_bucket_col and target_buckets is not None) else present
        )
        num_rgs = pf.metadata.num_row_groups
        compression = _local_parquet_compression()

        norm_target_buckets = (
            sorted({int(b) % 1000 for b in target_buckets}) if target_buckets is not None else None
        )
        if norm_target_buckets is not None:
            if not norm_target_buckets:
                return []
            candidate_rgs, used_bucket_stats = _prune_row_groups_by_bucket(pf, norm_target_buckets)
            if not candidate_rgs:
                return []
        else:
            candidate_rgs = list(range(num_rgs))
            used_bucket_stats = False

        # Fast C++ multi-threaded batch read when footer min/max pruning already narrowed
        # `candidate_rgs` (avoids Python ThreadPoolExecutor & redundant ParquetFile opens while
        # bounding RAM to ~250k raw rows per chunk).
        if used_bucket_stats and index_output_path is None and max_rows is None:
            meta = pf.metadata
            rg_batch: list[int] = []
            rg_batch_rows = 0
            max_chunk_rows = _DANBOORU_INDEX_MAX_RG_ROWS

            def _flush_rg_batch(batch_rgs: list[int]) -> None:
                table = pf.read_row_groups(batch_rgs, columns=read_cols, use_threads=True)
                filtered = _filter_danbooru_table_vectorized(
                    table,
                    min_short_side=min_short_side,
                    min_file_bytes=min_file_bytes,
                    max_aspect_ratio=max_aspect_ratio,
                    min_score=min_score,
                    target_buckets=norm_target_buckets,
                )
                del table
                if filtered.num_rows > 0:
                    records.extend(_danbooru_table_to_records(filtered, present, source_name))
                del filtered

            for rg_idx in candidate_rgs:
                rg_rows = int(meta.row_group(rg_idx).num_rows)
                if rg_batch and (rg_batch_rows + rg_rows) > max_chunk_rows:
                    _flush_rg_batch(rg_batch)
                    rg_batch = []
                    rg_batch_rows = 0
                rg_batch.append(rg_idx)
                rg_batch_rows += rg_rows
            if rg_batch:
                _flush_rg_batch(rg_batch)
            return records

        # Fast bounded-memory parallel read + vectorized filter for legacy unsorted indexes.
        if index_output_path is None and max_rows is None and len(candidate_rgs) > 2:
            # Cap concurrent Arrow row-group reads to prevent multi-GB RAM spikes on 16GB hosts.
            n_workers = min(4, max(1, (os.cpu_count() or 4) // 2), len(candidate_rgs))
            norm_target_set = (
                pa.array(norm_target_buckets, type=pa.int64())
                if (norm_target_buckets and not used_bucket_stats)
                else None
            )
            tls = threading.local()
            load_worker_pfs: list[pq.ParquetFile] = []
            load_worker_pfs_lock = threading.Lock()

            def _worker_load_rg(rg_idx: int) -> list[BooruRecord]:
                w_pf = getattr(tls, "pf", None)
                if w_pf is None:
                    w_pf = pq.ParquetFile(parquet_path)
                    tls.pf = w_pf
                    with load_worker_pfs_lock:
                        load_worker_pfs.append(w_pf)
                if norm_target_buckets is not None and not used_bucket_stats:
                    if "id" in col_names:
                        id_tbl = w_pf.read_row_group(rg_idx, columns=["id"])
                        id_col = id_tbl.column("id")
                        id_i64 = pc.cast(id_col, pa.int64())
                        id_filled = pc.fill_null(id_i64, 0)
                        bucket_arr = pc.subtract(
                            id_filled, pc.multiply(pc.divide(id_filled, 1000), 1000)
                        )
                        b_mask = pc.and_(
                            pc.and_(pc.is_valid(id_col), pc.greater_equal(id_filled, 0)),
                            pc.fill_null(pc.is_in(bucket_arr, value_set=norm_target_set), False),
                        )
                        del id_tbl
                        if not pc.any(b_mask).as_py():
                            return []
                table = w_pf.read_row_group(rg_idx, columns=read_cols)
                filtered = _filter_danbooru_table_vectorized(
                    table,
                    min_short_side=min_short_side,
                    min_file_bytes=min_file_bytes,
                    max_aspect_ratio=max_aspect_ratio,
                    min_score=min_score,
                    target_buckets=norm_target_buckets,
                )
                del table
                return _danbooru_table_to_records(filtered, present, source_name)

            try:
                with ThreadPoolExecutor(
                    max_workers=n_workers, thread_name_prefix="danbooru-load"
                ) as ex:
                    pending: list[Any] = []
                    next_pos = 0
                    total_cands = len(candidate_rgs)
                    window = max(2, n_workers)
                    while next_pos < total_cands and len(pending) < window:
                        pending.append(ex.submit(_worker_load_rg, candidate_rgs[next_pos]))
                        next_pos += 1
                    while pending:
                        fut = pending.pop(0)
                        chunk = fut.result()
                        if chunk:
                            records.extend(chunk)
                        if next_pos < total_cands:
                            pending.append(ex.submit(_worker_load_rg, candidate_rgs[next_pos]))
                            next_pos += 1
            finally:
                for w_pf in load_worker_pfs:
                    _close_parquet_file(w_pf)
            return records

        writer: pq.ParquetWriter | None = None
        tmp_index_path: Path | None = None
        if index_output_path is not None:
            index_output_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_index_path = index_output_path.with_suffix(".parquet.tmp")
            tmp_index_path.unlink(missing_ok=True)

        schema_out: pa.Schema | None = None
        replaced = False
        try:
            for rg_idx in candidate_rgs:
                table = pf.read_row_group(rg_idx, columns=read_cols)
                if schema_out is None:
                    schema_out = table.schema

                filtered = _filter_danbooru_table_vectorized(
                    table,
                    min_short_side=min_short_side,
                    min_file_bytes=min_file_bytes,
                    max_aspect_ratio=max_aspect_ratio,
                    min_score=min_score,
                    target_buckets=norm_target_buckets,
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
            if writer is not None:
                writer.close()
                writer = None
            if tmp_index_path is not None and index_output_path is not None:
                tmp_index_path.replace(index_output_path)
                replaced = True
        finally:
            if writer is not None:
                writer.close()
            if tmp_index_path is not None and not replaced:
                tmp_index_path.unlink(missing_ok=True)

        return records
    finally:
        _close_parquet_file(pf)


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
        sample_rng = _deterministic_sample_rng(seed, source_name, pid)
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
        sample_rng = _deterministic_sample_rng(seed, source_name, *item_key)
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
    require_512: bool = True,
    stop_event: threading.Event | None = None,
    extra_stop_event: threading.Event | None = None,
    start_offset: int = 0,
    seek_target_pid: int | None = None,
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

    def _stopped() -> bool:
        return (stop_event is not None and stop_event.is_set()) or (
            extra_stop_event is not None and extra_stop_event.is_set()
        )

    eff_stop = stop_event or extra_stop_event
    req_start_offset = max(0, int(start_offset))
    probed_pid: int | None = None
    if (
        req_start_offset == 0
        and seek_target_pid is not None
        and open_hf_resumable_stream is _DEFAULT_OPEN_HF_RESUMABLE_STREAM
    ):
        req_start_offset, probed_pid = _probe_booru_tar_start_offset(
            repo_id=repo_id,
            tar_rel=tar_rel,
            seek_target_pid=int(seek_target_pid),
            hf_token=cfg.env.hf_token,
            http_cfg=cfg.http_stream,
            stop_event=eff_stop,
        )

    if req_start_offset > 0:
        logger.info(
            "Opening %s archive %s (bucket=%04d, wanted=%d posts, resume_offset=%.1f MB%s)...",
            source_name,
            tar_rel,
            bucket,
            len(wanted_map),
            req_start_offset / (1024**2),
            f", probed_pid~{probed_pid}" if probed_pid is not None else "",
        )
    else:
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
    pending_pids = set(wanted_map.keys())
    if req_start_offset > 0 and probed_pid is not None:
        pruned_pending = {pid for pid in pending_pids if pid >= probed_pid}
        if pruned_pending:
            pending_pids = pruned_pending
        else:
            req_start_offset = 0
            probed_pid = None

    def _run_from_offset(run_off: int) -> Iterator[RawStreamSample]:
        nonlocal scanned, matched, yielded, consecutive_misses, next_warn_at
        stream_obj, actual_start_offset = _open_hf_stream_at_offset(
            repo_id=repo_id,
            filename=tar_rel,
            hf_token=cfg.env.hf_token,
            http_cfg=cfg.http_stream,
            stop_event=eff_stop,
            start_offset=run_off,
        )
        with stream_obj as http_stream:
            with tarfile.open(fileobj=http_stream, mode="r|", bufsize=tar_bufsize) as tf:
                for member in tf:
                    if _stopped() or not pending_pids:
                        break
                    if not member.isfile():
                        continue
                    scanned += 1
                    member_path = Path(member.name)
                    stem = member_path.stem
                    if not stem.isdigit() or member_path.suffix.lower() not in _IMAGE_EXTS:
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
                    pending_pids.discard(pid)
                    consecutive_misses = 0
                    next_warn_at = miss_warn_interval

                    sample_uid = f"{pool}:{source_name}:{pid}"
                    if state_db is not None and _is_sample_complete(
                        state_db,
                        sample_uid,
                        require_1024=require_1024,
                        require_512=require_512,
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
                        sample_rng = _deterministic_sample_rng(seed, source_name, pid)
                        fmt_512 = format_booru_prompt(
                            rec, max_text_len_512, sample_rng, tok_counter
                        )
                        fmt_1024 = (
                            format_booru_prompt(
                                rec,
                                max_text_len_1024,
                                _deterministic_sample_rng(seed, source_name, pid),
                                tok_counter,
                            )
                            if pool == "golden"
                            else ""
                        )
                        fn_512 = None
                        fn_1024 = None
                    abs_off = actual_start_offset + int(member.offset)
                    abs_next_off = (
                        actual_start_offset
                        + int(member.offset_data)
                        + (((int(member.size) + 511) // 512) * 512)
                    )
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
                        archive_offset=abs_off,
                        archive_next_offset=abs_next_off,
                    )
                    if not pending_pids:
                        break

    try:
        fallback_reason: str | None = None
        try:
            yield from _run_from_offset(req_start_offset)
            if req_start_offset > 0 and scanned == 0 and yielded == 0 and not _stopped():
                fallback_reason = "0 tar entries at resume offset (stale cursor or zero block)"
        except (tarfile.TarError, requests.HTTPError, ConnectionError, OSError) as resume_exc:
            if (
                req_start_offset > 0
                and yielded == 0
                and not _stopped()
                and not isinstance(resume_exc, InterruptedError)
            ):
                fallback_reason = f"{type(resume_exc).__name__}: {resume_exc}"
            else:
                raise
        if fallback_reason is not None:
            logger.warning(
                "Resuming %s archive %s at offset %d failed (%s); falling back to byte 0.",
                source_name,
                tar_rel,
                req_start_offset,
                fallback_reason,
            )
            pending_pids = set(wanted_map.keys())
            scanned = 0
            matched = 0
            consecutive_misses = 0
            next_warn_at = miss_warn_interval
            yield from _run_from_offset(0)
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
    worker_id: int = 0,
    num_workers: int = 1,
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
                _retry_http_op(
                    lambda: hf_hub_download(
                        repo_id=repo_id,
                        filename=metadata_file,
                        repo_type="dataset",
                        token=cfg.env.hf_token,
                    ),
                    cfg.http_stream,
                    f"hf_hub_download({repo_id}/{metadata_file})",
                    stop_event=stop_event,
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
            if num_workers > 1:
                pending_buckets = [
                    b for idx, b in enumerate(pending_buckets) if idx % num_workers == worker_id
                ]
        else:
            # Shuffle all 1000 buckets deterministically by seed before slicing by worker and
            # excluding completed ones so each worker owns a fixed disjoint bucket partition.
            all_buckets = list(range(1000))
            rng.shuffle(all_buckets)
            if num_workers > 1:
                all_buckets = [
                    b for idx, b in enumerate(all_buckets) if idx % num_workers == worker_id
                ]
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
                uploader.pull_state_artifact(remote_stats_name, stats_cache_path, gunzip=True)
            )
        prev_stats_mtime = stats_cache_path.stat().st_mtime_ns if stats_cache_path.is_file() else -1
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
                (not pulled_remote_stats) or stats_cache_path.stat().st_mtime_ns != prev_stats_mtime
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
        require_1024, require_512 = _pool_completion_flags(pool, cfg)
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
        n_archive_workers = max(1, int(archive_workers))

        saved_archive_cursors = (
            state_db.get_archive_cursors(pool, source_name)
            if (state_db is not None and hasattr(state_db, "get_archive_cursors"))
            else {}
        )

        def _filter_uncommitted_map(
            raw_map: dict[int, BooruRecord],
        ) -> tuple[dict[int, BooruRecord], bool]:
            """Drop already-committed PIDs before opening `.tar`; report if bucket is 100% done."""
            if state_db is None or not raw_map:
                return raw_map, False
            rem = {
                pid: rec
                for pid, rec in raw_map.items()
                if not _is_sample_complete(
                    state_db,
                    f"{pool}:{source_name}:{pid}",
                    require_1024=require_1024,
                    require_512=require_512,
                )
            }
            return rem, (len(rem) == 0)

        def _resolve_bucket_resume_hint(
            tar_rel_name: str,
            raw_map: dict[int, BooruRecord],
            rem_map: dict[int, BooruRecord],
        ) -> tuple[int, int | None]:
            """Return `(saved_byte_offset, binary_search_target_pid)` for partial archive resume."""
            saved_off = int(saved_archive_cursors.get(tar_rel_name, 0))
            if saved_off > 0:
                return saved_off, None
            if state_db is None or len(raw_map) <= len(rem_map):
                return 0, None
            committed_pids = sorted(pid for pid in raw_map if pid not in rem_map)
            if len(committed_pids) < 200:
                return 0, None
            target_pid = committed_pids[int(len(committed_pids) * 0.96)]
            stray_below = sum(1 for pid in rem_map if pid < target_pid)
            rem_above = len(rem_map) - stray_below
            if (
                rem_above >= 32
                and rem_above >= stray_below * 2
                and stray_below <= max(16, int(0.01 * len(committed_pids)))
            ):
                return 0, target_pid
            return 0, None

        if n_archive_workers == 1:
            for start in range(0, len(pending_buckets), step):
                if stop_event is not None and stop_event.is_set():
                    return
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

                for bucket in batch_buckets:
                    if stop_event is not None and stop_event.is_set():
                        return
                    raw_wanted = by_bucket.get(bucket)
                    if not raw_wanted:
                        continue
                    tar_rel = tar_pattern.format(bucket=bucket)
                    if tar_rel in completed:
                        logger.debug("Skipping completed archive %s for %s", tar_rel, source_name)
                        continue
                    wanted_map, all_committed = _filter_uncommitted_map(raw_wanted)
                    if all_committed:
                        logger.info(
                            "Skipping %s archive %s (all %d wanted posts already committed).",
                            source_name,
                            tar_rel,
                            len(raw_wanted),
                        )
                        if not (stop_event is not None and stop_event.is_set()):
                            _emit_archive_finished(on_archive_finished, pool, source_name, tar_rel)
                        continue
                    b_start_off, b_seek_pid = _resolve_bucket_resume_hint(
                        tar_rel, raw_wanted, wanted_map
                    )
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
                                require_512=require_512,
                                stop_event=stop_event,
                                start_offset=b_start_off,
                                seek_target_pid=b_seek_pid,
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
                    if quota_reached or (stop_event is not None and stop_event.is_set()):
                        return
                    _emit_archive_finished(on_archive_finished, pool, source_name, tar_rel)
                del by_bucket
            return

        # Continuous rolling feeder + persistent worker pool across all pending_buckets:
        # eliminates per-batch straggler barriers and parquet reload stalls.
        if not pending_buckets:
            return
        worker_count = min(n_archive_workers, len(pending_buckets))
        work_q: queue.Queue[tuple[int, dict[int, BooruRecord], int, int | None] | None] = (
            queue.Queue(maxsize=max(worker_count * 2, step))
        )
        sample_q: queue.Queue[Any] = queue.Queue(maxsize=min(96, max(32, worker_count * 8)))
        batch_stop = threading.Event()
        tok_lock = threading.Lock()
        rem_lock = threading.Lock()
        rem_workers = worker_count
        fatal_error: BaseException | None = None
        batch_done_sentinel = object()
        archive_done_tag = object()

        def _record_fatal(exc: BaseException) -> None:
            nonlocal fatal_error
            with rem_lock:
                if fatal_error is None:
                    fatal_error = exc
            batch_stop.set()

        def _is_batch_stopped(
            _batch_stop: threading.Event = batch_stop,
            _ext_stop: threading.Event | None = stop_event,
        ) -> bool:
            return _batch_stop.is_set() or (_ext_stop is not None and _ext_stop.is_set())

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

        def _bucket_feeder() -> None:
            try:
                for start in range(0, len(pending_buckets), step):
                    if _is_batch_stopped():
                        break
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

                    by_bucket_chunk: dict[int, dict[int, BooruRecord]] = defaultdict(dict)
                    for rec in selected:
                        by_bucket_chunk[rec.post_id % 1000][rec.post_id] = rec
                    del selected

                    for bucket in batch_buckets:
                        if _is_batch_stopped():
                            break
                        raw_wanted = by_bucket_chunk.pop(bucket, None)
                        if not raw_wanted:
                            continue
                        tar_rel = tar_pattern.format(bucket=bucket)
                        if tar_rel in completed:
                            logger.debug(
                                "Skipping completed archive %s for %s", tar_rel, source_name
                            )
                            continue
                        wanted_map, all_committed = _filter_uncommitted_map(raw_wanted)
                        if all_committed:
                            logger.info(
                                "Skipping %s archive %s (all %d wanted posts already committed).",
                                source_name,
                                tar_rel,
                                len(raw_wanted),
                            )
                            marker = (archive_done_tag, tar_rel, True, None)
                            while not _is_batch_stopped():
                                try:
                                    sample_q.put(marker, timeout=0.1)
                                    break
                                except queue.Full:
                                    continue
                            continue
                        b_start_off, b_seek_pid = _resolve_bucket_resume_hint(
                            tar_rel, raw_wanted, wanted_map
                        )
                        while not _is_batch_stopped():
                            try:
                                work_q.put(
                                    (bucket, wanted_map, b_start_off, b_seek_pid),
                                    timeout=0.1,
                                )
                                break
                            except queue.Full:
                                continue
            except BaseException as exc:
                _record_fatal(exc)
                _put_source_control(sample_q, _SourceError(exc), _is_batch_stopped)
            finally:
                for _ in range(worker_count):
                    _put_source_control(work_q, None, _is_batch_stopped)

        def _bucket_worker() -> None:
            nonlocal rem_workers
            try:
                while not _is_batch_stopped():
                    try:
                        work_item = work_q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if work_item is None:
                        break
                    b_id, w_map, b_start_off, b_seek_pid = work_item
                    t_rel = tar_pattern.format(bucket=b_id)
                    local_stats: dict[str, Any] | None = {} if stats_out is not None else None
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
                                tok_counter=worker_tok_counter,
                                seed=seed,
                                stats_out=local_stats,
                                defer_formatting=defer_formatting,
                                defer_decode=defer_decode,
                                state_db=state_db,
                                require_1024=require_1024,
                                require_512=require_512,
                                stop_event=batch_stop,
                                extra_stop_event=stop_event,
                                start_offset=b_start_off,
                                seek_target_pid=b_seek_pid,
                            )
                        ) as b_gen:
                            for smp in b_gen:
                                while not _is_batch_stopped():
                                    try:
                                        sample_q.put(smp, timeout=0.1)
                                        break
                                    except queue.Full:
                                        continue
                                if _is_batch_stopped():
                                    break
                        archive_ok = not _is_batch_stopped()
                    except Exception as exc:
                        logger.warning(
                            "Skipping failed %s archive %s (%s: %s); archive left uncommitted.",
                            source_name,
                            t_rel,
                            type(exc).__name__,
                            exc,
                        )
                    if not _is_batch_stopped():
                        marker = (archive_done_tag, t_rel, archive_ok, local_stats)
                        while not _is_batch_stopped():
                            try:
                                sample_q.put(marker, timeout=0.1)
                                break
                            except queue.Full:
                                continue
            except BaseException as exc:
                _record_fatal(exc)
            finally:
                _close_thread_local_http_session()
                with rem_lock:
                    rem_workers -= 1
                    is_last = rem_workers == 0
                if is_last:
                    _put_source_control(sample_q, batch_done_sentinel, _is_batch_stopped)

        feeder_t = threading.Thread(
            target=_bucket_feeder,
            name=f"booru-feeder-{source_name}",
            daemon=True,
        )
        feeder_t.start()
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
                if isinstance(item, _SourceError):
                    raise item.exc
                if isinstance(item, tuple) and item and item[0] is archive_done_tag:
                    _, done_rel, done_ok, done_stats = item
                    if stats_out is not None and done_stats is not None:
                        for k in (
                            "archives_opened",
                            "scanned_members",
                            "matched_members",
                            "yielded_members",
                        ):
                            stats_out[k] = int(stats_out.get(k, 0)) + int(done_stats.get(k, 0))
                        sc = int(stats_out.get("scanned_members", 0))
                        mc = int(stats_out.get("matched_members", 0))
                        stats_out["hit_rate"] = (mc / sc) if sc > 0 else 0.0
                    if done_ok and not _is_batch_stopped():
                        _emit_archive_finished(on_archive_finished, pool, source_name, done_rel)
                    continue
                yield item
                yielded_total += 1
                if remaining_quota is not None and yielded_total >= remaining_quota:
                    batch_stop.set()
                    return
            with rem_lock:
                err_to_raise = fatal_error
            if err_to_raise is not None:
                raise err_to_raise
        finally:
            batch_stop.set()
            for q_drain in (work_q, sample_q):
                while True:
                    try:
                        q_drain.get_nowait()
                    except queue.Empty:
                        break
            deadline = time.monotonic() + 2.0
            feeder_t.join(timeout=max(0.0, deadline - time.monotonic()))
            for w_t in workers:
                w_t.join(timeout=max(0.0, deadline - time.monotonic()))
        return

    # Non-Danbooru booru source (e.g. Yandere2026)
    already_done = (
        state_db.get_source_counts(pool).get(source_name, 0) if state_db is not None else 0
    )
    require_1024, require_512 = _pool_completion_flags(pool, cfg)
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
        _retry_http_op(
            lambda: hf_hub_download(
                repo_id=repo_id,
                filename=metadata_file,
                repo_type="dataset",
                token=cfg.env.hf_token,
            ),
            cfg.http_stream,
            f"hf_hub_download({repo_id}/{metadata_file})",
            stop_event=stop_event,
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
    if num_workers > 1:
        bucket_keys = [b for idx, b in enumerate(bucket_keys) if idx % num_workers == worker_id]
    yielded_other = 0
    n_other_workers = max(1, int(archive_workers))

    saved_other_cursors = (
        state_db.get_archive_cursors(pool, source_name)
        if (state_db is not None and hasattr(state_db, "get_archive_cursors"))
        else {}
    )
    active_other: list[tuple[int, str, dict[int, BooruRecord], int, int | None]] = []
    for bucket in bucket_keys:
        if stop_event is not None and stop_event.is_set():
            return
        tar_rel = tar_pattern.format(bucket=bucket)
        if tar_rel in completed:
            logger.debug("Skipping completed archive %s for %s", tar_rel, source_name)
            continue
        raw_map = by_bucket_other[bucket]
        if state_db is not None and raw_map:
            rem_map = {
                pid: rec
                for pid, rec in raw_map.items()
                if not _is_sample_complete(
                    state_db,
                    f"{pool}:{source_name}:{pid}",
                    require_1024=require_1024,
                    require_512=require_512,
                )
            }
            if not rem_map:
                logger.info(
                    "Skipping %s archive %s (all %d wanted posts already committed).",
                    source_name,
                    tar_rel,
                    len(raw_map),
                )
                if not (stop_event is not None and stop_event.is_set()):
                    _emit_archive_finished(on_archive_finished, pool, source_name, tar_rel)
                continue
            wanted_map = rem_map
        else:
            wanted_map = raw_map
        b_start_off = int(saved_other_cursors.get(tar_rel, 0))
        b_seek_pid: int | None = None
        if b_start_off <= 0 and state_db is not None and len(raw_map) > len(wanted_map):
            c_pids = sorted(pid for pid in raw_map if pid not in wanted_map)
            if len(c_pids) >= 200:
                t_pid = c_pids[int(len(c_pids) * 0.96)]
                stray_b = sum(1 for pid in wanted_map if pid < t_pid)
                rem_a = len(wanted_map) - stray_b
                if (
                    rem_a >= 32
                    and rem_a >= stray_b * 2
                    and stray_b <= max(16, int(0.01 * len(c_pids)))
                ):
                    b_seek_pid = t_pid
        active_other.append((bucket, tar_rel, wanted_map, b_start_off, b_seek_pid))
    del by_bucket_other

    if n_other_workers == 1 or len(active_other) <= 1:
        for bucket, tar_rel, wanted_map, b_start_off, b_seek_pid in active_other:
            if stop_event is not None and stop_event.is_set():
                return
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
                        require_512=require_512,
                        stop_event=stop_event,
                        start_offset=b_start_off,
                        seek_target_pid=b_seek_pid,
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
            _emit_archive_finished(on_archive_finished, pool, source_name, tar_rel)
        return

    worker_count_other = min(n_other_workers, len(active_other))
    other_work_q: queue.Queue[tuple[int, str, dict[int, BooruRecord], int, int | None]] = (
        queue.Queue()
    )
    for entry_other in active_other:
        other_work_q.put(entry_other)
    other_sample_q: queue.Queue[Any] = queue.Queue(maxsize=min(48, max(16, worker_count_other * 8)))
    other_stop = threading.Event()
    other_tok_lock = threading.Lock()
    other_rem_lock = threading.Lock()
    other_rem_workers = worker_count_other
    other_fatal_error: BaseException | None = None
    other_done_sentinel = object()
    other_arch_tag = object()

    def _is_other_stopped() -> bool:
        return other_stop.is_set() or (stop_event is not None and stop_event.is_set())

    if defer_formatting:
        other_tok_counter = tok_counter
    else:

        def _locked_other_tok(text: str) -> int:
            with other_tok_lock:
                return tok_counter(text)

        other_tok_counter = _locked_other_tok

    def _other_bucket_worker() -> None:
        nonlocal other_rem_workers
        try:
            while not _is_other_stopped():
                try:
                    b_id, t_rel, w_map, b_start_off, b_seek_pid = other_work_q.get_nowait()
                except queue.Empty:
                    break
                local_stats: dict[str, Any] | None = {} if stats_out is not None else None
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
                            tok_counter=other_tok_counter,
                            seed=seed,
                            stats_out=local_stats,
                            defer_formatting=defer_formatting,
                            defer_decode=defer_decode,
                            state_db=state_db,
                            require_1024=require_1024,
                            require_512=require_512,
                            stop_event=other_stop,
                            extra_stop_event=stop_event,
                            start_offset=b_start_off,
                            seek_target_pid=b_seek_pid,
                        )
                    ) as b_gen:
                        for smp in b_gen:
                            while not _is_other_stopped():
                                try:
                                    other_sample_q.put(smp, timeout=0.1)
                                    break
                                except queue.Full:
                                    continue
                            if _is_other_stopped():
                                break
                    archive_ok = not _is_other_stopped()
                except Exception as exc:
                    logger.warning(
                        "Skipping failed %s archive %s (%s: %s); archive left uncommitted.",
                        source_name,
                        t_rel,
                        type(exc).__name__,
                        exc,
                    )
                if not _is_other_stopped():
                    marker = (other_arch_tag, t_rel, archive_ok, local_stats)
                    while not _is_other_stopped():
                        try:
                            other_sample_q.put(marker, timeout=0.1)
                            break
                        except queue.Full:
                            continue
        except BaseException as exc:
            nonlocal other_fatal_error
            with other_rem_lock:
                if other_fatal_error is None:
                    other_fatal_error = exc
            other_stop.set()
        finally:
            _close_thread_local_http_session()
            with other_rem_lock:
                other_rem_workers -= 1
                is_last = other_rem_workers == 0
            if is_last:
                _put_source_control(other_sample_q, other_done_sentinel, _is_other_stopped)

    other_threads = [
        threading.Thread(
            target=_other_bucket_worker,
            name=f"booru-tar-{source_name}-{i}",
            daemon=True,
        )
        for i in range(worker_count_other)
    ]
    for ot in other_threads:
        ot.start()
    try:
        while not _is_other_stopped():
            try:
                item = other_sample_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is other_done_sentinel:
                break
            if isinstance(item, tuple) and item and item[0] is other_arch_tag:
                _, done_rel, done_ok, done_stats = item
                if stats_out is not None and done_stats is not None:
                    for k in (
                        "archives_opened",
                        "scanned_members",
                        "matched_members",
                        "yielded_members",
                    ):
                        stats_out[k] = int(stats_out.get(k, 0)) + int(done_stats.get(k, 0))
                    sc = int(stats_out.get("scanned_members", 0))
                    mc = int(stats_out.get("matched_members", 0))
                    stats_out["hit_rate"] = (mc / sc) if sc > 0 else 0.0
                if done_ok and not _is_other_stopped():
                    _emit_archive_finished(on_archive_finished, pool, source_name, done_rel)
                continue
            yield item
            yielded_other += 1
            if remaining_quota is not None and yielded_other >= remaining_quota:
                other_stop.set()
                return
        with other_rem_lock:
            other_err = other_fatal_error
        if other_err is not None:
            raise other_err
    finally:
        other_stop.set()
        while True:
            try:
                other_sample_q.get_nowait()
            except queue.Empty:
                break
        deadline = time.monotonic() + 2.0
        for ot in other_threads:
            ot.join(timeout=max(0.0, deadline - time.monotonic()))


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
    archive_workers: int = 1,
    worker_id: int = 0,
    num_workers: int = 1,
) -> Iterator[RawStreamSample]:
    """Zero-disk forward streaming (`tarfile mode='r|'`) of WebDataset `.tar` shards from HF Hub.

    Pairs adjacent WebDataset members sharing the same sample stem in RAM (emitting as soon as
    the key changes so memory stays O(1) per sample, never buffering an entire archive!).
    """
    already_done = (
        state_db.get_source_counts(pool).get(source_name, 0) if state_db is not None else 0
    )
    require_1024, require_512 = _pool_completion_flags(pool, cfg)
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
            stop_event=stop_event,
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
    tar_files = sorted(f for f in files if _match_any_glob(f, tar_glob) and f.endswith(".tar"))
    rng = random.Random(seed)
    rng.shuffle(tar_files)
    if num_workers > 1:
        tar_files = [f for idx, f in enumerate(tar_files) if idx % num_workers == worker_id]

    completed = state_db.get_completed_archives(pool, source_name) if state_db else set()
    tok_counter = make_token_counter(tokenizer)

    def _maybe_yield_group(
        tar_rel: str,
        key: str,
        parts: dict[str, bytes],
        tok_c: Callable[[str], int] = tok_counter,
    ) -> RawStreamSample | None:
        raw_bytes = parts.get("image")
        if not raw_bytes:
            return None
        caption = _extract_caption_from_parts(parts)
        if not caption:
            return None

        orig_id = f"{Path(tar_rel).stem}_{key.replace('/', '_')}"
        sample_uid = f"{pool}:{source_name}:{orig_id}"
        if state_db is not None and _is_sample_complete(
            state_db,
            sample_uid,
            require_1024=require_1024,
            require_512=require_512,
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
            sample_rng = _deterministic_sample_rng(seed, source_name, tar_rel, key)
            fmt_512 = format_vlm_caption(
                caption,
                max_tokens=max_text_len_512,
                rng=sample_rng,
                cliche_strip_prob=cfg.filters.vlm_cliche_strip_prob,
                token_counter=tok_c,
            )
            fmt_1024 = (
                format_vlm_caption(
                    caption,
                    max_tokens=max_text_len_1024,
                    rng=_deterministic_sample_rng(seed, source_name, tar_rel, key),
                    cliche_strip_prob=cfg.filters.vlm_cliche_strip_prob,
                    token_counter=tok_c,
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

    def _stream_one_wds_tar(
        tar_rel: str,
        local_stop: threading.Event | None,
        tok_c: Callable[[str], int],
    ) -> Iterator[RawStreamSample]:
        pending: dict[str, dict[str, bytes]] = {}
        current_key: str | None = None
        eff_stop = local_stop or stop_event
        with _open_hf_stream_compat(
            repo_id=repo_id,
            filename=tar_rel,
            hf_token=cfg.env.hf_token,
            http_cfg=cfg.http_stream,
            stop_event=eff_stop,
        ) as http_stream:
            with tarfile.open(
                fileobj=http_stream,
                mode="r|",
                bufsize=max(65_536, int(cfg.http_stream.chunk_size_bytes)),
            ) as tf:
                for member in tf:
                    if (stop_event is not None and stop_event.is_set()) or (
                        local_stop is not None and local_stop.is_set()
                    ):
                        return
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
                    # Flush previous key once key transitions so 0001.jpg + metadata-only
                    # 0001.json + 0001.txt are all collected before deciding/emitting.
                    if current_key is not None and key != current_key:
                        prev_entry = pending.get(current_key)
                        if (
                            prev_entry is not None
                            and "image" in prev_entry
                            and (".txt" in prev_entry or ".json" in prev_entry)
                        ):
                            parts = pending.pop(current_key)
                            sample = _maybe_yield_group(tar_rel, current_key, parts, tok_c)
                            if sample is not None:
                                yield sample
                    current_key = key

                    entry = pending.setdefault(key, {})
                    if ext in _IMAGE_EXTS:
                        entry["image"] = fobj.read()
                    else:
                        entry[ext] = fobj.read()

                    # Bound pending dict so orphan images without captions never leak RAM.
                    while len(pending) > _MAX_WDS_PENDING:
                        evict_key = next(
                            (k for k in pending if k != current_key),
                            None,
                        )
                        if evict_key is None:
                            break
                        evict_parts = pending.pop(evict_key)
                        sample = _maybe_yield_group(tar_rel, evict_key, evict_parts, tok_c)
                        if sample is not None:
                            yield sample

        for key in list(pending.keys()):
            if (stop_event is not None and stop_event.is_set()) or (
                local_stop is not None and local_stop.is_set()
            ):
                return
            parts = pending.pop(key)
            sample = _maybe_yield_group(tar_rel, key, parts, tok_c)
            if sample is not None:
                yield sample

    pending_tars = [tar_rel for tar_rel in tar_files if tar_rel not in completed]
    yielded_total = 0
    next_quota_check = remaining_quota

    def _wds_quota_exhausted() -> bool:
        nonlocal next_quota_check
        if next_quota_check is None or yielded_total < next_quota_check:
            return False
        if defer_decode and state_db is not None and target_count is not None:
            committed_now = state_db.get_source_counts(pool).get(source_name, 0)
            if committed_now >= int(target_count):
                return True
            next_quota_check = yielded_total + max(1, int(target_count) - committed_now)
            return False
        return True

    n_wds_workers = max(1, int(archive_workers))
    if n_wds_workers == 1 or len(pending_tars) <= 1:
        for tar_rel in pending_tars:
            if stop_event is not None and stop_event.is_set():
                return
            quota_reached = False
            stopped_early = False
            try:
                with contextlib.closing(_stream_one_wds_tar(tar_rel, None, tok_counter)) as t_gen:
                    for sample in t_gen:
                        yield sample
                        yielded_total += 1
                        if _wds_quota_exhausted():
                            quota_reached = True
                            break
                stopped_early = stop_event is not None and stop_event.is_set()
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
            _emit_archive_finished(on_archive_finished, pool, source_name, tar_rel)
        return

    wds_worker_count = min(n_wds_workers, len(pending_tars))
    wds_work_q: queue.Queue[str] = queue.Queue()
    for tar_rel in pending_tars:
        wds_work_q.put(tar_rel)
    wds_sample_q: queue.Queue[Any] = queue.Queue(maxsize=max(16, wds_worker_count * 8))
    wds_stop = threading.Event()
    wds_tok_lock = threading.Lock()
    wds_rem_lock = threading.Lock()
    wds_rem_workers = wds_worker_count
    wds_fatal_error: BaseException | None = None
    wds_done_sentinel = object()
    wds_arch_tag = object()

    def _is_wds_stopped() -> bool:
        return wds_stop.is_set() or (stop_event is not None and stop_event.is_set())

    if defer_formatting:
        wds_tok_counter = tok_counter
    else:

        def _locked_wds_tok(text: str) -> int:
            with wds_tok_lock:
                return tok_counter(text)

        wds_tok_counter = _locked_wds_tok

    def _wds_worker() -> None:
        nonlocal wds_rem_workers
        try:
            while not _is_wds_stopped():
                try:
                    tar_rel = wds_work_q.get_nowait()
                except queue.Empty:
                    break
                archive_ok = False
                try:
                    with contextlib.closing(
                        _stream_one_wds_tar(tar_rel, wds_stop, wds_tok_counter)
                    ) as t_gen:
                        for smp in t_gen:
                            while not _is_wds_stopped():
                                try:
                                    wds_sample_q.put(smp, timeout=0.1)
                                    break
                                except queue.Full:
                                    continue
                            if _is_wds_stopped():
                                break
                    archive_ok = not _is_wds_stopped()
                except Exception as exc:
                    logger.warning(
                        "Skipping failed WebDataset archive %s/%s (%s: %s); "
                        "archive left uncommitted.",
                        repo_id,
                        tar_rel,
                        type(exc).__name__,
                        exc,
                    )
                if archive_ok and not _is_wds_stopped():
                    marker = (wds_arch_tag, tar_rel)
                    while not _is_wds_stopped():
                        try:
                            wds_sample_q.put(marker, timeout=0.1)
                            break
                        except queue.Full:
                            continue
        except BaseException as exc:
            nonlocal wds_fatal_error
            with wds_rem_lock:
                if wds_fatal_error is None:
                    wds_fatal_error = exc
            wds_stop.set()
        finally:
            _close_thread_local_http_session()
            with wds_rem_lock:
                wds_rem_workers -= 1
                is_last = wds_rem_workers == 0
            if is_last:
                _put_source_control(wds_sample_q, wds_done_sentinel, _is_wds_stopped)

    wds_threads = [
        threading.Thread(
            target=_wds_worker,
            name=f"wds-tar-{source_name}-{i}",
            daemon=True,
        )
        for i in range(wds_worker_count)
    ]
    for wt in wds_threads:
        wt.start()
    try:
        while not _is_wds_stopped():
            try:
                item = wds_sample_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is wds_done_sentinel:
                break
            if isinstance(item, tuple) and item and item[0] is wds_arch_tag:
                _, done_rel = item
                if not _is_wds_stopped():
                    _emit_archive_finished(on_archive_finished, pool, source_name, done_rel)
                continue
            yield item
            yielded_total += 1
            if _wds_quota_exhausted():
                wds_stop.set()
                return
        with wds_rem_lock:
            wds_err = wds_fatal_error
        if wds_err is not None:
            raise wds_err
    finally:
        wds_stop.set()
        while True:
            try:
                wds_sample_q.get_nowait()
            except queue.Empty:
                break
        deadline = time.monotonic() + 2.0
        for wt in wds_threads:
            wt.join(timeout=max(0.0, deadline - time.monotonic()))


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
    worker_id: int = 0,
    num_workers: int = 1,
) -> Iterator[RawStreamSample]:
    """Stream remote HF Parquet image-caption shards in bounded batches with retries (zero disk)."""
    already_done = (
        state_db.get_source_counts(pool).get(source_name, 0) if state_db is not None else 0
    )
    require_1024, require_512 = _pool_completion_flags(pool, cfg)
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
                stop_event=stop_event,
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
        pq_files = sorted(
            f for f in files if fnmatch.fnmatch(f, parquet_glob) and f.endswith(".parquet")
        )
    rng = random.Random(seed)
    rng.shuffle(pq_files)
    if num_workers > 1:
        pq_files = [f for idx, f in enumerate(pq_files) if idx % num_workers == worker_id]

    completed = state_db.get_completed_archives(pool, source_name) if state_db else set()
    tok_counter = make_token_counter(tokenizer)
    fs = fs_override if fs_override is not None else HfFileSystem(token=cfg.env.hf_token)
    max_retries = max(0, int(cfg.http_stream.max_retries))
    iter_bs = max(1, int(batch_size))
    yielded_total = 0
    next_quota_check = remaining_quota
    parquet_transient_errors = (*_TRANSIENT_STREAM_ERRORS, pa.ArrowInvalid)

    def _pq_quota_exhausted() -> bool:
        nonlocal next_quota_check
        if next_quota_check is None or yielded_total < next_quota_check:
            return False
        if defer_decode and state_db is not None and target_count is not None:
            committed_now = state_db.get_source_counts(pool).get(source_name, 0)
            if committed_now >= int(target_count):
                return True
            next_quota_check = yielded_total + max(1, int(target_count) - committed_now)
            return False
        return True

    try:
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
                pf: pq.ParquetFile | None = None
                try:
                    with fs.open(hf_path, "rb") as fobj:
                        pf = pq.ParquetFile(fobj)
                        cols = set(pf.schema_arrow.names)
                        cap_col = next(
                            (c for c in ("prompt", "annotation", "caption", "text") if c in cols),
                            None,
                        )
                        id_col = next(
                            (c for c in ("booru_id", "id", "image_path") if c in cols), None
                        )
                        if "image" not in cols or cap_col is None:
                            shard_completed = True
                            break

                        read_cols = ["image", cap_col] + ([id_col] if id_col else [])
                        row_idx = 0
                        # Lazy columnar row-group pre-check on resume (`already_done > 0`):
                        # checks `id_col` only for the next row group before downloading `image`
                        # bytes; once an untouched row group (0 committed rows) is encountered,
                        # disables further pre-checks for the rest of this shard.
                        if (
                            already_done > 0
                            and state_db is not None
                            and id_col is not None
                            and pf.num_row_groups > 0
                        ):

                            def _iter_pq_batches_lazy(
                                _pf: Any = pf,
                                _id_col: str = id_col,
                                _cols: list[str] = read_cols,
                                _pq_rel: str = pq_rel,
                                _resume_row: int = resume_row_idx,
                            ) -> Iterator[tuple[int, pa.RecordBatch]]:
                                scan_row = 0
                                skip_check_active = True
                                for rg_idx in range(_pf.num_row_groups):
                                    if stop_event is not None and stop_event.is_set():
                                        break
                                    rg_num_rows = int(_pf.metadata.row_group(rg_idx).num_rows)
                                    if scan_row + rg_num_rows <= _resume_row:
                                        scan_row += rg_num_rows
                                        continue
                                    if skip_check_active:
                                        id_tbl = _pf.read_row_group(rg_idx, columns=[_id_col])
                                        rg_ids = id_tbl.column(_id_col).to_pylist()
                                        committed_in_rg = 0
                                        uncommitted_in_rg = 0
                                        for offset_in_rg, raw_id_val in enumerate(rg_ids, start=1):
                                            cur_r = scan_row + offset_in_rg
                                            if cur_r <= _resume_row:
                                                continue
                                            orig_id_chk = (
                                                str(raw_id_val)
                                                if raw_id_val is not None
                                                else f"{Path(_pq_rel).stem}_{cur_r}"
                                            )
                                            if _is_sample_complete(
                                                state_db,
                                                f"{pool}:{source_name}:{orig_id_chk}",
                                                require_1024=require_1024,
                                                require_512=require_512,
                                            ):
                                                committed_in_rg += 1
                                            else:
                                                uncommitted_in_rg += 1
                                        if uncommitted_in_rg == 0:
                                            scan_row += rg_num_rows
                                            continue
                                        if committed_in_rg == 0:
                                            # Untouched shard/tail: stream remaining RGs directly.
                                            skip_check_active = False
                                    local_off = 0
                                    for b in _pf.iter_batches(
                                        batch_size=iter_bs,
                                        row_groups=[rg_idx],
                                        columns=_cols,
                                    ):
                                        if stop_event is not None and stop_event.is_set():
                                            return
                                        yield scan_row + local_off, b
                                        local_off += b.num_rows
                                    scan_row += rg_num_rows

                            batch_stream: Iterator[tuple[int, pa.RecordBatch]] = (
                                _iter_pq_batches_lazy()
                            )
                        else:

                            def _iter_all_batches(
                                _pf: Any = pf,
                                _cols: list[str] = read_cols,
                            ) -> Iterator[tuple[int, pa.RecordBatch]]:
                                off = 0
                                for b in _pf.iter_batches(batch_size=iter_bs, columns=_cols):
                                    if stop_event is not None and stop_event.is_set():
                                        return
                                    yield off, b
                                    off += b.num_rows

                            batch_stream = _iter_all_batches()

                        for batch_start_row, batch in batch_stream:
                            if stop_event is not None and stop_event.is_set():
                                stopped_early = True
                                break
                            row_idx = batch_start_row
                            batch_rows = batch.num_rows
                            if row_idx + batch_rows <= resume_row_idx:
                                row_idx += batch_rows
                                continue

                            img_list = batch.column("image").to_pylist()
                            cap_list = batch.column(cap_col).to_pylist()
                            id_list = (
                                batch.column(id_col).to_pylist()
                                if id_col
                                else [None] * len(img_list)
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
                                if state_db is not None and _is_sample_complete(
                                    state_db,
                                    sample_uid,
                                    require_1024=require_1024,
                                    require_512=require_512,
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
                                    sample_rng = _deterministic_sample_rng(
                                        seed, source_name, orig_id
                                    )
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
                                            rng=_deterministic_sample_rng(
                                                seed, source_name, orig_id
                                            ),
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
                                if _pq_quota_exhausted():
                                    quota_reached = True
                                    break
                            if quota_reached or stopped_early:
                                break
                        if stop_event is not None and stop_event.is_set():
                            stopped_early = True
                    shard_completed = not quota_reached and not stopped_early
                    break
                except parquet_transient_errors as exc:
                    if _is_permanent_http_error(exc):
                        logger.warning(
                            "Skipping permanently inaccessible Parquet %s/%s (%s: %s); "
                            "archive left uncommitted.",
                            repo_id,
                            pq_rel,
                            type(exc).__name__,
                            exc,
                        )
                        break
                    if isinstance(exc, pa.ArrowInvalid) and resume_row_idx == 0:
                        msg_low = str(exc).lower()
                        if (
                            "magic bytes not found" in msg_low
                            or "smaller than the minimum" in msg_low
                        ):
                            logger.warning(
                                "Skipping corrupt/unreadable Parquet %s/%s (%s: %s); "
                                "archive left uncommitted.",
                                repo_id,
                                pq_rel,
                                type(exc).__name__,
                                exc,
                            )
                            break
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
                    ra = _extract_retry_after_from_exc(exc)
                    delay = _compute_backoff_delay(
                        attempt,
                        float(cfg.http_stream.backoff_base_sec),
                        float(cfg.http_stream.backoff_max_sec),
                        retry_after=ra,
                        apply_jitter=(sleep_fn is time.sleep),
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
                        _close_hf_filesystem(fs)
                        fs = HfFileSystem(token=cfg.env.hf_token)
                    if _sleep_or_stop(delay, sleep_fn, stop_event):
                        stopped_early = True
                        break
                except Exception as exc:
                    logger.warning(
                        "Skipping corrupt/unreadable Parquet %s/%s (%s: %s); "
                        "archive left uncommitted.",
                        repo_id,
                        pq_rel,
                        type(exc).__name__,
                        exc,
                    )
                    break
                finally:
                    if pf is not None:
                        _close_parquet_file(pf)

            if quota_reached or stopped_early or (stop_event is not None and stop_event.is_set()):
                return
            if shard_completed:
                _emit_archive_finished(on_archive_finished, pool, source_name, pq_rel)
    finally:
        if fs_override is None:
            _close_hf_filesystem(fs)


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
    *,
    worker_id: int = 0,
    num_workers: int = 1,
    base_source_counts: dict[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-source target, committed count, and remaining quota for `base` or `golden`.

    Uses concrete `source_name` keys stored in `state_db.source_counters` (for example
    `"typography:TextAtlas5M"`, `"anime_vlm:BLIP3o-Pretrain-JourneyDB"`) so resuming from a
    smaller target (e.g. 2M -> 10M) computes exact `remaining = new_target - already_done`.
    When ``num_workers > 1``, splits remaining global quota across workers using the frozen
    ``base_source_counts`` snapshot so per-worker targets stay exact across restarts.
    """
    mix = cfg.raw["dataset_mix"]
    committed = state_db.get_source_counts(pool) if state_db is not None else {}

    def _entry(source_name: str, weight: float, total_target: int) -> dict[str, Any]:
        global_target = int(round(total_target * weight))
        done = int(committed.get(source_name, 0))
        if num_workers > 1:
            base_done = int(
                (base_source_counts if base_source_counts is not None else committed).get(
                    source_name, 0
                )
            )
            global_rem = max(0, global_target - base_done)
            worker_share = (global_rem // num_workers) + (
                1 if worker_id < (global_rem % num_workers) else 0
            )
            target = base_done + worker_share
        else:
            target = global_target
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
            typo_repo = str(srcs["typography"].get("repo_id", "TextAtlas5M"))
            typo_label = f"typography:{typo_repo.split('/')[-1]}"
            quotas["typography"] = _entry(typo_label, group_weights["typography"], total_target)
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
    worker_id: int = 0,
    num_workers: int = 1,
    base_source_counts: dict[str, int] | None = None,
) -> tuple[dict[str, Iterator[RawStreamSample]], dict[str, float]]:
    """Construct zero-disk weighted streaming iterators for all sources in `base` or `golden`."""
    mix = cfg.raw["dataset_mix"]
    danbooru_workers = max(1, int(cfg.runtime.danbooru_stream_workers))
    yandere_workers = min(4, max(1, danbooru_workers // 2)) if danbooru_workers > 1 else 1
    wds_workers = 2 if danbooru_workers >= 4 else 1
    quotas = compute_pool_source_quotas(
        pool,
        cfg,
        state_db=state_db,
        worker_id=worker_id,
        num_workers=num_workers,
        base_source_counts=base_source_counts,
    )
    eff_weights = _effective_stream_weights(quotas)
    has_progress = any(int(q["done"]) > 0 for q in quotas.values())
    if quotas:
        summary = ", ".join(
            f"{q['source_name']}:{q['done']}/{q['target']} (rem={q['remaining']})"
            for q in quotas.values()
        )
        worker_suffix = f", worker={worker_id}/{num_workers}" if num_workers > 1 else ""
        logger.info(
            "Pool %s source quotas (resumed=%s%s): %s", pool, has_progress, worker_suffix, summary
        )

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
                bucket_batch_size=cfg.runtime.booru_bucket_batch_size,
                defer_formatting=defer_formatting,
                defer_decode=defer_decode,
                archive_workers=danbooru_workers,
                stop_event=stop_event,
                uploader=uploader,
                worker_id=worker_id,
                num_workers=num_workers,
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
                archive_workers=yandere_workers,
                stop_event=stop_event,
                worker_id=worker_id,
                num_workers=num_workers,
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
                worker_id=worker_id,
                num_workers=num_workers,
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
                    archive_workers=wds_workers,
                    worker_id=worker_id,
                    num_workers=num_workers,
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
                    archive_workers=wds_workers,
                    worker_id=worker_id,
                    num_workers=num_workers,
                )
        if "typography" in eff_weights:
            tc = srcs["typography"]
            typo_label = f"typography:{str(tc['repo_id']).split('/')[-1]}"
            iters["typography"] = stream_hf_parquet_image_source(
                repo_id=tc["repo_id"],
                parquet_glob=tc["parquet_glob"],
                source_name=typo_label,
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
                worker_id=worker_id,
                num_workers=num_workers,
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
                bucket_batch_size=cfg.runtime.booru_bucket_batch_size,
                defer_formatting=defer_formatting,
                defer_decode=defer_decode,
                archive_workers=danbooru_workers,
                stop_event=stop_event,
                uploader=uploader,
                worker_id=worker_id,
                num_workers=num_workers,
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
                archive_workers=yandere_workers,
                stop_event=stop_event,
                worker_id=worker_id,
                num_workers=num_workers,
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
                worker_id=worker_id,
                num_workers=num_workers,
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
                    archive_workers=wds_workers,
                    worker_id=worker_id,
                    num_workers=num_workers,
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
                    archive_workers=wds_workers,
                    worker_id=worker_id,
                    num_workers=num_workers,
                )
        return iters, {k: eff_weights[k] for k in iters}

    raise ValueError(f"Unknown pool '{pool}'; expected 'base' or 'golden'.")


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
    any_ready = threading.Event()
    queues: dict[str, queue.Queue[Any]] = {}
    threads: list[threading.Thread] = []

    def _is_stopped() -> bool:
        return local_stop.is_set() or (stop_event is not None and stop_event.is_set())

    def _reader_worker(
        src_name: str,
        src_it: Iterator[RawStreamSample],
        src_q: queue.Queue[Any],
    ) -> None:
        def _enqueue_archive_marker(marker: _ArchiveFinishedMarker) -> None:
            while not _is_stopped():
                try:
                    src_q.put(marker, timeout=0.1)
                    any_ready.set()
                    return
                except queue.Full:
                    continue

        _ARCHIVE_DONE_SINK.put_marker = _enqueue_archive_marker
        try:
            for item in src_it:
                while not _is_stopped():
                    try:
                        src_q.put(item, timeout=0.1)
                        any_ready.set()
                        break
                    except queue.Full:
                        continue
                if _is_stopped():
                    break
        except BaseException as exc:
            _put_source_control(src_q, _SourceError(exc), _is_stopped)
            any_ready.set()
        finally:
            _ARCHIVE_DONE_SINK.put_marker = None
            close_fn = getattr(src_it, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            _close_thread_local_http_session()
            _put_source_control(src_q, _SOURCE_EOF, _is_stopped)
            any_ready.set()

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
                got_item = active_qs[chosen].get(timeout=0.001)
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
                # Wake immediately the instant ANY source enqueues an item (zero 50ms blind wait).
                any_ready.clear()
                check_order = [chosen] + [n for n in names if n != chosen]
                for cand in check_order:
                    try:
                        got_item = active_qs[cand].get_nowait()
                        got_name = cand
                        break
                    except queue.Empty:
                        continue
                if got_name is None:
                    any_ready.wait(timeout=0.05)
                    continue

            if _is_stopped():
                break
            if got_item is _SOURCE_EOF:
                del active_qs[got_name]
                continue
            if isinstance(got_item, _SourceError):
                raise got_item.exc
            if isinstance(got_item, _ArchiveFinishedMarker):
                got_item.callback(got_item.pool, got_item.source, got_item.archive)
                continue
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
