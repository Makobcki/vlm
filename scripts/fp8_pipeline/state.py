"""SQLite state.db for zero-disk resumability, archive cursors, atomic commits & metadata bytes."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

_TRAILING_INDEX_RE = re.compile(r"(\d+)(?:\.[^./]+)?$")


def _parse_trailing_index(name: str) -> int | None:
    """Extract trailing numeric index from shard/part filenames (e.g. `..._000012.tar` -> 12)."""
    base = name.rsplit("/", 1)[-1]
    m = _TRAILING_INDEX_RE.search(base)
    return int(m.group(1)) if m else None


METADATA_SCHEMA = pa.schema(
    [
        ("sample_uid", pa.string()),
        ("orig_id", pa.string()),
        ("source", pa.string()),
        ("pool", pa.string()),
        ("resolution_tier", pa.int32()),
        ("bucket_h", pa.int32()),
        ("bucket_w", pa.int32()),
        ("has_dino", pa.bool_()),
        ("rating", pa.string()),
        ("year", pa.int32()),
        ("quality_tag", pa.string()),
        ("caption_len", pa.int32()),
        ("original_caption", pa.string()),
        ("formatted_caption", pa.string()),
        ("shard_name", pa.string()),
        ("recorded_at_utc", pa.string()),
    ]
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _utc_today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


class PipelineStateDB:
    """Thread-safe SQLite database for atomic post-upload commits and archive cursors."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS processed_samples (
                    sample_uid TEXT PRIMARY KEY,
                    orig_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    pool TEXT NOT NULL,
                    has_512 INTEGER NOT NULL DEFAULT 0,
                    has_1024 INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_processed_pool_source
                    ON processed_samples(pool, source);

                CREATE TABLE IF NOT EXISTS shards (
                    shard_name TEXT PRIMARY KEY,
                    pool TEXT NOT NULL,
                    resolution_tier INTEGER NOT NULL,
                    remote_path TEXT NOT NULL,
                    metadata_remote_path TEXT NOT NULL DEFAULT '',
                    num_samples INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS source_counters (
                    pool TEXT NOT NULL,
                    source TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (pool, source)
                );

                CREATE TABLE IF NOT EXISTS daily_uploads (
                    utc_date TEXT PRIMARY KEY,
                    bytes_uploaded INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        """Close the SQLite connection cleanly."""
        with self._lock:
            self._conn.close()

    def create_snapshot(self, snapshot_path: str | Path) -> Path:
        """Create a consistent standalone SQLite backup (flushes WAL pages cleanly).

        Uses `sqlite3.Connection.backup()` under the DB lock so the resulting file is safe
        to upload via `rclone copyto` without WAL sidecar files or torn pages.
        """
        dst = Path(snapshot_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
        tmp_dst.unlink(missing_ok=True)
        with self._lock:
            dst_conn = sqlite3.connect(str(tmp_dst))
            try:
                self._conn.backup(dst_conn)
                dst_conn.commit()
            finally:
                dst_conn.close()
        tmp_dst.replace(dst)
        return dst

    def __enter__(self) -> PipelineStateDB:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Sample deduplication
    # ------------------------------------------------------------------

    def is_sample_complete(self, sample_uid: str, require_1024: bool = False) -> bool:
        """Return True if a sample is already committed for the required resolution(s)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT has_512, has_1024 FROM processed_samples WHERE sample_uid = ?",
                (sample_uid,),
            ).fetchone()
        if row is None:
            return False
        if require_1024:
            return bool(row["has_512"]) and bool(row["has_1024"])
        return bool(row["has_512"])

    def get_source_counts(self, pool: str) -> dict[str, int]:
        """Return committed sample counts per source for a given pool."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT source, count FROM source_counters WHERE pool = ?",
                (pool,),
            ).fetchall()
        return {str(r["source"]): int(r["count"]) for r in rows}

    def next_shard_index(self, pool: str, resolution_tier: int) -> int:
        """Return next unused shard numeric index for (pool, resolution_tier).

        Uses ``max(existing_indices) + 1`` rather than ``COUNT(*)`` alone so out-of-order
        commits under parallel ``upload_workers`` never collide on resume.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT shard_name FROM shards WHERE pool = ? AND resolution_tier = ?",
                (pool, resolution_tier),
            ).fetchall()
        max_idx = -1
        for r in rows:
            parsed = _parse_trailing_index(str(r["shard_name"]))
            if parsed is not None and parsed > max_idx:
                max_idx = parsed
        return max(len(rows), max_idx + 1)

    def next_metadata_part_index(self) -> int:
        """Return next global metadata part index (`part_<idx>.parquet`).

        Uses ``max(existing_part_indices) + 1`` rather than ``COUNT(*)`` alone so out-of-order
        commits under parallel ``upload_workers`` never overwrite an existing part on resume.
        """
        with self._lock:
            rows = self._conn.execute("SELECT metadata_remote_path FROM shards").fetchall()
        max_idx = -1
        for r in rows:
            parsed = _parse_trailing_index(str(r["metadata_remote_path"]))
            if parsed is not None and parsed > max_idx:
                max_idx = parsed
        return max(len(rows), max_idx + 1)

    # ------------------------------------------------------------------
    # Daily upload quota accounting (<= 700 GB/day)
    # ------------------------------------------------------------------

    def get_daily_uploaded_bytes(self, utc_date: str | None = None) -> int:
        """Return total bytes uploaded on the given UTC day (default: today)."""
        day = utc_date or _utc_today()
        with self._lock:
            row = self._conn.execute(
                "SELECT bytes_uploaded FROM daily_uploads WHERE utc_date = ?",
                (day,),
            ).fetchone()
        return int(row["bytes_uploaded"]) if row else 0

    def can_upload_today(
        self,
        next_bytes: int,
        daily_limit_bytes: int,
        utc_date: str | None = None,
    ) -> bool:
        """Check whether uploading `next_bytes` stays within the <= 700 GB/day GDrive cap."""
        used = self.get_daily_uploaded_bytes(utc_date=utc_date)
        return (used + int(next_bytes)) <= int(daily_limit_bytes)

    # ------------------------------------------------------------------
    # Archive completion cursors in kv_state
    # ------------------------------------------------------------------

    @staticmethod
    def _archive_cursor_key(pool: str, source: str) -> str:
        return f"completed_archives:{pool}:{source}"

    def get_completed_archives(self, pool: str, source: str) -> set[str]:
        """Return the set of remote .tar/.parquet archive names already fully streamed."""
        raw = self.get_kv(self._archive_cursor_key(pool, source))
        if not raw:
            return set()
        try:
            data = json.loads(raw)
            return {str(x) for x in data} if isinstance(data, list) else set()
        except Exception:
            return set()

    def is_archive_completed(self, pool: str, source: str, archive_name: str) -> bool:
        """Return True if `archive_name` was already fully processed in a prior run."""
        return archive_name in self.get_completed_archives(pool, source)

    def mark_archive_completed(self, pool: str, source: str, archive_name: str) -> None:
        """Persist a single completed archive cursor immediately."""
        with self._lock, self._conn:
            self._upsert_completed_archives_unlocked(pool, source, [archive_name])

    def _upsert_completed_archives_unlocked(
        self, pool: str, source: str, archive_names: list[str]
    ) -> None:
        if not archive_names:
            return
        key = self._archive_cursor_key(pool, source)
        row = self._conn.execute("SELECT value FROM kv_state WHERE key = ?", (key,)).fetchone()
        existing: set[str] = set()
        if row:
            try:
                loaded = json.loads(str(row["value"]))
                if isinstance(loaded, list):
                    existing = {str(x) for x in loaded}
            except Exception:
                existing = set()
        existing.update(archive_names)
        payload = json.dumps(sorted(existing))
        self._conn.execute(
            "INSERT INTO kv_state (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, payload),
        )

    def set_kv(self, key: str, value: str) -> None:
        """Store an arbitrary key-value cursor."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO kv_state (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def get_kv(self, key: str, default: str | None = None) -> str | None:
        """Retrieve a previously saved key-value cursor."""
        with self._lock:
            row = self._conn.execute("SELECT value FROM kv_state WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    # ------------------------------------------------------------------
    # Single atomic post-upload commit
    # ------------------------------------------------------------------

    def commit_uploaded_shard(
        self,
        shard_name: str,
        pool: str,
        resolution_tier: int,
        remote_path: str,
        metadata_remote_path: str,
        num_samples: int,
        size_bytes: int,
        metadata_size_bytes: int,
        sha256: str,
        sample_records: list[tuple[str, str, str, str]],
        completed_archives: list[tuple[str, str, str]] | None = None,
        utc_date: str | None = None,
    ) -> None:
        """Atomically record a confirmed upload across all tables in one SQLite transaction.

        Called ONLY AFTER `rclone rcat` (and remote size verification) succeeds.

        Args:
            shard_name: Name of the uploaded `.tar` shard.
            pool: Pool name ("base" or "golden").
            resolution_tier: Resolution tier (512 or 1024).
            remote_path: Confirmed remote `.tar` path.
            metadata_remote_path: Confirmed remote `metadata/part_*.parquet` path.
            num_samples: Number of samples inside the shard.
            size_bytes: Exact byte length of the uploaded `.tar`.
            metadata_size_bytes: Exact byte length of the uploaded metadata parquet part.
            sha256: SHA-256 hex digest of the uploaded `.tar`.
            sample_records: List of (sample_uid, orig_id, source, pool) tuples in this shard.
            completed_archives: Optional list of (pool, source, archive_name) newly completed.
            utc_date: Optional UTC date string (YYYY-MM-DD) override for tests.
        """
        now = _utc_now_iso()
        day = utc_date or _utc_today()
        is_512 = resolution_tier == 512
        is_1024 = resolution_tier == 1024
        total_uploaded = int(size_bytes) + int(metadata_size_bytes)

        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO shards (
                    shard_name, pool, resolution_tier, remote_path, metadata_remote_path,
                    num_samples, size_bytes, sha256, uploaded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    shard_name,
                    pool,
                    int(resolution_tier),
                    remote_path,
                    metadata_remote_path,
                    int(num_samples),
                    int(size_bytes),
                    sha256,
                    now,
                ),
            )

            self._conn.execute(
                """
                INSERT INTO daily_uploads (utc_date, bytes_uploaded)
                VALUES (?, ?)
                ON CONFLICT(utc_date) DO UPDATE SET
                    bytes_uploaded = bytes_uploaded + excluded.bytes_uploaded
                """,
                (day, total_uploaded),
            )

            for uid, orig_id, source, s_pool in sample_records:
                prev = self._conn.execute(
                    "SELECT has_512, has_1024 FROM processed_samples WHERE sample_uid = ?",
                    (uid,),
                ).fetchone()
                prev_512 = bool(prev["has_512"]) if prev else False
                prev_1024 = bool(prev["has_1024"]) if prev else False
                new_512 = prev_512 or is_512
                new_1024 = prev_1024 or is_1024

                self._conn.execute(
                    """
                    INSERT INTO processed_samples
                    (sample_uid, orig_id, source, pool, has_512, has_1024, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(sample_uid) DO UPDATE SET
                        has_512 = excluded.has_512,
                        has_1024 = excluded.has_1024,
                        updated_at = excluded.updated_at
                    """,
                    (uid, orig_id, source, s_pool, int(new_512), int(new_1024), now),
                )

                was_done = prev_512 and (prev_1024 if s_pool == "golden" else True)
                now_done = new_512 and (new_1024 if s_pool == "golden" else True)
                if now_done and not was_done:
                    self._conn.execute(
                        """
                        INSERT INTO source_counters (pool, source, count)
                        VALUES (?, ?, 1)
                        ON CONFLICT(pool, source) DO UPDATE SET count = count + 1
                        """,
                        (s_pool, source),
                    )

            if completed_archives:
                grouped: dict[tuple[str, str], list[str]] = {}
                for c_pool, c_source, c_archive in completed_archives:
                    grouped.setdefault((c_pool, c_source), []).append(c_archive)
                for (c_pool, c_source), names in grouped.items():
                    self._upsert_completed_archives_unlocked(c_pool, c_source, names)


def build_metadata_parquet_bytes(rows: list[dict[str, Any]]) -> bytes:
    """Serialize one shard's metadata rows into an in-memory Parquet buffer (zero disk I/O)."""
    now = _utc_now_iso()
    columns: dict[str, list[Any]] = {field.name: [] for field in METADATA_SCHEMA}
    for r in rows:
        columns["sample_uid"].append(str(r["sample_uid"]))
        columns["orig_id"].append(str(r["orig_id"]))
        columns["source"].append(str(r["source"]))
        columns["pool"].append(str(r["pool"]))
        columns["resolution_tier"].append(int(r["resolution_tier"]))
        columns["bucket_h"].append(int(r["bucket_h"]))
        columns["bucket_w"].append(int(r["bucket_w"]))
        columns["has_dino"].append(bool(r.get("has_dino", True)))
        columns["rating"].append(str(r.get("rating", "general")))
        columns["year"].append(int(r.get("year", 0)))
        columns["quality_tag"].append(str(r.get("quality_tag", "")))
        columns["caption_len"].append(int(r.get("caption_len", 0)))
        columns["original_caption"].append(str(r.get("original_caption", "")))
        columns["formatted_caption"].append(str(r.get("formatted_caption", "")))
        columns["shard_name"].append(str(r.get("shard_name", "")))
        columns["recorded_at_utc"].append(str(r.get("recorded_at_utc", now)))

    table = pa.table(columns, schema=METADATA_SCHEMA)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    return sink.getvalue().to_pybytes()
