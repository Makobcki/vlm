"""SQLite state.db for zero-disk resumability, archive cursors, atomic commits & metadata bytes."""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

_TRAILING_INDEX_RE = re.compile(r"(\d+)(?:\.[A-Za-z][^./]*)*$")


def _parse_trailing_index(name: str) -> int | None:
    """Extract trailing numeric index from shard/part filenames (supports compound extensions)."""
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
        self._conn.execute("PRAGMA busy_timeout=30000;")
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA cache_size=-32000;")
        self._conn.execute("PRAGMA temp_store=MEMORY;")
        self._conn.execute("PRAGMA mmap_size=268435456;")
        self._completed_512: set[str] = set()
        self._completed_1024: set[str] = set()
        self._init_schema()
        self._load_completed_cache()

    def _load_completed_cache(self) -> None:
        """Load committed sample UIDs into in-memory sets for O(1) lock-free deduplication."""
        with self._lock:
            cur = self._conn.execute("SELECT sample_uid, has_512, has_1024 FROM processed_samples")
            c512 = self._completed_512
            c1024 = self._completed_1024
            for uid, h512, h1024 in cur:
                if h512:
                    c512.add(uid)
                if h1024:
                    c1024.add(uid)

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

        Prefers a separate read-only WAL connection for `backup()` so writers are not blocked
        behind `self._lock` during disk copy; falls back to `self._conn` under `self._lock`
        for `:memory:` databases or if URI read-only open fails.
        """
        dst = Path(snapshot_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=dst.parent,
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_dst = Path(tf.name)
        try:
            backed_up = False
            if str(self.db_path) != ":memory:" and self.db_path.is_file():
                src_conn: sqlite3.Connection | None = None
                try:
                    src_uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
                    src_conn = sqlite3.connect(src_uri, uri=True, timeout=30.0)
                    src_conn.execute("PRAGMA busy_timeout=30000;")
                    dst_conn = sqlite3.connect(str(tmp_dst), timeout=30.0)
                    try:
                        src_conn.backup(dst_conn)
                        dst_conn.commit()
                    finally:
                        dst_conn.close()
                    backed_up = True
                except sqlite3.Error as exc:
                    logger.debug(
                        "Read-only WAL backup connection failed (%s); "
                        "falling back to locked backup.",
                        exc,
                    )
                finally:
                    if src_conn is not None:
                        src_conn.close()

            if not backed_up:
                with self._lock:
                    dst_conn = sqlite3.connect(str(tmp_dst), timeout=30.0)
                    try:
                        self._conn.backup(dst_conn)
                        dst_conn.commit()
                    finally:
                        dst_conn.close()

            os.replace(tmp_dst, dst)
            return dst
        except BaseException:
            tmp_dst.unlink(missing_ok=True)
            raise

    def create_gzipped_snapshot(
        self,
        snapshot_path: str | Path,
        gz_path: str | Path,
        compresslevel: int = 6,
    ) -> Path:
        """Create a consistent SQLite snapshot, stream-compress it with gzip, and drop raw copy."""
        snap = Path(snapshot_path)
        gz = Path(gz_path)
        snap.parent.mkdir(parents=True, exist_ok=True)
        gz.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=snap.parent,
            prefix=f".{snap.name}.",
            suffix=".tmp",
            delete=False,
        ) as snap_tf:
            tmp_snap = Path(snap_tf.name)
        with tempfile.NamedTemporaryFile(
            dir=gz.parent,
            prefix=f".{gz.name}.",
            suffix=".tmp",
            delete=False,
        ) as gz_tf:
            tmp_gz = Path(gz_tf.name)
        try:
            self.create_snapshot(tmp_snap)
            with (
                tmp_snap.open("rb") as src_fh,
                gzip.open(tmp_gz, "wb", compresslevel=max(1, min(9, int(compresslevel)))) as dst_fh,
            ):
                shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
            os.replace(tmp_gz, gz)
            return gz
        except BaseException:
            tmp_gz.unlink(missing_ok=True)
            raise
        finally:
            tmp_snap.unlink(missing_ok=True)

    def __enter__(self) -> PipelineStateDB:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Sample deduplication
    # ------------------------------------------------------------------

    def is_sample_complete(
        self,
        sample_uid: str,
        require_1024: bool = False,
        require_512: bool = True,
    ) -> bool:
        """Return True if a sample is already committed for the required resolution(s)."""
        if require_512 and require_1024:
            with self._lock:
                return (sample_uid in self._completed_512) and (sample_uid in self._completed_1024)
        if require_512:
            return sample_uid in self._completed_512
        if require_1024:
            return sample_uid in self._completed_1024
        with self._lock:
            return (sample_uid in self._completed_512) or (sample_uid in self._completed_1024)

    def get_source_counts(self, pool: str) -> dict[str, int]:
        """Return committed sample counts per source for a given pool."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT source, count FROM source_counters WHERE pool = ?",
                (pool,),
            ).fetchall()
        return {str(r["source"]): int(r["count"]) for r in rows}

    def next_shard_index(
        self,
        pool: str,
        resolution_tier: int,
        shard_prefix: str | None = None,
    ) -> int:
        """Return next unused shard numeric index for (pool, resolution_tier).

        Uses ``max(existing_indices) + 1`` rather than ``COUNT(*)`` alone so out-of-order
        commits under parallel ``upload_workers`` never collide on resume. When ``shard_prefix``
        is supplied (multi-machine worker mode), considers only shards matching that prefix.
        """
        with self._lock:
            if shard_prefix:
                rows = self._conn.execute(
                    "SELECT shard_name FROM shards "
                    "WHERE pool = ? AND resolution_tier = ? AND shard_name LIKE ?",
                    (pool, resolution_tier, f"{shard_prefix}%"),
                ).fetchall()
            else:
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

    def next_metadata_part_index(self, part_prefix: str | None = None) -> int:
        """Return next global metadata part index (`part_<idx>.parquet`).

        Uses ``max(existing_part_indices) + 1`` rather than ``COUNT(*)`` alone so out-of-order
        commits under parallel ``upload_workers`` never overwrite an existing part on resume.
        When ``part_prefix`` is supplied (multi-machine worker mode), considers only metadata
        parts whose basename starts with ``part_prefix``.
        """
        with self._lock:
            rows = self._conn.execute("SELECT metadata_remote_path FROM shards").fetchall()
        max_idx = -1
        matched = 0
        for r in rows:
            raw_path = str(r["metadata_remote_path"])
            base = raw_path.rsplit("/", 1)[-1]
            if part_prefix and not base.startswith(part_prefix):
                continue
            matched += 1
            parsed = _parse_trailing_index(base)
            if parsed is not None and parsed > max_idx:
                max_idx = parsed
        return max(matched, max_idx + 1)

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

    @staticmethod
    def _archive_byte_cursor_key(pool: str, source: str) -> str:
        return f"archive_cursors:{pool}:{source}"

    def get_archive_cursors(self, pool: str, source: str) -> dict[str, int]:
        """Return saved safe byte resume offsets `{archive_name: byte_offset}` for partial tars."""
        raw = self.get_kv(self._archive_byte_cursor_key(pool, source))
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                return {}
            out: dict[str, int] = {}
            for k, v in data.items():
                iv = int(v)
                if iv > 0:
                    out[str(k)] = iv
            return out
        except Exception:
            return {}

    def _upsert_archive_cursors_unlocked(
        self,
        pool: str,
        source: str,
        updates: dict[str, int],
        remove_names: list[str] | None = None,
    ) -> None:
        if not updates and not remove_names:
            return
        key = self._archive_byte_cursor_key(pool, source)
        row = self._conn.execute("SELECT value FROM kv_state WHERE key = ?", (key,)).fetchone()
        existing: dict[str, int] = {}
        if row:
            try:
                loaded = json.loads(str(row["value"]))
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        iv = int(v)
                        if iv > 0:
                            existing[str(k)] = iv
            except Exception:
                existing = {}
        completed_set: set[str] = set()
        if updates:
            c_row = self._conn.execute(
                "SELECT value FROM kv_state WHERE key = ?",
                (self._archive_cursor_key(pool, source),),
            ).fetchone()
            if c_row:
                try:
                    c_loaded = json.loads(str(c_row["value"]))
                    if isinstance(c_loaded, list):
                        completed_set = {str(x) for x in c_loaded}
                except Exception:
                    completed_set = set()
        changed = False
        for name, off in updates.items():
            if name in completed_set:
                continue
            iv = int(off)
            if iv > existing.get(name, 0):
                existing[name] = iv
                changed = True
        if remove_names:
            for name in remove_names:
                if name in existing:
                    del existing[name]
                    changed = True
        if not changed:
            return
        payload = json.dumps(existing, sort_keys=True)
        self._conn.execute(
            "INSERT INTO kv_state (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, payload),
        )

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
                else:
                    logger.warning(
                        "Corrupt completed_archives entry for key=%s (expected JSON list, got %s); "
                        "resetting.",
                        key,
                        type(loaded).__name__,
                    )
            except Exception as exc:
                logger.warning(
                    "Corrupt JSON in completed_archives for key=%s (%s); resetting.",
                    key,
                    exc,
                )
                existing = set()
        existing.update(archive_names)
        payload = json.dumps(sorted(existing))
        self._conn.execute(
            "INSERT INTO kv_state (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, payload),
        )
        self._upsert_archive_cursors_unlocked(pool, source, {}, remove_names=archive_names)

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

    def get_all_daily_uploads(self) -> dict[str, int]:
        """Return `{utc_date: bytes_uploaded}` for all recorded days."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT utc_date, bytes_uploaded FROM daily_uploads"
            ).fetchall()
        return {str(r["utc_date"]): int(r["bytes_uploaded"]) for r in rows}

    def get_or_init_worker_partition(
        self,
        pool: str,
        worker_id: int,
        num_workers: int,
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Persist or verify multi-machine worker partition metadata for a pool.

        Snapshots the initial shared `source_counters` and `daily_uploads` on first launch of
        worker `worker_id` so subsequent restarts compute identical remaining quotas without
        double-splitting. Raises `ValueError` if an existing worker DB was created for a
        different `(worker_id, num_workers)` topology.

        Returns:
            Tuple of `(base_source_counts, base_daily_uploads)`.
        """
        if num_workers < 1 or not (0 <= worker_id < num_workers):
            raise ValueError(
                f"Invalid worker partition: worker_id={worker_id}, num_workers={num_workers}."
            )
        key = f"worker_partition:{pool}"
        with self._lock, self._conn:
            row = self._conn.execute("SELECT value FROM kv_state WHERE key = ?", (key,)).fetchone()
            if row is not None:
                saved = json.loads(str(row["value"]))
                saved_wid = int(saved.get("worker_id", -1))
                saved_nw = int(saved.get("num_workers", -1))
                if saved_wid != worker_id or saved_nw != num_workers:
                    raise ValueError(
                        f"Existing worker state {self.db_path} for pool '{pool}' belongs to "
                        f"worker {saved_wid}/{saved_nw}, cannot reuse as worker "
                        f"{worker_id}/{num_workers}. Run `--merge-worker-states` first before "
                        "changing `--num-workers`."
                    )
                base_sources = {
                    str(k): int(v) for k, v in dict(saved.get("base_source_counts") or {}).items()
                }
                base_daily = {
                    str(k): int(v) for k, v in dict(saved.get("base_daily_uploads") or {}).items()
                }
                return base_sources, base_daily

            base_sources = self.get_source_counts(pool)
            base_daily = self.get_all_daily_uploads()
            payload = json.dumps(
                {
                    "worker_id": int(worker_id),
                    "num_workers": int(num_workers),
                    "base_source_counts": base_sources,
                    "base_daily_uploads": base_daily,
                    "initialized_at": _utc_now_iso(),
                },
                sort_keys=True,
            )
            self._conn.execute(
                "INSERT INTO kv_state (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, payload),
            )
            return base_sources, base_daily

    def merge_from(
        self,
        other_db_path: str | Path,
        *,
        golden_require_512: bool = True,
    ) -> dict[str, int]:
        """Idempotently merge another worker's SQLite `state.db` into this database.

        Merges shards, sample completion flags, archive completion sets (union), byte resume
        cursors (element-wise max), daily upload totals (only for newly added shards), and
        recomputes `source_counters` accurately from `processed_samples` without double-counting.

        Args:
            other_db_path: Path to the source worker SQLite database file.
            golden_require_512: Whether `golden` pool completion requires both 512px and 1024px.

        Returns:
            Summary dict with `shards_added`, `samples_merged`, and `archives_merged`.
        """
        src_path = Path(other_db_path)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source state DB not found: {src_path}")

        src_conn = sqlite3.connect(f"{src_path.resolve().as_uri()}?mode=ro", uri=True, timeout=30.0)
        src_conn.row_factory = sqlite3.Row
        try:
            qc_rows = src_conn.execute("PRAGMA quick_check;").fetchall()
            if not qc_rows or any(str(r[0]).lower() != "ok" for r in qc_rows):
                raise RuntimeError(f"PRAGMA quick_check failed for {src_path}: {qc_rows!r}")
            src_shards = src_conn.execute(
                "SELECT shard_name, pool, resolution_tier, remote_path, metadata_remote_path, "
                "num_samples, size_bytes, sha256, uploaded_at FROM shards"
            ).fetchall()
            src_samples = src_conn.execute(
                "SELECT sample_uid, orig_id, source, pool, has_512, has_1024, updated_at "
                "FROM processed_samples"
            ).fetchall()
            src_kv = src_conn.execute("SELECT key, value FROM kv_state").fetchall()
        finally:
            src_conn.close()

        shards_added = 0
        archives_merged = 0

        with self._lock:
            with self._conn:
                existing_shards = {
                    str(r["shard_name"])
                    for r in self._conn.execute("SELECT shard_name FROM shards").fetchall()
                }
                new_shard_rows: list[tuple[Any, ...]] = []
                daily_deltas: dict[str, int] = {}
                for row in src_shards:
                    sname = str(row["shard_name"])
                    if sname in existing_shards:
                        continue
                    existing_shards.add(sname)
                    new_shard_rows.append(
                        (
                            sname,
                            str(row["pool"]),
                            int(row["resolution_tier"]),
                            str(row["remote_path"]),
                            str(row["metadata_remote_path"]),
                            int(row["num_samples"]),
                            int(row["size_bytes"]),
                            str(row["sha256"]),
                            str(row["uploaded_at"]),
                        )
                    )
                    day = str(row["uploaded_at"])[:10]
                    if len(day) == 10 and day[4] == "-" and day[7] == "-":
                        daily_deltas[day] = daily_deltas.get(day, 0) + int(row["size_bytes"])

                if new_shard_rows:
                    self._conn.executemany(
                        """
                        INSERT OR IGNORE INTO shards (
                            shard_name, pool, resolution_tier, remote_path, metadata_remote_path,
                            num_samples, size_bytes, sha256, uploaded_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        new_shard_rows,
                    )
                    shards_added = len(new_shard_rows)

                if daily_deltas:
                    self._conn.executemany(
                        """
                        INSERT INTO daily_uploads (utc_date, bytes_uploaded)
                        VALUES (?, ?)
                        ON CONFLICT(utc_date) DO UPDATE SET
                            bytes_uploaded = daily_uploads.bytes_uploaded + excluded.bytes_uploaded
                        """,
                        list(daily_deltas.items()),
                    )

                if src_samples:
                    self._conn.executemany(
                        """
                        INSERT INTO processed_samples
                        (sample_uid, orig_id, source, pool, has_512, has_1024, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(sample_uid) DO UPDATE SET
                            has_512 = MAX(processed_samples.has_512, excluded.has_512),
                            has_1024 = MAX(processed_samples.has_1024, excluded.has_1024),
                            updated_at = MAX(processed_samples.updated_at, excluded.updated_at)
                        """,
                        [
                            (
                                str(r["sample_uid"]),
                                str(r["orig_id"]),
                                str(r["source"]),
                                str(r["pool"]),
                                int(r["has_512"]),
                                int(r["has_1024"]),
                                str(r["updated_at"]),
                            )
                            for r in src_samples
                        ],
                    )

                # Recompute source_counters directly from deduplicated processed_samples
                self._conn.execute("DELETE FROM source_counters")
                golden_cond = (
                    "(has_512 = 1 AND has_1024 = 1)" if golden_require_512 else "(has_1024 = 1)"
                )
                self._conn.execute(
                    f"""
                    INSERT INTO source_counters (pool, source, count)
                    SELECT pool, source, COUNT(*)
                    FROM processed_samples
                    WHERE (pool != 'golden' AND has_512 = 1)
                       OR (pool = 'golden' AND {golden_cond})
                    GROUP BY pool, source
                    """
                )

                # Merge completed_archives:* (set union) and archive_cursors:* (element-wise max)
                for kv_row in src_kv:
                    k = str(kv_row["key"])
                    v = str(kv_row["value"])
                    if k.startswith("completed_archives:"):
                        parts = k.split(":", 2)
                        if len(parts) == 3:
                            try:
                                names = json.loads(v)
                            except Exception:
                                names = []
                            if isinstance(names, list) and names:
                                name_strs = [str(x) for x in names]
                                self._upsert_completed_archives_unlocked(
                                    parts[1], parts[2], name_strs
                                )
                                archives_merged += len(name_strs)
                    elif k.startswith("archive_cursors:"):
                        parts = k.split(":", 2)
                        if len(parts) == 3:
                            try:
                                cursors = json.loads(v)
                            except Exception:
                                cursors = {}
                            if isinstance(cursors, dict) and cursors:
                                updates = {
                                    str(ak): int(av) for ak, av in cursors.items() if int(av) > 0
                                }
                                self._upsert_archive_cursors_unlocked(parts[1], parts[2], updates)

            # Refresh in-memory completion cache after transaction commits
            self._completed_512.clear()
            self._completed_1024.clear()
            self._load_completed_cache()

        return {
            "shards_added": shards_added,
            "samples_merged": len(src_samples),
            "archives_merged": archives_merged,
        }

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
        archive_cursors: dict[tuple[str, str, str], int] | None = None,
        utc_date: str | None = None,
        require_512: bool = True,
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
            require_512: Whether 512px completion is required to count a sample as complete
                (set False for 1024px-only golden runs with `dual_encode_512=False`).
        """
        now = _utc_now_iso()
        day = utc_date or _utc_today()
        is_512 = resolution_tier == 512
        is_1024 = resolution_tier == 1024
        total_uploaded = int(size_bytes) + int(metadata_size_bytes)

        with self._lock:
            new_512_uids: list[str] = []
            new_1024_uids: list[str] = []

            with self._conn:
                existing_shard = self._conn.execute(
                    "SELECT 1 FROM shards WHERE shard_name = ?",
                    (shard_name,),
                ).fetchone()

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

                if existing_shard is None:
                    self._conn.execute(
                        """
                        INSERT INTO daily_uploads (utc_date, bytes_uploaded)
                        VALUES (?, ?)
                        ON CONFLICT(utc_date) DO UPDATE SET
                            bytes_uploaded = bytes_uploaded + excluded.bytes_uploaded
                        """,
                        (day, total_uploaded),
                    )

                upsert_rows: list[tuple[str, str, str, str, int, int, str]] = []
                counter_deltas: dict[tuple[str, str], int] = {}
                seen_in_batch_512: set[str] = set()
                seen_in_batch_1024: set[str] = set()

                for uid, orig_id, source, s_pool in sample_records:
                    prev_512 = (uid in self._completed_512) or (uid in seen_in_batch_512)
                    prev_1024 = (uid in self._completed_1024) or (uid in seen_in_batch_1024)
                    new_512 = prev_512 or is_512
                    new_1024 = prev_1024 or is_1024

                    if new_512 and not prev_512:
                        seen_in_batch_512.add(uid)
                        new_512_uids.append(uid)
                    if new_1024 and not prev_1024:
                        seen_in_batch_1024.add(uid)
                        new_1024_uids.append(uid)

                    upsert_rows.append(
                        (uid, orig_id, source, s_pool, int(new_512), int(new_1024), now)
                    )

                    need_512 = bool(require_512) or (s_pool != "golden")
                    need_1024 = s_pool == "golden"
                    was_done = (prev_512 if need_512 else True) and (
                        prev_1024 if need_1024 else True
                    )
                    now_done = (new_512 if need_512 else True) and (new_1024 if need_1024 else True)
                    if now_done and not was_done:
                        key = (s_pool, source)
                        counter_deltas[key] = counter_deltas.get(key, 0) + 1

                if upsert_rows:
                    self._conn.executemany(
                        """
                        INSERT INTO processed_samples
                        (sample_uid, orig_id, source, pool, has_512, has_1024, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(sample_uid) DO UPDATE SET
                            has_512 = MAX(processed_samples.has_512, excluded.has_512),
                            has_1024 = MAX(processed_samples.has_1024, excluded.has_1024),
                            updated_at = excluded.updated_at
                        """,
                        upsert_rows,
                    )

                if counter_deltas:
                    self._conn.executemany(
                        """
                        INSERT INTO source_counters (pool, source, count)
                        VALUES (?, ?, ?)
                        ON CONFLICT(pool, source) DO UPDATE SET
                            count = source_counters.count + excluded.count
                        """,
                        [
                            (s_pool, source, delta)
                            for (s_pool, source), delta in counter_deltas.items()
                        ],
                    )

                if completed_archives:
                    grouped: dict[tuple[str, str], list[str]] = {}
                    for c_pool, c_source, c_archive in completed_archives:
                        grouped.setdefault((c_pool, c_source), []).append(c_archive)
                    for (c_pool, c_source), names in grouped.items():
                        self._upsert_completed_archives_unlocked(c_pool, c_source, names)

                if archive_cursors:
                    completed_set = set(completed_archives or ())
                    grouped_c: dict[tuple[str, str], dict[str, int]] = {}
                    for (c_pool, c_source, c_archive), off in archive_cursors.items():
                        if (c_pool, c_source, c_archive) in completed_set:
                            continue
                        if int(off) > 0:
                            grouped_c.setdefault((c_pool, c_source), {})[c_archive] = int(off)
                    for (c_pool, c_source), updates in grouped_c.items():
                        self._upsert_archive_cursors_unlocked(c_pool, c_source, updates)

            # Update in-memory sets ONLY AFTER self._conn.__exit__() has committed.
            if new_512_uids:
                self._completed_512.update(new_512_uids)
            if new_1024_uids:
                self._completed_1024.update(new_1024_uids)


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
