"""Latency distributions over retained inference requests, grouped by completion time."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from array import array
from collections import OrderedDict

from .metrics import Record
from .traces import TERMINAL

_CACHE_MAX = 64
_CACHE_TTL_SECONDS = 10.0
_CACHE_LOCK = threading.Lock()
_CACHE: OrderedDict[tuple[object, ...], tuple[float, Record]] = OrderedDict()


def clear_stats_cache() -> None:
    """Clear the bounded in-memory request statistics cache."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _copy_stats(stats: Record) -> Record:
    return {
        key: dict(value) if isinstance(value, dict) else value for key, value in stats.items()
    }


def _database_identity(db: sqlite3.Connection) -> tuple[str, int, int] | None:
    row = db.execute("PRAGMA database_list").fetchone()
    if row is None or not row[2]:
        return None
    path = str(row[2])
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (path, st.st_dev, st.st_ino)


def _watermark(db: sqlite3.Connection) -> tuple[int | None, ...]:
    row = db.execute(
        """SELECT
               (SELECT count(*) FROM requests),
               (SELECT min(started_at_ms) FROM requests),
               (SELECT max(started_at_ms) FROM requests),
               (SELECT max(ended_at_ms) FROM requests),
               (SELECT count(*) FROM requests WHERE ended_at_ms IS NULL),
               (SELECT coalesce(sum(cursor), 0) FROM runs),
               (SELECT coalesce(sum(lost), 0) FROM gaps)"""
    ).fetchone()
    return tuple(row)

REQUEST_MEASUREMENTS = (
    "ttft_ms",
    "decode_tok_s",
    "tpot_ms",
    "queue_wait_ms",
    "prefill_wait_ms",
    "prefill_ms",
)


def ensure_request_schema(db: sqlite3.Connection) -> None:
    """Backfill the recorded timestamps and measurements once for existing databases."""
    if "ended_at_ms" not in {row["name"] for row in db.execute("PRAGMA table_info(requests)")}:
        # Keep schema changes and backfill atomic even on a full disk.
        db.execute("SAVEPOINT request_columns")
        fields = ("ended_at_ms", "tpot_ms", "queue_wait_ms", "prefill_wait_ms", "prefill_ms")
        for field in fields:
            kind = "INTEGER" if field == "ended_at_ms" else "REAL"
            db.execute(f"ALTER TABLE requests ADD COLUMN {field} {kind}")
        try:
            db.execute("SELECT json_extract('{}', '$.x')")
        except sqlite3.OperationalError:
            # JSON functions were optional in SQLite versions before 3.38.
            db.create_function("json_extract", 2, lambda body, path: json.loads(body).get(path[2:]))
        assignments = ",".join(f"{field}=json_extract(body,'$.{field}')" for field in fields)
        db.execute(f"UPDATE requests SET {assignments} WHERE phase!='unknown'")
        db.execute("RELEASE request_columns")
    db.execute("CREATE INDEX IF NOT EXISTS request_end ON requests(ended_at_ms)")


def _distribution(values: array[float]) -> Record:
    """Use the same linear interpolation as the performance test scripts."""
    count = len(values)
    if not count:
        return {"count": 0, "avg": None, "p50": None, "p95": None, "p99": None}
    ordered = sorted(values)

    def percentile(p: float) -> float:
        pos = (count - 1) * p
        lower = ordered[int(pos)]
        return lower + (ordered[math.ceil(pos)] - lower) * (pos - int(pos))

    return {
        "count": count,
        "avg": math.fsum(values) / count,
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
    }


def summarize_requests(
    db: sqlite3.Connection, start_ms: int, end_ms: int, model_id: str, run_id: str, cutoff: int
) -> Record:
    retention_limited = start_ms < cutoff
    db_id = _database_identity(db)
    cache_key: tuple[object, ...] | None = None
    if db_id is not None:
        cache_key = (
            db_id,
            start_ms,
            end_ms,
            model_id,
            run_id,
            retention_limited,
            _watermark(db),
        )
        now = time.monotonic()
        with _CACHE_LOCK:
            hit = _CACHE.get(cache_key)
            if hit is not None:
                cached_at, cached_value = hit
                if now - cached_at <= _CACHE_TTL_SECONDS:
                    _CACHE.move_to_end(cache_key)
                    return _copy_stats(cached_value)
                del _CACHE[cache_key]

    filters = ""
    args: list[int | str] = [start_ms, end_ms]
    if model_id:
        filters += " AND r.model_id=?"
        args.append(model_id)
    if run_id:
        filters += " AND q.run_id=?"
        args.append(run_id)
    # The engine reports a cursor gap when it is detected, with no timestamps for lost rows.
    lost = db.execute(
        """SELECT coalesce(sum(q.lost),0) FROM gaps q JOIN runs r USING(run_id)
           WHERE q.ts BETWEEN ? AND ?"""
        + filters,
        args,
    ).fetchone()[0]
    unknown = db.execute(
        """SELECT count(*) FROM requests q INDEXED BY request_end CROSS JOIN runs r USING(run_id)
           WHERE q.ended_at_ms IS NULL
           AND q.started_at_ms+CAST(coalesce(q.elapsed_ms,0) AS INTEGER) BETWEEN ? AND ?"""
        + filters,
        args,
    ).fetchone()[0]

    # Select just the numeric columns. Store packed doubles and sort one series at a time.
    columns = ",".join("q." + field for field in REQUEST_MEASUREMENTS)
    rows = db.execute(
        f"""SELECT q.phase,q.elapsed_ms,{columns}
            FROM requests q INDEXED BY request_end CROSS JOIN runs r USING(run_id)
            WHERE q.ended_at_ms BETWEEN ? AND ?"""
        + filters,
        args,
    )
    counts = dict.fromkeys(TERMINAL, 0)
    series: list[array[float]] = [array("d") for _ in REQUEST_MEASUREMENTS]
    queue_count = 0
    wait_sum = elapsed_sum = 0.0
    for row in rows:
        phase = row["phase"]
        counts[phase] += 1
        if phase != "completed":
            continue
        for values, value in zip(series, row[2:], strict=True):
            if value is not None:
                values.append(value)
        elapsed = row["elapsed_ms"]
        admission, prefill = row["queue_wait_ms"], row["prefill_wait_ms"]
        if elapsed and admission is not None and prefill is not None:
            wait_sum += admission + prefill
            elapsed_sum += elapsed
            queue_count += 1
    result: Record = {
        "start_ms": start_ms,
        "end_ms": end_ms,
        "total": sum(counts.values()),
        **counts,
        "lost": lost,
        "unknown": unknown,
        "retention_limited": retention_limited,
        "queue_ratio": wait_sum / elapsed_sum if elapsed_sum else None,
        "queue_count": queue_count,
        **{k: _distribution(v) for k, v in zip(REQUEST_MEASUREMENTS, series, strict=True)},
    }
    if cache_key is not None:
        now = time.monotonic()
        with _CACHE_LOCK:
            expired = [k for k, (ts, _) in _CACHE.items() if now - ts > _CACHE_TTL_SECONDS]
            for key in expired:
                del _CACHE[key]
            while len(_CACHE) >= _CACHE_MAX:
                _CACHE.popitem(last=False)
            _CACHE[cache_key] = (now, _copy_stats(result))
    return result
