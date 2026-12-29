"""SQLite history. All methods run on worker threads, never on an inference path."""

from __future__ import annotations

import json
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .metrics import HISTORY_METRICS, MetricMap, Record, now_ms, rates

HOUR = 3_600_000
MINUTE = 60_000
DAY = 24 * HOUR


@dataclass(frozen=True)
class Retention:
    raw_hours: int = 24
    summary_days: int = 30
    request_days: int = 7
    max_mb: int = 512

    def __post_init__(self) -> None:
        if not (
            1 <= self.raw_hours <= 8760
            and 1 <= self.summary_days <= 3650
            and 1 <= self.request_days <= 3650
            and 16 <= self.max_mb <= 1_048_576
        ):
            raise ValueError("Invalid retention limits (minimum database size is 16 MiB)")


def pack(data: object) -> str:
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


def combine(total: MetricMap, increments: MetricMap) -> None:
    for key, value in increments.items():
        total[key] = total.get(key, 0.0) + value


def check_database_files(path: Path) -> None:
    """Reject links before SQLite can follow a database, journal or WAL filename."""
    for suffix in ("", "-journal", "-wal", "-shm"):
        try:
            info = path.with_name(path.name + suffix).lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("Expected private, unlinked SQLite files")


class History:
    def __init__(self, path: Path, limits: Retention):
        self.path = path
        self.limits = limits
        self.last_cleanup = 0
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs(
                    run_id TEXT PRIMARY KEY, model_id TEXT NOT NULL,
                    started_at_ms INTEGER NOT NULL, last_seen_ms INTEGER NOT NULL,
                    cursor INTEGER NOT NULL DEFAULT 0, architecture TEXT
                );
                CREATE TABLE IF NOT EXISTS samples(
                    bucket INTEGER NOT NULL, run_id TEXT NOT NULL, summary INTEGER NOT NULL,
                    ts INTEGER NOT NULL, metrics TEXT NOT NULL, gpu TEXT NOT NULL, delta TEXT NOT NULL,
                    PRIMARY KEY(summary,bucket,run_id)
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS requests(
                    run_id TEXT NOT NULL, request_id INTEGER NOT NULL, started_at_ms INTEGER NOT NULL,
                    phase TEXT NOT NULL, elapsed_ms REAL, ttft_ms REAL, decode_tok_s REAL,
                    body TEXT NOT NULL, PRIMARY KEY(run_id,request_id)
                ) WITHOUT ROWID;
                CREATE INDEX IF NOT EXISTS request_time ON requests(started_at_ms);
                CREATE INDEX IF NOT EXISTS request_phase ON requests(phase,started_at_ms);
                CREATE INDEX IF NOT EXISTS request_run ON requests(run_id,started_at_ms);
                CREATE INDEX IF NOT EXISTS sample_time ON samples(ts);
                CREATE INDEX IF NOT EXISTS model_runs ON runs(model_id,started_at_ms);
                CREATE TABLE IF NOT EXISTS gaps(ts INTEGER, run_id TEXT, lost INTEGER);
            """)
            if "architecture" not in {r["name"] for r in db.execute("PRAGMA table_info(runs)")}:
                db.execute("ALTER TABLE runs ADD COLUMN architecture TEXT")
        self.expire(now_ms())
        # A smaller startup budget leaves free pages in the old file. Release
        # those pages once, outside sampling and before any readers are active.
        if path.stat().st_size > limits.max_mb * 1024**2:
            with self._db() as db:
                db.execute("VACUUM")

    @contextmanager
    def keep_open(self) -> Iterator[None]:
        """Keep the WAL open between samples without holding a read transaction."""
        with self._db() as db:
            db.execute("SELECT 1 FROM runs LIMIT 1").fetchall()
            yield

    def expire(self, ts: int) -> None:
        if ts - self.last_cleanup >= 60_000:
            with self._db(write=True) as db:
                self._prune(db, ts)

    @contextmanager
    def _db(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        check_database_files(self.path)
        db = sqlite3.connect(self.path, timeout=2)
        db.row_factory = sqlite3.Row
        try:
            with db:
                if write:
                    pages = (
                        self.limits.max_mb * 1024**2 // db.execute("PRAGMA page_size").fetchone()[0]
                    )
                    db.execute(f"PRAGMA max_page_count={pages}")
                    db.execute("PRAGMA synchronous=NORMAL")
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def cursor(self, run_id: str) -> int:
        with self._db() as db:
            row = db.execute("SELECT cursor FROM runs WHERE run_id=?", (run_id,)).fetchone()
            return row[0] if row else 0

    @staticmethod
    def _run(
        db: sqlite3.Connection, run_id: str, model: str, ts: int, architecture: str | None = None
    ) -> None:
        db.execute(
            """INSERT INTO runs(run_id,model_id,started_at_ms,last_seen_ms,architecture)
               VALUES(?,?,?,?,?)
               ON CONFLICT(run_id) DO UPDATE SET last_seen_ms=max(excluded.last_seen_ms,last_seen_ms),
                 started_at_ms=min(excluded.started_at_ms,started_at_ms),
                 architecture=coalesce(runs.architecture,excluded.architecture)""",
            (run_id, model, ts, ts, architecture),
        )

    def sample(self, point: Record, delta: MetricMap) -> None:
        ts, run = point["ts"], point["run_id"]
        metrics = pack({k: v for k, v in point["metrics"].items() if k in HISTORY_METRICS})
        gpu = pack(point["gpu"])
        minute = ts - ts % 60_000
        with self._db(write=True) as db:
            self._run(db, run, point["model_id"], ts, point.get("architecture"))
            inserted = db.execute(
                "INSERT OR IGNORE INTO samples VALUES(?,?,0,?,?,?,?)",
                (ts, run, ts, metrics, gpu, pack(delta)),
            )
            if not inserted.rowcount:
                return
            row = db.execute(
                "SELECT delta FROM samples WHERE bucket=? AND run_id=? AND summary=1",
                (minute, run),
            ).fetchone()
            total = json.loads(row[0]) if row else {}
            combine(total, delta)
            db.execute(
                "INSERT OR REPLACE INTO samples VALUES(?,?,1,?,?,?,?)",
                (minute, run, ts, metrics, gpu, pack(total)),
            )
            self._prune(db, ts)

    def ingest(self, page: Record) -> int:
        """Commit completed rows and their cursor atomically. Safe to replay the shutdown file."""
        run = page["run_id"]
        ts = now_ms()
        with self._db(write=True) as db:
            rows = page["completed"]
            if rows:
                self._run(db, run, page["model_id"], min(r["started_at_ms"] for r in rows))
                self._run(
                    db,
                    run,
                    page["model_id"],
                    max(r["ended_at_ms"] or r["started_at_ms"] for r in rows),
                )
            else:
                self._run(db, run, page["model_id"], ts)
            cursor = db.execute("SELECT cursor FROM runs WHERE run_id=?", (run,)).fetchone()[0]
            lost = max(0, page["oldest_seq"] - cursor - 1)
            if lost:
                db.execute("INSERT INTO gaps VALUES(?,?,?)", (ts, run, lost))
            for index, item in enumerate(rows):
                if item["seq"] <= cursor:
                    continue
                # A full shutdown snapshot can exceed the remaining space in a small database.
                # Reclaim space within this transaction, before the write can hit the page limit.
                if index % 256 == 0:
                    self._prune(db, ts)
                self._request(db, item)
                cursor = item["seq"]
            db.execute("UPDATE runs SET cursor=? WHERE run_id=?", (cursor, run))
            self._prune(db, ts)
        return lost

    @staticmethod
    def _request(db: sqlite3.Connection, row: Record) -> None:
        db.execute(
            """INSERT INTO requests VALUES(?,?,?,?,?,?,?,?)
               ON CONFLICT(run_id,request_id) DO UPDATE SET phase=excluded.phase,
               elapsed_ms=excluded.elapsed_ms,ttft_ms=excluded.ttft_ms,
               decode_tok_s=excluded.decode_tok_s,body=excluded.body
               WHERE requests.phase='unknown'""",
            (
                row["run_id"],
                row["request_id"],
                row["started_at_ms"],
                row["phase"],
                row["elapsed_ms"],
                row["ttft_ms"],
                row["decode_tok_s"],
                pack(row),
            ),
        )

    def mark_unknown(self, active: list[Record]) -> None:
        """A late final record may replace an interrupted request, but never the reverse."""
        with self._db(write=True) as db:
            for item in active:
                self._run(db, item["run_id"], item["model_id"], item["started_at_ms"])
                self._request(db, {**item, "phase": "unknown"})

    def resume(self, active: list[Record]) -> None:
        """A fresh active snapshot supersedes a previously unknown status."""
        with self._db(write=True) as db:
            db.executemany(
                "DELETE FROM requests WHERE run_id=? AND request_id=? AND phase='unknown'",
                ((item["run_id"], item["request_id"]) for item in active),
            )

    def _prune(self, db: sqlite3.Connection, ts: int) -> None:
        # Delete in chronological order so the oldest records give way to newer samples.
        limit = self.limits
        if ts - self.last_cleanup >= 60_000:
            for summary, age in ((0, HOUR * limit.raw_hours), (1, DAY * limit.summary_days)):
                db.execute("DELETE FROM samples WHERE summary=? AND bucket<?", (summary, ts - age))
            db.execute(
                "DELETE FROM requests WHERE started_at_ms<?", (ts - DAY * limit.request_days,)
            )
            cutoff = ts - max(
                limit.raw_hours * HOUR, max(limit.summary_days, limit.request_days) * DAY
            )
            db.execute("DELETE FROM gaps WHERE ts<?", (cutoff,))
            db.execute("DELETE FROM runs WHERE last_seen_ms<?", (cutoff,))
            self.last_cleanup = ts

        pages = db.execute("PRAGMA page_count").fetchone()[0]
        capacity = limit.max_mb * 1024**2 // db.execute("PRAGMA page_size").fetchone()[0]
        if pages < capacity * 0.85:
            return
        while pages - db.execute("PRAGMA freelist_count").fetchone()[0] > capacity * 0.80:
            # Pick the globally oldest rows by observation time. Removing a
            # whole batch from one table can wipe out recent, sparse samples.
            oldest = db.execute("""
                SELECT started_at_ms AS ts,2 AS kind,run_id,request_id AS id FROM requests
                UNION ALL SELECT ts,summary,run_id,bucket FROM samples
                ORDER BY ts LIMIT 512
            """).fetchall()
            if not oldest:
                break
            db.executemany(
                "DELETE FROM requests WHERE run_id=? AND request_id=?",
                ((r["run_id"], r["id"]) for r in oldest if r["kind"] == 2),
            )
            db.executemany(
                "DELETE FROM samples WHERE summary=? AND bucket=? AND run_id=?",
                ((r["kind"], r["id"], r["run_id"]) for r in oldest if r["kind"] != 2),
            )

    def runs(self) -> Record:
        with self._db() as db:
            runs = db.execute("""SELECT run_id,model_id,architecture,started_at_ms,last_seen_ms
                               FROM runs ORDER BY last_seen_ms DESC LIMIT 500""")
            gaps = db.execute("SELECT ts,run_id,lost FROM gaps ORDER BY ts DESC LIMIT 100")
            return {
                "runs": [dict(r) for r in runs],
                "gaps": [dict(r) for r in gaps],
                "retention": asdict(self.limits),
            }

    def requests(
        self,
        *,
        start_ms: int = 0,
        end_ms: int = 2**63 - 1,
        model_id: str = "",
        run_id: str = "",
        phase: str = "",
        request_id: int | None = None,
        min_ms: float | None = None,
        sort: str = "started_at_ms",
        order: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> Record:
        if sort not in ("started_at_ms", "ttft_ms", "elapsed_ms", "decode_tok_s") or order not in (
            "asc",
            "desc",
        ):
            raise ValueError("Unsupported sort")
        args: list[Any] = [start_ms, end_ms]
        conditions = ["q.started_at_ms BETWEEN ? AND ?"]
        for sql, value in (
            ("r.model_id=?", model_id),
            ("q.run_id=?", run_id),
            ("q.phase=?", phase),
            ("q.request_id=?", request_id),
            ("q.elapsed_ms>=?", min_ms),
        ):
            if value is not None and value != "":
                conditions.append(sql)
                args.append(value)
        query = " FROM requests q JOIN runs r USING(run_id) WHERE " + " AND ".join(conditions)
        with self._db() as db:
            db.execute("BEGIN")
            total = db.execute("SELECT count(*)" + query, args).fetchone()[0]
            rows = db.execute(
                "SELECT q.body"
                + query
                + f" ORDER BY q.{sort} {order} NULLS LAST,q.run_id,q.request_id DESC LIMIT ? OFFSET ?",
                [*args, limit, offset],
            )
            return {"total": total, "items": [json.loads(row[0]) for row in rows]}

    @staticmethod
    def _sections(
        db: sqlite3.Connection, start: int, end: int, rollup: bool
    ) -> Iterator[tuple[int, int, int]]:
        """Use raw samples for partial minutes and for data older than the first summary."""
        oldest = db.execute("SELECT min(bucket) FROM samples WHERE summary=1").fetchone()[0]
        if not rollup or oldest is None:
            yield 0, start, end
            return

        def has_raw(minute: int) -> bool:
            return (
                db.execute(
                    "SELECT 1 FROM samples WHERE summary=0 AND bucket BETWEEN ? AND ? LIMIT 1",
                    (minute, min(minute + MINUTE - 1, 2**63 - 1)),
                ).fetchone()
                is not None
            )

        first = max(oldest, start - start % MINUTE)
        last = end - end % MINUTE
        if start > first and has_raw(first):
            first += MINUTE
        if end % MINUTE != MINUTE - 1 and has_raw(last):
            last -= MINUTE
        if first > last:
            yield 0, start, end
            return
        if start < first:
            yield 0, start, first - 1
        yield 1, max(start, first), min(end, last + MINUTE - 1)
        if end >= last + MINUTE:
            yield 0, last + MINUTE, end

    def history(self, start_ms: int, end_ms: int, model_id: str = "", run_id: str = "") -> Record:
        filters, args = "", []
        for key, value in (("model_id", model_id), ("run_id", run_id)):
            if value:
                filters += " AND r." + key + "=?"
                args.append(value)
        # Avoid overlapping raw and rolled-up counters. Return at most ~900 time buckets.
        duration = end_ms - start_ms
        rollup = duration > HOUR * 2 or start_ms < now_ms() - self.limits.raw_hours * HOUR
        step = max(MINUTE if rollup else 1, duration // 900)
        query = " FROM samples s JOIN runs r USING(run_id) WHERE 1" + filters
        points: list[Record] = []
        last_group = None
        with self._db() as db:
            db.execute("BEGIN")
            bounds = [
                db.execute("SELECT " + fn + "(ts)" + query, args).fetchone()[0]
                for fn in ("min", "max")
            ]
            for summary, lo, hi in self._sections(db, start_ms, end_ms, rollup):
                rows = db.execute(
                    "SELECT s.ts,s.run_id,r.model_id,r.architecture,s.metrics,s.gpu,s.delta"
                    + query
                    + " AND summary=? AND bucket BETWEEN ? AND ? AND ts BETWEEN ? AND ?"
                    + " ORDER BY bucket,s.ts,run_id",
                    [*args, summary, lo - lo % MINUTE if summary else lo, hi, lo, hi],
                )
                for row in rows:
                    group = (row["run_id"], row["ts"] // step)
                    if group != last_group:
                        last_group = group
                        total: MetricMap = {}
                        points.append(
                            {field: row[field] for field in ("run_id", "model_id", "architecture")}
                        )
                    combine(total, json.loads(row["delta"]))
                    points[-1].update(
                        ts=row["ts"],
                        rates=rates(total),
                        metrics=json.loads(row["metrics"]),
                        gpu=json.loads(row["gpu"]),
                    )
        return {
            "source": "sqlite",
            "fallback": False,
            "points": points,
            "earliest_ms": bounds[0],
            "latest_ms": bounds[1],
        }
