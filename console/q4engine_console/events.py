"""Bounded Console operations and alert transitions, independent of request history."""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from .history import check_database_files, pack
from .metrics import Record

MAX_EVENTS = 4096
LEGACY_BYTES = 2 * 1024**2
ALERTS = {
    "admin_key",
    "api_key",
    "history_error",
    "metrics_unavailable",
    "offline",
    "ownership_unverified",
    "process_error",
    "stale",
    "trace_gap",
    "tracking_unavailable",
}
CONFIG_MODES = {"online", "drain", "rebuild"}
CONFIG_RESULTS = {"applied", "verified", "conflict", "unchanged", "unconfirmed", "restart_required"}
KINDS = {"config", "model", "cache", "alert", "benchmark"}
# A future setting could contain a key, path or free text. Opt it in explicitly.
NUMERIC_FIELDS = {
    "temperature",
    "top_k",
    "top_p",
    "max_batch_size",
    "max_kv_pages",
    "max_resident_states",
    "kv_admission_watermark",
    "scratch_bytes",
    "enable_cuda_graphs",
    "max_prefill_chunk",
    "enable_mixed_batch",
    "max_prefill_chunk_with_decode",
    "decode_steps_per_prefill_chunk",
    "decode_recent_grace_steps",
    "short_prefill_fast_tokens",
    "short_prefill_first",
    "prewarm_small_graphs",
    "enable_lpm_admission",
    "prefix_coalesce_min_tokens",
    "speculation_enabled",
    "dflash_block_size",
    "enable_tree_mtp",
    "enable_mixed_mtp",
    "enable_tool_spec",
    "max_body_bytes",
    "read_timeout_ms",
    "write_timeout_ms",
    "shutdown_timeout_ms",
}


def _allowed(key: str, value: object) -> bool:
    if key in NUMERIC_FIELDS:
        return (isinstance(value, int) and abs(value) < 2**53) or (
            isinstance(value, float) and math.isfinite(value)
        )
    if not isinstance(value, str):
        return False
    if key == "kv_cache_dtype":
        return value in ("bf16", "fp8", "nvfp4")
    if key == "log_format":
        return value in ("json", "text")
    if key == "cors_origin":
        # Exclude userinfo, paths, queries and arbitrary strings.
        return value in ("", "*", "null") or bool(
            re.fullmatch(r"https?://([\w.-]{1,253}|\[[A-Fa-f0-9:]{1,45}\])(:\d{1,5})?", value)
        )
    return False


def _number(value: object) -> int | None:
    return value if type(value) is int and 0 <= value < 2**53 else None


def _name(value: object) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(r"[\w:/ .@+-]{1,256}", value) else None


def event(
    identity: Record,
    ts: int,
    kind: str,
    mode: str,
    result: str,
    *,
    changes: Record | None = None,
    revision: int | None = None,
    target: str | None = None,
) -> Record:
    if kind not in KINDS:
        raise ValueError(f"Unsupported operation kind: {kind}")
    changes = changes or {}
    safe = {
        name: {"old": pair["old"], "new": pair["new"]}
        for name, pair in changes.items()
        if isinstance(pair, dict) and all(_allowed(name, pair.get(k)) for k in ("old", "new"))
    }
    model = _name(identity.get("model_id"))
    run = _name(identity.get("run_id"))
    return {
        "id": secrets.token_hex(16),
        "ts": ts,
        "kind": kind,
        "mode": mode,
        "result": result,
        "model_id": model,
        "run_id": run,
        "target_model_id": _name(target),
        "previous_revision": _number(identity.get("revision")),
        "revision": _number(revision),
        "changes": safe,
        "restorable": bool(
            kind == "config"
            and model
            and run
            and revision is not None
            and result in ("applied", "verified")
            and safe
            and len(safe) == len(changes)
            and any(pair["old"] != pair["new"] for pair in safe.values())
        ),
    }


def _legacy(path: Path) -> Iterator[Record]:
    """Read a bounded tail of the pre-existing audit. It lacks reliable run identity."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
            raise OSError("Expected a private audit file")
        start = max(0, info.st_size - LEGACY_BYTES)
        stream.seek(start)
        lines = stream.read(LEGACY_BYTES).split(b"\n")
    for line in lines[1 if start else 0 : -1][-MAX_EVENTS:]:
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(record, dict) or "id" in record:
            continue
        ts = _number(record.get("ts"))
        mode, outcome = record.get("mode"), record.get("result")
        changes = record.get("changes")
        if (
            ts is None
            or not isinstance(mode, str)
            or mode not in CONFIG_MODES | {"cache_reset"}
            or not isinstance(outcome, str)
            or outcome not in CONFIG_RESULTS
            or not isinstance(changes, dict)
        ):
            continue
        kind = "cache" if mode == "cache_reset" else "config"
        yield event({}, ts, kind, mode, outcome, changes=changes)


class Operations:
    """Accessed by worker threads. SQLite serializes writes from the sampler and controls."""

    def __init__(self, directory: Path):
        self.path = directory / "operations.sqlite3"
        self.audit = directory / "changes.jsonl"

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        check_database_files(self.path)
        # Closing a separate descriptor on an existing database can drop SQLite's process locks.
        try:
            info = self.path.lstat()
        except FileNotFoundError:
            flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
            try:
                os.close(os.open(self.path, flags, 0o600))
            except FileExistsError:
                pass
            info = self.path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise OSError("Expected a private operations database")
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            if db.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                db.execute("PRAGMA journal_mode=WAL")
            if not db.execute("PRAGMA user_version").fetchone()[0]:
                db.execute("BEGIN IMMEDIATE")
                if not db.execute("PRAGMA user_version").fetchone()[0]:
                    db.execute("""CREATE TABLE operations(
                        id TEXT UNIQUE NOT NULL, ts INTEGER NOT NULL, kind TEXT NOT NULL,
                        model_id TEXT, run_id TEXT, target_model_id TEXT, body TEXT NOT NULL)""")
                    db.execute("CREATE INDEX operation_time ON operations(ts)")
                    for row in _legacy(self.audit):
                        self._insert(db, row)
                    db.execute("PRAGMA user_version = 1")
                db.commit()
            yield db

    @staticmethod
    def _insert(db: sqlite3.Connection, row: Record) -> None:
        db.execute(
            """INSERT INTO operations VALUES(
                :id, :ts, :kind, :model_id, :run_id, :target_model_id, :body)""",
            {**row, "body": pack(row)},
        )

    def add(self, row: Record) -> None:
        with self._db() as db:
            self._insert(db, row)
            db.execute(
                "DELETE FROM operations WHERE rowid <= (SELECT max(rowid) FROM operations) - ?",
                (MAX_EVENTS,),
            )

    def get(self, identifier: str) -> Record | None:
        with self._db() as db:
            row = db.execute("SELECT body FROM operations WHERE id=?", (identifier,)).fetchone()
            return json.loads(row[0]) if row else None

    def query(
        self,
        start_ms: int,
        end_ms: int,
        model_id: str,
        run_id: str,
        kind: str | None,
        limit: int,
        offset: int,
    ) -> Record:
        args: list[object] = [start_ms, end_ms]
        where = " FROM operations WHERE ts BETWEEN ? AND ?"
        if model_id:
            where += " AND (model_id=? OR target_model_id=?)"
            args.extend([model_id, model_id])
        if run_id:
            where += " AND run_id=?"
            args.append(run_id)
        if kind:
            where += " AND kind=?"
            args.append(kind)
        with self._db() as db:
            db.execute("BEGIN")
            total = db.execute("SELECT count(*)" + where, args).fetchone()[0]
            rows = db.execute(
                "SELECT body" + where + " ORDER BY ts DESC,rowid DESC LIMIT ? OFFSET ?",
                [*args, limit, offset],
            )
            return {"total": total, "items": [json.loads(row[0]) for row in rows]}
