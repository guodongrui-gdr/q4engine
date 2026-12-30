"""Persist and export bounded, structured benchmark results without raw process output."""

from __future__ import annotations

import csv
import html
import io
import json
import math
import os
import re
import sqlite3
import stat
from contextlib import closing
from pathlib import Path

from .history import check_database_files, pack
from .metrics import Record

_LIMIT = 50
_TEXT = (
    "model_id",
    "architecture",
    "mode",
    "draft_id",
    "kv_cache_dtype",
    "status",
    "error",
    "version",
    "binary_sha256",
    "gpu",
    "driver",
)
_COUNTS = (
    "started_at_ms",
    "ended_at_ms",
    "batch_size",
    "prompt_len",
    "decode_steps",
    "mtp_depth",
    "dflash_block_size",
)


def _record(job: Record) -> Record:
    # Only copy public fields. The benchmark process also knows file paths and launch flags.
    key = job.get("id")
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
        raise ValueError("Invalid benchmark ID")
    clean: Record = {"id": key}
    for name in _TEXT:
        text = job.get(name)
        if text is not None and (
            not isinstance(text, str)
            or len(text) > 256
            or not text.isprintable()
            or "/" in text
            or "\\" in text
            or (name == "error" and not re.fullmatch("[A-Za-z0-9_.-]+", text))
            or (name == "binary_sha256" and not re.fullmatch("[a-f0-9]{64}", text))
        ):
            raise ValueError("Invalid benchmark metadata")
        clean[name] = text
    for name in _COUNTS:
        count = job.get(name)
        if (count is not None or name == "started_at_ms") and (
            type(count) is not int or not 0 <= count < 2**63
        ):
            raise ValueError("Invalid benchmark parameter")
        clean[name] = count
    metrics = job.get("metrics", {})
    if not isinstance(metrics, dict) or len(metrics) > 128:
        raise ValueError("Invalid benchmark metrics")
    for name, value in metrics.items():
        if (
            not isinstance(name, str)
            or not re.fullmatch("[a-z][a-z0-9_]{0,63}", name)
            or not (
                (type(value) is int and abs(value) < 2**64)
                or (type(value) is float and math.isfinite(value))
            )
        ):
            raise ValueError("Invalid benchmark measurement")
    clean["metrics"] = dict(metrics)
    return clean


class BenchStore:
    """Store the latest 50 jobs in the private Console data directory."""

    def __init__(self, data_dir: Path):
        self.path = data_dir / "benchmarks.sqlite3"
        with closing(self._connect()) as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS benchmarks(
                   id TEXT PRIMARY KEY, started_at_ms INTEGER NOT NULL, body TEXT NOT NULL)"""
            )

    def _connect(self) -> sqlite3.Connection:
        parent = self.path.parent.lstat()
        if (
            not stat.S_ISDIR(parent.st_mode)
            or parent.st_uid != os.geteuid()
            or parent.st_mode & 0o077
        ):
            raise OSError("Expected a private Console data directory")
        check_database_files(self.path)
        # Closing a separate descriptor on an existing database can drop SQLite's process locks.
        try:
            info = self.path.lstat()
        except FileNotFoundError:
            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            os.close(os.open(self.path, flags, 0o600))
            info = self.path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise OSError("Expected a private benchmark database")
        return sqlite3.connect(self.path, timeout=2)

    def save(self, job: Record) -> None:
        record = _record(job)
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO benchmarks VALUES(?,?,?)",
                (record["id"], record["started_at_ms"], pack(record)),
            )
            db.execute(
                """DELETE FROM benchmarks WHERE rowid IN (
                    SELECT rowid FROM benchmarks ORDER BY started_at_ms DESC, rowid DESC
                    LIMIT -1 OFFSET ?)""",
                (_LIMIT,),
            )

    def recent(self, limit: int = _LIMIT) -> list[Record]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT body FROM benchmarks ORDER BY started_at_ms DESC, rowid DESC LIMIT ?",
                (max(0, min(_LIMIT, limit)),),
            )
            return [_record(json.loads(row[0])) for row in rows]

    def get(self, job_id: str) -> Record | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT body FROM benchmarks WHERE id=?", (job_id,)).fetchone()
            return _record(json.loads(row[0])) if row else None


def csv_cell(value: object) -> object:
    # Spreadsheet programs can interpret a text cell as a formula even when CSV-quoted.
    if isinstance(value, str) and (
        value.startswith(("\t", "\r"))
        or value.lstrip().startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠"))
    ):
        return "'" + value
    return value


_cell = csv_cell


def _markdown(value: object) -> str:
    if value is None:
        return "—"
    return re.sub(r"([|`*_\[\]])", r"\\\1", html.escape(str(value), quote=False))


def export(job: Record, fmt: str) -> str:
    record = _record(job)
    if fmt == "json":
        return json.dumps(record, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    metrics = record.pop("metrics")
    record.update((f"metrics.{k}", metrics[k]) for k in sorted(metrics))
    if fmt == "csv":
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(record)
        writer.writerow(_cell(v) for v in record.values())
        return output.getvalue()
    if fmt == "md":
        heading = "# Q4Engine benchmark\n\n| Field | Value |\n| --- | --- |\n"
        return heading + "".join(f"| {k} | {_markdown(v)} |\n" for k, v in record.items())
    raise ValueError("Unknown benchmark export format")
