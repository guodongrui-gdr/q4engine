"""Storage and privacy boundaries for Console event history."""

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from q4engine_console import events
from q4engine_console.events import Operations, event


def test_record_excludes_free_text_and_cannot_restore_partial_changes(tmp_path):
    hidden = "do-not-store"
    row = event(
        {"model_id": "m", "run_id": "r", "error": hidden, "revision": 8},
        100,
        "config",
        "online",
        "applied",
        revision=9,
        changes={
            "temperature": {"old": 0.6, "new": 1.2, "log": hidden},
            "cors_origin": {"old": "", "new": "https://host/?query=" + hidden},
            "top_k": {"old": 0, "new": hidden},
            "admin_key": {"old": "old", "new": hidden},
            "unknown_numeric": {"old": 1, "new": 2},
        },
    )
    assert row["changes"] == {"temperature": {"old": 0.6, "new": 1.2}}
    assert not row["restorable"] and hidden not in json.dumps(row)
    log = Operations(tmp_path)
    log.add(row)
    assert hidden.encode() not in log.path.read_bytes()


def test_concurrent_open_migrates_once_and_keeps_recent_events(tmp_path, monkeypatch):
    log = Operations(tmp_path)
    legacy = json.dumps({"ts": 1, "mode": "online", "result": "applied", "changes": {}})
    log.audit.write_text(legacy + "\n")
    rows = [event({"model_id": "model"}, 2, "alert", "offline", "raised") for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(log.add, rows))
    assert log.query(0, 2, "", "", None, 10, 0)["total"] == 5
    monkeypatch.setattr(events, "MAX_EVENTS", 3)
    expected = [event({}, ts, "model", "start", "applied", target="m") for ts in range(3, 6)]
    for item in expected:
        log.add(item)
    assert log.path.stat().st_mode & 0o077 == 0
    reopened = Operations(tmp_path)
    assert reopened.get(rows[0]["id"]) is None
    assert reopened.query(0, 5, "", "", None, 10, 0) == {
        "items": expected[::-1],
        "total": 3,
    }
    assert log.audit.read_text() == legacy + "\n"


@pytest.mark.parametrize(
    "file", ["changes.jsonl", "operations.sqlite3", "operations.sqlite3-journal"]
)
@pytest.mark.parametrize("link", ["symlink", "hardlink", "fifo"])
def test_unsafe_files_ignored_without_modifying_other_data(tmp_path, file, link):
    target = tmp_path / "unrelated"
    target.write_text("untouched")
    path = tmp_path / file
    if link == "symlink":
        path.symlink_to(target)
    elif link == "hardlink":
        path.hardlink_to(target)
    else:
        os.mkfifo(path)
    with pytest.raises(OSError):
        Operations(tmp_path).get("missing")
    assert target.read_text() == "untouched"


def test_wal_mode_and_no_reopen_on_existing_database(tmp_path, monkeypatch):
    log = Operations(tmp_path)
    first = event({"model_id": "m"}, 100, "benchmark", "decode", "applied")
    log.add(first)
    assert not first["restorable"]

    with closing(sqlite3.connect(log.path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"

    real_open = os.open

    def forbid_db_open(path, *args, **kwargs):
        if os.fspath(path) == os.fspath(log.path):
            raise AssertionError("Existing SQLite database must not be reopened via os.open")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", forbid_db_open)
    second = event({"model_id": "m"}, 200, "benchmark", "mtp", "failed")
    log.add(second)
    assert log.get(first["id"]) == first
    result = log.query(0, 300, "m", "", "benchmark", 10, 0)
    assert result["total"] == 2
    assert [row["id"] for row in result["items"]] == [second["id"], first["id"]]


def test_unknown_event_kind_rejected():
    with pytest.raises(ValueError, match="Unsupported operation kind"):
        event({}, 1, "unknown_kind", "online", "applied")
