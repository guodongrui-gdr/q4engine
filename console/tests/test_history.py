"""SQLite replay, telemetry accuracy and content isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from q4engine_console.history import DAY, HOUR, MINUTE, History, Retention
from q4engine_console.metrics import (
    COUNTERS,
    GAUGES,
    HISTORY_METRICS,
    increments,
    now_ms,
    rates,
    read_metrics,
)
from q4engine_console.traces import clean_page


def page(start=1, count=3, run="A", model="test", ts=None):
    ts = ts if ts is not None else now_ms()
    return clean_page(
        {
            "run_id": run,
            "model_id": model,
            "oldest_seq": start,
            "latest_seq": start + count - 1,
            "next_seq": start + count - 1,
            "active": [],
            "completed": [
                {
                    "request_id": i,
                    "started_at_ms": ts,
                    "ended_at_ms": ts + 10,
                    "elapsed_ms": i * 10,
                    "seq": i,
                    "phase": "completed",
                    "ttft_ms": i,
                    "http_status": 200,
                    "stream": False,
                    "prompt_tokens": 34,
                    "completion_tokens": 8,
                    "output_ids": [123],
                    "finish_reason": "PRIVATE_CHAT_TEXT",
                    "prompt": "PRIVATE_CHAT_TEXT",
                    "tokenize_ms": "PRIVATE_CHAT_TEXT",
                    "output": "PRIVATE_CHAT_TEXT",
                }
                for i in range(start, start + count)
            ],
        }
    )


def sample(ts, run="A"):
    return {
        "ts": ts,
        "run_id": run,
        "model_id": "test",
        "gpu": None,
        "metrics": {"q4engine_kv_pages_total": 100, "q4engine_uptime_seconds": 120},
    }


def test_short_requests_dedup_gaps_and_retention(tmp_path):
    file = tmp_path / "history.db"
    db = History(file, Retention())
    initial = page()
    assert db.ingest(initial) == 0
    assert db.ingest(initial) == 0
    assert db.cursor("A") == 3
    assert db.ingest(page(6)) == 2
    assert db.ingest(page(6)) == 0
    assert db.runs()["gaps"][0]["lost"] == 2
    assert db.ingest(page(1, 1, "B", "second")) == 0
    assert db.requests()["total"] == 7
    assert db.requests(request_id=1)["total"] == 2
    assert db.requests(model_id="second")["total"] == 1
    assert db.requests(run_id="A", sort="ttft_ms", limit=1, offset=1)["items"][0]["request_id"] == 7
    assert db.requests(min_ms=35, phase="completed")["total"] == 3
    assert db.requests(end_ms=1)["total"] == 0
    assert db.requests(phase="rejected")["total"] == 0
    with pytest.raises(ValueError):
        db.requests(sort="phase,run_id")
    assert b"PRIVATE_CHAT_TEXT" not in file.read_bytes()
    assert "output_ids" not in db.requests()["items"][0]
    db = History(file, Retention())
    assert db.cursor("A") == 8
    assert db.requests()["total"] == 7
    db.sample(sample(now_ms() + DAY * 8, run="C"), {})
    assert db.requests()["total"] == 0


def test_interrupted_requests_reconcile(tmp_path):
    db = History(tmp_path / "history.db", Retention())
    p = page()
    db.mark_unknown(p["completed"])
    assert db.requests(phase="unknown")["total"] == 3
    db.ingest(p)
    db.mark_unknown(p["completed"])
    assert db.requests(phase="completed")["total"] == 3
    assert db.requests(phase="unknown")["total"] == 0


def test_wal_lifetime_and_model_identity(tmp_path):
    file = tmp_path / "history.db"
    wal = tmp_path / "history.db-wal"
    db = History(file, Retention())
    ts = now_ms()
    with db.keep_open():
        db.ingest(page(ts=ts))
        db.sample({**sample(ts), "architecture": "Hy4.1"}, {})
        db.sample(sample(ts + 1, "B"), {})
        db.ingest(page(start=4, ts=ts + 2))
        assert wal.stat().st_size > 0
        assert db.cursor("A") == 6
    assert not wal.exists()
    reopened = History(file, Retention())
    points = reopened.history(ts, ts + 100)["points"]
    assert [p["architecture"] for p in points] == ["Hy4.1", None]
    assert reopened.runs()["runs"][0]["architecture"] == "Hy4.1"
    assert reopened.cursor("A") == 6


def test_transaction_and_cursor_rollback(tmp_path):
    db = History(tmp_path / "history.db", Retention())
    bad = page()
    bad["completed"][-1].pop("request_id")
    with pytest.raises(KeyError):
        db.ingest(bad)
    assert db.cursor("A") == db.requests()["total"] == 0


def test_weighted_aggregates_and_restart(tmp_path):
    db = History(tmp_path / "history.db", Retention())
    ts = now_ms() // 60_000 * 60_000 - 60_000
    db.sample(
        sample(ts),
        {
            "seconds": 2,
            "ttft_seconds_sum": 0.4,
            "ttft_seconds_count": 2,
            "backend_decode_tokens_total": 4,
        },
    )
    db.sample(
        sample(ts + 2000),
        {
            "seconds": 3,
            "ttft_seconds_sum": 0.9,
            "ttft_seconds_count": 1,
            "backend_decode_tokens_total": 11,
        },
    )
    db.sample(sample(ts + 3000, "B"), {})
    raw = db.history(ts, ts + 4000, run_id="A")
    assert [r["rates"]["ttft_ms"] for r in raw["points"]] == [200, 900]
    assert raw["points"][0]["metrics"]["q4engine_kv_pages_total"] == 100
    rolled = db.history(ts - DAY, ts + DAY)
    assert len(rolled["points"]) == 2
    assert rolled["points"][0]["rates"]["ttft_ms"] == pytest.approx(1300 / 3)
    assert rolled["points"][0]["rates"]["decode_tps"] == 3
    assert rolled["points"][1]["rates"]["decode_tps"] is None
    db.sample(sample(ts + DAY * 2, "C"), {})
    assert len(db.history(ts, ts + DAY, run_id="A")["points"]) == 1
    db.sample(sample(ts + DAY * 31, "D"), {})
    assert db.history(ts, ts + DAY)["points"] == []


def test_counter_reset_and_nonfinite_samples():
    base = read_metrics(
        "q4engine_backend_decode_tokens_total 100\nq4engine_uptime_seconds 100\n"
        'q4engine_x{tag="test"} 3\nq4engine_y NaN\nother 123\n'
    )
    assert len(base) == 2
    current = {**base, "q4engine_backend_decode_tokens_total": 150}
    assert rates(increments(base, current, 5))["decode_tps"] == 10
    assert rates(increments(current, base, 5))["decode_tps"] is None
    assert rates(increments(base, current, 0))["ttft_ms"] is None
    current["q4engine_uptime_seconds"] = 2
    assert not increments(base, current, 5)
    assert rates({"ttft_seconds_count": 0, "ttft_seconds_sum": 0})["ttft_ms"] is None
    assert rates({"mtp_accepted_tokens_total": 7})["mtp_accept_rate"] is None
    assert rates({"mtp_rejected_tokens_total": 7})["mtp_accept_rate"] is None
    assert (
        rates({"mtp_accepted_tokens_total": 20, "mtp_rejected_tokens_total": 80})["mtp_accept_rate"]
        == 0.2
    )


def test_partial_minutes_use_available_raw_samples(tmp_path):
    db = History(tmp_path / "history.db", Retention())
    base = now_ms() // MINUTE * MINUTE - 4 * HOUR
    for offset, rate in ((5, 1000), (10, 500), (40, 5)):
        db.sample(sample(base + offset * 1000), {"seconds": 1, "backend_decode_tokens_total": rate})
    edge = base + 20000
    left = db.history(edge - 3 * HOUR, edge)["points"]
    right = db.history(edge, edge + 3 * HOUR)["points"]
    assert [p["rates"]["decode_tps"] for p in left] == [750]
    assert [p["rates"]["decode_tps"] for p in right] == [5]


def test_raw_history_can_outlive_minute_summaries(tmp_path):
    db = History(tmp_path / "history.db", Retention(raw_hours=72, summary_days=1))
    ts = now_ms()
    db.sample(sample(ts - 2 * DAY), {})
    db.sample(sample(ts + 61000), {})
    points = db.history(ts - 3 * DAY, ts + HOUR)["points"]
    assert [p["ts"] for p in points] == [ts - 2 * DAY, ts + 61000]


def test_reduce_budget_preserves_newest_trends_and_reclaims_space(tmp_path):
    file = tmp_path / "history.db"
    db = History(file, Retention(max_mb=64))
    ts = now_ms() // MINUTE * MINUTE - 10 * MINUTE
    db.sample(sample(ts), {})
    for i in range(8):
        db.ingest(page(i * 4096 + 1, 4096, ts=ts + i * 1000 + 1))
    db.sample(sample(ts + 9000), {})
    assert file.stat().st_size > 16 * 1024**2
    db = History(file, Retention(max_mb=16))
    assert file.stat().st_size <= 16 * 1024**2
    assert db.cursor("A") == 32768 and db.requests(request_id=32768)["total"] == 1
    for span in (MINUTE, DAY):
        assert db.history(ts, ts + span)["points"][-1]["ts"] == ts + 9000


def test_reject_raw_content_in_trace_id():
    data = page()
    data["completed"][0]["request_id"] = "caller-controlled"
    with pytest.raises(ValueError):
        clean_page(data)


def test_trace_cursor_does_not_skip_corrupt_rows():
    data = page()
    data["completed"].pop(1)
    with pytest.raises(ValueError, match="sequence"):
        clean_page(data)
    data = page()
    data["completed"] = data["completed"][1:]
    assert clean_page(data, after=1)["next_seq"] == 3
    data["next_seq"] = 4
    with pytest.raises(ValueError, match="cursor"):
        clean_page(data, after=1)


def test_budget(tmp_path: Path):
    db = History(tmp_path / "history.db", Retention(max_mb=16))
    for i in range(50):
        db.ingest(page(i * 512 + 1, 512))
    assert db.cursor("A") == 25600
    assert 0 < db.requests()["total"] < 25600
    assert db.requests(request_id=25600)["total"] == 1
    assert db.path.stat().st_size <= 16 * 1024**2


def test_replayed_shutdown_stays_within_small_budget(tmp_path):
    db = History(tmp_path / "history.db", Retention(max_mb=16))
    for i in range(7):
        db.ingest(page(1, 4096, run=f"{i:032x}"))
        assert db.cursor(f"{i:032x}") == 4096
    assert db.path.stat().st_size <= 16 * 1024**2
    assert db.requests(run_id=f"{6:032x}")["total"] == 4096


@pytest.mark.parametrize("suffix", ["", "-journal", "-wal", "-shm"])
def test_sqlite_refuses_linked_files(tmp_path, suffix):
    file = tmp_path / "weights"
    file.touch()
    (tmp_path / ("history.db" + suffix)).symlink_to(file)
    with pytest.raises(OSError):
        History(tmp_path / "history.db", Retention())
    assert file.read_bytes() == b""


def test_late_page_and_same_minute_switch(tmp_path):
    db = History(tmp_path / "history.db", Retention())
    ts = now_ms() // 60_000 * 60_000 - 2 * DAY
    db.ingest(page(1, 1, "prior", "qwen", ts))
    old = db.runs()["runs"][0]
    assert old["started_at_ms"] == ts and old["last_seen_ms"] == ts + 10
    db.sample(sample(ts + 5000, "z"), {})
    db.sample(sample(ts + 12000, "a"), {})
    result = db.history(ts, ts + DAY)
    assert [row["ts"] for row in result["points"]] == [ts + 5000, ts + 12000]
    assert result["earliest_ms"] == ts + 5000 and result["latest_ms"] == ts + 12000


def test_requests_phase_issues_filter(tmp_path):
    db = History(tmp_path / "history.db", Retention())
    ts = now_ms()
    phases = ("completed", "cancelled", "rejected", "timeout", "failed")
    rows = clean_page(
        {
            "run_id": "A",
            "model_id": "test",
            "oldest_seq": 1,
            "latest_seq": len(phases),
            "next_seq": len(phases),
            "active": [],
            "completed": [
                {
                    "request_id": idx,
                    "started_at_ms": ts + idx,
                    "ended_at_ms": ts + idx + 5,
                    "elapsed_ms": 5,
                    "seq": idx,
                    "phase": phase,
                }
                for idx, phase in enumerate(phases, 1)
            ],
        }
    )
    db.ingest(rows)
    db.mark_unknown(
        [{"run_id": "A", "model_id": "test", "request_id": 99, "started_at_ms": ts + 100, "elapsed_ms": 1, "ttft_ms": None, "decode_tok_s": None}]
    )
    issues = db.requests(phase="issues")
    assert issues["total"] == 4
    assert {row["phase"] for row in issues["items"]} == {"cancelled", "rejected", "timeout", "failed"}
    assert db.requests(phase="completed")["total"] == 1
    assert db.requests(phase="unknown")["total"] == 1


def test_connection_gauges_and_cancelled_rate():
    assert "connections_active" in GAUGES
    assert "connections_max" in GAUGES
    assert "requests_cancelled_total" in COUNTERS
    assert "q4engine_connections_active" in HISTORY_METRICS
    assert "q4engine_connections_max" in HISTORY_METRICS
    assert "q4engine_requests_cancelled_total" in HISTORY_METRICS
    prev = {
        "q4engine_uptime_seconds": 10.0,
        "q4engine_requests_cancelled_total": 2.0,
    }
    curr = {
        "q4engine_uptime_seconds": 15.0,
        "q4engine_requests_cancelled_total": 5.0,
    }
    delta = increments(prev, curr, 5.0)
    assert rates(delta)["cancelled"] == 3.0
    assert rates({})["cancelled"] is None
