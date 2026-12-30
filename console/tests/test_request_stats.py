"""Time-window drill-down and statistics for completed inference requests."""

import json
import sqlite3

import pytest
from test_app import application
from test_app import settings as settings

from q4engine_console import request_stats as stats_mod
from q4engine_console.history import DAY, History, Retention
from q4engine_console.metrics import now_ms
from q4engine_console.traces import clean_page


@pytest.fixture
def db(tmp_path, monkeypatch):
    # Gap timestamps record when Console notices the gap, independent of request times.
    monkeypatch.setattr("q4engine_console.history.now_ms", lambda: 500)
    return History(tmp_path / "history.db", Retention())


def request(start, end, phase="completed", **metrics):
    return {
        "started_at_ms": start,
        "ended_at_ms": end,
        "elapsed_ms": end - start,
        "phase": phase,
        **metrics,
    }


def page(*rows, run="A", model="qwen", first=1):
    return clean_page(
        {
            "run_id": run,
            "model_id": model,
            "oldest_seq": first,
            "latest_seq": first + len(rows) - 1,
            "next_seq": first + len(rows) - 1,
            "active": [],
            "completed": [{**row, "request_id": i, "seq": i} for i, row in enumerate(rows, first)],
        }
    )


async def test_stats_and_request_links_use_matching_authenticated_windows(settings):
    settings.binary = None
    endpoint = "/api/requests/stats"
    ts = now_ms()
    window = {"model_id": "qwen", "run_id": "A", "start_ms": ts - 100, "end_ms": ts}
    async with application(settings, login=False) as (client, collector):
        assert (await client.get(endpoint, params=window)).status_code == 401
        (await client.post("/api/login", json={"password": "console-test"})).raise_for_status()
        collector.history.ingest(
            page(
                request(ts - 800, ts - 50, ttft_ms=350, tpot_ms=8, prefill_ms=10),
                request(ts - 500, ts + 100, tpot_ms=4, prefill_wait_ms=5, queue_wait_ms=12),
            )
        )
        collector.history.ingest(page(request(ts - 20, ts), run="B"))
        stats = (await client.get(endpoint, params=window)).raise_for_status().json()
        assert stats["current"]["total"] == 1
        assert stats["current"]["ttft_ms"]["p95"] == 350
        assert stats["previous"]["total"] == 0
        for mode, count in (("start", 0), ("end", 1), ("overlap", 2)):
            response = await client.get("/api/requests", params={**window, "time_mode": mode})
            assert response.raise_for_status().json()["total"] == count
        for field, slowest in (
            ("tpot_ms", 1),
            ("prefill_ms", 1),
            ("prefill_wait_ms", 2),
            ("queue_wait_ms", 2),
        ):
            params = {**window, "time_mode": "overlap", "sort": field}
            response = await client.get("/api/requests", params=params)
            assert response.raise_for_status().json()["items"][0]["request_id"] == slowest
        for url in (endpoint, "/api/requests"):
            invalid = await client.get(url, params={"start_ms": ts + 1, "end_ms": ts})
            assert invalid.status_code == 422
        assert (await client.get("/api/requests?time_mode=invalid")).status_code == 422


def test_time_modes_include_boundaries_and_crossing_requests(db):
    db.ingest(
        page(
            request(40, 99),
            request(50, 100),
            request(120, 199),
            request(60, 230),
            request(199, 250),
            request(200, 270),
        )
    )

    def ids(**options):
        result = db.requests(start_ms=100, end_ms=199, **options)
        return [row["request_id"] for row in result["items"]]

    assert ids() == ids(time_mode="start") == [5, 3]
    assert ids(time_mode="end") == [3, 2]
    assert ids(time_mode="overlap") == [5, 3, 4, 2]
    assert ids(time_mode="overlap", min_ms=60, limit=1, offset=1) == [4]
    with pytest.raises(ValueError):
        ids(time_mode="invalid")


def test_interrupted_request_only_overlaps_through_last_observation(db):
    final = page(request(60, 150, ttft_ms=20))
    db.mark_unknown([{**final["completed"][0], "ended_at_ms": None, "elapsed_ms": 40.75}])
    assert db.requests(start_ms=100, time_mode="overlap")["total"] == 1
    assert db.requests(start_ms=101, time_mode="overlap")["total"] == 0
    assert db.requests(time_mode="end")["total"] == 0
    stats = db.request_stats(100, 199)
    assert stats["current"]["total"] == 0
    assert stats["current"]["unknown"] == 1
    assert stats["previous"]["unknown"] == 0
    # A fractional duration still places the last observation in exactly one millisecond.
    adjacent = db.request_stats(101, 200)
    assert adjacent["current"]["unknown"] == 0
    assert adjacent["previous"]["unknown"] == 1

    db.ingest(final)
    db.ingest(final)
    assert db.requests(start_ms=150, end_ms=150, time_mode="end")["total"] == 1
    reconciled = db.request_stats(100, 199)["current"]
    assert (reconciled["total"], reconciled["unknown"]) == (1, 0)


def test_interpolated_percentiles_use_all_successes_and_skip_missing_values(db):
    db.ingest(
        page(
            *(
                request(
                    10, 400, ttft_ms=i, tpot_ms=i / 2, decode_tok_s=2000 / i, completion_tokens=3
                )
                for i in range(100, 0, -1)
            ),
            request(20, 410, ttft_ms=150, completion_tokens=1),
            request(30, 430, phase="cancelled", ttft_ms=300),
            request(60, 440, phase="rejected"),
            request(80, 460, phase="timeout"),
            request(120, 480, phase="failed"),
        )
    )
    stats = db.request_stats(400, 499)["current"]
    assert stats["total"] == 105
    assert stats["completed"] == 101
    for phase in ("cancelled", "rejected", "timeout", "failed"):
        assert stats[phase] == 1
    assert stats["ttft_ms"]["count"] == 101
    assert stats["ttft_ms"]["p95"] == 96
    assert stats["tpot_ms"] == pytest.approx(
        {"count": 100, "avg": 25.25, "p50": 25.25, "p95": 47.525, "p99": 49.505}
    )
    assert stats["decode_tok_s"]["count"] == 100
    assert stats["decode_tok_s"]["avg"] == pytest.approx(sum(2000 / i for i in range(1, 101)) / 100)
    assert stats["queue_count"] == 0
    assert stats["queue_ratio"] is None
    assert stats["prefill_ms"] == {"count": 0, "avg": None, "p50": None, "p95": None, "p99": None}


def test_queue_share_weights_by_elapsed_time_and_requires_both_waits(db):
    db.ingest(
        page(
            request(100, 400, queue_wait_ms=0, prefill_wait_ms=15, prefill_ms=10),
            request(350, 450, queue_wait_ms=60, prefill_wait_ms=20, prefill_ms=5),
            request(400, 460, queue_wait_ms=50),
            request(470, 470, queue_wait_ms=0, prefill_wait_ms=0),
            request(400, 490, "failed", queue_wait_ms=80, prefill_wait_ms=0),
        )
    )
    stats = db.request_stats(400, 499)["current"]
    assert stats["queue_count"] == 2
    assert stats["queue_ratio"] == pytest.approx(95 / 400)
    assert stats["queue_wait_ms"]["count"] == 4
    assert stats["prefill_wait_ms"]["count"] == 3
    assert stats["prefill_ms"]["avg"] == 7.5


def test_adjacent_windows_and_lost_counts_follow_model_and_run_filters(db):
    rows = page(
        request(150, 299),
        request(200, 300),
        request(250, 399),
        request(350, 400),
        request(360, 499),
        request(380, 500),
        first=3,
    )
    db.ingest(rows)
    db.ingest(rows)
    db.ingest(page(request(450, 470), run="B", first=5))
    db.ingest(page(request(460, 480), run="C", model="muse", first=9))
    result = db.request_stats(400, 499, run_id="A")
    previous = result["previous"]
    assert (previous["start_ms"], previous["end_ms"]) == (300, 399)
    assert previous["total"] == result["current"]["total"] == 2
    assert result["current"]["lost"] == previous["lost"] == 0
    assert db.request_stats(400, 499)["current"]["total"] == 4
    qwen = db.request_stats(400, 500, model_id="qwen")["current"]
    assert (qwen["total"], qwen["lost"]) == (4, 6)
    assert db.request_stats(400, 500, run_id="B")["current"]["lost"] == 4
    other = db.request_stats(400, 500, model_id="muse", run_id="B")["current"]
    assert other["total"] == other["lost"] == 0


@pytest.mark.parametrize("start,end", [(-1, 10), (11, 10), (0, 2**63)])
def test_invalid_stats_range_rejected_before_sqlite(db, start, end):
    with pytest.raises(ValueError):
        db.request_stats(start, end)


def test_retention_keeps_recently_finished_long_requests(tmp_path, monkeypatch):
    ts = 2 * DAY
    monkeypatch.setattr("q4engine_console.history.now_ms", lambda: ts)
    db = History(tmp_path / "history.db", Retention(request_days=1))
    db.ingest(page(request(ts - DAY, ts - DAY + 100), request(ts - DAY, ts)))
    at_cutoff = db.request_stats(ts - DAY, ts - DAY + 200)
    assert at_cutoff["current"]["retention_limited"] is False
    assert at_cutoff["previous"]["retention_limited"] is True
    db.expire(ts + 120_000)
    assert [row["request_id"] for row in db.requests()["items"]] == [2]
    assert db.request_stats(ts - 10, ts)["current"]["total"] == 1


def test_existing_history_preserves_recorded_end_time_on_reopen(tmp_path):
    path = tmp_path / "history.db"
    ts = now_ms()
    row = page(
        request(
            ts - 200,
            ts,
            elapsed_ms=198.5,
            ttft_ms=20,
            tpot_ms=5,
            queue_wait_ms=2,
            prefill_wait_ms=7,
        )
    )["completed"][0]
    # The original schema stored the precise completion timestamp only inside the JSON body.
    with sqlite3.connect(path) as old:
        old.executescript("""
            CREATE TABLE runs(
                run_id TEXT PRIMARY KEY, model_id TEXT NOT NULL, started_at_ms INTEGER NOT NULL,
                last_seen_ms INTEGER NOT NULL, cursor INTEGER NOT NULL DEFAULT 0, architecture TEXT
            );
            CREATE TABLE requests(
                run_id TEXT NOT NULL, request_id INTEGER NOT NULL, started_at_ms INTEGER NOT NULL,
                phase TEXT NOT NULL, elapsed_ms REAL, ttft_ms REAL, decode_tok_s REAL,
                body TEXT NOT NULL, PRIMARY KEY(run_id,request_id)
            ) WITHOUT ROWID;
        """)
        old.execute("INSERT INTO runs VALUES ('A','qwen',?,?,1,NULL)", (ts - 200, ts))
        old.execute(
            "INSERT INTO requests VALUES ('A',1,?,'completed',198.5,20,NULL,?)",
            (ts - 200, json.dumps(row)),
        )
    old.close()
    for _ in range(2):
        reopened = History(path, Retention())
        assert reopened.cursor("A") == 1
        assert reopened.requests(time_mode="end", start_ms=ts, end_ms=ts)["items"] == [row]
        stats = reopened.request_stats(ts, ts + 1)["current"]
        assert stats["ttft_ms"]["p95"] == 20
        assert stats["tpot_ms"]["p99"] == 5
        assert stats["queue_ratio"] == pytest.approx(9 / 198.5)


def test_request_stats_cache_hit_invalidation_ttl_and_bound(db, monkeypatch):
    stats_mod.clear_stats_cache()
    db.ingest(page(request(100, 400, ttft_ms=10), request(120, 450, ttft_ms=30)))

    calls = 0
    original = stats_mod._distribution

    def counted(values):
        nonlocal calls
        calls += 1
        return original(values)

    monkeypatch.setattr(stats_mod, "_distribution", counted)
    now = 1000.0
    monkeypatch.setattr(stats_mod.time, "monotonic", lambda: now)

    first = db.request_stats(400, 499)
    assert first["current"]["total"] == 2
    first_calls = calls
    assert first_calls > 0

    # Same window within TTL reuses cache without re-sorting distributions.
    second = db.request_stats(400, 499)
    assert second == first
    assert calls == first_calls

    # New request changes the DB watermark and invalidates the cache immediately.
    db.ingest(page(request(130, 460, ttft_ms=50), first=3))
    third = db.request_stats(400, 499)
    assert third["current"]["total"] == 3
    assert calls > first_calls
    after_third = calls

    # Advancing monotonic time beyond TTL forces recomputation.
    now += stats_mod._CACHE_TTL_SECONDS + 1.0
    fourth = db.request_stats(400, 499)
    assert fourth == third
    assert calls > after_third

    # Querying more than _CACHE_MAX distinct windows keeps the cache bounded.
    for offset in range(stats_mod._CACHE_MAX + 12):
        db.request_stats(400 + offset, 499 + offset)
    assert len(stats_mod._CACHE) <= stats_mod._CACHE_MAX
