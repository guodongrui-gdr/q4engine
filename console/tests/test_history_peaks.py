"""SQLite peaks and energy estimates survive both levels of aggregation."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from q4engine_console.history import HOUR, MINUTE, History, Retention
from q4engine_console.metrics import now_ms


@pytest.fixture
def start():
    # Two-minute boundaries also align the four-second raw history buckets.
    return now_ms() // (2 * MINUTE) * (2 * MINUTE) - 4 * HOUR


def point(ts, pages, gpu=None, run="A"):
    return {
        "ts": ts,
        "run_id": run,
        "model_id": "test",
        "dry_run": False,
        "gpu": gpu,
        "metrics": {
            "q4engine_kv_pages_used": pages,
            "q4engine_scheduler_waiting_requests": 100 - pages,
        },
    }


def test_single_observation_keeps_zero_gauges_and_omits_unknown_rates(tmp_path, start):
    db = History(tmp_path / "history.db", Retention())
    sample = point(start, 17, {"power_w": None, "utilization": 0})
    gauges = {
        "scheduler_active_requests": 2,
        "admission_waiting_requests": 0,
        "kv_pages_reclaimable_idle": 4,
        "resident_states_used": 8,
    }
    sample["metrics"].update({"q4engine_" + key: value for key, value in gauges.items()})
    db.sample(sample, {})
    (row,) = db.history(start, start + MINUTE)["points"]
    for key, value in {**gauges, "utilization": 0}.items():
        assert row["peaks"][key] == value
        assert row["peak_ts"][key] == start
    assert not {"power_w", "decode_tps", "prefill_tps"}.intersection(row["peaks"])
    assert "utilization_seconds" not in row["totals"]


@pytest.mark.parametrize("span", [HOUR, 3 * HOUR], ids=["raw", "minute"])
def test_aggregate_preserves_independent_peaks_and_weighted_rates(tmp_path, start, span):
    db = History(tmp_path / "history.db", Retention())
    first, second = start + 500, start + 3500
    # A late sample can update the peak without replacing the latest reading.
    db.sample(
        point(second, 20, {"power_w": 100, "used_bytes": 200, "utilization": 95}),
        {"seconds": 3, "backend_decode_tokens_total": 30, "backend_prefill_tokens_total": 300},
    )
    db.sample(
        point(first, 80, {"power_w": 200, "used_bytes": 400, "utilization": 40}),
        {"seconds": 1, "backend_decode_tokens_total": 60, "backend_prefill_tokens_total": 10},
    )
    db.sample(point(first, 99, {"power_w": 700}), {"seconds": 3})
    db.sample(point(second + 1, 99, run="B"), {})
    (row,) = History(db.path, Retention()).history(start, start + span, run_id="A")["points"]
    assert row["ts"] == second
    assert row["metrics"]["q4engine_kv_pages_used"] == 20
    assert row["gpu"]["power_w"] == 100
    expected = {
        "kv_pages_used": (80, first),
        "scheduler_waiting_requests": (80, second),
        "used_bytes": (400, first),
        "utilization": (95, second),
        "power_w": (200, first),
        "decode_tps": (60, first),
        "prefill_tps": (100, second),
    }
    for key, pair in expected.items():
        assert (row["peaks"][key], row["peak_ts"][key]) == pair
    assert row["rates"]["decode_tps"] == 22.5
    totals = row["totals"]
    assert totals["seconds"] == totals["power_seconds"] == 4
    assert totals["joules"] == totals["decode_joules"] == 500
    assert totals["utilization_sum"] / totals["utilization_seconds"] == 81.25
    assert totals["powered_tokens"] == totals["backend_decode_tokens_total"] == 90
    assert not row.get("partial")


def test_two_minutes_skip_unmeasured_power_intervals(tmp_path, start):
    db = History(tmp_path / "history.db", Retention())
    db.sample(point(start, 30, {"power_w": 150}), {})
    for i, power in enumerate([120, None, 0, 80]):
        db.sample(
            point(start + (i + 1) * 20_000, 90 - i, {"power_w": power}),
            {"seconds": 20, "backend_decode_tokens_total": 10},
        )
    db.sample(point(start + 100_000, 10, {"power_w": 100}), {"seconds": 20})
    (row,) = db.history(start, start + 30 * HOUR)["points"]
    assert row["peak_ts"]["kv_pages_used"] == start + 20_000
    assert row["peaks"]["power_w"] == 150
    totals = row["totals"]
    assert totals["seconds"] == 100
    assert totals["backend_decode_tokens_total"] == 40
    assert totals["power_seconds"] == 60
    assert totals["powered_tokens"] == 20
    assert totals["joules"] == 6000
    assert totals["decode_joules"] == 4000
    assert "utilization_seconds" not in totals


@pytest.mark.parametrize("mode", [True, None])
def test_simulation_and_unknown_mode_exclude_board_efficiency(tmp_path, start, mode):
    db = History(tmp_path / "history.db", Retention())
    sample = {**point(start, 15, {"power_w": 120}), "dry_run": mode}
    db.sample(sample, {"seconds": 2, "backend_decode_tokens_total": 140})
    for span in (MINUTE, 3 * HOUR):
        (row,) = db.history(start, start + span)["points"]
        assert row["totals"]["joules"] == 240
        assert "powered_tokens" not in row["totals"]
        assert "decode_joules" not in row["totals"]


def test_partial_minute_uses_only_selected_raw_samples(tmp_path, start):
    db = History(tmp_path / "history.db", Retention())
    db.sample(point(start, 90, {"power_w": 100}), {"seconds": 1})
    db.sample(point(start + 30_000, 0), {"seconds": 2, "backend_decode_tokens_total": 0})
    (row,) = db.history(start + 10_000, start + 3 * HOUR)["points"]
    assert row["peaks"]["kv_pages_used"] == row["peaks"]["decode_tps"] == 0
    assert row["peak_ts"]["kv_pages_used"] == start + 30_000
    assert "power_w" not in row["peaks"]
    assert row["totals"]["seconds"] == 2
    assert row["totals"].get("joules", 0) == 0
    assert not row.get("partial")


def test_clipped_summary_after_raw_expiry_cannot_show_an_earlier_peak(tmp_path, start):
    db = History(tmp_path / "history.db", Retention(raw_hours=1))
    db.sample(point(start, 90, {"power_w": 200}), {"seconds": 1})
    db.sample(point(start + 30_000, 5), {"seconds": 1})
    db.expire(now_ms() + MINUTE)
    (row,) = db.history(start + 10_000, start + 3 * HOUR)["points"]
    assert row["partial"]
    assert row["peak_ts"]["kv_pages_used"] == start + 30_000
    assert row["peaks"]["kv_pages_used"] == 5
    assert "power_w" not in row["peaks"]
    assert row["totals"] == {}


def test_clipped_end_after_raw_expiry_keeps_only_in_range_peaks(tmp_path, start):
    db = History(tmp_path / "history.db", Retention(raw_hours=1))
    db.sample(point(start + 5000, 90, {"power_w": 100}), {"seconds": 1})
    db.sample(point(start + 30_000, 5, {"power_w": 200}), {"seconds": 1})
    db.expire(now_ms() + MINUTE)
    (row,) = db.history(start, start + 10_000)["points"]
    assert row["partial"] and row["ts"] == start + 5000
    assert row["peaks"] == {"kv_pages_used": 90}
    assert row["totals"] == row["metrics"] == {} and row["gpu"] is None
    assert not db.history(start + 6000, start + 10_000)["points"]


def test_legacy_summary_marks_partial_and_never_invents_energy(tmp_path, start):
    path = tmp_path / "history.db"
    with closing(sqlite3.connect(path)) as sql, sql:
        sql.executescript("""
            CREATE TABLE samples(
                bucket INTEGER, run_id TEXT, summary INTEGER, ts INTEGER,
                metrics TEXT, gpu TEXT, delta TEXT, PRIMARY KEY(summary,bucket,run_id)
            ) WITHOUT ROWID;
            CREATE TABLE runs(
                run_id TEXT PRIMARY KEY, model_id TEXT, started_at_ms INTEGER,
                last_seen_ms INTEGER, cursor INTEGER DEFAULT 0, architecture TEXT
            );
        """)
        sql.execute("INSERT INTO runs VALUES('A','test',?,?,0,NULL)", (start, start + 1000))
        sql.execute(
            """INSERT INTO samples VALUES(?,'A',1,?,
            '{"q4engine_kv_pages_used":80}', '{"power_w":300}',
            '{"seconds":20,"backend_decode_tokens_total":400}')""",
            (start, start + 1000),
        )
    db = History(path, Retention())
    (row,) = db.history(start, start + 3 * HOUR)["points"]
    assert row["partial"]
    assert row["peaks"]["kv_pages_used"] == 80
    assert row["rates"]["decode_tps"] == 20
    assert row["totals"].get("joules", 0) == 0
    db.sample(
        point(start + 2000, 20, {"power_w": 100}),
        {"seconds": 1, "backend_decode_tokens_total": 20},
    )
    (updated,) = db.history(start, start + 3 * HOUR)["points"]
    assert updated["partial"]
    assert updated["peaks"]["kv_pages_used"] == 80
    assert updated["totals"]["joules"] == 100
    assert updated["totals"]["powered_tokens"] == 20
    assert updated["totals"]["backend_decode_tokens_total"] == 420


@pytest.mark.parametrize("span", [HOUR, 3 * HOUR], ids=["raw", "minute"])
def test_gpu_temperature_and_clock_peaks_preserved(tmp_path, start, span):
    db = History(tmp_path / "history.db", Retention())
    first, second = start + 500, start + 3500
    db.sample(
        point(first, 10, {"temperature_c": 78, "clock_mhz": 2100, "power_w": 180}),
        {"seconds": 1},
    )
    db.sample(
        point(second, 20, {"temperature_c": 65, "clock_mhz": 2550, "power_w": 120}),
        {"seconds": 1},
    )
    (row,) = History(db.path, Retention()).history(start, start + span, run_id="A")["points"]
    assert row["peaks"]["temperature_c"] == 78
    assert row["peak_ts"]["temperature_c"] == first
    assert row["peaks"]["clock_mhz"] == 2550
    assert row["peak_ts"]["clock_mhz"] == second
