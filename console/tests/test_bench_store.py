"""Benchmark history and downloads use the same limited set of public fields."""

from __future__ import annotations

import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import pytest

from q4engine_console.bench_store import BenchStore, export


def job(start: int = 1000):
    return {
        "id": uuid4().hex,
        "model_id": "Qwen4-35B-A3B-FP8",
        "architecture": "qwen4_moe",
        "mode": "decode",
        "batch_size": 4,
        "prompt_len": 4096,
        "decode_steps": 128,
        "mtp_depth": None,
        "dflash_block_size": None,
        "draft_id": None,
        "kv_cache_dtype": "nvfp4",
        "started_at_ms": start,
        "ended_at_ms": start + 50,
        "status": "completed",
        "error": None,
        "version": "0.2.0",
        "binary_sha256": "a" * 64,
        "gpu": "测试 GPU",
        "driver": "600.0",
        "metrics": {"decode_tps": 123.75, "ttft_ms": 42, "peak_vram_bytes": 2**36},
    }


def test_replace_and_reopen(tmp_path: Path):
    store = BenchStore(tmp_path)
    item = job()
    assert store.get(item["id"]) is None
    store.save({**item, "status": "running", "ended_at_ms": None, "metrics": {}})
    store.save(item)
    reopened = BenchStore(tmp_path)
    assert reopened.get(item["id"]) == item
    assert reopened.recent() == [item]
    assert not (tmp_path / "benchmarks.sqlite3").stat().st_mode & 0o077


def test_missing_measurements_are_not_exported_as_zero(tmp_path: Path):
    item = {"id": uuid4().hex, "started_at_ms": 1000, "status": "cancelled"}
    store = BenchStore(tmp_path)
    store.save(item)
    saved = store.get(item["id"])
    assert saved == json.loads(export(item, "json"))
    assert saved["gpu"] is None and saved["ended_at_ms"] is None
    assert saved["metrics"] == {}


def test_limit_by_start_time_even_when_completed_out_of_order(tmp_path: Path):
    store = BenchStore(tmp_path)
    items = [job(1000 + n) for n in range(52)]
    for item in reversed(items):
        store.save(item)
    newest = list(reversed(items))
    assert store.recent(2) == newest[:2]
    assert store.recent() == newest[:50]
    assert BenchStore(tmp_path).get(items[1]["id"]) is None


def test_history_readers_can_share_the_store_with_a_writer(tmp_path: Path):
    store = BenchStore(tmp_path)
    items = [job(n) for n in range(12)]

    def write_and_read(item):
        store.save(item)
        return store.get(item["id"])

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(write_and_read, items)) == items
    assert store.recent() == list(reversed(items))


@pytest.mark.parametrize("suffix", ["", "-journal", "-wal", "-shm"])
@pytest.mark.parametrize("hard", [False, True])
def test_linked_database_files_are_untouched(tmp_path: Path, suffix: str, hard: bool):
    original = tmp_path / "original"
    original.write_bytes(b"private")
    link = tmp_path / ("benchmarks.sqlite3" + suffix)
    if hard:
        link.hardlink_to(original)
    else:
        link.symlink_to(original)
    with pytest.raises(OSError):
        BenchStore(tmp_path)
    assert original.read_bytes() == b"private"


def test_recheck_directory_before_writing(tmp_path: Path):
    store = BenchStore(tmp_path)
    tmp_path.chmod(0o755)
    try:
        with pytest.raises(OSError):
            store.save(job())
    finally:
        tmp_path.chmod(0o700)
    assert not store.recent()


def test_only_public_fields_reach_disk_and_downloads(tmp_path: Path):
    store = BenchStore(tmp_path)
    item = job()
    private = {**item, "stdout": "PRIVATE_TEXT", "argv": ["/PRIVATE_TEXT"], "key": "PRIVATE_TEXT"}
    store.save(private)
    assert store.get(item["id"]) == item
    for path in tmp_path.glob("benchmarks.sqlite3*"):
        assert b"PRIVATE_TEXT" not in path.read_bytes()
    for fmt in ("json", "csv", "md"):
        assert "PRIVATE_TEXT" not in export(private, fmt)


def test_download_escapes_text_and_preserves_numbers():
    item = {**job(), "gpu": '=测试|"GPU",<tag>'}
    assert json.loads(export(item, "json")) == item
    (row,) = csv.DictReader(io.StringIO(export(item, "csv")))
    assert row["gpu"] == "'" + item["gpu"]
    assert row["metrics.decode_tps"] == "123.75"
    assert row["metrics.peak_vram_bytes"] == str(2**36)
    markdown = export(item, "md")
    assert "测试" in markdown and "123.75" in markdown
    assert "测试|" not in markdown and "<tag>" not in markdown
    with pytest.raises(ValueError):
        export(item, "html")


def test_speculative_parameters_roundtrip_and_export(tmp_path: Path):
    store = BenchStore(tmp_path)
    item = {**job(), "mode": "mtp", "mtp_depth": 4, "dflash_block_size": None}
    store.save(item)
    assert store.get(item["id"]) == item
    (row,) = csv.DictReader(io.StringIO(export(item, "csv")))
    assert row["mtp_depth"] == "4"
    dflash_item = {**job(), "mode": "dflash", "draft_id": "draft", "dflash_block_size": 6}
    store.save(dflash_item)
    assert store.get(dflash_item["id"]) == dflash_item


@pytest.mark.parametrize(
    "invalid",
    [
        {"id": "invalid"},
        {"started_at_ms": None},
        {"binary_sha256": "bad"},
        {"batch_size": True},
        {"mtp_depth": True},
        {"dflash_block_size": -1},
        {"gpu": "bad\nname"},
        {"gpu": "\ud800"},
        {"model_id": "/private/weights"},
        {"metrics": {"=invalid": 1}},
        {"metrics": {"decode_tps": float("nan")}},
        {"metrics": {"decode_tps": float("inf")}},
    ],
)
def test_invalid_update_does_not_replace_saved_result(tmp_path: Path, invalid: dict):
    store = BenchStore(tmp_path)
    item = job()
    store.save(item)
    with pytest.raises(ValueError):
        store.save({**item, **invalid})
    assert store.get(item["id"]) == item
