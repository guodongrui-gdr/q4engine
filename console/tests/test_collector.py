"""Fault cases around the sampler, without generating inference requests."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException

from q4engine_console.app import create_app
from q4engine_console.auth import hash_password
from q4engine_console.control import Control, _append
from q4engine_console.metrics import now_ms
from q4engine_console.settings import Settings


@pytest.fixture
async def collector(tmp_path):
    app = create_app(
        Settings(
            tmp_path / "test",
            password_hash=hash_password("console-test"),
            admin_key="test-admin",
            gpu_index=None,
        )
    )
    monitor = app.state.collector
    try:
        yield monitor
    finally:
        await monitor.engine.client.aclose()


def reply(url: str, obj=None, *, text=None, status=200):
    return httpx.Response(
        status, json=obj, text=text, request=httpx.Request("GET", "http://127.0.0.1" + url)
    )


class Service:
    def __init__(self):
        self.calls = []
        self.phase = "idle"
        self.run = "first"
        self.revision = 0
        self.value = 0
        self.offline = False

    async def get(self, path):
        self.calls.append(path)
        if self.offline:
            raise httpx.ConnectError("offline")
        if path == "/admin/config/status":
            return reply(path, {"phase": self.phase, "run_id": self.run, "revision": self.revision})
        if path in ("/health", "/ready"):
            return reply(path, {"model": "test", "ready": True})
        if path == "/v1/models":
            return reply(path, {"data": [{"id": "test"}]})
        if path == "/metrics":
            return reply(
                path,
                text=f"q4engine_backend_decode_tokens_total {self.value}\nq4engine_dry_run 1\n",
            )
        if path == "/admin/config":
            return reply(
                path,
                {
                    "model_id": "test",
                    "run_id": self.run,
                    "revision": self.revision,
                    "settings": {"top_k": 10},
                },
            )
        if path.startswith("/admin/requests?"):
            return reply(
                path,
                {
                    "model_id": "test",
                    "run_id": self.run,
                    "oldest_seq": 1,
                    "latest_seq": 0,
                    "next_seq": 0,
                    "active": [],
                    "completed": [],
                },
            )
        raise AssertionError(path)


async def test_no_background_probes_while_draining(collector, monkeypatch):
    service = Service()
    monkeypatch.setattr(collector.engine, "get", service.get)
    await collector.tick()
    service.value = 120
    await collector.tick()
    assert collector.snapshot["rates"]["decode_tps"] > 0
    last = collector.snapshot["last_ok_ms"]
    for phase in ("draining", "applying", "rollback", "failed"):
        service.calls.clear()
        service.phase = phase
        await collector.tick()
        assert service.calls == ["/admin/config/status"]
        assert not collector.snapshot["ready"]
        assert collector.snapshot["last_ok_ms"] == last
        assert collector.snapshot["phase"] == phase
    service.phase = "idle"
    await collector.tick()
    assert collector.snapshot["ready"] and collector.snapshot["tracking"]
    assert collector.snapshot["rates"]["decode_tps"] is None


async def test_write_commit_and_session_boundary(collector, monkeypatch):
    service = Service()
    monkeypatch.setattr(collector.engine, "get", service.get)
    await collector.tick()
    control = Control(collector)
    async with control.exclusive("draining"):
        service.calls.clear()
        await collector.tick()
        assert service.calls == ["/admin/config/status"]
        with pytest.raises(HTTPException) as error:
            async with control.exclusive():
                pytest.fail("two concurrent management operations")
        assert error.value.status_code == 409


async def test_history_errors_do_not_stop_live_sampling(collector, monkeypatch):
    service = Service()
    monkeypatch.setattr(collector.engine, "get", service.get)

    def disk_full(*args):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(collector.history, "sample", disk_full)
    await collector.tick()
    assert collector.snapshot["ready"] and "history_error" in collector.snapshot["alerts"]
    service.value = 123
    await collector.tick()
    assert collector.snapshot["metrics"]["q4engine_backend_decode_tokens_total"] == 123


@pytest.mark.parametrize("operation", ["cursor", "ingest"])
async def test_live_trace_during_database_failure_and_replay(collector, monkeypatch, operation):
    service = Service()
    started = now_ms()

    async def get(path):
        response = await service.get(path)
        if not path.startswith("/admin/requests"):
            return response
        row = {"seq": 1, "request_id": 1, "started_at_ms": started, "phase": "completed"}
        return reply(
            path,
            {
                **response.json(),
                "latest_seq": 1,
                "next_seq": 1,
                "active": [{"request_id": 2, "started_at_ms": started, "phase": "prefill"}],
                "completed": [row] if "after=0" in path else [],
            },
        )

    def inaccessible(*args):
        raise sqlite3.OperationalError("unavailable")

    monkeypatch.setattr(collector.engine, "get", get)
    with monkeypatch.context() as patch:
        patch.setattr(collector.history, operation, inaccessible)
        for _ in range(2):
            await collector.tick()
            assert collector.snapshot["tracking"]
            assert collector.snapshot["active"][0]["request_id"] == 2
            assert len(collector.snapshot["last_completed"]) == 1
            assert "history_error" in collector.snapshot["alerts"]
        assert collector.history.requests()["total"] == 0
    await collector.tick()
    assert "history_error" not in collector.snapshot["alerts"]
    assert len(collector.snapshot["last_completed"]) == 1
    assert collector.history.requests()["total"] == collector.history.cursor("first") == 1


async def test_connection_loss_and_new_process(collector, monkeypatch):
    service = Service()
    monkeypatch.setattr(collector.engine, "get", service.get)
    await collector.tick()
    service.offline = True
    await collector.tick()
    assert not collector.snapshot["online"] and not collector.snapshot["ready"]
    assert collector.generation == 1
    service.offline = False
    service.run = "second"
    service.value = 123
    await collector.tick()
    assert collector.snapshot["run_id"] == "second"
    assert collector.snapshot["rates"]["decode_tps"] is None
    assert len(collector.history.runs()["runs"]) == 2


async def test_multiple_subscribers_share_one_tick(collector, monkeypatch):
    service = Service()
    monkeypatch.setattr(collector.engine, "get", service.get)
    changed = collector.changed
    await asyncio.gather(collector.tick(), changed.wait(), changed.wait())
    assert service.calls.count("/metrics") == 1


@pytest.mark.parametrize("changed", ["config", "requests"])
async def test_never_attribute_new_engine_counters_to_an_old_run(collector, monkeypatch, changed):
    service = Service()
    monkeypatch.setattr(collector.engine, "get", service.get)
    await collector.tick()
    old = collector.snapshot
    service.value = 987
    if changed == "config":
        collector.config = {}

    async def inconsistent(path):
        if path.split("?")[0] == "/admin/" + changed:
            service.run = "second"
        return await service.get(path)

    monkeypatch.setattr(collector.engine, "get", inconsistent)
    await collector.tick()
    assert "stale" in collector.snapshot["alerts"]
    assert collector.snapshot["last_ok_ms"] == old["last_ok_ms"]
    assert collector.snapshot["metrics"] == old["metrics"]
    assert not collector.snapshot["tracking"]
    await collector.tick()
    assert collector.snapshot["run_id"] == "second"
    assert collector.snapshot["rates"]["decode_tps"] is None
    points = collector.history.history(0, now_ms(), run_id="first")["points"]
    assert [p["metrics"]["q4engine_backend_decode_tokens_total"] for p in points] == [0]


@pytest.mark.parametrize(
    ("endpoint", "status"),
    [("metrics", 401), ("metrics", 500), ("metrics", 200), ("requests", 503)],
)
async def test_partial_outage_keeps_interrupted_request(collector, monkeypatch, endpoint, status):
    service = Service()
    active = {"phase": "decode", "request_id": 5, "started_at_ms": now_ms()}
    outage = False

    async def get(path):
        if outage and path.split("?")[0].endswith("/" + endpoint):
            return reply(path, status=status, text="")
        result = await service.get(path)
        if path.startswith("/admin/requests"):
            return reply(path, {**result.json(), "active": [active]})
        return result

    monkeypatch.setattr(collector.engine, "get", get)
    await collector.tick()
    assert len(collector.snapshot["active"]) == 1
    outage = True
    await collector.tick()
    assert not collector.snapshot["tracking"] and not collector.snapshot["active"]
    if endpoint == "metrics":
        assert not collector.snapshot["api"] and "stale" in collector.snapshot["alerts"]
    service.offline = True
    await collector.tick()
    assert collector.history.requests(phase="unknown")["total"] == 1
    service.offline = outage = False
    await collector.tick()
    assert collector.snapshot["active"][0]["request_id"] == 5
    assert collector.history.requests(phase="unknown")["total"] == 0


async def test_status_error_during_apply_stays_quiet(collector, monkeypatch):
    service = Service()
    monkeypatch.setattr(collector.engine, "get", service.get)
    await collector.tick()
    collector.notify("applying")
    service.calls.clear()

    async def unavailable(path):
        service.calls.append(path)
        return reply(path, status=503)

    monkeypatch.setattr(collector.engine, "get", unavailable)
    await collector.tick()
    assert service.calls == ["/admin/config/status"]
    assert not collector.snapshot["ready"] and collector.snapshot["phase"] == "applying"


@pytest.mark.parametrize(
    ("outcome", "http_code"),
    [("verified", 200), ("unchanged", 502), ("restart_required", 503), ("unconfirmed", 502)],
)
async def test_recover_lost_reload_response_without_resending(
    collector, monkeypatch, outcome, http_code
):
    control = Control(collector)
    before = {"run_id": "a", "revision": 2, "settings": {"top_k": 10}}
    after = {"run_id": "a", "revision": 3, "settings": {"top_k": 20}}
    calls = []

    async def admin(path, *args):
        calls.append(path)
        if path == "/admin/config/reload":
            raise httpx.ReadTimeout("network timeout")
        if path == "/admin/config/status":
            return {"phase": "failed" if outcome == "restart_required" else "idle"}
        assert path == "/admin/config"
        if outcome == "verified":
            return after
        if outcome == "unchanged":
            return before
        return {**after, "run_id": "b"}

    monkeypatch.setattr(collector.engine, "admin", admin)
    write = control._write(before, "/admin/config/reload", after["settings"], "online", {}, after)
    if http_code == 200:
        assert await write == {**after, "mode": "online"}
    else:
        with pytest.raises(HTTPException) as error:
            await write
        assert error.value.status_code == http_code
    assert calls.count("/admin/config/reload") == 1
    assert json.loads(control.audit.read_text())["result"] == outcome


async def test_legacy_engine_reconnect_resets_rates(collector, monkeypatch):
    service = Service()
    service.run = None
    monkeypatch.setattr(collector.engine, "get", service.get)
    await collector.tick()
    old = collector.snapshot["run_id"]
    service.offline = True
    await collector.tick()
    service.offline = False
    service.value = 123
    await collector.tick()
    assert collector.snapshot["run_id"] != old
    assert collector.snapshot["rates"]["decode_tps"] is None


async def test_truncated_tail_cannot_block_replay(collector):
    directory = collector.settings.data_dir / "tails"
    directory.mkdir()
    collector.settings.binary = Path("q4_serve")
    bad = directory / "bad.json"
    bad.write_text("{")
    os.utime(bad, (0, 0))
    good = directory / "valid.json"
    good.write_text(
        json.dumps(
            {
                "run_id": "A",
                "model_id": "M",
                "active": [],
                "completed": [
                    {"phase": "completed", "seq": 1, "request_id": 1, "started_at_ms": now_ms()}
                ],
                "oldest_seq": 1,
                "latest_seq": 1,
                "next_seq": 1,
            }
        )
    )
    assert collector._tails() == (0, True)
    assert collector.history.cursor("A") == 1
    assert not good.exists() and bad.exists()


@pytest.mark.parametrize("link", ["fifo", "symlink", "hardlink"])
def test_audit_cannot_write_to_another_file(tmp_path, link):
    target = tmp_path / "unrelated"
    target.write_text("intact")
    audit = tmp_path / "changes.jsonl"
    if link == "fifo":
        os.mkfifo(audit)
    elif link == "symlink":
        audit.symlink_to(target)
    else:
        audit.hardlink_to(target)
    with pytest.raises(OSError):
        _append(audit, {"result": "applied"})
    assert target.read_text() == "intact"
