"""Exercise operation history and confirmed restores through the authenticated Console API."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import httpx

from q4engine_console.app import create_app
from q4engine_console.auth import hash_password
from q4engine_console.settings import Settings

ORIGIN = "http://127.0.0.1:31005"
OPERATIONS = "/api/operations"
PREVIEW = OPERATIONS + "/preview"


class EngineStub:
    def __init__(self):
        self.run = "run-one"
        self.model = "test-model"
        self.revision = 3
        self.settings = {"temperature": 0.7, "top_k": 10}
        self.reject = False
        self.patches = []

    @property
    def version(self):
        return {"run_id": self.run, "revision": self.revision}

    def __call__(self, request):
        assert request.headers["Authorization"] == "Bearer test-admin"
        path = request.url.path
        config = {**self.version, "model_id": self.model, "settings": self.settings}
        if path == "/admin/config":
            return httpx.Response(200, json=config)
        body = json.loads(request.content)
        if path == "/admin/config/validate":
            expected = {**config, "settings": {**self.settings, **body}, "mode": "online"}
            return httpx.Response(200, json=expected)
        assert request.headers["X-Q4-Run-Id"] == self.run
        assert request.headers["X-Q4-Revision"] == str(self.revision)
        if path == "/admin/cache/reset":
            assert body == {}
            return httpx.Response(200, json={"reset": True})
        assert path == "/admin/config/reload"
        if self.reject:
            return httpx.Response(409, text="private-engine-error")
        self.patches.append(body)
        self.settings.update(body)
        self.revision += 1
        return httpx.Response(200, json={**config, **self.version, "mode": "online"})


@asynccontextmanager
async def console(tmp_path):
    app = create_app(
        Settings(
            tmp_path / "data",
            password_hash=hash_password("console-test"),
            admin_key="test-admin",
            gpu_index=None,
        )
    )
    stub = EngineStub()
    collector = app.state.collector
    # Publish snapshots manually so the sampler never polls a real engine.
    collector.run = asyncio.Event().wait
    engine = collector.engine
    await engine.client.aclose()
    async with (
        httpx.AsyncClient(
            base_url="http://127.0.0.1:31004", transport=httpx.MockTransport(stub)
        ) as upstream,
        httpx.AsyncClient(
            base_url=ORIGIN, transport=httpx.ASGITransport(app=app), headers={"Origin": ORIGIN}
        ) as client,
    ):
        engine.client = upstream
        async with app.router.lifespan_context(app):
            assert (await client.get(OPERATIONS)).status_code == 401
            assert (await client.post(PREVIEW, json={"id": "x", **stub.version})).status_code == 401
            assert (await client.post("/api/login", json={"password": "console-test"})).is_success
            yield client, stub, collector


async def change(client, stub, status=200):
    payload = {**stub.version, "patch": {"temperature": 0.4}}
    preview = await client.post("/api/config/validate", json=payload)
    assert preview.status_code == 200
    reply = await client.post("/api/config/reload", json={"ticket": preview.json()["ticket"]})
    assert reply.status_code == status
    assert "private-engine-error" not in reply.text
    history = await client.get(OPERATIONS, params={"kind": "config"})
    assert history.status_code == 200
    assert "private-engine-error" not in history.text and "test-admin" not in history.text
    return history.json()["items"][0]


async def test_restore_revalidates_only_changed_fields_and_requires_confirmation(tmp_path):
    async with console(tmp_path) as (client, stub, _):
        event = await change(client, stub)
        assert event["restorable"] and event["result"] == "applied"
        assert event["model_id"] == stub.model and event["run_id"] == stub.run
        assert event["previous_revision"] == 3 and event["revision"] == 4
        assert event["changes"] == {"temperature": {"old": 0.7, "new": 0.4}}
        # An external administrator applied an unrelated change after this operation.
        stub.settings["top_k"] = 20
        stub.revision += 1
        body = {**stub.version, "id": event["id"]}
        assert (await client.post(PREVIEW, json={**body, "revision": 4})).status_code == 409
        assert (await client.post(PREVIEW, json={**body, "patch": {"top_k": 2}})).status_code == 422
        preview = await client.post(PREVIEW, json=body)
        assert preview.status_code == 200
        assert preview.json()["settings"] == {"temperature": 0.7, "top_k": 20}
        assert stub.settings["temperature"] == 0.4
        ticket = {"ticket": preview.json()["ticket"]}
        assert (await client.post("/api/config/reload", json=ticket)).status_code == 200
        assert (await client.post("/api/config/reload", json=ticket)).status_code == 409
        assert stub.patches == [{"temperature": 0.4}, {"temperature": 0.7}]
        assert (await client.get(OPERATIONS, params={"kind": "config"})).json()["total"] == 2


async def test_restore_rejects_different_run_model_or_overwritten_setting(tmp_path):
    async with console(tmp_path) as (client, stub, _):
        event = await change(client, stub)

        async def reject():
            reply = await client.post(PREVIEW, json={**stub.version, "id": event["id"]})
            assert reply.status_code == 409

        stub.run = "run-two"
        await reject()
        stub.run = event["run_id"]
        stub.model = "other-model"
        await reject()
        stub.model = event["model_id"]
        stub.settings["temperature"] = 0.3
        stub.revision += 1
        await reject()
        assert stub.patches == [{"temperature": 0.4}]


async def test_failures_cache_resets_and_history_filters(tmp_path):
    async with console(tmp_path) as (client, stub, _):
        stub.reject = True
        failure = await change(client, stub, status=409)
        assert failure["result"] == "conflict" and not failure["restorable"]
        assert (await client.post("/api/cache/reset", json=stub.version)).is_success
        cache = (await client.get(OPERATIONS, params={"kind": "cache"})).json()["items"][0]
        assert cache["mode"] == "cache_reset" and not cache["changes"] and not cache["restorable"]
        for event in (cache, failure):
            reply = await client.post(PREVIEW, json={**stub.version, "id": event["id"]})
            assert 400 <= reply.status_code < 500
        query = {"run_id": stub.run, "model_id": stub.model, "limit": 1}
        first = (await client.get(OPERATIONS, params=query)).json()
        second = (await client.get(OPERATIONS, params={**query, "offset": 1})).json()
        assert first["total"] == second["total"] == 2
        assert {first["items"][0]["id"], second["items"][0]["id"]} == {failure["id"], cache["id"]}
        for params in ({"run_id": "other"}, {"model_id": "other"}, {"end_ms": failure["ts"] - 1}):
            assert (await client.get(OPERATIONS, params=params)).json() == {"total": 0, "items": []}
        for params in ({"start_ms": 2, "end_ms": 1}, {"offset": -1}, {"limit": 501}):
            assert (await client.get(OPERATIONS, params=params)).status_code == 422


async def test_legacy_records_without_identity_are_read_only(tmp_path):
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    legacy = {
        "ts": 1_725_000_000_000,
        "mode": "online",
        "result": "applied",
        "changes": {"top_k": {"old": 5, "new": 10}},
    }
    audit = data / "changes.jsonl"
    audit.write_text("invalid-private-row\n" + json.dumps(legacy) + "\n{")
    audit.chmod(0o600)
    for _ in range(2):
        async with console(tmp_path) as (client, stub, _):
            reply = await client.get(OPERATIONS)
            assert reply.status_code == 200 and "invalid-private-row" not in reply.text
            assert reply.json()["total"] == 1
            event = reply.json()["items"][0]
            assert event["changes"] == legacy["changes"]
            assert event["run_id"] is None and not event["restorable"]
            preview = await client.post(PREVIEW, json={**stub.version, "id": event["id"]})
            assert 400 <= preview.status_code < 500


async def test_model_switch_visible_in_both_model_timelines(tmp_path, monkeypatch):
    async with console(tmp_path) as (client, stub, collector):
        collector.snapshot.update(**stub.version, model_id=stub.model)

        def switch(action, model_id):
            assert action == "switch" and model_id == "next-model"
            return {"state": "running", "model_id": model_id}

        monkeypatch.setattr(collector.process, "action", switch)
        payload = {"action": "switch", "model_id": "next-model"}
        assert (await client.post("/api/models/action", json=payload)).is_success
        for model in (stub.model, "next-model"):
            query = {"kind": "model", "model_id": model}
            history = (await client.get(OPERATIONS, params=query)).json()
            assert history["total"] == 1
            event = history["items"][0]
            assert event["mode"] == "switch" and event["result"] == "applied"
            assert event["model_id"] == stub.model and event["target_model_id"] == "next-model"
            assert event["run_id"] == stub.run and not event["restorable"]


async def test_alert_watcher_logs_transitions_and_excludes_request_data(tmp_path):
    async with console(tmp_path) as (client, stub, collector):
        snapshot = {
            **collector.snapshot,
            **stub.version,
            "model_id": stub.model,
            "last_completed": [{"private": "private-request"}],
        }

        async def wait_for_transition(result):
            for _ in range(100):
                response = await client.get(OPERATIONS, params={"kind": "alert"})
                assert response.is_success and "private-request" not in response.text
                rows = [e for e in response.json()["items"] if e["mode"] == "offline"]
                if any(e["result"] == result for e in rows):
                    return rows
                await asyncio.sleep(0.02)
            raise AssertionError(f"Missing offline transition: {result}")

        collector._publish({**snapshot, "alerts": ["offline"]})
        assert len(await wait_for_transition("raised")) == 1
        collector._publish({**snapshot, "alerts": ["offline"]})
        await asyncio.sleep(0)
        collector._publish({**snapshot, "alerts": [], "online": True, "ready": True})
        rows = await wait_for_transition("resolved")
        assert sorted(e["result"] for e in rows) == ["raised", "resolved"]
        assert all(e["run_id"] == stub.run and not e["restorable"] for e in rows)


async def test_error_bursts_resolve_only_after_a_valid_quiet_interval(tmp_path):
    async with console(tmp_path) as (client, stub, collector):
        snapshot = {
            **collector.snapshot,
            **stub.version,
            "model_id": stub.model,
            "online": True,
            "ready": True,
            "api": True,
        }

        async def emit(ts, count, alerts, expected):
            collector._publish(
                {
                    **snapshot,
                    "ts": ts,
                    "alerts": alerts,
                    "rates": {"errors": count, "rejected": count},
                }
            )
            for _ in range(100):
                rows = (await client.get(OPERATIONS, params={"kind": "alert"})).json()["items"]
                if len(rows) >= expected:
                    assert len(rows) == expected
                    return rows
                await asyncio.sleep(0.02)
            raise AssertionError("Missing error events")

        await emit(1, 4, [], 2)
        await emit(2, None, ["stale"], 3)
        await emit(3, None, [], 4)
        rows = await emit(4, 0, [], 6)
        for code in ("errors", "rejected"):
            assert [(r["ts"], r["result"]) for r in rows if r["mode"] == code] == [
                (4, "resolved"),
                (1, "raised"),
            ]


async def test_benchmark_operations_filter(tmp_path):
    async with console(tmp_path) as (client, stub, collector):
        from q4engine_console.control import Control

        control = Control(collector)
        await control.record_benchmark(stub.model, "mtp", "applied")
        await control.record_benchmark(stub.model, "decode", "failed")
        response = await client.get(OPERATIONS, params={"kind": "benchmark"})
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 2
        assert [(item["kind"], item["mode"], item["result"], item["model_id"]) for item in body["items"]] == [
            ("benchmark", "decode", "failed", stub.model),
            ("benchmark", "mtp", "applied", stub.model),
        ]
