"""Live q4_serve HTTP integration, including clients outside Console. No GPU required."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from q4engine_console import process_linux
from q4engine_console.app import create_app
from q4engine_console.auth import hash_password
from q4engine_console.engine import chat_stream
from q4engine_console.settings import Settings, local_url

ORIGIN = "http://127.0.0.1:31005"
SERVER = Path(os.environ.get("Q4_TEST_SERVE_BIN", Path(__file__).parents[2] / "build/q4_serve"))
LIVE = pytest.mark.skipif(not SERVER.is_file(), reason="Build q4_serve to run real HTTP tests")


@pytest.fixture
def settings(tmp_path: Path, unused_tcp_port: int) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        password_hash=hash_password("console-test"),
        api_key=secrets.token_urlsafe(32),
        admin_key=secrets.token_urlsafe(32),
        scrape_token=secrets.token_urlsafe(24),
        engine_url=f"http://127.0.0.1:{unused_tcp_port}",
        interval=0.25,
        gpu_index=None,
        binary=SERVER,
        allow_dry_run=True,
    )


@asynccontextmanager
async def application(settings: Settings, login=True) -> AsyncIterator[tuple]:
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=ORIGIN, headers={"Origin": ORIGIN}
        ) as client,
    ):
        if login:
            response = await client.post("/api/login", json={"password": "console-test"})
            assert response.status_code == 200
        try:
            yield client, app.state.collector
        finally:
            process = app.state.collector.process
            if process.status()["pid"]:
                await asyncio.to_thread(process.action, "stop")


async def wait_until(client, predicate):
    for _ in range(100):
        snapshot = (await client.get("/api/snapshot")).json()
        if predicate(snapshot):
            return snapshot
        await asyncio.sleep(0.05)
    pytest.fail("Service did not reach the expected state")


async def start(client, model_id="dry-run-qwen4"):
    response = await client.post(
        "/api/models/action", json={"action": "start", "model_id": model_id}
    )
    assert response.status_code == 200, response.text
    return await wait_until(client, lambda s: s["ready"] and s["model_id"] == model_id)


async def test_auth_origin_and_redaction(settings):
    settings.one_time = True
    async with application(settings, login=False) as (client, _):
        assert (await client.get("/api/session")).json() == {"authenticated": False}
        for endpoint in ("snapshot", "history", "runs", "requests", "config", "models", "events"):
            assert (await client.get("/api/" + endpoint)).status_code == 401
        assert (await client.get("/metrics")).status_code == 401
        for headers in (
            {"Origin": "https://example.org"},
            {"Host": "example.org"},
            {"Origin": "null"},
        ):
            assert (
                await client.post("/api/login", headers=headers, json={"password": "console-test"})
            ).status_code == 403
        payload = {"password": "console-test"}
        malformed = await client.post("/api/login", json={**payload, "unwanted": "private-text"})
        assert malformed.status_code == 422
        assert "private-text" not in malformed.text
        assert (await client.post("/api/login", json={"password": "wrong"})).status_code == 401
        response = await client.post("/api/login", json=payload)
        assert response.status_code == 200
        cookie = response.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie and "path=/api" in cookie
        assert response.headers["Cache-Control"] == "no-store"
        assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
        assert (await client.get("/api/session")).json()["authenticated"]
        assert (await client.post("/api/logout", json={})).status_code == 200
        assert (await client.post("/api/login", json=payload)).status_code == 401
        assert (await client.get("/api/requests")).status_code == 401


@pytest.mark.parametrize(
    "url",
    [
        "https://localhost:123",
        "http://example.org:123",
        "http://localhost:31004/admin",
        "http://localhost:31004?x",
        "http://user@127.0.0.1:1",
    ],
)
def test_only_loopback_engine_without_credentials(url):
    with pytest.raises(ValueError):
        local_url(url)


@pytest.mark.parametrize("bind", ["127.0.0.1", "0.0.0.0"])
async def test_explicit_network_listener_and_origin_validation(settings, bind):
    settings.host = bind
    lan = "http://192.0.2.7:31005"
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=lan) as client,
    ):
        login = {"password": "console-test"}
        valid = {"Origin": lan}
        if bind == "127.0.0.1":
            assert (await client.post("/api/login", headers=valid, json=login)).status_code == 403
            return
        assert (await client.get("/api/snapshot")).status_code == 401
        for headers in (
            {},
            {"Origin": ORIGIN},
            {"Origin": "http://192.0.2.7:31006"},
            {"Host": "example.org:31005", "Origin": "http://example.org:31005"},
            {"Host": "192.0.2.9:31005", "Origin": "http://192.0.2.9:31005"},
        ):
            assert (await client.post("/api/login", headers=headers, json=login)).status_code == 403
        assert (await client.post("/api/login", headers=valid, json=login)).status_code == 200
        assert (await client.get("/api/snapshot", headers=valid)).status_code == 200
        assert (await client.get("/api/events", headers={"Origin": ORIGIN})).status_code == 403
        assert (await client.post("/api/logout", headers=valid, json={})).status_code == 200
        assert (await client.get("/api/snapshot")).status_code == 401
    settings.engine_url = "http://192.0.2.7:31004"
    with pytest.raises(ValueError, match="loopback"):
        settings.validate()


def test_reject_data_dir_in_model_tree_before_writing(settings, tmp_path):
    root = tmp_path / "models"
    settings.model_roots = (root,)
    settings.data_dir = root / "data"
    with pytest.raises(ValueError):
        settings.validate()
    assert not root.exists()


@pytest.mark.parametrize("token", ["admin_key", "api_key", "scrape_token"])
def test_separate_prometheus_credentials(settings, token):
    settings.prometheus_token = getattr(settings, token)
    with pytest.raises(ValueError, match="Prometheus query token"):
        settings.validate()


@pytest.mark.parametrize("message", ['{"error":{"message":"PRIVATE"}}', "PRIVATE", '["PRIVATE"]'])
async def test_chat_redacts_upstream_errors_after_http_200(message):
    response = httpx.Response(
        200, text='data: {"choices":[]}\n\ndata: ' + message + "\n\ndata: [DONE]\n\n"
    )
    chunks = [chunk async for chunk in chat_stream(response)]
    assert chunks == [
        b'data: {"choices":[]}\n\n',
        b'data: {"error":{"message":"Stream interrupted"}}\n\n',
    ]
    assert response.is_closed


@LIVE
async def test_login_live_data_and_closed_streams(settings):
    private_text = "PRIVATE_CONTENT_1f06a"
    async with application(settings) as (client, collector):
        started = await start(client)
        assert started["dry_run"] and started["admin"] and started["tracking"]
        assert started["metrics"]["q4engine_dry_run"] == 1
        assert settings.admin_key not in json.dumps(started)
        assert settings.api_key not in json.dumps(started)
        # A request sent straight to q4_serve, without passing through the dashboard.
        async with httpx.AsyncClient(
            base_url=settings.engine_url,
            trust_env=False,
            headers={"Authorization": "Bearer " + settings.api_key},
        ) as direct:
            for stream in (False, True):
                response = await direct.post(
                    "/v1/completions",
                    headers={"X-Request-Id": private_text},
                    json={
                        "model": started["model_id"],
                        "prompt": private_text,
                        "max_tokens": 5,
                        "stream": stream,
                    },
                )
                assert response.status_code == 200
            bad = await direct.post("/v1/chat/completions", json={"messages": private_text})
            assert bad.status_code >= 400
        chat = await client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": private_text}],
                "enable_thinking": False,
                "temperature": 0.0,
                "max_tokens": 12,
            },
        )
        assert chat.status_code == 200
        assert chat.text.endswith("data: [DONE]\n\n")
        chunks = [json.loads(line[6:]) for line in chat.iter_lines() if line.startswith("data: {")]
        assert chunks[0]["usage"]["completion_tokens"] == 1
        assert chunks[0]["usage"]["decode_ms"] == 0
        counts = [chunk["usage"]["completion_tokens"] for chunk in chunks if chunk.get("usage")]
        assert counts == sorted(counts)
        assert chunks[-1]["choices"] == []
        assert chunks[-1]["usage"]["completion_tokens"] == 12
        assert chunks[-1]["usage"]["prompt_tokens"] == chunks[0]["usage"]["prompt_tokens"] > 0
        assert chunks[-1]["usage"]["decode_ms"] > 0
        result = await wait_until(client, lambda s: len(s["last_completed"]) >= 4)
        assert private_text not in json.dumps(result)
        closed = (await client.get("/api/requests?sort=elapsed_ms&order=desc")).json()
        assert closed["total"] == 4
        assert private_text not in json.dumps(closed)
        assert sum(row["phase"] == "rejected" for row in closed["items"]) == 1
        assert sum(row["completion_tokens"] or 0 for row in closed["items"]) == 22
        assert all(
            row["ttft_ms"] is not None for row in closed["items"] if row["phase"] == "completed"
        )
        assert (await client.get("/api/requests?phase=rejected")).json()["total"] == 1
        assert (await client.get("/api/requests?limit=1&offset=2")).json()["total"] == 4
        await collector.tick()
        assert (await client.get("/api/requests?sort=elapsed_ms&order=desc")).json() == closed
        assert (await client.get("/api/history")).json()["points"]
        assert (await client.get("/api/history?source=prometheus")).json()["fallback"]
        scrape = await client.get(
            "/metrics", headers={"Authorization": "Bearer " + settings.scrape_token}
        )
        assert "q4console_engine_ready 1" in scrape.text
        assert private_text not in scrape.text
        assert (await client.post("/api/models/action", json={"action": "stop"})).status_code == 200
        await wait_until(client, lambda s: s["process"]["state"] == "stopped")
        await collector.tick()
        assert not list((settings.data_dir / "tails").glob("*.json"))
        assert (await client.get("/api/requests")).json()["total"] == 4
    async with application(settings) as (client, _):
        assert (await client.get("/api/requests")).json()["total"] == 4
        assert (await client.get("/api/runs")).json()["runs"][0]["run_id"] == started["run_id"]
    for file in settings.data_dir.rglob("*"):
        if file.is_file():
            raw = file.read_bytes()
            assert not any(
                item.encode() in raw
                for item in [private_text, settings.api_key, settings.admin_key]
            )


@LIVE
async def test_previews_cas_mutations_and_audit(settings):
    async with application(settings) as (client, _):
        old = await start(client)
        version = {"run_id": old["run_id"], "revision": old["revision"]}

        async def preview(patch):
            response = await client.post("/api/config/validate", json={**version, "patch": patch})
            assert response.status_code == 200, response.text
            return response.json()

        initial = await preview({"temperature": 0.53})
        assert initial["mode"] == "online"
        assert (await client.get("/api/config")).json()["revision"] == version["revision"]
        assert (
            await client.post(
                "/api/config/validate", json={**version, "patch": {"token": "private"}}
            )
        ).status_code == 422
        assert (
            await client.post("/api/config/reload", json={"ticket": initial["ticket"]})
        ).status_code == 409
        initial = await preview({"temperature": 0.53})
        confirm = {"ticket": initial["ticket"]}
        assert (await client.post("/api/config/reload", json=confirm)).status_code == 200
        assert (await client.post("/api/config/reload", json=confirm)).status_code == 409
        assert (await client.post("/api/cache/reset", json=version)).status_code == 409
        cfg = (await client.get("/api/config")).json()
        assert cfg["settings"]["temperature"] == pytest.approx(0.53)
        version["revision"] = cfg["revision"]
        change = await preview({"short_prefill_first": not cfg["settings"]["short_prefill_first"]})
        assert change["mode"] == "drain"
        async with httpx.AsyncClient(base_url=settings.engine_url, trust_env=False) as direct:
            result = await direct.post(
                "/admin/config/reload",
                json={"top_k": 42},
                headers={"Authorization": "Bearer " + settings.admin_key},
            )
            assert result.status_code == 200
        assert (
            await client.post("/api/config/reload", json={"ticket": change["ticket"]})
        ).status_code == 409
        version["revision"] = result.json()["revision"]
        assert (await client.post("/api/cache/reset", json=version)).json()["reset"]
        audit = (settings.data_dir / "changes.jsonl").read_text()
        assert [json.loads(line)["mode"] for line in audit.splitlines()] == [
            "online",
            "cache_reset",
        ]
        assert settings.admin_key not in audit
        assert (
            await client.post(
                "/api/models/action", json={"action": "switch", "model_id": "dry-run-muse"}
            )
        ).status_code == 200
        new = await wait_until(client, lambda s: s["ready"] and s["model_id"] == "dry-run-muse")
        assert new["run_id"] != old["run_id"]
        assert (
            await client.post("/api/cache/reset", json={**version, "revision": new["revision"]})
        ).status_code == 409
        assert (
            await client.post(
                "/api/models/action", json={"action": "switch", "model_id": "dry-run-qwen4"}
            )
        ).status_code == 200
        cfg = (await client.get("/api/config")).json()
        assert cfg["settings"]["temperature"] == pytest.approx(0.53)
        assert cfg["settings"]["top_k"] == 42


@LIVE
async def test_unverified_owner_only_gets_anonymous_health_checks(settings, monkeypatch):
    async with application(settings) as (client, collector):
        current = await start(client)
        version = {"run_id": current["run_id"], "revision": current["revision"]}
        patch = {**version, "patch": {"temperature": 0.4}}
        ticket = (await client.post("/api/config/validate", json=patch)).json()["ticket"]
        observed = []

        async def monitor(request):
            observed.append((request.url.path, "authorization" in request.headers))

        with monkeypatch.context() as patcher:
            patcher.setattr(process_linux, "identity", lambda owner: "foreign")
            collector.engine.client.event_hooks["request"].append(monitor)
            await collector.tick()
            assert "ownership_unverified" in collector.snapshot["alerts"]
            assert not any(collector.snapshot[k] for k in ("admin", "api", "tracking"))
            assert (await client.get("/api/config")).status_code == 409
            for route, body in (
                ("config/validate", patch),
                ("config/reload", {"ticket": ticket}),
                ("cache/reset", version),
                ("chat", {"messages": [{"role": "user", "content": "test"}]}),
                ("models/action", {"action": "stop"}),
            ):
                assert (await client.post("/api/" + route, json=body)).status_code == 409
            collector.engine.client.event_hooks["request"].remove(monitor)
        assert set(observed) == {("/health", False), ("/ready", False)}
        await collector.tick()
        assert collector.snapshot["run_id"] == current["run_id"]
        assert collector.snapshot["admin"] and collector.snapshot["tracking"]


@LIVE
async def test_admin_only_can_validate_without_inference_key(settings):
    async with application(settings) as (owner, _):
        state = await start(owner)
        connected = Settings(
            settings.data_dir / "external",
            engine_url=settings.engine_url,
            password_hash=settings.password_hash,
            admin_key=settings.admin_key,
            gpu_index=None,
            interval=0.25,
        )
        async with application(connected) as (viewer, _):
            probe = await wait_until(viewer, lambda s: s["online"])
            assert probe["admin"] and not probe["api"] and "api_key" in probe["alerts"]
            assert not probe["metrics"] and not probe["tracking"]
            cfg = (await viewer.get("/api/config")).json()
            assert cfg["run_id"] == state["run_id"] == probe["run_id"]
            version = {"run_id": probe["run_id"], "revision": probe["revision"]}
            result = await viewer.post(
                "/api/config/validate", json={**version, "patch": {"temperature": 0.45}}
            )
            assert result.status_code == 200 and result.json()["ticket"]
            assert (await viewer.post("/api/cache/reset", json=version)).json()["reset"]


@LIVE
async def test_external_mode_and_missing_keys(settings):
    settings.admin_key = ""
    async with application(settings) as (owner, _):
        state = await start(owner)
        assert state["ready"] and not state["admin"] and not state["tracking"]
        assert (await owner.get("/api/config")).status_code == 403
        connected = Settings(
            settings.data_dir / "external",
            engine_url=settings.engine_url,
            password_hash=settings.password_hash,
            gpu_index=None,
            interval=0.25,
        )
        async with application(connected) as (viewer, _):
            probe = await wait_until(viewer, lambda s: s["online"])
            assert probe["ready"] and not probe["api"] and "api_key" in probe["alerts"]
            assert not probe["process"]["managed"]
            assert (
                await viewer.post("/api/models/action", json={"action": "stop"})
            ).status_code == 409
            assert (
                await viewer.post(
                    "/api/chat", json={"messages": [{"role": "user", "content": "test"}]}
                )
            ).status_code == 503
