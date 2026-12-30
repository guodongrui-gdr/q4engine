"""Live q4_serve HTTP integration, including clients outside Console. No GPU required."""

from __future__ import annotations

import asyncio
import csv
import io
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
LIVE_GPTOSS = pytest.mark.skipif(
    not SERVER.is_file() or b"gpt_oss" not in SERVER.read_bytes(),
    reason="Build q4_serve with gpt_oss support to run live dry-run-gptoss tests",
)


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
        assert (await client.get("/api/session")).json() == {
            "authenticated": False,
            "expired": False,
        }
        expired = await client.get("/api/session", headers={"Cookie": "q4console=stale-token"})
        assert expired.json() == {"authenticated": False, "expired": True}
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
        assert (await client.get("/api/session")).json() == {
            "authenticated": True,
            "expired": False,
        }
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


def test_reject_data_dir_in_model_tree_before_writing(settings, tmp_path, monkeypatch):
    root = tmp_path / "models"
    settings.model_roots = (root,)
    settings.data_dir = root / "data"
    with pytest.raises(ValueError):
        settings.validate()
    assert not root.exists()
    gptoss_root = tmp_path / "gpt-oss-120b"
    monkeypatch.setenv("Q4_GPTOSS_MODEL_DIR", str(gptoss_root))
    settings.model_roots = ()
    settings.data_dir = gptoss_root / "console-data"
    with pytest.raises(ValueError):
        settings.validate()
    assert not gptoss_root.exists()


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


async def test_gptoss_discovery_switch_hot_reload_and_reasoning_effort(settings, tmp_path):
    models_root = tmp_path / "models"
    gptoss_dir = models_root / "gpt-oss-120b"
    gptoss_dir.mkdir(parents=True)
    (gptoss_dir / "config.json").write_text(
        json.dumps({"model_type": "gpt_oss", "architectures": ["GptOssForCausalLM"]})
    )
    (gptoss_dir / "model-00000-of-00001.safetensors").write_text("weights")
    (gptoss_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer.weight": "model-00000-of-00001.safetensors"}})
    )
    (gptoss_dir / "tokenizer.json").write_text("{}")

    fake_bin = tmp_path / "fake_q4_serve"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    settings.binary = fake_bin
    settings.model_roots = (models_root,)
    settings.allow_dry_run = True

    state: dict[str, object] = {
        "model_id": "gpt-oss-120b",
        "architecture": "gpt_oss",
        "run_id": "run-gptoss-1",
        "revision": 0,
        "settings": {
            "temperature": 0.8,
            "top_p": 0.95,
            "top_k": 40,
            "log_format": "text",
            "kv_admission_watermark": 0.9,
            "cors_origin": "",
            "max_body_bytes": 1048576,
            "read_timeout_ms": 30000,
            "write_timeout_ms": 30000,
            "shutdown_timeout_ms": 5000,
            "enable_mixed_batch": True,
            "max_prefill_chunk": 2048,
            "max_prefill_chunk_with_decode": 512,
            "decode_steps_per_prefill_chunk": 2,
            "decode_recent_grace_steps": 2,
            "short_prefill_fast_tokens": 256,
            "short_prefill_first": True,
            "prewarm_small_graphs": True,
            "max_batch_size": 32,
            "max_kv_pages": 2048,
            "kv_cache_dtype": "bf16",
            "scratch_bytes": 0,
            "enable_cuda_graphs": True,
        },
        "chat_bodies": [],
        "actions": [],
    }
    online_keys = {
        "temperature",
        "top_p",
        "top_k",
        "log_format",
        "kv_admission_watermark",
        "cors_origin",
        "max_body_bytes",
        "read_timeout_ms",
        "write_timeout_ms",
        "shutdown_timeout_ms",
    }
    drain_keys = {
        "enable_mixed_batch",
        "max_prefill_chunk",
        "max_prefill_chunk_with_decode",
        "decode_steps_per_prefill_chunk",
        "decode_recent_grace_steps",
        "short_prefill_fast_tokens",
        "short_prefill_first",
        "prewarm_small_graphs",
    }
    rebuild_keys = {
        "max_batch_size",
        "max_kv_pages",
        "kv_cache_dtype",
        "scratch_bytes",
        "enable_cuda_graphs",
    }

    async with application(settings) as (client, collector):

        async def _noop_tick() -> None:
            return None

        collector.tick = _noop_tick  # type: ignore[method-assign]
        catalog = (await client.get("/api/models")).json()
        by_id = {m["id"]: m for m in catalog["models"]}
        assert by_id["gpt-oss-120b"]["architecture"] == "gpt_oss"
        assert by_id["gpt-oss-120b"]["available"] is True
        assert by_id["dry-run-gptoss"]["architecture"] == "gpt_oss"

        # Save valid gpt_oss launch options and verify unsupported flags are rejected.
        saved = await client.post(
            "/api/models/save",
            json={
                "id": "gpt-oss-120b",
                "options": {
                    "max_batch_size": 64,
                    "kv_cache_dtype": "bf16",
                    "max_kv_pages": 4096,
                    "enable_mixed_batch": True,
                },
            },
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["options"]["max_batch_size"] == 64

        for bad_opts in (
            {"kv_cache_dtype": "nvfp4"},
            {"kv_cache_dtype": "fp8"},
            {"max_batch_size": 65},
            {"max_resident_states": 16},
            {"mtp_depth": 1},
            {"dflash_block_size": 8},
            {"prefix_coalesce_min_tokens": 512},
            {"ple_on_cpu": True},
        ):
            rejected = await client.post(
                "/api/models/save", json={"id": "gpt-oss-120b", "options": bad_opts}
            )
            assert rejected.status_code == 422

        # Mock managed switch / restart and admin/chat endpoints without touching a GPU.
        process_mgr = collector.process
        current_model = {"id": None, "pid": None, "state": "stopped"}

        def fake_status():
            return {
                "managed": True,
                "state": current_model["state"],
                "model_id": current_model["id"],
                "target_model_id": None,
                "last_good_model_id": current_model["id"],
                "pid": current_model["pid"],
                "dry_run": current_model["id"] == "dry-run-gptoss",
                "error": None,
            }

        def fake_action(act: str, model_id: str | None = None):
            assert isinstance(state["actions"], list)
            state["actions"].append((act, model_id))
            target = model_id or current_model["id"]
            if act == "stop":
                current_model.update(id=None, pid=None, state="stopped")
            else:
                current_model.update(id=target, pid=1000 + len(state["actions"]), state="running")
                state["model_id"] = target
                state["run_id"] = f"run-{len(state['actions'])}"
            return fake_status()

        process_mgr.status = fake_status  # type: ignore[method-assign]
        process_mgr.action = fake_action  # type: ignore[method-assign]

        def mode_for(patch: dict[str, object]) -> str:
            if patch.keys() & rebuild_keys:
                return "rebuild"
            if patch.keys() & drain_keys:
                return "drain"
            assert patch.keys() <= online_keys
            return "online"

        async def fake_admin(path: str, payload=None, condition=None):
            current_settings = dict(state["settings"])  # type: ignore[arg-type]
            if path == "/admin/config":
                return {
                    "architecture": state["architecture"],
                    "model_id": state["model_id"],
                    "run_id": state["run_id"],
                    "dry_run": False,
                    "persistent": True,
                    "revision": state["revision"],
                    "settings": current_settings,
                    "estimated_vram_bytes": 68 * 2**30,
                    "speculation_available": False,
                }
            if path == "/admin/config/validate":
                updated = {**current_settings, **payload}
                return {
                    "architecture": state["architecture"],
                    "model_id": state["model_id"],
                    "run_id": state["run_id"],
                    "dry_run": False,
                    "persistent": True,
                    "revision": state["revision"],
                    "settings": updated,
                    "estimated_vram_bytes": 72 * 2**30,
                    "speculation_available": False,
                    "mode": mode_for(payload),
                }
            if path == "/admin/config/reload":
                updated = {**current_settings, **payload}
                state["settings"] = updated
                state["revision"] = int(state["revision"]) + 1  # type: ignore[arg-type]
                return {
                    "architecture": state["architecture"],
                    "model_id": state["model_id"],
                    "run_id": state["run_id"],
                    "dry_run": False,
                    "persistent": True,
                    "revision": state["revision"],
                    "settings": updated,
                    "estimated_vram_bytes": 72 * 2**30,
                    "speculation_available": False,
                    "mode": mode_for(payload),
                }
            raise AssertionError(f"Unexpected admin path: {path}")

        async def fake_open_chat(body):
            assert isinstance(state["chat_bodies"], list)
            state["chat_bodies"].append(body)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
            )

        collector.engine.admin = fake_admin  # type: ignore[method-assign]
        collector.engine.open_chat = fake_open_chat  # type: ignore[method-assign]

        for act, target in (
            ("start", "dry-run-qwen4"),
            ("switch", "gpt-oss-120b"),
            ("restart", "gpt-oss-120b"),
        ):
            res = await client.post("/api/models/action", json={"action": act, "model_id": target})
            assert res.status_code == 200, res.text
            assert res.json()["model_id"] == target

        # Exercise online, drain, and rebuild hot-reload transitions on gpt_oss.
        for expected_mode, patch in (
            ("online", {"temperature": 0.4, "top_p": 0.9, "kv_admission_watermark": 0.85}),
            ("drain", {"enable_mixed_batch": False, "max_prefill_chunk": 4096}),
            ("rebuild", {"max_batch_size": 64, "max_kv_pages": 4096, "enable_cuda_graphs": False}),
        ):
            cfg = (await client.get("/api/config")).json()
            assert cfg["architecture"] == "gpt_oss"
            assert cfg["speculation_available"] is False
            preview = await client.post(
                "/api/config/validate",
                json={"run_id": cfg["run_id"], "revision": cfg["revision"], "patch": patch},
            )
            assert preview.status_code == 200, preview.text
            assert preview.json()["mode"] == expected_mode
            applied = await client.post(
                "/api/config/reload", json={"ticket": preview.json()["ticket"]}
            )
            assert applied.status_code == 200, applied.text
            assert applied.json()["mode"] == expected_mode
            for key, value in patch.items():
                assert applied.json()["settings"][key] == value

        # Exercise Playground reasoning_effort forwarding across all supported values.
        collector.snapshot.update(
            api=True, ready=True, model_id="gpt-oss-120b", architecture="gpt_oss"
        )
        efforts = ["off", "no_think", "low", "medium", "high", "xhigh"]
        for effort in efforts:
            chat = await client.post(
                "/api/chat",
                json={
                    "messages": [{"role": "user", "content": "hello"}],
                    "reasoning_effort": effort,
                    "temperature": 0.0,
                },
            )
            assert chat.status_code == 200
        assert [b["reasoning_effort"] for b in state["chat_bodies"]] == efforts  # type: ignore[index]
        assert all("chat_template_kwargs" not in b for b in state["chat_bodies"])  # type: ignore[union-attr]

        bad_effort = await client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "hello"}],
                "reasoning_effort": "invalid",
            },
        )
        assert bad_effort.status_code == 422


@LIVE_GPTOSS
async def test_gptoss_live_dry_run_switch_and_hot_reload(settings):
    async with application(settings) as (client, _):
        started = await start(client, "dry-run-gptoss")
        assert started["architecture"] == "gpt_oss"
        cfg = (await client.get("/api/config")).json()
        assert cfg["architecture"] == "gpt_oss"
        assert cfg["settings"]["kv_cache_dtype"] == "bf16"
        assert cfg["speculation_available"] is False
        for expected_mode, patch in (
            ("online", {"temperature": 0.35}),
            ("drain", {"short_prefill_first": not cfg["settings"]["short_prefill_first"]}),
            ("rebuild", {"max_batch_size": 16, "enable_cuda_graphs": False}),
        ):
            current = (await client.get("/api/config")).json()
            preview = await client.post(
                "/api/config/validate",
                json={
                    "run_id": current["run_id"],
                    "revision": current["revision"],
                    "patch": patch,
                },
            )
            assert preview.status_code == 200, preview.text
            assert preview.json()["mode"] == expected_mode
            reloaded = await client.post(
                "/api/config/reload", json={"ticket": preview.json()["ticket"]}
            )
            assert reloaded.status_code == 200, reloaded.text
            assert reloaded.json()["mode"] == expected_mode
        assert (
            await client.post(
                "/api/models/action", json={"action": "switch", "model_id": "dry-run-qwen4"}
            )
        ).status_code == 200
        await wait_until(client, lambda s: s["ready"] and s["model_id"] == "dry-run-qwen4")
        assert (
            await client.post(
                "/api/models/action", json={"action": "switch", "model_id": "dry-run-gptoss"}
            )
        ).status_code == 200
        await wait_until(client, lambda s: s["ready"] and s["model_id"] == "dry-run-gptoss")
        restored = (await client.get("/api/config")).json()
        assert restored["settings"]["temperature"] == pytest.approx(0.35)
        assert restored["settings"]["max_batch_size"] == 16


async def test_public_origin_sets_secure_cookie_for_https(settings):
    settings.public_origin = "https://console.example.com:8443"
    app = create_app(settings)
    origin = settings.public_origin
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=origin,
            headers={"Origin": origin},
        ) as client,
    ):
        response = await client.post("/api/login", json={"password": "console-test"})
        assert response.status_code == 200
        cookie = response.headers["set-cookie"].lower()
        assert "secure" in cookie and "httponly" in cookie and "samesite=strict" in cookie
        assert (await client.get("/api/session")).json() == {
            "authenticated": True,
            "expired": False,
        }
        assert (
            await client.post(
                "/api/logout",
                headers={"Origin": "http://console.example.com:8443"},
                json={},
            )
        ).status_code == 403


async def test_requests_export_csv_json_and_sanitization(settings):
    async with application(settings) as (client, collector):

        async def _noop_tick() -> None:
            return None

        collector.tick = _noop_tick  # type: ignore[method-assign]
        page = {
            "run_id": "run-export-1",
            "model_id": "=SUM(A1:A2)",
            "oldest_seq": 1,
            "latest_seq": 2,
            "next_seq": 2,
            "has_more": False,
            "active": [],
            "completed": [
                {
                    "run_id": "run-export-1",
                    "model_id": "=SUM(A1:A2)",
                    "request_id": 10,
                    "seq": 1,
                    "phase": "completed",
                    "started_at_ms": 1000,
                    "ended_at_ms": 1200,
                    "elapsed_ms": 200.0,
                    "ttft_ms": 50.0,
                    "decode_tok_s": 120.5,
                    "prompt_tokens": 32,
                    "completion_tokens": 16,
                    "stream": True,
                    "finish_reason": "stop",
                    "prompt": "SECRET_PROMPT_NEVER_EXPORT",
                },
                {
                    "run_id": "run-export-1",
                    "model_id": "=SUM(A1:A2)",
                    "request_id": 11,
                    "seq": 2,
                    "phase": "cancelled",
                    "started_at_ms": 1300,
                    "ended_at_ms": 1400,
                    "elapsed_ms": 100.0,
                    "ttft_ms": 25.0,
                    "decode_tok_s": 0.0,
                    "prompt_tokens": 16,
                    "completion_tokens": 2,
                    "stream": True,
                    "finish_reason": "cancelled",
                },
            ],
        }
        collector.history.ingest(page)

        csv_res = await client.get("/api/requests/export?format=csv")
        assert csv_res.status_code == 200
        assert csv_res.headers["content-disposition"] == 'attachment; filename="q4-requests.csv"'
        assert "SECRET_PROMPT_NEVER_EXPORT" not in csv_res.text
        rows = list(csv.DictReader(io.StringIO(csv_res.text)))
        assert len(rows) == 2
        assert rows[0]["model_id"] == "'=SUM(A1:A2)"
        assert rows[0]["request_id"] == "11" and rows[0]["phase"] == "cancelled"
        assert rows[1]["request_id"] == "10" and rows[1]["decode_tok_s"] == "120.5"

        issues_res = await client.get("/api/requests/export?format=json&phase=issues")
        assert issues_res.status_code == 200
        assert (
            issues_res.headers["content-disposition"] == 'attachment; filename="q4-requests.json"'
        )
        assert "SECRET_PROMPT_NEVER_EXPORT" not in issues_res.text
        payload = issues_res.json()
        assert payload["total"] == 1
        assert len(payload["items"]) == 1
        assert payload["items"][0]["request_id"] == 11
        assert "prompt" not in payload["items"][0]

        for bad in (
            "/api/requests/export?format=xml",
            "/api/requests/export?start_ms=10&end_ms=5",
            "/api/requests/export?limit=5001",
        ):
            assert (await client.get(bad)).status_code == 422
