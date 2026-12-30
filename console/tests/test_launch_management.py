"""Named launch profiles and confirmations, using only isolated CPU simulations."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import httpx
import pytest
from test_app import LIVE, application
from test_app import settings as settings

from q4engine_console.settings import Settings

MODELS = "/api/models"
PRESETS = MODELS + "/presets"
QWEN = "dry-run-qwen4"
MUSE = "dry-run-muse"


async def catalog(client: httpx.AsyncClient) -> dict[str, Any]:
    return {model["id"]: model for model in (await client.get(MODELS)).json()["models"]}


async def preview(client: httpx.AsyncClient, action: str, model_id: str = QWEN) -> dict[str, Any]:
    response = await client.post(MODELS + "/preview", json={"action": action, "model_id": model_id})
    assert response.is_success, response.text
    return response.json()


async def apply(
    client: httpx.AsyncClient, action: str, plan: dict[str, Any], expected: int = 200
) -> dict[str, Any]:
    response = await client.post(
        MODELS + "/action",
        json={"action": action, "model_id": plan["model_id"], "confirmation": plan["confirmation"]},
    )
    assert response.status_code == expected, response.text
    return response.json()


async def test_named_presets_persist_independently_from_next_launch(settings: Settings) -> None:
    options = {"max_batch_size": 8, "enable_mixed_batch": False}
    small = {"name": "低延迟", "options": options}
    large = {"name": "吞吐", "options": {"max_batch_size": 32}}
    async with application(settings) as (client, _):
        for model, preset in ((QWEN, small), (MUSE, small), (QWEN, large)):
            result = await client.post(
                PRESETS, json={"id": model, **preset, "expected_options": None}
            )
            assert preset in result.json()["presets"]
        assert (await catalog(client))[QWEN]["options"] == {}
        active = {"id": QWEN, "options": options, "expected_options": {}}
        assert (await client.post(MODELS + "/save", json=active)).is_success
        stale_save = {**active, "options": {}}
        assert (await client.post(MODELS + "/save", json=stale_save)).status_code == 409
        update = {"id": QWEN, "name": small["name"], "options": {}, "expected_options": options}
        assert (await client.post(PRESETS, json=update)).is_success
        # A second tab must not silently save or delete over someone else's changes.
        assert (await client.post(PRESETS, json=update)).status_code == 409
        assert (
            await client.post(PRESETS, json={**update, "expected_options": None})
        ).status_code == 409
        stale = {"id": QWEN, "name": small["name"], "expected_options": options}
        assert (await client.post(PRESETS + "/delete", json=stale)).status_code == 409
        assert len((await catalog(client))[QWEN]["presets"]) == 2
    async with application(settings) as (client, _):
        deleted = await client.post(PRESETS + "/delete", json={**stale, "expected_options": {}})
        assert deleted.json()["presets"] == [large]
        models = await catalog(client)
        assert models[QWEN]["presets"] == [large] and models[QWEN]["options"] == options
        assert models[MUSE]["presets"] == [small] and models[MUSE]["options"] == {}


async def test_preset_validation_and_per_model_limit(settings: Settings) -> None:
    async with application(settings) as (client, _):
        base = {"id": QWEN, "name": "default", "options": {}}
        for name in ("", "   ", "x" * 49, "bad\nname", "bad\0name"):
            assert (await client.post(PRESETS, json={**base, "name": name})).status_code == 422
        for options in ({"max_batch_size": 0}, {"kv_cache_dtype": "fp8"}, {"path": "/tmp"}):
            assert (
                await client.post(PRESETS, json={**base, "options": options})
            ).status_code == 422
        assert not (await catalog(client))[QWEN]["presets"]
        for index in range(32):
            assert (await client.post(PRESETS, json={**base, "name": str(index)})).is_success
        assert (await client.post(PRESETS, json=base)).status_code == 422
        update = {**base, "name": "0", "options": {"max_batch_size": 2}}
        assert (await client.post(PRESETS, json=update)).is_success
        assert (await client.post(PRESETS, json={**base, "id": MUSE})).is_success
        assert len((await catalog(client))[QWEN]["presets"]) == 32


async def test_presets_and_previews_require_a_managed_session(settings: Settings) -> None:
    preset = {"id": QWEN, "name": "A"}
    routes = (
        (PRESETS, {**preset, "options": {}}),
        (PRESETS + "/delete", preset),
        (MODELS + "/preview", {"action": "start", "model_id": QWEN}),
    )
    async with application(settings, login=False) as (client, _):
        for path, payload in routes:
            assert (await client.post(path, json=payload)).status_code == 401
    settings.binary = None
    async with application(settings) as (client, _):
        for path, payload in routes:
            assert (await client.post(path, json=payload)).status_code == 409


@LIVE
async def test_launch_confirmation_tracks_process_and_target_options(settings: Settings) -> None:
    async with application(settings) as (client, _):
        old = await preview(client, "start")
        assert old["current"] is None and old["pid"] is None
        options = {"max_batch_size": 4}
        assert (
            await client.post(MODELS + "/save", json={"id": QWEN, "options": options})
        ).is_success
        await apply(client, "start", old, 409)
        assert (await client.get(MODELS)).json()["process"]["pid"] is None
        fresh = await preview(client, "start")
        assert fresh["next"]["max_batch_size"] == 4
        running = await apply(client, "start", fresh)
        switch = await preview(client, "switch", MUSE)
        assert settings.admin_key not in str(switch) and settings.api_key not in str(switch)
        assert (
            await client.post(MODELS + "/save", json={"id": MUSE, "options": options})
        ).is_success
        await apply(client, "switch", switch, 409)
        stop = await preview(client, "stop")
        assert stop["pid"] == running["pid"] and stop["next"] == {}
        await apply(client, "restart", stop, 409)
        replacement = await apply(client, "restart", await preview(client, "restart"))
        assert replacement["pid"] != stop["pid"]
        await apply(client, "stop", stop, 409)
        assert (await client.get(MODELS)).json()["process"]["pid"] == replacement["pid"]
        assert (await apply(client, "stop", await preview(client, "stop")))["state"] == "stopped"


@LIVE
async def test_restart_preview_keeps_overrides_only_for_the_selected_profile(
    settings: Settings,
) -> None:
    async with application(settings) as (client, _):
        await apply(client, "start", await preview(client, "start"))
        before = await preview(client, "restart")
        version = {"revision": before["revision"], "run_id": before["run_id"]}
        change = await client.post(
            "/api/config/validate", json={**version, "patch": {"temperature": 0.37}}
        )
        ticket = change.json()["ticket"]
        assert (await client.post("/api/config/reload", json={"ticket": ticket})).is_success
        await apply(client, "restart", before, 409)
        same = await preview(client, "restart")
        assert same["current"]["temperature"] == pytest.approx(0.37)
        assert same["next"]["temperature"] == pytest.approx(0.37)
        assert "temperature" in same["overrides"]
        # Naming a copy must not change the identity of the launch configuration.
        assert (
            await client.post(PRESETS, json={"id": QWEN, "name": "copy", "options": {}})
        ).is_success
        await apply(client, "restart", same)
        assert (await client.get("/api/config")).json()["settings"]["temperature"] == pytest.approx(
            0.37
        )
        new = {"id": QWEN, "options": {"max_batch_size": 4}}
        assert (await client.post(MODELS + "/save", json=new)).is_success
        changed = await preview(client, "restart")
        assert changed["current"]["temperature"] == pytest.approx(0.37)
        assert "temperature" in changed["current_overrides"]
        assert "temperature" not in changed["overrides"]
        await apply(client, "restart", changed)
        actual = (await client.get("/api/config")).json()["settings"]
        assert actual["temperature"] == pytest.approx(changed["next"]["temperature"])
        assert actual["max_batch_size"] == 4


@LIVE
async def test_readiness_progress_and_confirmation_without_admin(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.admin_key = ""
    async with application(settings) as (client, collector):
        entered, resume = threading.Event(), threading.Event()
        ready = collector.process._ready

        def paused(owner: dict[str, Any]) -> bool:
            entered.set()
            assert resume.wait(timeout=10)
            return ready(owner)

        monkeypatch.setattr(collector.process, "_ready", paused)
        plan = await preview(client, "start")
        task = asyncio.create_task(apply(client, "start", plan))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            status = (await client.get(MODELS)).json()["process"]
            assert status["progress"] == "checking_ready"
            assert status["elapsed_ms"] >= 0 and status["target_model_id"] == QWEN
        finally:
            resume.set()
            started = await task
        assert started["progress"] is None and started["elapsed_ms"] is None
        restart = await preview(client, "restart")
        assert restart["current"] is None and restart["revision"] is None
        stop = await preview(client, "stop")
        await apply(client, "restart", restart)
        await apply(client, "stop", stop, 409)
