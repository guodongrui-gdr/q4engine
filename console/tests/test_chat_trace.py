"""Check chat correlation through the Console and a CPU-only engine."""

from __future__ import annotations

import asyncio
import json
import re
import secrets
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from test_streams import MODEL, SERVER, console

from q4engine_console.auth import hash_password
from q4engine_console.settings import Settings


@pytest.mark.skipif(not SERVER.is_file(), reason="Build q4_serve for the chat trace test")
async def test_run_scoped_trace_grant_and_console_chat(
    tmp_path: Path, unused_tcp_port_factory: Callable[[], int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    password = secrets.token_hex()
    settings = Settings(
        data_dir=tmp_path / "console",
        engine_url=f"http://127.0.0.1:{unused_tcp_port_factory()}",
        port=unused_tcp_port_factory(),
        password_hash=hash_password(password),
        api_key=secrets.token_hex(),
        admin_key=secrets.token_hex(),
        binary=SERVER,
        allow_dry_run=True,
        gpu_index=None,
        interval=0.25,
    )
    api = {"Authorization": f"Bearer {settings.api_key}"}
    admin = {"Authorization": f"Bearer {settings.admin_key}"}
    async with (
        console(settings) as (browser, _),
        httpx.AsyncClient(base_url=settings.engine_url, trust_env=False) as engine,
    ):
        (await browser.post("/api/login", json={"password": password})).raise_for_status()
        start = await browser.post(
            "/api/models/action", json={"action": "start", "model_id": MODEL}
        )
        start.raise_for_status()
        for _ in range(100):
            snapshot = (await browser.get("/api/snapshot")).raise_for_status().json()
            if snapshot["ready"] and snapshot["tracking"]:
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail("CPU simulation did not reach the ready state")

        models = (await engine.get("/v1/models", headers=api)).raise_for_status().json()
        assert snapshot["max_model_len"] == models["data"][0]["max_model_len"] > 0
        path = "/admin/requests"
        grant_header = "X-Q4-Trace-Grant"
        for headers in ({}, api):
            denied = await engine.get(path, headers=headers)
            assert denied.status_code == 401 and grant_header not in denied.headers
        issued = await engine.get(path, headers=admin)
        grant = issued.raise_for_status().headers[grant_header]
        assert re.fullmatch("[0-9a-f]{32}", grant)
        assert grant not in issued.text and grant not in json.dumps(snapshot)

        messages = [{"role": "user", "content": "Check the request timeline"}]
        body = {"messages": messages, "model": MODEL, "stream": True, "max_tokens": 3}
        run, request = "X-Q4-Run-Id", "X-Q4-Request-Id"
        denied = await engine.post("/v1/chat/completions", headers={grant_header: grant}, json=body)
        assert (
            denied.status_code == 401
            and run not in denied.headers
            and request not in denied.headers
        )
        auth = {**api, "X-Request-Id": "caller-supplied"}
        direct = await engine.post(
            "/v1/chat/completions", headers={**auth, grant_header: grant}, json=body
        )
        assert direct.raise_for_status().headers[run] == snapshot["run_id"]
        assert direct.headers[request].isdigit()
        assert grant not in direct.text and grant_header not in direct.headers
        for extra in ({grant_header: secrets.token_hex(16)}, {}):
            ordinary = await engine.post(
                "/v1/chat/completions", headers={**auth, **extra}, json=body
            )
            assert ordinary.raise_for_status().text.endswith("data: [DONE]\n\n")
            assert run not in ordinary.headers and request not in ordinary.headers

        chat = await browser.post("/api/chat", json={"messages": messages, "max_tokens": 5})
        assert chat.raise_for_status().headers[run] == direct.headers[run]
        assert grant_header not in chat.headers and grant not in chat.text
        assert chat.headers[request] != direct.headers[request]
        # The final SSE chunk may arrive before the engine retires its trace.
        for _ in range(100):
            result = await browser.get(
                "/api/requests",
                params={"run_id": chat.headers[run], "request_id": chat.headers[request]},
            )
            if result.raise_for_status().json()["total"]:
                break
            await asyncio.sleep(0.05)
        assert result.json()["items"][0]["completion_tokens"] == 5
        assert grant not in result.text and grant_header not in result.headers
        traces = (await engine.get(path, headers=admin)).raise_for_status()
        assert grant not in traces.text and "caller-supplied" not in traces.text
        assert traces.headers[grant_header] == grant
        page = traces.json()
        assert page["run_id"] == chat.headers[run]
        counts = {row["request_id"]: row["completion_tokens"] for row in page["completed"]}
        assert counts[int(direct.headers[request])] == 3
        assert counts[int(chat.headers[request])] == 5
