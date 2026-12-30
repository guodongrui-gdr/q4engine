"""Exercise live monitoring and shutdown recovery over separate HTTP connections."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import socket
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from q4engine_console.app import create_app
from q4engine_console.auth import hash_password
from q4engine_console.collector import Collector
from q4engine_console.history import History
from q4engine_console.settings import Settings

ROOT = Path(__file__).resolve().parents[2]
SERVER = Path(
    os.environ.get("Q4_TEST_SERVE_BIN", ROOT / os.environ.get("Q4_BUILD_DIR", "build") / "q4_serve")
)
MODEL = "dry-run-qwen4"


@asynccontextmanager
async def console(settings: Settings) -> AsyncIterator[tuple[httpx.AsyncClient, Collector]]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", settings.port))
        origin = f"http://127.0.0.1:{settings.port}"
        app = create_app(settings)
        collector: Collector = app.state.collector
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                ws="none",
                log_config=None,
                access_log=False,
                proxy_headers=False,
                timeout_graceful_shutdown=3,
            )
        )
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            for _ in range(200):
                if server.started or task.done():
                    break
                await asyncio.sleep(0.025)
            assert server.started
            async with httpx.AsyncClient(
                base_url=origin, headers={"Origin": origin}, trust_env=False, timeout=10
            ) as browser:
                yield browser, collector
        finally:
            server.should_exit = True
            try:
                await asyncio.wait_for(task, 10)
            finally:
                if collector.process.status()["pid"]:
                    await asyncio.to_thread(collector.process.action, "stop")


@pytest.mark.skipif(not SERVER.is_file(), reason="Build q4_serve for the live SSE test")
async def test_external_stream_and_final_snapshot(
    tmp_path: Path,
    unused_tcp_port_factory: Callable[[], int],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    caplog.set_level(logging.INFO)
    password = secrets.token_hex()
    prompt, client_id = secrets.token_hex(), secrets.token_hex()
    settings = Settings(
        data_dir=tmp_path / "console",
        engine_url=f"http://127.0.0.1:{unused_tcp_port_factory()}",
        port=unused_tcp_port_factory(),
        password_hash=hash_password(password),
        api_key=secrets.token_hex(),
        admin_key=secrets.token_hex(),
        scrape_token=secrets.token_hex(),
        binary=SERVER,
        allow_dry_run=True,
        gpu_index=None,
        interval=60,
    )
    observed: list[str] = []
    # A small receive window lets the test hold a long stream open until shutdown.
    transport = httpx.AsyncHTTPTransport(
        trust_env=False, socket_options=[(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)]
    )
    async with (
        console(settings) as (browser, collector),
        httpx.AsyncClient(
            base_url=settings.engine_url,
            transport=transport,
            trust_env=False,
            headers={"Authorization": f"Bearer {settings.api_key}", "X-Request-Id": client_id},
            timeout=10,
        ) as external,
    ):
        (await browser.post("/api/login", json={"password": password})).raise_for_status()
        profile = {"id": MODEL, "options": {"shutdown_timeout_ms": 10, "max_kv_pages": 64}}
        (await browser.post("/api/models/save", json=profile)).raise_for_status()
        async with browser.stream("GET", "/api/events") as stream:
            stream.raise_for_status()
            assert stream.headers["content-type"].startswith("text/event-stream")
            lines = stream.aiter_lines()

            async def event(matches: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
                async for line in lines:
                    observed.append(line)
                    if line.startswith("data: "):
                        sample = json.loads(line[6:])
                        if matches(sample):
                            return sample
                pytest.fail("Monitoring stream closed prematurely")

            initial = await asyncio.wait_for(event(lambda _: True), 5)
            assert not initial["ready"]
            start = await browser.post(
                "/api/models/action", json={"action": "start", "model_id": MODEL}
            )
            start.raise_for_status()
            ready = await asyncio.wait_for(event(lambda s: s["ready"] and s["tracking"]), 10)
            assert ready["dry_run"] and ready["metrics"]["q4engine_dry_run"] == 1
            body = {"model": MODEL, "prompt": prompt, "top_k": 1, "max_tokens": 24}
            short = await external.post("/v1/completions", json=body)
            output = short.raise_for_status().json()["choices"][0]["text"]
            assert len(output) > 12
            long = {**body, "max_tokens": 500000, "stream": True}
            async with external.stream("POST", "/v1/completions", json=long) as generated:
                generated.raise_for_status()
                tokens = generated.aiter_lines()
                assert (await anext(tokens)).startswith("data:")
                # Sample once, well before the next 60-second poll.
                collector.wake.set()
                sample = await asyncio.wait_for(event(lambda s: bool(s["active"])), 5)
                assert sample["run_id"] == ready["run_id"]
                assert sample["last_completed"][0]["completion_tokens"] == 24
                (active,) = sample["active"]
                assert active["phase"] == "decode" and active["stream"]
                assert active["completion_tokens"] > 0 and active["ttft_ms"] >= 0
                # No further sample before stopping. The shutdown file must supply
                # both the terminal outcome and a request never seen in a live poll.
                invalid = await external.post("/v1/completions", json={"prompt": 123})
                assert invalid.status_code == 422
                assert await asyncio.to_thread(collector.history.cursor, ready["run_id"]) == 1
                stop = await browser.post("/api/models/action", json={"action": "stop"})
                stop.raise_for_status()
            stopped = await asyncio.wait_for(
                event(lambda s: s["process"]["state"] == "stopped" and s["phase"] == "idle"), 5
            )
            assert not stopped["active"] and not stopped["online"]
        for route in ("/api/history", "/api/runs", "/api/requests"):
            observed.append((await browser.get(route)).raise_for_status().text)
        result = json.loads(observed[-1])
        assert result["total"] == 3
        scrape = await browser.get(
            "/metrics", headers={"Authorization": f"Bearer {settings.scrape_token}"}
        )
        observed.append(scrape.raise_for_status().text)

    history = History(settings.data_dir / "history.sqlite3", settings.retention)
    assert history.cursor(ready["run_id"]) == 3
    assert history.requests() == result
    assert not list((settings.data_dir / "tails").glob("*.json"))
    rows = {row["phase"]: row for row in result["items"]}
    assert rows["completed"]["completion_tokens"] == 24
    assert rows["rejected"]["http_status"] == 422
    cancelled = rows["cancelled"]
    assert cancelled["request_id"] == active["request_id"]
    assert cancelled["http_status"] == 200 and cancelled["ttft_ms"] == active["ttft_ms"]
    assert cancelled["completion_tokens"] >= active["completion_tokens"]
    recorded = "\n".join([*observed, caplog.text]).encode()
    for path in settings.data_dir.rglob("*"):
        if path.is_file():
            recorded += path.read_bytes()
    for value in (
        prompt,
        output,
        client_id,
        password,
        settings.api_key,
        settings.admin_key,
        settings.scrape_token,
    ):
        assert value.encode() not in recorded
