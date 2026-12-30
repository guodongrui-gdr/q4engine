"""Prometheus compatibility, including an optional isolated local end-to-end test."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from q4engine_console import prometheus
from q4engine_console.app import create_app
from q4engine_console.auth import hash_password
from q4engine_console.metrics import now_ms
from q4engine_console.settings import Settings

ENGINE = Path(os.environ.get("Q4_TEST_SERVE_BIN", Path(__file__).parents[2] / "build/q4_serve"))
PROMETHEUS = os.environ.get("Q4_TEST_PROMETHEUS_BIN") or shutil.which("prometheus")
UPTIME = "q4engine_uptime_seconds"
DECODE = "q4engine_backend_decode_tokens_total"


def matrix(*series: tuple[str, list[list[Any]]]) -> dict[str, Any]:
    return {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [
                {"metric": {"__name__": name, "instance": "local"}, "values": values}
                for name, values in series
            ],
        },
    }


def test_collapse_duplicate_evaluations_and_break_at_resets() -> None:
    data = matrix(
        (
            UPTIME,
            [[0, "100"], [1, "100"], [2, "100"], [3, "100"], [4, "104"], [5, "0.1"], [9, "4.1"]],
        ),
        (DECODE, [[0, "10"], [1, "10"], [2, "10"], [3, "10"], [4, "50"], [5, "4"], [9, "84"]]),
        ("unrelated", [[5, "123"]]),
    )
    view = prometheus.parse_series(data, 1)
    assert view["source"] == "prometheus" and not view["fallback"]
    assert [point["ts"] for point in view["points"]] == [0, 4000, 5000, 9000]
    assert [point["rates"]["decode_tps"] for point in view["points"]] == [None, 10, None, None]
    assert "unrelated" not in str(view)
    assert view["earliest_ms"] == 0 and view["latest_ms"] == 9000


def test_reject_ambiguous_or_empty_series() -> None:
    value = [[0, "1"]]
    for invalid in (
        matrix(),
        matrix((DECODE, [[0, "NaN"]])),
        matrix((DECODE, value), (DECODE, value)),
        {"status": "error"},
    ):
        with pytest.raises(ValueError):
            prometheus.parse_series(invalid, 1)
    with pytest.raises(ValueError, match="Ambiguous"):
        prometheus.parse_series(matrix((DECODE, value)), 1, instance="another")


def test_exposition_has_no_request_labels_or_text() -> None:
    snapshot = {
        "process": {"managed": True, "state": "loading", "model_id": "PRIVATE_MODEL"},
        "ready": False,
        "tracking": False,
        "last_ok_ms": None,
        "alerts": ["history_error"],
        "active": [{"request_id": "PRIVATE_REQUEST"}],
    }
    text = prometheus.exposition(snapshot, 12)
    assert "PRIVATE" not in text and "{" not in text
    assert "q4console_process_changing 1\n" in text and "q4console_history_write_error 1\n" in text
    assert "q4console_last_sample_age_seconds NaN\n" in text
    assert (
        "# TYPE q4console_lost_requests_total counter\nq4console_lost_requests_total 12\n" in text
    )
    assert text.count("# HELP ") == text.count("# TYPE ")


async def test_history_fallback_and_query_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance = 'test target",job="another'
    cfg = Settings(
        data_dir=tmp_path / "state",
        password_hash=hash_password("local-test"),
        gpu_index=None,
        prometheus_url="http://127.0.0.1:12345/prom",
        prometheus_instance=instance,
        prometheus_token="query-only",
    )
    app = create_app(cfg)
    history = app.state.collector.history
    history.sample(
        {
            "ts": now_ms() - 500,
            "run_id": "saved",
            "model_id": "test",
            "metrics": {UPTIME: 100},
            "gpu": None,
        },
        {},
    )
    seen: list[httpx.Request] = []
    replies = [
        httpx.Response(401),
        httpx.Response(302, headers={"Location": "http://127.0.0.1:12345/unexpected"}),
        httpx.Response(200, json=[]),
        httpx.Response(200, json=matrix()),
        httpx.Response(200, content=b"x" * 256),
    ]

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return replies.pop(0)

    origin = f"http://127.0.0.1:{cfg.port}"
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=origin, headers={"Origin": origin}
        ) as client:
            monkeypatch.setattr(
                httpx,
                "AsyncClient",
                partial(httpx.AsyncClient, transport=httpx.MockTransport(answer)),
            )
            monkeypatch.setattr(prometheus, "_MAX_RESPONSE_BYTES", 128)
            assert (await client.get("/metrics")).status_code == 404
            (await client.post("/api/login", json={"password": "local-test"})).raise_for_status()
            for suffix in ("&run_id=saved", "&model_id=test"):
                local = (await client.get("/api/history?source=prometheus" + suffix)).json()
                assert local["fallback"] and local["source"] == "sqlite"
            assert not seen
            for _ in range(len(replies)):
                result = (
                    (await client.get("/api/history?source=prometheus")).raise_for_status().json()
                )
                assert result["fallback"] and result["source"] == "sqlite"
                assert result["points"][0]["run_id"] == "saved"
            assert len(seen) == 5 and not replies
            for request in seen:
                assert request.url.path == "/prom/api/v1/query_range"
                assert request.headers.get("Authorization") == "Bearer query-only"
                assert request.url.params["query"].endswith(
                    "instance=" + json.dumps(instance) + "}"
                )
    finally:
        await app.state.collector.engine.client.aclose()


@pytest.mark.skipif(
    not PROMETHEUS or not ENGINE.is_file(), reason="Requires Prometheus and q4_serve"
)
def test_live_scrape_and_outage(tmp_path: Path, unused_tcp_port_factory: Callable[[], int]) -> None:
    """Set Q4_TEST_PROMETHEUS_BIN to test a local binary outside PATH."""
    assert PROMETHEUS
    engine = f"127.0.0.1:{unused_tcp_port_factory()}"
    port = unused_tcp_port_factory()
    console = f"127.0.0.1:{port}"
    remote = f"127.0.0.1:{unused_tcp_port_factory()}"
    settings = Settings(
        data_dir=tmp_path / "state",
        engine_url=f"http://{engine}",
        port=port,
        binary=ENGINE,
        allow_dry_run=True,
        api_key=secrets.token_hex(),
        admin_key=secrets.token_hex(),
        password_hash=hash_password("local-test"),
        gpu_index=None,
        interval=0.5,
        prometheus_url=f"http://{remote}",
        prometheus_instance=engine,
        scrape_token=secrets.token_hex(),
    )
    config = {
        "global": {"scrape_interval": "1s", "scrape_timeout": "750ms"},
        "scrape_configs": [
            {
                "job_name": job,
                "static_configs": [{"targets": [target]}],
                "authorization": {"credentials": token},
            }
            for job, target, token in (
                ("engine", engine, settings.api_key),
                ("console", console, settings.scrape_token),
            )
        ],
    }
    config_file = tmp_path / "prometheus.yml"
    config_file.write_text(json.dumps(config))
    app = create_app(settings)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            ws="none",
            log_level="error",
            access_log=False,
            proxy_headers=False,
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    proc = None
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started
        origin = f"http://{console}"
        with (
            httpx.Client(base_url=origin, headers={"Origin": origin}, trust_env=False) as client,
            httpx.Client(base_url=settings.prometheus_url, trust_env=False) as prom,
        ):
            assert client.get("/metrics").status_code == 401
            assert (
                client.get(
                    "/metrics", headers={"Authorization": "Bearer " + settings.api_key}
                ).status_code
                == 401
            )
            client.post("/api/login", json={"password": "local-test"}).raise_for_status()
            client.post(
                "/api/models/action", json={"action": "start", "model_id": "dry-run-qwen4"}
            ).raise_for_status()
            start = now_ms()
            proc = subprocess.Popen(
                [
                    str(Path(PROMETHEUS).resolve()),
                    f"--config.file={config_file}",
                    f"--storage.tsdb.path={tmp_path / 'db'}",
                    f"--web.listen-address={remote}",
                    "--log.level=error",
                ],
                env={"GOMAXPROCS": "2", "PATH": "/usr/bin:/bin"},
                cwd=tmp_path,
            )
            for _ in range(100):
                assert proc.poll() is None
                try:
                    targets = (
                        prom.get("/api/v1/targets")
                        .raise_for_status()
                        .json()["data"]["activeTargets"]
                    )
                    if len(targets) == 2 and all(t["health"] == "up" for t in targets):
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.2)
            else:
                pytest.fail("Both authenticated scrape targets must be healthy")
            metric = prom.get("/api/v1/query", params={"query": "q4console_engine_ready"}).json()
            assert metric["data"]["result"][0]["value"][1] == "1"
            client.post(
                "/api/chat",
                json={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8},
            ).raise_for_status()
            params = {"source": "prometheus", "start_ms": str(start)}
            for _ in range(30):
                data = client.get("/api/history", params=params).raise_for_status().json()
                if data["source"] == "prometheus" and any(
                    (point["rates"]["decode_tps"] or 0) > 0 for point in data["points"]
                ):
                    break
                time.sleep(0.2)
            else:
                pytest.fail("Prometheus did not record decode activity")
            assert not data["fallback"] and data["points"][-1]["metrics"][DECODE] >= 8
            proc.terminate()
            proc.wait(timeout=10)
            local = client.get("/api/history", params=params).raise_for_status().json()
            assert local["source"] == "sqlite" and local["fallback"] and local["points"]
            client.post("/api/models/action", json={"action": "stop"}).raise_for_status()
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
        process = app.state.collector.process
        if process.status()["pid"]:
            process.action("stop")
        server.should_exit = True
        thread.join(timeout=5)
