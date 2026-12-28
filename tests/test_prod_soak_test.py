"""Offline unit tests for scripts/_common.py and scripts/prod_soak_test.py (0 GPU)."""

from __future__ import annotations

import argparse
import http.server
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from scripts import _common as common
from scripts import prod_soak_test as soak


@contextmanager
def mock_http_server(handler_cls: type[http.server.BaseHTTPRequestHandler]) -> Iterator[str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# scripts/_common.py
# ---------------------------------------------------------------------------


def test_percentile_cases() -> None:
    assert common.percentile([], 50.0) is None
    assert common.percentile([42.0], 99.0) == 42.0
    assert common.percentile([10.0, 20.0, 30.0, 40.0], 0.0) == 10.0
    assert common.percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    assert common.percentile([10.0, 20.0, 30.0, 40.0], 100.0) == 40.0
    assert common.percentile([40.0, 10.0, 30.0, 20.0], 25.0) == 17.5


def test_summarize_latencies() -> None:
    assert common.summarize_latencies([]) == {
        "count": 0,
        "min": None,
        "p50": None,
        "p95": None,
        "p99": None,
        "max": None,
        "mean": None,
    }
    assert common.summarize_latencies([], include_bounds=False) == {
        "p50": None,
        "p95": None,
        "p99": None,
        "mean": None,
    }
    summary = common.summarize_latencies([1.0, 2.0, 3.0, 4.0], digits=2)
    assert summary == {
        "count": 4,
        "min": 1.0,
        "p50": 2.5,
        "p95": 3.85,
        "p99": 3.97,
        "max": 4.0,
        "mean": 2.5,
    }
    no_bounds = common.summarize_latencies([1.0, 2.0, 3.0, 4.0], digits=2, include_bounds=False)
    assert no_bounds == {"p50": 2.5, "p95": 3.85, "p99": 3.97, "mean": 2.5}


def test_parse_int_list() -> None:
    assert common.parse_int_list("1, 4,8") == [1, 4, 8]
    for bad in ("", " , ", "0", "-1,2"):
        with pytest.raises(argparse.ArgumentTypeError):
            common.parse_int_list(bad)
    with pytest.raises(ValueError):
        common.parse_int_list("1,abc")


def test_url_port() -> None:
    assert common.url_port("http://127.0.0.1:31004/v1") == 31004
    assert common.url_port("https://example.invalid/v1") == 443
    assert common.url_port("http://[::1]:30099") == 30099


def test_parse_sse_data_line() -> None:
    assert common.parse_sse_data_line(b"\n") is None
    assert common.parse_sse_data_line(b": keepalive\n") is None
    assert common.parse_sse_data_line(b"event: message\n") is None
    assert common.parse_sse_data_line(b"data: [DONE]\r\n") == "[DONE]"
    assert common.parse_sse_data_line(b'data:{"ok":true}\n') == '{"ok":true}'
    assert common.parse_sse_data_line(b"data: \xff\n", errors="replace") == "\ufffd"


def test_accumulate_sse_tool_call_deltas() -> None:
    tool_map: dict[int, dict[str, Any]] = {}
    common.accumulate_sse_tool_call_deltas(
        tool_map,
        [
            "ignore-non-dict",
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_", "arguments": '{"city":'},
            },
        ],
    )
    common.accumulate_sse_tool_call_deltas(
        tool_map,
        [
            {
                "index": 0,
                "function": {"name": "weather", "arguments": '"Tokyo"}'},
            },
            {
                "index": 1,
                "id": "call_2",
                "function": {"name": "ping", "arguments": "{}"},
            },
        ],
    )
    assert tool_map == {
        0: {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
        },
        1: {
            "id": "call_2",
            "type": "function",
            "function": {"name": "ping", "arguments": "{}"},
        },
    }


# ---------------------------------------------------------------------------
# scripts/prod_soak_test.py parsing, validation & safety
# ---------------------------------------------------------------------------


def test_parse_prometheus_metrics_and_raw_response() -> None:
    text = """
# HELP q4engine_requests_active Active requests
# TYPE q4engine_requests_active gauge
q4engine_requests_active 3
q4engine_kv_pages_used{tier="hbm"} 12
q4engine_kv_pages_used{tier="host"} 8
bad line without number
"""
    metrics = soak.parse_prometheus_metrics(text)
    assert metrics["q4engine_requests_active"] == 3.0
    assert metrics['q4engine_kv_pages_used{tier="hbm"}'] == 12.0
    assert metrics['q4engine_kv_pages_used{tier="host"}'] == 8.0
    assert metrics["q4engine_kv_pages_used"] == 20.0
    assert soak.metric_first(metrics, "missing", "q4engine_requests_active") == 3.0
    assert soak.metric_first(metrics, "missing") is None

    status, hdrs, body = soak.parse_raw_http_response(
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-Test: val\r\n\r\n{\"ok\":1}"
    )
    assert status == 200
    assert hdrs["content-type"] == "application/json"
    assert hdrs["x-test"] == "val"
    assert body == b'{"ok":1}'
    assert soak.parse_raw_http_response(b"") == (0, {}, b"")


def test_validate_tool_calls_payload() -> None:
    ok, msg = soak.validate_tool_calls_payload(
        [{"id": "call_1", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}]
    )
    assert ok and msg == "ok"

    bad_cases = [
        (["not-a-dict"], "not an object"),
        ([{"function": {"name": "f", "arguments": "{}"}}], "missing id"),
        ([{"id": "1", "function": {"arguments": "{}"}}], "missing function.name"),
        ([{"id": "1", "function": {"name": "f", "arguments": {}}}], "not a string"),
        ([{"id": "1", "function": {"name": "f", "arguments": "[1,2]"}}], "JSON is not an object"),
        ([{"id": "1", "function": {"name": "f", "arguments": "{bad"}}], "invalid JSON"),
    ]
    for payload, expected in bad_cases:
        ok, msg = soak.validate_tool_calls_payload(payload)  # type: ignore[arg-type]
        assert not ok
        assert expected in msg


def test_main_refuses_bad_mixed_tokens(capsys: pytest.CaptureFixture[str]) -> None:
    args = soak.build_arg_parser().parse_args(["--url", "http://127.0.0.1:30099"])
    assert args.url == "http://127.0.0.1:30099"

    assert soak.main(["--mixed-long-tokens", "0"]) == 2
    assert "positive integer" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Mock HTTP server integration tests (ephemeral port 0)
# ---------------------------------------------------------------------------


def test_discover_model_and_failure_never_silently_falls_back(capsys: pytest.CaptureFixture[str]) -> None:
    class OkHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "mock-model-v1"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    class EmptyModelsHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps({"data": []}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    class ErrorModelsHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"boom")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with mock_http_server(OkHandler) as url:
        args = soak.build_arg_parser().parse_args(["--url", url])
        harness = soak.ProdSoakHarness(args)
        harness.discover_model()
        assert harness.model == "mock-model-v1"

    for handler_cls in (EmptyModelsHandler, ErrorModelsHandler):
        with mock_http_server(handler_cls) as url:
            args = soak.build_arg_parser().parse_args(["--url", url])
            harness = soak.ProdSoakHarness(args)
            with pytest.raises(RuntimeError, match="Failed to discover model") as exc_info:
                harness.discover_model()
            assert "Qwen4-35B-A3B-FP8" not in str(exc_info.value)
            err = capsys.readouterr().err
            assert "Failed to discover model" in err
            assert "Qwen4-35B-A3B-FP8" not in err


def test_http_client_sse_streaming_and_tool_calls() -> None:
    class StreamHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            assert req.get("stream") is True
            events = [
                {"choices": [{"delta": {"reasoning_content": "plan "}}]},
                {"choices": [{"delta": {"content": "Hel"}}]},
                {"choices": [{"delta": {"content": "lo"}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "get_", "arguments": '{"city":'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"name": "weather", "arguments": '"Paris"}'},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            ]
            payload = (
                ": keepalive\n"
                + "".join(f"data: {json.dumps(ev)}\n\n" for ev in events)
                + "data: [DONE]\n\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with mock_http_server(StreamHandler) as url:
        client = soak.HttpClient(url, timeout=10.0)
        res = client.infer("/v1/chat/completions", {"model": "m", "messages": [], "stream": True})

    assert res.ok
    assert res.status_code == 200
    assert res.text == "Hello"
    assert res.reasoning_text == "plan "
    assert res.finish_reason == "tool_calls"
    assert res.saw_done is True
    assert res.saw_usage_chunk is True
    assert res.prompt_tokens == 10
    assert res.completion_tokens == 5
    assert res.total_tokens == 15
    assert res.chunk_count == 5
    assert res.ttft_ms is not None and res.tpot_ms is not None
    assert res.tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
        }
    ]
