"""Offline unit tests for scripts/vllm_parity_bench.py (0 GPU)."""

from __future__ import annotations

import http.server
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from scripts import vllm_parity_bench as parity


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


def test_arg_parser() -> None:
    parser = parity.build_arg_parser()
    args = parser.parse_args(["--ref-url", "http://127.0.0.1:31005", "--concurrency", "1, 4"])
    assert args.concurrency == [1, 4]
    assert args.q4_url == "http://127.0.0.1:30099"

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--ref-url", "http://127.0.0.1:31005", "--concurrency", "0"])
    assert exc.value.code == 2

    any_port = parser.parse_args(
        ["--q4-url", "http://127.0.0.1:30099", "--ref-url", "http://127.0.0.1:31005"]
    )
    assert any_port.q4_url == "http://127.0.0.1:30099"


def test_text_metrics_and_normalize_tool_calls() -> None:
    assert parity.common_prefix_ratio("", "") == 1.0
    assert parity.common_prefix_ratio("abcdef", "abcxyz") == pytest.approx(0.5)
    assert parity.similarity_ratio("", "") == 1.0
    assert parity.similarity_ratio("abc", "abc") == 1.0
    assert parity.summarize([1.0, 2.0, 3.0, 4.0]) == {
        "p50": 2.5,
        "p95": 3.85,
        "p99": 3.97,
        "mean": 2.5,
    }
    normalized = parity.normalize_tool_calls(
        [
            {"function": {"name": "ok_fn", "arguments": '{"a": 1}'}},
            {"function": {"name": "bad_fn", "arguments": "{oops"}},
            {"function": {"name": "list_fn", "arguments": "[1, 2]"}},
        ]
    )
    assert normalized == [
        {"name": "ok_fn", "valid_json": True, "arguments": {"a": 1}},
        {"name": "bad_fn", "valid_json": False, "arguments": "{oops"},
        {"name": "list_fn", "valid_json": False, "arguments": [1, 2]},
    ]


def test_model_discovery_failure_raises_explicitly(capsys: pytest.CaptureFixture[str]) -> None:
    class FailingModelsHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"unavailable")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with mock_http_server(FailingModelsHandler) as url:
        with pytest.raises(RuntimeError, match="Failed to discover model") as exc_info:
            parity.OpenAIClient(url)
        assert "Qwen4-35B-A3B-FP8" not in str(exc_info.value)
        err = capsys.readouterr().err
        assert "Failed to discover model" in err
        assert "Qwen4-35B-A3B-FP8" not in err


def test_openai_client_sync_and_sse_streaming_with_tool_calls() -> None:
    class MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "parity-mock"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if not req.get("stream"):
                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "410",
                                    "reasoning_content": "17*23=391; +19=410",
                                    "tool_calls": [
                                        {
                                            "id": "call_sync",
                                            "type": "function",
                                            "function": {
                                                "name": "get_weather",
                                                "arguments": '{"city":"Tokyo","unit":"celsius"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            events = [
                {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
                {"choices": [{"delta": {"content": "ok"}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_stream",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": '{"city":'},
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
                                        "function": {"arguments": '"Tokyo","unit":"celsius"}'},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 4}},
            ]
            payload = (
                "".join(f"data: {json.dumps(ev)}\n\n" for ev in events) + "data: [DONE]\n\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with mock_http_server(MockOpenAIHandler) as url:
        client = parity.OpenAIClient(url, timeout=10.0)
        assert client.model == "parity-mock"

        sync_res = client.call("/v1/chat/completions", {"messages": []}, stream=False)
        assert sync_res.ok
        assert sync_res.text == "410"
        assert sync_res.reasoning_text == "17*23=391; +19=410"
        assert sync_res.prompt_tokens == 12
        assert sync_res.completion_tokens == 6
        assert sync_res.finish_reason == "tool_calls"
        assert len(sync_res.tool_calls) == 1

        stream_res = client.call("/v1/chat/completions", {"messages": []}, stream=True)
        assert stream_res.ok
        assert stream_res.text == "ok"
        assert stream_res.reasoning_text == "thinking"
        assert stream_res.prompt_tokens == 12
        assert stream_res.completion_tokens == 4
        assert stream_res.finish_reason == "tool_calls"
        assert stream_res.tool_calls == [
            {
                "id": "call_stream",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Tokyo","unit":"celsius"}'},
            }
        ]


def test_format_markdown_report_and_main_end_to_end(tmp_path) -> None:
    class EchoHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps({"data": [{"id": "echo-model"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            is_tool = bool(req.get("tools"))
            if req.get("stream"):
                if is_tool:
                    events = [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "c1",
                                                "type": "function",
                                                "function": {
                                                    "name": req["tools"][0]["function"]["name"],
                                                    "arguments": '{"city":"Tokyo"}',
                                                },
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ]
                        },
                        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}},
                    ]
                else:
                    events = [
                        {"choices": [{"delta": {"content": "hi"}}]},
                        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
                    ]
                payload = (
                    "".join(f"data: {json.dumps(ev)}\n\n" for ev in events) + "data: [DONE]\n\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if is_tool:
                msg: dict[str, Any] = {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": req["tools"][0]["function"]["name"],
                                "arguments": '{"city":"Tokyo"}',
                            },
                        }
                    ],
                }
                finish = "tool_calls"
            else:
                msg = {"content": "same output"}
                finish = "stop"
            choice: dict[str, Any] = (
                {"text": "same output", "finish_reason": "stop"}
                if self.path == "/v1/completions"
                else {"message": msg, "finish_reason": finish}
            )
            body = json.dumps(
                {
                    "choices": [choice],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    json_out = tmp_path / "parity.json"
    md_out = tmp_path / "parity.md"
    with mock_http_server(EchoHandler) as url:
        rc = parity.main(
            [
                "--q4-url",
                url,
                "--ref-url",
                url,
                "--concurrency",
                "1,2",
                "--requests-per-level",
                "2",
                "--max-tokens",
                "8",
                "--min-similarity",
                "1.0",
                "--min-tool-parity",
                "1.0",
                "--json-out",
                str(json_out),
                "--markdown-out",
                str(md_out),
            ]
        )
    assert rc == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["summary"]["avg_similarity"] == 1.0
    assert report["summary"]["exact_match_rate"] == 1.0
    assert report["summary"]["tool_parity_rate"] == 1.0
    assert report["summary"]["total_request_errors"] == 0
    assert set(report["throughput"]["q4"].keys()) == {"B1", "B2"}
    md_text = md_out.read_text(encoding="utf-8")
    assert "# Q4Engine vs Reference Parity & Performance Report" in md_text
    assert "| B1 |" in md_text
