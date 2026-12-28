#!/usr/bin/env python3
"""Zero-dependency quickstart example for the Q4Engine Python SDK.

Recommended installation:
    pip install -e .

Usage:
    # Run against a live q4_serve instance:
    python3 examples/q4_sdk_quickstart.py --url http://127.0.0.1:31004 [--api-key KEY]

    # Run self-contained CI smoke verification using an in-process mock server:
    python3 examples/q4_sdk_quickstart.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Fallback for running directly from a repo checkout before `pip install -e .`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from q4engine_client import (  # noqa: E402
    ChatCompletionResponse,
    ChatCompletionStream,
    Q4EngineClient,
    Q4EngineError,
)


def _run_demo(
    url: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = 30.0,
    verify_assertions: bool = False,
) -> int:
    with Q4EngineClient(
        url,
        api_key=api_key,
        default_model=model,
        timeout=timeout,
    ) as client:
        # 1. /health probe + wait_until_ready (polls /ready)
        health = client.health()
        print(f"[1/6] /health -> ok={health.ok} status={health.status!r} http={health.status_code}")
        ready = client.wait_until_ready(timeout=min(timeout, 10.0), poll_interval=0.1)
        print(f"      wait_until_ready -> ok={ready.ok} model={ready.model!r}")
        if verify_assertions:
            assert health.ok and ready.ok

        # 2. Synchronous chat completion with explicit X-Request-Id
        req_id = "quickstart-sync-001"
        sync_resp = client.chat_completions(
            [{"role": "user", "content": "Reply in one short sentence."}],
            max_tokens=64,
            temperature=0.0,
            request_id=req_id,
        )
        assert isinstance(sync_resp, ChatCompletionResponse)
        print(
            f"[2/6] sync chat -> request_id={sync_resp.request_id!r} "
            f"finish={sync_resp.finish_reason!r} content={sync_resp.content!r}"
        )
        if verify_assertions:
            assert sync_resp.request_id == req_id
            assert sync_resp.content

        # 3. Streaming SSE with <think>...</think> separation + include_usage
        stream_obj = client.chat_completions(
            [{"role": "user", "content": "Compute 6 * 7 step by step."}],
            max_tokens=128,
            stream=True,
            include_usage=True,
            parse_think_tags=True,
            request_id="quickstart-stream-001",
        )
        assert isinstance(stream_obj, ChatCompletionStream)
        with stream_obj as stream:
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            for chunk in stream:
                if chunk.reasoning_content:
                    reasoning_parts.append(chunk.reasoning_content)
                if chunk.content:
                    content_parts.append(chunk.content)
            reasoning_text = "".join(reasoning_parts)
            answer_text = "".join(content_parts)
            usage = stream.usage
        print(
            f"[3/6] stream SSE -> reasoning={reasoning_text!r} "
            f"content={answer_text!r} usage={usage}"
        )
        if verify_assertions:
            assert reasoning_text == "Multiply 6 by 7."
            assert answer_text == "The answer is 42."
            assert usage is not None and usage.total_tokens == 24

        # 4. Tool-call parsing
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        tool_resp = client.chat_completions(
            [{"role": "user", "content": "What is the weather in Tokyo?"}],
            tools=tools,
            tool_choice="auto",
            max_tokens=64,
            request_id="quickstart-tools-001",
        )
        assert isinstance(tool_resp, ChatCompletionResponse)
        parsed_tools = [
            (tc.id, tc.function.name, tc.function.parsed_arguments())
            for tc in tool_resp.tool_calls
        ]
        print(f"[4/6] tool calls -> finish={tool_resp.finish_reason!r} calls={parsed_tools}")
        if verify_assertions:
            assert tool_resp.finish_reason == "tool_calls"
            assert parsed_tools == [("call_1", "get_weather", {"city": "Tokyo"})]

        # 5. Structured JSON output via response_format={"type": "json_object"}
        json_resp = client.chat_completions(
            [{"role": "user", "content": "Return JSON with keys ok and value."}],
            response_format={"type": "json_object"},
            max_tokens=64,
            request_id="quickstart-json-001",
        )
        assert isinstance(json_resp, ChatCompletionResponse)
        parsed_json: Any = None
        if json_resp.content:
            try:
                parsed_json = json.loads(json_resp.content)
            except json.JSONDecodeError:
                parsed_json = None
        print(
            f"[5/6] response_format=json_object -> raw={json_resp.content!r} parsed={parsed_json!r}"
        )
        if verify_assertions:
            assert parsed_json == {"ok": True, "value": 42}

        # 6. /metrics Prometheus scraping
        snap = client.metrics(request_id="quickstart-metrics-001")
        req_total = snap.get("q4engine_requests_total")
        sample_count = len(snap.samples)
        print(
            f"[6/6] /metrics -> samples={sample_count} "
            f"q4engine_requests_total={req_total}"
        )
        if verify_assertions:
            assert req_total is not None and req_total >= 1.0
            assert snap.get("q4engine_mtp_accept_rate") == 0.875

    return 0


class _SelfTestState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ready_calls = 0
        self.api_key = "quickstart-test-key"


class _SelfTestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    @property
    def state(self) -> _SelfTestState:
        return self.server.state  # type: ignore[attr-defined]

    def _req_id(self) -> str:
        return self.headers.get("X-Request-Id") or "mock-auto-id"

    def _send_json(self, status: int, payload: dict[str, Any], req_id: str) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Request-Id", req_id)
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _check_auth(self, req_id: str) -> bool:
        expected = f"Bearer {self.state.api_key}"
        if self.headers.get("Authorization") == expected:
            return True
        self._send_json(
            401,
            {"error": {"message": "unauthorized", "type": "authentication_error", "code": 401}},
            req_id,
        )
        return False

    def do_GET(self) -> None:  # noqa: N802
        req_id = self._req_id()
        if self.path == "/health":
            self._send_json(
                200,
                {"status": "ok", "ready": True, "model": "mock-qwen4"},
                req_id,
            )
            return
        if self.path == "/ready":
            with self.state.lock:
                self.state.ready_calls += 1
                is_ready = self.state.ready_calls >= 2
            self._send_json(
                200 if is_ready else 503,
                {
                    "status": "ready" if is_ready else "warming_up",
                    "ready": is_ready,
                    "shutting_down": False,
                    "model": "mock-qwen4",
                },
                req_id,
            )
            return
        if not self._check_auth(req_id):
            return
        if self.path == "/metrics":
            body = (
                b"# HELP q4engine_requests_total Total requests.\n"
                b"# TYPE q4engine_requests_total counter\n"
                b"q4engine_requests_total 6\n"
                b"# HELP q4engine_mtp_accept_rate MTP accept ratio.\n"
                b"# TYPE q4engine_mtp_accept_rate gauge\n"
                b"q4engine_mtp_accept_rate 0.875\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", req_id)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return
        self._send_json(404, {"error": {"message": "not found"}}, req_id)

    def do_POST(self) -> None:  # noqa: N802
        req_id = self._req_id()
        if not self._check_auth(req_id):
            return
        length = int(self.headers.get("Content-Length") or "0")
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": "not found"}}, req_id)
            return

        model = body.get("model") or "mock-qwen4"
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("X-Request-Id", req_id)
            self.send_header("Connection", "close")
            self.end_headers()
            pieces = ["<thi", "nk>Multiply 6 ", "by 7.</th", "ink>The answer ", "is 42."]
            for piece in pieces:
                chunk = {
                    "id": "chatcmpl-mock-stream",
                    "object": "chat.completion.chunk",
                    "created": 1700000001,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            final_chunk = {
                "id": "chatcmpl-mock-stream",
                "object": "chat.completion.chunk",
                "created": 1700000001,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode())
            if (body.get("stream_options") or {}).get("include_usage"):
                usage_chunk = {
                    "id": "chatcmpl-mock-stream",
                    "object": "chat.completion.chunk",
                    "created": 1700000001,
                    "model": model,
                    "choices": [],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 14, "total_tokens": 24},
                }
                self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if body.get("tools"):
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city":"Tokyo"}',
                        },
                    }
                ],
            }
            finish_reason = "tool_calls"
        elif (body.get("response_format") or {}).get("type") == "json_object":
            msg = {"role": "assistant", "content": json.dumps({"ok": True, "value": 42})}
            finish_reason = "stop"
        else:
            msg = {"role": "assistant", "content": "Q4Engine is ready."}
            finish_reason = "stop"

        self._send_json(
            200,
            {
                "id": "chatcmpl-mock-sync",
                "object": "chat.completion",
                "created": 1700000000,
                "model": model,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14},
            },
            req_id,
        )


def _run_self_test() -> int:
    state = _SelfTestState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SelfTestHandler)
    server.daemon_threads = True
    server.state = state  # type: ignore[attr-defined]
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.02},
        daemon=True,
    )
    thread.start()
    host, port = server.server_address
    url = f"http://{host}:{port}"
    try:
        rc = _run_demo(
            url,
            api_key=state.api_key,
            model="mock-qwen4",
            timeout=10.0,
            verify_assertions=True,
        )
        print("self-test: PASS")
        return rc
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Quickstart example demonstrating the zero-dependency Q4Engine Python SDK."
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:31004",
        help="Base URL of q4_serve (default: %(default)s)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("Q4_API_KEY"),
        help="Optional Bearer API key (defaults to $Q4_API_KEY if set)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("Q4_MODEL"),
        help="Optional model name override (defaults to $Q4_MODEL if set)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run against an in-process mock server with zero external dependencies.",
    )
    args = parser.parse_args(argv)

    try:
        if args.self_test:
            return _run_self_test()
        return _run_demo(
            args.url,
            api_key=args.api_key,
            model=args.model,
            timeout=args.timeout,
            verify_assertions=False,
        )
    except Q4EngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
