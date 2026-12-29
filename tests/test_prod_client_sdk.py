"""Comprehensive pytest suite for the zero-dependency Q4Engine Python SDK."""

from __future__ import annotations

import ast
import json
import math
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import q4engine_client as sdk  # noqa: E402
from q4engine_client import (  # noqa: E402
    ChatCompletionResponse,
    ChatCompletionStream,
    CompletionResponse,
    CompletionStream,
    Q4APIError,
    Q4AuthenticationError,
    Q4BadRequestError,
    Q4CancelledError,
    Q4ConnectionError,
    Q4EngineClient,
    Q4NotFoundError,
    Q4PayloadTooLargeError,
    Q4ServiceUnavailableError,
    Q4StreamError,
    Q4TimeoutError,
    Q4UnprocessableEntityError,
    ThinkTagParser,
    parse_prometheus_metrics,
    parse_retry_after,
)

# ---------------------------------------------------------------------------
# In-process mock OpenAI / q4_serve HTTP + SSE server
# ---------------------------------------------------------------------------


SAMPLE_PROMETHEUS_METRICS = """\
# HELP q4engine_requests_total Total HTTP requests handled.
# TYPE q4engine_requests_total counter
q4engine_requests_total 128
# HELP q4engine_requests_active Currently active requests.
# TYPE q4engine_requests_active gauge
q4engine_requests_active 2
# HELP q4engine_requests_rejected_503_total Total requests rejected with HTTP 503 backpressure.
# TYPE q4engine_requests_rejected_503_total counter
q4engine_requests_rejected_503_total 3
# HELP q4engine_mtp_accept_rate Ratio of accepted MTP draft tokens to total drafted.
# TYPE q4engine_mtp_accept_rate gauge
q4engine_mtp_accept_rate 0.875
# HELP q4engine_ttft_ms_avg Mean time-to-first-token in milliseconds.
# TYPE q4engine_ttft_ms_avg gauge
q4engine_ttft_ms_avg 42.5
# HELP q4engine_uptime_seconds Server uptime in seconds.
# TYPE q4engine_uptime_seconds gauge
q4engine_uptime_seconds 3600.25
# HELP q4engine_http_requests_by_route Per-route request counts.
# TYPE q4engine_http_requests_by_route counter
q4engine_http_requests_by_route{route="/v1/chat/completions",status="200",note="escaped \\"quote\\"\\nline"} 99 1700000000
q4engine_http_requests_by_route{route="/v1/completions",status="503",} 3
# HELP q4engine_special_values Special float samples.
# TYPE q4engine_special_values gauge
q4engine_special_values{kind="pos_inf"} +Inf
q4engine_special_values{kind="neg_inf"} -Inf
q4engine_special_values{kind="nan"} NaN
q4engine_special_values{kind="sci"} 1.25e-4
"""


class MockServerState:
    """Mutable test control state for the in-process mock HTTP/SSE server."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self.lock:
            self.model_id: str = "Qwen4-35B-A3B-FP8"
            self.api_key: str | None = None
            self.health_ok: bool = True
            self.ready_ok: bool = True
            self.ready_shutting_down: bool = False
            self.metrics_body: str = SAMPLE_PROMETHEUS_METRICS
            self.requests: list[dict[str, Any]] = []
            # Fault injection
            self.fail_503_remaining: int = 0
            self.retry_after_header: str | None = None
            self.drop_connections_remaining: int = 0
            self.forced_error: tuple[int, str, str] | None = None
            self.sync_delay: float = 0.0
            self.stream_chunk_delay: float = 0.0
            self.stream_stall_after: int | None = None
            self.stream_stall_seconds: float = 0.0
            self.stream_error_after: int | None = None
            self.stream_total_chunks: int = 3
            self.stream_disconnects: int = 0
            self.stream_disconnect_event = threading.Event()
            # Response customization
            self.chat_mode: str = "basic"
            self.custom_sse_chunks: list[dict[str, Any]] | None = None


class MockQ4Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    @property
    def state(self) -> MockServerState:
        return self.server.state  # type: ignore[attr-defined]

    def _record_request(self, body_obj: Any = None) -> str:
        req_id = self.headers.get("X-Request-Id") or "srv-auto-req-id"
        with self.state.lock:
            self.state.requests.append(
                {
                    "method": self.command,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body_obj,
                    "request_id": req_id,
                }
            )
        return req_id

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        request_id: str,
        extra_headers: dict[str, str] | None = None,
        head_only: bool = False,
    ) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Request-Id", request_id)
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if not head_only:
            self.wfile.write(raw)
            self.wfile.flush()

    def _send_error_json(
        self,
        status: int,
        message: str,
        *,
        request_id: str,
        error_type: str = "invalid_request_error",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self._send_json(
            status,
            {"error": {"message": message, "type": error_type, "code": status}},
            request_id=request_id,
            extra_headers=extra_headers,
        )

    def _check_auth(self, request_id: str) -> bool:
        with self.state.lock:
            expected = self.state.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {expected}":
            return True
        self._send_error_json(
            401,
            "invalid or missing bearer api_key",
            request_id=request_id,
            error_type="authentication_error",
        )
        return False

    def _maybe_inject_fault(self, request_id: str) -> bool:
        with self.state.lock:
            if self.state.drop_connections_remaining > 0:
                self.state.drop_connections_remaining -= 1
                drop = True
            else:
                drop = False
            if not drop and self.state.fail_503_remaining > 0:
                self.state.fail_503_remaining -= 1
                fail_503 = True
                retry_after = self.state.retry_after_header
            else:
                fail_503 = False
                retry_after = None
            forced = self.state.forced_error
            sync_delay = self.state.sync_delay

        if drop:
            # Close underlying socket abruptly before writing HTTP status line.
            self.close_connection = True
            return True
        if fail_503:
            hdrs = {"Retry-After": retry_after} if retry_after is not None else None
            self._send_error_json(
                503,
                "server busy: queue full",
                request_id=request_id,
                error_type="server_overloaded",
                extra_headers=hdrs,
            )
            return True
        if forced is not None:
            st, msg, err_type = forced
            self._send_error_json(st, msg, request_id=request_id, error_type=err_type)
            return True
        if sync_delay > 0.0:
            time.sleep(sync_delay)
        return False

    def do_HEAD(self) -> None:  # noqa: N802
        req_id = self._record_request()
        if self.path == "/health":
            with self.state.lock:
                ok = self.state.health_ok
                model = self.state.model_id
            self._send_json(
                200 if ok else 503,
                {"status": "ok" if ok else "unavailable", "model": model, "ready": ok},
                request_id=req_id,
                head_only=True,
            )
            return
        if self.path == "/ready":
            with self.state.lock:
                ok = self.state.ready_ok
                draining = self.state.ready_shutting_down
                model = self.state.model_id
            self._send_json(
                200 if (ok and not draining) else 503,
                {
                    "status": "ready" if (ok and not draining) else "not_ready",
                    "model": model,
                    "ready": ok and not draining,
                    "shutting_down": draining,
                },
                request_id=req_id,
                head_only=True,
            )
            return
        self._send_error_json(404, "not found", request_id=req_id)

    def do_GET(self) -> None:  # noqa: N802
        req_id = self._record_request()
        if self.path == "/health":
            with self.state.lock:
                ok = self.state.health_ok
                model = self.state.model_id
            self._send_json(
                200 if ok else 503,
                {"status": "ok" if ok else "unavailable", "model": model, "ready": ok},
                request_id=req_id,
            )
            return

        if self.path == "/ready":
            with self.state.lock:
                ok = self.state.ready_ok
                draining = self.state.ready_shutting_down
                model = self.state.model_id
            is_ready = ok and not draining
            self._send_json(
                200 if is_ready else 503,
                {
                    "status": "ready" if is_ready else "not_ready",
                    "model": model,
                    "ready": is_ready,
                    "shutting_down": draining,
                },
                request_id=req_id,
                extra_headers=None if is_ready else {"Retry-After": "1"},
            )
            return

        if not self._check_auth(req_id):
            return
        if self._maybe_inject_fault(req_id):
            return

        if self.path == "/metrics":
            with self.state.lock:
                body = self.state.metrics_body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", req_id)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return

        if self.path == "/v1/models":
            with self.state.lock:
                model_id = self.state.model_id
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": model_id,
                            "object": "model",
                            "created": 1700000000,
                            "owned_by": "q4engine",
                            "root": "/models/qwen4",
                            "parent": None,
                            "max_model_len": 1048576,
                        }
                    ],
                },
                request_id=req_id,
            )
            return

        if self.path.startswith("/v1/models/"):
            target = self.path[len("/v1/models/") :]
            with self.state.lock:
                model_id = self.state.model_id
            if target != model_id:
                self._send_error_json(
                    404,
                    f"model not found: {target}",
                    request_id=req_id,
                    error_type="not_found_error",
                )
                return
            self._send_json(
                200,
                {
                    "id": model_id,
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "q4engine",
                    "root": "/models/qwen4",
                    "parent": None,
                    "max_model_len": 1048576,
                },
                request_id=req_id,
            )
            return

        self._send_error_json(404, "unknown endpoint", request_id=req_id)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or "0")
        raw_body = self.rfile.read(length) if length > 0 else b""
        try:
            body_obj = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except json.JSONDecodeError:
            req_id = self._record_request(raw_body.decode("utf-8", errors="replace"))
            self._send_error_json(400, "invalid JSON payload", request_id=req_id)
            return

        req_id = self._record_request(body_obj)
        if not self._check_auth(req_id):
            return
        if self._maybe_inject_fault(req_id):
            return

        if self.path == "/v1/chat/completions":
            self._handle_chat_completions(body_obj, req_id)
            return
        if self.path == "/v1/completions":
            self._handle_completions(body_obj, req_id)
            return
        self._send_error_json(404, "unknown endpoint", request_id=req_id)

    def _begin_sse(self, request_id: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Request-Id", request_id)
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_sse_data(self, payload: str, *, event: str | None = None) -> bool:
        try:
            buf = ""
            if event:
                buf += f"event: {event}\n"
            buf += f"data: {payload}\n\n"
            self.wfile.write(buf.encode("utf-8"))
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            with self.state.lock:
                self.state.stream_disconnects += 1
                self.state.stream_disconnect_event.set()
            return False

    def _handle_chat_completions(self, body: dict[str, Any], req_id: str) -> None:
        with self.state.lock:
            mode = self.state.chat_mode
            model = body.get("model") or self.state.model_id
            chunk_delay = self.state.stream_chunk_delay
            stall_after = self.state.stream_stall_after
            stall_secs = self.state.stream_stall_seconds
            err_after = self.state.stream_error_after
            total_chunks = self.state.stream_total_chunks
            custom_chunks = (
                list(self.state.custom_sse_chunks)
                if self.state.custom_sse_chunks is not None
                else None
            )

        if not body.get("stream"):
            if mode == "reasoning":
                msg = {
                    "role": "assistant",
                    "content": "42",
                    "reasoning_content": "6 multiplied by 7 is 42.",
                }
                finish_reason = "stop"
            elif mode == "think_inline":
                msg = {
                    "role": "assistant",
                    "content": "<think>Need to compute 2+2.</think>The answer is 4.",
                    "reasoning_content": None,
                }
                finish_reason = "stop"
            elif mode == "think_unclosed":
                msg = {
                    "role": "assistant",
                    "content": "<think>still reasoning without closing tag",
                    "reasoning_content": None,
                }
                finish_reason = "length"
            elif mode == "tool_calls":
                msg = {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "Let me look up Tokyo weather.",
                    "tool_calls": [
                        {
                            "id": "call_weather_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city":"Tokyo","unit":"celsius"}',
                            },
                        },
                        {
                            "id": "call_time_2",
                            "type": "function",
                            "function": {
                                "name": "get_time",
                                "arguments": '{"tz":"Asia/Tokyo"}',
                            },
                        },
                    ],
                }
                finish_reason = "tool_calls"
            else:
                msg = {
                    "role": "assistant",
                    "content": "Hello from Q4Engine!",
                    "reasoning_content": None,
                }
                finish_reason = "stop"

            self._send_json(
                200,
                {
                    "id": "chatcmpl-101",
                    "object": "chat.completion",
                    "created": 1700000100,
                    "model": model,
                    "choices": [
                        {"index": 0, "message": msg, "finish_reason": finish_reason}
                    ],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 7,
                        "total_tokens": 19,
                    },
                },
                request_id=req_id,
            )
            return

        # Streaming SSE mode
        self._begin_sse(req_id)
        # Emit an SSE comment/keep-alive line to test comment handling.
        try:
            self.wfile.write(b": keep-alive\n\n")
            self.wfile.flush()
        except OSError:
            with self.state.lock:
                self.state.stream_disconnects += 1
                self.state.stream_disconnect_event.set()
            return

        include_usage = bool(
            (body.get("stream_options") or {}).get("include_usage", False)
        )

        if custom_chunks is not None:
            chunks = custom_chunks
        elif mode == "think_split":
            # Adversarially split `<think>...</think>` across 1-2 char deltas + `<` literal.
            pieces = [
                "<",
                "th",
                "ink>",
                "step ",
                "one",
                "</t",
                "hin",
                "k>",
                "Final: ",
                "a < b",
                " and <tag>ok</tag>",
            ]
            chunks = [
                {
                    "id": "chatcmpl-think-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000200,
                    "model": model,
                    "choices": [
                        {"index": 0, "delta": {"content": p}, "finish_reason": None}
                    ],
                }
                for p in pieces
            ]
            chunks.append(
                {
                    "id": "chatcmpl-think-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000200,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )
        elif mode == "reasoning_stream":
            chunks = [
                {
                    "id": "chatcmpl-rs-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000201,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "reasoning_content": "Think "},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-rs-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000201,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"reasoning_content": "hard."},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-rs-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000201,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Answer: 42"},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-rs-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000201,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ]
        elif mode == "tool_calls_stream":
            # Mix incremental fragment tool call (index 0) and full single-chunk tool call (index 1).
            chunks = [
                {
                    "id": "chatcmpl-tc-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000202,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_stream_0",
                                        "type": "function",
                                        "function": {
                                            "name": "search",
                                            "arguments": '{"query":',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-tc-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000202,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": '"SM120"}'},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-tc-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000202,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 1,
                                        "id": "call_stream_1",
                                        "type": "function",
                                        "function": {
                                            "name": "ping",
                                            "arguments": "{}",
                                        },
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-tc-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000202,
                    "model": model,
                    "choices": [
                        {"index": 0, "delta": {}, "finish_reason": "tool_calls"}
                    ],
                },
            ]
        else:
            chunks = [
                {
                    "id": "chatcmpl-stream-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000203,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": f"tok{i} "},
                            "finish_reason": None,
                        }
                    ],
                }
                for i in range(total_chunks)
            ]
            chunks.append(
                {
                    "id": "chatcmpl-stream-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000203,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )

        for idx, ch in enumerate(chunks):
            if err_after is not None and idx == err_after:
                self._write_sse_data(
                    json.dumps({"error": {"message": "backend CUDA OOM"}}),
                    event="error",
                )
                return
            if stall_after is not None and idx == stall_after:
                time.sleep(stall_secs)
            if chunk_delay > 0.0:
                time.sleep(chunk_delay)
            if not self._write_sse_data(json.dumps(ch)):
                return

        if include_usage:
            usage_chunk = {
                "id": chunks[0]["id"] if chunks else "chatcmpl-usage",
                "object": "chat.completion.chunk",
                "created": 1700000299,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": 15,
                    "completion_tokens": 9,
                    "total_tokens": 24,
                },
            }
            if not self._write_sse_data(json.dumps(usage_chunk)):
                return

        self._write_sse_data("[DONE]")

    def _handle_completions(self, body: dict[str, Any], req_id: str) -> None:
        with self.state.lock:
            model = body.get("model") or self.state.model_id
        prompt = body.get("prompt", "")
        if not body.get("stream"):
            self._send_json(
                200,
                {
                    "id": "cmpl-201",
                    "object": "text_completion",
                    "created": 1700000300,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "text": f" completed:{prompt}",
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 4,
                        "total_tokens": 9,
                    },
                },
                request_id=req_id,
            )
            return

        self._begin_sse(req_id)
        include_usage = bool(
            (body.get("stream_options") or {}).get("include_usage", False)
        )
        for piece in ("hello", " ", "world"):
            if not self._write_sse_data(
                json.dumps(
                    {
                        "id": "cmpl-stream-201",
                        "object": "text_completion",
                        "created": 1700000301,
                        "model": model,
                        "choices": [{"index": 0, "text": piece, "finish_reason": None}],
                    }
                )
            ):
                return
        if not self._write_sse_data(
            json.dumps(
                {
                    "id": "cmpl-stream-201",
                    "object": "text_completion",
                    "created": 1700000301,
                    "model": model,
                    "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
                }
            )
        ):
            return
        if include_usage:
            if not self._write_sse_data(
                json.dumps(
                    {
                        "id": "cmpl-stream-201",
                        "object": "text_completion",
                        "created": 1700000301,
                        "model": model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 6,
                            "completion_tokens": 3,
                            "total_tokens": 9,
                        },
                    }
                )
            ):
                return
        self._write_sse_data("[DONE]")


@pytest.fixture()
def mock_server():
    state = MockServerState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockQ4Handler)
    server.daemon_threads = True
    server.state = state  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    try:
        yield base_url, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_sdk_is_strictly_stdlib_only() -> None:
    """Verify every module under python/q4engine_client/ imports ONLY Python 3 stdlib modules."""
    pkg_dir = PYTHON_DIR / "q4engine_client"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files, "Expected package modules under python/q4engine_client/"
    allowed = set(sys.stdlib_module_names) | {"__future__"}
    non_stdlib: set[str] = set()
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name.split(".")[0]
                    if mod not in allowed:
                        non_stdlib.add(f"{py_file.name}:{mod}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mod = node.module.split(".")[0]
                if mod not in allowed:
                    non_stdlib.add(f"{py_file.name}:{mod}")
    assert not non_stdlib, f"Non-stdlib imports found: {sorted(non_stdlib)}"


def test_sync_chat_completions_basic_and_request_id(mock_server) -> None:
    base_url, state = mock_server
    with Q4EngineClient(base_url, default_model="Qwen4-35B-A3B-FP8") as client:
        resp = client.chat_completions(
            [{"role": "user", "content": "Say hi"}],
            max_tokens=32,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=42,
            response_format={"type": "json_object"},
            enable_thinking=True,
            reasoning_effort="high",
            request_id="req-custom-123",
        )
        assert isinstance(resp, ChatCompletionResponse)
        assert resp.id == "chatcmpl-101"
        assert resp.model == "Qwen4-35B-A3B-FP8"
        assert resp.content == "Hello from Q4Engine!"
        assert resp.reasoning_content is None
        assert resp.finish_reason == "stop"
        assert resp.request_id == "req-custom-123"
        assert resp.usage is not None
        assert (resp.usage.prompt_tokens, resp.usage.completion_tokens, resp.usage.total_tokens) == (
            12,
            7,
            19,
        )

        # Auto-generated X-Request-Id when omitted
        resp2 = client.chat_completions([{"role": "user", "content": "Auto ID"}])
        assert resp2.request_id is not None
        assert resp2.request_id.startswith("req-")

    req0 = state.requests[0]
    assert req0["headers"]["x-request-id"] == "req-custom-123"
    assert req0["body"]["model"] == "Qwen4-35B-A3B-FP8"
    assert req0["body"]["max_tokens"] == 32
    assert req0["body"]["temperature"] == 0.6
    assert req0["body"]["top_p"] == 0.95
    assert req0["body"]["top_k"] == 20
    assert req0["body"]["seed"] == 42
    assert req0["body"]["response_format"] == {"type": "json_object"}
    assert req0["body"]["enable_thinking"] is True
    assert req0["body"]["reasoning_effort"] == "high"


def test_sync_chat_completions_reasoning_and_think_tags(mock_server) -> None:
    base_url, state = mock_server
    with Q4EngineClient(base_url) as client:
        state.chat_mode = "reasoning"
        r1 = client.chat_completions([{"role": "user", "content": "6*7?"}])
        assert r1.reasoning_content == "6 multiplied by 7 is 42."
        assert r1.content == "42"

        state.chat_mode = "think_inline"
        r2 = client.chat_completions([{"role": "user", "content": "2+2?"}])
        assert r2.reasoning_content == "Need to compute 2+2."
        assert r2.content == "The answer is 4."
        assert r2.message is not None
        assert r2.message.raw_content == "<think>Need to compute 2+2.</think>The answer is 4."

        # Opt out of `<think>` tag parsing
        r3 = client.chat_completions(
            [{"role": "user", "content": "2+2?"}],
            parse_think_tags=False,
        )
        assert r3.reasoning_content is None
        assert r3.content == "<think>Need to compute 2+2.</think>The answer is 4."

        # Unclosed `<think>` flushes cleanly into reasoning_content
        state.chat_mode = "think_unclosed"
        r4 = client.chat_completions([{"role": "user", "content": "cut off"}])
        assert r4.reasoning_content == "still reasoning without closing tag"
        assert r4.content == ""
        assert r4.finish_reason == "length"


def test_sync_chat_completions_tool_calls(mock_server) -> None:
    base_url, state = mock_server
    state.chat_mode = "tool_calls"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    with Q4EngineClient(base_url) as client:
        resp = client.chat_completions(
            [{"role": "user", "content": "Weather & time in Tokyo?"}],
            tools=tools,
            tool_choice="auto",
        )
        assert resp.finish_reason == "tool_calls"
        assert resp.content is None
        assert resp.reasoning_content == "Let me look up Tokyo weather."
        assert len(resp.tool_calls) == 2
        assert resp.tool_calls[0].id == "call_weather_1"
        assert resp.tool_calls[0].function.name == "get_weather"
        assert resp.tool_calls[0].function.parsed_arguments() == {
            "city": "Tokyo",
            "unit": "celsius",
        }
        assert resp.tool_calls[1].function.name == "get_time"
        assert resp.tool_calls[1].function.parsed_arguments() == {"tz": "Asia/Tokyo"}
    assert state.requests[0]["body"]["tools"] == tools
    assert state.requests[0]["body"]["tool_choice"] == "auto"


def test_stream_chat_completions_include_usage_and_reasoning(mock_server) -> None:
    base_url, state = mock_server
    state.chat_mode = "reasoning_stream"
    with Q4EngineClient(base_url) as client:
        stream = client.chat_completions(
            [{"role": "user", "content": "Explain"}],
            stream=True,
            include_usage=True,
            request_id="req-stream-rs",
        )
        assert isinstance(stream, ChatCompletionStream)
        chunks = list(stream)
        assert stream.closed
        assert stream.request_id == "req-stream-rs"
        assert stream.reasoning_content == "Think hard."
        assert stream.content == "Answer: 42"
        assert stream.finish_reason == "stop"
        assert stream.usage is not None
        assert (
            stream.usage.prompt_tokens,
            stream.usage.completion_tokens,
            stream.usage.total_tokens,
        ) == (15, 9, 24)
        assert any(c.usage is not None for c in chunks)

    assert state.requests[0]["body"]["stream"] is True
    assert state.requests[0]["body"]["stream_options"] == {"include_usage": True}


def test_stream_chat_completions_adversarial_think_tag_splits(mock_server) -> None:
    base_url, state = mock_server
    state.chat_mode = "think_split"
    with Q4EngineClient(base_url) as client:
        with client.chat_completions(
            [{"role": "user", "content": "Think"}],
            stream=True,
            stream_options={"include_usage": True},
        ) as stream:
            result = stream.collect()

    assert result.reasoning_content == "step one"
    assert result.content == "Final: a < b and <tag>ok</tag>"
    assert result.finish_reason == "stop"
    assert result.usage is not None
    assert result.usage.total_tokens == 24


def test_think_tag_parser_unit_edge_cases() -> None:
    parser = ThinkTagParser()
    text = "pre<think>r1</think>mid<think>r2</think>post<th"
    c_parts: list[str] = []
    r_parts: list[str] = []
    for ch in text:
        c, r = parser.feed(ch)
        c_parts.append(c)
        r_parts.append(r)
    cf, rf = parser.finalize()
    c_parts.append(cf)
    r_parts.append(rf)
    assert "".join(c_parts) == "premidpost<th"
    assert "".join(r_parts) == "r1r2"


def test_stream_chat_completions_tool_calls_incremental_and_full(mock_server) -> None:
    base_url, state = mock_server
    state.chat_mode = "tool_calls_stream"
    with Q4EngineClient(base_url) as client:
        with client.chat_completions(
            [{"role": "user", "content": "Run tools"}],
            stream=True,
        ) as stream:
            resp = stream.collect()

    assert resp.finish_reason == "tool_calls"
    assert resp.content is None
    assert len(resp.tool_calls) == 2
    tc0, tc1 = resp.tool_calls
    assert tc0.id == "call_stream_0"
    assert tc0.function.name == "search"
    assert tc0.function.parsed_arguments() == {"query": "SM120"}
    assert tc1.id == "call_stream_1"
    assert tc1.function.name == "ping"
    assert tc1.function.parsed_arguments() == {}


def test_stream_chat_completions_mid_stream_server_error(mock_server) -> None:
    base_url, state = mock_server
    state.stream_total_chunks = 5
    state.stream_error_after = 2
    with Q4EngineClient(base_url) as client:
        received: list[str] = []
        with pytest.raises(Q4StreamError, match="backend CUDA OOM") as exc_info:
            with client.chat_completions(
                [{"role": "user", "content": "OOM"}],
                stream=True,
                request_id="req-oom",
            ) as stream:
                for chunk in stream:
                    received.append(chunk.content)
        assert len(received) == 2
        assert exc_info.value.request_id == "req-oom"


def test_stream_mid_stream_close_and_cancel_event(mock_server) -> None:
    base_url, state = mock_server
    state.stream_total_chunks = 40
    state.stream_chunk_delay = 0.02

    # 1) Early break + context manager close cleanly aborts stream
    with Q4EngineClient(base_url) as client:
        seen = 0
        with client.chat_completions(
            [{"role": "user", "content": "Long stream"}],
            stream=True,
        ) as stream:
            for _chunk in stream:
                seen += 1
                if seen == 2:
                    break
        assert seen == 2
        assert stream.closed
        assert state.stream_disconnect_event.wait(timeout=2.0)
        assert state.stream_disconnects >= 1

    # 2) cancel_event from another thread aborts blocked SSE stream promptly
    state.reset()
    state.stream_total_chunks = 10
    state.stream_stall_after = 1
    state.stream_stall_seconds = 5.0
    cancel_ev = threading.Event()
    timer = threading.Timer(0.12, cancel_ev.set)
    timer.start()
    t0 = time.monotonic()
    try:
        with Q4EngineClient(base_url, timeout=5.0) as client:
            got = 0
            with pytest.raises(Q4CancelledError):
                with client.chat_completions(
                    [{"role": "user", "content": "Cancel me"}],
                    stream=True,
                    cancel_event=cancel_ev,
                ) as stream:
                    for _ in stream:
                        got += 1
            assert got == 1
    finally:
        timer.cancel()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5, f"Cancellation took too long: {elapsed:.2f}s"

    # 3) client.close() from another thread aborts active stream with Q4CancelledError
    state.reset()
    state.stream_total_chunks = 10
    state.stream_stall_after = 1
    state.stream_stall_seconds = 5.0
    client2 = Q4EngineClient(base_url, timeout=5.0)
    closer = threading.Timer(0.12, client2.close)
    closer.start()
    t1 = time.monotonic()
    try:
        with pytest.raises(Q4CancelledError):
            with client2.chat_completions(
                [{"role": "user", "content": "Close client"}],
                stream=True,
            ) as stream:
                for _ in stream:
                    pass
    finally:
        closer.cancel()
        client2.close()
    assert time.monotonic() - t1 < 1.5


def test_completions_sync_and_stream(mock_server) -> None:
    base_url, _ = mock_server
    with Q4EngineClient(base_url, default_model="Qwen4-35B-A3B-FP8") as client:
        resp = client.completions("Once upon", max_tokens=16)
        assert isinstance(resp, CompletionResponse)
        assert resp.text == " completed:Once upon"
        assert resp.finish_reason == "stop"
        assert resp.usage is not None and resp.usage.total_tokens == 9

        stream = client.completions("Hi", stream=True, include_usage=True)
        assert isinstance(stream, CompletionStream)
        collected = stream.collect()
        assert collected.text == "hello world"
        assert collected.finish_reason == "stop"
        assert collected.usage is not None and collected.usage.total_tokens == 9


def test_models_list_and_get_model(mock_server) -> None:
    base_url, _ = mock_server
    with Q4EngineClient(base_url) as client:
        mlist = client.models(request_id="req-models")
        assert mlist.ids == ("Qwen4-35B-A3B-FP8",)
        assert mlist.request_id == "req-models"
        assert mlist.data[0].max_model_len == 1048576

        info = client.get_model("Qwen4-35B-A3B-FP8")
        assert info.id == "Qwen4-35B-A3B-FP8"
        assert info.owned_by == "q4engine"

        with pytest.raises(Q4NotFoundError) as exc_info:
            client.get_model("nonexistent-model")
        assert exc_info.value.status_code == 404
        assert "nonexistent-model" in exc_info.value.message


def test_bearer_api_key_auth_and_health_exemption(mock_server) -> None:
    base_url, state = mock_server
    state.api_key = "super-secret-token"

    # Without key: /v1/models and /v1/chat/completions fail with 401 (no retries!)
    with Q4EngineClient(base_url, max_retries=3, sleep_fn=lambda _: None) as unauth:
        with pytest.raises(Q4AuthenticationError) as exc_info:
            unauth.chat_completions([{"role": "user", "content": "hi"}])
        assert exc_info.value.status_code == 401
        assert len(state.requests) == 1

        # /health and /ready remain exempt even without api_key
        assert unauth.health().ok is True
        assert unauth.ready().ok is True

    # With wrong key: 401
    with Q4EngineClient(base_url, api_key="wrong-key") as bad:
        with pytest.raises(Q4AuthenticationError):
            bad.models()

    # With valid key: succeeds
    with Q4EngineClient(base_url, api_key="super-secret-token") as authed:
        assert authed.models().ids == ("Qwen4-35B-A3B-FP8",)
        resp = authed.chat_completions([{"role": "user", "content": "ok"}])
        assert resp.content == "Hello from Q4Engine!"


def test_retry_503_exponential_backoff_and_retry_after(mock_server) -> None:
    base_url, state = mock_server

    # 1) 503 without Retry-After -> exponential backoff (0.1, 0.2) then succeeds
    sleeps: list[float] = []
    state.fail_503_remaining = 2
    state.retry_after_header = None
    with Q4EngineClient(
        base_url,
        max_retries=3,
        backoff_initial=0.1,
        backoff_multiplier=2.0,
        backoff_jitter=0.0,
        sleep_fn=sleeps.append,
    ) as client:
        resp = client.chat_completions([{"role": "user", "content": "retry me"}])
        assert resp.content == "Hello from Q4Engine!"
    assert sleeps == pytest.approx([0.1, 0.2])
    assert len(state.requests) == 3

    # 2) 503 WITH numeric Retry-After header
    state.reset()
    sleeps.clear()
    state.fail_503_remaining = 2
    state.retry_after_header = "1.5"
    with Q4EngineClient(
        base_url,
        max_retries=3,
        backoff_initial=0.1,
        backoff_jitter=0.0,
        sleep_fn=sleeps.append,
    ) as client:
        resp = client.chat_completions([{"role": "user", "content": "retry-after"}])
        assert resp.content == "Hello from Q4Engine!"
    assert sleeps == pytest.approx([1.5, 1.5])

    # 3) 503 WITH HTTP-date Retry-After header
    future_dt = datetime.now(timezone.utc) + timedelta(seconds=3)
    http_date = format_datetime(future_dt, usegmt=True)
    parsed_ra = parse_retry_after(http_date, now=(future_dt - timedelta(seconds=3)).timestamp())
    assert parsed_ra == pytest.approx(3.0, abs=1.0)

    state.reset()
    sleeps.clear()
    state.fail_503_remaining = 1
    state.retry_after_header = http_date
    with Q4EngineClient(base_url, max_retries=2, sleep_fn=sleeps.append) as client:
        assert client.chat_completions([{"role": "user", "content": "date"}]).content == "Hello from Q4Engine!"
    assert len(sleeps) == 1
    assert 0.0 <= sleeps[0] <= 5.0

    # 4) 503 exceeding max_retries raises Q4ServiceUnavailableError
    state.reset()
    sleeps.clear()
    state.fail_503_remaining = 5
    state.retry_after_header = "2"
    with Q4EngineClient(base_url, max_retries=2, sleep_fn=sleeps.append) as client:
        with pytest.raises(Q4ServiceUnavailableError) as exc_info:
            client.chat_completions([{"role": "user", "content": "fail"}], request_id="req-503")
        assert exc_info.value.status_code == 503
        assert exc_info.value.retry_after == pytest.approx(2.0)
        assert exc_info.value.request_id == "req-503"
    assert len(sleeps) == 2
    assert len(state.requests) == 3

    # 5a) By default, non-idempotent POST does NOT retry RemoteDisconnected
    state.reset()
    sleeps.clear()
    state.drop_connections_remaining = 2
    with Q4EngineClient(
        base_url,
        max_retries=3,
        backoff_initial=0.05,
        backoff_jitter=0.0,
        sleep_fn=sleeps.append,
    ) as client:
        with pytest.raises(Q4ConnectionError):
            client.chat_completions([{"role": "user", "content": "drop no retry"}])
    assert sleeps == []
    assert len(state.requests) == 1

    # 5b) Explicit retry_unsafe_network_errors=True retries RemoteDisconnected and succeeds
    state.reset()
    sleeps.clear()
    state.drop_connections_remaining = 2
    with Q4EngineClient(
        base_url,
        max_retries=3,
        backoff_initial=0.05,
        backoff_jitter=0.0,
        retry_unsafe_network_errors=True,
        sleep_fn=sleeps.append,
    ) as client:
        resp = client.chat_completions([{"role": "user", "content": "drop recover"}])
        assert resp.content == "Hello from Q4Engine!"
    assert sleeps == pytest.approx([0.05, 0.1])

    # 6) Streaming request retries on initial 503 before SSE starts
    state.reset()
    sleeps.clear()
    state.fail_503_remaining = 1
    state.retry_after_header = "0.25"
    with Q4EngineClient(base_url, max_retries=2, sleep_fn=sleeps.append) as client:
        with client.chat_completions([{"role": "user", "content": "sse retry"}], stream=True) as st:
            res = st.collect()
        assert res.content == "tok0 tok1 tok2 "
    assert sleeps == pytest.approx([0.25])


@pytest.mark.parametrize(
    ("status", "exc_cls", "message"),
    [
        (400, Q4BadRequestError, "malformed JSON body"),
        (401, Q4AuthenticationError, "unauthorized token"),
        (413, Q4PayloadTooLargeError, "body exceeds limit"),
        (422, Q4UnprocessableEntityError, "unsupported response_format"),
    ],
)
def test_non_retryable_client_errors(mock_server, status, exc_cls, message) -> None:
    base_url, state = mock_server
    state.forced_error = (status, message, "client_error")
    sleeps: list[float] = []
    with Q4EngineClient(base_url, max_retries=3, sleep_fn=sleeps.append) as client:
        with pytest.raises(exc_cls) as exc_info:
            client.chat_completions(
                [{"role": "user", "content": "err"}],
                request_id=f"req-{status}",
            )
    err = exc_info.value
    assert isinstance(err, Q4APIError)
    assert err.status_code == status
    assert err.message == message
    assert err.request_id == f"req-{status}"
    assert sleeps == []
    assert len(state.requests) == 1


def test_sync_and_stream_timeouts(mock_server) -> None:
    base_url, state = mock_server

    # Sync request timeout
    state.sync_delay = 0.6
    with Q4EngineClient(base_url, timeout=0.12, max_retries=2) as client:
        t0 = time.monotonic()
        with pytest.raises(Q4TimeoutError) as exc_info:
            client.chat_completions([{"role": "user", "content": "slow"}], request_id="req-to")
        elapsed = time.monotonic() - t0
        assert exc_info.value.request_id == "req-to"
        # Default retry_on_timeout=False -> should fail quickly after 1 attempt
        assert elapsed < 0.5
        assert len(state.requests) == 1

    # Mid-stream SSE read timeout
    state.reset()
    state.stream_total_chunks = 5
    state.stream_stall_after = 1
    state.stream_stall_seconds = 0.8
    with Q4EngineClient(base_url, timeout=0.15) as client:
        got = 0
        with pytest.raises(Q4TimeoutError):
            with client.chat_completions([{"role": "user", "content": "stall"}], stream=True) as st:
                for _ in st:
                    got += 1
        assert got == 1


def test_health_ready_and_metrics_endpoints(mock_server) -> None:
    base_url, state = mock_server
    with Q4EngineClient(base_url) as client:
        # Healthy & ready
        h = client.health()
        assert h.ok is True
        assert h.status == "ok"
        assert h.ready is True
        assert h.model == "Qwen4-35B-A3B-FP8"
        assert h.status_code == 200

        h_head = client.health(head=True)
        assert h_head.ok is True
        assert h_head.status_code == 200

        r = client.ready()
        assert r.ok is True
        assert r.status == "ready"
        assert r.shutting_down is False

        # Unhealthy & draining (503)
        state.health_ok = False
        state.ready_ok = False
        state.ready_shutting_down = True

        h_bad = client.health()
        assert h_bad.ok is False
        assert h_bad.status_code == 503
        with pytest.raises(Q4ServiceUnavailableError):
            client.health(raise_on_error=True)

        r_bad = client.ready()
        assert r_bad.ok is False
        assert r_bad.ready is False
        assert r_bad.shutting_down is True
        assert r_bad.status_code == 503

        # wait_until_ready polls until ready flips True
        def flip_ready() -> None:
            time.sleep(0.08)
            with state.lock:
                state.ready_ok = True
                state.ready_shutting_down = False

        threading.Thread(target=flip_ready, daemon=True).start()
        ready_status = client.wait_until_ready(timeout=2.0, poll_interval=0.02)
        assert ready_status.ok is True

        # /metrics Prometheus exposition parser
        snap = client.metrics(request_id="req-metrics")
        assert snap.request_id == "req-metrics"
        assert snap["q4engine_requests_total"] == pytest.approx(128.0)
        assert snap["q4engine_requests_active"] == pytest.approx(2.0)
        assert snap["q4engine_requests_rejected_503_total"] == pytest.approx(3.0)
        assert snap["q4engine_mtp_accept_rate"] == pytest.approx(0.875)
        assert snap["q4engine_ttft_ms_avg"] == pytest.approx(42.5)
        assert snap["q4engine_uptime_seconds"] == pytest.approx(3600.25)
        assert "q4engine_requests_total" in snap
        assert snap.types["q4engine_requests_total"] == "counter"
        assert snap.types["q4engine_mtp_accept_rate"] == "gauge"
        assert "Total HTTP requests" in snap.help["q4engine_requests_total"]

        # Labeled metrics + escaped label value + timestamp
        route_samples = snap.find(
            "q4engine_http_requests_by_route",
            labels={"route": "/v1/chat/completions", "status": "200"},
        )
        assert len(route_samples) == 1
        assert route_samples[0].value == pytest.approx(99.0)
        assert route_samples[0].labels["note"] == 'escaped "quote"\nline'
        assert route_samples[0].timestamp == pytest.approx(1700000000.0)
        assert snap.get(
            "q4engine_http_requests_by_route",
            labels={"route": "/v1/completions", "status": "503"},
        ) == pytest.approx(3.0)

        # Special float values (+Inf, -Inf, NaN, scientific notation)
        assert math.isinf(snap.get("q4engine_special_values", labels={"kind": "pos_inf"}) or 0.0)
        assert (snap.get("q4engine_special_values", labels={"kind": "neg_inf"}) or 0.0) < 0
        assert math.isnan(snap.get("q4engine_special_values", labels={"kind": "nan"}) or 0.0)
        assert snap.get("q4engine_special_values", labels={"kind": "sci"}) == pytest.approx(1.25e-4)


def test_base_url_normalization_and_from_env(mock_server, monkeypatch) -> None:
    base_url, _ = mock_server
    # Passing `/v1` suffix works cleanly for both `/v1/*` and `/health` probes.
    with Q4EngineClient(f"{base_url}/v1/") as client:
        assert client.health().ok is True
        assert client.models().ids == ("Qwen4-35B-A3B-FP8",)
        assert client.chat_completions([{"role": "user", "content": "hi"}]).content == (
            "Hello from Q4Engine!"
        )

    monkeypatch.setenv("Q4_BASE_URL", base_url)
    monkeypatch.setenv("Q4_API_KEY", "env-key")
    monkeypatch.setenv("Q4_TIMEOUT", "15")
    monkeypatch.setenv("Q4_MODEL", "Qwen4-35B-A3B-FP8")
    with Q4EngineClient.from_env() as env_client:
        assert env_client.api_key == "env-key"
        assert env_client.timeout == pytest.approx(15.0)
        assert env_client.default_model == "Qwen4-35B-A3B-FP8"


def test_parse_prometheus_metrics_standalone() -> None:
    snap = parse_prometheus_metrics(
        "# comment\nfoo_bar 1.5\nfoo_labeled{a=\"1\",b=\"x\\\\y\"} 42\n"
    )
    assert snap.values["foo_bar"] == pytest.approx(1.5)
    assert snap.get("foo_labeled", labels={"a": "1", "b": "x\\y"}) == pytest.approx(42.0)
    assert snap.get("missing_metric", default=-1.0) == pytest.approx(-1.0)
    with pytest.raises(KeyError):
        _ = snap["missing_metric"]


def test_connection_refused_raises_connection_error() -> None:
    # Bind and immediately release an ephemeral loopback port to get a closed port.
    import socket as _socket

    with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]

    with Q4EngineClient(
        f"http://127.0.0.1:{closed_port}",
        max_retries=1,
        backoff_initial=0.0,
        backoff_jitter=0.0,
        timeout=1.0,
    ) as client:
        with pytest.raises(Q4ConnectionError):
            client.models()


def test_response_format_forwarding_json_object_and_schema(mock_server) -> None:
    base_url, state = mock_server
    schema_fmt = {
        "type": "json_schema",
        "json_schema": {
            "name": "math_answer",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "integer"}},
                "required": ["answer"],
            },
        },
    }
    with Q4EngineClient(base_url) as client:
        r1 = client.chat_completions(
            [{"role": "user", "content": "json"}],
            response_format={"type": "json_object"},
        )
        assert r1.content == "Hello from Q4Engine!"

        with client.chat_completions(
            [{"role": "user", "content": "schema"}],
            response_format=schema_fmt,
            stream=True,
        ) as st:
            r2 = st.collect()
        assert r2.content == "tok0 tok1 tok2 "

    assert state.requests[0]["body"]["response_format"] == {"type": "json_object"}
    assert state.requests[1]["body"]["response_format"] == schema_fmt


def test_request_id_mismatch_omission_and_cors_headers() -> None:
    """Verify echoed X-Request-Id mismatch, omission, whitespace, and CORS headers."""

    class _HeaderEdgeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            if length:
                self.rfile.read(length)
            raw = json.dumps(
                {
                    "id": "chatcmpl-hdr",
                    "object": "chat.completion",
                    "created": 1700000400,
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Expose-Headers", "X-Request-Id")
            if self.path == "/proxy-rewrite/v1/chat/completions":
                self.send_header("X-Request-Id", "proxy-overwritten-id")
            elif self.path == "/blank-id/v1/chat/completions":
                self.send_header("X-Request-Id", "   ")
            # /omit-id omits X-Request-Id entirely
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _HeaderEdgeHandler)
    server.daemon_threads = True
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    host, port = server.server_address
    try:
        # Server/proxy returns a different X-Request-Id than sent -> SDK surfaces server's ID.
        with Q4EngineClient(f"http://{host}:{port}/proxy-rewrite") as c1:
            r1 = c1.chat_completions(
                [{"role": "user", "content": "hi"}],
                request_id="client-sent-id",
            )
            assert r1.request_id == "proxy-overwritten-id"

        # Server omits X-Request-Id -> SDK falls back to sent request_id.
        with Q4EngineClient(f"http://{host}:{port}/omit-id") as c2:
            r2 = c2.chat_completions(
                [{"role": "user", "content": "hi"}],
                request_id="client-fallback-id",
            )
            assert r2.request_id == "client-fallback-id"

            # extra_headers X-Request-Id override is preserved on omission fallback.
            r3 = c2.chat_completions(
                [{"role": "user", "content": "hi"}],
                extra_headers={"X-Request-Id": "extra-hdr-id"},
            )
            assert r3.request_id == "extra-hdr-id"

        # Whitespace-only server X-Request-Id falls back to sent request_id.
        with Q4EngineClient(f"http://{host}:{port}/blank-id") as c3:
            r4 = c3.chat_completions(
                [{"role": "user", "content": "hi"}],
                request_id="client-nonblank-id",
            )
            assert r4.request_id == "client-nonblank-id"
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)


def test_prometheus_multilabel_escapes_and_nan_inf_edge_cases() -> None:
    text = (
        '# HELP q4_edge Edge-case samples.\n'
        '# TYPE q4_edge gauge\n'
        'q4_edge{a="line1\\nline2", b="q=\\"v\\",c}#notcomment", d="bs\\\\end", e="\\t"} 7.5 1700000123\n'
        'q4_edge{} 1.0\n'
        'q4_special{k="pos_inf_cap"} +Inf\n'
        'q4_special{k="pos_inf_low"} inf\n'
        'q4_special{k="neg_inf_low"} -inf\n'
        'q4_special{k="nan_cap"} NaN\n'
        'q4_special{k="nan_low"} nan'  # intentionally no trailing newline
    )
    snap = parse_prometheus_metrics(text)
    samples = snap.find(
        "q4_edge",
        labels={
            "a": "line1\nline2",
            "b": 'q="v",c}#notcomment',
            "d": "bs\\end",
            "e": "\\t",
        },
    )
    assert len(samples) == 1
    assert samples[0].value == pytest.approx(7.5)
    assert samples[0].timestamp == pytest.approx(1700000123.0)
    assert snap.get("q4_edge") == pytest.approx(1.0)
    assert math.isinf(snap.get("q4_special", labels={"k": "pos_inf_cap"}) or 0.0)
    assert (snap.get("q4_special", labels={"k": "pos_inf_low"}) or 0.0) == math.inf
    assert (snap.get("q4_special", labels={"k": "neg_inf_low"}) or 0.0) == -math.inf
    assert math.isnan(snap.get("q4_special", labels={"k": "nan_cap"}) or 0.0)
    assert math.isnan(snap.get("q4_special", labels={"k": "nan_low"}) or 0.0)

    with pytest.raises(ValueError, match="unterminated"):
        parse_prometheus_metrics('bad_metric{k="oops} 1')


def test_parse_retry_after_http_date_and_edge_cases() -> None:
    now = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
    future_hdr = format_datetime(now + timedelta(seconds=12), usegmt=True)
    past_hdr = format_datetime(now - timedelta(seconds=30), usegmt=True)
    assert parse_retry_after(future_hdr, now=now.timestamp()) == pytest.approx(12.0)
    assert parse_retry_after(past_hdr, now=now.timestamp()) == pytest.approx(0.0)
    # Naive HTTP-date treated as UTC
    naive_hdr = (now + timedelta(seconds=5)).strftime("%a, %d %b %Y %H:%M:%S")
    assert parse_retry_after(naive_hdr, now=now.timestamp()) == pytest.approx(5.0)
    # Numeric edge cases & invalid inputs
    assert parse_retry_after("-3.5") == pytest.approx(0.0)
    assert parse_retry_after("0") == pytest.approx(0.0)
    assert parse_retry_after("nan") is None
    assert parse_retry_after("inf") is None
    assert parse_retry_after("not-a-date") is None
    assert parse_retry_after("   ") is None
    assert parse_retry_after(None) is None


def test_concurrent_multithread_client_usage(mock_server) -> None:
    from concurrent.futures import ThreadPoolExecutor

    base_url, state = mock_server
    state.stream_total_chunks = 4
    state.stream_chunk_delay = 0.005

    def worker(idx: int) -> tuple[str, int]:
        rid = f"req-conc-{idx}"
        if idx % 4 == 0:
            r = client.chat_completions([{"role": "user", "content": f"hi {idx}"}], request_id=rid)
            assert r.content == "Hello from Q4Engine!"
            assert r.request_id == rid
            return (rid, 1)
        if idx % 4 == 1:
            with client.chat_completions(
                [{"role": "user", "content": f"stream {idx}"}],
                stream=True,
                request_id=rid,
            ) as st:
                res = st.collect()
            assert res.content == "tok0 tok1 tok2 tok3 "
            assert res.request_id == rid
            return (rid, 2)
        if idx % 4 == 2:
            m = client.models(request_id=rid)
            assert m.ids == ("Qwen4-35B-A3B-FP8",)
            assert m.request_id == rid
            return (rid, 3)
        snap = client.metrics(request_id=rid)
        assert snap["q4engine_requests_total"] == pytest.approx(128.0)
        assert snap.request_id == rid
        return (rid, 4)

    with Q4EngineClient(base_url, timeout=10.0) as client:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(worker, range(24)))

    assert len(results) == 24
    assert len({rid for rid, _ in results}) == 24


def test_malformed_sse_lines_handling() -> None:
    """Test unknown fields, bare lines, no-space data, invalid JSON, and non-object JSON."""
    payload_mode: dict[str, bytes] = {}

    class _BadSSEHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            if length:
                self.rfile.read(length)
            body = payload_mode["bytes"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("X-Request-Id", "req-sse-edge")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _BadSSEHandler)
    server.daemon_threads = True
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    host, port = server.server_address
    valid_chunk = json.dumps(
        {
            "id": "chatcmpl-ok",
            "object": "chat.completion.chunk",
            "created": 1700000500,
            "model": "m",
            "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
        }
    )
    try:
        with Q4EngineClient(f"http://{host}:{port}") as client:
            # 1) Bare garbage line, unknown field, id/retry, comment, and no-space `data:` are tolerated.
            payload_mode["bytes"] = (
                ": keep-alive\n"
                "bare-garbage-line\n"
                "id: 42\n"
                "retry: 1000\n"
                "unknown: ignored\n\n"
                f"data:{valid_chunk}\n\n"
                "data:[DONE]\n\n"
            ).encode()
            with client.chat_completions([{"role": "user", "content": "ok"}], stream=True) as st:
                assert st.collect().content == "ok"

            # 2) Multi-line JSON split across two `data:` lines parses cleanly.
            part1, part2 = valid_chunk[:20], valid_chunk[20:]
            payload_mode["bytes"] = (
                f"data: {part1}\ndata: {part2}\n\ndata: [DONE]\n\n"
            ).encode()
            with client.chat_completions([{"role": "user", "content": "multi"}], stream=True) as st:
                assert st.collect().content == "ok"

            # 3) Invalid JSON raises Q4StreamError with raw_event attached.
            payload_mode["bytes"] = b"data: {not-valid-json\n\n"
            with pytest.raises(Q4StreamError, match="invalid JSON") as exc1:
                with client.chat_completions([{"role": "user", "content": "bad"}], stream=True) as st:
                    list(st)
            assert exc1.value.raw_event == "{not-valid-json"

            # 4) Valid JSON but non-object raises Q4StreamError.
            payload_mode["bytes"] = b"data: [1, 2, 3]\n\n"
            with pytest.raises(Q4StreamError, match="expected JSON object") as exc2:
                with client.chat_completions([{"role": "user", "content": "list"}], stream=True) as st:
                    list(st)
            assert exc2.value.raw_event == "[1, 2, 3]"

            # 5) Bare empty `data:` line raises Q4StreamError.
            payload_mode["bytes"] = b"data:\n\n"
            with pytest.raises(Q4StreamError, match="invalid JSON"):
                with client.chat_completions([{"role": "user", "content": "empty"}], stream=True) as st:
                    list(st)

            # A clean TCP EOF must not turn a truncated generation into a success.
            payload_mode["bytes"] = b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n'
            with client.chat_completions([{"role": "user", "content": "cut"}], stream=True) as st:
                with pytest.raises(Q4StreamError, match="ended before") as exc:
                    st.collect()
                assert exc.value.request_id == "req-sse-edge"
                assert st.closed and st.content == "part"

            # A final choice may still be followed by usage. Require the sentinel.
            payload_mode["bytes"] = b'data: {"choices":[{"text":"ok","finish_reason":"stop"}]}\n\n'
            with client.completions("cut", stream=True) as st:
                with pytest.raises(Q4StreamError, match="ended before"):
                    list(st)
                assert st.closed and st.text == "ok"

            # Accept a complete terminal marker even without a trailing blank line.
            payload_mode["bytes"] += b"data: [DONE]"
            with client.completions("ok", stream=True) as st:
                assert st.collect().text == "ok"
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)


def test_tool_call_dict_and_empty_arguments() -> None:
    tc_dict = sdk.ToolCall.from_dict(
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}}
    )
    assert tc_dict.function.arguments == '{"x":1}'
    assert tc_dict.function.parsed_arguments() == {"x": 1}

    tc_empty = sdk.ToolCall.from_dict(
        {"id": "c2", "type": "function", "function": {"name": "noop", "arguments": ""}}
    )
    assert tc_empty.function.parsed_arguments() == {}


def test_package_metadata_py_typed_and_default_base_url() -> None:
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    pkg_dir = PYTHON_DIR / "q4engine_client"
    assert (pkg_dir / "py.typed").is_file()
    assert not (PYTHON_DIR / "q4engine_client.py").exists()

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert sdk.__version__ == pyproject["project"]["version"]

    with Q4EngineClient() as client:
        assert client.base_url == "http://127.0.0.1:31004"
        headers = client._build_headers(
            request_id="req-ua",
            accept="application/json",
            has_json_body=True,
            extra_headers=None,
        )
        assert headers["User-Agent"] == f"q4engine-python-sdk/{sdk.__version__}"


def test_header_case_insensitive_deduplication() -> None:
    with Q4EngineClient(
        "http://127.0.0.1:31004",
        api_key="base-key",
        default_headers={
            "authorization": "Bearer default-key",
            "x-request-id": "default-rid",
            "user-agent": "custom-ua/1.0",
        },
    ) as client:
        headers = client._build_headers(
            request_id="call-rid",
            accept="application/json",
            has_json_body=True,
            extra_headers={"AUTHORIZATION": "Bearer override-key"},
        )
        lower_keys = [k.lower() for k in headers]
        assert len(lower_keys) == len(set(lower_keys))
        assert headers["AUTHORIZATION"] == "Bearer override-key"
        assert headers["X-Request-Id"] == "call-rid"
        assert headers["user-agent"] == "custom-ua/1.0"

        headers_override_rid = client._build_headers(
            request_id="call-rid",
            accept="application/json",
            has_json_body=False,
            extra_headers={"x-request-id": "extra-rid"},
        )
        lower_keys2 = [k.lower() for k in headers_override_rid]
        assert len(lower_keys2) == len(set(lower_keys2))
        assert headers_override_rid["x-request-id"] == "extra-rid"


def test_keep_alive_connection_reuse_and_stale_recovery() -> None:
    conn_count = 0
    count_lock = threading.Lock()
    drop_next_reused = False

    class _KeepAliveServer(ThreadingHTTPServer):
        def process_request_thread(self, request: Any, client_address: Any) -> None:
            nonlocal conn_count
            with count_lock:
                conn_count += 1
            super().process_request_thread(request, client_address)

    class _KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            nonlocal drop_next_reused
            length = int(self.headers.get("Content-Length") or "0")
            if length:
                self.rfile.read(length)
            if drop_next_reused:
                drop_next_reused = False
                self.close_connection = True
                return
            raw = json.dumps(
                {
                    "id": "chatcmpl-ka",
                    "object": "chat.completion",
                    "created": 1700000600,
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header(
                "Connection",
                "close"
                if self.headers.get("Connection", "").lower() == "close"
                else "keep-alive",
            )
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

    server = _KeepAliveServer(("127.0.0.1", 0), _KeepAliveHandler)
    server.daemon_threads = True
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.02},
        daemon=True,
    )
    thread.start()
    host, port = server.server_address
    url = f"http://{host}:{port}"
    try:
        # keep_alive=True reuses a single TCP connection across sequential calls.
        with Q4EngineClient(url, keep_alive=True, max_retries=0) as client:
            for _ in range(3):
                assert client.chat_completions([{"role": "user", "content": "hi"}]).content == "ok"
            assert conn_count == 1

            # If the pooled keep-alive socket drops before response, SDK retries once transparently.
            drop_next_reused = True
            assert (
                client.chat_completions([{"role": "user", "content": "recover"}]).content == "ok"
            )
            assert conn_count == 2

        # keep_alive=False opens a new TCP connection per call.
        conn_count = 0
        with Q4EngineClient(url, keep_alive=False) as client_no_ka:
            for _ in range(3):
                assert (
                    client_no_ka.chat_completions([{"role": "user", "content": "hi"}]).content
                    == "ok"
                )
            assert conn_count == 3
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_total_timeout_caps_retries_and_retry_after(mock_server) -> None:
    base_url, state = mock_server
    state.fail_503_remaining = 5
    state.retry_after_header = "30"
    sleeps: list[float] = []
    with Q4EngineClient(
        base_url,
        max_retries=5,
        timeout=5.0,
        total_timeout=0.5,
        sleep_fn=sleeps.append,
    ) as client:
        with pytest.raises(Q4TimeoutError, match="total_timeout"):
            client.chat_completions([{"role": "user", "content": "capped"}])
    # Refuses to sleep for 30s when total_timeout=0.5s.
    assert sleeps == []
    assert len(state.requests) == 1


def test_real_q4_serve_dry_run_contract() -> None:
    """Contract test against real build/q4_serve --dry-run (0 MiB VRAM)."""
    import os
    import socket
    import subprocess

    q4_serve_bin = REPO_ROOT / "build" / "q4_serve"
    if not q4_serve_bin.is_file() or not os.access(q4_serve_bin, os.X_OK):
        pytest.skip("build/q4_serve not present")

    env_model_dir = os.environ.get("Q4_MODEL_DIR", "").strip()
    if not env_model_dir:
        pytest.skip("Q4_MODEL_DIR not set for q4_serve --dry-run")
    model_dir = Path(env_model_dir)
    if not (model_dir / "tokenizer-compat" / "tokenizer.json").is_file():
        pytest.skip("model tokenizer not available for q4_serve --dry-run")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    proc = subprocess.Popen(
        [
            str(q4_serve_bin),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dry-run",
            "--model",
            str(model_dir),
            "--max-kv-pages",
            "16",
            "--max-batch-size",
            "4",
            "--max-resident-states",
            "4",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        with Q4EngineClient(f"http://127.0.0.1:{port}", timeout=10.0) as client:
            ready = client.wait_until_ready(timeout=15.0, poll_interval=0.1)
            assert ready.ok and ready.ready

            health = client.health()
            assert health.ok and health.status_code == 200

            ver = client.version()
            assert isinstance(ver.get("version"), str) and ver["version"]

            models = client.models()
            assert len(models.data) >= 1
            assert models.ids[0]

            snap = client.metrics()
            assert "q4engine_requests_total" in snap
            assert snap.get("q4engine_dry_run") == pytest.approx(1.0)

            chat = client.chat_completions(
                [{"role": "user", "content": "Say hi."}],
                model=models.ids[0],
                max_tokens=8,
                temperature=0.0,
            )
            assert isinstance(chat, ChatCompletionResponse)
            assert chat.content is not None
            assert chat.usage is not None
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
