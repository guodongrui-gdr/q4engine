"""Chat errors and correlation never pass untrusted upstream fields to the browser."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException

from q4engine_console.engine import Engine, chat_stream
from q4engine_console.settings import Settings


@pytest.mark.parametrize(
    ("status", "message", "expected", "detail"),
    [
        (400, "Context length exceeded. PRIVATE", 422, "chat_context"),
        (400, "prompt_ids + max_tokens exceeds max_seq_len", 422, "chat_context"),
        (400, "PRIVATE", 422, "chat_invalid"),
        (422, "PRIVATE" * 1024, 422, "chat_invalid"),
        (401, "PRIVATE", 502, "chat_auth"),
        (413, "PRIVATE", 413, "chat_size"),
        (429, "PRIVATE", 503, "chat_busy"),
        (503, "PRIVATE", 503, "chat_busy"),
        (504, "PRIVATE", 504, "chat_timeout"),
        (500, "PRIVATE", 502, "chat_unavailable"),
        (200, "PRIVATE", 502, "chat_unavailable"),
    ],
)
async def test_safe_engine_errors(
    tmp_path: Path, status: int, message: str, expected: int, detail: str
) -> None:
    engine = Engine(Settings(tmp_path))
    response = httpx.Response(status, json={"error": {"message": message}})
    await engine.client.aclose()
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(lambda _: response)
    ) as client:
        engine.client = client
        with pytest.raises(HTTPException) as caught:
            await engine.open_chat({})
        assert (caught.value.status_code, caught.value.detail) == (expected, detail)
        assert response.is_closed


class Timeout(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'data: {"choices":[]}\n\n'
        raise httpx.ReadTimeout("PRIVATE")


@pytest.mark.parametrize(
    ("error", "expected", "detail"),
    [
        (httpx.ConnectTimeout("PRIVATE"), 504, "chat_timeout"),
        (httpx.ConnectError("PRIVATE"), 502, "chat_unavailable"),
    ],
)
async def test_connection_failure(
    tmp_path: Path, error: httpx.HTTPError, expected: int, detail: str
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error

    engine = Engine(Settings(tmp_path))
    await engine.client.aclose()
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(fail)
    ) as client:
        engine.client = client
        with pytest.raises(HTTPException) as caught:
            await engine.open_chat({})
        assert (caught.value.status_code, caught.value.detail) == (expected, detail)


async def test_stream_timeout_and_context_errors() -> None:
    response = httpx.Response(200, stream=Timeout())
    assert [chunk async for chunk in chat_stream(response)] == [
        b'data: {"choices":[]}\n\n',
        b'data: {"error":{"code":"chat_timeout"}}\n\n',
    ]
    assert response.is_closed
    response = httpx.Response(
        200, text='data: {"error":{"message":"Context length exceeded. PRIVATE"}}\n\n'
    )
    assert [chunk async for chunk in chat_stream(response)] == [
        b'data: {"error":{"code":"chat_context"}}\n\n'
    ]
    assert response.is_closed


async def test_trace_grant_stays_on_the_chat_route(tmp_path: Path) -> None:
    engine = Engine(Settings(tmp_path, api_key="api", admin_key="admin"))
    await engine.client.aclose()
    grant = "a" * 32
    authenticated = True
    grant_name = "X-Q4-Trace-Grant"
    run_name, id_name = "X-Q4-Run-Id", "X-Q4-Request-Id"
    buffering = {"X-Accel-Buffering": "no"}

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            assert request.headers["Authorization"] == "Bearer api"
            assert request.headers.get(grant_name) == (grant if authenticated else None)
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "text/event-stream",
                    run_name: "b" * 32,
                    id_name: "17",
                    grant_name: grant,
                },
            )
        assert grant_name not in request.headers
        if request.url.path == "/admin/requests":
            assert request.headers["Authorization"] == "Bearer admin"
            return httpx.Response(200 if authenticated else 401, headers={grant_name: grant})
        return httpx.Response(200)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)
    ) as client:
        engine.client = client
        await engine.get("/admin/requests?after=0")
        await engine.get("/metrics")
        reply = await engine.open_chat({})
        assert engine.chat_headers(reply) == {**buffering, run_name: "b" * 32, id_name: "17"}
        for key, value in (
            (id_name, "0"),
            (id_name, str(2**53)),
            (run_name, "bad"),
            (run_name, grant),
        ):
            assert (
                engine.chat_headers(httpx.Response(200, headers={**reply.headers, key: value}))
                == buffering
            )
        await reply.aclose()
        authenticated = False
        await engine.get("/admin/requests")
        reply = await engine.open_chat({})
        assert engine.chat_headers(reply) == buffering
        await reply.aclose()
