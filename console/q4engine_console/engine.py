"""The only HTTP client carrying engine credentials. All routes are fixed by the server."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator

import httpx
from fastapi import HTTPException

from .metrics import Record
from .settings import Settings


def bearer(value: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {value}"} if value else {}


def _detail(response: httpx.Response) -> str:
    if response.status_code == 409:
        return "Configuration changed or an update is in progress. Refresh and validate again."
    if response.status_code == 401:
        return "Check the configured engine key"
    if response.status_code == 404:
        return "This engine does not expose the requested management operation"
    if response.status_code == 400:
        try:
            error = response.json()["error"]["message"]
            if re.fullmatch(r"Invalid or unsupported value for [a-z_]{1,64}", error):
                return str(error)
            if error in (
                "Configuration exceeds the 96 GiB memory budget",
                "Hy4.1 batch size exceeds the available KV or SWA capacity",
            ):
                return str(error)
        except (ValueError, TypeError, KeyError):
            pass
        return "Invalid or unsupported configuration"
    return "Engine operation failed. Check the service status before retrying."


def _context_error(event: object) -> bool:
    # Backend exception text may include user data. Only return a fixed category.
    if not isinstance(event, dict) or not isinstance(event.get("error"), dict):
        return False
    message = event["error"].get("message")
    return isinstance(message, str) and message.startswith(
        (
            "Context length exceeded.",
            "prompt_ids + max_tokens exceeds ",
            "Hy41EngineBackend: prompt and requested output exceed the KV Cache token limit",
        )
    )


async def _chat_error(response: httpx.Response) -> HTTPException:
    status = response.status_code
    if status in (400, 422):
        data = bytearray()
        try:
            async for chunk in response.aiter_bytes():
                if len(data) + len(chunk) > 4096:
                    return HTTPException(422, "chat_invalid")
                data.extend(chunk)
            if _context_error(json.loads(data)):
                return HTTPException(422, "chat_context")
        except (ValueError, RecursionError, httpx.HTTPError):
            pass
        return HTTPException(422, "chat_invalid")
    if status in (401, 403):
        # Do not expire a valid Console session for an engine credential error.
        return HTTPException(502, "chat_auth")
    if status == 413:
        return HTTPException(413, "chat_size")
    if status in (408, 504):
        return HTTPException(504, "chat_timeout")
    if status in (429, 503):
        return HTTPException(503, "chat_busy")
    return HTTPException(502, "chat_unavailable")


class Engine:
    def __init__(self, settings: Settings):
        self.client = httpx.AsyncClient(
            base_url=settings.engine_url,
            timeout=3.0,
            trust_env=False,
            follow_redirects=False,
            limits=httpx.Limits(max_connections=24, max_keepalive_connections=8),
        )
        self.admin_headers = bearer(settings.admin_key)
        self.api_headers = bearer(settings.api_key)
        self._trace_grant = ""

    async def get(self, path: str) -> httpx.Response:
        if path.startswith("/admin/"):
            headers = self.admin_headers
        else:
            headers = self.api_headers if path not in ("/health", "/ready") else {}
        response = await self.client.get(path, headers=headers)
        if path.partition("?")[0] == "/admin/requests" and self.admin_headers:
            # Only the authenticated trace feed can opt a local chat into correlation.
            grant = response.headers.get("X-Q4-Trace-Grant", "")
            self._trace_grant = (
                grant if response.is_success and re.fullmatch("[0-9a-f]{32}", grant) else ""
            )
        return response

    async def admin(
        self, path: str, payload: Record | None = None, condition: Record | None = None
    ) -> Record:
        if not self.admin_headers:
            raise HTTPException(403, "Management key required")
        headers = self.admin_headers.copy()
        if condition and condition.get("run_id"):
            headers.update(
                {"X-Q4-Run-Id": condition["run_id"], "X-Q4-Revision": str(condition["revision"])}
            )
        if payload is None:
            response = await self.get(path)
        else:
            response = await self.client.post(path, json=payload, headers=headers, timeout=630)
        if not response.is_success:
            code = (
                response.status_code
                if response.is_client_error and response.status_code != 401
                else 502
            )
            raise HTTPException(code, _detail(response))
        try:
            result = response.json()
        except (ValueError, RecursionError):
            raise HTTPException(502, "Invalid engine response") from None
        if not isinstance(result, dict):
            raise HTTPException(502, "Invalid engine response")
        return result

    async def open_chat(self, body: Record) -> httpx.Response:
        headers = self.api_headers.copy()
        if self._trace_grant:
            headers["X-Q4-Trace-Grant"] = self._trace_grant
        request = self.client.build_request(
            "POST",
            "/v1/chat/completions",
            json=body,
            headers=headers,
            timeout=httpx.Timeout(600, connect=5, pool=5),
        )
        try:
            response = await self.client.send(request, stream=True)
        except httpx.TimeoutException:
            raise HTTPException(504, "chat_timeout") from None
        except httpx.HTTPError:
            raise HTTPException(502, "chat_unavailable") from None
        if not response.is_success or not response.headers.get("content-type", "").startswith(
            "text/event-stream"
        ):
            try:
                error = await _chat_error(response)
            finally:
                await response.aclose()
            raise error
        return response

    def chat_headers(self, response: httpx.Response) -> dict[str, str]:
        headers = {"X-Accel-Buffering": "no"}
        run_id = response.headers.get("X-Q4-Run-Id", "")
        request_id = response.headers.get("X-Q4-Request-Id", "")
        if (
            self._trace_grant
            and run_id != self._trace_grant
            and re.fullmatch("[0-9a-f]{32}", run_id)
            and re.fullmatch("[1-9][0-9]{0,15}", request_id)
            and int(request_id) <= 2**53 - 1
        ):
            headers.update({"X-Q4-Run-Id": run_id, "X-Q4-Request-Id": request_id})
        return headers


async def chat_stream(response: httpx.Response) -> AsyncIterator[bytes]:
    """Close the upstream stream promptly on user cancellation or browser disconnect."""
    failure = b'data: {"error":{"message":"Stream interrupted"}}\n\n'
    try:
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                yield b"data: [DONE]\n\n"
                return
            # A failure after HTTP 200 may include the engine's raw exception message.
            event = json.loads(payload)
            if not isinstance(event, dict) or "error" in event:
                if _context_error(event):
                    failure = b'data: {"error":{"code":"chat_context"}}\n\n'
                break
            yield (line + "\n\n").encode()
    except httpx.TimeoutException:
        failure = b'data: {"error":{"code":"chat_timeout"}}\n\n'
    except (httpx.HTTPError, ValueError, RecursionError):
        pass
    finally:
        await response.aclose()
    yield failure
