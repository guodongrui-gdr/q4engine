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

    async def get(self, path: str) -> httpx.Response:
        if path.startswith("/admin/"):
            headers = self.admin_headers
        else:
            headers = self.api_headers if path not in ("/health", "/ready") else {}
        return await self.client.get(path, headers=headers)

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
        request = self.client.build_request(
            "POST",
            "/v1/chat/completions",
            json=body,
            headers=self.api_headers,
            timeout=httpx.Timeout(600, connect=5, pool=5),
        )
        response = await self.client.send(request, stream=True)
        if not response.is_success or not response.headers.get("content-type", "").startswith(
            "text/event-stream"
        ):
            await response.aclose()
            raise HTTPException(
                502, f"Engine rejected the chat request (HTTP {response.status_code})"
            )
        return response


async def chat_stream(response: httpx.Response) -> AsyncIterator[bytes]:
    """Close the upstream stream promptly on user cancellation or browser disconnect."""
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
                break
            yield (line + "\n\n").encode()
    except (httpx.HTTPError, ValueError, RecursionError):
        pass
    finally:
        await response.aclose()
    yield b'data: {"error":{"message":"Stream interrupted"}}\n\n'
