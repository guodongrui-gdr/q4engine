"""Exception hierarchy and HTTP error/Retry-After helpers for Q4Engine SDK."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from datetime import timezone
from email.utils import parsedate_to_datetime

__all__ = [
    "Q4EngineError",
    "Q4ConnectionError",
    "Q4TimeoutError",
    "Q4CancelledError",
    "Q4StreamError",
    "Q4APIError",
    "Q4BadRequestError",
    "Q4AuthenticationError",
    "Q4PermissionError",
    "Q4NotFoundError",
    "Q4PayloadTooLargeError",
    "Q4UnprocessableEntityError",
    "Q4RateLimitError",
    "Q4ServiceUnavailableError",
    "Q4InternalServerError",
    "parse_retry_after",
]


class Q4EngineError(Exception):
    """Base exception for all Q4Engine client errors."""


class Q4ConnectionError(Q4EngineError):
    """Raised on network, socket, DNS, or connection-drop failures."""

    def __init__(self, message: str, *, request_id: str | None = None) -> None:
        super().__init__(message)
        self.request_id = request_id


class Q4TimeoutError(Q4ConnectionError, TimeoutError):
    """Raised when a request or stream read exceeds its configured timeout."""


class Q4CancelledError(Q4EngineError):
    """Raised when an in-flight request is cancelled via cancel_event or close()."""

    def __init__(
        self,
        message: str = "request cancelled",
        *,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.request_id = request_id


class Q4StreamError(Q4EngineError):
    """Raised on malformed SSE data or mid-stream server error events."""

    def __init__(
        self,
        message: str,
        *,
        request_id: str | None = None,
        raw_event: str | None = None,
    ) -> None:
        super().__init__(message)
        self.request_id = request_id
        self.raw_event = raw_event


class Q4APIError(Q4EngineError):
    """Raised on non-2xx HTTP responses from the server."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str | None = None,
        code: str | int | None = None,
        body: str = "",
        headers: Mapping[str, str] | None = None,
        request_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.body = body
        self.headers = dict(headers) if headers else {}
        self.request_id = request_id
        self.retry_after = retry_after


class Q4BadRequestError(Q4APIError):
    """HTTP 400 Bad Request."""


class Q4AuthenticationError(Q4APIError):
    """HTTP 401 Unauthorized."""


class Q4PermissionError(Q4APIError):
    """HTTP 403 Forbidden."""


class Q4NotFoundError(Q4APIError):
    """HTTP 404 Not Found."""


class Q4PayloadTooLargeError(Q4APIError):
    """HTTP 413 Payload Too Large."""


class Q4UnprocessableEntityError(Q4APIError):
    """HTTP 422 Unprocessable Entity."""


class Q4RateLimitError(Q4APIError):
    """HTTP 429 Too Many Requests."""


class Q4ServiceUnavailableError(Q4APIError):
    """HTTP 503 Service Unavailable."""


class Q4InternalServerError(Q4APIError):
    """HTTP 5xx Server Error."""


_STATUS_ERROR_MAP: dict[int, type[Q4APIError]] = {
    400: Q4BadRequestError,
    401: Q4AuthenticationError,
    403: Q4PermissionError,
    404: Q4NotFoundError,
    413: Q4PayloadTooLargeError,
    422: Q4UnprocessableEntityError,
    429: Q4RateLimitError,
    503: Q4ServiceUnavailableError,
}


def parse_retry_after(
    value: str | None,
    *,
    now: float | None = None,
) -> float | None:
    """Parse an HTTP `Retry-After` header (delta-seconds or HTTP-date)."""
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        if math.isnan(secs) or math.isinf(secs):
            return None
        return max(0.0, secs)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now_ts = time.time() if now is None else now
        return max(0.0, dt.timestamp() - now_ts)
    except (TypeError, ValueError, OverflowError):
        return None


def _make_api_error(
    status_code: int,
    reason: str,
    body_text: str,
    headers: Mapping[str, str],
    request_id: str | None,
) -> Q4APIError:
    message = reason or f"HTTP {status_code}"
    error_type: str | None = None
    code: str | int | None = None
    if body_text:
        try:
            payload = json.loads(body_text)
            if isinstance(payload, dict):
                err = payload.get("error")
                if isinstance(err, dict):
                    if isinstance(err.get("message"), str) and err["message"]:
                        message = err["message"]
                    if isinstance(err.get("type"), str):
                        error_type = err["type"]
                    if err.get("code") is not None:
                        code = err["code"]
                elif isinstance(err, str) and err:
                    message = err
                elif isinstance(payload.get("message"), str) and payload["message"]:
                    message = payload["message"]
                elif isinstance(payload.get("detail"), str) and payload["detail"]:
                    message = payload["detail"]
        except json.JSONDecodeError:
            snippet = body_text.strip()[:256]
            if snippet:
                message = snippet

    retry_after = parse_retry_after(headers.get("retry-after"))
    err_cls = _STATUS_ERROR_MAP.get(status_code)
    if err_cls is None:
        err_cls = Q4InternalServerError if status_code >= 500 else Q4APIError
    return err_cls(
        status_code=status_code,
        message=message,
        error_type=error_type,
        code=code,
        body=body_text,
        headers=headers,
        request_id=request_id,
        retry_after=retry_after,
    )
