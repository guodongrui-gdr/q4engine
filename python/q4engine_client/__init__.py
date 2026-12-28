"""Zero-dependency production Python client for Q4Engine (`q4_serve`).

Uses only the Python 3 standard library. Supports:
- Synchronous & streaming SSE `/v1/chat/completions` (including `<think>` tags,
  structured `reasoning_content`, `tool_calls`, `response_format`, and
  `stream_options={"include_usage": True}`).
- Synchronous & streaming SSE `/v1/completions`.
- `/v1/models` and `/v1/models/{id}`.
- `/health`, `/ready`, and `/metrics` (with a full Prometheus text format parser).
- Automatic/custom `X-Request-Id` propagation and capture.
- Bearer `api_key` authentication (`Authorization: Bearer ...`).
- HTTP Keep-Alive connection reuse with safe stale-socket recovery.
- Retry on HTTP 503 / `Retry-After` / safe transient errors with gradually increasing wait times
  and optional `total_timeout` deadline enforcement.
- Per-request timeout enforcement and clean mid-stream cancellation via
  `stream.close()`, context managers, `client.close()`, or `cancel_event`.
"""

from __future__ import annotations

from .client import Q4EngineClient, __version__
from .errors import (
    Q4APIError,
    Q4AuthenticationError,
    Q4BadRequestError,
    Q4CancelledError,
    Q4ConnectionError,
    Q4EngineError,
    Q4InternalServerError,
    Q4NotFoundError,
    Q4PayloadTooLargeError,
    Q4PermissionError,
    Q4RateLimitError,
    Q4ServiceUnavailableError,
    Q4StreamError,
    Q4TimeoutError,
    Q4UnprocessableEntityError,
    parse_retry_after,
)
from .models import (
    ChatChoice,
    ChatCompletionResponse,
    ChatMessage,
    ChatStreamChunk,
    ChatStreamDelta,
    CompletionChoice,
    CompletionResponse,
    CompletionStreamChunk,
    HealthStatus,
    MetricSample,
    MetricsSnapshot,
    ModelInfo,
    ModelList,
    ThinkTagParser,
    ToolCall,
    ToolCallFunction,
    Usage,
    parse_prometheus_metrics,
)
from .sse import ChatCompletionStream, CompletionStream

__all__ = [
    "__version__",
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
    "Usage",
    "ToolCallFunction",
    "ToolCall",
    "ChatMessage",
    "ChatChoice",
    "ChatCompletionResponse",
    "ChatStreamDelta",
    "ChatStreamChunk",
    "ChatCompletionStream",
    "CompletionChoice",
    "CompletionResponse",
    "CompletionStreamChunk",
    "CompletionStream",
    "ModelInfo",
    "ModelList",
    "HealthStatus",
    "MetricSample",
    "MetricsSnapshot",
    "ThinkTagParser",
    "parse_prometheus_metrics",
    "parse_retry_after",
    "Q4EngineClient",
]
