"""Main HTTP/SSE client implementation for Q4Engine (`q4_serve`)."""

from __future__ import annotations

import http.client
import json
import os
import random
import socket
import ssl
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import quote, urlsplit

from .errors import (
    Q4CancelledError,
    Q4ConnectionError,
    Q4EngineError,
    Q4TimeoutError,
    _make_api_error,
)
from .models import (
    ChatCompletionResponse,
    CompletionChoice,
    CompletionResponse,
    HealthStatus,
    MetricsSnapshot,
    ModelInfo,
    ModelList,
    Usage,
    _parse_chat_completion_response,
    parse_prometheus_metrics,
)
from .sse import (
    ChatCompletionStream,
    CompletionStream,
    _abort_connection,
    _BaseSSEStream,
    _CancelWatcher,
    _shutdown_sockets,
)

__version__ = "0.1.0"
__all__ = ["Q4EngineClient", "__version__"]

_DEFAULT_BASE_URL = "http://127.0.0.1:31004"
_DEFAULT_RETRY_STATUSES: tuple[int, ...] = (503, 502, 504, 429)
_IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "PUT", "DELETE"})
_SAFE_PRE_SEND_NETWORK_ERRORS = (ConnectionRefusedError, socket.gaierror)


def _set_header_ci(headers: dict[str, str], key: str, value: str) -> None:
    """Insert `key: value`, replacing any existing key that matches case-insensitively."""
    lower = key.lower()
    for existing in [k for k in headers if k.lower() == lower]:
        del headers[existing]
    headers[key] = value


class Q4EngineClient:
    """Zero-dependency production HTTP/SSE client for Q4Engine (`q4_serve`)."""

    def __init__(
        self,
        base_url: str = _DEFAULT_BASE_URL,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        total_timeout: float | None = None,
        max_retries: int = 3,
        backoff_initial: float = 0.25,
        backoff_max: float = 10.0,
        backoff_multiplier: float = 2.0,
        backoff_jitter: float = 0.1,
        retry_after_max: float = 60.0,
        retry_statuses: Sequence[int] = _DEFAULT_RETRY_STATUSES,
        retry_on_timeout: bool = False,
        retry_unsafe_network_errors: bool = False,
        keep_alive: bool = True,
        max_idle_conns: int = 8,
        default_model: str | None = None,
        default_headers: Mapping[str, str] | None = None,
        verify_ssl: bool = True,
        ssl_context: ssl.SSLContext | None = None,
        request_id_factory: Callable[[], str] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        parsed = urlsplit(base_url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"invalid base_url: {base_url!r}")

        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        raw_path = parsed.path.rstrip("/")
        if raw_path.endswith("/v1"):
            self._base_path = raw_path[:-3]
        else:
            self._base_path = raw_path
        self.base_url = f"{self._scheme}://{parsed.netloc}{self._base_path}"

        self.api_key = api_key
        self.timeout = float(timeout)
        self.total_timeout = float(total_timeout) if total_timeout is not None else None
        self.max_retries = max(0, int(max_retries))
        self.backoff_initial = max(0.0, float(backoff_initial))
        self.backoff_max = max(0.0, float(backoff_max))
        self.backoff_multiplier = max(1.0, float(backoff_multiplier))
        self.backoff_jitter = max(0.0, float(backoff_jitter))
        self.retry_after_max = max(0.0, float(retry_after_max))
        self.retry_statuses = frozenset(int(s) for s in retry_statuses)
        self.retry_on_timeout = bool(retry_on_timeout)
        self.retry_unsafe_network_errors = bool(retry_unsafe_network_errors)
        self.keep_alive = bool(keep_alive)
        self.max_idle_conns = max(0, int(max_idle_conns))
        self.default_model = default_model
        self._default_headers = dict(default_headers) if default_headers else {}
        self._request_id_factory = request_id_factory or (
            lambda: f"req-{uuid.uuid4().hex[:16]}"
        )
        self._sleep_fn = sleep_fn or time.sleep

        if self._scheme == "https":
            if ssl_context is not None:
                self._ssl_context: ssl.SSLContext | None = ssl_context
            elif verify_ssl:
                self._ssl_context = ssl.create_default_context()
            else:
                self._ssl_context = ssl._create_unverified_context()
        else:
            self._ssl_context = None

        self._lock = threading.Lock()
        self._closed = False
        self._active_conns: set[http.client.HTTPConnection] = set()
        self._idle_conns: list[http.client.HTTPConnection] = []
        self._active_streams: set[_BaseSSEStream] = set()

    @classmethod
    def from_env(cls, **kwargs: Any) -> Q4EngineClient:
        """Construct a client using `Q4_BASE_URL`, `Q4_API_KEY`, `Q4_TIMEOUT`, `Q4_MODEL`."""
        base_url = kwargs.pop(
            "base_url",
            os.environ.get("Q4_BASE_URL", _DEFAULT_BASE_URL),
        )
        api_key = kwargs.pop("api_key", os.environ.get("Q4_API_KEY"))
        timeout_env = os.environ.get("Q4_TIMEOUT")
        if "timeout" not in kwargs and timeout_env:
            kwargs["timeout"] = float(timeout_env)
        if "default_model" not in kwargs and os.environ.get("Q4_MODEL"):
            kwargs["default_model"] = os.environ["Q4_MODEL"]
        return cls(base_url=base_url, api_key=api_key, **kwargs)

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Close the client, drain pooled idle sockets, and abort active connections/streams."""
        with self._lock:
            self._closed = True
            streams = list(self._active_streams)
            self._active_streams.clear()
            conns = list(self._active_conns)
            self._active_conns.clear()
            idle = list(self._idle_conns)
            self._idle_conns.clear()
        for stream in streams:
            stream.cancel()
        for conn in conns:
            _abort_connection(conn)
        for conn in idle:
            _abort_connection(conn)

    def __enter__(self) -> Q4EngineClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Transport, connection pool & retry core
    # ------------------------------------------------------------------

    def _build_path(self, endpoint: str) -> str:
        if not endpoint.startswith("/"):
            endpoint = "/" + endpoint
        return f"{self._base_path}{endpoint}"

    def _new_connection(self, timeout: float) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(
                self._host,
                self._port,
                timeout=timeout,
                context=self._ssl_context,
            )
        return http.client.HTTPConnection(
            self._host,
            self._port,
            timeout=timeout,
        )

    def _acquire_connection(
        self,
        timeout: float,
        *,
        allow_reuse: bool,
    ) -> tuple[http.client.HTTPConnection, bool]:
        """Acquire a connection from the idle pool if eligible, else open a fresh one."""
        reused_conn: http.client.HTTPConnection | None = None
        with self._lock:
            if self._closed:
                raise Q4CancelledError("client is closed")
            if allow_reuse and self.keep_alive:
                while self._idle_conns:
                    candidate = self._idle_conns.pop()
                    if candidate.sock is not None:
                        reused_conn = candidate
                        break
                    try:
                        candidate.close()
                    except OSError:
                        pass

        if reused_conn is not None:
            try:
                reused_conn.timeout = timeout
                if reused_conn.sock is not None:
                    reused_conn.sock.settimeout(timeout)
            except OSError:
                _abort_connection(reused_conn)
                reused_conn = None

        if reused_conn is None:
            conn = self._new_connection(timeout)
            is_reused = False
        else:
            conn = reused_conn
            is_reused = True

        with self._lock:
            if self._closed:
                _abort_connection(conn)
                raise Q4CancelledError("client is closed")
            self._active_conns.add(conn)
        return conn, is_reused

    def _release_connection(
        self,
        conn: http.client.HTTPConnection,
        *,
        reusable: bool = False,
    ) -> None:
        pool_it = False
        with self._lock:
            self._active_conns.discard(conn)
            if (
                reusable
                and self.keep_alive
                and not self._closed
                and conn.sock is not None
                and len(self._idle_conns) < self.max_idle_conns
            ):
                self._idle_conns.append(conn)
                pool_it = True
        if not pool_it:
            try:
                conn.close()
            except OSError:
                pass

    def _register_stream(self, stream: _BaseSSEStream) -> None:
        with self._lock:
            if self._closed:
                stream.cancel()
                raise Q4CancelledError("client is closed", request_id=stream.request_id)
            self._active_streams.add(stream)

    def _release_stream(
        self,
        conn: http.client.HTTPConnection,
        stream: _BaseSSEStream,
    ) -> None:
        with self._lock:
            self._active_conns.discard(conn)
            self._active_streams.discard(stream)

    def _build_headers(
        self,
        *,
        request_id: str,
        accept: str,
        has_json_body: bool,
        stream: bool = False,
        extra_headers: Mapping[str, str] | None,
    ) -> dict[str, str]:
        conn_value = "keep-alive" if (self.keep_alive and not stream) else "close"
        headers: dict[str, str] = {
            "Accept": accept,
            "User-Agent": f"q4engine-python-sdk/{__version__}",
            "Connection": conn_value,
            "X-Request-Id": request_id,
        }
        if has_json_body:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for k, v in self._default_headers.items():
            _set_header_ci(headers, k, v)
        if extra_headers:
            for k, v in extra_headers.items():
                _set_header_ci(headers, k, v)
        # Ensure explicit request_id is always respected if not overridden by extra_headers.
        if not any(k.lower() == "x-request-id" for k in (extra_headers or {})):
            _set_header_ci(headers, "X-Request-Id", request_id)
        return headers

    def _compute_retry_delay(
        self,
        attempt: int,
        retry_after: float | None = None,
    ) -> float:
        if retry_after is not None:
            return min(max(0.0, retry_after), self.retry_after_max)
        base = min(
            self.backoff_max,
            self.backoff_initial * (self.backoff_multiplier**attempt),
        )
        if self.backoff_jitter > 0.0 and base > 0.0:
            jitter = random.uniform(0.0, base * self.backoff_jitter)
            return min(self.backoff_max, base + jitter)
        return base

    def _sleep_or_cancel(
        self,
        delay: float,
        cancel_event: threading.Event | None,
        request_id: str,
    ) -> None:
        if delay <= 0.0:
            if cancel_event is not None and cancel_event.is_set():
                raise Q4CancelledError("request cancelled during retry", request_id=request_id)
            return
        if cancel_event is not None:
            if cancel_event.wait(delay):
                raise Q4CancelledError("request cancelled during retry", request_id=request_id)
            return
        self._sleep_fn(delay)

    def _can_retry_network_error(
        self,
        method: str,
        exc: BaseException,
        *,
        reused_conn: bool,
    ) -> bool:
        if method in _IDEMPOTENT_METHODS:
            return True
        if isinstance(exc, _SAFE_PRE_SEND_NETWORK_ERRORS):
            return True
        if reused_conn and isinstance(
            exc,
            (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                BrokenPipeError,
                ConnectionResetError,
            ),
        ):
            return True
        return self.retry_unsafe_network_errors

    def _send_with_retries(
        self,
        method: str,
        endpoint: str,
        *,
        json_body: Mapping[str, Any] | None = None,
        accept: str = "application/json",
        timeout: float | None = None,
        total_timeout: float | None = None,
        request_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
        allow_retries: bool = True,
        stream: bool = False,
    ) -> tuple[
        int,
        str,
        dict[str, str],
        bytes | None,
        str | None,
        http.client.HTTPConnection | None,
        http.client.HTTPResponse | None,
    ]:
        req_id = request_id or self._request_id_factory()
        if extra_headers:
            for k, v in extra_headers.items():
                if k.lower() == "x-request-id" and v and v.strip():
                    req_id = v.strip()
        req_timeout = self.timeout if timeout is None else float(timeout)
        eff_total_timeout = self.total_timeout if total_timeout is None else float(total_timeout)
        deadline = (
            time.monotonic() + eff_total_timeout
            if eff_total_timeout is not None
            else None
        )
        body_bytes = (
            json.dumps(json_body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if json_body is not None
            else None
        )
        headers = self._build_headers(
            request_id=req_id,
            accept=accept,
            has_json_body=body_bytes is not None,
            stream=stream,
            extra_headers=extra_headers,
        )
        path = self._build_path(endpoint)
        max_attempts = (self.max_retries + 1) if allow_retries else 1
        stale_retry_used = False
        attempt = 0

        while attempt < max_attempts:
            if cancel_event is not None and cancel_event.is_set():
                raise Q4CancelledError("request cancelled", request_id=req_id)

            attempt_timeout = req_timeout
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise Q4TimeoutError(
                        f"request {method} {path} exceeded total_timeout={eff_total_timeout}s",
                        request_id=req_id,
                    )
                attempt_timeout = min(req_timeout, remaining)

            conn, reused_conn = self._acquire_connection(
                attempt_timeout,
                allow_reuse=not stream,
            )
            def _cancel_conn(c: http.client.HTTPConnection = conn) -> None:
                _shutdown_sockets(c)

            watcher = _CancelWatcher(cancel_event, _cancel_conn)
            watcher.start()
            keep_open = False
            reusable = False
            try:
                conn.request(method, path, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                raw_echo = resp_headers.get("x-request-id")
                echoed_req_id = raw_echo.strip() if raw_echo and raw_echo.strip() else req_id

                if stream and 200 <= resp.status < 300:
                    watcher.stop()
                    keep_open = True
                    return (
                        resp.status,
                        resp.reason,
                        resp_headers,
                        None,
                        echoed_req_id,
                        conn,
                        resp,
                    )

                raw_body = b"" if method == "HEAD" else resp.read()
                watcher.stop()

                conn_hdr = resp_headers.get("connection", "").lower()
                reusable = (
                    self.keep_alive
                    and not stream
                    and not getattr(resp, "will_close", True)
                    and "close" not in conn_hdr
                    and resp.isclosed()
                )

                if 200 <= resp.status < 300:
                    return (
                        resp.status,
                        resp.reason,
                        resp_headers,
                        raw_body,
                        echoed_req_id,
                        None,
                        None,
                    )

                body_text = raw_body.decode("utf-8", errors="replace")
                api_err = _make_api_error(
                    resp.status,
                    resp.reason,
                    body_text,
                    resp_headers,
                    echoed_req_id,
                )

                if (
                    allow_retries
                    and resp.status in self.retry_statuses
                    and attempt + 1 < max_attempts
                ):
                    delay = self._compute_retry_delay(attempt, api_err.retry_after)
                    if deadline is not None and time.monotonic() + delay >= deadline:
                        raise Q4TimeoutError(
                            f"request {method} {path} would exceed total_timeout={eff_total_timeout}s during retry",
                            request_id=echoed_req_id,
                        )
                    self._sleep_or_cancel(delay, cancel_event, echoed_req_id)
                    attempt += 1
                    continue

                if not allow_retries and resp.status == 503 and not stream:
                    return (
                        resp.status,
                        resp.reason,
                        resp_headers,
                        raw_body,
                        echoed_req_id,
                        None,
                        None,
                    )
                raise api_err

            except Q4CancelledError:
                watcher.stop()
                raise
            except Q4TimeoutError:
                watcher.stop()
                raise
            except TimeoutError as exc:
                watcher.stop()
                if watcher.triggered or self._closed:
                    raise Q4CancelledError("request cancelled", request_id=req_id) from exc
                if allow_retries and self.retry_on_timeout and attempt + 1 < max_attempts:
                    delay = self._compute_retry_delay(attempt)
                    if deadline is not None and time.monotonic() + delay >= deadline:
                        raise Q4TimeoutError(
                            f"request {method} {path} exceeded total_timeout={eff_total_timeout}s",
                            request_id=req_id,
                        ) from exc
                    self._sleep_or_cancel(delay, cancel_event, req_id)
                    attempt += 1
                    continue
                raise Q4TimeoutError(
                    f"request {method} {path} timed out after {attempt_timeout}s",
                    request_id=req_id,
                ) from exc
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.IncompleteRead,
                http.client.CannotSendRequest,
                http.client.ResponseNotReady,
                ConnectionError,
                OSError,
            ) as exc:
                watcher.stop()
                if watcher.triggered or self._closed:
                    raise Q4CancelledError("request cancelled", request_id=req_id) from exc
                if reused_conn and not stale_retry_used:
                    # Single transparent retry on a fresh socket for stale keep-alive reuse.
                    stale_retry_used = True
                    continue
                can_retry = allow_retries and self._can_retry_network_error(
                    method,
                    exc,
                    reused_conn=reused_conn,
                )
                if can_retry and attempt + 1 < max_attempts:
                    delay = self._compute_retry_delay(attempt)
                    if deadline is not None and time.monotonic() + delay >= deadline:
                        raise Q4TimeoutError(
                            f"request {method} {path} would exceed total_timeout={eff_total_timeout}s during retry",
                            request_id=req_id,
                        ) from exc
                    self._sleep_or_cancel(delay, cancel_event, req_id)
                    attempt += 1
                    continue
                raise Q4ConnectionError(
                    f"network error during {method} {path}: {exc}",
                    request_id=req_id,
                ) from exc
            finally:
                if not keep_open:
                    watcher.stop()
                    self._release_connection(conn, reusable=reusable)

        raise Q4ConnectionError(
            f"request {method} {path} exhausted retries",
            request_id=req_id,
        )

    # ------------------------------------------------------------------
    # Public API methods
    # ------------------------------------------------------------------

    def chat_completions(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop: str | Sequence[str] | None = None,
        seed: int | None = None,
        repetition_penalty: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        stream: bool = False,
        stream_options: Mapping[str, Any] | None = None,
        include_usage: bool | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        response_format: Mapping[str, Any] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        parse_think_tags: bool = True,
        extra_body: Mapping[str, Any] | None = None,
        timeout: float | None = None,
        total_timeout: float | None = None,
        request_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ChatCompletionResponse | ChatCompletionStream:
        """Invoke `/v1/chat/completions` synchronously or as an SSE stream."""
        payload: dict[str, Any] = {
            "messages": [dict(m) for m in messages],
            "stream": bool(stream),
        }
        resolved_model = model if model is not None else self.default_model
        if resolved_model is not None:
            payload["model"] = resolved_model
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if top_k is not None:
            payload["top_k"] = int(top_k)
        if stop is not None:
            payload["stop"] = stop if isinstance(stop, str) else list(stop)
        if seed is not None:
            payload["seed"] = int(seed)
        if repetition_penalty is not None:
            payload["repetition_penalty"] = float(repetition_penalty)
        if frequency_penalty is not None:
            payload["frequency_penalty"] = float(frequency_penalty)
        if presence_penalty is not None:
            payload["presence_penalty"] = float(presence_penalty)
        if tools is not None:
            payload["tools"] = [dict(t) for t in tools]
        if tool_choice is not None:
            payload["tool_choice"] = (
                dict(tool_choice) if isinstance(tool_choice, Mapping) else tool_choice
            )
        if response_format is not None:
            payload["response_format"] = dict(response_format)
        if enable_thinking is not None:
            payload["enable_thinking"] = bool(enable_thinking)
        if reasoning_effort is not None:
            payload["reasoning_effort"] = str(reasoning_effort)
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = dict(chat_template_kwargs)

        if stream:
            merged_stream_opts = dict(stream_options) if stream_options is not None else {}
            if include_usage is not None:
                merged_stream_opts["include_usage"] = bool(include_usage)
            if merged_stream_opts:
                payload["stream_options"] = merged_stream_opts
        elif stream_options is not None:
            payload["stream_options"] = dict(stream_options)

        if extra_body:
            payload.update(extra_body)

        if stream:
            _, _, _, _, resp_req_id, conn, resp = self._send_with_retries(
                "POST",
                "/v1/chat/completions",
                json_body=payload,
                accept="text/event-stream",
                timeout=timeout,
                total_timeout=total_timeout,
                request_id=request_id,
                extra_headers=extra_headers,
                cancel_event=cancel_event,
                allow_retries=True,
                stream=True,
            )
            assert conn is not None and resp is not None
            stream_obj = ChatCompletionStream(
                conn=conn,
                response=resp,
                request_id=resp_req_id,
                timeout=self.timeout if timeout is None else float(timeout),
                cancel_event=cancel_event,
                on_close=lambda c: self._release_stream(c, stream_obj),
                is_client_closed=lambda: self._closed,
                parse_think_tags=parse_think_tags,
            )
            self._register_stream(stream_obj)
            return stream_obj

        _, _, _, raw_body, resp_req_id, _, _ = self._send_with_retries(
            "POST",
            "/v1/chat/completions",
            json_body=payload,
            accept="application/json",
            timeout=timeout,
            total_timeout=total_timeout,
            request_id=request_id,
            extra_headers=extra_headers,
            cancel_event=cancel_event,
            allow_retries=True,
            stream=False,
        )
        assert raw_body is not None
        data = json.loads(raw_body.decode("utf-8"))
        return _parse_chat_completion_response(
            data,
            request_id=resp_req_id,
            parse_think_tags=parse_think_tags,
        )

    def completions(
        self,
        prompt: str | Sequence[str],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop: str | Sequence[str] | None = None,
        seed: int | None = None,
        repetition_penalty: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        stream: bool = False,
        stream_options: Mapping[str, Any] | None = None,
        include_usage: bool | None = None,
        extra_body: Mapping[str, Any] | None = None,
        timeout: float | None = None,
        total_timeout: float | None = None,
        request_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> CompletionResponse | CompletionStream:
        """Invoke `/v1/completions` synchronously or as an SSE stream."""
        payload: dict[str, Any] = {
            "prompt": prompt if isinstance(prompt, str) else list(prompt),
            "stream": bool(stream),
        }
        resolved_model = model if model is not None else self.default_model
        if resolved_model is not None:
            payload["model"] = resolved_model
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if top_k is not None:
            payload["top_k"] = int(top_k)
        if stop is not None:
            payload["stop"] = stop if isinstance(stop, str) else list(stop)
        if seed is not None:
            payload["seed"] = int(seed)
        if repetition_penalty is not None:
            payload["repetition_penalty"] = float(repetition_penalty)
        if frequency_penalty is not None:
            payload["frequency_penalty"] = float(frequency_penalty)
        if presence_penalty is not None:
            payload["presence_penalty"] = float(presence_penalty)

        if stream:
            merged_stream_opts = dict(stream_options) if stream_options is not None else {}
            if include_usage is not None:
                merged_stream_opts["include_usage"] = bool(include_usage)
            if merged_stream_opts:
                payload["stream_options"] = merged_stream_opts
        elif stream_options is not None:
            payload["stream_options"] = dict(stream_options)

        if extra_body:
            payload.update(extra_body)

        if stream:
            _, _, _, _, resp_req_id, conn, resp = self._send_with_retries(
                "POST",
                "/v1/completions",
                json_body=payload,
                accept="text/event-stream",
                timeout=timeout,
                total_timeout=total_timeout,
                request_id=request_id,
                extra_headers=extra_headers,
                cancel_event=cancel_event,
                allow_retries=True,
                stream=True,
            )
            assert conn is not None and resp is not None
            stream_obj = CompletionStream(
                conn=conn,
                response=resp,
                request_id=resp_req_id,
                timeout=self.timeout if timeout is None else float(timeout),
                cancel_event=cancel_event,
                on_close=lambda c: self._release_stream(c, stream_obj),
                is_client_closed=lambda: self._closed,
            )
            self._register_stream(stream_obj)
            return stream_obj

        _, _, _, raw_body, resp_req_id, _, _ = self._send_with_retries(
            "POST",
            "/v1/completions",
            json_body=payload,
            accept="application/json",
            timeout=timeout,
            total_timeout=total_timeout,
            request_id=request_id,
            extra_headers=extra_headers,
            cancel_event=cancel_event,
            allow_retries=True,
            stream=False,
        )
        assert raw_body is not None
        data = json.loads(raw_body.decode("utf-8"))
        choices_raw = data.get("choices") or []
        choices = tuple(
            CompletionChoice(
                index=int(c.get("index", idx)),
                text=str(c.get("text") or ""),
                finish_reason=c.get("finish_reason"),
            )
            for idx, c in enumerate(choices_raw)
            if isinstance(c, Mapping)
        )
        return CompletionResponse(
            id=str(data.get("id") or ""),
            model=str(data.get("model") or ""),
            created=int(data.get("created") or 0),
            choices=choices,
            usage=Usage.from_dict(data.get("usage")),
            request_id=resp_req_id,
            raw=data,
        )

    def models(
        self,
        *,
        timeout: float | None = None,
        total_timeout: float | None = None,
        request_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ModelList:
        """Fetch available models from `GET /v1/models`."""
        _, _, _, raw_body, resp_req_id, _, _ = self._send_with_retries(
            "GET",
            "/v1/models",
            accept="application/json",
            timeout=timeout,
            total_timeout=total_timeout,
            request_id=request_id,
            extra_headers=extra_headers,
            cancel_event=cancel_event,
            allow_retries=True,
            stream=False,
        )
        assert raw_body is not None
        data = json.loads(raw_body.decode("utf-8"))
        items = tuple(
            ModelInfo.from_dict(m, request_id=resp_req_id)
            for m in (data.get("data") or [])
            if isinstance(m, Mapping)
        )
        return ModelList(data=items, request_id=resp_req_id, raw=data)

    def get_model(
        self,
        model_id: str,
        *,
        timeout: float | None = None,
        total_timeout: float | None = None,
        request_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ModelInfo:
        """Fetch a single model descriptor from `GET /v1/models/{id}`."""
        encoded = quote(model_id, safe="")
        _, _, _, raw_body, resp_req_id, _, _ = self._send_with_retries(
            "GET",
            f"/v1/models/{encoded}",
            accept="application/json",
            timeout=timeout,
            total_timeout=total_timeout,
            request_id=request_id,
            extra_headers=extra_headers,
            cancel_event=cancel_event,
            allow_retries=True,
            stream=False,
        )
        assert raw_body is not None
        data = json.loads(raw_body.decode("utf-8"))
        return ModelInfo.from_dict(data, request_id=resp_req_id)

    def _probe(
        self,
        endpoint: str,
        *,
        head: bool = False,
        raise_on_error: bool = False,
        timeout: float | None = None,
        request_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> HealthStatus:
        method = "HEAD" if head else "GET"
        status_code, reason, headers, raw_body, resp_req_id, _, _ = (
            self._send_with_retries(
                method,
                endpoint,
                accept="application/json",
                timeout=timeout,
                request_id=request_id,
                extra_headers=extra_headers,
                cancel_event=cancel_event,
                allow_retries=False,
                stream=False,
            )
        )
        body_text = raw_body.decode("utf-8", errors="replace") if raw_body else ""
        parsed: dict[str, Any] = {}
        if body_text:
            try:
                obj = json.loads(body_text)
                if isinstance(obj, dict):
                    parsed = obj
            except json.JSONDecodeError:
                pass

        if status_code >= 400 and raise_on_error:
            raise _make_api_error(
                status_code,
                reason,
                body_text,
                headers,
                resp_req_id,
            )

        is_ok = 200 <= status_code < 300
        ready_flag = bool(parsed["ready"]) if "ready" in parsed else is_ok
        shutting_down = bool(parsed.get("shutting_down", False))
        status_str = str(
            parsed.get("status") or ("ok" if is_ok else "unavailable")
        )
        model_val = parsed.get("model")
        return HealthStatus(
            ok=is_ok and ready_flag and not shutting_down,
            status=status_str,
            ready=ready_flag,
            model=str(model_val) if model_val is not None else None,
            shutting_down=shutting_down,
            status_code=status_code,
            request_id=resp_req_id,
            raw=parsed,
        )

    def health(
        self,
        *,
        head: bool = False,
        raise_on_error: bool = False,
        timeout: float | None = None,
        request_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> HealthStatus:
        """Query `GET /health` (or `HEAD /health`)."""
        return self._probe(
            "/health",
            head=head,
            raise_on_error=raise_on_error,
            timeout=timeout,
            request_id=request_id,
            extra_headers=extra_headers,
            cancel_event=cancel_event,
        )

    def ready(
        self,
        *,
        head: bool = False,
        raise_on_error: bool = False,
        timeout: float | None = None,
        request_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> HealthStatus:
        """Query `GET /ready` (or `HEAD /ready`)."""
        return self._probe(
            "/ready",
            head=head,
            raise_on_error=raise_on_error,
            timeout=timeout,
            request_id=request_id,
            extra_headers=extra_headers,
            cancel_event=cancel_event,
        )

    def wait_until_ready(
        self,
        *,
        timeout: float = 30.0,
        poll_interval: float = 0.25,
        cancel_event: threading.Event | None = None,
    ) -> HealthStatus:
        """Poll `/ready` until the server reports ready or `timeout` elapses."""
        deadline = time.monotonic() + float(timeout)
        last_status: HealthStatus | None = None
        last_err: Exception | None = None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise Q4CancelledError("wait_until_ready cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            try:
                status = self.ready(
                    timeout=min(self.timeout, max(0.05, remaining)),
                    cancel_event=cancel_event,
                )
                last_status = status
                if status.ok:
                    return status
            except Q4CancelledError:
                raise
            except Q4EngineError as exc:
                last_err = exc

            sleep_for = min(poll_interval, max(0.0, deadline - time.monotonic()))
            if sleep_for <= 0.0:
                break
            self._sleep_or_cancel(sleep_for, cancel_event, "wait-ready")

        if last_status is not None:
            raise Q4TimeoutError(
                f"server did not become ready within {timeout}s "
                f"(last status={last_status.status!r}, http={last_status.status_code})"
            )
        raise Q4TimeoutError(
            f"server did not become ready within {timeout}s"
            + (f" (last error: {last_err})" if last_err else "")
        )

    def metrics(
        self,
        *,
        timeout: float | None = None,
        total_timeout: float | None = None,
        request_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> MetricsSnapshot:
        """Fetch and parse Prometheus exposition metrics from `GET /metrics`."""
        _, _, _, raw_body, resp_req_id, _, _ = self._send_with_retries(
            "GET",
            "/metrics",
            accept="text/plain; version=0.0.4",
            timeout=timeout,
            total_timeout=total_timeout,
            request_id=request_id,
            extra_headers=extra_headers,
            cancel_event=cancel_event,
            allow_retries=True,
            stream=False,
        )
        assert raw_body is not None
        text = raw_body.decode("utf-8", errors="replace")
        return parse_prometheus_metrics(text, request_id=resp_req_id)

    def version(
        self,
        *,
        timeout: float | None = None,
        total_timeout: float | None = None,
        request_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Fetch server version metadata from `GET /version`."""
        _, _, _, raw_body, resp_req_id, _, _ = self._send_with_retries(
            "GET",
            "/version",
            accept="application/json",
            timeout=timeout,
            total_timeout=total_timeout,
            request_id=request_id,
            extra_headers=extra_headers,
            cancel_event=cancel_event,
            allow_retries=True,
            stream=False,
        )
        assert raw_body is not None
        data: Any = json.loads(raw_body.decode("utf-8"))
        if isinstance(data, dict):
            result = dict(data)
            if resp_req_id and "request_id" not in result:
                result["request_id"] = resp_req_id
            return result
        return {"raw": data, "request_id": resp_req_id}
