"""SSE streaming helpers, cancellation watcher, and typed stream iterators."""

from __future__ import annotations

import http.client
import json
import socket
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from .errors import (
    Q4CancelledError,
    Q4ConnectionError,
    Q4StreamError,
    Q4TimeoutError,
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
    ThinkTagParser,
    ToolCall,
    ToolCallFunction,
    Usage,
)

__all__ = [
    "ChatCompletionStream",
    "CompletionStream",
]


def _shutdown_sockets(
    conn: http.client.HTTPConnection,
    response: http.client.HTTPResponse | None = None,
) -> None:
    """Shutdown underlying TCP socket(s) without mutating HTTPResponse/BufferedReader state."""
    socks: list[socket.socket] = []
    conn_sock = getattr(conn, "sock", None)
    if conn_sock is not None:
        socks.append(conn_sock)
    if response is not None:
        fp = getattr(response, "fp", None)
        raw = getattr(fp, "raw", None)
        resp_sock = getattr(raw, "_sock", None)
        if resp_sock is not None and resp_sock not in socks:
            socks.append(resp_sock)
    for sock in socks:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def _abort_connection(
    conn: http.client.HTTPConnection,
    response: http.client.HTTPResponse | None = None,
) -> None:
    """Force-shutdown and close an HTTPConnection/HTTPResponse so blocked reads abort promptly."""
    _shutdown_sockets(conn, response)
    try:
        conn.close()
    except OSError:
        pass


class _CancelWatcher:
    """Monitors an optional `threading.Event` and aborts an HTTP connection if triggered."""

    def __init__(
        self,
        cancel_event: threading.Event | None,
        on_cancel: Callable[[], None],
        poll_interval: float = 0.02,
    ) -> None:
        self._cancel_event = cancel_event
        self._on_cancel = on_cancel
        self._poll_interval = poll_interval
        self._done = threading.Event()
        self._triggered = False
        self._thread: threading.Thread | None = None

    @property
    def triggered(self) -> bool:
        return self._triggered or (
            self._cancel_event is not None and self._cancel_event.is_set()
        )

    def start(self) -> None:
        if self._cancel_event is None:
            return
        if self._cancel_event.is_set():
            self._triggered = True
            self._on_cancel()
            return
        self._thread = threading.Thread(
            target=self._run,
            name="q4engine-cancel-watcher",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        assert self._cancel_event is not None
        while not self._done.is_set():
            if self._cancel_event.wait(self._poll_interval):
                if not self._done.is_set():
                    self._triggered = True
                    self._on_cancel()
                return

    def stop(self) -> None:
        self._done.set()
        if (
            self._thread is not None
            and self._thread is not threading.current_thread()
            and self._thread.is_alive()
        ):
            self._thread.join(timeout=0.5)


class _ToolCallAccumulator:
    def __init__(self, index: int) -> None:
        self.index = index
        self.id = ""
        self.type = "function"
        self.name = ""
        self.arguments_parts: list[str] = []

    def update(self, raw_tc: Mapping[str, Any]) -> ToolCall:
        tc_id = str(raw_tc.get("id") or "")
        tc_type = str(raw_tc.get("type") or "")
        if tc_id:
            self.id = tc_id
        if tc_type:
            self.type = tc_type
        fn = raw_tc.get("function")
        fn_name = ""
        fn_args = ""
        if isinstance(fn, Mapping):
            raw_name = fn.get("name")
            if isinstance(raw_name, str) and raw_name:
                fn_name = raw_name
                self.name += raw_name
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str) and raw_args:
                fn_args = raw_args
                self.arguments_parts.append(raw_args)
            elif raw_args is not None and raw_args != "":
                fn_args = json.dumps(raw_args, separators=(",", ":"))
                self.arguments_parts.append(fn_args)
        return ToolCall(
            id=tc_id or self.id,
            type=tc_type or self.type,
            function=ToolCallFunction(name=fn_name, arguments=fn_args),
            index=self.index,
        )

    def build(self) -> ToolCall:
        return ToolCall(
            id=self.id,
            type=self.type or "function",
            function=ToolCallFunction(
                name=self.name,
                arguments="".join(self.arguments_parts),
            ),
            index=self.index,
        )


class _BaseSSEStream:
    """Manages an active HTTP/1.1 Server-Sent Events connection with clean close/cancel."""

    def __init__(
        self,
        *,
        conn: http.client.HTTPConnection,
        response: http.client.HTTPResponse,
        request_id: str | None,
        timeout: float | None,
        cancel_event: threading.Event | None,
        on_close: Callable[[http.client.HTTPConnection], None],
        is_client_closed: Callable[[], bool] | None = None,
    ) -> None:
        self._conn = conn
        self._response = response
        self.request_id = request_id
        self._timeout = timeout
        self._cancel_event = cancel_event
        self._on_close = on_close
        self._is_client_closed = is_client_closed
        self._lock = threading.Lock()
        self._closed = False
        self._cancelled = False
        self._watcher = _CancelWatcher(cancel_event, self.cancel)
        self._watcher.start()

    def _is_aborted(self) -> bool:
        return (
            self._cancelled
            or self._watcher.triggered
            or (self._is_client_closed is not None and self._is_client_closed())
        )

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        """Abort the active stream immediately and mark it cancelled."""
        with self._lock:
            self._cancelled = True
        _shutdown_sockets(self._conn, self._response)

    def close(self) -> None:
        """Close the underlying HTTP response and socket cleanly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            _abort_connection(self._conn, self._response)
        finally:
            self._watcher.stop()
            try:
                self._response.close()
            except OSError:
                pass
            self._on_close(self._conn)

    def __enter__(self) -> _BaseSSEStream:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _read_sse_events(self) -> Iterator[tuple[str | None, str]]:
        """Yield `(event_name, data_payload)` pairs from the SSE byte stream."""
        event_name: str | None = None
        data_lines: list[str] = []
        try:
            while True:
                if self._is_aborted():
                    raise Q4CancelledError(
                        "stream cancelled",
                        request_id=self.request_id,
                    )
                if self._closed:
                    return

                if self._timeout is not None and self._conn.sock is not None:
                    try:
                        self._conn.sock.settimeout(self._timeout)
                    except OSError:
                        pass

                try:
                    raw_line = self._response.readline()
                except TimeoutError as exc:
                    if self._is_aborted():
                        raise Q4CancelledError(
                            "stream cancelled",
                            request_id=self.request_id,
                        ) from exc
                    if self._closed:
                        return
                    raise Q4TimeoutError(
                        f"SSE stream read timed out after {self._timeout}s",
                        request_id=self.request_id,
                    ) from exc
                except (OSError, http.client.HTTPException, ValueError, AttributeError) as exc:
                    if self._is_aborted():
                        raise Q4CancelledError(
                            "stream cancelled",
                            request_id=self.request_id,
                        ) from exc
                    if self._closed:
                        return
                    raise Q4ConnectionError(
                        f"SSE stream interrupted: {exc}",
                        request_id=self.request_id,
                    ) from exc

                if self._is_aborted():
                    raise Q4CancelledError(
                        "stream cancelled",
                        request_id=self.request_id,
                    )
                if not raw_line:
                    if self._closed:
                        return
                    if data_lines:
                        yield (event_name, "\n".join(data_lines))
                    raise Q4StreamError(
                        "SSE stream ended before [DONE]",
                        request_id=self.request_id,
                    )

                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        payload = "\n".join(data_lines)
                        ev = event_name
                        event_name = None
                        data_lines = []
                        yield (ev, payload)
                    else:
                        event_name = None
                    continue

                if line.startswith(":"):
                    continue

                field_name, sep, value = line.partition(":")
                if sep and value.startswith(" "):
                    value = value[1:]
                if field_name == "data":
                    data_lines.append(value)
                elif field_name == "event":
                    event_name = value
        finally:
            self.close()


class ChatCompletionStream(_BaseSSEStream):
    """Streaming iterator over `/v1/chat/completions` SSE chunks."""

    def __init__(
        self,
        *,
        conn: http.client.HTTPConnection,
        response: http.client.HTTPResponse,
        request_id: str | None,
        timeout: float | None,
        cancel_event: threading.Event | None,
        on_close: Callable[[http.client.HTTPConnection], None],
        is_client_closed: Callable[[], bool] | None = None,
        parse_think_tags: bool = True,
    ) -> None:
        super().__init__(
            conn=conn,
            response=response,
            request_id=request_id,
            timeout=timeout,
            cancel_event=cancel_event,
            on_close=on_close,
            is_client_closed=is_client_closed,
        )
        self._parse_think_tags = parse_think_tags
        self._think_parser = ThinkTagParser()
        self.id: str = ""
        self.model: str = ""
        self.created: int = 0
        self.role: str = "assistant"
        self.finish_reason: str | None = None
        self.usage: Usage | None = None
        self._content_parts: list[str] = []
        self._raw_content_parts: list[str] = []
        self._reasoning_parts: list[str] = []
        self._tool_acc: dict[int, _ToolCallAccumulator] = {}
        self._last_raw: dict[str, Any] = {}
        self._iter: Iterator[ChatStreamChunk] | None = None

    @property
    def content(self) -> str:
        return "".join(self._content_parts)

    @property
    def raw_content(self) -> str:
        return "".join(self._raw_content_parts)

    @property
    def reasoning_content(self) -> str:
        return "".join(self._reasoning_parts)

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(
            self._tool_acc[idx].build() for idx in sorted(self._tool_acc.keys())
        )

    def __enter__(self) -> ChatCompletionStream:
        return self

    def __iter__(self) -> Iterator[ChatStreamChunk]:
        if self._iter is None:
            self._iter = self._generate()
        return self._iter

    def __next__(self) -> ChatStreamChunk:
        if self._iter is None:
            self._iter = self._generate()
        return next(self._iter)

    def _generate(self) -> Iterator[ChatStreamChunk]:
        for event_name, payload in self._read_sse_events():
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise Q4StreamError(
                    f"invalid JSON in SSE chunk: {exc}",
                    request_id=self.request_id,
                    raw_event=payload,
                ) from exc

            if not isinstance(obj, dict):
                raise Q4StreamError(
                    "expected JSON object in SSE chunk",
                    request_id=self.request_id,
                    raw_event=payload,
                )

            if event_name == "error" or "error" in obj:
                err = obj.get("error")
                if isinstance(err, dict):
                    msg = str(err.get("message") or err)
                else:
                    msg = str(err or "stream error")
                raise Q4StreamError(
                    msg,
                    request_id=self.request_id,
                    raw_event=payload,
                )

            self._last_raw = obj
            if obj.get("id"):
                self.id = str(obj["id"])
            if obj.get("model"):
                self.model = str(obj["model"])
            if obj.get("created") is not None:
                self.created = int(obj["created"])

            usage = Usage.from_dict(obj.get("usage"))
            if usage is not None:
                self.usage = usage

            choices = obj.get("choices") or []
            delta_role: str | None = None
            raw_content = ""
            explicit_reasoning = ""
            finish_reason: str | None = None
            chunk_tcs: list[ToolCall] = []

            if isinstance(choices, list) and choices:
                c0 = choices[0] if isinstance(choices[0], Mapping) else {}
                fr = c0.get("finish_reason")
                if isinstance(fr, str) and fr:
                    finish_reason = fr
                    self.finish_reason = fr
                delta = c0.get("delta")
                if isinstance(delta, Mapping):
                    if isinstance(delta.get("role"), str) and delta["role"]:
                        delta_role = delta["role"]
                        self.role = delta_role
                    if isinstance(delta.get("content"), str):
                        raw_content = delta["content"]
                    if isinstance(delta.get("reasoning_content"), str):
                        explicit_reasoning = delta["reasoning_content"]
                    elif isinstance(delta.get("reasoning"), str):
                        explicit_reasoning = delta["reasoning"]
                    raw_tcs = delta.get("tool_calls")
                    if isinstance(raw_tcs, list):
                        for pos, tc_item in enumerate(raw_tcs):
                            if not isinstance(tc_item, Mapping):
                                continue
                            idx = int(tc_item.get("index", pos))
                            acc = self._tool_acc.get(idx)
                            if acc is None:
                                acc = _ToolCallAccumulator(idx)
                                self._tool_acc[idx] = acc
                            chunk_tcs.append(acc.update(tc_item))

            if raw_content:
                self._raw_content_parts.append(raw_content)

            content_out = raw_content
            reasoning_out = explicit_reasoning
            if self._parse_think_tags and raw_content:
                parsed_c, parsed_r = self._think_parser.feed(raw_content)
                content_out = parsed_c
                if parsed_r:
                    reasoning_out = (
                        (reasoning_out + parsed_r) if reasoning_out else parsed_r
                    )

            if self._parse_think_tags and finish_reason is not None:
                rem_c, rem_r = self._think_parser.finalize()
                if rem_c:
                    content_out += rem_c
                if rem_r:
                    reasoning_out += rem_r

            if content_out:
                self._content_parts.append(content_out)
            if reasoning_out:
                self._reasoning_parts.append(reasoning_out)

            yield ChatStreamChunk(
                id=self.id,
                model=self.model,
                created=self.created,
                delta=ChatStreamDelta(
                    role=delta_role,
                    content=content_out,
                    reasoning_content=reasoning_out,
                    tool_calls=tuple(chunk_tcs),
                ),
                finish_reason=finish_reason,
                usage=usage,
                request_id=self.request_id,
                raw=obj,
            )

        if self._parse_think_tags and not self._cancelled:
            rem_c, rem_r = self._think_parser.finalize()
            if rem_c or rem_r:
                if rem_c:
                    self._content_parts.append(rem_c)
                if rem_r:
                    self._reasoning_parts.append(rem_r)
                yield ChatStreamChunk(
                    id=self.id,
                    model=self.model,
                    created=self.created,
                    delta=ChatStreamDelta(
                        content=rem_c,
                        reasoning_content=rem_r,
                    ),
                    finish_reason=None,
                    usage=None,
                    request_id=self.request_id,
                    raw={},
                )

    def collect(self) -> ChatCompletionResponse:
        """Consume all remaining chunks and assemble a `ChatCompletionResponse`."""
        try:
            for _ in self:
                pass
        finally:
            self.close()

        tcs = self.tool_calls
        content_str = self.content
        raw_content_str = self.raw_content
        reasoning_str = self.reasoning_content
        content_val: str | None = None if (tcs and not content_str) else content_str
        msg = ChatMessage(
            role=self.role or "assistant",
            content=content_val,
            reasoning_content=reasoning_str if reasoning_str else None,
            tool_calls=tcs,
            raw_content=raw_content_str if raw_content_str else content_val,
        )
        choice = ChatChoice(
            index=0,
            message=msg,
            finish_reason=self.finish_reason,
        )
        return ChatCompletionResponse(
            id=self.id,
            model=self.model,
            created=self.created,
            choices=(choice,),
            usage=self.usage,
            request_id=self.request_id,
            raw=self._last_raw,
        )


class CompletionStream(_BaseSSEStream):
    """Streaming iterator over `/v1/completions` SSE chunks."""

    def __init__(
        self,
        *,
        conn: http.client.HTTPConnection,
        response: http.client.HTTPResponse,
        request_id: str | None,
        timeout: float | None,
        cancel_event: threading.Event | None,
        on_close: Callable[[http.client.HTTPConnection], None],
        is_client_closed: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__(
            conn=conn,
            response=response,
            request_id=request_id,
            timeout=timeout,
            cancel_event=cancel_event,
            on_close=on_close,
            is_client_closed=is_client_closed,
        )
        self.id: str = ""
        self.model: str = ""
        self.created: int = 0
        self.finish_reason: str | None = None
        self.usage: Usage | None = None
        self._text_parts: list[str] = []
        self._last_raw: dict[str, Any] = {}
        self._iter: Iterator[CompletionStreamChunk] | None = None

    @property
    def text(self) -> str:
        return "".join(self._text_parts)

    def __enter__(self) -> CompletionStream:
        return self

    def __iter__(self) -> Iterator[CompletionStreamChunk]:
        if self._iter is None:
            self._iter = self._generate()
        return self._iter

    def __next__(self) -> CompletionStreamChunk:
        if self._iter is None:
            self._iter = self._generate()
        return next(self._iter)

    def _generate(self) -> Iterator[CompletionStreamChunk]:
        for event_name, payload in self._read_sse_events():
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise Q4StreamError(
                    f"invalid JSON in SSE chunk: {exc}",
                    request_id=self.request_id,
                    raw_event=payload,
                ) from exc

            if not isinstance(obj, dict):
                raise Q4StreamError(
                    "expected JSON object in SSE chunk",
                    request_id=self.request_id,
                    raw_event=payload,
                )

            if event_name == "error" or "error" in obj:
                err = obj.get("error")
                msg = str(err.get("message") or err) if isinstance(err, dict) else str(err)
                raise Q4StreamError(
                    msg,
                    request_id=self.request_id,
                    raw_event=payload,
                )

            self._last_raw = obj
            if obj.get("id"):
                self.id = str(obj["id"])
            if obj.get("model"):
                self.model = str(obj["model"])
            if obj.get("created") is not None:
                self.created = int(obj["created"])

            usage = Usage.from_dict(obj.get("usage"))
            if usage is not None:
                self.usage = usage

            choices = obj.get("choices") or []
            text_delta = ""
            finish_reason: str | None = None
            if isinstance(choices, list) and choices:
                c0 = choices[0] if isinstance(choices[0], Mapping) else {}
                if isinstance(c0.get("text"), str):
                    text_delta = c0["text"]
                fr = c0.get("finish_reason")
                if isinstance(fr, str) and fr:
                    finish_reason = fr
                    self.finish_reason = fr

            if text_delta:
                self._text_parts.append(text_delta)

            yield CompletionStreamChunk(
                id=self.id,
                model=self.model,
                created=self.created,
                text=text_delta,
                finish_reason=finish_reason,
                usage=usage,
                request_id=self.request_id,
                raw=obj,
            )

    def collect(self) -> CompletionResponse:
        """Consume all remaining chunks and assemble a `CompletionResponse`."""
        try:
            for _ in self:
                pass
        finally:
            self.close()
        choice = CompletionChoice(
            index=0,
            text=self.text,
            finish_reason=self.finish_reason,
        )
        return CompletionResponse(
            id=self.id,
            model=self.model,
            created=self.created,
            choices=(choice,),
            usage=self.usage,
            request_id=self.request_id,
            raw=self._last_raw,
        )
