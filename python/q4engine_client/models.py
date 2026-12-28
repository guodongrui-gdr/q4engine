"""Typed response models, `<think>` tag parser, and Prometheus metrics parser."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "Usage",
    "ToolCallFunction",
    "ToolCall",
    "ChatMessage",
    "ChatChoice",
    "ChatCompletionResponse",
    "ChatStreamDelta",
    "ChatStreamChunk",
    "CompletionChoice",
    "CompletionResponse",
    "CompletionStreamChunk",
    "ModelInfo",
    "ModelList",
    "HealthStatus",
    "MetricSample",
    "MetricsSnapshot",
    "ThinkTagParser",
    "parse_prometheus_metrics",
]

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> Usage | None:
        if not isinstance(data, Mapping):
            return None
        prompt = int(data.get("prompt_tokens", 0) or 0)
        completion = int(data.get("completion_tokens", 0) or 0)
        total_raw = data.get("total_tokens")
        total = int(total_raw) if total_raw is not None else prompt + completion
        return cls(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
        )


@dataclass(frozen=True)
class ToolCallFunction:
    name: str
    arguments: str

    def parsed_arguments(self) -> Any:
        """Parse the JSON-encoded function arguments string."""
        if not self.arguments:
            return {}
        return json.loads(self.arguments)


@dataclass(frozen=True)
class ToolCall:
    id: str
    type: str
    function: ToolCallFunction
    index: int = 0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], default_index: int = 0) -> ToolCall:
        fn_raw = data.get("function")
        fn_map = fn_raw if isinstance(fn_raw, Mapping) else {}
        args_raw = fn_map.get("arguments", "")
        if not isinstance(args_raw, str):
            args_str = json.dumps(args_raw, separators=(",", ":"))
        else:
            args_str = args_raw
        return cls(
            id=str(data.get("id") or ""),
            type=str(data.get("type") or "function"),
            function=ToolCallFunction(
                name=str(fn_map.get("name") or ""),
                arguments=args_str,
            ),
            index=int(data.get("index", default_index)),
        )


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str | None
    reasoning_content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    raw_content: str | None = None


@dataclass(frozen=True)
class ChatChoice:
    index: int
    message: ChatMessage
    finish_reason: str | None


@dataclass(frozen=True)
class ChatCompletionResponse:
    id: str
    model: str
    created: int
    choices: tuple[ChatChoice, ...]
    usage: Usage | None
    request_id: str | None
    raw: dict[str, Any] = field(repr=False)

    @property
    def message(self) -> ChatMessage | None:
        return self.choices[0].message if self.choices else None

    @property
    def content(self) -> str | None:
        msg = self.message
        return msg.content if msg is not None else None

    @property
    def reasoning_content(self) -> str | None:
        msg = self.message
        return msg.reasoning_content if msg is not None else None

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        msg = self.message
        return msg.tool_calls if msg is not None else ()

    @property
    def finish_reason(self) -> str | None:
        return self.choices[0].finish_reason if self.choices else None


@dataclass(frozen=True)
class ChatStreamDelta:
    role: str | None = None
    content: str = ""
    reasoning_content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class ChatStreamChunk:
    id: str
    model: str
    created: int
    delta: ChatStreamDelta
    finish_reason: str | None
    usage: Usage | None
    request_id: str | None
    raw: dict[str, Any] = field(repr=False)

    @property
    def content(self) -> str:
        return self.delta.content

    @property
    def reasoning_content(self) -> str:
        return self.delta.reasoning_content

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return self.delta.tool_calls


@dataclass(frozen=True)
class CompletionChoice:
    index: int
    text: str
    finish_reason: str | None


@dataclass(frozen=True)
class CompletionResponse:
    id: str
    model: str
    created: int
    choices: tuple[CompletionChoice, ...]
    usage: Usage | None
    request_id: str | None
    raw: dict[str, Any] = field(repr=False)

    @property
    def text(self) -> str:
        return self.choices[0].text if self.choices else ""

    @property
    def finish_reason(self) -> str | None:
        return self.choices[0].finish_reason if self.choices else None


@dataclass(frozen=True)
class CompletionStreamChunk:
    id: str
    model: str
    created: int
    text: str
    finish_reason: str | None
    usage: Usage | None
    request_id: str | None
    raw: dict[str, Any] = field(repr=False)


@dataclass(frozen=True)
class ModelInfo:
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = ""
    root: str | None = None
    parent: str | None = None
    max_model_len: int | None = None
    request_id: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        request_id: str | None = None,
    ) -> ModelInfo:
        max_len = data.get("max_model_len")
        return cls(
            id=str(data.get("id") or ""),
            object=str(data.get("object") or "model"),
            created=int(data.get("created") or 0),
            owned_by=str(data.get("owned_by") or ""),
            root=str(data["root"]) if data.get("root") is not None else None,
            parent=str(data["parent"]) if data.get("parent") is not None else None,
            max_model_len=int(max_len) if max_len is not None else None,
            request_id=request_id,
            raw=dict(data),
        )


@dataclass(frozen=True)
class ModelList:
    data: tuple[ModelInfo, ...]
    request_id: str | None
    raw: dict[str, Any] = field(repr=False)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(m.id for m in self.data)


@dataclass(frozen=True)
class HealthStatus:
    ok: bool
    status: str
    ready: bool
    model: str | None
    shutting_down: bool
    status_code: int
    request_id: str | None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class MetricSample:
    name: str
    value: float
    labels: dict[str, str] = field(default_factory=dict)
    timestamp: float | None = None


@dataclass(frozen=True)
class MetricsSnapshot:
    samples: tuple[MetricSample, ...]
    help: dict[str, str]
    types: dict[str, str]
    raw: str = field(repr=False)
    request_id: str | None = None

    @property
    def values(self) -> dict[str, float]:
        """Map metric name -> scalar value (prefers unlabeled sample when present)."""
        out: dict[str, float] = {}
        for sample in self.samples:
            if not sample.labels:
                out[sample.name] = sample.value
            elif sample.name not in out:
                out[sample.name] = sample.value
        return out

    def find(
        self,
        name: str,
        labels: Mapping[str, str] | None = None,
    ) -> list[MetricSample]:
        matches: list[MetricSample] = []
        for sample in self.samples:
            if sample.name != name:
                continue
            if labels is not None:
                if any(sample.labels.get(k) != v for k, v in labels.items()):
                    continue
            matches.append(sample)
        return matches

    def get(
        self,
        name: str,
        default: float | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> float | None:
        if labels is None:
            for sample in self.samples:
                if sample.name == name and not sample.labels:
                    return sample.value
            for sample in self.samples:
                if sample.name == name:
                    return sample.value
            return default
        matches = self.find(name, labels=labels)
        return matches[0].value if matches else default

    def __getitem__(self, name: str) -> float:
        val = self.get(name)
        if val is None:
            raise KeyError(name)
        return val

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        return any(sample.name == name for sample in self.samples)


# ---------------------------------------------------------------------------
# <think>...</think> streaming & sync parser
# ---------------------------------------------------------------------------


def _longest_tag_prefix_len(text: str, tag: str) -> int:
    max_len = min(len(text), len(tag) - 1)
    for k in range(max_len, 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


class ThinkTagParser:
    """Incremental `<think>...</think>` tag splitter safe across arbitrary chunk boundaries."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    @property
    def in_think(self) -> bool:
        return self._in_think

    def feed(self, text: str) -> tuple[str, str]:
        """Feed a text fragment and return `(content_delta, reasoning_delta)`."""
        if not text:
            return ("", "")
        self._buf += text
        content_parts: list[str] = []
        reasoning_parts: list[str] = []

        while self._buf:
            if not self._in_think:
                idx = self._buf.find(_THINK_OPEN)
                if idx != -1:
                    if idx > 0:
                        content_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(_THINK_OPEN) :]
                    self._in_think = True
                    continue
                keep = _longest_tag_prefix_len(self._buf, _THINK_OPEN)
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    content_parts.append(self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                break
            else:
                idx = self._buf.find(_THINK_CLOSE)
                if idx != -1:
                    if idx > 0:
                        reasoning_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(_THINK_CLOSE) :]
                    self._in_think = False
                    continue
                keep = _longest_tag_prefix_len(self._buf, _THINK_CLOSE)
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    reasoning_parts.append(self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                break

        return ("".join(content_parts), "".join(reasoning_parts))

    def finalize(self) -> tuple[str, str]:
        """Flush any buffered partial prefix at end of stream."""
        if not self._buf:
            return ("", "")
        rem = self._buf
        self._buf = ""
        if self._in_think:
            return ("", rem)
        return (rem, "")


def _split_think_tags(text: str) -> tuple[str, str]:
    parser = ThinkTagParser()
    c1, r1 = parser.feed(text)
    c2, r2 = parser.finalize()
    return (c1 + c2, r1 + r2)


# ---------------------------------------------------------------------------
# Prometheus exposition parser
# ---------------------------------------------------------------------------

_PROM_HELP_RE = re.compile(r"^#\s*HELP\s+([a-zA-Z_:][a-zA-Z0-9_:]*)\s*(.*)$")
_PROM_TYPE_RE = re.compile(r"^#\s*TYPE\s+([a-zA-Z_:][a-zA-Z0-9_:]*)\s+(\S+)\s*$")
_PROM_METRIC_NAME_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)")
_PROM_LABEL_KEY_RE = re.compile(r'^([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"')


def _parse_prom_float(token: str) -> float:
    low = token.lower()
    if low in ("+inf", "inf"):
        return math.inf
    if low == "-inf":
        return -math.inf
    if low == "nan":
        return math.nan
    return float(token)


def _parse_prom_labels(text: str, pos: int) -> tuple[dict[str, str], int]:
    """Parse `{k="v",...}` starting at `pos` (pointing to `{`)."""
    n = len(text)
    assert text[pos] == "{"
    pos += 1
    labels: dict[str, str] = {}
    while pos < n:
        while pos < n and text[pos] in " \t":
            pos += 1
        if pos < n and text[pos] == "}":
            return labels, pos + 1
        m = _PROM_LABEL_KEY_RE.match(text[pos:])
        if not m:
            raise ValueError(f"invalid Prometheus label syntax near: {text[pos:pos + 32]!r}")
        key = m.group(1)
        pos += m.end()
        val_chars: list[str] = []
        closed = False
        while pos < n:
            ch = text[pos]
            if ch == "\\":
                pos += 1
                if pos >= n:
                    raise ValueError("unterminated escape in Prometheus label value")
                esc = text[pos]
                if esc == "n":
                    val_chars.append("\n")
                elif esc == '"':
                    val_chars.append('"')
                elif esc == "\\":
                    val_chars.append("\\")
                else:
                    val_chars.append("\\" + esc)
                pos += 1
            elif ch == '"':
                pos += 1
                closed = True
                break
            else:
                val_chars.append(ch)
                pos += 1
        if not closed:
            raise ValueError("unterminated Prometheus label value")
        labels[key] = "".join(val_chars)
        while pos < n and text[pos] in " \t":
            pos += 1
        if pos < n and text[pos] == ",":
            pos += 1
            continue
        if pos < n and text[pos] == "}":
            return labels, pos + 1
        raise ValueError(f"expected ',' or '}}' in Prometheus labels near: {text[pos:pos + 24]!r}")
    raise ValueError("unterminated '{' in Prometheus labels")


def parse_prometheus_metrics(
    text: str,
    *,
    request_id: str | None = None,
) -> MetricsSnapshot:
    """Parse Prometheus text exposition format (0.0.4) into a `MetricsSnapshot`."""
    help_map: dict[str, str] = {}
    type_map: dict[str, str] = {}
    samples: list[MetricSample] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            hm = _PROM_HELP_RE.match(line)
            if hm:
                help_map[hm.group(1)] = hm.group(2)
                continue
            tm = _PROM_TYPE_RE.match(line)
            if tm:
                type_map[tm.group(1)] = tm.group(2)
                continue
            continue

        nm = _PROM_METRIC_NAME_RE.match(line)
        if not nm:
            continue
        name = nm.group(1)
        pos = nm.end()
        labels: dict[str, str] = {}
        if pos < len(line) and line[pos] == "{":
            labels, pos = _parse_prom_labels(line, pos)
        rest = line[pos:].strip()
        if not rest:
            continue
        parts = rest.split()
        val = _parse_prom_float(parts[0])
        ts: float | None = None
        if len(parts) >= 2:
            try:
                ts = float(parts[1])
            except ValueError:
                ts = None
        samples.append(MetricSample(name=name, value=val, labels=labels, timestamp=ts))

    return MetricsSnapshot(
        samples=tuple(samples),
        help=help_map,
        types=type_map,
        raw=text,
        request_id=request_id,
    )


def _parse_chat_completion_response(
    data: dict[str, Any],
    *,
    request_id: str | None,
    parse_think_tags: bool,
) -> ChatCompletionResponse:
    choices_out: list[ChatChoice] = []
    for idx, c in enumerate(data.get("choices") or []):
        if not isinstance(c, Mapping):
            continue
        msg_raw = c.get("message")
        msg_map = msg_raw if isinstance(msg_raw, Mapping) else {}
        role = str(msg_map.get("role") or "assistant")
        raw_content = msg_map.get("content")
        content_val: str | None = str(raw_content) if raw_content is not None else None
        reasoning_raw = msg_map.get("reasoning_content")
        if reasoning_raw is None:
            reasoning_raw = msg_map.get("reasoning")
        reasoning_val: str | None = (
            str(reasoning_raw) if reasoning_raw is not None else None
        )

        clean_content = content_val
        if parse_think_tags and content_val is not None and _THINK_OPEN in content_val:
            parsed_c, parsed_r = _split_think_tags(content_val)
            clean_content = parsed_c
            if parsed_r:
                reasoning_val = (
                    (reasoning_val + parsed_r) if reasoning_val else parsed_r
                )

        raw_tcs = msg_map.get("tool_calls") or []
        tcs = tuple(
            ToolCall.from_dict(tc, default_index=i)
            for i, tc in enumerate(raw_tcs)
            if isinstance(tc, Mapping)
        )
        choices_out.append(
            ChatChoice(
                index=int(c.get("index", idx)),
                message=ChatMessage(
                    role=role,
                    content=clean_content,
                    reasoning_content=reasoning_val,
                    tool_calls=tcs,
                    raw_content=content_val,
                ),
                finish_reason=c.get("finish_reason"),
            )
        )

    return ChatCompletionResponse(
        id=str(data.get("id") or ""),
        model=str(data.get("model") or ""),
        created=int(data.get("created") or 0),
        choices=tuple(choices_out),
        usage=Usage.from_dict(data.get("usage")),
        request_id=request_id,
        raw=data,
    )
