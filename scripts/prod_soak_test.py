#!/usr/bin/env python3
"""Production HTTP fault-injection, functional, and long-running stability test harness for Q4Engine (`q4_serve`).

Pure Python 3 stdlib-only (0 third-party dependencies, 0 MiB VRAM).
Tests live OpenAI-compatible endpoints (/health, /ready, /metrics, /v1/models,
/v1/completions, /v1/chat/completions) against a running q4_serve instance.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import select
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlparse

try:
    from scripts._common import (
        CANONICAL_PROMPTS,
        accumulate_sse_tool_call_deltas,
        fetch_first_model_id,
        full_url_path,
        open_http_connection,
        parse_int_list,
        parse_sse_data_line,
        summarize_latencies,
    )
    from scripts._common import (
        percentile as percentile,
    )
    from scripts.probe_credentials import add_api_key_options, redact
except ModuleNotFoundError:  # Direct invocation or scripts/ on sys.path.
    from _common import (
        CANONICAL_PROMPTS,
        accumulate_sse_tool_call_deltas,
        fetch_first_model_id,
        full_url_path,
        open_http_connection,
        parse_int_list,
        parse_sse_data_line,
        summarize_latencies,
    )
    from _common import (
        percentile as percentile,
    )
    from probe_credentials import add_api_key_options, redact


WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit",
                    },
                },
                "required": ["city"],
            },
        },
    }
]

PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)(?:\s+\d+)?$"
)


@dataclass
class CheckResult:
    name: str
    category: str
    passed: bool
    duration_ms: float
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class InferenceResult:
    ok: bool
    status_code: int
    endpoint: str
    stream: bool
    e2e_ms: float
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    chunk_count: int = 0
    text: str = ""
    reasoning_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    saw_done: bool = False
    saw_usage_chunk: bool = False
    response_headers: dict[str, str] = field(default_factory=dict)
    error: str = ""


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition format into a flat metric_name -> float dict.

    Labeled metrics are stored as both `name{labels}` and summed under `name` if
    no unlabeled sample exists.
    """
    unlabeled: dict[str, float] = {}
    labeled: dict[str, float] = {}
    labeled_sums: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = PROM_LINE_RE.match(line)
        if not m:
            continue
        name, labels, val_str = m.group(1), m.group(2), m.group(3)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if labels:
            labeled[f"{name}{{{labels}}}"] = val
            labeled_sums[name] = labeled_sums.get(name, 0.0) + val
        else:
            unlabeled[name] = val
    out: dict[str, float] = {}
    out.update(labeled_sums)
    out.update(labeled)
    out.update(unlabeled)
    return out


def metric_first(metrics: dict[str, float], *names: str) -> float | None:
    for name in names:
        if name in metrics:
            return metrics[name]
    return None


def active_kv_pages(metrics: dict[str, float]) -> tuple[float | None, float | None]:
    """Return (active_kv, reclaimable_idle); falls back to raw kv_used when idle metric is absent."""
    used = metric_first(metrics, "q4engine_kv_pages_used", "q4engine_session_used_pages")
    idle = metrics.get("q4engine_kv_pages_reclaimable_idle")
    if used is None:
        return None, idle
    return (used - idle) if idle is not None else used, idle


def kv_active_delta(before_m: dict[str, float], after_m: dict[str, float]) -> float:
    """Delta in active (non-reclaimable) KV pages between two scrapes, falling back to raw used."""
    before_used = metric_first(before_m, "q4engine_kv_pages_used", "q4engine_session_used_pages")
    after_used = metric_first(after_m, "q4engine_kv_pages_used", "q4engine_session_used_pages")
    if before_used is None or after_used is None:
        return 0.0
    before_active, before_idle = active_kv_pages(before_m)
    after_active, after_idle = active_kv_pages(after_m)
    if (
        before_idle is not None
        and after_idle is not None
        and before_active is not None
        and after_active is not None
    ):
        return after_active - before_active
    return after_used - before_used


class HttpClient:
    """Minimal thread-safe stdlib HTTP/1.1 + SSE + raw-socket client."""

    def __init__(self, base_url: str, timeout: float = 60.0, api_key: str = "") -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme in {base_url!r}; expected http:// or https://")
        self.base_url = base_url.rstrip("/")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.timeout = timeout
        self.api_key = api_key

    def _connect(self, timeout: float | None = None) -> http.client.HTTPConnection:
        t = self.timeout if timeout is None else timeout
        return open_http_connection(self.scheme, self.host, self.port, t)

    def _full_path(self, path: str) -> str:
        return full_url_path(self.base_path, path)

    def _apply_auth(self, headers: dict[str, str], skip_auth: bool = False) -> None:
        if skip_auth or not self.api_key:
            return
        if not any(k.lower() == "authorization" for k in headers):
            headers["Authorization"] = f"Bearer {self.api_key}"

    def auth_header_line(self) -> str:
        if not self.api_key:
            return ""
        return f"Authorization: Bearer {self.api_key}\r\n"

    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        skip_auth: bool = False,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = self._connect(timeout=timeout)
        req_headers = {"Connection": "close"}
        if headers:
            req_headers.update(headers)
        self._apply_auth(req_headers, skip_auth=skip_auth)
        try:
            conn.request(method, self._full_path(path), body=body, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, data
        finally:
            conn.close()

    def get_json(
        self,
        path: str,
        timeout: float | None = None,
        headers: dict[str, str] | None = None,
        skip_auth: bool = False,
    ) -> tuple[int, dict[str, str], Any]:
        status, resp_headers, raw = self.request(
            "GET", path, headers=headers, timeout=timeout, skip_auth=skip_auth
        )
        try:
            parsed = json.loads(raw.decode("utf-8", errors="replace")) if raw else None
        except json.JSONDecodeError:
            parsed = None
        return status, resp_headers, parsed

    def scrape_metrics(self, timeout: float = 10.0) -> tuple[int, dict[str, float], str]:
        status, _, raw = self.request("GET", "/metrics", timeout=timeout)
        text = raw.decode("utf-8", errors="replace")
        return status, parse_prometheus_metrics(text), text

    def infer(
        self,
        path: str,
        payload: dict[str, Any],
        timeout: float | None = None,
        extra_headers: dict[str, str] | None = None,
        skip_auth: bool = False,
    ) -> InferenceResult:
        is_stream = bool(payload.get("stream", False))
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if is_stream else "application/json",
            "Connection": "close",
        }
        if extra_headers:
            headers.update(extra_headers)
        self._apply_auth(headers, skip_auth=skip_auth)
        t0 = time.perf_counter()
        conn = self._connect(timeout=timeout)
        try:
            conn.request("POST", self._full_path(path), body=body, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            if status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                return InferenceResult(
                    ok=False,
                    status_code=status,
                    endpoint=path,
                    stream=is_stream,
                    e2e_ms=(time.perf_counter() - t0) * 1000.0,
                    response_headers=resp_headers,
                    error=f"HTTP {status}: {redact(err_body, self.api_key)[:300]}",
                )

            if not is_stream:
                raw = resp.read()
                t_end = time.perf_counter()
                e2e_ms = (t_end - t0) * 1000.0
                obj = json.loads(raw.decode("utf-8"))
                return _parse_sync_response(path, obj, e2e_ms, response_headers=resp_headers)

            # Streaming SSE response
            t_first: float | None = None
            t_last: float | None = None
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_map: dict[int, dict[str, Any]] = {}
            finish_reason = ""
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0
            chunk_count = 0
            saw_done = False
            saw_usage_chunk = False

            while True:
                line_bytes = resp.readline()
                if not line_bytes:
                    break
                data_str = parse_sse_data_line(line_bytes, errors="strict")
                if data_str is None:
                    continue
                if data_str == "[DONE]":
                    saw_done = True
                    break
                chunk = json.loads(data_str)
                if "error" in chunk:
                    return InferenceResult(
                        ok=False,
                        status_code=500,
                        endpoint=path,
                        stream=True,
                        e2e_ms=(time.perf_counter() - t0) * 1000.0,
                        response_headers=resp_headers,
                        error=redact(f"SSE error event: {chunk['error']}", self.api_key),
                    )
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    saw_usage_chunk = True
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or 0)
                    completion_tokens = int(usage.get("completion_tokens", completion_tokens) or 0)
                    total_tokens = int(
                        usage.get("total_tokens", prompt_tokens + completion_tokens) or 0
                    )
                choices = chunk.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    now = time.perf_counter()
                    if "delta" in c0 and isinstance(c0["delta"], dict):
                        delta = c0["delta"]
                        c_txt = delta.get("content")
                        r_txt = delta.get("reasoning_content")
                        if r_txt is None:
                            r_txt = delta.get("reasoning")
                        tc_list = delta.get("tool_calls")
                        emitted = False
                        if isinstance(r_txt, str) and r_txt:
                            reasoning_parts.append(r_txt)
                            emitted = True
                        if isinstance(c_txt, str) and c_txt:
                            text_parts.append(c_txt)
                            emitted = True
                        if isinstance(tc_list, list) and tc_list:
                            emitted = True
                            accumulate_sse_tool_call_deltas(tool_map, tc_list)
                        if emitted:
                            chunk_count += 1
                            if t_first is None:
                                t_first = now
                            t_last = now
                    elif isinstance(c0.get("text"), str) and c0["text"]:
                        text_parts.append(c0["text"])
                        chunk_count += 1
                        if t_first is None:
                            t_first = now
                        t_last = now

            t_end = time.perf_counter()
            e2e_ms = (t_end - t0) * 1000.0
            ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else e2e_ms
            eff_tokens = completion_tokens if completion_tokens > 0 else chunk_count
            tpot_ms: float | None = None
            if t_first is not None and t_last is not None and eff_tokens > 1:
                tpot_ms = ((t_last - t_first) * 1000.0) / float(eff_tokens - 1)
            elif eff_tokens == 1:
                tpot_ms = 0.0

            ordered_tools = [tool_map[i] for i in sorted(tool_map.keys())]
            return InferenceResult(
                ok=True,
                status_code=200,
                endpoint=path,
                stream=True,
                e2e_ms=e2e_ms,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=eff_tokens,
                total_tokens=total_tokens,
                chunk_count=chunk_count,
                text="".join(text_parts),
                reasoning_text="".join(reasoning_parts),
                tool_calls=ordered_tools,
                finish_reason=finish_reason,
                saw_done=saw_done,
                saw_usage_chunk=saw_usage_chunk,
                response_headers=resp_headers,
            )
        except Exception as exc:
            return InferenceResult(
                ok=False,
                status_code=0,
                endpoint=path,
                stream=is_stream,
                e2e_ms=(time.perf_counter() - t0) * 1000.0,
                error=redact(f"{type(exc).__name__}: {exc}", self.api_key),
            )
        finally:
            conn.close()

    def raw_socket(self, timeout: float | None = None) -> socket.socket:
        t = self.timeout if timeout is None else timeout
        return socket.create_connection((self.host, self.port), timeout=t)


def _parse_sync_response(
    path: str,
    obj: dict[str, Any],
    e2e_ms: float,
    response_headers: dict[str, str] | None = None,
) -> InferenceResult:
    choices = obj.get("choices") or []
    usage = obj.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
    text = ""
    reasoning_text = ""
    tool_calls: list[dict[str, Any]] = []
    finish_reason = ""
    if choices:
        c0 = choices[0]
        finish_reason = str(c0.get("finish_reason") or "")
        if "message" in c0 and isinstance(c0["message"], dict):
            msg = c0["message"]
            if isinstance(msg.get("content"), str):
                text = msg["content"]
            rc = msg.get("reasoning_content")
            if rc is None:
                rc = msg.get("reasoning")
            if isinstance(rc, str):
                reasoning_text = rc
            if isinstance(msg.get("tool_calls"), list):
                tool_calls = msg["tool_calls"]
        elif isinstance(c0.get("text"), str):
            text = c0["text"]
    tpot_ms = (e2e_ms / float(completion_tokens)) if completion_tokens > 0 else None
    return InferenceResult(
        ok=True,
        status_code=200,
        endpoint=path,
        stream=False,
        e2e_ms=e2e_ms,
        ttft_ms=e2e_ms,
        tpot_ms=tpot_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        chunk_count=1 if (text or reasoning_text or tool_calls) else 0,
        text=text,
        reasoning_text=reasoning_text,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        saw_done=True,
        response_headers=response_headers or {},
    )


def parse_raw_http_response(raw: bytes) -> tuple[int, dict[str, str], bytes]:
    if not raw:
        return 0, {}, b""
    sep = raw.find(b"\r\n\r\n")
    head_bytes = raw[:sep] if sep != -1 else raw
    body = raw[sep + 4 :] if sep != -1 else b""
    lines = head_bytes.split(b"\r\n")
    if not lines:
        return 0, {}, body
    status_parts = lines[0].decode("latin-1", errors="replace").split(" ", 2)
    status_code = 0
    if len(status_parts) >= 2 and status_parts[1].isdigit():
        status_code = int(status_parts[1])
    headers: dict[str, str] = {}
    for hdr in lines[1:]:
        if b":" in hdr:
            k, v = hdr.split(b":", 1)
            headers[k.decode("latin-1", errors="replace").strip().lower()] = v.decode(
                "latin-1", errors="replace"
            ).strip()
    return status_code, headers, body


def recv_raw_http(sock: socket.socket, timeout: float = 10.0, max_bytes: int = 262144) -> bytes:
    sock.settimeout(timeout)
    chunks: list[bytes] = []
    total = 0
    deadline = time.monotonic() + timeout
    while total < max_bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        sock.settimeout(remaining)
        try:
            data = sock.recv(8192)
        except TimeoutError:
            break
        except ConnectionResetError:
            break
        if not data:
            break
        chunks.append(data)
        total += len(data)
        joined = b"".join(chunks)
        sep = joined.find(b"\r\n\r\n")
        if sep != -1:
            _, hdrs, body = parse_raw_http_response(joined)
            cl = hdrs.get("content-length")
            if cl and cl.isdigit() and len(body) >= int(cl):
                return joined
            if hdrs.get("transfer-encoding", "").lower() == "chunked" and b"0\r\n\r\n" in body:
                return joined
    return b"".join(chunks)


def validate_tool_calls_payload(tool_calls: list[dict[str, Any]]) -> tuple[bool, str]:
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            return False, f"tool_calls[{idx}] is not an object"
        if not tc.get("id"):
            return False, f"tool_calls[{idx}] missing id"
        fn = tc.get("function")
        if not isinstance(fn, dict) or not fn.get("name"):
            return False, f"tool_calls[{idx}] missing function.name"
        args = fn.get("arguments", "")
        if not isinstance(args, str):
            return False, f"tool_calls[{idx}].function.arguments is not a string"
        try:
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return False, f"tool_calls[{idx}].function.arguments JSON is not an object"
        except json.JSONDecodeError as exc:
            return False, f"tool_calls[{idx}].function.arguments invalid JSON: {exc}"
    return True, "ok"


def _contains_secret(value: Any, secret: str) -> bool:
    if not secret:
        return False
    if isinstance(value, str):
        return secret in value
    if isinstance(value, dict):
        return any(_contains_secret(k, secret) or _contains_secret(v, secret) for k, v in value.items())
    if isinstance(value, list):
        return any(_contains_secret(item, secret) for item in value)
    return False


def validate_log_jsonl(path: str, api_key: str = "") -> CheckResult:
    """Validate a `q4_serve --log-format json` JSONL log file.

    Checks that every non-empty line is valid UTF-8 and valid JSON object,
    contains required non-empty fields (`ts`, `level`, `event`), and has zero
    leakage of `api_key` when provided (without ever echoing the secret).
    """
    t0 = time.perf_counter()
    required_fields = ("ts", "level", "event")
    non_empty_lines = 0
    empty_lines = 0
    valid_lines = 0
    bad_json_lines: list[int] = []
    non_object_lines: list[int] = []
    missing_fields_samples: list[dict[str, Any]] = []
    missing_fields_count = 0
    api_key_leak_lines: list[int] = []
    events_seen: dict[str, int] = {}
    reasons: list[str] = []

    try:
        with open(path, encoding="utf-8", errors="strict") as f:
            for lineno, raw_line in enumerate(f, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    empty_lines += 1
                    continue
                non_empty_lines += 1
                raw_leaked = bool(api_key) and (api_key in raw_line)
                if raw_leaked:
                    api_key_leak_lines.append(lineno)

                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    bad_json_lines.append(lineno)
                    continue

                if not isinstance(obj, dict):
                    non_object_lines.append(lineno)
                    continue

                if api_key and not raw_leaked and _contains_secret(obj, api_key):
                    api_key_leak_lines.append(lineno)

                missing = [
                    k
                    for k in required_fields
                    if k not in obj or not isinstance(obj[k], str) or not obj[k].strip()
                ]
                if missing:
                    missing_fields_count += 1
                    if len(missing_fields_samples) < 5:
                        missing_fields_samples.append({"line": lineno, "missing": missing})
                    continue

                valid_lines += 1
                ev = redact(obj["event"], api_key)
                events_seen[ev] = events_seen.get(ev, 0) + 1
    except FileNotFoundError:
        reasons.append(f"file not found: {path}")
    except UnicodeDecodeError as exc:
        reasons.append(f"invalid UTF-8 at byte {exc.start}: {exc.reason}")
    except OSError as exc:
        reasons.append(f"failed to read file: {exc}")

    if not reasons and non_empty_lines == 0:
        reasons.append("file contains no non-empty JSONL lines")
    if bad_json_lines:
        reasons.append(f"invalid JSON on {len(bad_json_lines)} line(s): {bad_json_lines[:5]}")
    if non_object_lines:
        reasons.append(
            f"non-object JSON on {len(non_object_lines)} line(s): {non_object_lines[:5]}"
        )
    if missing_fields_count:
        reasons.append(
            f"missing required fields (ts/level/event) on {missing_fields_count} line(s): "
            f"{missing_fields_samples[:5]}"
        )
    if api_key_leak_lines:
        reasons.append(
            f"api_key leaked on {len(api_key_leak_lines)} line(s): {api_key_leak_lines[:5]}"
        )

    passed = len(reasons) == 0
    elapsed = (time.perf_counter() - t0) * 1000.0
    if passed:
        detail = (
            f"lines={valid_lines}/{non_empty_lines} empty={empty_lines} "
            f"events={len(events_seen)} api_key_checked={bool(api_key)} leaks=0"
        )
    else:
        detail = "; ".join(reasons)

    return CheckResult(
        name="validate_log_jsonl",
        category="observability",
        passed=passed,
        duration_ms=elapsed,
        detail=detail,
        metrics={
            "path": path,
            "non_empty_lines": non_empty_lines,
            "empty_lines": empty_lines,
            "valid_lines": valid_lines,
            "bad_json_count": len(bad_json_lines),
            "bad_json_lines_sample": bad_json_lines[:5],
            "non_object_count": len(non_object_lines),
            "non_object_lines_sample": non_object_lines[:5],
            "missing_fields_count": missing_fields_count,
            "missing_fields_samples": missing_fields_samples,
            "api_key_checked": bool(api_key),
            "api_key_leak_count": len(api_key_leak_lines),
            "api_key_leak_lines_sample": api_key_leak_lines[:5],
            "events": events_seen,
            "errors": reasons,
        },
    )


class ProdSoakHarness:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.client = HttpClient(args.url, timeout=args.timeout, api_key=args.api_key)
        self.model = args.model or ""
        self.results: list[CheckResult] = []
        self.pre_metrics: dict[str, float] = {}
        self.post_metrics: dict[str, float] = {}
        self.baseline_requests_active: float = 1.0
        self.baseline_connections_active: float = 1.0
        self.abort_leak_report: dict[str, Any] = {}

    def log(self, msg: str) -> None:
        if self.args.verbose:
            ts = time.strftime("%H:%M:%S")
            print(f"[{ts}] {msg}", flush=True)

    def record(self, res: CheckResult) -> None:
        self.results.append(res)
        tag = "PASS" if res.passed else "FAIL"
        print(
            f"  [{tag}] {res.category}/{res.name:<34s} {res.duration_ms:8.1f} ms  {res.detail}",
            flush=True,
        )

    def discover_model(self) -> None:
        if self.model:
            return
        headers = {"Accept": "application/json", "Connection": "close"}
        self.client._apply_auth(headers)
        conn = self.client._connect(timeout=10.0)
        try:
            self.model = fetch_first_model_id(
                conn,
                self.client._full_path("/v1/models"),
                headers,
            )
        except Exception as exc:
            msg = redact(
                f"Failed to discover model from {self.client.base_url}/v1/models: {exc}",
                self.client.api_key,
            )
            print(f"ERROR: {msg}. Pass --model explicitly to skip discovery.", file=sys.stderr)
            raise RuntimeError(f"{msg} (pass --model explicitly)") from exc
        finally:
            conn.close()

    def check_health_ready_metrics(self, phase: str) -> dict[str, float]:
        t0 = time.perf_counter()
        h_status, _, h_json = self.client.get_json("/health", timeout=10.0, skip_auth=True)
        r_status, _, r_json = self.client.get_json("/ready", timeout=10.0, skip_auth=True)
        m_status, metrics, raw_metrics = self.client.scrape_metrics(timeout=10.0)
        elapsed = (time.perf_counter() - t0) * 1000.0

        ok = h_status == 200 and r_status == 200 and m_status == 200 and len(metrics) > 0
        if isinstance(r_json, dict) and "ready" in r_json and not r_json["ready"]:
            ok = False

        kv_used = metric_first(metrics, "q4engine_kv_pages_used", "q4engine_session_used_pages")
        kv_total = metric_first(metrics, "q4engine_kv_pages_total")
        st_used = metric_first(
            metrics, "q4engine_resident_states_used", "q4engine_session_used_state_slots"
        )
        st_total = metric_first(metrics, "q4engine_resident_states_total")
        req_active = metric_first(metrics, "q4engine_requests_active")
        sched_active = metric_first(metrics, "q4engine_scheduler_active_requests")

        detail = (
            f"/health={h_status} /ready={r_status} /metrics={m_status} "
            f"gauges={len(metrics)} kv={kv_used}/{kv_total} "
            f"states={st_used}/{st_total} active={req_active} sched_active={sched_active}"
        )
        self.record(
            CheckResult(
                name=f"probe_{phase}",
                category="observability",
                passed=ok,
                duration_ms=elapsed,
                detail=detail,
                metrics={
                    "health_status": h_status,
                    "health_body": h_json,
                    "ready_status": r_status,
                    "ready_body": r_json,
                    "metrics_status": m_status,
                    "metrics_bytes": len(raw_metrics),
                    "kv_pages_used": kv_used,
                    "kv_pages_total": kv_total,
                    "resident_states_used": st_used,
                    "resident_states_total": st_total,
                    "requests_active": req_active,
                    "scheduler_active_requests": sched_active,
                },
            )
        )
        return metrics

    # ------------------------------------------------------------------
    # Functional Suite
    # ------------------------------------------------------------------
    def run_functional_suite(self) -> None:
        print("\n=== Functional Suite ===", flush=True)

        # 1. Canonical 4 completion prompts
        for pname, prompt in CANONICAL_PROMPTS.items():
            res = self.client.infer(
                "/v1/completions",
                {
                    "model": self.model,
                    "prompt": prompt,
                    "max_tokens": self.args.func_max_tokens,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            ok = res.ok and len(res.text.strip()) > 0 and "\ufffd" not in res.text
            issues: list[str] = []
            if not res.ok:
                issues.append(res.error)
            if not res.text.strip():
                issues.append("empty output")
            if "\ufffd" in res.text:
                issues.append("contains U+FFFD replacement char")
            if pname == "count_1_100":
                if ",," in res.text:
                    ok = False
                    issues.append("double-comma ',,' corruption detected")
            detail = (
                f"tokens={res.completion_tokens} finish={res.finish_reason} "
                f"preview={res.text[:60]!r}"
                if ok
                else "; ".join(issues)
            )
            self.record(
                CheckResult(
                    name=pname,
                    category="functional",
                    passed=ok,
                    duration_ms=res.e2e_ms,
                    detail=detail,
                    metrics={
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "finish_reason": res.finish_reason,
                    },
                )
            )

        # 2. Greedy override determinism (temperature=0.0 repeated twice)
        t0 = time.perf_counter()
        greedy_payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": "List the first 5 prime numbers separated by commas."}
            ],
            "max_tokens": 48,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        g1 = self.client.infer("/v1/chat/completions", greedy_payload)
        g2 = self.client.infer("/v1/chat/completions", greedy_payload)
        elapsed = (time.perf_counter() - t0) * 1000.0
        g_ok = (
            g1.ok
            and g2.ok
            and (g1.text == g2.text)
            and (g1.reasoning_text == g2.reasoning_text)
            and bool(g1.text.strip() or g1.reasoning_text.strip())
        )
        self.record(
            CheckResult(
                name="greedy_override_temp0",
                category="functional",
                passed=g_ok,
                duration_ms=elapsed,
                detail=(
                    f"exact_match={g1.text == g2.text} len={len(g1.text)} preview={g1.text[:50]!r}"
                    if g_ok
                    else f"mismatch or error: g1_ok={g1.ok}({g1.error}) g2_ok={g2.ok}({g2.error}) "
                    f"g1={g1.text[:40]!r} vs g2={g2.text[:40]!r}"
                ),
            )
        )

        # 3. Sync & streaming tool-call + <think>
        for stream_mode in (False, True):
            mode_label = "streaming" if stream_mode else "sync"
            tc_payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Check the current weather in Tokyo in celsius using the get_weather tool."
                        ),
                    }
                ],
                "tools": WEATHER_TOOLS,
                "tool_choice": "auto",
                "max_tokens": 192,
                "temperature": 0.0,
                "stream": stream_mode,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": True},
            }
            tc_res = self.client.infer("/v1/chat/completions", tc_payload)
            tc_valid, tc_msg = validate_tool_calls_payload(tc_res.tool_calls)
            has_signal = bool(tc_res.text.strip() or tc_res.reasoning_text.strip() or tc_res.tool_calls)
            no_corrupt = ("\ufffd" not in tc_res.text) and ("\ufffd" not in tc_res.reasoning_text)
            ok = tc_res.ok and tc_valid and has_signal and no_corrupt and (not stream_mode or tc_res.saw_done)
            detail = (
                f"finish={tc_res.finish_reason} tool_calls={len(tc_res.tool_calls)} "
                f"think_chars={len(tc_res.reasoning_text)} content_chars={len(tc_res.text)} "
                f"ttft={tc_res.ttft_ms:.1f}ms"
                if ok
                else f"err={tc_res.error} tc_valid={tc_valid}({tc_msg}) saw_done={tc_res.saw_done}"
            )
            self.record(
                CheckResult(
                    name=f"{mode_label}_tool_call_and_think",
                    category="functional",
                    passed=ok,
                    duration_ms=tc_res.e2e_ms,
                    detail=detail,
                    metrics={
                        "tool_calls": len(tc_res.tool_calls),
                        "reasoning_chars": len(tc_res.reasoning_text),
                        "content_chars": len(tc_res.text),
                        "finish_reason": tc_res.finish_reason,
                        "ttft_ms": tc_res.ttft_ms,
                    },
                )
            )

        # 4. Multi-turn edit / JSON repetition (exercises prefix/tail reuse)
        t0 = time.perf_counter()
        _, m_before_mt, _ = self.client.scrape_metrics()
        shared_system = (
            "You are a precise code and JSON refactoring assistant. "
            "Always preserve existing keys and output concise valid JSON."
        )
        base_doc = json.dumps(
            {
                "service": "q4_serve",
                "version": 1,
                "limits": {"max_batch_size": 32, "max_kv_pages": 2048, "mtp_depth": 3},
                "endpoints": ["/health", "/ready", "/metrics", "/v1/chat/completions"],
            },
            indent=2,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": shared_system},
            {
                "role": "user",
                "content": f"Given this config:\n{base_doc}\nUpdate version to 2 and return JSON.",
            },
        ]
        mt_turns: list[InferenceResult] = []
        mt_ok = True
        for turn_idx, follow_up in enumerate(
            [
                None,
                "Now update max_batch_size to 64 and keep all other fields unchanged. Return JSON.",
                "Now add '/v1/completions' to endpoints and set version to 3. Return JSON.",
            ]
        ):
            if follow_up is not None:
                messages.append({"role": "user", "content": follow_up})
            r = self.client.infer(
                "/v1/chat/completions",
                {
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "stream": (turn_idx == 2),
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            mt_turns.append(r)
            if not r.ok or not (r.text.strip() or r.reasoning_text.strip()) or "\ufffd" in r.text:
                mt_ok = False
                break
            messages.append({"role": "assistant", "content": r.text})
        _, m_after_mt, _ = self.client.scrape_metrics()
        mt_ms = (time.perf_counter() - t0) * 1000.0
        prefix_delta = (
            m_after_mt.get("q4engine_prefix_hit_tokens_total", 0.0)
            - m_before_mt.get("q4engine_prefix_hit_tokens_total", 0.0)
        )
        self.record(
            CheckResult(
                name="multi_turn_edit_json_repetition",
                category="functional",
                passed=mt_ok,
                duration_ms=mt_ms,
                detail=(
                    f"turns={len(mt_turns)}/3 prefix_hit_delta={int(prefix_delta)} "
                    f"turn_toks={[t.completion_tokens for t in mt_turns]}"
                ),
                metrics={
                    "turns_completed": len(mt_turns),
                    "prefix_hit_tokens_delta": prefix_delta,
                },
            )
        )

        # 5. Concurrent B=4 / B=8 / B=16 bursts
        for batch_size in self.args.concurrency_levels:
            self._run_concurrent_batch(batch_size)

        # 6. Optional OpenAI extension & auth checks
        if self.args.api_key:
            self._check_api_key_auth_401()
        if self.args.check_openai_ext or self.args.check_model_by_id:
            self._check_model_by_id()
        if self.args.check_openai_ext or self.args.check_stream_usage:
            self._check_stream_include_usage()
        if self.args.check_openai_ext or self.args.check_request_id:
            self._check_request_id()

    def _has_json_error(self, raw: bytes) -> bool:
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            return isinstance(obj, dict) and "error" in obj
        except json.JSONDecodeError:
            return False

    def _check_api_key_auth_401(self) -> None:
        t0 = time.perf_counter()
        h_st, _, _ = self.client.request("GET", "/health", timeout=10.0, skip_auth=True)
        r_st, _, _ = self.client.request("GET", "/ready", timeout=10.0, skip_auth=True)

        no_auth_models_st, _, no_auth_models_body = self.client.request(
            "GET", "/v1/models", timeout=10.0, skip_auth=True
        )
        bad_auth_models_st, _, bad_auth_models_body = self.client.request(
            "GET",
            "/v1/models",
            headers={"Authorization": "Bearer invalid-q4-soak-key"},
            timeout=10.0,
            skip_auth=True,
        )
        ok_auth_models_st, _, _ = self.client.request("GET", "/v1/models", timeout=10.0)

        chat_body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": False,
            }
        ).encode("utf-8")
        no_auth_chat_st, _, no_auth_chat_body = self.client.request(
            "POST",
            "/v1/chat/completions",
            body=chat_body,
            headers={"Content-Type": "application/json"},
            timeout=10.0,
            skip_auth=True,
        )
        bad_auth_chat_st, _, bad_auth_chat_body = self.client.request(
            "POST",
            "/v1/chat/completions",
            body=chat_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer invalid-q4-soak-key",
            },
            timeout=10.0,
            skip_auth=True,
        )

        elapsed = (time.perf_counter() - t0) * 1000.0
        ok = (
            h_st == 200
            and r_st == 200
            and no_auth_models_st == 401
            and self._has_json_error(no_auth_models_body)
            and bad_auth_models_st == 401
            and self._has_json_error(bad_auth_models_body)
            and ok_auth_models_st == 200
            and no_auth_chat_st == 401
            and self._has_json_error(no_auth_chat_body)
            and bad_auth_chat_st == 401
            and self._has_json_error(bad_auth_chat_body)
        )
        self.record(
            CheckResult(
                name="api_key_auth_401",
                category="functional",
                passed=ok,
                duration_ms=elapsed,
                detail=(
                    f"health={h_st} ready={r_st} models(no/bad/ok)="
                    f"{no_auth_models_st}/{bad_auth_models_st}/{ok_auth_models_st} "
                    f"chat(no/bad)={no_auth_chat_st}/{bad_auth_chat_st}"
                ),
                metrics={
                    "health_status": h_st,
                    "ready_status": r_st,
                    "models_no_auth": no_auth_models_st,
                    "models_bad_auth": bad_auth_models_st,
                    "models_valid_auth": ok_auth_models_st,
                    "chat_no_auth": no_auth_chat_st,
                    "chat_bad_auth": bad_auth_chat_st,
                },
            )
        )

    def _check_model_by_id(self) -> None:
        t0 = time.perf_counter()
        known_st, _, known_obj = self.client.get_json(f"/v1/models/{self.model}", timeout=10.0)
        miss_st, _, miss_raw = self.client.request(
            "GET", "/v1/models/__nonexistent_q4_model_id__", timeout=10.0
        )
        elapsed = (time.perf_counter() - t0) * 1000.0

        known_ok = (
            known_st == 200
            and isinstance(known_obj, dict)
            and known_obj.get("id") == self.model
            and known_obj.get("object") == "model"
        )
        miss_ok = miss_st == 404 and self._has_json_error(miss_raw)
        ok = known_ok and miss_ok
        self.record(
            CheckResult(
                name="model_by_id_get_and_404",
                category="functional",
                passed=ok,
                duration_ms=elapsed,
                detail=f"known={known_st}(id_match={known_ok}) unknown={miss_st}(json_err={miss_ok})",
                metrics={
                    "known_status": known_st,
                    "known_id": known_obj.get("id") if isinstance(known_obj, dict) else None,
                    "unknown_status": miss_st,
                },
            )
        )

    def _check_stream_include_usage(self) -> None:
        t0 = time.perf_counter()
        base_payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Reply with the word ok."}],
            "max_tokens": 12,
            "temperature": 0.0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        with_usage = self.client.infer(
            "/v1/chat/completions",
            {**base_payload, "stream_options": {"include_usage": True}},
        )
        without_usage = self.client.infer(
            "/v1/chat/completions",
            {**base_payload, "stream_options": {"include_usage": False}},
        )
        elapsed = (time.perf_counter() - t0) * 1000.0

        usage_math_ok = (
            with_usage.total_tokens == 0
            or with_usage.total_tokens == (with_usage.prompt_tokens + with_usage.completion_tokens)
        )
        inc_ok = (
            with_usage.ok
            and with_usage.saw_done
            and with_usage.saw_usage_chunk
            and with_usage.prompt_tokens > 0
            and with_usage.completion_tokens > 0
            and usage_math_ok
        )
        exc_ok = (
            without_usage.ok
            and without_usage.saw_done
            and not without_usage.saw_usage_chunk
        )
        ok = inc_ok and exc_ok
        self.record(
            CheckResult(
                name="stream_options_include_usage",
                category="functional",
                passed=ok,
                duration_ms=elapsed,
                detail=(
                    f"include_true(usage={with_usage.saw_usage_chunk}, "
                    f"pt={with_usage.prompt_tokens}, ct={with_usage.completion_tokens}, "
                    f"tot={with_usage.total_tokens}) "
                    f"include_false(usage={without_usage.saw_usage_chunk})"
                ),
                metrics={
                    "include_true_ok": inc_ok,
                    "include_false_ok": exc_ok,
                    "prompt_tokens": with_usage.prompt_tokens,
                    "completion_tokens": with_usage.completion_tokens,
                    "total_tokens": with_usage.total_tokens,
                },
            )
        )

    def _check_request_id(self) -> None:
        t0 = time.perf_counter()
        custom_sync_id = "q4-soak-sync-req-12345"
        custom_stream_id = "q4-soak-stream-req-67890"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Say ok."}],
            "max_tokens": 8,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        sync_custom = self.client.infer(
            "/v1/chat/completions",
            {**payload, "stream": False},
            extra_headers={"X-Request-Id": custom_sync_id},
        )
        stream_custom = self.client.infer(
            "/v1/chat/completions",
            {**payload, "stream": True},
            extra_headers={"X-Request-Id": custom_stream_id},
        )
        sync_auto = self.client.infer(
            "/v1/chat/completions",
            {**payload, "stream": False},
        )
        elapsed = (time.perf_counter() - t0) * 1000.0

        echo_sync = sync_custom.response_headers.get("x-request-id", "")
        echo_stream = stream_custom.response_headers.get("x-request-id", "")
        gen_auto = sync_auto.response_headers.get("x-request-id", "")

        ok = (
            sync_custom.ok
            and stream_custom.ok
            and sync_auto.ok
            and echo_sync == custom_sync_id
            and echo_stream == custom_stream_id
            and bool(gen_auto.strip())
        )
        self.record(
            CheckResult(
                name="x_request_id_echo_and_gen",
                category="functional",
                passed=ok,
                duration_ms=elapsed,
                detail=(
                    f"sync_echo={echo_sync!r} stream_echo={echo_stream!r} "
                    f"auto_generated={gen_auto!r}"
                ),
                metrics={
                    "sync_echo_match": echo_sync == custom_sync_id,
                    "stream_echo_match": echo_stream == custom_stream_id,
                    "auto_generated": gen_auto,
                },
            )
        )

    # ------------------------------------------------------------------
    # 可选长文本压测套件（8K / 32K 真实输入）
    # ------------------------------------------------------------------
    @staticmethod
    def _build_long_context_prompt(target_tokens: int) -> tuple[str, str]:
        # Deterministic structured technical document targeting ~target_tokens BPE tokens
        # (~4 chars/token in English prose) with unique numbered sections so the final
        # query tests end-of-context retrieval without degenerate token repetition.
        target_chars = max(1024, target_tokens * 4)
        chunks: list[str] = [
            "You are reviewing a Q4Engine SM120 serving telemetry archive. "
            "Each section records a unique deployment checkpoint.\n\n"
        ]
        total_chars = len(chunks[0])
        sec_idx = 0
        while total_chars < target_chars:
            sec_idx += 1
            block = (
                f"Section {sec_idx:04d}: checkpoint_id=CKPT-{sec_idx:04d}, "
                f"kv_pages={256 + (sec_idx % 512)}, resident_states={16 + (sec_idx % 48)}, "
                f"mtp_depth={sec_idx % 4}, active_batch={1 + (sec_idx % 32)}. "
                "The scheduler balances chunked prefill fairness against interactive decode "
                "latency while preserving strict FP32 GDN recurrence and NVFP4 paged KV cache "
                "boundaries across multi-turn resident tail reuse.\n"
            )
            chunks.append(block)
            total_chars += len(block)
        last_tag = f"CKPT-{sec_idx:04d}"
        chunks.append(
            f"\nQuestion: What is the checkpoint_id of the final section ({sec_idx:04d})? "
            "Reply with one concise sentence."
        )
        return "".join(chunks), last_tag

    def run_long_context_suite(self) -> None:
        lengths = self.args.long_context_lengths
        print(f"\n=== Long-Context Suite (targets={lengths}) ===", flush=True)
        for target_toks in lengths:
            label = f"{target_toks // 1024}k" if target_toks % 1024 == 0 else str(target_toks)
            prompt_text, last_tag = self._build_long_context_prompt(target_toks)
            lc_timeout = max(self.args.timeout, 180.0 if target_toks >= 32768 else 90.0)
            res = self.client.infer(
                "/v1/chat/completions",
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt_text}],
                    "max_tokens": self.args.long_context_max_tokens,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=lc_timeout,
            )
            prefill_tps = (
                (res.prompt_tokens / (res.ttft_ms / 1000.0))
                if (res.ok and res.prompt_tokens > 0 and res.ttft_ms and res.ttft_ms > 0)
                else 0.0
            )
            has_output = bool(res.text.strip() or res.reasoning_text.strip())
            no_corrupt = ("\ufffd" not in res.text) and ("\ufffd" not in res.reasoning_text)
            ok = res.ok and res.saw_done and has_output and no_corrupt
            self.record(
                CheckResult(
                    name=f"long_context_{label}",
                    category="long_context",
                    passed=ok,
                    duration_ms=res.e2e_ms,
                    detail=(
                        f"target~{target_toks} prompt_tok={res.prompt_tokens} "
                        f"comp_tok={res.completion_tokens} ttft={res.ttft_ms:.1f}ms "
                        f"prefill={prefill_tps:.0f}tok/s last_tag={last_tag} "
                        f"preview={res.text[:48]!r}"
                        if ok
                        else f"target~{target_toks} err={res.error} saw_done={res.saw_done} "
                        f"has_output={has_output}"
                    ),
                    metrics={
                        "target_tokens": target_toks,
                        "prompt_chars": len(prompt_text),
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "ttft_ms": round(res.ttft_ms, 2) if res.ttft_ms is not None else None,
                        "tpot_ms": round(res.tpot_ms, 2) if res.tpot_ms is not None else None,
                        "e2e_ms": round(res.e2e_ms, 2),
                        "prefill_tok_s": round(prefill_tps, 1),
                        "last_checkpoint_tag": last_tag,
                    },
                )
            )

    # ------------------------------------------------------------------
    # Optional Mixed Interference Suite (large prompt + interactive cached follow-ups + dup prefix)
    # ------------------------------------------------------------------
    def run_mixed_interference_suite(self) -> None:
        long_tokens = self.args.mixed_long_tokens
        label = f"{long_tokens // 1024}k" if long_tokens % 1024 == 0 else str(long_tokens)
        print(
            f"\n=== Mixed Interference Suite (long_tokens={long_tokens}) ===",
            flush=True,
        )
        run_nonce = time.time_ns()
        long_timeout = max(self.args.timeout, 180.0 if long_tokens >= 32768 else 90.0)

        # 第一步：预热共享前缀，使后续请求命中缓存复用。
        shared_sys = (
            "You are a concise Q4Engine ops assistant. Keep replies brief and grounded. "
            f"[mixed-session-{run_nonce}]"
        )
        shared_context = (
            "Cluster summary: RTX PRO 6000 SM120 serving Qwen4-35B-A3B-FP8 with chunked prefill, "
            "paged KV cache, resident GDN/Conv/PLE tail reuse, and MTP speculative decoding. "
            "Operational SLOs prioritize interactive decode TPOT stability while long prompts "
            "stream through chunked prefill budgets."
        )
        warm_res = self.client.infer(
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"{shared_context}\nAcknowledge briefly."},
                ],
                "max_tokens": 16,
                "temperature": 0.0,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=self.args.timeout,
        )

        # 第二步：并发发送长输入与命中共用前缀的短续写请求。
        t0 = time.perf_counter()
        long_prompt_base, long_tag = self._build_long_context_prompt(long_tokens)
        long_prompt = f"[mixed-long-{run_nonce}]\n{long_prompt_base}"
        num_followups = 4

        def run_large_prompt() -> InferenceResult:
            return self.client.infer(
                "/v1/chat/completions",
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": long_prompt}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=long_timeout,
            )

        def run_interactive_followups() -> list[InferenceResult]:
            # Give the large prompt a small head start so prefill overlaps follow-up decode.
            time.sleep(0.05)
            results: list[InferenceResult] = []
            for idx in range(num_followups):
                r = self.client.infer(
                    "/v1/chat/completions",
                    {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": shared_sys},
                            {
                                "role": "user",
                                "content": f"{shared_context}\nFollow-up #{idx + 1}: list 2 SLOs.",
                            },
                        ],
                        "max_tokens": 24,
                        "temperature": 0.0,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=long_timeout,
                )
                results.append(r)
            return results

        with ThreadPoolExecutor(max_workers=2) as pool:
            long_fut = pool.submit(run_large_prompt)
            followup_fut = pool.submit(run_interactive_followups)
            long_res = long_fut.result()
            followup_results = followup_fut.result()

        interference_ms = (time.perf_counter() - t0) * 1000.0
        followup_ok = [
            r
            for r in followup_results
            if r.ok
            and r.saw_done
            and (r.text.strip() or r.reasoning_text.strip())
            and "\ufffd" not in r.text
            and "\ufffd" not in r.reasoning_text
        ]
        followup_tpots = [r.tpot_ms for r in followup_ok if r.tpot_ms is not None and r.tpot_ms >= 0]
        followup_ttfts = [r.ttft_ms for r in followup_ok if r.ttft_ms is not None]
        followup_e2es = [r.e2e_ms for r in followup_ok]
        tpot_summary = summarize_latencies(followup_tpots)
        ttft_summary = summarize_latencies(followup_ttfts)
        e2e_summary = summarize_latencies(followup_e2es)

        long_clean = (
            long_res.ok
            and long_res.saw_done
            and bool(long_res.text.strip() or long_res.reasoning_text.strip())
            and "\ufffd" not in long_res.text
            and "\ufffd" not in long_res.reasoning_text
        )
        interference_ok = warm_res.ok and long_clean and len(followup_ok) == num_followups
        self.record(
            CheckResult(
                name=f"mixed_interference_{label}",
                category="mixed_interference",
                passed=interference_ok,
                duration_ms=interference_ms,
                detail=(
                    f"warm_ok={warm_res.ok} long_ok={long_clean}(pt={long_res.prompt_tokens}, "
                    f"ttft={long_res.ttft_ms:.1f}ms) followups={len(followup_ok)}/{num_followups} "
                    f"TPOT(p50/p95/p99)={tpot_summary['p50']}/{tpot_summary['p95']}/{tpot_summary['p99']}ms "
                    f"TTFT(p50)={ttft_summary['p50']}ms"
                    if long_res.ttft_ms is not None
                    else f"warm_ok={warm_res.ok} long_ok={long_clean}(err={long_res.error}) "
                    f"followups={len(followup_ok)}/{num_followups}"
                ),
                metrics={
                    "warmup_ok": warm_res.ok,
                    "long_target_tokens": long_tokens,
                    "long_checkpoint_tag": long_tag,
                    "long_ok": long_clean,
                    "long_prompt_tokens": long_res.prompt_tokens,
                    "long_completion_tokens": long_res.completion_tokens,
                    "long_ttft_ms": round(long_res.ttft_ms, 2) if long_res.ttft_ms is not None else None,
                    "long_e2e_ms": round(long_res.e2e_ms, 2),
                    "followup_count": num_followups,
                    "followup_ok_count": len(followup_ok),
                    "followup_tpot_ms": tpot_summary,
                    "followup_ttft_ms": ttft_summary,
                    "followup_e2e_ms": e2e_summary,
                },
            )
        )

        # 第三步：重复发送相同长前缀，检验缓存命中增量。
        _, m_before, _ = self.client.scrape_metrics(timeout=10.0)
        dup_t0 = time.perf_counter()
        dup_body, dup_tag = self._build_long_context_prompt(long_tokens)
        dup_shared_prefix = f"[mixed-dup-{run_nonce}]\n{dup_body}"
        dup_payload_1 = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": f"{dup_shared_prefix}\nVariant A: reply with the final checkpoint_id.",
                }
            ],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        dup_payload_2 = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": f"{dup_shared_prefix}\nVariant B: confirm the final checkpoint_id.",
                }
            ],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        dup1 = self.client.infer("/v1/chat/completions", dup_payload_1, timeout=long_timeout)
        dup2 = self.client.infer("/v1/chat/completions", dup_payload_2, timeout=long_timeout)
        dup_ms = (time.perf_counter() - dup_t0) * 1000.0
        _, m_after, _ = self.client.scrape_metrics(timeout=10.0)

        prefix_hit_tokens_delta = (
            m_after.get("q4engine_prefix_hit_tokens_total", 0.0)
            - m_before.get("q4engine_prefix_hit_tokens_total", 0.0)
        )
        session_prefix_hits_delta = (
            m_after.get("q4engine_session_prefix_hits_total", 0.0)
            - m_before.get("q4engine_session_prefix_hits_total", 0.0)
        )
        session_prefix_tokens_matched_delta = (
            m_after.get("q4engine_session_prefix_tokens_matched_total", 0.0)
            - m_before.get("q4engine_session_prefix_tokens_matched_total", 0.0)
        )
        cold_ttft = dup1.ttft_ms
        warm_ttft = dup2.ttft_ms
        ttft_speedup = (
            round(cold_ttft / warm_ttft, 2)
            if (cold_ttft is not None and warm_ttft is not None and warm_ttft > 0)
            else None
        )
        dup_ok = (
            dup1.ok
            and dup2.ok
            and dup1.saw_done
            and dup2.saw_done
            and bool(dup1.text.strip() or dup1.reasoning_text.strip())
            and bool(dup2.text.strip() or dup2.reasoning_text.strip())
            and "\ufffd" not in dup1.text
            and "\ufffd" not in dup2.text
        )
        cold_str = f"{cold_ttft:.1f}ms" if cold_ttft is not None else "n/a"
        warm_str = f"{warm_ttft:.1f}ms" if warm_ttft is not None else "n/a"
        self.record(
            CheckResult(
                name=f"mixed_duplicate_prefix_pair_{label}",
                category="mixed_interference",
                passed=dup_ok,
                duration_ms=dup_ms,
                detail=(
                    f"cold_ttft={cold_str} warm_ttft={warm_str} speedup={ttft_speedup}x "
                    f"prefix_hit_tok_delta={int(prefix_hit_tokens_delta)} "
                    f"session_prefix_hits_delta={int(session_prefix_hits_delta)} "
                    f"session_prefix_tok_delta={int(session_prefix_tokens_matched_delta)}"
                ),
                metrics={
                    "target_tokens": long_tokens,
                    "checkpoint_tag": dup_tag,
                    "cold_ok": dup1.ok,
                    "warm_ok": dup2.ok,
                    "cold_prompt_tokens": dup1.prompt_tokens,
                    "warm_prompt_tokens": dup2.prompt_tokens,
                    "cold_ttft_ms": round(cold_ttft, 2) if cold_ttft is not None else None,
                    "warm_ttft_ms": round(warm_ttft, 2) if warm_ttft is not None else None,
                    "ttft_speedup": ttft_speedup,
                    "prefix_hit_tokens_delta": prefix_hit_tokens_delta,
                    "session_prefix_hits_delta": session_prefix_hits_delta,
                    "session_prefix_tokens_matched_delta": session_prefix_tokens_matched_delta,
                    "cache_hit_observed": (
                        prefix_hit_tokens_delta > 0
                        or session_prefix_hits_delta > 0
                        or session_prefix_tokens_matched_delta > 0
                    ),
                },
            )
        )

    def _run_concurrent_batch(self, batch_size: int) -> None:
        prompts = list(CANONICAL_PROMPTS.values())
        t0 = time.perf_counter()

        def worker(idx: int) -> InferenceResult:
            p = prompts[idx % len(prompts)]
            return self.client.infer(
                "/v1/chat/completions",
                {
                    "model": self.model,
                    "messages": [
                        {"role": "user", "content": f"[batch={batch_size} req={idx}] Continue: {p}"}
                    ],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": (idx % 2 == 0),
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )

        outcomes: list[InferenceResult] = []
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            futs = [pool.submit(worker, i) for i in range(batch_size)]
            for fut in as_completed(futs):
                outcomes.append(fut.result())

        wall_ms = (time.perf_counter() - t0) * 1000.0
        ok_count = sum(
            1
            for r in outcomes
            if r.ok and (r.text.strip() or r.reasoning_text.strip()) and "\ufffd" not in r.text
        )
        total_toks = sum(r.completion_tokens for r in outcomes if r.ok)
        agg_tps = (total_toks / (wall_ms / 1000.0)) if wall_ms > 0 else 0.0
        e2e_stats = summarize_latencies([r.e2e_ms for r in outcomes if r.ok])
        passed = ok_count == batch_size
        self.record(
            CheckResult(
                name=f"concurrent_B{batch_size}",
                category="functional",
                passed=passed,
                duration_ms=wall_ms,
                detail=(
                    f"ok={ok_count}/{batch_size} tok={total_toks} agg={agg_tps:.1f} tok/s "
                    f"p50={e2e_stats['p50']}ms p99={e2e_stats['p99']}ms"
                ),
                metrics={
                    "batch_size": batch_size,
                    "ok_count": ok_count,
                    "total_completion_tokens": total_toks,
                    "aggregate_tok_s": round(agg_tps, 2),
                    "e2e_ms": e2e_stats,
                },
            )
        )

    # ------------------------------------------------------------------
    # Fault-injection tests
    # ------------------------------------------------------------------
    def run_chaos_suite(self) -> None:
        print("\n=== Chaos Suite ===", flush=True)
        self._chaos_malformed_json_400()
        self._chaos_invalid_utf8_400()
        self._chaos_invalid_sampling_422()
        self._chaos_oversized_body_413()
        self._chaos_stop_sequences()
        self._chaos_mid_stream_sse_abort()
        self._chaos_slowloris_408()
        self._chaos_burst_backpressure_503()

    def _chaos_malformed_json_400(self) -> None:
        t0 = time.perf_counter()
        status, _, body = self.client.request(
            "POST",
            "/v1/chat/completions",
            body=b'{"model": "x", "messages": [{"role": "user", "content": "unterminated',
            headers={"Content-Type": "application/json"},
            timeout=10.0,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        has_json_err = False
        try:
            obj = json.loads(body.decode("utf-8", errors="replace"))
            has_json_err = isinstance(obj, dict) and "error" in obj
        except json.JSONDecodeError:
            pass
        ok = status == 400 and has_json_err
        self.record(
            CheckResult(
                name="malformed_json_400",
                category="chaos",
                passed=ok,
                duration_ms=elapsed,
                detail=f"status={status} json_error={has_json_err}",
            )
        )

    def _chaos_invalid_utf8_400(self) -> None:
        t0 = time.perf_counter()
        raw_body = b'{"model":"x","messages":[{"role":"user","content":"\xff\xfe\xfd\xc0\xaf"}]}'
        status, _, body = self.client.request(
            "POST",
            "/v1/chat/completions",
            body=raw_body,
            headers={"Content-Type": "application/json"},
            timeout=10.0,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        has_json_err = False
        try:
            obj = json.loads(body.decode("utf-8", errors="replace"))
            has_json_err = isinstance(obj, dict) and "error" in obj
        except json.JSONDecodeError:
            pass
        ok = status == 400 and has_json_err
        self.record(
            CheckResult(
                name="invalid_utf8_400",
                category="chaos",
                passed=ok,
                duration_ms=elapsed,
                detail=f"status={status} json_error={has_json_err}",
            )
        )

    def _chaos_invalid_sampling_422(self) -> None:
        t0 = time.perf_counter()
        cases = [
            (
                "neg_temperature",
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": -0.5,
                },
            ),
            (
                "zero_top_p",
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "top_p": 0.0,
                },
            ),
            (
                "over_top_p",
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "top_p": 1.5,
                },
            ),
            (
                "zero_max_tokens",
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 0,
                },
            ),
            (
                "empty_messages",
                {
                    "model": self.model,
                    "messages": [],
                },
            ),
        ]
        statuses: dict[str, int] = {}
        all_ok = True
        for label, payload in cases:
            st, _, body = self.client.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                timeout=10.0,
            )
            statuses[label] = st
            try:
                obj = json.loads(body.decode("utf-8", errors="replace"))
                has_err = isinstance(obj, dict) and "error" in obj
            except json.JSONDecodeError:
                has_err = False
            if st != 422 or not has_err:
                all_ok = False
        elapsed = (time.perf_counter() - t0) * 1000.0
        self.record(
            CheckResult(
                name="invalid_sampling_params_422",
                category="chaos",
                passed=all_ok,
                duration_ms=elapsed,
                detail=f"statuses={statuses}",
                metrics={"statuses": statuses},
            )
        )

    def _chaos_oversized_body_413(self) -> None:
        t0 = time.perf_counter()
        oversized_len = self.args.oversized_bytes
        header = (
            f"POST {self.client._full_path('/v1/chat/completions')} HTTP/1.1\r\n"
            f"Host: {self.client.host}:{self.client.port}\r\n"
            f"{self.client.auth_header_line()}"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {oversized_len}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        status = 0
        raw_resp = b""
        sock = self.client.raw_socket(timeout=10.0)
        try:
            sock.sendall(header)
            # Poll briefly: hardened server rejects on Content-Length header immediately (413)
            # without forcing the client to transmit 16+ MiB. If server still reads body, stream
            # chunks until response arrives or peer closes.
            rlist, _, _ = select.select([sock], [], [], 0.25)
            if not rlist:
                chunk = b"a" * 65536
                sent = 0
                while sent < min(oversized_len, 2 * 1024 * 1024):
                    try:
                        n = sock.send(chunk)
                        if n <= 0:
                            break
                        sent += n
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    rlist, _, _ = select.select([sock], [], [], 0.01)
                    if rlist:
                        break
            raw_resp = recv_raw_http(sock, timeout=10.0)
            status, _, _ = parse_raw_http_response(raw_resp)
        finally:
            sock.close()
        elapsed = (time.perf_counter() - t0) * 1000.0
        ok = status == 413
        self.record(
            CheckResult(
                name="oversized_body_413",
                category="chaos",
                passed=ok,
                duration_ms=elapsed,
                detail=f"declared_bytes={oversized_len} status={status}",
            )
        )

    def _chaos_slowloris_408(self) -> None:
        t0 = time.perf_counter()
        partial_req = (
            f"POST {self.client._full_path('/v1/chat/completions')} HTTP/1.1\r\n"
            f"Host: {self.client.host}:{self.client.port}\r\n"
            f"{self.client.auth_header_line()}"
            f"Content-Type: application/json\r\n"
            f"Content-Length: 256\r\n"
            f"Connection: close\r\n\r\n"
            f'{{"model":"{self.model}","messages":['
        ).encode()

        health_during = 0

        def probe_health() -> None:
            nonlocal health_during
            time.sleep(0.25)
            try:
                st, _, _ = self.client.request("GET", "/health", timeout=5.0)
                health_during = st
            except Exception:
                health_during = 0

        probe_thread = threading.Thread(target=probe_health, daemon=True)
        probe_thread.start()

        status = 0
        sock = self.client.raw_socket(timeout=self.args.slowloris_wait + 2.0)
        try:
            sock.sendall(partial_req)
            raw_resp = recv_raw_http(sock, timeout=self.args.slowloris_wait)
            status, _, _ = parse_raw_http_response(raw_resp)
        finally:
            sock.close()
        probe_thread.join(timeout=5.0)
        elapsed = (time.perf_counter() - t0) * 1000.0
        ok = status == 408 and health_during == 200
        self.record(
            CheckResult(
                name="slowloris_timeout_408",
                category="chaos",
                passed=ok,
                duration_ms=elapsed,
                detail=f"status={status} health_during_slowloris={health_during}",
            )
        )

    def _chaos_burst_backpressure_503(self) -> None:
        t0 = time.perf_counter()
        _, m_now, _ = self.client.scrape_metrics(timeout=10.0)
        conn_max = int(m_now.get("q4engine_connections_max", 0))
        if conn_max <= 0:
            conn_max = self.args.burst_connections
        hold_count = min(conn_max, self.args.max_burst_sockets)
        overflow_count = 16

        held_sockets: list[socket.socket] = []
        partial_hdr = (
            f"GET {self.client._full_path('/health')} HTTP/1.1\r\n"
            f"Host: {self.client.host}:{self.client.port}\r\n"
        ).encode("ascii")

        statuses: list[int] = []
        retry_after_seen = False
        try:
            for _ in range(hold_count):
                try:
                    s = self.client.raw_socket(timeout=3.0)
                    s.sendall(partial_hdr)
                    held_sockets.append(s)
                except OSError:
                    break
            # Allow accept_loop to register held sockets
            time.sleep(0.15)

            def burst_probe() -> tuple[int, str]:
                try:
                    st, hdrs, _ = self.client.request("GET", "/health", timeout=5.0)
                    return st, hdrs.get("retry-after", "")
                except Exception:
                    return 0, ""

            with ThreadPoolExecutor(max_workers=overflow_count) as pool:
                futs = [pool.submit(burst_probe) for _ in range(overflow_count)]
                for fut in as_completed(futs):
                    st, ra = fut.result()
                    statuses.append(st)
                    if st == 503 and ra:
                        retry_after_seen = True
        finally:
            for s in held_sockets:
                try:
                    s.close()
                except OSError:
                    pass

        # Verify clean recovery after releasing held connections
        time.sleep(0.25)
        rec_status = 0
        for _ in range(10):
            try:
                rec_status, _, _ = self.client.request("GET", "/ready", timeout=5.0)
                if rec_status == 200:
                    break
            except Exception:
                pass
            time.sleep(0.1)

        elapsed = (time.perf_counter() - t0) * 1000.0
        count_503 = sum(1 for s in statuses if s == 503)
        ok = count_503 > 0 and rec_status == 200
        self.record(
            CheckResult(
                name="concurrent_burst_backpressure_503",
                category="chaos",
                passed=ok,
                duration_ms=elapsed,
                detail=(
                    f"held={len(held_sockets)}/{conn_max} 503_count={count_503}/{len(statuses)} "
                    f"retry_after={retry_after_seen} recovered_ready={rec_status}"
                ),
                metrics={
                    "connections_max": conn_max,
                    "held_sockets": len(held_sockets),
                    "count_503": count_503,
                    "retry_after_seen": retry_after_seen,
                    "recovered_ready_status": rec_status,
                },
            )
        )

    def _chaos_mid_stream_sse_abort(self) -> None:
        t0 = time.perf_counter()
        _, pre_m, _ = self.client.scrape_metrics(timeout=10.0)
        pre_st = metric_first(
            pre_m, "q4engine_resident_states_used", "q4engine_session_used_state_slots"
        )
        pre_cancel = pre_m.get("q4engine_requests_cancelled_total", 0.0)

        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Write a very detailed 400-word essay explaining continuous batching, "
                            "paged KV caches, and speculative decoding step by step."
                        ),
                    }
                ],
                "max_tokens": 384,
                "temperature": 0.0,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")

        req_bytes = (
            f"POST {self.client._full_path('/v1/chat/completions')} HTTP/1.1\r\n"
            f"Host: {self.client.host}:{self.client.port}\r\n"
            f"{self.client.auth_header_line()}"
            f"Content-Type: application/json\r\n"
            f"Accept: text/event-stream\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + payload

        chunks_seen = 0
        got_200 = False
        sock = self.client.raw_socket(timeout=15.0)
        try:
            sock.sendall(req_bytes)
            buf = b""
            header_done = False
            while chunks_seen < 2:
                data = sock.recv(4096)
                if not data:
                    break
                buf += data
                if not header_done and b"\r\n\r\n" in buf:
                    st, _, rest = parse_raw_http_response(buf)
                    got_200 = st == 200
                    header_done = True
                    buf = rest
                if header_done:
                    chunks_seen += buf.count(b"data:")
                    if chunks_seen >= 2:
                        break
                    # Keep tail in case "data:" is split across recv boundary
                    buf = buf[-8:]
        finally:
            t_abort = time.perf_counter()
            sock.close()

        # Poll /metrics until backend drains active work cleanly
        drain_deadline = time.monotonic() + self.args.abort_cancel_timeout
        drained = False
        post_m: dict[str, float] = {}
        while time.monotonic() < drain_deadline:
            _, post_m, _ = self.client.scrape_metrics(timeout=5.0)
            sched_active = post_m.get("q4engine_scheduler_active_requests", 0.0)
            req_active = post_m.get("q4engine_requests_active", 0.0)
            if sched_active <= 0 and req_active <= self.baseline_requests_active:
                drained = True
                break
            time.sleep(0.05)
        cancel_drain_ms = (time.perf_counter() - t_abort) * 1000.0

        # Verify follow-up request succeeds immediately (zero hang!)
        followup = self.client.infer(
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": "Say ok."}],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=15.0,
        )

        post_st = metric_first(
            post_m, "q4engine_resident_states_used", "q4engine_session_used_state_slots"
        )
        post_cancel = post_m.get("q4engine_requests_cancelled_total", 0.0)

        pre_active_kv, pre_idle_kv = active_kv_pages(pre_m)
        post_active_kv, post_idle_kv = active_kv_pages(post_m)
        abort_kv_delta = kv_active_delta(pre_m, post_m)
        abort_st_delta = (post_st - pre_st) if (post_st is not None and pre_st is not None) else 0.0

        self.abort_leak_report = {
            "chunks_seen_before_abort": chunks_seen,
            "cancel_drain_ms": round(cancel_drain_ms, 2),
            "drained": drained,
            "followup_ok": followup.ok,
            "cancelled_counter_delta": post_cancel - pre_cancel,
            "kv_pages_delta": abort_kv_delta,
            "kv_active_before": pre_active_kv,
            "kv_active_after": post_active_kv,
            "kv_reclaimable_idle_before": pre_idle_kv,
            "kv_reclaimable_idle_after": post_idle_kv,
            "resident_states_delta": abort_st_delta,
        }

        elapsed = (time.perf_counter() - t0) * 1000.0
        ok = (
            got_200
            and chunks_seen >= 1
            and drained
            and followup.ok
            and abort_kv_delta <= 0
            and abort_st_delta <= 0
        )
        self.record(
            CheckResult(
                name="mid_stream_sse_client_abort",
                category="chaos",
                passed=ok,
                duration_ms=elapsed,
                detail=(
                    f"chunks={chunks_seen} drain={cancel_drain_ms:.1f}ms drained={drained} "
                    f"followup_ok={followup.ok} cancel_delta={int(post_cancel - pre_cancel)} "
                    f"kv_delta={abort_kv_delta} state_delta={abort_st_delta}"
                ),
                metrics=self.abort_leak_report,
            )
        )

    def _chaos_stop_sequences(self) -> None:
        t0 = time.perf_counter()
        # Case A: multi-token stop sequence in sync completion
        stop_multi = "25, 26"
        r_sync = self.client.infer(
            "/v1/completions",
            {
                "model": self.model,
                "prompt": CANONICAL_PROMPTS["count_1_100"],
                "max_tokens": 64,
                "temperature": 0.0,
                "stop": [stop_multi, "99, 100"],
                "stream": False,
            },
        )
        # Case B: split-boundary / multi-char stop sequence in SSE streaming mode
        stop_split = ", 23,"
        r_stream = self.client.infer(
            "/v1/completions",
            {
                "model": self.model,
                "prompt": CANONICAL_PROMPTS["count_1_100"],
                "max_tokens": 64,
                "temperature": 0.0,
                "stop": [stop_split, "24, 25"],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        sync_clean = r_sync.ok and (stop_multi not in r_sync.text) and ("99, 100" not in r_sync.text)
        stream_clean = (
            r_stream.ok
            and r_stream.saw_done
            and (stop_split not in r_stream.text)
            and ("24, 25" not in r_stream.text)
        )
        ok = sync_clean and stream_clean
        self.record(
            CheckResult(
                name="stop_sequences_multi_and_split",
                category="chaos",
                passed=ok,
                duration_ms=elapsed,
                detail=(
                    f"sync_ok={sync_clean}(finish={r_sync.finish_reason}, text={r_sync.text[:35]!r}) "
                    f"stream_ok={stream_clean}(finish={r_stream.finish_reason}, text={r_stream.text[:35]!r})"
                ),
            )
        )

    # ------------------------------------------------------------------
    # 混合压力测试与零资源泄漏检查
    # ------------------------------------------------------------------
    def run_soak_suite(self) -> dict[str, Any]:
        n_reqs = self.args.soak_requests
        conc = max(1, min(self.args.soak_concurrency, n_reqs))
        print(f"\n=== Mixed Soak Suite ({n_reqs} requests, concurrency={conc}) ===", flush=True)

        _, soak_pre_metrics, _ = self.client.scrape_metrics(timeout=10.0)
        soak_t0 = time.perf_counter()

        def build_soak_request(i: int) -> tuple[str, dict[str, Any]]:
            kind = i % 6
            if kind == 0:
                return "/v1/completions", {
                    "model": self.model,
                    "prompt": CANONICAL_PROMPTS["count_1_100"],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            if kind == 1:
                return "/v1/chat/completions", {
                    "model": self.model,
                    "messages": [
                        {"role": "user", "content": f"Explain paged KV cache in 2 sentences. [id={i}]"}
                    ],
                    "max_tokens": 48,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            if kind == 2:
                return "/v1/chat/completions", {
                    "model": self.model,
                    "messages": [
                        {"role": "user", "content": "Get weather for Osaka in celsius."}
                    ],
                    "tools": WEATHER_TOOLS,
                    "tool_choice": "auto",
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "stream": (i % 4 == 2),
                    "chat_template_kwargs": {"enable_thinking": True},
                }
            if kind == 3:
                return "/v1/completions", {
                    "model": self.model,
                    "prompt": CANONICAL_PROMPTS["zh_prose"],
                    "max_tokens": 36,
                    "temperature": 0.0,
                    "stop": ["。", "\n\n"],
                    "stream": False,
                }
            if kind == 4:
                return "/v1/completions", {
                    "model": self.model,
                    "prompt": CANONICAL_PROMPTS["python_code"],
                    "max_tokens": 48,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            return "/v1/chat/completions", {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "Reply with valid JSON only."},
                    {"role": "user", "content": f'Return {{"req": {i}, "status": "ok"}}.'},
                ],
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }

        def run_one(i: int) -> InferenceResult:
            path, payload = build_soak_request(i)
            return self.client.infer(path, payload)

        outcomes: list[InferenceResult] = []
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(run_one, i) for i in range(n_reqs)]
            for fut in as_completed(futs):
                outcomes.append(fut.result())

        soak_wall_s = max(time.perf_counter() - soak_t0, 1e-6)
        ok_list = [r for r in outcomes if r.ok]
        err_list = [r for r in outcomes if not r.ok]
        error_rate = len(err_list) / float(max(1, n_reqs))

        stream_ttft = [r.ttft_ms for r in ok_list if r.stream and r.ttft_ms is not None]
        all_ttft = [r.ttft_ms for r in ok_list if r.ttft_ms is not None]
        tpot_vals = [r.tpot_ms for r in ok_list if r.tpot_ms is not None and r.tpot_ms >= 0]
        e2e_vals = [r.e2e_ms for r in ok_list]

        total_prompt_tokens = sum(r.prompt_tokens for r in ok_list)
        total_completion_tokens = sum(r.completion_tokens for r in ok_list)
        tok_per_s = total_completion_tokens / soak_wall_s

        ttft_summary = summarize_latencies(stream_ttft if stream_ttft else all_ttft)
        tpot_summary = summarize_latencies(tpot_vals)
        e2e_summary = summarize_latencies(e2e_vals)

        soak_passed = error_rate <= self.args.max_error_rate and len(ok_list) > 0
        self.record(
            CheckResult(
                name=f"mixed_soak_{n_reqs}",
                category="soak",
                passed=soak_passed,
                duration_ms=soak_wall_s * 1000.0,
                detail=(
                    f"ok={len(ok_list)}/{n_reqs} err_rate={error_rate * 100:.2f}% "
                    f"tok/s={tok_per_s:.1f} "
                    f"TTFT(p50/p95/p99)={ttft_summary['p50']}/{ttft_summary['p95']}/{ttft_summary['p99']}ms "
                    f"TPOT(p50/p95/p99)={tpot_summary['p50']}/{tpot_summary['p95']}/{tpot_summary['p99']}ms"
                ),
                metrics={
                    "requests": n_reqs,
                    "concurrency": conc,
                    "succeeded": len(ok_list),
                    "failed": len(err_list),
                    "error_rate": round(error_rate, 6),
                    "wall_seconds": round(soak_wall_s, 3),
                    "total_prompt_tokens": total_prompt_tokens,
                    "total_completion_tokens": total_completion_tokens,
                    "throughput_tok_s": round(tok_per_s, 2),
                    "ttft_ms": ttft_summary,
                    "tpot_ms": tpot_summary,
                    "e2e_ms": e2e_summary,
                    "sample_errors": [r.error for r in err_list[:5]],
                },
            )
        )

        # 压测后等待回收并检查是否存在资源泄漏
        leak_report = self._assert_leak_clean(soak_pre_metrics)
        return {
            "soak_metrics": self.results[-2].metrics,
            "leak_check": leak_report,
        }

    def _assert_leak_clean(self, soak_pre_metrics: dict[str, float]) -> dict[str, Any]:
        t0 = time.perf_counter()
        # 1. Wait for active requests to drain cleanly
        deadline = time.monotonic() + self.args.settle_timeout
        post_m: dict[str, float] = {}
        while True:
            _, post_m, _ = self.client.scrape_metrics(timeout=10.0)
            sched_active = post_m.get("q4engine_scheduler_active_requests", 0.0)
            sched_waiting = post_m.get("q4engine_scheduler_waiting_requests", 0.0)
            req_queued = post_m.get("q4engine_requests_queued", 0.0)
            req_active = post_m.get("q4engine_requests_active", 0.0)
            if (
                sched_active <= 0
                and sched_waiting <= 0
                and req_queued <= 0
                and req_active <= self.baseline_requests_active
            ):
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)

        # 2. 连续发两次相同探针请求，验证不存在单请求 KV/状态泄漏
        #    even when the backend retains LRU-evictable idle resident tails!
        canary_payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "LEAK_CLEAN canary check: reply OK."}],
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        c1 = self.client.infer("/v1/chat/completions", canary_payload, timeout=15.0)
        _, m_after_c1, _ = self.client.scrape_metrics(timeout=10.0)
        c2 = self.client.infer("/v1/chat/completions", canary_payload, timeout=15.0)
        _, m_after_c2, _ = self.client.scrape_metrics(timeout=10.0)
        self.post_metrics = m_after_c2

        pre_kv = metric_first(soak_pre_metrics, "q4engine_kv_pages_used", "q4engine_session_used_pages")
        post_kv = metric_first(m_after_c2, "q4engine_kv_pages_used", "q4engine_session_used_pages")
        kv_total = metric_first(m_after_c2, "q4engine_kv_pages_total")
        pre_active_kv, pre_idle_kv = active_kv_pages(soak_pre_metrics)
        post_active_kv, post_idle_kv = active_kv_pages(m_after_c2)

        pre_st = metric_first(
            soak_pre_metrics, "q4engine_resident_states_used", "q4engine_session_used_state_slots"
        )
        post_st = metric_first(
            m_after_c2, "q4engine_resident_states_used", "q4engine_session_used_state_slots"
        )
        c1_st = metric_first(
            m_after_c1, "q4engine_resident_states_used", "q4engine_session_used_state_slots"
        )
        st_total = metric_first(m_after_c2, "q4engine_resident_states_total")

        sched_active = m_after_c2.get("q4engine_scheduler_active_requests", 0.0)
        sched_waiting = m_after_c2.get("q4engine_scheduler_waiting_requests", 0.0)
        req_queued = m_after_c2.get("q4engine_requests_queued", 0.0)
        req_active = m_after_c2.get("q4engine_requests_active", 0.0)
        conn_active = m_after_c2.get("q4engine_connections_active", 0.0)

        stuck_active = int(
            max(
                0.0,
                sched_active,
                sched_waiting,
                req_queued,
                req_active - self.baseline_requests_active,
                conn_active - self.baseline_connections_active,
            )
        )

        canary_kv_delta = kv_active_delta(m_after_c1, m_after_c2)
        canary_st_delta = (post_st - c1_st) if (post_st is not None and c1_st is not None) else 0.0
        abort_kv_delta = float(self.abort_leak_report.get("kv_pages_delta", 0.0))
        abort_st_delta = float(self.abort_leak_report.get("resident_states_delta", 0.0))

        reasons: list[str] = []
        if stuck_active > 0:
            reasons.append(
                f"stuck_active={stuck_active} (sched_active={sched_active}, "
                f"sched_waiting={sched_waiting}, queued={req_queued}, "
                f"req_active={req_active}, conn_active={conn_active})"
            )
        if not (c1.ok and c2.ok):
            reasons.append(f"post-soak canary failed (c1={c1.ok}, c2={c2.ok})")
        if post_kv is not None and kv_total is not None and kv_total > 0 and post_kv > kv_total:
            reasons.append(f"kv_pages_used ({post_kv}) > kv_pages_total ({kv_total})")
        if post_st is not None and st_total is not None and st_total > 0 and post_st > st_total:
            reasons.append(f"resident_states_used ({post_st}) > resident_states_total ({st_total})")
        if canary_kv_delta > 0:
            reasons.append(f"repeated canary leaked kv_pages (+{canary_kv_delta})")
        if canary_st_delta > 0:
            reasons.append(f"repeated canary leaked resident_states (+{canary_st_delta})")
        if abort_kv_delta > 0:
            reasons.append(f"aborted SSE leaked kv_pages (+{abort_kv_delta})")
        if abort_st_delta > 0:
            reasons.append(f"aborted SSE leaked resident_states (+{abort_st_delta})")
        if self.args.strict_zero_delta:
            if post_kv is not None and pre_kv is not None and post_kv > pre_kv:
                reasons.append(f"strict_zero_delta: kv_pages {pre_kv} -> {post_kv}")
            if post_st is not None and pre_st is not None and post_st > pre_st:
                reasons.append(f"strict_zero_delta: resident_states {pre_st} -> {post_st}")

        leak_clean = len(reasons) == 0
        verdict = "LEAK_CLEAN" if leak_clean else "LEAK_DETECTED"
        report = {
            "verdict": verdict,
            "leak_clean": leak_clean,
            "stuck_active_requests": stuck_active,
            "kv_pages_before": pre_kv,
            "kv_pages_after": post_kv,
            "kv_pages_total": kv_total,
            "active_kv_before": pre_active_kv,
            "active_kv_after": post_active_kv,
            "kv_reclaimable_idle_before": pre_idle_kv,
            "kv_reclaimable_idle_after": post_idle_kv,
            "resident_states_before": pre_st,
            "resident_states_after": post_st,
            "resident_states_total": st_total,
            "canary_repeat_kv_delta": canary_kv_delta,
            "canary_repeat_state_delta": canary_st_delta,
            "abort_kv_delta": abort_kv_delta,
            "abort_state_delta": abort_st_delta,
            "reasons": reasons,
        }
        elapsed = (time.perf_counter() - t0) * 1000.0
        self.record(
            CheckResult(
                name="LEAK_CLEAN",
                category="soak",
                passed=leak_clean,
                duration_ms=elapsed,
                detail=(
                    f"{verdict}: kv={pre_kv}->{post_kv}/{kv_total} "
                    f"(active_kv={pre_active_kv}->{post_active_kv}, "
                    f"reclaimable_idle={pre_idle_kv}->{post_idle_kv}) "
                    f"states={pre_st}->{post_st}/{st_total} "
                    f"canary_delta=({canary_kv_delta},{canary_st_delta}) stuck_active={stuck_active}"
                    if leak_clean
                    else f"{verdict}: " + "; ".join(reasons)
                ),
                metrics=report,
            )
        )
        return report

    def run(self) -> tuple[int, dict[str, Any]]:
        t_start = time.perf_counter()
        self.discover_model()
        print(f"Target: {self.args.url}  Model: {self.model}", flush=True)

        print("\n=== Pre-Flight Observability ===", flush=True)
        self.pre_metrics = self.check_health_ready_metrics("pre")
        self.baseline_requests_active = max(
            1.0, float(self.pre_metrics.get("q4engine_requests_active", 1.0))
        )
        self.baseline_connections_active = max(
            1.0, float(self.pre_metrics.get("q4engine_connections_active", 1.0))
        )

        self.run_functional_suite()

        if self.args.long_context:
            self.run_long_context_suite()

        if self.args.check_mixed_interference:
            self.run_mixed_interference_suite()

        if not self.args.skip_chaos and not self.args.only_functional:
            self.run_chaos_suite()

        soak_summary: dict[str, Any] = {}
        if not self.args.skip_soak and not self.args.only_functional and self.args.soak_requests > 0:
            soak_summary = self.run_soak_suite()

        if self.args.validate_log_jsonl:
            print("\n=== Structured JSONL Log Validation ===", flush=True)
            self.record(
                validate_log_jsonl(self.args.validate_log_jsonl, api_key=self.args.api_key)
            )

        print("\n=== Post-Flight Observability ===", flush=True)
        self.post_metrics = self.check_health_ready_metrics("post")

        total_ms = (time.perf_counter() - t_start) * 1000.0
        passed = sum(1 for r in self.results if r.passed)
        failed = sum(1 for r in self.results if not r.passed)
        overall_pass = failed == 0

        report = {
            "url": self.args.url,
            "model": self.model,
            "overall_pass": overall_pass,
            "passed": passed,
            "failed": failed,
            "total": len(self.results),
            "duration_ms": round(total_ms, 2),
            "pre_metrics": self.pre_metrics,
            "post_metrics": self.post_metrics,
            "soak": soak_summary,
            "checks": [asdict(r) for r in self.results],
        }

        print("\n=== Summary ===", flush=True)
        verdict_str = "PASS" if overall_pass else "FAIL"
        leak_str = soak_summary.get("leak_check", {}).get("verdict", "SKIPPED")
        print(
            f"Overall: {verdict_str} ({passed}/{len(self.results)} checks passed, "
            f"{failed} failed, leak={leak_str}, wall={total_ms / 1000.0:.2f}s)",
            flush=True,
        )
        if self.args.json_out:
            out_dir = os.path.dirname(os.path.abspath(self.args.json_out))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(self.args.json_out, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
                f.write("\n")
            print(f"Wrote JSON report: {self.args.json_out}", flush=True)

        return (0 if overall_pass else 1), report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Q4Engine live HTTP functional, chaos, and soak test harness (stdlib-only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--url", default="http://127.0.0.1:30099", help="Target q4_serve base URL")
    p.add_argument("--model", default="", help="Model ID (auto-discovered via /v1/models if omitted)")
    add_api_key_options(
        p,
        "--api-key",
        "Optional Bearer API key (attaches Authorization header and runs HTTP 401 auth check)",
    )
    p.add_argument(
        "--check-openai-ext",
        action="store_true",
        help="Run all optional OpenAI extension checks (stream_options.include_usage, X-Request-Id, GET /v1/models/{id})",
    )
    p.add_argument(
        "--check-stream-usage",
        action="store_true",
        help="Run optional SSE stream_options.include_usage (true/false) check",
    )
    p.add_argument(
        "--check-request-id",
        action="store_true",
        help="Run optional X-Request-Id header echo and auto-generation check",
    )
    p.add_argument(
        "--check-model-by-id",
        action="store_true",
        help="Run optional GET /v1/models/{id} (200 + 404) check",
    )
    p.add_argument(
        "--long-context",
        action="store_true",
        help="Run optional 8K/32K live long-context prompt stability test (skipped cleanly unless passed)",
    )
    p.add_argument(
        "--long-context-lengths",
        type=parse_int_list,
        default=[8192, 32768],
        help="Comma-separated target prompt token lengths for --long-context",
    )
    p.add_argument(
        "--long-context-max-tokens",
        type=int,
        default=32,
        help="max_tokens for each --long-context request",
    )
    p.add_argument(
        "--check-mixed-interference",
        action="store_true",
        help="Run optional mixed interference workload (concurrent large prompt + interactive cached follow-ups + duplicate large-prefix pair)",
    )
    p.add_argument(
        "--mixed-long-tokens",
        type=int,
        default=8192,
        help="Target prompt token length for large prompts in --check-mixed-interference",
    )
    p.add_argument(
        "--validate-log-jsonl",
        default="",
        help="Optional path to a q4_serve --log-format json log file to validate (valid JSONL, ts/level/event fields, zero --api-key leakage)",
    )
    p.add_argument("--timeout", type=float, default=60.0, help="Per-request HTTP timeout in seconds")
    p.add_argument("--func-max-tokens", type=int, default=48, help="max_tokens for canonical functional prompts")
    p.add_argument(
        "--concurrency-levels",
        type=parse_int_list,
        default=[4, 8, 16],
        help="Comma-separated concurrent batch sizes to test",
    )
    p.add_argument("--soak-requests", type=int, default=50, help="Number of mixed stability-test requests")
    p.add_argument("--soak-concurrency", type=int, default=4, help="Worker concurrency during stability test")
    p.add_argument(
        "--max-error-rate",
        type=float,
        default=0.0,
        help="Maximum allowed stability-test error fraction (0.0 = zero errors)",
    )
    p.add_argument(
        "--oversized-bytes",
        type=int,
        default=16 * 1024 * 1024 + 1024,
        help="Declared Content-Length for 413 oversized-body fault-injection test",
    )
    p.add_argument(
        "--slowloris-wait",
        type=float,
        default=35.0,
        help="Seconds to wait for server HTTP 408 timeout on slow-read connection",
    )
    p.add_argument(
        "--burst-connections",
        type=int,
        default=128,
        help="Fallback connection count for 503 queue-full rejection test if metric absent",
    )
    p.add_argument(
        "--max-burst-sockets",
        type=int,
        default=256,
        help="Safety cap on simultaneous sockets opened by 503 queue-full rejection test",
    )
    p.add_argument(
        "--abort-cancel-timeout",
        type=float,
        default=5.0,
        help="Max seconds for backend to cancel and drain after mid-stream SSE client abort",
    )
    p.add_argument(
        "--settle-timeout",
        type=float,
        default=5.0,
        help="Max seconds to wait for active requests to settle after the stability test",
    )
    p.add_argument(
        "--strict-zero-delta",
        action="store_true",
        help="Require post-test kv_pages_used <= pre and resident_states_used <= pre (for uncached servers)",
    )
    p.add_argument("--skip-chaos", action="store_true", help="Skip fault-injection tests")
    p.add_argument("--skip-soak", action="store_true", help="Skip long-running stability test")
    p.add_argument(
        "--only-functional",
        action="store_true",
        help="Run only observability + functional suite (skips fault-injection and stability tests)",
    )
    p.add_argument("--json-out", default="", help="Optional path to write full JSON report")
    p.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.mixed_long_tokens <= 0:
        print("ERROR: --mixed-long-tokens must be a positive integer.", file=sys.stderr)
        return 2

    harness = ProdSoakHarness(args)
    rc, _ = harness.run()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
