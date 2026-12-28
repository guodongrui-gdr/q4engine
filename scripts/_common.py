"""Shared stdlib-only helpers for Q4Engine benchmark and long-running stability test scripts."""

from __future__ import annotations

import argparse
import http.client
import json
import math
import statistics
from typing import Any
from urllib.parse import urlparse

# Canonical prompts shared with q4_bench.
CANONICAL_PROMPTS: dict[str, str] = {
    "count_1_100": "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, ",
    "python_code": (
        "def merge_sort(arr: list[int]) -> list[int]:\n"
        '    """Sort a list of integers in ascending order."""\n'
    ),
    "en_prose": (
        "Modern GPU inference engines achieve high throughput by batching requests, "
        "reusing KV caches across shared prefixes, and using speculative decoding to "
    ),
    "zh_prose": (
        "现代大模型推理引擎通过连续批处理、前缀缓存复用以及多令牌预测（MTP）"
        "技术来降低延迟并提高吞吐量。在实际部署中，"
    ),
}


def url_port(raw_url: str) -> int:
    """Return the effective TCP port for an HTTP/HTTPS URL."""
    parsed = urlparse(raw_url)
    if parsed.port is not None:
        return parsed.port
    return 443 if parsed.scheme == "https" else 80


def percentile(values: list[float], p: float) -> float | None:
    """Compute linear-interpolated percentile `p` in [0, 100]."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize_latencies(
    values: list[float],
    *,
    digits: int = 3,
    include_bounds: bool = True,
) -> dict[str, float | None]:
    """Summarize latency samples into percentile and mean statistics."""
    if not values:
        if include_bounds:
            return {
                "count": 0,
                "min": None,
                "p50": None,
                "p95": None,
                "p99": None,
                "max": None,
                "mean": None,
            }
        return {"p50": None, "p95": None, "p99": None, "mean": None}

    summary: dict[str, float | None] = {
        "p50": round(percentile(values, 50.0) or 0.0, digits),
        "p95": round(percentile(values, 95.0) or 0.0, digits),
        "p99": round(percentile(values, 99.0) or 0.0, digits),
        "mean": round(statistics.fmean(values), digits),
    }
    if include_bounds:
        return {
            "count": len(values),
            "min": round(min(values), digits),
            **summary,
            "max": round(max(values), digits),
        }
    return summary


def parse_int_list(raw: str) -> list[int]:
    """Parse a comma-separated list of positive integers."""
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return vals


def open_http_connection(
    scheme: str,
    host: str,
    port: int,
    timeout: float,
) -> http.client.HTTPConnection:
    """Create a stdlib HTTP or HTTPS connection."""
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


def full_url_path(base_path: str, path: str) -> str:
    """Join a normalized base path prefix and endpoint path."""
    norm = path if path.startswith("/") else "/" + path
    return f"{base_path}{norm}"


def parse_sse_data_line(raw_line: bytes, *, errors: str = "strict") -> str | None:
    """Extract the payload after `data:` from an SSE line, or None if not a data line."""
    line = raw_line.decode("utf-8", errors=errors).strip()
    if not line or line.startswith(":") or not line.startswith("data:"):
        return None
    return line[5:].strip()


def fetch_first_model_id(
    conn: http.client.HTTPConnection,
    path: str,
    headers: dict[str, str],
) -> str:
    """Query `/v1/models` on `conn` and return the first advertised model ID.

    Raises RuntimeError with a clear diagnostic message if the probe fails or
    the response does not advertise a valid model ID.
    """
    conn.request("GET", path, headers=headers)
    resp = conn.getresponse()
    raw = resp.read()
    text = raw.decode("utf-8", errors="replace")
    if resp.status != 200:
        raise RuntimeError(f"GET {path} failed with HTTP {resp.status}: {text[:240]}")
    try:
        obj: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"GET {path} returned invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise RuntimeError(f"GET {path} returned unexpected payload type: {type(obj).__name__}")
    items = obj.get("data") or []
    if isinstance(items, list) and items and isinstance(items[0], dict) and items[0].get("id"):
        return str(items[0]["id"])
    raise RuntimeError(f"GET {path} did not advertise any model id")


def accumulate_sse_tool_call_deltas(
    tool_map: dict[int, dict[str, Any]],
    tc_list: list[Any],
) -> None:
    """Merge streaming OpenAI tool_call delta fragments into `tool_map` by index."""
    for tc in tc_list:
        if not isinstance(tc, dict):
            continue
        idx = int(tc.get("index", len(tool_map)))
        entry = tool_map.setdefault(
            idx,
            {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if tc.get("id"):
            entry["id"] = str(tc["id"])
        if tc.get("type"):
            entry["type"] = str(tc["type"])
        fn = tc.get("function")
        if isinstance(fn, dict):
            if fn.get("name"):
                entry["function"]["name"] += str(fn["name"])
            if fn.get("arguments"):
                entry["function"]["arguments"] += str(fn["arguments"])
