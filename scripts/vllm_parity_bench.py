#!/usr/bin/env python3
"""OpenAI-compatible side-by-side output comparison & performance benchmark: Q4Engine vs Reference (e.g. vLLM).

Pure Python 3 stdlib-only (0 third-party dependencies, 0 MiB VRAM).
Compares latency (TTFT/TPOT/E2E P50/P95/P99), aggregate throughput (tok/s),
greedy output consistency/determinism, and tool-call / <think> output matching.
"""

from __future__ import annotations

import argparse
import datetime
import difflib
import http.client
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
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


QUALITY_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "count_1_100",
        "endpoint": "/v1/completions",
        "payload": {
            "prompt": CANONICAL_PROMPTS["count_1_100"],
            "max_tokens": 64,
            "temperature": 0.0,
        },
    },
    {
        "name": "python_code",
        "endpoint": "/v1/completions",
        "payload": {
            "prompt": CANONICAL_PROMPTS["python_code"],
            "max_tokens": 96,
            "temperature": 0.0,
        },
    },
    {
        "name": "en_prose",
        "endpoint": "/v1/completions",
        "payload": {
            "prompt": CANONICAL_PROMPTS["en_prose"],
            "max_tokens": 64,
            "temperature": 0.0,
        },
    },
    {
        "name": "zh_prose",
        "endpoint": "/v1/completions",
        "payload": {
            "prompt": CANONICAL_PROMPTS["zh_prose"],
            "max_tokens": 64,
            "temperature": 0.0,
        },
    },
    {
        "name": "json_structured",
        "endpoint": "/v1/chat/completions",
        "payload": {
            "messages": [
                {"role": "system", "content": "Output compact valid JSON only, no markdown."},
                {
                    "role": "user",
                    "content": 'Convert to JSON: name="Qwen4", layers=40, active_experts=8, tp=1.',
                },
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    },
    {
        "name": "math_short",
        "endpoint": "/v1/chat/completions",
        "payload": {
            "messages": [
                {"role": "user", "content": "What is 17 * 23 + 19? Give only the final number."}
            ],
            "max_tokens": 48,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    },
]

TOOL_CASES: list[dict[str, Any]] = [
    {
        "name": "single_tool_weather",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Retrieve current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "messages": [
            {"role": "user", "content": "Check the weather in Tokyo in celsius using get_weather."}
        ],
        "enable_thinking": True,
    },
    {
        "name": "typed_params_tool",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "search_logs",
                    "description": "Search service logs by status code and limit.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service": {"type": "string"},
                            "status_code": {"type": "integer"},
                            "limit": {"type": "integer"},
                            "include_trace": {"type": "boolean"},
                        },
                        "required": ["service", "status_code"],
                    },
                },
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": (
                    "Call search_logs for service 'q4_serve' with status_code 503, "
                    "limit 10, and include_trace true."
                ),
            }
        ],
        "enable_thinking": False,
    },
]

THROUGHPUT_PROMPTS: list[str] = [
    "Explain how paged attention reduces GPU memory fragmentation during LLM serving.",
    "Write a Python function to compute exponential moving average of a list of floats.",
    "Summarize the benefits of speculative decoding for single-user interactive latency.",
    "请简要说明前缀缓存复用在多轮对话场景中如何降低首字延迟（TTFT）。",
]


@dataclass
class CallSample:
    ok: bool
    status_code: int
    e2e_ms: float
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    text: str = ""
    reasoning_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    error: str = ""


def summarize(values: list[float]) -> dict[str, float | None]:
    return summarize_latencies(values, digits=2, include_bounds=False)


def common_prefix_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    denom = max(len(a), len(b))
    n = 0
    for ca, cb in zip(a, b, strict=False):
        if ca != cb:
            break
        n += 1
    return n / float(denom)


def similarity_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


class OpenAIClient:
    def __init__(self, base_url: str, model: str = "", api_key: str = "", timeout: float = 90.0) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.model = model or self.discover_model()

    def _connect(self) -> http.client.HTTPConnection:
        return open_http_connection(self.scheme, self.host, self.port, self.timeout)

    def _headers(self, accept: str) -> dict[str, str]:
        h = {
            "Content-Type": "application/json",
            "Accept": accept,
            "Connection": "close",
        }
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _path(self, p: str) -> str:
        return full_url_path(self.base_path, p)

    def discover_model(self) -> str:
        conn = self._connect()
        try:
            return fetch_first_model_id(
                conn,
                self._path("/v1/models"),
                self._headers("application/json"),
            )
        except Exception as exc:
            msg = redact(f"Failed to discover model from {self.base_url}/v1/models: {exc}", self.api_key)
            print(
                f"ERROR: {msg}. Pass --q4-model / --ref-model explicitly to skip discovery.",
                file=sys.stderr,
            )
            raise RuntimeError(f"{msg} (pass model ID explicitly)") from exc
        finally:
            conn.close()

    def call(self, endpoint: str, payload: dict[str, Any], stream: bool = False) -> CallSample:
        req_payload = dict(payload)
        req_payload["model"] = self.model
        req_payload["stream"] = stream
        if stream and "stream_options" not in req_payload:
            req_payload["stream_options"] = {"include_usage": True}

        body = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")
        t0 = time.perf_counter()
        conn = self._connect()
        try:
            conn.request(
                "POST",
                self._path(endpoint),
                body=body,
                headers=self._headers("text/event-stream" if stream else "application/json"),
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_txt = resp.read().decode("utf-8", errors="replace")
                return CallSample(
                    ok=False,
                    status_code=resp.status,
                    e2e_ms=(time.perf_counter() - t0) * 1000.0,
                    error=f"HTTP {resp.status}: {redact(err_txt, self.api_key)[:240]}",
                )

            if not stream:
                raw = resp.read()
                e2e_ms = (time.perf_counter() - t0) * 1000.0
                obj = json.loads(raw.decode("utf-8"))
                choices = obj.get("choices") or []
                usage = obj.get("usage") or {}
                pt = int(usage.get("prompt_tokens", 0) or 0)
                ct = int(usage.get("completion_tokens", 0) or 0)
                text = ""
                reasoning = ""
                tool_calls: list[dict[str, Any]] = []
                finish = ""
                if choices:
                    c0 = choices[0]
                    finish = str(c0.get("finish_reason") or "")
                    if isinstance(c0.get("message"), dict):
                        msg = c0["message"]
                        if isinstance(msg.get("content"), str):
                            text = msg["content"]
                        rc = msg.get("reasoning_content")
                        if rc is None:
                            rc = msg.get("reasoning")
                        if isinstance(rc, str):
                            reasoning = rc
                        if isinstance(msg.get("tool_calls"), list):
                            tool_calls = msg["tool_calls"]
                    elif isinstance(c0.get("text"), str):
                        text = c0["text"]
                tpot = (e2e_ms / float(ct)) if ct > 0 else None
                return CallSample(
                    ok=True,
                    status_code=200,
                    e2e_ms=e2e_ms,
                    ttft_ms=e2e_ms,
                    tpot_ms=tpot,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    text=text,
                    reasoning_text=reasoning,
                    tool_calls=tool_calls,
                    finish_reason=finish,
                )

            # Streaming SSE
            t_first: float | None = None
            t_last: float | None = None
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_map: dict[int, dict[str, Any]] = {}
            finish = ""
            pt = 0
            ct = 0
            chunks = 0
            while True:
                line_b = resp.readline()
                if not line_b:
                    break
                data_s = parse_sse_data_line(line_b, errors="replace")
                if data_s is None:
                    continue
                if data_s == "[DONE]":
                    break
                obj = json.loads(data_s)
                usage = obj.get("usage")
                if isinstance(usage, dict):
                    pt = int(usage.get("prompt_tokens", pt) or 0)
                    ct = int(usage.get("completion_tokens", ct) or 0)
                choices = obj.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish = str(c0["finish_reason"])
                    now = time.perf_counter()
                    emitted = False
                    if isinstance(c0.get("delta"), dict):
                        d = c0["delta"]
                        rc = d.get("reasoning_content")
                        if rc is None:
                            rc = d.get("reasoning")
                        if isinstance(rc, str) and rc:
                            reasoning_parts.append(rc)
                            emitted = True
                        if isinstance(d.get("content"), str) and d["content"]:
                            text_parts.append(d["content"])
                            emitted = True
                        if isinstance(d.get("tool_calls"), list) and d["tool_calls"]:
                            emitted = True
                            accumulate_sse_tool_call_deltas(tool_map, d["tool_calls"])
                    elif isinstance(c0.get("text"), str) and c0["text"]:
                        text_parts.append(c0["text"])
                        emitted = True
                    if emitted:
                        chunks += 1
                        if t_first is None:
                            t_first = now
                        t_last = now

            e2e_ms = (time.perf_counter() - t0) * 1000.0
            ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else e2e_ms
            eff_ct = ct if ct > 0 else chunks
            tpot_ms: float | None = None
            if t_first is not None and t_last is not None and eff_ct > 1:
                tpot_ms = ((t_last - t_first) * 1000.0) / float(eff_ct - 1)
            elif eff_ct == 1:
                tpot_ms = 0.0
            return CallSample(
                ok=True,
                status_code=200,
                e2e_ms=e2e_ms,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                prompt_tokens=pt,
                completion_tokens=eff_ct,
                text="".join(text_parts),
                reasoning_text="".join(reasoning_parts),
                tool_calls=[tool_map[i] for i in sorted(tool_map.keys())],
                finish_reason=finish,
            )
        except Exception as exc:
            return CallSample(
                ok=False,
                status_code=0,
                e2e_ms=(time.perf_counter() - t0) * 1000.0,
                error=redact(f"{type(exc).__name__}: {exc}", self.api_key),
            )
        finally:
            conn.close()


def normalize_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else {}
        name = str(fn.get("name") or "") if isinstance(fn, dict) else ""
        raw_args = fn.get("arguments", "") if isinstance(fn, dict) else ""
        parsed_args: Any = None
        valid_json = False
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
                valid_json = isinstance(parsed_args, dict)
            except json.JSONDecodeError:
                parsed_args = raw_args
        out.append({"name": name, "valid_json": valid_json, "arguments": parsed_args})
    return out


def run_throughput_sweep(
    client: OpenAIClient,
    concurrency_levels: list[int],
    requests_per_level: int,
    max_tokens: int,
) -> dict[str, Any]:
    sweep: dict[str, Any] = {}
    for conc in concurrency_levels:
        n_reqs = max(conc, requests_per_level)
        t0 = time.perf_counter()

        def worker(idx: int, conc: int = conc) -> CallSample:
            prompt = THROUGHPUT_PROMPTS[idx % len(THROUGHPUT_PROMPTS)]
            return client.call(
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": f"[c={conc} i={idx}] {prompt}"}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                stream=True,
            )

        samples: list[CallSample] = []
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(worker, i) for i in range(n_reqs)]
            for fut in as_completed(futs):
                samples.append(fut.result())

        wall_s = max(time.perf_counter() - t0, 1e-6)
        ok_samples = [s for s in samples if s.ok]
        total_toks = sum(s.completion_tokens for s in ok_samples)
        sweep[f"B{conc}"] = {
            "concurrency": conc,
            "requests": n_reqs,
            "succeeded": len(ok_samples),
            "failed": len(samples) - len(ok_samples),
            "wall_s": round(wall_s, 3),
            "total_completion_tokens": total_toks,
            "throughput_tok_s": round(total_toks / wall_s, 2),
            "ttft_ms": summarize([s.ttft_ms for s in ok_samples if s.ttft_ms is not None]),
            "tpot_ms": summarize([s.tpot_ms for s in ok_samples if s.tpot_ms is not None]),
            "e2e_ms": summarize([s.e2e_ms for s in ok_samples]),
        }
    return sweep


def run_quality_parity(q4: OpenAIClient, ref: OpenAIClient) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in QUALITY_PROMPTS:
        q_res = q4.call(spec["endpoint"], spec["payload"], stream=False)
        r_res = ref.call(spec["endpoint"], spec["payload"], stream=False)
        exact = q_res.ok and r_res.ok and (q_res.text == r_res.text)
        sim = similarity_ratio(q_res.text, r_res.text) if (q_res.ok and r_res.ok) else 0.0
        lcp = common_prefix_ratio(q_res.text, r_res.text) if (q_res.ok and r_res.ok) else 0.0
        q_corrupt = (",," in q_res.text and spec["name"] == "count_1_100") or ("\ufffd" in q_res.text)
        r_corrupt = (",," in r_res.text and spec["name"] == "count_1_100") or ("\ufffd" in r_res.text)
        rows.append(
            {
                "name": spec["name"],
                "q4_ok": q_res.ok,
                "ref_ok": r_res.ok,
                "exact_match": exact,
                "similarity": round(sim, 4),
                "common_prefix_ratio": round(lcp, 4),
                "q4_corrupt": q_corrupt,
                "ref_corrupt": r_corrupt,
                "q4_tokens": q_res.completion_tokens,
                "ref_tokens": r_res.completion_tokens,
                "q4_e2e_ms": round(q_res.e2e_ms, 2),
                "ref_e2e_ms": round(r_res.e2e_ms, 2),
                "q4_preview": q_res.text[:100],
                "ref_preview": r_res.text[:100],
                "q4_error": q_res.error,
                "ref_error": r_res.error,
            }
        )
    return rows


def run_tool_parity(q4: OpenAIClient, ref: OpenAIClient) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tc in TOOL_CASES:
        for stream_mode in (False, True):
            payload = {
                "messages": tc["messages"],
                "tools": tc["tools"],
                "tool_choice": "auto",
                "max_tokens": 192,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": tc["enable_thinking"]},
            }
            q_res = q4.call("/v1/chat/completions", payload, stream=stream_mode)
            r_res = ref.call("/v1/chat/completions", payload, stream=stream_mode)
            q_tools = normalize_tool_calls(q_res.tool_calls)
            r_tools = normalize_tool_calls(r_res.tool_calls)
            q_names = [t["name"] for t in q_tools]
            r_names = [t["name"] for t in r_tools]
            q_valid = all(t["valid_json"] for t in q_tools)
            r_valid = all(t["valid_json"] for t in r_tools)
            args_equal = [t["arguments"] for t in q_tools] == [t["arguments"] for t in r_tools]
            parity_ok = (
                q_res.ok
                and r_res.ok
                and q_valid
                and (q_names == r_names)
                and (q_res.finish_reason == r_res.finish_reason)
                and args_equal
            )
            rows.append(
                {
                    "name": f"{tc['name']}_{'stream' if stream_mode else 'sync'}",
                    "stream": stream_mode,
                    "q4_ok": q_res.ok,
                    "ref_ok": r_res.ok,
                    "parity_ok": parity_ok,
                    "q4_finish": q_res.finish_reason,
                    "ref_finish": r_res.finish_reason,
                    "q4_tool_names": q_names,
                    "ref_tool_names": r_names,
                    "q4_valid_json": q_valid,
                    "ref_valid_json": r_valid,
                    "args_equal": args_equal,
                    "q4_has_think": bool(q_res.reasoning_text.strip()),
                    "ref_has_think": bool(r_res.reasoning_text.strip()),
                    "q4_ttft_ms": round(q_res.ttft_ms, 2) if q_res.ttft_ms is not None else None,
                    "ref_ttft_ms": round(r_res.ttft_ms, 2) if r_res.ttft_ms is not None else None,
                    "q4_error": q_res.error,
                    "ref_error": r_res.error,
                }
            )
    return rows


def format_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Q4Engine vs Reference Parity & Performance Report")
    lines.append("")
    lines.append(f"- **Q4Engine**: `{report['q4_url']}` (model: `{report['q4_model']}`)")
    lines.append(f"- **Reference**: `{report['ref_url']}` (model: `{report['ref_model']}`)")
    lines.append("")

    lines.append("## 1. Throughput & Latency (Streaming SSE)")
    lines.append("")
    lines.append(
        "| Batch | Q4 tok/s | Ref tok/s | Speedup | Q4 TTFT P50 (ms) | Ref TTFT P50 (ms) | "
        "Q4 TPOT P50 (ms) | Ref TPOT P50 (ms) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    q_perf = report["throughput"]["q4"]
    r_perf = report["throughput"]["ref"]
    for key in q_perf:
        qp = q_perf[key]
        rp = r_perf.get(key, {})
        qtps = qp.get("throughput_tok_s", 0.0)
        rtps = rp.get("throughput_tok_s", 0.0)
        ratio = f"{qtps / rtps:.2f}x" if rtps > 0 else "n/a"
        lines.append(
            f"| {key} | {qtps:.1f} | {rtps:.1f} | {ratio} | "
            f"{qp['ttft_ms']['p50']} | {rp.get('ttft_ms', {}).get('p50')} | "
            f"{qp['tpot_ms']['p50']} | {rp.get('tpot_ms', {}).get('p50')} |"
        )

    lines.append("")
    lines.append("## 2. Greedy Output Quality Parity")
    lines.append("")
    lines.append("| Prompt | Exact | Similarity | Prefix Ratio | Q4 Corrupt | Q4 E2E (ms) | Ref E2E (ms) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in report["quality_parity"]:
        lines.append(
            f"| {row['name']} | {row['exact_match']} | {row['similarity']:.4f} | "
            f"{row['common_prefix_ratio']:.4f} | {row['q4_corrupt']} | "
            f"{row['q4_e2e_ms']:.1f} | {row['ref_e2e_ms']:.1f} |"
        )

    lines.append("")
    lines.append("## 3. Tool-Call & `<think>` Parity")
    lines.append("")
    lines.append("| Case | Parity | Q4 Tools | Ref Tools | Args Equal | Q4 Valid JSON | Q4 Finish | Ref Finish |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in report["tool_parity"]:
        lines.append(
            f"| {row['name']} | {row['parity_ok']} | {row['q4_tool_names']} | "
            f"{row['ref_tool_names']} | {row['args_equal']} | {row['q4_valid_json']} | "
            f"{row['q4_finish']} | {row['ref_finish']} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Side-by-side OpenAI-compatible output comparison & performance benchmark (stdlib-only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--q4-url", default="http://127.0.0.1:30099", help="Q4Engine q4_serve base URL")
    p.add_argument("--ref-url", required=True, help="Reference OpenAI-compatible server URL (e.g. vLLM)")
    p.add_argument("--q4-model", default="", help="Override Q4Engine model ID (auto-discovered if omitted)")
    p.add_argument("--ref-model", default="", help="Override reference model ID (auto-discovered if omitted)")
    add_api_key_options(p, "--q4-api-key", "Optional Bearer token for Q4Engine")
    add_api_key_options(p, "--ref-api-key", "Optional Bearer token for reference server")
    p.add_argument("--timeout", type=float, default=90.0, help="Per-request HTTP timeout in seconds")
    p.add_argument(
        "--concurrency",
        type=parse_int_list,
        default=[1, 4, 8],
        help="Comma-separated concurrency levels for throughput sweep",
    )
    p.add_argument(
        "--requests-per-level",
        type=int,
        default=8,
        help="Minimum requests per concurrency level",
    )
    p.add_argument("--max-tokens", type=int, default=64, help="max_tokens for throughput sweep")
    p.add_argument(
        "--min-similarity",
        type=float,
        default=0.0,
        help="Optional CI check: minimum average greedy similarity ratio (0.0 disables check)",
    )
    p.add_argument(
        "--min-tool-parity",
        type=float,
        default=0.0,
        help="Optional CI check: minimum fraction of tool-call cases matching reference (0.0 disables check)",
    )
    p.add_argument("--json-out", default="", help="Optional path to save JSON report")
    p.add_argument("--markdown-out", default="", help="Optional path to save Markdown report")
    return p


def _detect_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _atomic_write_text(path: str, content: str) -> None:
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".q4-parity.", dir=out_dir or None)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    q4 = OpenAIClient(args.q4_url, model=args.q4_model, api_key=args.q4_api_key, timeout=args.timeout)
    ref = OpenAIClient(args.ref_url, model=args.ref_model, api_key=args.ref_api_key, timeout=args.timeout)

    print(f"Q4Engine : {q4.base_url} (model={q4.model})", flush=True)
    print(f"Reference: {ref.base_url} (model={ref.model})", flush=True)

    print("\n[1/3] Running greedy output quality parity...", flush=True)
    quality = run_quality_parity(q4, ref)

    print("[2/3] Running tool-call & <think> parity...", flush=True)
    tools = run_tool_parity(q4, ref)

    print(f"[3/3] Running throughput sweep (concurrency={args.concurrency})...", flush=True)
    q4_sweep = run_throughput_sweep(q4, args.concurrency, args.requests_per_level, args.max_tokens)
    ref_sweep = run_throughput_sweep(ref, args.concurrency, args.requests_per_level, args.max_tokens)

    avg_sim = statistics.fmean([r["similarity"] for r in quality]) if quality else 0.0
    exact_rate = (
        sum(1 for r in quality if r["exact_match"]) / float(len(quality)) if quality else 0.0
    )
    tool_parity_rate = (
        sum(1 for r in tools if r["parity_ok"]) / float(len(tools)) if tools else 0.0
    )
    any_q4_corrupt = any(r["q4_corrupt"] for r in quality)

    q4_request_errors = (
        sum(1 for r in quality if not r["q4_ok"])
        + sum(1 for r in tools if not r["q4_ok"])
        + sum(int(v.get("failed", 0)) for v in q4_sweep.values())
    )
    ref_request_errors = (
        sum(1 for r in quality if not r["ref_ok"])
        + sum(1 for r in tools if not r["ref_ok"])
        + sum(int(v.get("failed", 0)) for v in ref_sweep.values())
    )
    total_request_errors = q4_request_errors + ref_request_errors

    report = {
        "schema_version": 1,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _detect_git_sha(),
        "q4_url": q4.base_url,
        "q4_model": q4.model,
        "ref_url": ref.base_url,
        "ref_model": ref.model,
        "summary": {
            "avg_similarity": round(avg_sim, 4),
            "exact_match_rate": round(exact_rate, 4),
            "tool_parity_rate": round(tool_parity_rate, 4),
            "q4_corruption_detected": any_q4_corrupt,
            "q4_request_errors": q4_request_errors,
            "ref_request_errors": ref_request_errors,
            "total_request_errors": total_request_errors,
        },
        "throughput": {"q4": q4_sweep, "ref": ref_sweep},
        "quality_parity": quality,
        "tool_parity": tools,
    }

    md = format_markdown_report(report)
    print("\n" + md, flush=True)

    if args.json_out:
        _atomic_write_text(
            args.json_out,
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        )
        print(f"Wrote JSON report: {args.json_out}", flush=True)

    if args.markdown_out:
        _atomic_write_text(args.markdown_out, md)
        print(f"Wrote Markdown report: {args.markdown_out}", flush=True)

    failed = False
    if total_request_errors > 0:
        print(
            f"FAIL: request errors detected (q4={q4_request_errors}, "
            f"ref={ref_request_errors}, total={total_request_errors}).",
            file=sys.stderr,
        )
        failed = True
    if any_q4_corrupt:
        print("FAIL: output corruption detected on Q4Engine.", file=sys.stderr)
        failed = True
    if args.min_similarity > 0.0 and avg_sim < args.min_similarity:
        print(
            f"FAIL: avg_similarity {avg_sim:.4f} < min_similarity {args.min_similarity:.4f}",
            file=sys.stderr,
        )
        failed = True
    if args.min_tool_parity > 0.0 and tool_parity_rate < args.min_tool_parity:
        print(
            f"FAIL: tool_parity_rate {tool_parity_rate:.4f} < min_tool_parity {args.min_tool_parity:.4f}",
            file=sys.stderr,
        )
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
