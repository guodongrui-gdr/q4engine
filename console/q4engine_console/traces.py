"""Only numeric measurements and a small set of enums may enter request history."""

from __future__ import annotations

import math
import re

from .metrics import Record

ACTIVE = {"received", "tokenize", "admission", "waiting_prefill", "prefill", "decode"}
TERMINAL = {"completed", "cancelled", "rejected", "timeout", "failed"}
REASONS = {
    "stop",
    "length",
    "tool_calls",
    "cancelled",
    "timeout",
    "error",
    "rejected",
    "content_filter",
    "eos",
    "shutdown",
    "disconnect",
    "invalid_request",
    "overloaded",
    "server_error",
    "other",
}
FIELDS = (
    "seq",
    "ended_at_ms",
    "http_status",
    "elapsed_ms",
    "tokenize_ms",
    "queue_wait_ms",
    "prefill_wait_ms",
    "prefill_ms",
    "ttft_ms",
    "decode_ms",
    "tpot_ms",
    "decode_tok_s",
    "prompt_tokens",
    "prefill_tokens",
    "completion_tokens",
    "prefix_matched_tokens",
    "prefill_recompute_tokens",
    "drafted_tokens",
    "accepted_tokens",
    "accept_rate",
    "verify_steps",
)


def counter(value: object) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("Invalid trace counter")
    return value


def clean_page(page: Record, *, after: int = 0) -> Record:
    """Never trust raw JSON or allow arbitrary client-supplied request IDs."""
    run_id = page["run_id"]
    model = page["model_id"]
    if (
        not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", run_id)
        or not isinstance(model, str)
        or not model
    ):
        raise ValueError("Invalid run")
    result: Record = {"run_id": run_id, "model_id": model}
    for name in ("oldest_seq", "latest_seq", "next_seq"):
        result[name] = counter(page[name])
    oldest, latest = result["oldest_seq"], result["latest_seq"]
    if not 1 <= oldest <= latest + 1 or after > latest:
        raise ValueError("Invalid trace cursor")
    cursor = max(after, oldest - 1)
    for section, phases in (("active", ACTIVE), ("completed", TERMINAL)):
        if not isinstance(page[section], list):
            raise ValueError("Invalid trace list")
        items = []
        for item in page[section]:
            if not isinstance(item, dict) or item.get("phase") not in phases:
                raise ValueError("Invalid trace state")
            reason = item.get("finish_reason")
            row: Record = {
                "run_id": run_id,
                "model_id": model,
                "phase": item["phase"],
                "request_id": counter(item["request_id"]),
                "started_at_ms": counter(item["started_at_ms"]),
                "stream": item.get("stream") if isinstance(item.get("stream"), bool) else None,
                "finish_reason": reason if reason in REASONS else None,
            }
            for key in FIELDS:
                value = item.get(key)
                numeric = (type(value) is int and 0 <= value < 2**63) or (
                    type(value) is float and math.isfinite(value) and value >= 0
                )
                row[key] = value if numeric else None
            if section == "completed":
                # An incomplete response must never advance the durable cursor past missing rows.
                cursor += 1
                if counter(row["seq"]) != cursor:
                    raise ValueError("Missing or duplicate trace sequence")
            items.append(row)
        result[section] = items
    if (
        cursor != result["next_seq"]
        or cursor > latest
        or (cursor < latest and not result["completed"])
    ):
        raise ValueError("Inconsistent trace cursor")
    result["has_more"] = cursor < latest
    return result
