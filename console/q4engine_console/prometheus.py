"""Fetch numeric series for one configured Prometheus target, without a browser query proxy."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx

from .metrics import HISTORY_METRICS, MetricMap, Record, increments, now_ms, rates
from .settings import Settings

_UPTIME = "q4engine_uptime_seconds"
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024


async def query(settings: Settings, start_ms: int, end_ms: int) -> Record:
    # Only these series have unambiguous unlabelled counterparts on the engine.
    names = "|".join(sorted(HISTORY_METRICS))
    target = json.dumps(settings.prometheus_instance, ensure_ascii=False)
    selector = '{__name__=~"' + names + '",instance=' + target + "}"
    headers = {}
    if settings.prometheus_token:
        headers["Authorization"] = f"Bearer {settings.prometheus_token}"
    step = max(1, math.ceil((end_ms - start_ms) / 900_000))
    params: dict[str, str | int | float] = {
        "query": selector,
        "start": start_ms / 1000,
        "end": end_ms / 1000,
        "step": step,
    }
    url = settings.prometheus_url.rstrip("/") + "/api/v1/query_range"
    async with httpx.AsyncClient(timeout=8, trust_env=False, follow_redirects=False) as client:
        async with client.stream("GET", url, params=params, headers=headers) as response:
            response.raise_for_status()
            payload = bytearray()
            async for chunk in response.aiter_bytes():
                # A single instance should have at most 901 samples per metric.
                if len(payload) + len(chunk) > _MAX_RESPONSE_BYTES:
                    raise ValueError("Prometheus response exceeds the history limit")
                payload.extend(chunk)
    try:
        return parse_series(json.loads(payload), step, instance=settings.prometheus_instance)
    except RecursionError as exc:
        raise ValueError("Invalid Prometheus response") from exc


def parse_series(data: dict[str, Any], step: int, *, instance: str = "") -> Record:
    if (
        not isinstance(data, dict)
        or data.get("status") != "success"
        or data["data"]["resultType"] != "matrix"
    ):
        raise ValueError("Prometheus query failed")
    series: dict[int, MetricMap] = {}
    seen: set[str] = set()
    for item in data["data"]["result"]:
        name = item["metric"]["__name__"]
        if name not in HISTORY_METRICS:
            continue
        if (instance and item["metric"].get("instance") != instance) or name in seen:
            raise ValueError("Ambiguous target")
        seen.add(name)
        for timestamp, raw in item["values"]:
            value = float(raw)
            if math.isfinite(value):
                series.setdefault(round(float(timestamp) * 1000), {})[name] = value
    if not series:
        raise ValueError("No matching samples")
    if len(series) > 901:
        raise ValueError("Unexpected number of evaluation points")
    points = []
    last_evaluation = 0
    previous: MetricMap = {}
    for ts, metrics in sorted(series.items()):
        seconds = (ts - last_evaluation) / 1000
        contiguous = seconds <= 2 * step
        last_evaluation = ts
        if _UPTIME in previous and _UPTIME in metrics:
            seconds = metrics[_UPTIME] - previous[_UPTIME]
            # The range query can evaluate a scrape many times. Keep one point
            # per actual scrape, using the engine's uptime for the elapsed time.
            if seconds == 0 and contiguous and metrics == previous:
                continue
        delta = increments(previous, metrics, seconds) if contiguous else {}
        measurements = rates(delta)
        if any(value is not None and not math.isfinite(value) for value in measurements.values()):
            raise ValueError("Invalid Prometheus measurements")
        points.append(
            {
                "ts": ts,
                "metrics": metrics,
                "rates": measurements,
                "totals": delta,
                "run_id": None,
                "model_id": None,
                "gpu": None,
            }
        )
        previous = metrics
    return {
        "source": "prometheus",
        "fallback": False,
        "points": points,
        "earliest_ms": points[0]["ts"],
        "latest_ms": points[-1]["ts"],
    }


def exposition(snapshot: Record, missing: int) -> str:
    """No user-controlled strings, labels or additional engine probes."""
    state = snapshot["process"]["state"]
    last = snapshot["last_ok_ms"]
    age = max(0, now_ms() - last) / 1000 if last is not None else "NaN"
    values = (
        ("engine_ready", "Whether the engine is ready for inference.", int(snapshot["ready"])),
        (
            "engine_managed",
            "Whether Console can manage the process.",
            int(snapshot["process"]["managed"]),
        ),
        ("process_running", "Whether the managed process is running.", int(state == "running")),
        (
            "process_changing",
            "Whether the managed process is starting or stopping.",
            int(state in ("starting", "loading", "stopping")),
        ),
        ("process_failed", "Whether the managed process failed.", int(state == "failed")),
        ("tracking_enabled", "Whether request tracking is available.", int(snapshot["tracking"])),
        (
            "history_write_error",
            "Whether Console reported a history storage error.",
            int("history_error" in snapshot["alerts"]),
        ),
        ("last_sample_age_seconds", "Elapsed time since the last valid engine sample.", age),
        ("lost_requests_total", "Request records missed since Console started.", missing),
    )
    lines = []
    for metric, help_text, value in values:
        name = f"q4console_{metric}"
        kind = "counter" if metric.endswith("_total") else "gauge"
        lines.extend([f"# HELP {name} {help_text}", f"# TYPE {name} {kind}", f"{name} {value}"])
    return "\n".join(lines) + "\n"
