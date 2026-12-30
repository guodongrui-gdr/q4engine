"""Interval statistics shared by live samples, SQLite and Prometheus queries."""

from __future__ import annotations

import math
import time
from typing import Any

from q4engine_client import parse_prometheus_metrics

GAUGES = (
    "scheduler_active_requests",
    "admission_waiting_requests",
    "scheduler_waiting_requests",
    "kv_pages_used",
    "kv_pages_total",
    "kv_pages_reclaimable_idle",
    "resident_states_used",
    "resident_states_total",
    "connections_active",
    "connections_max",
    "uptime_seconds",
)
COUNTERS = (
    "backend_prefill_tokens_total",
    "backend_decode_tokens_total",
    "ttft_seconds_sum",
    "ttft_seconds_count",
    "tpot_seconds_sum",
    "tpot_seconds_count",
    "admission_kv_watermark_deferrals_total",
    "requests_error_total",
    "requests_rejected_503_total",
    "requests_cancelled_total",
    "mtp_accepted_tokens_total",
    "mtp_rejected_tokens_total",
    "dflash_drafted_tokens_total",
    "dflash_accepted_tokens_total",
    "prefix_hit_tokens_total",
    "session_prefix_evictions_total",
    "session_idle_page_evictions_total",
    "session_idle_state_evictions_total",
    "prompt_tokens_total",
)
ABSOLUTE_COUNTERS = (
    "dflash_verify_steps_total",
    "hy41_scheduler_mixed_prefill_decode_steps_total",
    "mixed_batch_steps_total",
)
HISTORY_METRICS = frozenset("q4engine_" + key for key in GAUGES + COUNTERS + ABSOLUTE_COUNTERS)
MetricMap = dict[str, float]
Record = dict[str, Any]


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def read_metrics(text: str) -> MetricMap:
    return {
        s.name: s.value
        for s in parse_prometheus_metrics(text).samples
        if s.name.startswith("q4engine_") and not s.labels and math.isfinite(s.value)
    }


def increments(previous: MetricMap, current: MetricMap, seconds: float) -> MetricMap:
    """Count comparable samples only. Never bridge a counter reset or missing observation."""
    if seconds <= 0 or current.get("q4engine_uptime_seconds", 0) < previous.get(
        "q4engine_uptime_seconds", 0
    ):
        return {}
    values: MetricMap = {}
    for key in COUNTERS:
        metric = "q4engine_" + key
        if metric in previous and metric in current:
            change = current[metric] - previous[metric]
            if change < 0:
                return {}
            values[key] = change
    if values:
        values["seconds"] = seconds
    return values


def rates(values: MetricMap) -> dict[str, float | None]:
    def ratio(key: str, denominator: str, scale: float = 1.0) -> float | None:
        count = values.get(denominator, 0)
        if key in values and count > 0:
            return scale * values[key] / count
        return None

    accepted = values.get("mtp_accepted_tokens_total")
    rejected = values.get("mtp_rejected_tokens_total")
    mtp_rate = None
    if accepted is not None and rejected is not None and accepted + rejected > 0:
        mtp_rate = accepted / (accepted + rejected)
    return {
        "prefill_tps": ratio("backend_prefill_tokens_total", "seconds"),
        "decode_tps": ratio("backend_decode_tokens_total", "seconds"),
        "ttft_ms": ratio("ttft_seconds_sum", "ttft_seconds_count", 1000),
        "tpot_ms": ratio("tpot_seconds_sum", "tpot_seconds_count", 1000),
        "watermark_deferrals": values.get("admission_kv_watermark_deferrals_total"),
        "errors": values.get("requests_error_total"),
        "rejected": values.get("requests_rejected_503_total"),
        "cancelled": values.get("requests_cancelled_total"),
        "mtp_accept_rate": mtp_rate,
        "dflash_accept_rate": ratio("dflash_accepted_tokens_total", "dflash_drafted_tokens_total"),
        "prefix_hit_rate": ratio("prefix_hit_tokens_total", "prompt_tokens_total"),
    }


class GPU:
    """NVML reads the board counters without creating a CUDA context."""

    def __init__(self, index: int | None):
        self.device: Any = None
        self.lib: Any = None
        if index is None:
            return
        try:
            import pynvml  # type: ignore[import-untyped]

            pynvml.nvmlInit()
            self.lib = pynvml
            self.device = pynvml.nvmlDeviceGetHandleByIndex(index)
        except ImportError:
            return
        except pynvml.NVMLError:
            self.close()

    def sample(self) -> Record | None:
        if self.device is None:
            return None
        n = self.lib

        def get(func: Any, *args: int) -> Any:
            try:
                return func(self.device, *args)
            except n.NVMLError:
                return None

        mem = get(n.nvmlDeviceGetMemoryInfo)
        utilization = get(n.nvmlDeviceGetUtilizationRates)
        power = get(n.nvmlDeviceGetPowerUsage)
        return {
            "name": get(n.nvmlDeviceGetName) or "GPU",
            "used_bytes": mem.used if mem else None,
            "total_bytes": mem.total if mem else None,
            "utilization": utilization.gpu if utilization else None,
            "temperature_c": get(n.nvmlDeviceGetTemperature, n.NVML_TEMPERATURE_GPU),
            "power_w": power / 1000 if power is not None else None,
            "clock_mhz": get(n.nvmlDeviceGetClockInfo, n.NVML_CLOCK_GRAPHICS),
        }

    def close(self) -> None:
        if self.lib:
            self.lib.nvmlShutdown()
            self.lib = self.device = None
