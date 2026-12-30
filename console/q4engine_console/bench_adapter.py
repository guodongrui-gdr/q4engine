"""Map Console benchmark plans to one synthetic q4_bench case and read its metrics."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .process_models import GPTOSS, HY, MUSE, QWEN, Model
from .process_models import capabilities as arch_capabilities

_KV_TYPES = {QWEN: "nvfp4", MUSE: "bf16", HY: "fp8", GPTOSS: "bf16"}
_BATCHES = (1, 2, 4, 8, 16, 32, 64)
_PROMPTS = (128, 512, 1024, 4096, 16384, 32768, 65536, 131072, 262144, 524288)
_TOTAL_LIMIT = 1048576
_MTP_DEPTH = 3
_MTP_DEPTHS = (1, 2, 3, 4, 5)
_BLOCK = {QWEN: 8, MUSE: 16}


def capabilities(model: Model, drafts: dict[str, Model]) -> Model:
    """Only offer real checkpoints and compatible drafts from the operator's catalog."""
    arch = model.get("architecture")
    if (
        arch not in _KV_TYPES
        or not model.get("available")
        or model.get("dry_run")
        or not model.get("path")
    ):
        raise ValueError("Unsupported benchmark model")
    arch_cap = arch_capabilities(arch)
    modes = ["decode", "cold"]
    if arch == QWEN:
        modes.append("mtp")
    if arch == HY:
        modes.append("dfly2")
    compatible = sorted(
        key
        for key, draft in drafts.items()
        if arch in _BLOCK and draft.get("architecture") == arch and draft.get("path")
    )
    if compatible:
        modes.append("dflash")
    limit = 131072 if arch == GPTOSS else _TOTAL_LIMIT
    # Leave room for the full Decode limit or for the single token in a cold run.
    prompts = [n for n in _PROMPTS if n < limit] + [limit - 512, limit - 1]
    max_block = int(arch_cap["max_dflash_block_size"])
    return {
        "modes": modes,
        "drafts": compatible,
        "contexts": prompts,
        "batches": [n for n in _BATCHES if arch != HY or n <= 32],
        "max_context": limit,
        "max_total_tokens": _TOTAL_LIMIT,
        "kv_cache_dtype": _KV_TYPES[arch],
        "kv_cache_dtypes": list(arch_cap["kv_cache_dtypes"]),
        "mtp_depths": list(_MTP_DEPTHS) if arch_cap["supports_mtp"] else [],
        "dflash_block_sizes": list(range(2, max_block + 1)) if compatible else [],
    }


def make_argv(
    binary: Path,
    model: Model,
    drafts: dict[str, Model],
    *,
    prompt_len: int,
    decode_steps: int,
    batch_size: int,
    mode: str,
    draft_id: str | None = None,
    kv_cache_dtype: str | None = None,
    mtp_depth: int | None = None,
    dflash_block_size: int | None = None,
) -> list[str]:
    """Callers supply server-selected paths and disable Hy4.1 DFly2 for baseline runs."""
    cap = capabilities(model, drafts)
    dtype = cap["kv_cache_dtype"] if kv_cache_dtype is None else kv_cache_dtype
    if (
        mode not in cap["modes"]
        or not isinstance(dtype, str)
        or dtype not in cap["kv_cache_dtypes"]
        or type(prompt_len) is not int
        or prompt_len not in cap["contexts"]
        or type(batch_size) is not int
        or batch_size not in cap["batches"]
        or type(decode_steps) is not int
        or not 2 <= decode_steps <= 512
        or (mode == "cold" and batch_size != 1)
        or (mode != "dflash" and draft_id is not None)
        or (mode != "mtp" and mtp_depth is not None)
        or (mode != "dflash" and dflash_block_size is not None)
    ):
        raise ValueError("Invalid benchmark case")
    depth = 0
    if mode == "mtp":
        depth = _MTP_DEPTH if mtp_depth is None else mtp_depth
        if type(depth) is not int or depth not in cap["mtp_depths"]:
            raise ValueError("Invalid MTP depth")
    block_size: int | None = None
    if mode == "dflash":
        block_size = _BLOCK[model["architecture"]] if dflash_block_size is None else dflash_block_size
        if type(block_size) is not int or block_size not in cap["dflash_block_sizes"]:
            raise ValueError("Invalid DFlash2 block size")
    length = prompt_len + (1 if mode == "cold" else decode_steps)
    if length > cap["max_context"] or length * batch_size > cap["max_total_tokens"]:
        raise ValueError("Benchmark exceeds the context or batch token budget")

    arch = model["architecture"]
    # Use the same page budget for the baseline and speculative runs, including
    # Qwen4 draft lookahead. q4_bench reserves two pages for its cold suite.
    page_tokens = 2112 if arch == QWEN else 256
    target = min(cap["max_context"], length + _BLOCK.get(arch, 0))
    pages = 2 + batch_size * ((target + page_tokens - 1) // page_tokens)
    argv = [
        str(binary),
        "--json",
        "--model",
        model["path"],
        "--kv-cache-dtype",
        dtype,
        "--max-kv-pages",
        str(pages),
        "--mtp-depth",
        str(depth),
    ]
    if mode == "cold":
        return [*argv, "--mode", "cold", "--cold-lens", str(prompt_len)]
    argv += [
        "--mode",
        "decode",
        "--prompt-len",
        str(prompt_len),
        "--decode-steps",
        str(decode_steps),
        "--batches",
        str(batch_size),
    ]
    if mode == "dflash":
        if not draft_id or draft_id not in cap["drafts"]:
            raise ValueError("Choose a matching DFlash2 draft")
        assert block_size is not None
        argv += [
            "--dflash-model",
            drafts[draft_id]["path"],
            "--dflash-block-size",
            str(block_size),
        ]
    return argv


def _case(raw: bytes, cold: bool) -> tuple[Model, Model]:
    try:
        report = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid benchmark JSON") from exc
    if (
        not isinstance(report, dict)
        or report.get("mode") != ("cold" if cold else "decode")
        or report.get("dry_run") is not False
    ):
        raise ValueError("Expected a live benchmark report")
    rows = report.get("cold_prefill" if cold else "decode_sweep")
    if (
        not isinstance(rows, list)
        or len(rows) != 1
        or not isinstance(rows[0], dict)
        or rows[0].get("simulated") is not False
    ):
        raise ValueError("Expected exactly one measured case")
    return report, rows[0]


def read_fingerprints(raw: bytes, batch_size: int) -> tuple[str, ...]:
    """Compare the ordered output checksums before discarding the native reports."""
    _, row = _case(raw, False)
    values = row.get("output_ids_fnv1a64")
    if (
        row.get("batch_size") != batch_size
        or not isinstance(values, list)
        or len(values) != batch_size
        or not all(isinstance(x, str) and re.fullmatch("[0-9a-f]{16}", x) for x in values)
    ):
        raise ValueError("Invalid output checksums")
    return tuple(values)


def _number(row: dict[str, Any], key: str, *, count: bool = False) -> float:
    value = row.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (count and not isinstance(value, int))
        or not 0 <= value <= 2**53 - 1
    ):
        raise ValueError("Invalid benchmark metric")
    return float(value)


def parse_report(
    raw: bytes,
    *,
    prompt_len: int,
    decode_steps: int,
    batch_size: int,
    mode: str,
    kv_cache_dtype: str,
    mtp_depth: int | None = None,
    dflash_block_size: int | None = None,
) -> dict[str, float]:
    """Only return numeric metrics. Native JSON can also contain local filesystem paths."""
    report, row = _case(raw, mode == "cold")
    if report.get("kv_cache_dtype") != kv_cache_dtype:
        raise ValueError("Unexpected KV Cache precision")
    if mode == "cold":
        if batch_size != 1 or row.get("prompt_tokens") != prompt_len:
            raise ValueError("Unexpected cold Prefill length")
        return {"prefill_tps": _number(row, "tokens_per_sec"), "ttft_ms": _number(row, "ttft_ms")}
    expected_mtp = (_MTP_DEPTH if mtp_depth is None else mtp_depth) if mode == "mtp" else 0
    if (
        mode not in ("decode", "mtp", "dflash", "dfly2")
        or report.get("prompt_len") != prompt_len
        or report.get("decode_steps") != decode_steps
        or report.get("mtp_depth") != expected_mtp
        or bool(report.get("dflash_model")) != (mode == "dflash")
        or (
            mode == "dflash"
            and dflash_block_size is not None
            and report.get("dflash_block_size") != dflash_block_size
        )
        or row.get("batch_size") != batch_size
        or row.get("decode_steps") != decode_steps
    ):
        raise ValueError("Unexpected Decode case")
    metrics = {
        "decode_tps": _number(row, "decode_tok_s"),
        "per_request_tps": _number(row, "per_req_tok_s"),
        "throughput_tps": _number(row, "tokens_per_sec"),
        "total_decode_tokens": _number(row, "total_decode_tokens", count=True),
        "wall_ms": _number(row, "wall_ms"),
    }
    if not batch_size <= metrics["total_decode_tokens"] <= batch_size * decode_steps:
        raise ValueError("Invalid generated token count")
    for name in ("ttft", "tpot"):
        for suffix in ("", "_p50", "_p95", "_p99"):
            key = name + suffix + "_ms"
            metrics[key] = _number(row, key)
    drafted = _number(row, "mtp_drafted", count=True)
    accepted = _number(row, "mtp_accepted", count=True)
    if accepted > drafted:
        raise ValueError("Invalid draft counts")
    if drafted:
        metrics["accept_rate"] = accepted / drafted
    return metrics
