"""Exercise command construction and native JSON parsing without starting q4_bench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from q4engine_console.bench_adapter import capabilities, make_argv, parse_report, read_fingerprints
from q4engine_console.process_models import GPTOSS, HY, MUSE, QWEN, Model

_BIN = Path("/tools with spaces/q4_bench")
_DRAFTS: dict[str, Model] = {
    "q": {"id": "q", "architecture": QWEN, "path": "/models/q draft"},
    "m": {"id": "m", "architecture": MUSE, "path": "/models/m draft"},
}


def _model(arch: str = QWEN) -> Model:
    return {
        "id": "main",
        "path": "/models/main ; --other",
        "available": True,
        "dry_run": False,
        "kv_cache_dtype": "nvfp4",
        "architecture": arch,
    }


def _argv(arch: str = QWEN, **overrides: Any) -> list[str]:
    request: dict[str, Any] = dict(prompt_len=4096, decode_steps=64, batch_size=1, mode="decode")
    return make_argv(_BIN, _model(arch), _DRAFTS, **(request | overrides))


@pytest.mark.parametrize(
    "arch,draft,max_batch,max_context,dtype",
    [
        (QWEN, "q", 64, 1048576, "nvfp4"),
        (MUSE, "m", 64, 1048576, "bf16"),
        (HY, None, 32, 1048576, "fp8"),
        (GPTOSS, None, 64, 131072, "bf16"),
    ],
)
def test_catalog_matches_commands(
    arch: str, draft: str | None, max_batch: int, max_context: int, dtype: str
) -> None:
    cap = capabilities(_model(arch), _DRAFTS)
    assert {"cold", "decode"} <= set(cap["modes"])
    assert ("mtp" in cap["modes"]) == (arch == QWEN)
    assert ("dfly2" in cap["modes"]) == (arch == HY)
    assert ("dflash" in cap["modes"]) == bool(draft)
    assert "dflash" not in capabilities(_model(arch), {})["modes"]
    assert cap["drafts"] == ([draft] if draft else [])
    assert max(cap["batches"]) == max_batch
    max_prompt = max_context - 1
    assert cap["max_context"] == max_context
    assert max(cap["contexts"]) == max_prompt
    assert cap["max_total_tokens"] == 1048576
    assert cap["kv_cache_dtype"] == dtype
    if arch == QWEN:
        assert cap["kv_cache_dtypes"] == ["nvfp4"]
        assert cap["mtp_depths"] == [1, 2, 3, 4, 5]
        assert cap["dflash_block_sizes"] == list(range(2, 9))
    elif arch == MUSE:
        assert cap["kv_cache_dtypes"] == ["bf16", "nvfp4"]
        assert cap["mtp_depths"] == []
        assert cap["dflash_block_sizes"] == list(range(2, 17))
    elif arch == HY:
        assert cap["kv_cache_dtypes"] == ["bf16", "fp8"]
        assert cap["mtp_depths"] == []
        assert cap["dflash_block_sizes"] == []
    else:
        assert cap["kv_cache_dtypes"] == ["bf16"]
        assert cap["mtp_depths"] == []
        assert cap["dflash_block_sizes"] == []
    assert capabilities(_model(arch), {})["dflash_block_sizes"] == []

    cold = _argv(arch, mode="cold", prompt_len=max_prompt)
    assert cold[cold.index("--mode") + 1] == "cold"
    assert cold[cold.index("--cold-lens") + 1] == str(max_prompt)
    with pytest.raises(ValueError):
        _argv(arch, mode="cold", prompt_len=max_context)
    args = _argv(arch, batch_size=max_batch)
    assert args[0] == str(_BIN)
    assert args[args.index("--model") + 1] == _model(arch)["path"]
    assert "--json" in args and "--dry-run" not in args and "--other" not in args
    assert args[args.index("--mode") + 1] == "decode"
    assert args[args.index("--batches") + 1] == str(max_batch)
    assert args[args.index("--prompt-len") + 1] == "4096"
    assert args[args.index("--decode-steps") + 1] == "64"
    assert args[args.index("--kv-cache-dtype") + 1] == dtype
    if draft:
        spec = _argv(arch, mode="dflash", draft_id=draft)
        assert spec[spec.index("--dflash-model") + 1] == _DRAFTS[draft]["path"]
        assert spec[spec.index("--dflash-block-size") + 1] == ("8" if arch == QWEN else "16")
        custom_block = _argv(arch, mode="dflash", draft_id=draft, dflash_block_size=4)
        assert custom_block[custom_block.index("--dflash-block-size") + 1] == "4"
    if arch == QWEN:
        mtp = _argv(arch, mode="mtp")
        assert mtp[mtp.index("--mtp-depth") + 1] == "3"
        assert "--dflash-model" not in mtp
        mtp5 = _argv(arch, mode="mtp", mtp_depth=5)
        assert mtp5[mtp5.index("--mtp-depth") + 1] == "5"
    if arch == MUSE:
        nvfp4 = _argv(arch, kv_cache_dtype="nvfp4")
        assert nvfp4[nvfp4.index("--kv-cache-dtype") + 1] == "nvfp4"
    if arch == HY:
        assert "--dflash-model" not in _argv(arch, mode="dfly2")
        bf16 = _argv(arch, kv_cache_dtype="bf16")
        assert bf16[bf16.index("--kv-cache-dtype") + 1] == "bf16"


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "cold", "batch_size": 2},
        {"mode": "decode --dry-run"},
        {"mode": "decode", "draft_id": "q"},
        {"mode": "dflash", "draft_id": "../q"},
        {"mode": "dflash", "draft_id": "m"},
        {"mode": "dflash"},
        {"arch": MUSE, "mode": "mtp"},
        {"arch": QWEN, "mode": "dfly2"},
        {"arch": HY, "batch_size": 64},
        {"arch": GPTOSS, "prompt_len": 131072},
        {"prompt_len": 524288, "batch_size": 2},
        {"prompt_len": 0},
        {"batch_size": True},
        {"decode_steps": 1},
        {"decode_steps": 513},
        {"kv_cache_dtype": "fp8"},
        {"arch": HY, "kv_cache_dtype": "nvfp4"},
        {"mode": "decode", "mtp_depth": 3},
        {"mode": "mtp", "mtp_depth": 0},
        {"mode": "mtp", "mtp_depth": 6},
        {"mode": "mtp", "mtp_depth": True},
        {"mode": "decode", "dflash_block_size": 4},
        {"mode": "dflash", "draft_id": "q", "dflash_block_size": 1},
        {"mode": "dflash", "draft_id": "q", "dflash_block_size": 9},
        {"arch": MUSE, "mode": "dflash", "draft_id": "m", "dflash_block_size": 17},
        {"mode": "dflash", "draft_id": "q", "dflash_block_size": True},
    ],
)
def test_reject_unsupported_scenarios(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _argv(**options)


@pytest.mark.parametrize("arch,limit", [(QWEN, 1048576), (GPTOSS, 131072)])
def test_decode_reserves_output_space(arch: str, limit: int) -> None:
    args = _argv(arch, prompt_len=limit - 512, decode_steps=512)
    assert args[args.index("--prompt-len") + 1] == str(limit - 512)
    with pytest.raises(ValueError):
        _argv(arch, prompt_len=limit - 1, decode_steps=2)


@pytest.mark.parametrize("changes", [{"dry_run": True}, {"available": False}])
def test_reject_non_runnable_models(changes: dict[str, bool]) -> None:
    with pytest.raises(ValueError):
        make_argv(
            _BIN,
            _model() | changes,
            _DRAFTS,
            prompt_len=128,
            decode_steps=64,
            batch_size=1,
            mode="decode",
        )


def _decode_report() -> dict[str, Any]:
    return {
        "model": "/private/checkpoint",
        "dry_run": False,
        "kv_cache_dtype": "nvfp4",
        "mode": "decode",
        "mtp_depth": 0,
        "prompt_len": 4096,
        "decode_steps": 64,
        "decode_sweep": [
            {
                "batch_size": 2,
                "simulated": False,
                "decode_steps": 64,
                "total_decode_tokens": 128,
                "decode_tok_s": 200,
                "tokens_per_sec": 160,
                "per_req_tok_s": 80,
                "ttft_ms": 170,
                "ttft_p50_ms": 170,
                "ttft_p95_ms": 180,
                "ttft_p99_ms": 181,
                "tpot_ms": 10,
                "tpot_p50_ms": 10,
                "tpot_p95_ms": 11,
                "tpot_p99_ms": 12,
                "wall_ms": 800,
                "mtp_drafted": 0,
                "mtp_accepted": 0,
                "mtp_accept_rate": 0.0,
                "output_ids_fnv1a64": ["000000001234abcd", "00000123456789ab"],
            }
        ],
    }


def _parse(report: dict[str, Any], mode: str = "decode") -> dict[str, float]:
    return parse_report(
        json.dumps(report).encode(),
        prompt_len=4096,
        batch_size=2,
        decode_steps=64,
        mode=mode,
        kv_cache_dtype="nvfp4",
    )


def test_distinct_throughput_measures_and_draft_coverage() -> None:
    report = _decode_report()
    metrics = _parse(report)
    assert metrics["decode_tps"] == 200
    assert metrics["throughput_tps"] == 160
    assert metrics["per_request_tps"] == 80
    assert metrics["ttft_p95_ms"] == 180
    assert metrics["tpot_p99_ms"] == 12
    assert metrics["wall_ms"] == 800
    assert metrics["total_decode_tokens"] == 128
    assert "accept_rate" not in metrics
    assert all(type(value) in (int, float) for value in metrics.values())
    assert "accept_rate" not in _parse(report, mode="dfly2")
    report["mtp_depth"] = 3
    report["decode_sweep"][0].update(mtp_drafted=100, mtp_accepted=75, mtp_accept_rate=0.75)
    assert _parse(report, mode="mtp")["accept_rate"] == 0.75
    report["mtp_depth"] = 5
    assert (
        parse_report(
            json.dumps(report).encode(),
            prompt_len=4096,
            batch_size=2,
            decode_steps=64,
            mode="mtp",
            kv_cache_dtype="nvfp4",
            mtp_depth=5,
        )["accept_rate"]
        == 0.75
    )
    with pytest.raises(ValueError):
        parse_report(
            json.dumps(report).encode(),
            prompt_len=4096,
            batch_size=2,
            decode_steps=64,
            mode="mtp",
            kv_cache_dtype="nvfp4",
            mtp_depth=4,
        )
    report.update(mtp_depth=0, dflash_model="/private/draft", dflash_block_size=8)
    assert _parse(report, mode="dflash")["accept_rate"] == 0.75
    assert (
        parse_report(
            json.dumps(report).encode(),
            prompt_len=4096,
            batch_size=2,
            decode_steps=64,
            mode="dflash",
            kv_cache_dtype="nvfp4",
            dflash_block_size=8,
        )["accept_rate"]
        == 0.75
    )
    with pytest.raises(ValueError):
        parse_report(
            json.dumps(report).encode(),
            prompt_len=4096,
            batch_size=2,
            decode_steps=64,
            mode="dflash",
            kv_cache_dtype="nvfp4",
            dflash_block_size=4,
        )


def test_output_fingerprints_preserve_lane_order_and_validate_shape() -> None:
    report = _decode_report()
    raw = json.dumps(report).encode()
    assert read_fingerprints(raw, 2) == ("000000001234abcd", "00000123456789ab")
    with pytest.raises(ValueError):
        read_fingerprints(raw, 1)
    hashes = report["decode_sweep"][0]["output_ids_fnv1a64"]
    for invalid in ("ABCDEF1234567890", "1234", "0123456789abcdef0", "g" * 16, None):
        hashes[1] = invalid
        with pytest.raises(ValueError):
            read_fingerprints(json.dumps(report).encode(), 2)


def test_cold_prefill_uses_reported_throughput() -> None:
    row = {
        "prompt_tokens": 4096,
        "recompute_tokens": 4096,
        "tokens_per_sec": 8192,
        "ttft_ms": 500,
        "simulated": False,
    }
    report = {
        "mode": "cold",
        "kv_cache_dtype": "nvfp4",
        "dry_run": False,
        "mtp_depth": 0,
        "cold_prefill": [row],
    }
    metrics = parse_report(
        json.dumps(report).encode(),
        mode="cold",
        prompt_len=4096,
        batch_size=1,
        decode_steps=64,
        kv_cache_dtype="nvfp4",
    )
    assert metrics["prefill_tps"] == 8192
    assert metrics["ttft_ms"] == 500
    assert "decode_tps" not in metrics


@pytest.mark.parametrize("raw", [b"", b"{", b"null", b"[]", b'{"error":"unavailable"}'])
def test_missing_benchmark_report(raw: bytes) -> None:
    with pytest.raises(ValueError):
        parse_report(
            raw,
            mode="decode",
            prompt_len=4096,
            batch_size=2,
            decode_steps=64,
            kv_cache_dtype="nvfp4",
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"dry_run": True},
        {"kv_cache_dtype": "fp8"},
        {"mode": "cold"},
        {"prompt_len": 128},
        {"decode_sweep": []},
        {"decode_sweep": [None]},
    ],
)
def test_reject_unrelated_reports(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _parse(_decode_report() | changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"simulated": True},
        {"batch_size": 4},
        {"decode_steps": 32},
        {"ttft_ms": float("inf")},
        {"decode_tok_s": float("nan")},
        {"wall_ms": -1},
        {"tokens_per_sec": True},
        {"total_decode_tokens": 0},
        {"total_decode_tokens": 129},
        {"mtp_drafted": 2, "mtp_accepted": 3},
    ],
)
def test_reject_invalid_measurements(changes: dict[str, Any]) -> None:
    report = _decode_report()
    report["decode_sweep"][0].update(changes)
    with pytest.raises(ValueError):
        _parse(report)
