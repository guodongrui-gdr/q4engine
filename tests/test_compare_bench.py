"""Offline regression checks with synthetic excerpts of q4_bench JSON."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_bench.py"
HASH = "1234567890abcdef"
OTHER = "1111111111111111"


def compare(tmp_path, left, right, *args):
    def write(name, data):
        path = tmp_path / name
        if isinstance(data, list):
            path.mkdir()
            for i, report in enumerate(data):
                (path / f"{i}.json").write_text(json.dumps(report))
        else:
            path.write_text(json.dumps(data))
        return path

    cmd = [sys.executable, str(SCRIPT), str(write("old", left)), str(write("new", right)),
           "--json", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    assert not proc.stderr, proc.stderr
    return proc.returncode, json.loads(proc.stdout)


def decode(speed=100):
    return dict(mode="decode", model="qwen4", dry_run=False, mtp_depth=0, prompt_len=128,
                decode_sweep=[dict(batch_size=1, decode_steps=64, total_decode_tokens=64,
                                   tokens_per_sec=speed, decode_tok_s=105, ttft_ms=10,
                                   tpot_ms=9.5, simulated=False, output_ids_fnv1a64=[HASH])])


def speculative():
    timing = dict(mean_ttft_ms=20, decode_tok_s_per_request=100,
                  decode_output_tokens=126, output_ids_fnv1a64=[HASH, OTHER])
    return dict(mode="mtp-real", requested_mode="dflash-real", mtp_depth=0, repeat=3,
                dry_run=False, allow_tie_mismatch=False, temperature=0, top_p=1, top_k=-1,
                decode_steps=64, dflash_model="draft", dflash_block_size=8,
                passed=True, all_exact_match=True, prompts=[dict(name="p", prompt_tokens=30)],
                entries=[dict(batch_size=2, decode_steps=64, repeat_index=i, label="mixed_B2",
                              ar=deepcopy(timing), spec=deepcopy(timing),
                              total_tokens_mtp0=128, total_tokens_mtp3=128, tok_s_mtp0=100,
                              tok_s_mtp3=speed, exact_match=True, exact_match_seqs=2, total_seqs=2,
                              passed=True, simulated=False) for i, speed in enumerate([200, 201, 500])])


def test_throughput_and_latency_have_opposite_directions(tmp_path):
    new = decode(97)
    new["decode_sweep"][0].update(ttft_ms=10.5, tpot_ms=9)
    code, out = compare(tmp_path, decode(), new, "--latency-rise-pct", "5")
    assert code == 1 and out["status"] == "regression" and out["regressions"] == 1
    assert out["rows"][0]["metrics"]["tokens_per_sec"]["change_pct"] == -3


def test_median_over_independent_reports(tmp_path):
    code, out = compare(tmp_path, [decode(50), decode(100), decode(300)],
                        [decode(99)] * 3, "--min-samples", "3", "--throughput-drop-pct", "1")
    assert code == 0 and out["rows"][0]["metrics"]["tokens_per_sec"]["baseline"] == 100


def test_minimum_sample_count(tmp_path):
    assert compare(tmp_path, decode(), decode(), "--min-samples", "2")[0] == 2


def test_unequal_sample_counts(tmp_path):
    assert compare(tmp_path, [decode(), decode()], [decode()])[0] == 2


def test_first_token_only_has_no_decode_window(tmp_path):
    base = decode()
    base["decode_sweep"][0].update(decode_steps=1, total_decode_tokens=1, decode_tok_s=0, tpot_ms=0)
    code, out = compare(tmp_path, base, base)
    assert code == 0 and set(out["rows"][0]["metrics"]) == {"tokens_per_sec", "ttft_ms"}


def test_reordered_repetitions_use_median_per_phase(tmp_path):
    new = speculative()
    new["entries"].reverse()
    new["entries"][1]["tok_s_mtp3"] = 180
    code, out = compare(tmp_path, speculative(), new)
    assert code == 1 and out["rows"][0]["samples"] == 3
    assert out["rows"][0]["metrics"]["tok_s_mtp3"]["candidate"] == 200


@pytest.mark.parametrize("change", [
    lambda r: r.update(dry_run=True),
    lambda r: r.update(mtp_depth=3),
    lambda r: r.update(prompt_len=65536),
    lambda r: r.update(kv_model_revision="revision-2"),
    lambda r: r.update(warmup_steps=42),
    lambda r: r.pop("model"),
    lambda r: r["decode_sweep"].clear(),
    lambda r: r["decode_sweep"][0].update(batch_size=2, output_ids_fnv1a64=[HASH, HASH]),
    lambda r: r["decode_sweep"][0].update(output_ids_fnv1a64=[OTHER]),
    lambda r: r["decode_sweep"][0].update(output_ids_fnv1a64=["cbf29ce484222325"]),
    lambda r: r["decode_sweep"][0].update(tokens_per_sec=float("nan")),
    lambda r: r["decode_sweep"][0].update(ttft_ms=0),
])
def test_incomparable_decode_is_invalid(tmp_path, change):
    new = decode()
    change(new)
    code, out = compare(tmp_path, decode(), new)
    assert code == 2 and out["status"] == "invalid"


@pytest.mark.parametrize("change", [
    lambda r: r["entries"].pop(),
    lambda r: r["entries"][1].update(repeat_index=0),
    lambda r: r["entries"][0].update(exact_match=False),
    lambda r: r["entries"][0].update(passed=False),
    lambda r: r.update(allow_tie_mismatch=True),
    lambda r: r.update(dflash_block_size=16),
    lambda r: r.update(requested_mode="mtp-real"),
])
def test_speculative_rejects_missing_or_invalid_samples(tmp_path, change):
    new = speculative()
    change(new)
    code, out = compare(tmp_path, speculative(), new)
    assert code == 2 and out["status"] == "invalid"


@pytest.mark.parametrize("bad_fields", [
    dict(top_p=0), dict(top_p=1.01), dict(top_k=-2), dict(mixed_temperature=True),
    dict(prompts=[{}]), dict(unused=float("inf")),
])
def test_matching_invalid_configurations_are_rejected(tmp_path, bad_fields):
    report = speculative()
    report.update(bad_fields)
    assert compare(tmp_path, report, report)[0] == 2


@pytest.mark.parametrize("lane,expected", [(0, 2), (1, 0)])
def test_mixed_temperature_only_checks_greedy_hashes(tmp_path, lane, expected):
    base = speculative()
    base.update(mixed_temperature=True, temperature=1, all_exact_match=False)
    for row in base["entries"]:
        row.update(greedy_exact_match_seqs=1, greedy_total_seqs=1,
                   exact_match=False, exact_match_seqs=1)
    new = deepcopy(base)
    new["entries"][0]["spec"]["output_ids_fnv1a64"][lane] = "cccccccccccccccc"
    assert compare(tmp_path, base, new)[0] == expected


def test_prefill_shapes_match_independent_of_row_order(tmp_path):
    base = decode()
    base.update(mode="all", cold_prefill=[
        dict(name=str(n), prompt_tokens=n, recompute_tokens=n, tokens_per_sec=1000,
             ttft_ms=n, simulated=False) for n in [4096, 32768]
    ], incremental_prefill=[
        dict(name="32K+512", base_tokens=32768, append_tokens=512, matched_tokens=32768,
             recompute_tokens=512, prefix_match_kind="resident", tokens_per_sec=1000,
             ttft_ms=512, simulated=False)
    ])
    new = deepcopy(base)
    new["cold_prefill"].reverse()
    assert compare(tmp_path, base, new)[0] == 0
    new["incremental_prefill"][0]["matched_tokens"] = 0
    assert compare(tmp_path, base, new)[0] == 2


def test_muse_greedy_output_must_match_its_ar_baseline(tmp_path):
    base = dict(mode="muse", model="muse", passed=True, all_greedy_exact=True,
                dflash_model="draft", dflash_block_size=16, temperature=0, top_p=1,
                top_k=-1, dry_run=False, decode_steps=64, ar_decode_sweep=decode()["decode_sweep"],
                cold_prefill=[], incremental_prefill=[], dflash_sweep=[
                    dict(batch_size=1, sampling="greedy", decode_steps=64, dflash_tokens=64,
                         dflash_tok_s=400, total_seqs=1, exact_match_seqs=1, passed=True,
                         simulated=False, output_ids_fnv1a64=[OTHER])
                ])
    assert compare(tmp_path, base, base)[0] == 2
    base["dflash_sweep"][0]["output_ids_fnv1a64"] = [HASH]
    assert compare(tmp_path, base, base)[0] == 0
    base["ar_decode_sweep"][0]["prompt_ids_fnv1a64"] = [HASH]
    assert compare(tmp_path, base, base)[0] == 0
    different_input = deepcopy(base)
    different_input["ar_decode_sweep"][0]["prompt_ids_fnv1a64"] = [OTHER]
    assert compare(tmp_path, base, different_input)[0] == 2
    base["dflash_sweep"].clear()
    assert compare(tmp_path, base, base)[0] == 2
