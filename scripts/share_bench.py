#!/usr/bin/env python3
"""Export selected benchmark metrics for review before sharing."""

import argparse
import json
import math
import re
from pathlib import Path

# Retain only named measurements and fixed public labels. Unknown fields may
# contain credentials, command lines, free text, request IDs or private paths.
METRICS = set(
    """
    dry_run simulated passed overall_pass failed total succeeded duration_ms
    max_tokens synchronized disable_mixed_batch temperature top_k top_p mtp_depth
    concurrency batch_size requests prompt_len decode_steps dflash_block_size
    prompt_tokens base_tokens append_tokens total_prompt_tokens total_completion_tokens
    total_decode_tokens total_tokens_mtp0 total_tokens_mtp3 tokens ar_tokens dflash_tokens
    wall_ms wall_s wall_seconds ar_wall_ms dflash_wall_ms error_rate tok_s
    tokens_per_sec throughput_tok_s aggregate_tok_s decode_tok_s decode_tok_s_per_request
    prefill_tok_s_per_request ar_tok_s df_tok_s dflash_tok_s tok_s_mtp0 tok_s_mtp3
    mean_ttft_ms mean_decode_ms speedup decode_speedup accept_rate mtp_accept_rate
    avg_similarity exact_match_rate tool_parity_rate q4_corruption_detected
    q4_request_errors ref_request_errors total_request_errors greedy_mismatches
    exact_match exact_match_seqs all_exact_match all_greedy_exact leak_clean
    total_requests failed_requests total_wall_ms total_tokens total_tok_s per_req_tok_s
    greedy_lanes stoch_lanes greedy_exact_lanes stoch_valid samples total_tokens_spec
    wall_ms_mtp0 wall_ms_mtp3 wall_ms_spec tok_s_spec drafted accepted rejected
    mtp_drafted mtp_accepted mtp_rejected leaked_pages leaked_state_slots leaked_sessions
    count mean min max p50 p95 p99
""".split()
)
SECTIONS = set(
    """
    bench summary throughput q4 ref soak soak_metrics leak_check
    cold_prefill incremental_prefill decode_sweep ar_decode_sweep dflash_sweep
    text_decode_sweep entries ar spec latency_summary leak_summary mtp_summary multimodal_cases
    ttft_ms tpot_ms e2e_ms
""".split()
)
LABELS = {
    "kind": {"ar", "df"},
    "mode": {
        "cold",
        "incremental",
        "decode",
        "all",
        "mtp-real",
        "dflash-real",
        "muse",
        "hy41",
        "hybrid-spec",
        "multi-concurrency-soak",
        "mixed-temp",
    },
    "sampling": {"greedy", "stoch"},
    "verdict": {"LEAK_CLEAN", "LEAK_DETECTED", "SKIPPED"},
}


def select_metrics(obj):
    """Keep aggregate rows, excluding arbitrary arrays and all per-request content."""
    if isinstance(obj, list):
        return [row for item in obj if isinstance(item, dict) and (row := select_metrics(item))]
    if not isinstance(obj, dict):
        return {}
    result = {}
    for key, value in obj.items():
        if key in METRICS or key in {"ttft_ms", "tpot_ms", "e2e_ms"}:
            if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
                result[key] = value
        if isinstance(value, str) and value in LABELS.get(key, ()):
            result[key] = value
        if key in SECTIONS or re.fullmatch(r"B[1-9][0-9]{0,3}", key):
            if nested := select_metrics(value):
                result[key] = nested
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract aggregate metrics from q4_bench, concurrency, parity or soak JSON. "
        "Review the result before sharing. Keep the original for regression tests."
    )
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "output", type=Path, help="New JSON file. Existing files are never replaced."
    )
    args = parser.parse_args(argv)
    try:
        public = select_metrics(json.loads(args.report.read_text(encoding="utf-8")))
        if not public:
            parser.error("No supported metrics found")
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(public, f, indent=2, allow_nan=False)
            f.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
