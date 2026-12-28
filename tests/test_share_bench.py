"""Offline tests for benchmark summary exports."""

import json

import pytest

from scripts.share_bench import main, select_metrics


def test_private_fields_do_not_survive(tmp_path):
    source = tmp_path / "raw.json"
    dest = tmp_path / "public.json"
    source.write_text(
        json.dumps(
            {
                "model": "/private/checkpoint",
                "server_args": ["--api-key", "private-value"],
                "git_sha": "private-id",
                "q4_url": "https://private.example.invalid",
                "kind": "df",
                "bench": [
                    {
                        "concurrency": 2,
                        "tok_s": 1.75,
                        "requests": 8,
                        "rounds": [{"requests": [{"prompt": "private prompt"}]}],
                    }
                ],
                "private-key": 12,
                "tasks": ["private text"],
                "temperature": "private value",
                "ttft_ms": {"p99": 19, "private-label": 3},
            }
        )
    )
    main([str(source), str(dest)])
    assert json.loads(dest.read_text()) == {
        "kind": "df",
        "bench": [{"concurrency": 2, "tok_s": 1.75, "requests": 8}],
        "ttft_ms": {"p99": 19},
    }
    raw = source.read_bytes()
    with pytest.raises(SystemExit):
        main([str(source), str(source)])
    assert source.read_bytes() == raw


@pytest.mark.parametrize(
    "report",
    [
        {"mode": "hy41", "text_decode_sweep": [{"per_req_tok_s": 9.1}]},
        {"mode": "hybrid-spec", "entries": [{"tok_s_spec": 10}]},
        {"mode": "mixed-temp", "entries": [{"total_tok_s": 23, "stoch_valid": True}]},
        {"mode": "multi-concurrency-soak", "summary": {"failed_requests": 0}},
        {"mode": "decode", "decode_sweep": [{"batch_size": 2, "tokens_per_sec": 430.0}]},
        {
            "soak": {
                "soak_metrics": {"throughput_tok_s": 53.2},
                "leak_check": {"verdict": "LEAK_CLEAN"},
            }
        },
        {
            "summary": {"exact_match_rate": 1},
            "throughput": {"q4": {"B4": {"ttft_ms": {"p95": 12}}}},
        },
        [{"concurrency": 4, "ar_tok_s": 23, "df_tok_s": 24, "greedy_mismatches": 0}],
    ],
)
def test_aggregate_report_shapes(report):
    assert select_metrics(report) == report


def test_unrecognized_data_is_rejected(tmp_path):
    source = tmp_path / "raw.json"
    dest = tmp_path / "public.json"
    for raw in ('{"model": "private"}', '{"requests": [123, 456]}', "not json"):
        source.write_text(raw)
        with pytest.raises(SystemExit):
            main([str(source), str(dest)])
        assert not dest.exists()
