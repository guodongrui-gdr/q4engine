# Offline Regression Comparison for `q4_bench`

`scripts/compare_bench.py` reads existing `q4_bench --json` reports using only the Python 3 standard library. It never starts the engine, probes the GPU, or connects to a server. See [Inference Optimization and Reproduction Guide](INFERENCE_OPTIMIZATION.md) for collection conditions and exclusive-window requirements.

## Usage

Pass the baseline and candidate as the two positional arguments. Each argument may be either a single JSON file or a directory containing repeated runs of the same configuration. Directories read only immediate `*.json` children, each containing one complete report. Write summary output outside the input directories.

```bash
python3 scripts/compare_bench.py .local/base.json .local/candidate.json

python3 scripts/compare_bench.py .local/base/ .local/candidate/ \
  --min-samples 3 --json > .local/comparison.json
```

| Exit Code | JSON `status` | Meaning |
|---|---|---|
| 0 | `pass` | All checked metrics stayed within tolerance (exact ties pass) |
| 1 | `regression` | At least one metric in at least one scenario regressed beyond tolerance |
| 2 | `invalid` | Missing, incomparable, failed-correctness, or unsupported reports (CLI syntax errors go to stderr via `argparse`) |

## Sharing aggregate metrics

Keep the raw JSON for comparisons. It can contain model paths, internal endpoints, command lines, request data or Git identifiers. Export a separate file for review with the [summary script](../scripts/share_bench.py).

```bash
python3 scripts/share_bench.py .local/raw.json .local/public.json
```

The script selects recognized numeric measurements, flags and fixed labels from native, concurrency, parity and soak reports. It skips unknown fields and refuses to overwrite existing files. Review the output before sharing. A summary lacks the configuration and output data needed for a regression check.

## Matching and Rules

Both sides must share the same mode, scenarios, and repeat count. The script validates metadata fields including model, prompt length or preset, speculative depth, draft model and block size, sampling parameters, seed, warmup, memory configuration, and stage-profiling flags. A field present on only one side causes rejection. The script cannot verify metadata absent from both reports. Prefer the same benchmark binary version and record weight revision, build flags, hardware state, launch arguments, and environment variables separately.

| Mode | Matching Key | Compared Metrics |
|---|---|---|
| `cold`, `incremental` | Scenario name, input or append length, recomputed tokens (incremental also checks matched tokens and hit type) | Prefill throughput, TTFT |
| `decode` | Batch size, output length cap | Aggregate throughput, TTFT, post-TTFT throughput, TPOT |
| `all` | All three groups above must be present | Compared group by group |
| `mtp-real`, `dflash-real` | Batch size, prompt label, output length cap, repeat index | Aggregate throughput, mean TTFT, and per-request post-TTFT throughput for both AR and speculative (MTP / DFlash2) phases |
| `muse` | Prefill, AR, and DFlash2 matched separately (DFlash2 distinguishes greedy vs. sampled) | Prefill throughput and TTFT; AR aggregate throughput and TTFT/TPOT; DFlash2 aggregate throughput |

To distinguish different weight revisions under the same path, set `Q4_KV_MODEL_REVISION` during collection; the script checks both `kv_model_revision` and `warmup_steps` in the report. Muse reports also record `prompt_ids_fnv1a64` per stream in each batch. Only synthetic prompts record `prompt_len`; input digests pinpoint encoding or fallback changes for real prompts.

Configurable incremental prefill reports (`--inc-cases` or `--inc-history-lens`/`--inc-append-lens`) record `inc_cases_configured` and are compared on that field. When incremental scenarios cannot fit in the configured KV pool, `q4_bench` records them in `skipped_incremental_prefill`; the script validates each skipped entry, rejects duplicates or entries that also appear in `incremental_prefill`, and requires both baseline and candidate reports to skip the exact same incremental scenarios.

Both real-prompt modes emit `mode=mtp-real` and are distinguished by `requested_mode`. For each scenario, the script verifies that `repeat_index` values inside each report are contiguous/complete before pooling runs from a directory. Single-token outputs skip post-TTFT metrics. Simulated results, invalid metrics, missing or duplicate scenarios, and mismatched valid-metric sets are rejected. Muse allows both sides to explicitly skip identical prefill scenarios. Uncovered modes (`hybrid-spec`, `mixed-temp`, `multi-concurrency-soak`, `hy41`, and `gptoss`) exit with code 2.

The script checks `output_ids_fnv1a64` on every greedy request across all repeats and both binaries, and checks the report's speculative token-by-token verification flags. Real-prompt reports collected with `--allow-tie-mismatch` are rejected. Mixed-temperature batches enforce exact matches on even-indexed greedy streams only. Digests locate divergences; pre-release validation still requires raw token-for-token checks, random-sampling distribution checks, resource checks, and offline SASS inspection.

Each metric compares medians independently with `change_pct = 100 × (candidate − baseline) / baseline`. Lower throughput and higher latency count as regressions. `--min-samples` defaults to `1`; `--throughput-drop-pct` and `--latency-rise-pct` both default to `0`. Non-zero tolerances help triage measurement noise, though repository acceptance requires matched re-measurements showing a net win on the target scenario with zero regression elsewhere.
