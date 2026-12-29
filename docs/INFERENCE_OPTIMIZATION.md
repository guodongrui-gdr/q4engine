# Inference settings and benchmarks

Use the [build instructions](../README.md) and [model setup guide](MODEL_SETUP.md) before running the examples. Keep model directories read-only. Use an authorized idle GPU and run one GPU command at a time. The GPU lock serializes cooperating processes.

## Qwen4 Decode and speculative verification

Set `Q4_MODEL_DIR` to the Qwen4 target. Set `Q4_DFLASH_MODEL_DIR` only for DFlash2. Start with standard autoregressive decoding (AR), which generates one token per target step. The examples below use Bash.

```bash
export Q4_MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8
unset Q4_DFLASH_MODEL_DIR
bench=(flock /tmp/q4_gpu.lock ./build/q4_bench --json)
qwen=(--model "$Q4_MODEL_DIR")
"${bench[@]}" "${qwen[@]}" --mode decode --mtp-depth 0 --prompt-len 128 \
  --batches 1,2,4,6,8,16,32 --decode-steps 192
"${bench[@]}" "${qwen[@]}" --mode decode --mtp-depth 0 --prompt-len 65536 \
  --batches 1 --decode-steps 384
"${bench[@]}" "${qwen[@]}" --mode decode --mtp-depth 0 --prompt-len 1048512 \
  --max-kv-pages 512 --batches 1 --decode-steps 64
"${bench[@]}" "${qwen[@]}" --mode mtp-real --mtp-depth 3 --temperature 0 \
  --batches 1,2,4,8 --decode-steps 64 --seed 42 --repeat 2 --warmup 1

export Q4_DFLASH_MODEL_DIR=/path/to/Qwen4-35B-A3B-Dflash2
df=("${qwen[@]}" --mode dflash-real --dflash-model "$Q4_DFLASH_MODEL_DIR" \
    --dflash-block-size 8 --seed 42 --repeat 3 --warmup 1)
"${bench[@]}" "${df[@]}" --temperature 0 --batches 1 --decode-steps 64
"${bench[@]}" "${df[@]}" --temperature 0 --batches 1 --decode-steps 256
"${bench[@]}" "${df[@]}" --temperature 0 --batches 2,4,8 --decode-steps 64
"${bench[@]}" "${df[@]}" --temperature 1 --top-k 20 --top-p 0.95 \
  --batches 4,8 --decode-steps 64
"${bench[@]}" "${df[@]}" --temperature 1 --top-k 20 --top-p 0.95 \
  --batches 4,8 --decode-steps 64 --mixed-temperature
```

For `mtp-real` and `dflash-real`, `--warmup N` runs `N` full-length warmup trials per batch shape and decoding mode. Use `--warmup 0 --warmup-steps 0` for a cold start. The benchmark retains each trial specified by `--repeat`. With `--seed N`, request `i` uses seed `N+i` on every repetition.

For mixed-temperature DFlash2, even request indices decode greedily and odd indices sample at the configured temperature. Check that `greedy_exact_match_seqs` equals `greedy_total_seqs`. Compare full token arrays when testing greedy output. Sampled paths can consume different numbers of random draws, so matching tokens for a fixed seed cannot establish distributional equivalence.

## Reading the metrics

Time to first token (TTFT) includes prompt processing. Use the same prompt length, batch size, output limits and stopping rules when comparing throughput.

- `--mode decode` reports aggregate throughput after TTFT in `decode_tok_s`.
- `--mode dflash-real` measures AR and speculative decoding on the same prompts. `tok_s_mtp0` and `tok_s_mtp3` include TTFT and report AR and speculative throughput respectively. Read `requested_mode` to identify the speculative method.
- In the `ar` and `spec` summaries, `decode_tok_s_per_request` divides total tokens after the first by total Decode time after TTFT. Single-token outputs contribute no Decode sample.
- The [Muse benchmark](MUSE_GLIMMER_SM120.md) reports throughput including TTFT in `ar_decode_sweep[].tokens_per_sec`.
- Server benchmarks measure TTFT from request dispatch to the first nonempty content chunk. Batch throughput divides emitted tokens by the time from the earliest request start to the last response completion.

## Concurrent requests

The concurrency script starts its own server, checks GPU occupancy and takes the GPU lock. Run it only during an exclusive idle window. It inherits `CUDA_VISIBLE_DEVICES` and checks the first selected device. Prefer a GPU UUID when device numbering differs between CUDA and `nvidia-smi`. An empty selection disables the benchmark. Set `Q4_GPU_LOCK` or `Q4_LOCK_DIR` consistently across processes. The explicit lock path takes precedence, with `/tmp/q4_gpu.lock` as the default. Set both Qwen4 model variables as above and choose unused output directories under `.local/`.

```bash
python3 scripts/bench_qwen4_concurrency.py --output-dir .local/qwen4-continuous
python3 scripts/bench_qwen4_concurrency.py --synchronized --output-dir .local/qwen4-synchronized
```

The default mode fills each slot as a request finishes. Synchronized mode sends groups of requests over pre-opened connections. The server may still schedule different batches. Inspect `summary.json` for throughput, request counts, verification steps and greedy mismatches. Use `ar.json` and `df.json` for per-trial counters and finish reasons.

## HTTP and long-context checks

Start a local server with the same Qwen4 model variables.

```bash
flock /tmp/q4_gpu.lock ./build/q4_serve --host 127.0.0.1 --port 30099 \
  --model "${Q4_MODEL_DIR:-/path/to/Qwen4-35B-A3B-FP8}" --mtp-depth 0 \
  --max-batch-size 32 --max-kv-pages 512 --max-resident-states 64 \
  --dflash-model "${Q4_DFLASH_MODEL_DIR:-/path/to/Qwen4-35B-A3B-Dflash2}" --dflash-block-size 8
```

Run the client in another terminal while the server holds the GPU lock.

```bash
python3 scripts/prod_soak_test.py --url http://127.0.0.1:30099 \
  --skip-chaos --check-openai-ext --check-mixed-interference --long-context \
  --soak-concurrency 8 --soak-requests 100
```

## Qwen4 implementation

- The engine captures draft features separately for each sequence within the 2,048-token draft window. Each sampled request uses its own temperature, top-p and random generator state.
- Greedy verification uses the AR batch's accumulation order across dense projections, MoE, QSA and PLE. The engine commits the shortest accepted prefix across active requests, excluding padding and respecting stop strings and output limits.
- Sampled verification uses the primary BF16 `lm_head`. With `Q4_DFLASH_TREE=3`, the engine chooses tree verification before drawing a proposal to avoid selection bias. Switching to linear drafting or AR invalidates secondary branches and routing scores.
- Draft probability intervals use a `2^-24` grid so their widths are exact in FP32. Target probabilities retain their precision.
- On a full prompt cache hit, the engine can recompute logits from a saved BF16 hidden row after checking the session, position and slot. This allows requests to supply fresh seeds and penalties. Discarding a truncated draft suffix preserves the prompt snapshot.
- GDN stores recurrent state in FP32. MoE uses native FP8 E4M3 weights with FP32 block scales. QSA uses NVFP4 for the main cache and FP8 for the index cache.

### Runtime settings

The flags below default to enabled. To test one in isolation, set it to `0` before launching a new process while keeping all other parameters unchanged.

| Environment Variable | Purpose |
| --- | --- |
| `Q4_CACHE_PROMPT_HIDDEN` | Cache the last prompt hidden row at MTP depth 0. When disabled, only the greedy first token can be reused. |
| `Q4_PENALTY_GRAPH` | Allow single-stream penalized decode to reuse logits CUDA Graphs. |
| `Q4_DFLASH_BATCH_STOCH_PREFILL` | Merge prefill across eligible multi-stream sampled requests. |
| `Q4_DFLASH_MIXED_AR` | Reuse AR decode CUDA Graphs for mixed-temperature batches (requires CUDA Graphs and mixed-temperature batching). |
| `Q4_DFLASH_GREEDY_BATCH_GATE` | Gate drafting and verification on predicted gain for greedy batches. |
| `Q4_DFLASH_STOCH_BATCH_GATE` | Gate drafting and verification on predicted gain for sampled batches. |
| `Q4_HY41_BATCH_PREFILL` | Batch eligible Hy4.1 prefill items in a single scheduler step (default enabled; set to `0`, `false`, or `off` to disable). |
| `Q4_HY41_ADAPTIVE_DFLY2` | Enable adaptive Hy4.1 DFly2.1 verification width adjustment (default enabled; set to `0`, `false`, or `off` to disable). |
| `Q4_HY41_MIXED_BATCH` | Piggyback eligible autoregressive decode items into Hy4.1 prefill batches (default enabled; set to `0`, `false`, or `off` to disable). |
| `Q4_QWEN4_MIXED_FOLD_N1` | Fold 1-token warm prefix-hit prefill items into Qwen4 decode CUDA Graphs (default enabled; set to `0` to disable). |
| `Q4_QSA_TOPK_SPLIT_CTA` | Use 3-stage PDL (programmatic dependent launch) split-CTA Top-512 selection for Qwen4 long contexts `>= 256K` (default enabled; set to `0` to disable). |
| `Q4_MUSE_MIXED_TOPK` | Enable stochastic sampled requests in Muse mixed prefill+decode batches (default enabled; set to `0` to disable). |

Tuning controls for Qwen4 DFlash2 and Hy4.1 IndexPool:

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `Q4_DFLASH_STOCH_GATE_MODE` | `b3` | Stochastic batch fallback gate mode: `legacy` (`0`) or `b3` / `include_b3` (`1`). Retired `cost` / `cost_aware` (`2`) values fall back to `b3`. |
| `Q4_DFLASH_STOCH_GATE_MIN_B` | `3` (`4` in `legacy`) | Minimum batch size for stochastic batch gating; accepts integers in `[2, 8]`. |
| `Q4_DFLASH_PROBE_INTERVAL` | `8` | Regular decode steps between bypass probes; accepts integers in `[1, 1024]`. |
| `Q4_HY41_INDEXPOOL_SCORE_CAP_MIB` | Adaptive (`32` / `128` MiB) | Explicit cap in MiB for the Hy4.1 IndexPool scoring buffer. When unset, uses `32 MiB` up to 128K context and `128 MiB` above 128K context. |

For custom prefill sweeps in `q4_bench`, pass `--cold-lens <csv>` to override cold prefill prompt lengths (for example, `132096,175104,147456`; supports `K`/`M` suffixes) and `--inc-cases <csv>` to pass explicit `history+append` pairs for incremental prefill (for example, `128K+1K,174080+1K`). `--inc-cases` is mutually exclusive with `--inc-history-lens` and `--inc-append-lens`.

The flags below default to disabled. Benchmark them on your target request distribution before enabling.

| Environment Variable | Scope and Caveats |
| --- | --- |
| `Q4_CACHE_PACKED_HIDDEN=1` | Requires `Q4_CACHE_PROMPT_HIDDEN`. For `<= 8` output rows, caches sampled final rows from batched or mixed prefill when all positive-temperature rows have `top-k` in `2..64`, no `min-p`, and no penalties. Reuse can change subsequent batch shapes. |
| `Q4_DFLASH_B1_SPLIT=1` | For a single stream with a three-token greedy tree, select the alternate branch root by prefix probability. |
| `Q4_AR_VIS_TIER=2` | Adds two intermediate CUDA Graph tiers (visible compressed-block caps of 4,096 and 32,768) between the default short and long tiers. |
