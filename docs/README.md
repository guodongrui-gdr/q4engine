# Q4Engine Documentation

**English** | [Root README](../README.md) | [README (Simplified Chinese)](../README_zh.md)

Welcome to the Q4Engine documentation hub. The engine-level guides below cover architecture, performance tuning, regression tracking, and production operations for running **Qwen4-35B-A3B-FP8**, **Muse-Glimmer-1.5-30B-NVFP4**, **Hy4.1-flash-INT4**, and **gpt-oss-120b** on NVIDIA Blackwell (SM120) GPUs.

> **Note on language:** Top-level repository documents (`README.md`, `CONTRIBUTING.md`, `SECURITY.md`, and this index) are maintained in English. For a Chinese overview, see [README_zh.md](../README_zh.md).

---

## Documentation Index by Audience

### Architecture & Models

| Document | Description |
|---|---|
| [MODEL_SETUP.md](MODEL_SETUP.md) | Checkpoint sources, pinned revisions, file validation and first inference. |
| [ARCHITECTURE_SM120.md](ARCHITECTURE_SM120.md) | Detailed SM120 architecture guide for **Qwen4-35B-A3B-FP8**: layer dimensions, memory layout, GDN/QSA/MoE kernels, CUDA Graph capture, and numerical invariants. |
| [MODEL_EXTENSION_GUIDE.md](MODEL_EXTENSION_GUIDE.md) | 5-layer engine architecture (`apps → models + tokenizer → ops → core`), fast safetensors startup infrastructure, and step-by-step guide to adding new model plugins. |
| [MUSE_GLIMMER_SM120.md](MUSE_GLIMMER_SM120.md) | Architecture, verified NVFP4 math spec, chat/tool templates and CLI/server commands for **Muse-Glimmer-1.5-30B-NVFP4 + DFlash2-16**. |
| [DESIGN_UNIFIED_MIXED_BATCH.md](DESIGN_UNIFIED_MIXED_BATCH.md) | Design document for unified mixed prefill + decode batching in a single forward pass to reduce redundant weight reads. |
| [GPTOSS_SM120.md](GPTOSS_SM120.md) | Architecture, reusable SM120 MXFP4 MoE and routing operators, Harmony chat format, CLI/server commands, and verified measurements for **gpt-oss-120b**. |

### Performance & Benchmarking

| Document | Description |
|---|---|
| [INFERENCE_OPTIMIZATION.md](INFERENCE_OPTIMIZATION.md) | Controlled benchmarking methodology, concurrency sweeps, speculative decoding trade-offs (MTP vs. DFlash2), and tuning checklists. |
| [BENCH_REGRESSION.md](BENCH_REGRESSION.md) | Offline regression comparison guide for `scripts/compare_bench.py` (`q4_bench --json` reports, matching rules, tolerances, and exit codes). |

### Deployment & Operations

| Document | Description |
|---|---|
| [Q4Engine Console](../console/README.md) | Install the local dashboard, connect a server, manage model launches and inspect SQLite or Prometheus history. |
| [PRODUCTION_RUNBOOK.md](PRODUCTION_RUNBOOK.md) | Production deployment and operations manual for `q4_serve`: hardware sizing, VRAM planning, Prometheus/Grafana monitoring, systemd/Docker Compose setup, graceful restarts, and troubleshooting. |
| [Root README — Quick Start & API](../README.md) | CPU-only quick start, GPU build commands, `q4_cli`/`q4_serve`/`q4_bench` usage, OpenAI API examples, and container deployment pointers. |
| [README_zh.md](../README_zh.md) | Full Simplified Chinese overview matching the root English README. |

### Contributing & Security

| Document | Description |
|---|---|
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Development workflow, build/test commands, locking rules, code style, and pull request checklist. |
| [SECURITY.md](../SECURITY.md) | Supported versions, security boundaries (API key auth, read-only model dirs, log redaction), and vulnerability reporting instructions. |

---

## Environment Variables Reference

All model directories are opened strictly **read-only**. CLI flags take precedence over environment variables whenever both are supplied.

| Variable | Scope | Default | Description |
|---|---|---|---|
| `Q4_MODEL_DIR` | `q4_cli`, `q4_serve`, `q4_bench`, CMake | *(required if `--model` omitted)* | Path to a Hugging Face `safetensors` model directory (auto-discovers `*.safetensors` without requiring a weight index). |
| `Q4_DFLASH_MODEL_DIR` | `q4_cli`, `q4_serve`, `q4_bench`, scripts (`bench_qwen4_concurrency.py`) | *(empty)* | Path to the DFlash2 speculative drafter directory (corresponds to `--dflash-model`). |
| `Q4_GPTOSS_MODEL_DIR` | `q4_bench` (`--mode gptoss`) | *(empty)* | Optional path to a local `gpt-oss-120b` directory used when `--model` is omitted. |
| `Q4_MUSE_MODEL_DIR` | CMake optional tests | *(build cache default)* | Path to a local `Muse-Glimmer-1.5-30B-NVFP4` directory used to register model-backed Muse tests when present. |
| `Q4_MUSE_DFLASH2_MODEL_DIR` | CMake optional tests | *(build cache default)* | Path to a local `Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash2-16 drafter directory for model-backed Muse tests. |
| `Q4_HY41_MODEL_DIR` | CMake optional tests | *(build cache default)* | Path to a local `Hy4.1-flash-INT4` directory used to register model-backed Hy4.1 tests when present. |
| `Q4_MUSE_GOLDEN` / `Q4_MUSE_DFLASH2_GOLDEN` | Muse GPU tests | *(unset)* | Optional reference files for main-model and standalone draft comparisons. |
| `Q4_WEIGHTS_INDEX` | `q4_cli`, `q4_serve`, `q4_bench` | *(auto-discover)* | Optional path to a weights index TSV file (`--index`); ignored when omitted or absent in favor of `*.safetensors` discovery. |
| `Q4_HOST` | `q4_serve`, ops manifests (`systemd`) | `127.0.0.1` | Bind host passed to `q4_serve --host` by deployment templates (for Docker Compose port binding, see `Q4_BIND_HOST` in `ops/docker-compose.prod.yml`). |
| `Q4_PORT` | Ops manifests (`Dockerfile`, `systemd`, Compose) | `31004` (`q4_serve` default); `30099` (ops templates) | Listening port passed to `q4_serve --port` and container health checks. |
| `Q4_API_KEY` | `q4_serve`, SDK examples | *(unset — auth disabled)* | Bearer token required for authenticated endpoints (`--api-key`). Only `/health`, `/ping`, `/ready` (`GET`/`HEAD`), and `OPTIONS` preflight bypass auth. |
| `Q4_CORS_ORIGIN` | `q4_serve` | *(disabled when empty)* | Value for `Access-Control-Allow-Origin` (`--cors-origin`). Must not contain CR/LF characters. |
| `Q4_GPU_MEMORY_UTILIZATION` | `q4_serve` | *(disabled)* | Target GPU memory fraction in `[0.10, 0.98]` to auto-size KV cache pages while keeping a safety margin (`--gpu-memory-utilization`). |
| `Q4_L2_KV_CACHE_GB` | `q4_serve` | `0.0` | Host RAM capacity in GiB (`[0.0, 1024.0]`) for the L2 tiered KV/State cache (`--l2-kv-cache-gb`). |
| `Q4_LOG_FORMAT` | `q4_serve` | `text` | Lifecycle and request log format: `text` or `json` (`--log-format`). Structured logs never record API keys, prompts, or outputs. |
| `Q4_BUILD_LOCK` | Shell scripts (`scripts/q4_locks.sh`) | `/tmp/q4_build.lock` | Lock file path used to serialize CMake configure/build commands that write to `build/`. |
| `Q4_GPU_LOCK` | Shell scripts (`scripts/q4_locks.sh`) | `/tmp/q4_gpu.lock` | Lock file path used to serialize GPU tests, benchmarks, and sanitizer runs. |
| `Q4_LOCK_DIR` | Shell scripts (`scripts/q4_locks.sh`) | *(unset)* | Base directory overriding both default lock file paths to `<Q4_LOCK_DIR>/q4_build.lock` and `<Q4_LOCK_DIR>/q4_gpu.lock`. |
| `Q4_DFLASH_STOCH_GATE_MODE` | Qwen4 DFlash2 | `b3` | Stochastic batch fallback gate mode: `legacy` (`0`) or `b3` / `include_b3` (`1`). Retired `cost` / `cost_aware` (`2`) values fall back to `b3`. |
| `Q4_DFLASH_STOCH_GATE_MIN_B` | Qwen4 DFlash2 | `3` (`4` in `legacy`) | Minimum batch size for stochastic batch gating; accepts integers in `[2, 8]`. |
| `Q4_DFLASH_PROBE_INTERVAL` | Qwen4 DFlash2 | `8` | Regular decode steps between bypass probes; accepts integers in `[1, 1024]`. |
| `Q4_HY41_INDEXPOOL_SCORE_CAP_MIB` | Hy4.1 IndexPool | Adaptive (`32` / `128` MiB) | Explicit cap in MiB for the IndexPool scoring buffer; when unset, uses `32 MiB` up to 128K context and `128 MiB` above 128K context. |
| `Q4_HY41_BATCH_PREFILL` | Hy4.1 scheduler | Enabled | Set to `0`, `false`, or `off` to disable batching multiple Hy4.1 prefill items per step. |
| `Q4_HY41_ADAPTIVE_DFLY2` | Hy4.1 DFly2.1 | Enabled | Set to `0`, `false`, or `off` to disable adaptive DFly2.1 verification width adjustment. |
| `Q4_HY41_MIXED_BATCH` | Hy4.1 scheduler | Enabled | Piggybacks eligible autoregressive decode items into Hy4.1 prefill batches (set to `0`, `false`, or `off` to disable). |
| `Q4_QWEN4_MIXED_FOLD_N1` | Qwen4 scheduler | Enabled | Folds 1-token warm prefix-hit prefill items into Qwen4 decode CUDA Graphs (set to `0` to disable). |
| `Q4_QSA_TOPK_SPLIT_CTA` | Qwen4 QSA | Enabled | Uses 3-stage PDL (programmatic dependent launch) split-CTA Top-512 selection for long contexts `>= 256K` (set to `0` to disable). |
| `Q4_MUSE_MIXED_TOPK` | Muse scheduler | Enabled | Enables stochastic sampled requests in Muse mixed prefill+decode batches (set to `0` to disable). |

Custom prefill sweeps in `q4_bench` also accept `--cold-lens <csv>` (custom cold prefill prompt lengths with `K`/`M` suffixes) and `--inc-cases <csv>` (explicit `history+append` pairs for incremental prefill; mutually exclusive with `--inc-history-lens` and `--inc-append-lens`).

For full operational details—including systemd unit hardening, Prometheus alert rules, Grafana dashboards, and memory budgeting—see [PRODUCTION_RUNBOOK.md](PRODUCTION_RUNBOOK.md).
