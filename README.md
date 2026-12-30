<img src="console/web/public/q4.svg" align="right" width="80" height="80" alt="">

# Q4Engine

**English** | [简体中文](README_zh.md)

[![CI](https://github.com/guodongrui-gdr/q4engine/actions/workflows/ci.yml/badge.svg)](https://github.com/guodongrui-gdr/q4engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA: 12.8+ | SM120](https://img.shields.io/badge/CUDA-12.8%2B%20%7C%20SM120-76B900.svg?logo=nvidia&logoColor=white)](docs/ARCHITECTURE_SM120.md)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)

Native C++20/CUDA single-GPU inference engine built for **NVIDIA Blackwell (SM120)** GPUs, with **zero third-party runtime dependencies beyond CUDA and OpenSSL**.

Designed for **NVIDIA RTX PRO 6000 Blackwell Workstation Edition** (SM120, 188 SMs, 96 GiB GDDR7, 1,792 GB/s nominal memory bandwidth), Q4Engine delivers strict numerical accuracy, fast safetensors startup, continuous mixed batching, lossless speculative decoding, and an OpenAI-compatible HTTP/SSE server in a compact 5-layer C++20 architecture.

---

## Supported Models

| Model | Architecture | Quantization & Memory | Context & Attention | Speculative Decoding | Notes |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B-FP8** | 40-layer hybrid (30 GDN + 10 QSA), 4-stream HC, 256 routed + 1 shared expert MoE (top-8 active) | FP8 E4M3 routed experts with original **FP32 `128×128` block scales**; FP32 GDN recurrent state; BF16/FP32 dense & `lm_head` | **1M** (`1,048,576`) tokens; QSA uses NVFP4 main KV + FP8 index cache (top-512 blocks, 4× compression) | **MTP** & **DFlash2** (lossless verification against BF16 `lm_head`) | Optional CPU-offloaded PLE table (`--ple-on-cpu`, frees ~19.07 GiB VRAM for extra KV pages) |
| **Muse-Glimmer-1.5-30B-NVFP4 + DFlash2-16** | 52-layer dense hybrid attention (`39` local SWA-2048 + `13` global NoPE), `Q=32 / KV=2` GQA (`D=128`) | NVFP4 (`E2M1` + FP8 E4M3FN group-16 + FP32 scale); BF16 or NVFP4 paged KV cache (**3.56×** smaller KV with `--kv-cache-dtype nvfp4`) | **1M** (`1,048,576`) tokens; zero recurrent state (`uses_resident_states = false`) | **DFlash2-16** (5-layer, 16-token parallel draft block, lossless verification) | Use `--dflash-block-size 16` with the matching assistant checkpoint. |
| **Hy4.1-flash-INT4** *(Multimodal)* | 42-layer 4-stream Identity Hyper-Connections (iHC), 1 dense + 41 LatentMoE layers (512 routed + 1 shared experts, top-16 active), 27-layer SigLIP2 ViT + 2×2 perceive adapter | Symmetric **INT4** LatentMoE (`group_size=128`), FP8 E4M3 `128×128` linear blocks, BF16/FP8 MLA KV cache, native 16-bit BF16 mmap **Engram** N-gram lookup (layers `{1, 11, 21, 31}`) | **1M** (`1,048,576`) tokens; **30** SWA-512 + **12** IndexPool sparse MLA layers (4× compression, top-512 groups / 2,048 candidates) | **DFly2.1** (5-layer, block size 8: 1 anchor + 7 draft slots, KV-share + Index-share) | Image inputs via repeatable `--image <path>` in `q4_cli`; benchmarked via `q4_bench --mode hy41` |
| **gpt-oss-120b** | 36-layer alternating attention (`18` local SWA-128 + `18` global), `Q=64 / KV=8` GQA (`D=64`) with learnable `attn_sinks`, 128-expert MoE (top-4 active) | Native **MXFP4** routed experts (OCP FP4 E2M1 + UE8M0 block-32 scales); BF16/FP32 attention, router, embeddings & `lm_head`; BF16 KV cache | **128K** (`131,072`) tokens with YaRN RoPE; 256-token SWA ring + paged global KV (`9 MiB`/page) | — | O200k Harmony chat, streaming reasoning & tool-call adapter; benchmarked via `q4_bench --mode gptoss` |

---

## Hardware & Environment Requirements

| Profile | Requirements |
|---|---|
| **GPU Inference (SM120)** | NVIDIA Blackwell GPU (`120-real` / `120a-real`, e.g., RTX PRO 6000 Blackwell 96 GiB GDDR7); CUDA Toolkit **12.8+**; Linux x86_64; CMake **3.25+**; g++ **12+** (C++20); OpenSSL (`libssl-dev`) |
| **CPU-Only Build, Tests & Python SDK** | Any Linux x86_64/arm64 host (no GPU required); CMake **3.25+**; g++ **12+** (C++20); OpenSSL (`libssl-dev`); Python **3.10+** (zero runtime dependencies for `q4engine_client`) |

---

## Quick Start (No GPU Required)

The CPU build simulates inference and runs tests without weights. To generate text on a GPU, follow the [model setup guide](docs/MODEL_SETUP.md) for checkpoint revisions, terms, file checks and a first prompt.

On Ubuntu 24.04, install the build and test prerequisites with `sudo apt install cmake g++ libssl-dev python3-venv`. Run these commands from the project root.

```bash
# 1. Configure and build the CPU-only preset (Q4_CUDA=OFF)
cmake --preset cpu-only
cmake --build build-cpu -j4 --target engine_all

# 2. Run pure-CPU unit tests
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ctest --test-dir build-cpu -L cpu --no-tests=error --output-on-failure

# 3. Run the zero-dependency Python SDK self-test (in-process mock server)
python3 examples/q4_sdk_quickstart.py --self-test

# 4. Install test tools in a virtual environment and run the SDK tests
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev]"
python3 -m pytest -q tests/test_prod_client_sdk.py
```

---

## GPU Build, CLI, Server & Benchmarks

All models load **directly from Hugging Face `safetensors` directories** via `--model <path>` or `Q4_MODEL_DIR` — **no `weights.tsv` index file is required**.

### Build (CUDA / SM120)

```bash
# Standard Release build (Unix Makefiles, SM120 CUDA)
CUDA_VISIBLE_DEVICES='' flock /tmp/q4_build.lock cmake --preset release \
  -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" \
  -DQ4_MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8
CUDA_VISIBLE_DEVICES='' flock /tmp/q4_build.lock cmake --build build -j4 --target engine_all

# Optional: faster incremental rebuilds with Ninja + ccache
cmake --preset release-ninja-ccache -DCMAKE_CUDA_COMPILER="$(command -v nvcc)"
cmake --build build-ninja -j4 --target engine_all

# Run GPU unit tests (requires exclusive GPU access)
flock /tmp/q4_gpu.lock ctest --test-dir build -L gpu --no-tests=error --output-on-failure
```

When `BUILD_TESTING=ON`, `engine_all` compiles all registered tests without executing them. You can also target `engine_cpu_tests`, `engine_gpu_tests`, or `engine_test_all`. Build concurrency is capped at `-j4` with at most 2 concurrent `nvcc` processes (enforced via `scripts/limit_cuda_compile.sh` to avoid host out-of-memory errors).

### `q4_cli` — Single-Process CLI

```bash
# CPU-only memory & KV page budget estimate (0 VRAM)
./build/q4_cli --model /path/to/Qwen4-35B-A3B-FP8 --dry-run --print-budget --json

# Qwen4 text generation with 3-step MTP speculative decoding
flock /tmp/q4_gpu.lock ./build/q4_cli --model /path/to/Qwen4-35B-A3B-FP8 \
  --prompt "1+2=" --max-tokens 64 --greedy --mtp-depth 3

# Muse-Glimmer-1.5-30B-NVFP4 + DFlash2-16 speculative decoding
flock /tmp/q4_gpu.lock ./build/q4_cli --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --dflash-block-size 16 --prompt "def fibonacci(n):\n" --max-tokens 128 --greedy

# Hy4.1-flash-INT4 multimodal generation (repeatable --image requires --prompt)
flock /tmp/q4_gpu.lock ./build/q4_cli --model /path/to/Hy4.1-flash-INT4 \
  --image /path/to/photo.png --prompt "Describe this image." --max-tokens 128 --greedy

# gpt-oss-120b text generation (MXFP4 MoE, Harmony chat tokens)
flock /tmp/q4_gpu.lock ./build/q4_cli --model /path/to/gpt-oss-120b \
  --prompt "Explain speculative decoding in two sentences." --max-tokens 128 --greedy
```

### `q4_serve` — OpenAI-Compatible HTTP/SSE Server

Model metadata uses a public name for both `id` and `root`. The default comes from the model architecture. Set `--model-id` to a public alias if clients need a different name. The CLI reports the model label and whether the index setting is `auto` or `explicit`.

`q4_serve` defaults to `127.0.0.1:31004` and accepts any port via `--port <port>` (or the `Q4_PORT` environment variable in deployment manifests).

```bash
# Start streaming server (add --dry-run for CPU-only simulation)
flock /tmp/q4_gpu.lock ./build/q4_serve --host 127.0.0.1 --port 31004 \
  --model /path/to/Qwen4-35B-A3B-FP8 \
  --mtp-depth 3 --max-batch-size 32 --max-kv-pages 512 --max-resident-states 64

# Muse-Glimmer + DFlash2-16 (add --kv-cache-dtype nvfp4 for 3.56x smaller KV cache)
flock /tmp/q4_gpu.lock ./build/q4_serve --host 127.0.0.1 --port 31004 \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --model-id Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --dflash-block-size 16 --max-batch-size 32 --max-kv-pages 540

# gpt-oss-120b (BF16 KV cache, max context 131,072)
flock /tmp/q4_gpu.lock ./build/q4_serve --host 127.0.0.1 --port 31004 \
  --model /path/to/gpt-oss-120b \
  --max-batch-size 32 --max-kv-pages 256
```

Supported endpoints and serving features:
- **OpenAI-compatible API**: `POST /v1/chat/completions` (streaming SSE and non-streaming), `GET /v1/models`, `GET /v1/models/{id}`, `stream_options.include_usage`, `response_format={"type":"json_object"}` (validated with `X-Response-Format-Valid`), `X-Request-Id` tracing, `X-Accel-Buffering: no`.
- **Operations & Security**: `GET /health`, `GET /ready`, `GET /metrics` (Prometheus), optional `--api-key` / `Q4_API_KEY`, `--cors-origin`, `--log-format text|json` (structured logs never record API keys, prompts, or outputs), overload admission control returning HTTP `503` with `Retry-After`.
- **Memory & Scheduling Flags**:
  - `--gpu-memory-utilization <0.10..0.98>` (or `Q4_GPU_MEMORY_UTILIZATION`) to auto-size KV pages while keeping a `1.5 GiB` safety margin; `--ple-on-cpu` for Qwen4 PLE offload (~`1,450` extra KV pages); `--kv-cache-dtype <bf16|nvfp4|fp8>` where supported.
  - `--enable-mixed-batch` / `--disable-mixed-batch`, `--enable-tree-mtp` / `--disable-tree-mtp`, `--enable-mixed-mtp` / `--disable-mixed-mtp`, `--enable-tool-spec` / `--disable-tool-spec` (all enabled by default).
  - `--max-prefill-chunk` (default `4096`), `--max-prefill-chunk-with-decode` (default `1024`, Hy4.1: `512`), `--decode-steps-per-prefill` (default `2`, Hy4.1: `3`), `--decode-grace-steps` (default `2`), `--short-prefill-fast-tokens` (default `512`), `--prewarm-graphs` / `--no-prewarm-graphs`.
  - `--no-short-prefill-first`, `--no-lpm-admission`, `--prefix-coalesce-min-tokens` (default `4096`), `--kv-admission-watermark` (default `0.90`).

#### Hy4.1 capacity and request logs

Hy4.1 shares one KV Cache across requests. With `--max-kv-pages 2048`, each
page holds 256 tokens and `/v1/models` advertises up to 524,288 tokens. This
limit includes the formatted prompt, image tokens and requested output.
Set `max_tokens` to the output budget you need. The default is 16,384.
An oversized request returns HTTP 400 before streaming begins.

When capacity is temporarily unavailable, requests wait in arrival order.
The backend reserves room for unfinished prompts and output, counts shared
prefix pages once and allows for partial page copies and sliding window replay.
Setting `--kv-admission-watermark 0` disables the soft threshold. The physical
page limit still applies. In `/metrics`, compare `q4engine_admission_waiting_requests`
with `q4engine_scheduler_active_requests` (Prefill and Decode). The HTTP count
`q4engine_requests_active` includes the metrics request itself. If a fatal
CUDA fault invalidates the context, health checks and new inference requests
return HTTP 503 until the process restarts.

Use `--log-format json` to match `request_started` and `request` events by
`req_id`, `client_ip` and `client_port`. The address is the direct TCP peer,
which may be a proxy or local tunnel. The optional `user_agent` contains only
the first client product and version (up to 128 characters). Restrict access
to these logs. Prompt lengths include shared prefixes, so they
cannot measure physical KV allocation. Hy4.1 `queue_wait_ms` measures time
from backend submission to admission or cancellation. TTFT includes this wait.

#### Drop-in OpenAI API Usage

**`curl` (`POST /v1/chat/completions`):**

```bash
curl http://127.0.0.1:31004/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${Q4_API_KEY:-EMPTY}" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "Explain speculative decoding in two sentences."}],
    "temperature": 0.0,
    "max_tokens": 128,
    "stream": false
  }'
```

**Standard `openai` Python SDK:**

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:31004/v1",
    api_key=os.environ.get("Q4_API_KEY", "EMPTY"),
)
resp = client.chat.completions.create(
    model="Qwen4-35B-A3B-FP8",
    messages=[{"role": "user", "content": "Hello from Q4Engine!"}],
    max_tokens=128,
    temperature=0.0,
)
print(resp.choices[0].message.content)
```

**Zero-dependency `q4engine_client` SDK** (no external packages required; includes `/health`, `/ready` polling, `<think>` separation, tool-call parsing, and Prometheus `/metrics` scraping):

```python
import os
from q4engine_client import Q4EngineClient

with Q4EngineClient(
    "http://127.0.0.1:31004",
    api_key=os.environ.get("Q4_API_KEY"),
) as client:
    client.wait_until_ready(timeout=30.0)
    resp = client.chat_completions(
        [{"role": "user", "content": "Hello from Q4Engine!"}],
        max_tokens=128,
        temperature=0.0,
    )
    print(resp.content)
```

Install locally with `pip install -e .` and run `python3 examples/q4_sdk_quickstart.py --self-test` for an offline end-to-end walkthrough.

### `q4_bench` & Soak Testing

Keep raw reports private. They can contain file paths, endpoints, prompts and launch arguments. To create a separate summary for sharing, run `python3 scripts/share_bench.py .local/raw.json .local/public.json` and review the output. Use the original files for [regression comparisons](docs/BENCH_REGRESSION.md).

```bash
# CPU-only benchmark smoke test
./build/q4_bench --dry-run --mode all --json

# Offline regression comparison between two benchmark JSON directories (>=3 samples/case)
python3 scripts/compare_bench.py .local/base/ .local/candidate/ --min-samples 3 --json

# Qwen4 baseline prefill, incremental, and decode throughput (MTP off)
flock /tmp/q4_gpu.lock ./build/q4_bench --mode all --mtp-depth 0 \
  --max-kv-pages 512 --max-resident-states 64 --json

# Qwen4 3-step MTP speculative decoding (greedy and sampling)
flock /tmp/q4_gpu.lock ./build/q4_bench --mode mtp-real --mtp-depth 3 --decode-steps 64 \
  --temperature 0.0 --top-p 1.0 --top-k -1 --json
flock /tmp/q4_gpu.lock ./build/q4_bench --mode mtp-real --mtp-depth 3 --decode-steps 64 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --json

# Hybrid speculative & mixed-concurrency soak benchmarks
flock /tmp/q4_gpu.lock ./build/q4_bench --mode hybrid-spec --mtp-depth 3 --json
flock /tmp/q4_gpu.lock ./build/q4_bench --mode multi-concurrency-soak --mtp-depth 3 --json

# Muse-Glimmer-1.5-30B-NVFP4 + DFlash2-16 suite
flock /tmp/q4_gpu.lock ./build/q4_bench --mode muse --prompt-preset real --decode-steps 64 \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --dflash-block-size 16 --kv-cache-dtype bf16 --max-kv-pages 540 --json

# Hy4.1-flash-INT4 text + multimodal suite
flock /tmp/q4_gpu.lock ./build/q4_bench --mode hy41 \
  --model /path/to/Hy4.1-flash-INT4 --decode-steps 64 --json

# gpt-oss-120b prefill and decode suite (also accepts Q4_GPTOSS_MODEL_DIR)
flock /tmp/q4_gpu.lock ./build/q4_bench --mode gptoss \
  --model /path/to/gpt-oss-120b --decode-steps 64 --json

# Live HTTP/SSE end-to-end soak test (defaults to staging port 30099)
./scripts/prod_soak_test.py --url http://127.0.0.1:30099 \
  --soak-requests 100 --check-openai-ext --long-context
```

`q4_bench` also supports `--cold-lens <csv>` for custom cold prefill lengths (with `K`/`M` suffixes) and `--inc-cases <csv>` for explicit `history+append` incremental prefill pairs (mutually exclusive with `--inc-history-lens` and `--inc-append-lens`).

### Environment Variables

Common configuration variables (see [docs/README.md](docs/README.md) for the full list and [docs/PRODUCTION_RUNBOOK.md](docs/PRODUCTION_RUNBOOK.md) for deployment tuning):

| Variable | Scope | Purpose |
|---|---|---|
| `Q4_MODEL_DIR` | `q4_cli`, `q4_serve`, `q4_bench`, CMake | Read-only Hugging Face `safetensors` model directory (`--model`). |
| `Q4_DFLASH_MODEL_DIR` | CLI, server and benchmarks | DFlash2 speculative drafter directory (`--dflash-model`). |
| `Q4_WEIGHTS_INDEX` | `q4_cli`, `q4_serve`, `q4_bench` | Optional weights index TSV (`--index`); auto-discovers `*.safetensors` when omitted. |
| `Q4_HOST` / `Q4_PORT` | Ops manifests (`systemd`, Docker, Compose) | Listen host and port passed to `q4_serve` (`31004` default; `30099` in ops templates). |
| `Q4_API_KEY` | `q4_serve`, SDK examples | Optional Bearer token for authenticated endpoints (`--api-key`). |
| `Q4_CORS_ORIGIN` | `q4_serve` | Optional `Access-Control-Allow-Origin` header (`--cors-origin`). |
| `Q4_GPU_MEMORY_UTILIZATION` | `q4_serve` | Auto-size KV cache pages to `[0.10, 0.98]` of GPU memory (`--gpu-memory-utilization`). |
| `Q4_L2_KV_CACHE_GB` | `q4_serve` | Host RAM capacity in GiB for L2 tiered KV/State caching (`--l2-kv-cache-gb`). |
| `Q4_BUILD_LOCK` / `Q4_GPU_LOCK` / `Q4_LOCK_DIR` | Shell scripts and concurrency benchmark | Override build and GPU lock file paths (defaults: `/tmp/q4_build.lock`, `/tmp/q4_gpu.lock`). |

### Local management console

[Q4Engine Console](console/README.md) monitors one local server, displays live and completed requests without their content, and stores performance history in SQLite. It can also query Prometheus. Install the separate package for the browser UI. The engine and Python SDK do not depend on it.

Run `./scripts/build_console.sh` to build wheels with the web assets included. After installation, run `q4_console --engine-url http://127.0.0.1:31004` and open [the local Console](http://127.0.0.1:31005). With an interactive terminal and no configured password, Console prints a single-use sign-in password. Pass `--server-bin ./build/q4_serve --model-root /var/models` to manage launches on an unused engine port. Only managed processes support stop and switch operations.

Console listens on localhost by default. On a trusted network, add `--host 0.0.0.0` to listen on all IPv4 interfaces. Open `http://<server-ipv4>:31005` using the server's actual IPv4 address and the Console port. Browser writes require a same-origin `Host` and `Origin`. HTTP traffic is unencrypted. Keep the connection from Console to `q4_serve` on loopback and never forward the engine's `/admin/` routes.

Enable `Q4_ADMIN_KEY` for per-request metrics and configuration changes. The authenticated engine endpoint `GET /admin/requests?after=0&limit=256` returns active requests and a cursor over the last 4096 completions. See [request history and configuration version checks](console/README.md#request-history-api).

### Runtime configuration and cold starts

Qwen4, Muse-Glimmer, Hy4.1 and gpt-oss-120b share the same management API. It is disabled by default. Set a separate secret in `Q4_ADMIN_KEY` at startup and send it as a Bearer token over loopback. Keep `/admin/` off reverse proxies and tunnels. A local proxy appears as a loopback client. The server ignores forwarding headers for authorization.

Use `GET /admin/config` to inspect the current settings, estimated VRAM and process-local revision. Send a flat JSON patch to `POST /admin/config/validate` for a preview. Send the same patch to `POST /admin/config/reload` to apply it. A preview does not reserve memory. For example, preview a Hy4.1 update with the following command.

```bash
curl --fail-with-body -H "Authorization: Bearer $Q4_ADMIN_KEY" -H 'Content-Type: application/json' \
  -d '{"max_batch_size":16,"max_kv_pages":2048,"kv_cache_dtype":"bf16"}' \
  "http://127.0.0.1:${Q4_PORT:-31004}/admin/config/validate"
```

| Mode | Settings | Effect |
|---|---|---|
| `online` | `temperature`, `top_p`, `top_k`, `log_format`, `kv_admission_watermark`, `cors_origin`, `max_body_bytes`, `read_timeout_ms`, `write_timeout_ms`, `shutdown_timeout_ms` | Applies immediately to new requests, responses, timeouts, and admission checks without draining active work. `max_body_bytes` enforces at least 16 KiB so admin updates remain reachable. |
| `drain` | `enable_mixed_batch`, `max_prefill_chunk`, `max_prefill_chunk_with_decode`, `decode_steps_per_prefill_chunk`, `decode_recent_grace_steps`, `short_prefill_fast_tokens`, `short_prefill_first`, `prewarm_small_graphs`; Qwen4 also supports `enable_lpm_admission`, `prefix_coalesce_min_tokens`, `enable_tree_mtp`, `enable_mixed_mtp`, `enable_tool_spec` | Finish active requests and replace scheduling or runtime policy while preserving resident weights and KV cache. Backend safety limits still apply, including the Hy4.1 Prefill limit of 1536 tokens. |
| `rebuild` | `max_batch_size`, `max_kv_pages`, `kv_cache_dtype`, `scratch_bytes`, `dflash_block_size`, `enable_cuda_graphs`, `speculation_enabled`; Qwen4 also supports `max_resident_states` | Drain and reconfigure the affected resources. Weights remain loaded. Cached prefixes and graphs may be discarded. Setting `scratch_bytes` to `0` auto-sizes the scratch arena; smaller explicit values clamp up to the model minimum. |

Qwen4 keeps NVFP4 QSA with FP8 indices. Muse accepts `bf16` or `nvfp4`, Hy4.1 accepts `bf16` or `fp8`. gpt-oss-120b uses BF16 KV cache (up to 131,072 tokens per request). A positive Muse watermark reserves prompt and output pages per request, which can reduce concurrency. Speculation requires a draft loaded at startup. Disabling it keeps the draft resident. A change to the model, draft weights, loader, listener or executable requires a restart.

During a drain, new inference requests and health checks return HTTP 503 with `Retry-After`. Concurrent changes return 409. Poll `GET /admin/config/status` for the phase and revision. A failed update attempts to restore the previous configuration. A failed rollback or lost CUDA context requires a restart. Use `POST /admin/cache/reset` with `{}` to drain and reset the session cache.

Optionally set `Q4_RUNTIME_CONFIG` to a dedicated JSON file in a private, writable directory outside the weights directory. Successful updates atomically replace this file. Only explicit settings override startup arguments on the next launch. Invalid files and mismatched model IDs or architectures fail startup. Without a path, changes last until process exit.

Cold-start tuning is opt-in. `Q4_LOAD_THREADS` (1–32), `Q4_LOAD_STREAMS` (1–16), `Q4_LOAD_CHUNK_MIB` (1–64) and `Q4_LOAD_READAHEAD_MIB` (1–512) control weight readers, CUDA copy streams, staging slots and approximate read-ahead distance. Zero keeps the loader default. Read-ahead also splits large Hy4.1 and Muse tensors across readers. Qwen4 uses at least one expert per staging slot when loading experts. More readers and larger chunks increase pinned host memory. Set `Q4_LOAD_PROFILE=1` to log transfer timing. Compare identical runs on the target system before adopting a tuning profile.

#### Measure weight reads separately

On Linux, `Q4_LOAD_DIRECT=1` opts the Hy4.1 and Muse `pread` loaders into `O_DIRECT` for reads of at least 1 MiB. This skips the extra read-ahead and splitting controlled by `Q4_LOAD_READAHEAD_MIB`. The reader rounds the file range out to 4 KiB boundaries and uploads only the tensor bytes. Small reads and unsupported filesystems or staging buffers use buffered I/O. Direct reads can reduce CPU work but bypass warm page cache. The Qwen4 loader is independent.

The CPU-only `q4_weight_io` tool runs the same reader into ordinary host memory. By default it samples 128 MiB from each of 12 Hy4.1 expert shards. Compare identical ranges and alternate the order across runs.

```bash
CUDA_VISIBLE_DEVICES='' flock /tmp/q4_build.lock cmake --build build -j4 --target q4_weight_io
CUDA_VISIBLE_DEVICES='' ./build/q4_weight_io --model "$Q4_MODEL_DIR" --threads 12 --chunk-mib 16
CUDA_VISIBLE_DEVICES='' ./build/q4_weight_io --model "$Q4_MODEL_DIR" --threads 12 --chunk-mib 16 --direct
```

Set `--shards`, `--sample-mib` and `--start-mib` for the shard count, total sample size and offset within each tensor. Alternatively, `--full-hy41` replays all device tensors, skipping host Engram embeddings, lookup tables and shape metadata. Run full reads when the disk is idle.

Compare median `elapsed_ms` and `gb_s`. Check `direct_bytes`, `buffered_bytes` and `direct_fallbacks` to verify which path ran. Linux process `read_bytes` much lower than `bytes` suggests page cache hits. The process CPU time and summed worker times for reads and cache eviction can exceed wall time. Measure end-to-end startup separately to include pinned memory, GPU copies and runtime initialization.

### Container & Production Ops (`ops/`)

- **Docker image**: [ops/Dockerfile](ops/Dockerfile) — build locally with `docker build -f ops/Dockerfile -t q4engine-local:0.2.0 .`. The Compose server uses this local image by default.
- **Docker Compose monitoring stack**: [ops/docker-compose.prod.yml](ops/docker-compose.prod.yml).
- **systemd unit**: [ops/q4-serve.service](ops/q4-serve.service).
- **Observability**: [ops/prometheus_alerts.yml](ops/prometheus_alerts.yml) (37 alert rules) and [ops/grafana_q4engine_dashboard.json](ops/grafana_q4engine_dashboard.json) (49 panels: 37 chart/stat panels + 12 row headers).

---

## 5-Layer Engine Architecture (`native/engine/`)

The root [CMakeLists.txt](CMakeLists.txt) imports `native/engine/CMakeLists.txt` with strict one-way dependencies (`apps -> models + tokenizer -> ops -> core`) and aggregate target `engine_all`:

| Layer / CMake Module | Build Targets | Responsibilities | Tests |
|---|---|---|---|
| **Core** (`cmake/core.cmake`) | `q4_engine_core` (alias `q4_engine_runtime`) | Model spec parser (`model_spec`), backend registry (`model_registry`), parallel safetensors loader (`fast_loader`), image decoder (`image_decode`), paged session pool, tiered KV cache (`l2_host_tier`, `l4_remote_tier`, `coordinator`), continuous batch scheduler, HTTP/SSE server | `engine_runtime_test`, `engine_kv_tier_test`, `engine_core_utils_test` |
| **Ops** (`cmake/ops.cmake`) | `q4_engine_ops` | Shared SM120 primitives: BF16/FP32 `gemm`, `nvfp4_gemm`, `paged_gqa_attn` (incl. `D=64` YaRN + `attn_sinks`), `moe_routing`, `mxfp4_moe`, lossless `sampler` | `engine_nvfp4_test`, `engine_nvfp4_gpu_test`, `engine_gqa_test`, `engine_gqa_gpu_test`, `engine_moe_routing_test`, `engine_mxfp4_moe_test` |
| **Tokenizer** (`cmake/tokenizer.cmake`) | `q4_engine_tokenizer` | C++20 `BpeTokenizer` (Qwen4 & O200k pre-tokenization), `IChatTokenizerAdapter` (incl. `MuseGlimmerChatAdapter` / `<atem:function_calls>` and `HarmonyChatAdapter`), `ChatAdapterRegistry` | `engine_tokenizer_test` |
| **Models — Qwen4** (`models/qwen4/CMakeLists.txt`) | `q4_engine_weights`, `q4_engine_hc_gemm`, `q4_engine_moe`, `q4_engine_gdn`, `q4_engine_qsa`, `q4_engine_mtp`, `q4_engine_dflash2`, `q4_engine`, `q4_engine_cuda_backend` | Isolated 40-layer Qwen4 plugin: FP8 MoE, FP32 GDN, NVFP4 QSA, MTP/DFlash2 speculation, CUDA backend registration | `engine_weights_test`, `engine_hc_gemm_test`, `engine_moe_test`, `engine_moe_gpu_test`, `engine_gdn_test`, `engine_gdn_gpu_test`, `engine_qsa_test`, `engine_hc_gpu_test`, `engine_qsa_gpu_test`, `engine_mtp_test`, `engine_mtp_gpu_test`, `engine_dflash2_test`, `engine_dflash2_gpu_test`, `engine_e2e_test`, `engine_cuda_backend_test` |
| **Models — Muse** (`models/muse/CMakeLists.txt`) | `q4_engine_muse_weights`, `q4_engine_muse_dflash2`, `q4_engine_muse`, `q4_engine_muse_backend` | Isolated 52-layer Muse-Glimmer-1.5-30B-NVFP4 plugin: BF16/NVFP4 paged KV, DFlash2-16 lossless speculation, CUDA backend registration | `engine_muse_weights_test`, `engine_muse_weights_gpu_test`, `engine_muse_dflash2_test`, `engine_muse_dflash2_gpu_test`, `engine_muse_test`, `engine_muse_backend_test`, `engine_muse_gpu_test`, `engine_extensibility_test` |
| **Models — Hy4.1** (`models/hy41/CMakeLists.txt`) | `q4_engine_hy41_weights`, `q4_engine_hy41_ops`, `q4_engine_hy41_engram`, `q4_engine_hy41_vision`, `q4_engine_hy41_dfly2`, `q4_engine_hy41`, `q4_engine_hy41_backend` | Isolated 42-layer Hy4.1-flash-INT4 multimodal plugin: iHC, FP8 `128×128` linear, INT4 LatentMoE, MLA/SWA-512/IndexPool, native BF16 mmap Engram lookup, 27-layer SigLIP2 vision encoder, DFly2.1 drafter, CUDA backend registration | `engine_hy41_test`, `engine_hy41_gpu_test` |
| **Models — gpt-oss** (`models/gptoss/CMakeLists.txt`) | `q4_engine_gptoss_weights`, `q4_engine_gptoss`, `q4_engine_gptoss_backend` | Isolated 36-layer gpt-oss-120b plugin: MXFP4 routed MoE, alternating SWA-128 / global GQA (`D=64`, `attn_sinks`, YaRN RoPE), CUDA Graph decode, CUDA backend registration (see [docs/GPTOSS_SM120.md](docs/GPTOSS_SM120.md)) | `engine_gptoss_weights_test`, `engine_gptoss_test`, `engine_gptoss_backend_test`, `engine_gptoss_gpu_test` |
| **Audit** (`cmake/audit.cmake`) | `engine_math_audit_test` | Operator numerical accuracy and determinism verification | `engine_math_audit_test` |
| **Apps** (`cmake/apps.cmake`) | `q4_cli`, `q4_serve`, `q4_bench` | Model-agnostic CLI, OpenAI-compatible HTTP/SSE server, benchmark harness (`--arch`, `--mode`, parallel weight loading) | `engine_apps_test`, `engine_extensibility_test` |

---

## Precision Guarantees & Verification

Q4Engine enforces strict numerical and compiled-instruction invariants across every model:

- **Qwen4 routed MoE**: native **FP8 E4M3** weights with original **FP32 `128×128` block scales** (never re-encoded to E8M0).
- **gpt-oss-120b routed MoE**: native **MXFP4** (`OCP FP4 E2M1` + `UE8M0` block-32 scales) with BF16/FP32 attention (incl. `attn_sinks`), router, embeddings, and `lm_head` using strict FP32 accumulation.
- **Dense math & primary `lm_head`**: **BF16 storage + strict FP32 accumulation** (TF32 instructions disallowed).
- **GDN recurrent state**: strictly **FP32** across all 30 layers.
- **Long-context sparse attention**: Qwen4 QSA keeps NVFP4 main KV + FP8 index cache (top-512 blocks, 4× compression, 1M context); Hy4.1 keeps IndexPool sparse MLA (4× compression, top-512 groups, 1M context) and native 16-bit BF16 mmap Engram lookup tables.
- **Lossless speculative verification**: quantized draft heads are strictly proposal-only; final verification always uses the primary `lm_head` with exact greedy parity or lossless block/rejection sampling.

### Unified Verification & Sanitizers

```bash
# Unified zero-VRAM check (build, CPU unit tests, offline SASS audit, pytest, ruff/mypy, bash -n)
./scripts/verify.sh

# CPU memory / thread / UB sanitizers
./scripts/run_ci_sanitizers.sh --sanitizer asan --jobs 4 --remove-build
./scripts/run_ci_sanitizers.sh --sanitizer tsan --jobs 4 --remove-build

# Offline CUDA instruction audit (cuobjdump on all .cu.o, 0 VRAM)
./scripts/run_gpu_sanitizers.sh --sass-only --build-dir build
```

Offline SASS audits enforce zero violations across all compiled device objects:
- `STACK:0` (zero per-thread stack frames)
- `LOCAL:0` (zero local memory allocations)
- `LDL/STL:0` (zero register spills)
- `STG.E.EF:0` (no cache-evicting global stores)
- `TF32:0` (strict FP32 accumulation, no TF32 tensor-core downgrades)

### Operational Safety Rules

- **Configurable listening port**: `q4_serve` defaults to `127.0.0.1:31004` and accepts any port via `--port <port>` (or `Q4_PORT`); `30099` is used in staging/soak examples.
- **Read-only model directories**: model weight directories are opened read-only and never modified.
- **Host memory & GPU lock safety**: keep builds capped at `-j4` (max 2 concurrent `nvcc` jobs via `scripts/limit_cuda_compile.sh`); serialize builds with `flock /tmp/q4_build.lock` and GPU runs/sanitizers with `flock /tmp/q4_gpu.lock` (`scripts/q4_locks.sh`). Never run `ncu` or `compute-sanitizer` in parallel.

---

## Roadmap

Planned areas of development (contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md)):

- **Broader GPU architecture support**: extend SM120 primitives and build presets to additional NVIDIA Hopper/Blackwell compute capabilities.
- **Multi-GPU tensor parallelism**: support single-node multi-GPU sharding for larger models while keeping the zero-dependency C++20 runtime.
- **Additional `safetensors` model plugins**: expand `native/engine/models/` with new dense, MoE, hybrid-attention, and multimodal architectures.
- **PyPI package publishing**: publish tagged releases of `q4engine-client` to PyPI with automated wheel builds and provenance.

---

## Documentation & Community

| Category | Links |
|---|---|
| **Documentation Hub** | [docs/README.md](docs/README.md) (full index & environment variables reference) |
| **Architecture & Guides** | [ARCHITECTURE_SM120.md](docs/ARCHITECTURE_SM120.md) · [MODEL_EXTENSION_GUIDE.md](docs/MODEL_EXTENSION_GUIDE.md) · [MUSE_GLIMMER_SM120.md](docs/MUSE_GLIMMER_SM120.md) · [DESIGN_UNIFIED_MIXED_BATCH.md](docs/DESIGN_UNIFIED_MIXED_BATCH.md) |
| **Benchmarks & Operations** | [INFERENCE_OPTIMIZATION.md](docs/INFERENCE_OPTIMIZATION.md) · [BENCH_REGRESSION.md](docs/BENCH_REGRESSION.md) · [PRODUCTION_RUNBOOK.md](docs/PRODUCTION_RUNBOOK.md) |
| **Python SDK** | [python/q4engine_client/](python/q4engine_client/) · [examples/q4_sdk_quickstart.py](examples/q4_sdk_quickstart.py) · [tests/test_prod_client_sdk.py](tests/test_prod_client_sdk.py) · [pyproject.toml](pyproject.toml) |
| **Project & Governance** | [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [LICENSE](LICENSE) |

---

## Citation

If you use Q4Engine in your research, benchmarks, or production systems, please cite:

```bibtex
@software{q4engine2026,
  title  = {Q4Engine: Native C++20/CUDA Single-GPU Inference Engine for NVIDIA Blackwell (SM120)},
  author = {Q4Engine Contributors},
  year   = {2026},
  version = {0.2.0},
  url = {https://github.com/guodongrui-gdr/q4engine},
  license = {MIT}
}
```

---

## License

The [MIT License](LICENSE) covers Q4Engine code. See [third-party notices](THIRD_PARTY_NOTICES.md) for dependencies and model files.
