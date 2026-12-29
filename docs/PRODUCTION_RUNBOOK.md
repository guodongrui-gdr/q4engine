# Q4Engine (`q4_serve`) Production Deployment and Operations Runbook

This runbook covers deploying, sizing, monitoring, rolling restarts, and troubleshooting for the **Qwen4-35B-A3B-FP8** inference server (`q4_serve`) on a single **NVIDIA RTX PRO 6000 Blackwell** GPU (SM120 architecture, 96 GiB VRAM).

*Terminology note: **FP8 / BF16 / FP32 / NVFP4** refer to 8-bit floating point, 16-bit brain floating point, 32-bit floating point, and 4-bit floating point; **GDN** is Gated DeltaNet (linear attention); **QSA** is sparse attention; **PLE** is the layer-1 lookup embedding table; **MTP / DFlash2** are speculative decoding draft methods; **TTFT** is time to first token; **TPOT** is time per output token; **CUDA Graph** is a pre-captured sequence of GPU operations.*

---

## 1. Requirements and Deployment Overview

### 1.1 Hardware and Software Requirements

| Component | Requirement | Notes |
|---|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell (`SM120`, 96 GiB GDDR7) | Size the cache using available VRAM on the selected GPU. |
| Host RAM | `>= 64 GiB` (`>= 96 GiB` recommended) | The layer-1 FP8 PLE lookup table (`19.07 GiB`) resides in VRAM by default; with `--ple-on-cpu` it resides in host RAM |
| CUDA | CUDA `12.8+` (`13.x` compatible) | Strict FP32 accumulation; routed MoE experts keep native FP8 `128×128` block scales |
| Build toolchain | CMake `3.25+`, GCC/Clang (C++20), OpenSSL development headers | No third-party HTTP framework dependencies |
| Model directory | Configured via `--model` or `Q4_MODEL_DIR` (e.g., `/path/to/Qwen4-35B-A3B-FP8`, mounted read-only; Muse Glimmer is also supported) | Reads root `tokenizer.json` first, falls back to `tokenizer-compat/tokenizer.json`, and loads `generation_config.json` |
| Weight index (optional) | `--index` or `Q4_WEIGHTS_INDEX` | Without an explicit TSV file, the engine scans the model directory for `*.safetensors`. |

### 1.2 Port Configuration

| Port | Purpose | Configuration |
|---|---|---|
| `31004` | Default local `q4_serve` port | Loopback default (`127.0.0.1:31004`) |
| `30099` | Pre-production / soak test / deployment template example port | Default target port for `ops/` templates, `scripts/prod_soak_test.py`, and `scripts/health_watchdog.sh` |
| Any port (e.g., `8000`) | Production or custom listen port | Set via `--port <port>` or environment variable `Q4_PORT` |

### 1.3 Build, Offline Checks, and Safety Rules

> [!CAUTION]
> **Mandatory Out-of-Memory and Hang Prevention Rules**
> - Cap per-invocation build parallelism at **`-j4`**. Never run bare `-j` or `-j$(nproc)`.
> - Allow **at most 2** concurrent CUDA (`nvcc`) compiler processes host-wide.
> - Serialize all GPU executions with `/tmp/q4_gpu.lock`. Never run `ncu` or `compute-sanitizer` in parallel.
> - Only start processes that allocate VRAM or create a CUDA context during an authorized, idle GPU window. When the GPU is busy, only CPU builds, GPU-hidden CPU tests, and offline compiled-instruction checks (`--sass-only`) are permitted.

```bash
cd /path/to/q4engine

# 1. Configure and build (concurrency capped at -j4)
CUDA_VISIBLE_DEVICES='' flock /tmp/q4_build.lock cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" \
  -DQ4_MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8
CUDA_VISIBLE_DEVICES='' flock /tmp/q4_build.lock cmake --build build -j4 --target engine_all

# 2. Run CPU-only unit tests (0 VRAM)
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ctest --test-dir build -L cpu --no-tests=error --output-on-failure

# 3. Compute the VRAM and host RAM budget offline (recommended before launch)
CUDA_VISIBLE_DEVICES='' ./build/q4_cli \
  --model /path/to/Qwen4-35B-A3B-FP8 --dry-run --print-budget --json

# 4. Run offline SASS checks (or use the unified 0-VRAM check script ./scripts/verify.sh)
./scripts/run_gpu_sanitizers.sh --sass-only --build-dir build
```

When CUDA and tests are enabled, `engine_all` builds all GPU test binaries. To rebuild only those targets, run `flock /tmp/q4_build.lock cmake --build build -j4 --target engine_gpu_tests`. Building does not execute tests.

Only during an authorized exclusive GPU window, after confirming the GPU is idle, run the GPU test and runtime sanitizer checks. The sanitizer script acquires the GPU lock internally.

```bash
flock /tmp/q4_gpu.lock ctest --test-dir build -L gpu --no-tests=error --output-on-failure
./scripts/run_gpu_sanitizers.sh --sanitizer-only --build-dir build
```

Inspect any skipped items in the CTest report. Tests skipped due to missing hardware or weights should be re-run once the environment is ready.

### 1.4 Common `q4_serve` Flags

| Flag | Default | Description |
|---|---|---|
| `--host <addr>` | `127.0.0.1` | Bind address (use `0.0.0.0` behind a reverse proxy or TLS terminator) |
| `--port <port>` | `31004` | Listen port (also configurable via `Q4_PORT`) |
| `--model <dir>` | Required (or `Q4_MODEL_DIR`) | Read-only model directory (e.g., `/path/to/Qwen4-35B-A3B-FP8`) |
| `--index <file>` | Empty (auto-scan) | Optional weight-offset index file; when omitted, `*.safetensors` shards are discovered automatically |
| `--model-id <name>` | Architecture label | Public name used for both `id` and `root` in model metadata. Use a non-sensitive alias. |
| `--arch <name>` | Auto-detect | Explicitly override model architecture (auto-detected from `config.json`, e.g., `qwen4`, `muse_glimmer`) |
| `--mtp-depth <0..5>` | `0` | MTP speculative draft depth (`3` recommended for interactive workloads; mutually exclusive with `--dflash-model`) |
| `--dflash-model <dir>` | Empty | DFlash2 speculative draft model directory (mutually exclusive with `--mtp-depth > 0`) |
| `--dflash-block-size <2..16>` | `8` | DFlash2 speculative verification block size (`16` recommended for Muse Glimmer) |
| `--kv-cache-dtype <bf16\|nvfp4\|fp8>` | `bf16` | Global KV Cache precision option (`nvfp4` for Muse Glimmer, reducing KV VRAM by `3.56×`; `fp8` for Hy4.1; supported by `q4_serve`, `q4_cli`, and `q4_bench`) |
| `--max-batch-size <n>` | `32` | Maximum concurrent decode requests |
| `--max-kv-pages <n>` | `512` | Maximum KV Cache pages (`2,112` tokens per page); acts as an upper bound when combined with `--gpu-memory-utilization` |
| `--gpu-memory-utilization <ratio>` | Disabled | vLLM-style automatic VRAM sizing (`0.10..0.98`, also via `Q4_GPU_MEMORY_UTILIZATION`), reserving `1.5 GiB` headroom; automatically offloads PLE to host RAM if fewer than 64 pages would fit |
| `--ple-on-cpu` | `false` | Places the `~19.07 GiB` layer-1 PLE lookup table in host RAM, freeing roughly **`1,450` additional KV Cache pages** for high-concurrency long contexts |
| `--enable-mixed-batch` / `--disable-mixed-batch` | Enabled | Toggle combining prefill chunks and decode steps in the same batch |
| `--enable-tree-mtp` / `--disable-tree-mtp` | Enabled | Toggle dual-branch tree speculative verification |
| `--enable-mixed-mtp` / `--disable-mixed-mtp` | Enabled | Toggle multi-step speculative verification inside mixed batches |
| `--enable-tool-spec` / `--disable-tool-spec` | Enabled | Toggle template-based speculation for tool calls |
| `--max-prefill-chunk <tokens>` | `4096` | Maximum prefill chunk size per step (`>= 1`) |
| `--decode-grace-steps <steps>` | `2` | Grace steps after the decode queue drains before admitting a large prefill (`0` disables) |
| `--prewarm-graphs` / `--no-prewarm-graphs` | Enabled | Pre-capture CUDA Graphs for common small batch sizes at startup |
| `--max-prefill-chunk-with-decode <tokens>` | `1024` (Hy4.1: `512`) | Prefill chunk cap for non-short requests while decode requests are active (`0` disables) |
| `--decode-steps-per-prefill <steps>` | `2` (Hy4.1: `3`) | Number of decode-only steps run after each long prefill chunk to protect active streaming latency (`0` disables) |
| `--short-prefill-fast-tokens <tokens>` | `512` | Requests with remaining prompt tokens at or below this threshold are treated as short and prioritized |
| `--no-short-prefill-first` | `false` | Disable short-prefill-first scheduling |
| `--no-lpm-admission` | `false` | Disable longest-prefix-match (LPM) admission ordering |
| `--prefix-coalesce-min-tokens <tokens>` | `4096` | Coalesce duplicate requests sharing a long in-flight prefix so they reuse its cached KV state (`0` disables) |
| `--kv-admission-watermark <ratio>` | `0.90` | Defer large cold requests when projected KV Cache usage exceeds this ratio (`0` disables) |
| `--max-resident-states <n>` | `64` | Maximum resident recurrent state slots |
| `--scratch-bytes <bytes>` | `268435456` | GPU scratchpad buffer size (default `256 MiB`; `512 MiB` or higher recommended for long contexts) |
| `--l2-kv-cache-gb <n>` | `0.0` | L2 host-RAM KV/state cache capacity in GiB (`0.0..1024.0`, also via `Q4_L2_KV_CACHE_GB`) |
| `--l2-staging-mb <n>` | `256` | L2 host-RAM staging buffer size in MiB (`16..4096`) |
| `--l2-write-through` / `--no-l2-write-through` | Enabled | Toggle asynchronous background backup to host RAM or remote cache (L2/L4) |
| `--l4-kv-endpoint <host:port>` | Empty (disabled) | Optional L4 remote LAN SSD cache node address |
| `--l4-bandwidth-mbps <n>` | `100.0` | Estimated L4 remote link bandwidth cap in MB/s (`(0.0, 100000.0]`) |
| `--default-temperature <n>` | From `generation_config.json` | Default sampling temperature when omitted by the client |
| `--max-connections <n>` | `128` | Maximum concurrent TCP connections; excess connections receive HTTP `503` with `Retry-After` |
| `--max-body-bytes <bytes>` | `16777216` | Maximum request body size (default `16 MiB`; excess returns `413`) |
| `--read-timeout-ms <ms>` | `30000` | Request read timeout to protect against slow clients (returns `408`) |
| `--write-timeout-ms <ms>` | `30000` | Response write timeout |
| `--shutdown-timeout-ms <ms>` | `5000` | Maximum wait time for in-flight requests to finish after receiving a shutdown signal |
| `--api-key <secret>` | Empty (auth off) | Enables `Authorization: Bearer <secret>` authentication (also via `Q4_API_KEY`); **only** `/health`, `/ping`, `/ready` (`GET`/`HEAD`), and `OPTIONS` preflight requests are exempt. `/metrics` and `/version` require the Bearer token |
| `--cors-origin <origin>` | `*` | Allowed CORS origin (`*`, single origin, comma-separated list, or empty to disable) |
| `--log-format <text\|json>` | `text` | Log output format; `json` emits single-line JSON and omits API keys, prompts, completions, and tool arguments |
| `--dry-run` | `false` | CPU-only simulation mode (0 VRAM) for integration tests |

#### Tiered KV Cache and Weight Updates

`q4_serve`, `q4_cli` and `q4_bench` read `Q4_KV_MODEL_REVISION`. Assign a unique, stable identifier to each checkpoint. All inference processes sharing a cache must use the same identifier for the same checkpoint. Changing the identifier isolates requests under separate cache keys. The engine does not compute a revision from weight files. When the variable is unset or empty, cache keys cannot distinguish checkpoints sharing the same model name and configuration. Benchmark JSON includes any nonempty revision, so choose a non-sensitive identifier.

When Qwen4 or Muse request settings do not match the local session pool configuration, tiered cache reads and writes are skipped. Before writing a remote prefix back into VRAM, the engine verifies the full page chain, input tokens, payload length, and CRC checksum. The C++ option `KvTierConfig::l4_max_promote_bytes` caps serialized payload size per L4 restore at 1 GiB by default (excluding network and transfer staging buffers). Candidates exceeding that limit are skipped and computed locally instead. Setting it to `0` disables L4 reads without changing write policy.

#### Recommended Production Launch Command

```bash
# Set environment variables as needed: Q4_PORT=8000 (or 30099),
# Q4_MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8,
# Q4_GPU_MEMORY_UTILIZATION=0.92, Q4_API_KEY=<your-key>
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 \
MALLOC_MMAP_THRESHOLD_=16777216 \
./build/q4_serve \
  --host 0.0.0.0 \
  --port "${Q4_PORT:-30099}" \
  --model "${Q4_MODEL_DIR:?Please set Q4_MODEL_DIR to the local model directory}" \
  --model-id Qwen4-35B-A3B-FP8 \
  --mtp-depth 3 \
  --max-batch-size 32 \
  --gpu-memory-utilization 0.92 \
  --max-prefill-chunk-with-decode 1024 \
  --decode-steps-per-prefill 2 \
  --short-prefill-fast-tokens 512 \
  --prefix-coalesce-min-tokens 4096 \
  --kv-admission-watermark 0.90 \
  --max-resident-states 64 \
  --scratch-bytes 536870912 \
  --max-connections 128 \
  --shutdown-timeout-ms 15000 \
  --log-format json
```

*For heavy long-context concurrency, add `--ple-on-cpu` to reclaim approximately `1,450` extra KV Cache pages. Keep short-prefill-first and longest-prefix-match admission enabled in production.*

### 1.5 HTTP API Endpoints

| Path | Methods | Description |
|---|---|---|
| `/health`, `/ping` | `GET`, `HEAD` | Liveness check. Connections may fail directly once the listener closes |
| `/ready` | `GET`, `HEAD` | Returns `200` when ready. Load balancers should stop routing new traffic to the instance on `503` or connection failure |
| `/metrics` | `GET` | Prometheus metrics export (`q4engine_` prefix). Requires Bearer auth when `--api-key` is enabled |
| `/version` | `GET` | Engine version metadata |
| `/v1/models`, `/v1/models/{id}` | `GET` | Model listing and lookup (unknown model IDs return standard `404` JSON) |
| `/v1/completions` | `POST` | Text completions (non-streaming and SSE streaming; supports `stream_options.include_usage`) |
| `/v1/chat/completions` | `POST` | Chat completions (non-streaming and SSE streaming, reasoning-tag separation, tool calling, `include_usage`, and `response_format`) |

Common API extensions:
- **`stream_options.include_usage`**: When `true`, appends a token usage chunk at the end of the SSE stream.
- **`response_format={"type":"json_object"}`**: Validates that the output is a valid JSON object without rewriting the user prompt, returning `X-Response-Format-Valid: true|false` in the response headers.
- **Request tracing and proxy compatibility**: Every response echoes a valid `X-Request-Id` (auto-generating `req-*` if omitted). Streaming responses include `X-Accel-Buffering: no` to prevent reverse proxies such as nginx from buffering SSE chunks.
- **Authentication and CORS**: When `--api-key` is set, unauthorized requests return `401` (`/health`, `/ping`, `/ready` for `GET`/`HEAD`, and `OPTIONS` preflight requests are exempt; `/metrics` and `/version` require `Authorization: Bearer <secret>`). When `--cors-origin` is set, browser `OPTIONS` preflight requests are handled automatically.

**Cancellation and disconnects:** During queueing, prefill, and decode, both Qwen4 and Muse poll the cancellation flag roughly every 10 ms while the caller thread waits for the next token. SSE socket probes are throttled separately at 25 ms. Worker threads reclaim cancelled requests at scheduler boundaries; already-submitted GPU kernels and in-flight I/O still run to completion. Half-closing only the client write side still permits reading the response, so a bare TCP FIN is not guaranteed to trigger early cancellation. Confirmed connection errors or server-initiated cancellation can take effect before the first token.

### 1.6 Bundled Operations Assets

| File | Description |
|---|---|
| [ops/q4-serve.service](../ops/q4-serve.service) | `systemd` service unit template (default port `30099`, reads `/etc/default/q4-serve`) |
| [ops/Dockerfile](../ops/Dockerfile) | Multi-stage SM120 production container build (`-j4` + `limit_cuda_compile.sh` concurrency limiter) |
| [ops/docker-compose.prod.yml](../ops/docker-compose.prod.yml) | Reference compose stack: `q4-serve`, Prometheus, and Grafana (optional GPU exporter) |
| [ops/prometheus_alerts.yml](../ops/prometheus_alerts.yml) | **37 alert rules** (single source of truth covering downtime, error rates, `503` throttling, latency, cache/state/connection saturation, speculative accept rate, L2/L4 KV tiering, GPU thermals, and hardware errors) |
| [ops/grafana_q4engine_dashboard.json](../ops/grafana_q4engine_dashboard.json) | **49 Grafana dashboard panels** (37 chart/stat panels + 12 section row headers) |
| [CMakePresets.json](../CMakePresets.json) | Standardized CMake presets (`release`, `release-ninja-ccache`, `cpu-only`) |
| [pyproject.toml](../pyproject.toml) | Python client SDK packaging and pytest configuration |
| [python/q4engine_client/](../python/q4engine_client/) | Zero-dependency stdlib Python client (unit tests in [tests/test_prod_client_sdk.py](../tests/test_prod_client_sdk.py)) |
| [scripts/verify.sh](../scripts/verify.sh) | Unified 0-VRAM check entry point (build, CPU tests, offline SASS checks, pytest, lint/type checks, bash syntax checks, and optional ASan/TSan) |
| [scripts/run_ci_sanitizers.sh](../scripts/run_ci_sanitizers.sh) | CPU-only CI check script (`--sanitizer asan\|tsan`, syntax checks, lint, and client tests) |
| [scripts/run_gpu_sanitizers.sh](../scripts/run_gpu_sanitizers.sh) | Offline SASS check (0 VRAM) plus GPU runtime memory/race sanitizer runner |

---

## 2. `systemd` Deployment Example

### 2.1 Environment File (`/etc/default/q4-serve`)

```ini
# Limit CPU thread pools and tune malloc mmap threshold to reduce jitter
OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1
RAYON_NUM_THREADS=2
MALLOC_MMAP_THRESHOLD_=16777216
# Optional on multi-GPU hosts. Select the device assigned to this service.
# CUDA_VISIBLE_DEVICES=0

# Example sizing (96 GiB GPU running 128K x 32 concurrency)
Q4_HOST=127.0.0.1
Q4_PORT=30099
Q4_MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8
# Optional: when --index is omitted, q4_serve scans *.safetensors in Q4_MODEL_DIR automatically
# Q4_WEIGHTS_INDEX=/etc/q4engine/weights.tsv
Q4_MTP_DEPTH=3
Q4_MAX_BATCH_SIZE=32
Q4_MAX_KV_PAGES=2048
Q4_MAX_RESIDENT_STATES=64
Q4_SCRATCH_BYTES=536870912
Q4_MAX_CONNECTIONS=128
Q4_SHUTDOWN_TIMEOUT_MS=15000
```

### 2.2 Main Service Unit (`/etc/systemd/system/q4-serve.service`)

```ini
[Unit]
Description=Q4Engine Native SM120 Inference Server (Qwen4-35B-A3B-FP8)
After=network-online.target nvidia-persistenced.service
Wants=network-online.target

[Service]
Type=simple
User=q4serve
Group=q4serve
WorkingDirectory=/srv/q4engine
EnvironmentFile=/etc/default/q4-serve

# Prefer root tokenizer.json (e.g., Muse Glimmer); fall back to tokenizer-compat/tokenizer.json (e.g., Qwen4)
ExecStartPre=/bin/sh -c 'test -r "${Q4_MODEL_DIR}/tokenizer.json" || test -r "${Q4_MODEL_DIR}/tokenizer-compat/tokenizer.json"'

ExecStart=/srv/q4engine/build/q4_serve \
  --host ${Q4_HOST} \
  --port ${Q4_PORT} \
  --model ${Q4_MODEL_DIR} \
  --model-id Qwen4-35B-A3B-FP8 \
  --mtp-depth ${Q4_MTP_DEPTH} \
  --max-batch-size ${Q4_MAX_BATCH_SIZE} \
  --max-kv-pages ${Q4_MAX_KV_PAGES} \
  --max-resident-states ${Q4_MAX_RESIDENT_STATES} \
  --scratch-bytes ${Q4_SCRATCH_BYTES} \
  --max-connections ${Q4_MAX_CONNECTIONS} \
  --max-body-bytes 16777216 \
  --read-timeout-ms 30000 \
  --write-timeout-ms 30000 \
  --shutdown-timeout-ms ${Q4_SHUTDOWN_TIMEOUT_MS}

KillSignal=SIGTERM
TimeoutStopSec=30
Restart=on-failure
RestartSec=5
StartLimitIntervalSec=300
StartLimitBurst=5

LimitNOFILE=65536
LimitMEMLOCK=infinity
OOMScoreAdjust=-500

StandardOutput=journal
StandardError=journal
SyslogIdentifier=q4-serve

NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=read-only
ReadOnlyPaths=/path/to/Qwen4-35B-A3B-FP8

[Install]
WantedBy=multi-user.target
```

### 2.3 Health Watchdog Service (`/etc/systemd/system/q4-watchdog.service`)

When `Q4_API_KEY` is enabled, place the same raw token in `/etc/q4engine/metrics.token`, readable only by the watchdog user (for example, mode `0600`). The file must contain a single line without the `Bearer` prefix. Uncomment the environment variable below or pass `--api-key-file` explicitly. Omit it when authentication is disabled. The script re-reads the file on every scrape, passes the token to `curl` over stdin, and sends it only to `/metrics`.

```ini
[Unit]
Description=Q4Engine Health, Metrics, and GPU Watchdog
After=q4-serve.service
BindsTo=q4-serve.service

[Service]
Type=simple
User=root
# Environment=Q4_WATCHDOG_API_KEY_FILE=/etc/q4engine/metrics.token
ExecStart=/srv/q4engine/scripts/health_watchdog.sh \
  --url http://127.0.0.1:30099 \
  --interval 10 \
  --timeout 5 \
  --fail-threshold 3 \
  --backoff-initial 5 \
  --backoff-max 300 \
  --max-restarts 5 \
  --restart-window 1800 \
  --max-kv-util 0.98 \
  --max-state-util 0.98 \
  --max-gpu-temp 88 \
  --service q4-serve.service
Restart=always
RestartSec=5
SyslogIdentifier=q4-watchdog

[Install]
WantedBy=multi-user.target
```

The example above restarts `q4-serve.service` only after three consecutive `/ready` probes report unavailable, connection refused, or timeout. Graceful draining, connection-pool saturation, probe misconfiguration, metrics scrape failures (including `401` and `403`), cache or queue pressure, and GPU diagnostic warnings trigger alerts only. KV pressure calculations subtract reclaimable idle pages. During a sustained alert episode, `--alert-cmd` is invoked once while per-cycle details continue to be logged. `--once` exits non-zero on probe or diagnostic failure and never restarts the service.

Build the server from the checkout with `docker compose -f ops/docker-compose.prod.yml build q4-serve` after setting the required environment variables. The service uses the local tag `q4engine-local:0.2.0` and does not pull a server image. Set `Q4_GPU_ID` to select the single GPU exposed to the container.

With the [Compose template](../ops/docker-compose.prod.yml), `Q4_API_KEY` is shared between `q4-serve` and Prometheus. Prometheus reads the token from `/run/q4_metrics_token` and configures authentication solely for the `q4-serve` scrape job. Protect the environment file and avoid logging rendered Compose output. Validate the file with `docker compose -f ops/docker-compose.prod.yml config --quiet`.

---

## 3. VRAM and Host RAM Capacity Planning

### 3.1 Per-Unit Memory Footprint

| Component | Basis | Exact Bytes | Size |
|---|---|---:|---:|
| Base model weights (text only) | BF16 dense layers + 40 layers of FP8 experts + FP32 scales | `37,870,823,962 B` | `35.27 GiB` |
| Base model weights (with vision tower) | Above + vision weights | `38,763,966,458 B` | `36.10 GiB` |
| Speculative draft layer (when enabled) | 1 shared draft layer | `912,139,776 B` | `0.85 GiB` |
| 1 KV Cache page (`2,112` tokens) | NVFP4 main KV + FP8 index cache | `12,840,960 B` | **`12.246 MiB`** |
| 1 resident state slot | 30-layer GDN FP32 state + conv + PLE history + QSA tail | `64,544,976 B` | **`61.555 MiB`** |
| Layer-1 PLE lookup table | 128-shard FP8 table | `20,480,458,752 B` | `19.07 GiB` |

Pages per sequence = `ceil(length / 2,112)`:
- `1M` (`1,048,576` tokens): **`497` pages** (`~6.086 GiB`)
- `128K` (`131,072` tokens): **`63` pages** (`~771.5 MiB`)
- `32K` (`32,768` tokens): **`16` pages** (`~195.9 MiB`)

### 3.2 Recommended Deployment Profiles (PLE on CPU; add `19.07 GiB` if kept in VRAM)

| Profile | Workload | MTP Depth | Max Batch | KV Pages | State Slots | Weights | KV Pool | State Pool | Scratch + Graphs | Est. VRAM | Headroom |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1M` single** | Single 1M-token sequence | `0` | `4` | `512` | `16` | `36.10 GiB` | `6.12 GiB` | `0.96 GiB` | `1.50 GiB` | **`44.69 GiB`** | **`50.91 GiB`** |
| **`1M × 4`** | Up to four 1M-token sequences | `3` | `8` | `2048` | `32` | `36.95 GiB` | `24.49 GiB` | `1.92 GiB` | `2.50 GiB` | **`65.87 GiB`** | **`29.73 GiB`** |
| **`128K × 32` (no MTP)** | 32 concurrent 128K sequences | `0` | `32` | `2048` | `64` | `36.10 GiB` | `24.49 GiB` | `3.85 GiB` | `3.00 GiB` | **`67.44 GiB`** | **`28.15 GiB`** |
| **`128K × 32` (MTP-3)** | 32 concurrent 128K + 32 idle cached tails | `3` | `32` | `2048` | `64` | `36.95 GiB` | `24.49 GiB` | `3.85 GiB` | `3.00 GiB` | **`68.29 GiB`** | **`27.30 GiB`** |
| **`128K × 32 + 3K out`** | 32 long-input / long-output sequences | `3` | `32` | `2240` | `80` | `36.95 GiB` | `26.79 GiB` | `4.81 GiB` | `3.00 GiB` | **`71.55 GiB`** | **`24.04 GiB`** |
| **Balanced mix** | `4K–128K` chat and coding mix | `3` | `32` | `1536` | `64` | `36.95 GiB` | `18.37 GiB` | `3.85 GiB` | `2.00 GiB` | **`61.17 GiB`** | **`34.43 GiB`** |
| **High-concurrency short** | `4K–16K` high-concurrency chat | `3` | `64` | `1024` | `96` | `36.95 GiB` | `12.25 GiB` | `5.77 GiB` | `2.50 GiB` | **`57.47 GiB`** | **`38.12 GiB`** |

> **Sizing guideline:** Always keep at least `10–15 GiB` of VRAM headroom for the CUDA context and peak prefill workspace allocations.

---

## 4. Monitoring Metrics and Alerting

### 4.1 Prometheus Metrics Exported on `/metrics`

| Metric | Type | Description |
|---|---|---|
| `q4engine_requests_total` | counter | Total HTTP requests handled |
| `q4engine_requests_active` | gauge | Requests currently in flight (includes the active `/metrics` scrape itself) |
| `q4engine_requests_queued` | gauge | Requests waiting for scheduling |
| `q4engine_requests_error_total` | counter | Total failed requests (`4xx`/`5xx`) |
| `q4engine_requests_cancelled_total` | counter | Requests cancelled by client disconnect or server shutdown |
| `q4engine_requests_rejected_503_total` | counter | Requests rejected with HTTP `503` due to connection limits or shutdown |
| `q4engine_connections_active` / `_max` | gauge | Active TCP connections and configured connection limit |
| `q4engine_prompt_tokens_total` | counter | Total prompt tokens processed |
| `q4engine_completion_tokens_total` | counter | Total completion tokens committed |
| `q4engine_prefill_tokens_total`, `q4engine_decode_tokens_total` | counter | Prompt and output tokens tallied at request completion (prompt count includes cache hits) |
| `q4engine_backend_prefill_tokens_total`, `q4engine_backend_decode_tokens_total` | counter | Backend prefill and decode progress per step, used to detect stalled long requests |
| `q4engine_prefix_hit_tokens_total`, `q4engine_resident_tail_hits_total` | counter | Prefix cache hit tokens and exact resident tail-state hits |
| `q4engine_mtp_accepted_tokens_total`, `q4engine_mtp_rejected_tokens_total` | counter | Speculative tokens accepted and rejected |
| `q4engine_mtp_accept_rate` | gauge | Cumulative speculative accept rate (`0` to `1`) |
| `q4engine_ttft_seconds_sum`, `q4engine_ttft_seconds_count`, `q4engine_ttft_ms_avg` | counter/gauge | Time-to-first-token statistics |
| `q4engine_tpot_seconds_sum`, `q4engine_tpot_seconds_count`, `q4engine_tpot_ms_avg` | counter/gauge | Time-per-output-token statistics |
| `q4engine_kv_pages_used` / `q4engine_kv_pages_total` | gauge | Used and total KV Cache pages |
| `q4engine_kv_pages_reclaimable_idle` | gauge | Idle KV Cache pages immediately reclaimable under LRU eviction |
| `q4engine_resident_states_used` / `q4engine_resident_states_total` | gauge | Used and total resident state slots |
| `q4engine_scheduler_active_requests`, `q4engine_scheduler_waiting_requests` | gauge | Scheduler active and waiting request counts |
| `q4engine_mixed_batch_steps_total` | counter | Steps executing combined prefill and decode |
| `q4engine_mixed_batch_decode_tokens_total` | counter | Decode tokens processed in mixed-batch steps |
| `q4engine_mixed_batch_prefill_tokens_total` | counter | Prefill tokens processed in mixed-batch steps |
| `q4engine_tree_mtp_steps_total` | counter | Dual-branch tree speculative verification steps |
| `q4engine_tree_mtp_branch_b_wins_total` | counter | Times branch B won in dual-branch tree speculative verification |
| `q4engine_spec_tool_hits_total` | counter | Tool-call template speculation hits |
| `q4engine_mixed_mtp_steps_total` | counter | Mixed-batch steps running multi-step speculative verification |
| `q4engine_dflash_drafted_tokens_total`, `q4engine_dflash_accepted_tokens_total`, `q4engine_dflash_verify_steps_total` | counter | DFlash2 drafted tokens, accepted tokens, and verification steps |
| `q4engine_kv_tier_enabled`, `q4engine_kv_tier_l4_enabled`, `q4engine_kv_tier_l4_circuit_open` | gauge | L2/L4 KV tier enablement and L4 circuit-breaker state (`1` = paused after repeated errors) |
| `q4engine_kv_tier_l2_capacity_bytes`, `q4engine_kv_tier_l2_used_bytes`, `q4engine_kv_tier_l2_entries` | gauge | L2 host-RAM cache capacity, used bytes, and entry count |
| `q4engine_kv_tier_l2_hits_total`, `q4engine_kv_tier_l2_misses_total`, `q4engine_kv_tier_l2_evictions_total` | counter | L2 host-RAM cache hits, misses, and evictions |
| `q4engine_kv_tier_l4_hits_total`, `q4engine_kv_tier_l4_io_errors_total` | counter | L4 remote cache hits and I/O errors |
| `q4engine_kv_tier_promote_hits_total`, `q4engine_kv_tier_promote_tokens_total`, `q4engine_kv_tier_promote_bytes_total`, `q4engine_kv_tier_promote_cost_skips_total`, `q4engine_kv_tier_promote_crc_errors_total` | counter | Tiered-cache restores from RAM/remote to VRAM: hits, restored tokens/bytes, cost-based skips, and CRC errors |
| `q4engine_kv_tier_write_through_completed_total`, `q4engine_kv_tier_write_through_dropped_total`, `q4engine_kv_tier_write_through_bytes_total` | counter | Background backup writes completed, dropped, and bytes written |
| `q4engine_kv_tier_pending_writes`, `q4engine_kv_tier_pending_bytes` | gauge | In-flight export, queued, and writing tasks plus reserved serialized bytes (default caps when enabled: 64 tasks, 256 MiB; excess backups are skipped) |
| `q4engine_kv_tier_tail_index_bytes` | gauge | Accounted tail-state index bytes (default cap: 16 MiB, excluding allocator overhead) |
| `q4engine_kv_tier_tail_index_evictions_total` | counter | Cumulative entries evicted from the tail-state index |
| `q4engine_session_prefix_hits_total` | counter | Total prefix/tail cache hits |
| `q4engine_session_prefix_tokens_matched_total` | counter | Cumulative prompt tokens reused from cache |
| `q4engine_session_prefix_evictions_total` | counter | Prefix cache pages evicted |
| `q4engine_session_idle_state_evictions_total` | counter | Idle resident state slots evicted |
| `q4engine_session_idle_page_evictions_total` | counter | Idle KV Cache pages evicted |
| `q4engine_scheduler_deadline_aging_promotions_total` | counter | Priority promotions performed to prevent request starvation |
| `q4engine_scheduler_rejected_backpressure_total` | counter | Requests rejected when the waiting queue hit its soft cap |
| `q4engine_hy41_scheduler_prefill_steps_total` | counter | Scheduler steps executing at least one Hy4.1 prefill item |
| `q4engine_hy41_scheduler_multi_prefill_steps_total` | counter | Scheduler steps executing two or more Hy4.1 prefill items |
| `q4engine_hy41_scheduler_prefill_items_total` | counter | Total Hy4.1 prefill items executed across scheduler steps |
| `q4engine_hy41_scheduler_mixed_prefill_decode_steps_total` | counter | Scheduler steps executing mixed Hy4.1 prefill and autoregressive decode items in one forward batch |
| `q4engine_hy41_dfly2_wanted_verify_rows_total` | counter | Total DFly2.1 verification rows requested by active items |
| `q4engine_hy41_dfly2_actual_verify_rows_total` | counter | Total DFly2.1 verification rows executed including uniform padding |
| `q4engine_uptime_seconds` | gauge | Process uptime in seconds |

### 4.2 Alert Rules (Single Source of Truth: [ops/prometheus_alerts.yml](../ops/prometheus_alerts.yml))

All **37** Prometheus alert rules live exclusively in [ops/prometheus_alerts.yml](../ops/prometheus_alerts.yml) rather than being duplicated inline here, preventing threshold drift. They cover:

- **Availability and errors**: `Q4ServeDown`, elevated error rates, HTTP `503` throttling, and connection-pool saturation;
- **Capacity and state**: KV Cache utilization, resident state-slot utilization, and scheduler queue buildup (see the YAML file for exact thresholds);
- **Performance and stalls**: Elevated TTFT/TPOT latency, low speculative accept rate, and active requests making no token progress;
- **Tiered cache and hardware**: L2/L4 KV tier circuit breaker open and CRC errors, GPU overheating, and uncorrected double-bit ECC errors.

Before deploying alert changes, edit [ops/prometheus_alerts.yml](../ops/prometheus_alerts.yml) directly and validate with `promtool check rules ops/prometheus_alerts.yml`.

---

## 5. Graceful Restarts and Pre-Cutover Validation

### 5.1 Graceful Shutdown Sequence

1. For planned maintenance, remove the instance from load-balancer rotation before sending `SIGTERM` or `SIGINT`.
2. The server closes its listening socket and refuses new connections. New connection attempts may fail immediately rather than returning `503`.
3. In-flight requests are given up to `--shutdown-timeout-ms` (`15000 ms` recommended in production) to complete. SSE streams finishing normally still emit their finish reason, optional usage chunk, and `[DONE]`.
4. After the deadline expires, remaining connections are forcibly closed and cancellation is signaled. The process still waits for the backend to observe cancellation and release resources, so total exit time may exceed `--shutdown-timeout-ms`. Leave headroom in the service manager's hard kill timeout.

### 5.2 Rolling Restart Across Replicas

The HTTP commands in Sections 5 and 6 assume an authenticated pre-production server using the single-line token file from Section 2.3. Omit `--api-key-file` or `--q4-api-key-file` when auth is disabled. Scripts only read explicitly supplied files. If the reference server requires auth, pass its token separately via `--ref-api-key-file`.

```bash
# 1. Confirm peer replicas are healthy
curl -sf http://<peer-host>:30099/ready | jq .

# 2. Pause the watchdog to prevent spurious restarts
sudo systemctl stop q4-watchdog.service

# 3. Restart the service gracefully
sudo systemctl restart q4-serve.service

# 4. Wait until ready
until curl -sf http://127.0.0.1:30099/ready | grep -q '"ready":true'; do
  sleep 2
done

# 5. Run a quick smoke check (do not run chaos injection against live traffic)
./scripts/prod_soak_test.py --url http://127.0.0.1:30099 \
  --api-key-file /etc/q4engine/metrics.token \
  --skip-chaos --soak-requests 20 --soak-concurrency 4

# 6. Resume the watchdog
sudo systemctl start q4-watchdog.service
```

### 5.3 Canary and Pre-Cutover Checklist

1. Confirm you have an authorized exclusive window and an idle GPU, then run engine-level benchmarks first:
   ```bash
   flock /tmp/q4_gpu.lock ./build/q4_bench --mode multi-concurrency-soak --mtp-depth 3 --json > .local/bench-soak.json
   flock /tmp/q4_gpu.lock ./build/q4_bench --mode hybrid-spec --mtp-depth 3 --json > .local/bench-hybrid.json
   ```
2. After the engine-level benchmarks finish, launch the candidate build on test port `30099` under `flock /tmp/q4_gpu.lock`.
3. While the candidate holds the GPU lock, send only HTTP requests to it. Do not launch another inference or inspection process on the same GPU.
   ```bash
   # Functional checks + API extensions + 8K/32K long context + fault recovery + 100-request mixed soak + zero-leak check
   ./scripts/prod_soak_test.py --url http://127.0.0.1:30099 \
     --api-key-file /etc/q4engine/metrics.token \
     --soak-requests 100 --check-openai-ext --long-context \
     --json-out .local/soak-pre-cutover.json

   # Parallel parity comparison against a reference server (when reachable)
   ./scripts/vllm_parity_bench.py \
     --q4-url http://127.0.0.1:30099 \
     --q4-api-key-file /etc/q4engine/metrics.token \
     --ref-url "${Q4_REFERENCE_URL:?Please set the reference server URL}" \
     --json-out .local/parity-pre-cutover.json
   ```
4. Check the JSON reports for failed requests, resource leaks, long-context recall and output mismatches. Compare throughput and TTFT and TPOT percentiles with your deployment requirements.
5. Shift traffic only after these checks pass. Keep the serving binary and configuration available for rollback.

---

## 6. Troubleshooting

The Bash examples below reuse the same metrics helper against the test port. When auth is enabled, point `Q4_WATCHDOG_API_KEY_FILE` at the token file from Section 2.3.

```bash
q4_fetch_metrics() {
  local url=http://127.0.0.1:30099/metrics
  if [[ -n "${Q4_WATCHDOG_API_KEY_FILE:-}" ]]; then
    local token
    token="$(<"$Q4_WATCHDOG_API_KEY_FILE")" || return 1
    [[ -n "$token" && "$token" != *[[:cntrl:][:space:]]* ]] || return 1
    curl -q -fsS --header @- "$url" <<< "Authorization: Bearer $token"
  else
    curl -q -fsS "$url"
  fi
}
```

### 6.1 Frequent `HTTP 503` Responses

```bash
curl -i http://127.0.0.1:30099/ready
q4_fetch_metrics | grep -E 'connections_|rejected_503|scheduler_|requests_queued'
```
- **Common causes and fixes**:
  1. Server starting up or shutting down: inspect `journalctl -u q4-serve -n 50`.
  2. TCP connection pool exhausted: check for leaked client connections (`ss -tan state established '( sport = :30099 )'`), or raise `--max-connections` and `LimitNOFILE`.
  3. Traffic spike exceeding capacity: rate-limit concurrency at the upstream gateway instead of pushing `--max-batch-size` past safe VRAM limits.

### 6.2 Elevated TTFT or Stuttering Decode

```bash
q4_fetch_metrics | grep -E 'ttft|tpot|prefix_hit|mtp_accept|scheduler_|kv_pages|backend_'
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv
journalctl -u q4-serve -n 40 | grep '\[req\]'
```
- **Common causes and fixes**:
  1. Frequent prefix-cache eviction: if KV pages are tight, increase `--max-kv-pages` / `--max-resident-states` within VRAM limits, or keep client system-prompt ordering stable.
  2. Large prefills blocking short requests: verify defaults remain active (`--max-prefill-chunk-with-decode 1024`, `--decode-steps-per-prefill 2`, `--short-prefill-fast-tokens 512`; keep short-prefill-first enabled).
  3. GPU thermal or power throttling: inspect cooling if temperature exceeds `85°C` or throttle flags are active.
  4. CPU thread oversubscription: confirm `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` are set.

### 6.3 Near-Full KV Pages or State Slots / Suspected Leak

```bash
q4_fetch_metrics | grep -E 'kv_pages|resident_states|scheduler_active|requests_active|cancelled|backend_'
./scripts/prod_soak_test.py --url http://127.0.0.1:30099 \
  --api-key-file /etc/q4engine/metrics.token \
  --skip-chaos --soak-requests 10 --json-out .local/leak-check.json
```
- **How to tell**:
  - **Normal caching**: Completed requests leave pages accounted in `kv_pages_used` as **reclaimable idle history**. When idle, `q4engine_scheduler_active_requests` should be `0`, and repeating the probe should not grow usage monotonically.
  - **Actual leak**: Active requests remain stuck with zero token progress while idle, or page usage rises strictly after disconnected streams. Capture `/metrics` and the last 200 log lines before performing a graceful restart.

### 6.4 Crashes, Out-of-Memory Kills, or GPU Hardware Errors

```bash
journalctl -u q4-serve -n 100 --no-pager
dmesg -T | grep -iE 'NVRM: Xid|Out of memory|Killed process' | tail -n 30
nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total,ecc.errors.uncorrected.aggregate.total --format=csv
```
- **Actions**:
  1. Host OOM kill: ensure at least `24 GiB` of host RAM headroom remains beyond the PLE table and confirm `OOMScoreAdjust=-500`.
  2. VRAM allocation failure at startup: re-check page and state-slot counts using `q4_cli --dry-run --print-budget` against Section 3.2.
  3. Uncorrected ECC errors or fatal `Xid` events (such as 48/63/79/95): drain traffic immediately and reset the GPU or reboot the host before returning the node to service.

### 6.5 Output Quality Issues, Tool-Call Parse Failures, or Garbled Text

- Check request logs for `tool_parse_fail > 0`, `unclosed_tool=1`, or invalid sampling parameters.
- Run `./scripts/prod_soak_test.py --url http://127.0.0.1:30099 --api-key-file /etc/q4engine/metrics.token --only-functional` for a quick functional check.
- Verify integrity of the model directory (`*.safetensors` shards and checksums, plus the optional `--index` file if used) and confirm strict FP32 accumulation was not disabled at build time.

### 6.6 Surge of Slow Clients or Malformed Requests (`408` / `413` / `422`)

- The server terminates slow clients on timeout (`408`), rejects oversized bodies (`413`), rejects invalid JSON/UTF-8 (`400`), and rejects invalid sampling parameters (`422`) without stalling GPU scheduling. If connection slots approach capacity, tighten timeouts and per-IP concurrency limits at the reverse proxy.
