# Contributing to Q4Engine

Thank you for contributing to Q4Engine! This guide covers supported build environments, verification commands, precision baselines, codebase navigation, and pull request expectations.

---

## Supported Environments

- **Operating System:** Ubuntu 24.04 (Linux x86_64)
- **Build Tools:** CMake 3.25+, `g++` 12+ (C++20), OpenSSL development headers (`libssl-dev`), optional `ninja-build` and `ccache`
- **GPU Toolchain (optional for CPU-only contributors):** CUDA Toolkit 12.8+ targeting **SM120 (Blackwell)**, e.g. NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- **Python (SDK, scripts, tests):** Python 3.10+ (install dev tools with `pip install -e ".[dev]"`)

Contributors without an SM120 GPU can build and run the full CPU test suite using `-DQ4_CUDA=OFF` (see the `cpu-only` preset below).

---

## Quick Build & 0-VRAM Verification

`CMakePresets.json` defines three standard presets:

| Preset | Generator | CUDA | Build Dir | Purpose |
|---|---|---|---|---|
| `cpu-only` | Unix Makefiles | `OFF` | `build-cpu/` | Pure CPU build and unit tests (no CUDA toolchain needed) |
| `release` | Unix Makefiles | `ON` | `build/` | Default SM120 CUDA Release build |
| `release-ninja-ccache` | Ninja + `ccache` | `ON` | `build-ninja/` | Faster incremental SM120 builds (`ccache` hits bypass the `nvcc` limiter) |

### CPU-Only Build and Test (no GPU required)

```bash
cmake --preset cpu-only
cmake --build build-cpu -j4 --target engine_all
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ctest --test-dir build-cpu -L cpu --no-tests=error --output-on-failure
```

Model-backed Qwen4 tests use safetensors by default. Configure CMake with `-DQ4_MODEL_DIR=/path/to/checkpoint` and optionally `-DQ4_MODEL_INDEX=/path/to/weights.tsv`. The index can also be supplied at test time through `Q4_WEIGHTS_INDEX`.

### Unified 0-VRAM Verification Script

`./scripts/verify.sh` chains every check that requires zero GPU memory:

1. Locked C++20/CUDA build (`-j4 --target engine_all`)
2. CPU-only CTest suite (`-L cpu --no-tests=error --output-on-failure`)
3. Offline `cuobjdump` compiled GPU instruction check (`./scripts/run_gpu_sanitizers.sh --sass-only`)
4. Python tests (`python3 -m pytest -q`)
5. Python lint and type checks (`ruff` and `mypy`, when installed)
6. Shell syntax check (`bash -n` on each script)

```bash
./scripts/verify.sh                  # Full 0-VRAM check against build/
./scripts/verify.sh --with-asan      # Also run ASan + LSan + UBSan on CPU tests
./scripts/verify.sh --with-tsan      # Also run TSan on CPU tests
./scripts/verify.sh --build-dir build-cpu --skip-sass
```

For runtime memory or threading changes, run the standalone sanitizer script directly:

```bash
./scripts/run_ci_sanitizers.sh --sanitizer asan --jobs 4 --remove-build
./scripts/run_ci_sanitizers.sh --sanitizer tsan --jobs 4 --remove-build
```

### Build Concurrency and Locking

Compiling large SM120 CUDA translation units uses substantial host RAM. Always keep these limits:

- **Total build parallelism:** cap at `-j4`.
- **Concurrent `nvcc` jobs:** capped at **2** automatically via `scripts/limit_cuda_compile.sh` (registered as `CMAKE_CUDA_COMPILER_LAUNCHER`; when using `ccache`, cache hits bypass the lock via `CCACHE_PREFIX`).
- **Serialization locks:** serialize builds writing to `build/` with `flock /tmp/q4_build.lock`, and serialize GPU tests/benchmarks (only when the GPU is idle and no production server is running) with `flock /tmp/q4_gpu.lock`.

```bash
CUDA_VISIBLE_DEVICES='' flock /tmp/q4_build.lock cmake --build build -j4 --target engine_all
```

Never run `compute-sanitizer` or `ncu` concurrently or while a production server is serving traffic.

---

## Precision Baselines & Offline Instruction Checks

Performance changes must preserve the engine's numerical and model-semantics baselines:

- **MoE routed experts (Qwen4):** native **FP8 E4M3** weights with original **FP32 `128x128` block scales**. Do not re-encode scales to 8-bit exponent-only (`E8M0`) formats or lower expert precision.
- **Dense layers and main `lm_head`:** **BF16** storage with **strict FP32 accumulation**. Do not substitute reduced-precision TF32 matrix instructions for FP32 accumulation.
- **GDN recurrent state:** strictly **FP32** across all 30 gated delta-net layers.
- **QSA sparse attention:** **NVFP4** primary KV cache with **FP8** index cache (top-512 block selection, compression ratio 4) preserving full 1,048,576-token context support.
- **Speculative decoding verification (MTP / DFlash2 / DFly2):** lightweight heads (such as 4-bit `lm_head`) may only propose drafts. Final verification must use the main BF16 `lm_head` and remain lossless (exact token match in greedy mode; unbiased distribution in stochastic sampling).

When modifying any `.cu` or `.cuh` file, run the offline compiled GPU instruction check (0 VRAM):

```bash
./scripts/run_gpu_sanitizers.sh --sass-only --build-dir build
```

All `.cu.o` objects must pass with zero violations:

- `STACK:0` — no per-thread stack frames
- `LOCAL:0` — no local memory allocations
- `LDL/STL:0` — no register spilling to local memory
- `STG.E.EF:0` — no accidental evict-first global stores
- `TF32:0` — no reduced-precision TF32 MMA instructions

---

## Codebase Navigation

`native/engine/` follows a strict 5-layer, one-way dependency architecture (`apps -> models + tokenizer -> ops -> core`):

| Layer / Path | Responsibility |
|---|---|
| `native/engine/core/` | Model spec parsing (`model_spec`), backend registry (`model_registry`), parallel weight loader (`fast_loader`), paged session pool, tiered KV cache (`kv_tier/`), continuous batching scheduler, HTTP/SSE server, JSON & image codecs |
| `native/engine/ops/` | Shared SM120 operators: BF16 GEMM (`gemm*.cu`), NVFP4 GEMM (`nvfp4_*.cu`), paged GQA attention (`paged_gqa_*.cuh`), lossless sampler (`sampler.cu`) |
| `native/engine/tokenizer/` | Generic C++20 `BpeTokenizer`, `IChatTokenizerAdapter`, and `ChatAdapterRegistry` |
| `native/engine/models/qwen4/` | Qwen4-35B-A3B-FP8 plugin (40 layers: 30 GDN + 10 QSA, FP8 MoE, HC, PLE, MTP & DFlash2 speculative decoding) |
| `native/engine/models/muse/` | Muse-Glimmer-1.5-30B-NVFP4 plugin (52 layers, BF16/NVFP4 paged KV, DFlash2-16 speculative decoding) |
| `native/engine/models/hy41/` | Hy4.1-flash-INT4 plugin (multimodal SigLIP2 vision encoder, iHC, FP8 linear, INT4 LatentMoE, MLA/SWA/IndexPool attention, native BF16 Engram, DFly2.1 drafter) |
| `native/engine/apps/` | Model-agnostic CLI binaries: `q4_cli`, `q4_serve`, `q4_bench` (plus per-model benchmark suites) |
| `python/q4engine_client/` | Zero-dependency Python 3.10+ HTTP/SSE client SDK (sync/streaming, tool calls, `<think>` parsing, metrics parser) |
| `tests/` | Python SDK/script tests (`tests/test_*.py`) and C++/CUDA unit tests (`tests/native/`) |
| `ops/` & `scripts/` | Production Dockerfile, Docker Compose, systemd unit, Prometheus alerts, Grafana dashboard, and build/verification/soak scripts |

### Notable Large CUDA Kernel Files

Newcomers editing GPU kernels will spend most of their time in these files:

- **Qwen4:** `native/engine/models/qwen4/gdn.cu` (~11.0k lines), `moe.cu` (~10.9k), `qsa.cu` (~7.2k), `engine_dflash2.cu` (~6.9k), `engine.cu` (~6.4k), `engine_mtp.cu` (~5.8k), `dflash2.cu` (~5.6k), `hc.cu` (~5.1k), `mtp.cu` (~4.8k)
- **Hy4.1:** `native/engine/models/hy41/dfly2.cu` (~6.7k lines), `mla_attn.cu` (~5.4k), `moe.cu` (~4.9k), `engine.cu` (~4.7k), `fp8_linear.cu` (~4.4k), `engram.cu` (~4.2k), `ihc.cu` (~4.1k)
- **Muse:** `native/engine/models/muse/cuda_backend.cu` (~3.2k lines), `engine.cu` (~2.6k)
- **Shared ops:** `native/engine/ops/sampler.cu` (~4.4k lines), `nvfp4_w4a16_detail.cuh` (~162 KB), `paged_gqa_decode.cuh` (~117 KB)

---

## Code Formatting & Style

- **C++ / CUDA:** follow `.clang-format` (LLVM base, C++20, 4-space indent, 100-column limit, left pointer/reference alignment) and `.editorconfig`. Use plain, descriptive comments without internal shorthand or tracking codes.
- **CMake / YAML / JSON / Shell:** 2-space indent (LF endings, final newline) per `.editorconfig`.
- **Python:** follow `pyproject.toml` configuration for `ruff` (`py310`, line length 100, rules `E,F,I,W,B,UP`) and `mypy` (`disallow_untyped_defs = true`, `strict_equality = true`).
  ```bash
  ruff check python scripts tests examples
  mypy python/q4engine_client
  ```
- **Model weights:** never modify files inside model directories.
- **Large outputs:** keep benchmark logs and temporary artifacts in `.local/` (gitignored) and clean them up before opening a PR.

---

## Pull Request Checklist

- [ ] Changes stay focused and follow the 5-layer dependency direction (`apps -> models + tokenizer -> ops -> core`).
- [ ] Built with `-j4` (zero new warnings) and verified with `./scripts/verify.sh` (or CPU preset build + `ctest -L cpu` if no CUDA toolchain is available).
- [ ] If CUDA kernels (`.cu`/`.cuh`) were touched: offline compiled GPU instruction check (`./scripts/run_gpu_sanitizers.sh --sass-only`) passes with `STACK:0`, `LOCAL:0`, `LDL/STL:0`, `STG.E.EF:0`, `TF32:0`.
- [ ] If concurrency, memory management, HTTP/SSE, or Python SDK code was touched: ASan/TSan (`./scripts/run_ci_sanitizers.sh`) and `python3 -m pytest -q` pass.
- [ ] Performance claims include reproducible before/after measurements on identical hardware, workloads, and precision settings.
- [ ] Documentation and comments are clear and free of personal paths or internal shorthand.
