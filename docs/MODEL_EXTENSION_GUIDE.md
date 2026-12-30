# Model Extension and Fast Cold-Start Guide

This guide describes **Q4Engine**'s 5-layer SM120 (NVIDIA Blackwell) multi-model architecture, its parallel checkpoint loader, and the standard 5-step checklist for integrating a new model architecture (using `Muse-Glimmer-1.5-30B-NVFP4` with `DFlash2-16` parallel speculative drafting as the blueprint).

---

## 1. Five-Layer SM120 Architecture and Dependency Rules

All engine sources under `native/engine/` are organized into 5 strictly layered modules with **one-way downward dependencies only**. Core and operator layers must never include model-specific headers:

```mermaid
flowchart TD
    apps["5. apps/ (cli, serve, bench)<br/>Model-agnostic entrypoints, --arch, parallel cold-start"]
    models["4. models/ (qwen4/, muse/, hy41/, gptoss/, ...)<br/>Isolated architecture plugins: weights, kernels, CUDA backends"]
    tok["3. tokenizer/<br/>Generic BpeTokenizer (Qwen4 / O200k)<br/>IChatTokenizerAdapter / ChatAdapterRegistry"]
    ops["2. ops/<br/>Shared SM120 kernels (gemm, nvfp4_gemm, paged_gqa_attn, moe_routing, mxfp4_moe, sampler)"]
    core["1. core/<br/>ModelSpec / ModelBackendRegistry / fast_loader<br/>SessionPool / Scheduler / HTTP Server / app_backend"]

    apps --> models
    apps --> tok
    apps --> core
    models --> ops
    models --> core
    tok --> core
    ops --> core
```

| Layer | Directory & CMake Entry | Key Files & Responsibilities | Forbidden Dependencies |
|---|---|---|---|
| **Core** | `native/engine/core/`<br/>`cmake/core.cmake` (`q4_engine_core`) | `model_spec.{hpp,cpp}` (parses `config.json` / `generation_config.json`), `model_registry.hpp` (`ModelBackendRegistry`), `fast_loader.{hpp,cu}` (parallel cold-start loader), `session.{hpp,cpp}` (paged KV & pure-attention/hybrid state management), `scheduler.{hpp,cpp}` (continuous batching), `server.{hpp,cpp}` (HTTP/SSE), `app_backend.hpp` (`IEngineBackend`, `DryRunBackend`, budget estimator), `arena.hpp`, `dtype.hpp`, `weight_budget.hpp`, `spec_drafter.hpp` | `models/*`, `tokenizer/*`, `apps/*` |
| **Ops** | `native/engine/ops/`<br/>`cmake/ops.cmake` (`q4_engine_ops`) | `gemm.{hpp,cu}`, `nvfp4_gemm.{hpp,cu}`, `paged_gqa_attn.hpp`, `moe_routing.{hpp,cu}`, `mxfp4_moe.{hpp,cu}`, `sampler.{hpp,cu}`: shared SM120 GEMM, GQA attention, MoE routing/MXFP4, and lossless sampling kernels | `models/*`, `tokenizer/*`, `apps/*` |
| **Tokenizer** | `native/engine/tokenizer/`<br/>`cmake/tokenizer.cmake` (`q4_engine_tokenizer`) | `tokenizer.{hpp,cpp}` (generic C++20 `BpeTokenizer` detecting `PretokenizerKind::Qwen4` / `PretokenizerKind::O200k`), `chat_adapter.{hpp,cpp}` (`IDecodeStream`, `IChatTokenizerAdapter`, `ChatAdapterRegistry`, `HarmonyChatAdapter`, `create_chat_adapter()`) | `models/*`, `apps/*` |
| **Models** | `native/engine/models/<arch>/`<br/>`cmake/models.cmake` | Isolated per-architecture plugins: built-in plugins include `models/qwen4/`, `models/muse/` (see [MUSE_GLIMMER_SM120.md](MUSE_GLIMMER_SM120.md)), `models/hy41/`, and `models/gptoss/` (see [GPTOSS_SM120.md](GPTOSS_SM120.md)). Exposed to `apps/` via the global CMake property `Q4_MODEL_BACKEND_TARGETS` | Other model plugins, `apps/*` |
| **Apps** | `native/engine/apps/`<br/>`cmake/apps.cmake` | Model-agnostic `cli.cpp` (`q4_cli`), `serve.cpp` (`q4_serve`), `bench.cpp` (`q4_bench`). Supports `--arch <name>` override, parallel cold-start loading, and `StartupTimer` profiling | Private model headers (dispatches via `IEngineBackend` and `IChatTokenizerAdapter`) |

### Key Naming and Compatibility Conventions

- **Canonical header paths**: Include relative to `native/` (e.g., `"engine/core/model_spec.hpp"`, `"engine/ops/gemm.hpp"`, `"engine/tokenizer/chat_adapter.hpp"`, `"engine/models/qwen4/engine.hpp"`).
- **Chat types**: Defined centrally in `engine/core/chat_types.hpp`. HTTP, tokenizer, and chat adapters share `ChatMessage` and `ToolCall` so they can coexist in the same translation unit. Prefer designated initializers for `id`, `name`, and `arguments` on `ToolCall` (`type` defaults to `"function"`).
- **CMake target**. `q4_engine_runtime` is an `INTERFACE` target for `q4_engine_core`. When `--arch` is omitted, architecture is auto-detected from `<model_dir>/config.json`, falling back to Qwen4 defaults when config is absent for CPU dry-run tests.

---

## 2. Parallel checkpoint loading

`core/fast_loader.{hpp,cu}` and `apps/{cli,serve}.cpp` coordinate the following startup operations.

1. **Parallel shard scanning (`SafetensorsDirectory`)**
   - When `model.safetensors.index.json` exists, shard filenames are read strictly from `weight_map` within the same directory. Unreadable indexes, duplicate JSON keys, empty maps, or invalid filenames return an error; duplicate tensor names across shards report both offending filenames.
   - Without an index, it checks `model.safetensors` first, otherwise loading sorted `*.safetensors` shards. No `weights.tsv` is required.
   - Parses shard headers in parallel using 8 threads via `q4::read_safetensors_header()`, recording exact byte offsets and sizes (exposed via `scan_ms()`).
2. **Read-only `mmap` and asynchronous prefetch (`MmapShardPool`)**
   - Wraps an arbitrary number of read-only memory-mapped shards with automatic scope-based unmapping and no fixed shard-count cap.
   - On Linux, sets `MADV_SEQUENTIAL` and `posix_fadvise(POSIX_FADV_SEQUENTIAL)` and issues page-aligned async `madvise(MADV_WILLNEED)` hints per slice to overlap disk reads with host-to-device (H2D) copies.
3. **Transparent Huge Pages + AVX2 non-temporal copies + multi-stream H2D (`ThpPinnedBuffer` & `stream_shards_to_device`)**
   - `ThpPinnedBuffer` allocates `mmap(MAP_ANONYMOUS)` memory with `MADV_HUGEPAGE`, `MADV_WILLNEED`, and `cudaHostRegister` (falling back to `cudaHostAlloc` if registration fails) to avoid small 4 KiB page overhead.
   - `streaming_host_copy()` uses AVX2 non-temporal stores (`_mm256_stream_si256`) on large aligned copies followed by `_mm_sfence()` to bypass CPU caches.
   - `stream_shards_to_device()` sorts slices by `(shard_index, file_offset)` and streams weights over 12 worker threads, 2 non-blocking CUDA streams, and 16 MiB double-buffered staging slots synchronized with `cudaEventDisableTiming` events.
4. **Concurrent tokenizer initialization**
   - `q4_cli` and `q4_serve` run `create_chat_adapter(spec, opts.model_dir, &tok_err)` on a background `std::thread` while `create_engine_backend(bcfg, &err)` loads GPU weights, fully hiding large `tokenizer.json` parse time (e.g., Muse Glimmer's 27 MB tokenizer).
5. **Lazy CUDA Graph capture**
   - Instead of stalling startup to record every batch bucket, graphs are captured on first use or only when `--prewarm-graphs` is explicitly requested, minimizing time to first ready request.
6. **Millisecond stage profiling (`StartupTimer` & `ColdStartProfile`)**
   - Records `config_ms`, `tokenizer_ms` (annotated `[par]` or `[seq]`), `index_scan_ms`, `weights_h2d_ms`, `pool_alloc_ms`, `warmup_ms`, `total_ms`, `loaded_weight_bytes`, and `effective_gb_per_sec()`, with both `format_text()` and `format_json()` formatters.

---

## 3. Five-Step New-Model Integration Checklist

The repository includes reference plugins under **`native/engine/models/muse/`** (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash2-16`, detailed in [MUSE_GLIMMER_SM120.md](MUSE_GLIMMER_SM120.md)) and **`native/engine/models/hy41/`** (an additional architecture plugin wired into `native/engine/cmake/models.cmake`). Below is the blueprint using `Muse-Glimmer-1.5-30B-NVFP4` (accessed via `--model /path/to/Muse-Glimmer-1.5-30B-NVFP4` or `Q4_MODEL_DIR`):

| Attribute | `Muse-Glimmer-1.5-30B-NVFP4` Blueprint |
|---|---|
| Enum / `model_type` | `ModelArchitecture::MuseGlimmer` / `"muse_glimmer"` |
| Layers (52 total) | `39` sliding-window attention (`sliding_window = 2048`) + `13` global attention, `0` recurrent layers (`uses_resident_states = false`) |
| Dimensions | `vocab_size = 202048`, `hidden_size = 6656`, `intermediate_size = 19968`, `num_attention_heads = 32`, `num_key_value_heads = 2`, `head_dim = 128`, `max_position_embeddings = 1048576` |
| Quantization & shards | `modelopt` / `MIXED_PRECISION` (NVFP4), `5` safetensors shards, estimated weight VRAM `15,670,316,280 B` (~`14.59 GiB`) |
| KV paging geometry | `SessionGeometrySpec::pure_attention(256, 3407872ULL, 1048576)` (`3,407,872 B` per 256-token page, `compress_ratio = 1`, no resident state slots) |
| Tokenizer & stop IDs | Root `tokenizer.json`; `PretokenizerKind::O200k` (200K vocab / 439,802 merges); `bos = 200000`, `eos = {200001, 200008}` |
| Speculative draft (optional) | `DFlash2-16` block verification (strictly verified against the primary `lm_head`) |

### Step 1: Add or Verify `ModelSpec` and `SessionGeometrySpec` (`native/engine/core/`)
- Update `model_spec.hpp` / `model_spec.cpp` with the `ModelArchitecture` enum entry, `parse_model_architecture()` aliases, `SessionGeometrySpec` paging geometry, and `generation_config.json` `eos_token_id` merging.
- Muse Glimmer provides `ModelSpec::muse_glimmer_1_5_30b_nvfp4()`. Pure-attention models set `uses_resident_states = false` and `max_state_slots = 0`, reusing `SessionPool`'s paging, prefix matching, CoW, and LRU eviction directly.

### Step 2: Register Tokenizer and Chat Adapter (`native/engine/tokenizer/`)
- Standard HF `tokenizer.json` files using Qwen4 or O200k pre-tokenizers work out of the box via `BpeTokenizer` and `GenericBpeChatAdapter`.
- For custom chat/tool templates, subclass `IChatTokenizerAdapter` in `chat_adapter.cpp` and register it with `ChatAdapterRegistry` under the corresponding `ModelArchitecture`.

### Step 3: Implement the Isolated Model Plugin (`native/engine/models/<arch>/`)
Organize plugin sources cleanly without modifying `models/qwen4/`:
- `weights.{hpp,cu}`: Use `SafetensorsDirectory::open()` + `MmapShardPool` + `stream_shards_to_device()` to load shards in parallel and validate quantization scale formats.
- `layers.{hpp,cu}`: Implement architecture-specific attention, MLP, and normalization kernels, reusing `engine/ops/gemm.hpp` and `engine/ops/sampler.hpp` wherever possible.
- `dflash2.{hpp,cu}` (optional): Wire speculative draft proposals while keeping lossless verification against the primary model `lm_head`.
- `cuda_backend.{hpp,cu}`: Implement `IEngineBackend`, integrating `SessionPool`, `Scheduler`, `ColdStartProfile`, and lazy CUDA Graph capture.
- Register a `ModelBackendDescriptor{arch, name, create_cuda, estimate_budget}` with `ModelBackendRegistry::instance().register_backend(...)` at startup.

#### Generation and Cancellation Semantics

Backends driven by a background scheduler thread can reuse [GenerationDelivery](../native/engine/core/generation_delivery.hpp). The worker thread produces tokens while the caller thread of `generate()` serially invokes `GenerationRequest::is_cancelled` and `on_token` (both may capture stack objects from the HTTP handler, so never run them on the worker thread or after `generate()` returns). Check cancellation during queueing and long prefill as well, not only after the first token.

When `on_token` returns `false`, the current token counts as delivered and remaining tokens in the same speculative block are discarded. The worker cleans up at a scheduling boundary and notifies waiters; final session tail state is published only after delivery confirmation completes. If a callback throws, the caller waits for cleanup before rethrowing. See [engine_cuda_backend_test.cpp](../tests/native/engine_cuda_backend_test.cpp) and [engine_apps_test.cpp](../tests/native/engine_apps_test.cpp) for CPU tests.

CPU dry-run backends permit reading `metrics()` inside callbacks. Generation and cache reset are serialized; do not recursively call `generate()` or `reset_session_cache()` on the same instance from inside a callback.

### Step 4: Wire Plugin CMake Target (`native/engine/models/<arch>/CMakeLists.txt`)
- Define the backend target (e.g., `q4_engine_muse_backend`) with `CUDA_ARCHITECTURES 120-real` and `CUDA_STANDARD 20`, linking `q4_engine_core` and `q4_engine_ops`.
- Append it to the global backend list so `apps.cmake` links it automatically:
  ```cmake
  set_property(GLOBAL APPEND PROPERTY Q4_MODEL_BACKEND_TARGETS q4_engine_muse_backend)
  ```
- Include the plugin's `CMakeLists.txt` in `native/engine/cmake/models.cmake`. No edits to `apps.cmake`, `cli.cpp`, or `serve.cpp` are needed; runtime dispatch uses `--model /path/to/Muse-Glimmer-1.5-30B-NVFP4` (or `Q4_MODEL_DIR` / `--arch muse_glimmer`).

### Step 5: Run Required Zero-VRAM Verification
1. **Extensibility unit tests**: Extend `tests/native/engine_extensibility_test.cpp` to cover config parsing, read-only shard scanning, pure-attention `SessionPool`, `ModelBackendRegistry` dispatch/diagnostics, and `DryRunBackend` budget estimation.
2. **Locked build and CPU tests**:
   ```bash
   flock /tmp/q4_build.lock cmake --build build -j4 --target engine_all
   CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
     ctest --test-dir build -L cpu --no-tests=error --output-on-failure
   ```
3. **Offline SASS compliance check** (`--sass-only`: zero stack frames, zero local memory, zero spills, zero `STG.E.EF`, zero TF32):
   ```bash
   ./scripts/run_gpu_sanitizers.sh --sass-only --build-dir build
   ```
4. **Exclusive GPU window benchmarks**: Once the GPU is idle, run `_gpu_test` and `q4_bench` serially under `flock /tmp/q4_gpu.lock` to verify cold-start latency (`< 10,000 ms` target) and end-to-end throughput.
