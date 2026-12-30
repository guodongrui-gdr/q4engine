# `gpt-oss-120b` on SM120 (NVIDIA Blackwell)

This guide covers the **gpt-oss-120b** (`GptOssForCausalLM`) model plugin under `native/engine/models/gptoss/`, the reusable SM120 operators introduced in `native/engine/ops/`, the Harmony chat adapter, runtime commands, and verified measurements on a single **NVIDIA RTX PRO 6000 Blackwell** (SM120, 96 GiB GDDR7).

---

## 1. Model Architecture & Memory Geometry

Constants match `native/engine/models/gptoss/config.hpp`:

| Property | Value |
|---|---|
| Architecture / `model_type` | `GptOssForCausalLM` / `gpt_oss` |
| Layers | `36` total — `18` sliding-window (`sliding_window = 128`, even layers `0, 2, ..., 34`) + `18` global attention (odd layers `1, 3, ..., 35`) |
| Dimensions | `hidden_size = 2880`, `intermediate_size = 2880`, `vocab_size = 201,088`, `gate_up` rows `5760` (interleaved `[gate, up]`) |
| Attention (GQA) | `Q = 64` heads, `KV = 8` heads (`GQA = 8`), `head_dim = 64`, QKV/O biases, learnable per-head `attn_sinks`, scale `0.125` (`1 / sqrt(64)`) |
| Positional encoding | YaRN RoPE (`theta = 150000`, `factor = 32`, `original_max_position_embeddings = 4096`, `beta_fast = 32`, `beta_slow = 1`, `truncate = false`) |
| Context limit | `131,072` tokens (`max_position_embeddings`) |
| Mixture of Experts | `128` routed experts, `top-4` active per token, SwiGLU (`alpha = 1.702`, `limit = 7.0`) |
| Quantization | Routed MoE experts in native **MXFP4** (OCP FP4 `E2M1` + `UE8M0` block-32 scales); attention, router, embeddings, and `lm_head` in BF16/FP32 |
| Checkpoint totals | `687` safetensors tensors, `65,248,815,744` bytes (~`60.77 GiB`) |
| BF16 KV cache geometry | Global page (`256` tokens, `18` layers): **`9 MiB`** (`9,437,184 B`); SWA ring slot (`256`-token physical ring, `18` layers): **`9 MiB`** (`9,437,184 B`) |

The sliding-window layers use a 256-token physical ring (`2 * sliding_window`) so decode writes directly at `pos & 255` without overwriting the active 128-token history window. Prefill chunks read historical keys from the ring and current-chunk keys from contiguous scratch K/V, then commit the trailing up to 256 tokens.

---

## 2. Reusable Layer 2 Operators (`native/engine/ops/`)

The `gpt-oss-120b` plugin reuses three model-agnostic SM120 operator modules that can be shared by other architectures:

- **MoE routing (`moe_routing.{hpp,cu}`)**
  - Supports `TopKThenSoftmax` (used by `gpt-oss`), `SoftmaxThenTopK`, and `SigmoidBiasTopK`.
  - Uses a custom SM120 BF16 Tensor Core split-K router with strict FP32 accumulation and deterministic smaller-expert-index tie-breaking for small/medium batches (`M <= 128`, `E <= 128`, `H % 64 == 0`), falling back to strict-FP32 `cublasGemmEx` for larger batches.
  - Pre-warms the `M=256` strict-FP32 `cublasGemmEx` path at startup to avoid a one-time first-prefill initialization spike.
- **MXFP4 grouped MoE (`mxfp4_moe.{hpp,cu}`)**
  - Supports arbitrary expert counts, hidden/intermediate dimensions (multiples of 32), optional biases, split-half or interleaved gate/up layouts (`Mxfp4GateUpLayout::Interleaved` for `gpt-oss`), and standard or clamped SwiGLU activations (`Mxfp4GluKind::OaiClampedSwiGLU`).
  - Uses exact `UE8M0` BF16 pre-scaling (`2 <= e <= 250`), `BK=128` double-buffered `cp.async` staging, adaptive `tile_m=32/64` selection, shared-memory-cached `M=1` decode, and an optional fused post-RMSNorm epilogue (used across layer transitions and decode final normalization).
- **Paged GQA attention (`paged_gqa_{attn,rmsnorm,prep,prefill,decode}.{hpp,cuh}`)**
  - Extended with runtime-parameterized `head_dim = 64`, `GQA = 8`, YaRN RoPE, sliding-window masking, and learnable per-head `attn_sinks`.
  - Prefill uses Tensor Core kernels (`kBr=16` / `kBr=32`); decode uses unified FP32 rounding (`__fmul_rn` / `__fadd_rn`) across `split_k = 1` and `split_k > 1` so eager and CUDA Graph execution stay bit-identical.

---

## 3. Harmony Chat Format (`native/engine/tokenizer/`)

`HarmonyChatAdapter` in `chat_adapter.{hpp,cpp}` handles OpenAI O200k Harmony special tokens (`<|startoftext|>`, `<|start|>`, `<|channel|>`, `<|message|>`, `<|end|>`, `<|constrain|>`, `<|return|>`, `<|call|>`, `<|endoftext|>`), routes `analysis` / `commentary` / `final` channels, separates streaming reasoning tokens, and parses tool calls.

---

## 4. CLI, Server, Hot-Reload & Benchmarks

### `q4_cli`

```bash
# CPU-only memory budget estimate (0 VRAM)
CUDA_VISIBLE_DEVICES='' ./build/q4_cli --model /path/to/gpt-oss-120b \
  --dry-run --print-budget --json

# Single-process GPU generation
flock /tmp/q4_gpu.lock ./build/q4_cli --model /path/to/gpt-oss-120b \
  --prompt "Explain speculative decoding in two sentences." \
  --max-tokens 128 --greedy
```

### `q4_serve`

```bash
flock /tmp/q4_gpu.lock ./build/q4_serve --host 127.0.0.1 --port 31004 \
  --model /path/to/gpt-oss-120b \
  --max-batch-size 32 --max-kv-pages 256
```

`q4_serve` advertises `max_model_len = 131072` for `gpt_oss` and shares the same `/admin/config/validate` and `/admin/config/reload` API (`online`, `drain`, and `rebuild` modes while keeping model weights resident). [Q4Engine Console](../console/README.md) supports discovering, launching, switching, and benchmarking `gpt-oss-120b` checkpoints.

### `q4_bench`

```bash
flock /tmp/q4_gpu.lock ./build/q4_bench --mode gptoss \
  --model /path/to/gpt-oss-120b --decode-steps 64 --json
```

When `--model` is omitted in `--mode gptoss`, `q4_bench` checks `Q4_GPTOSS_MODEL_DIR` and then `Q4_MODEL_DIR`.

---

## 5. Measured SM120 Performance

Measured on a single **NVIDIA RTX PRO 6000 Blackwell Workstation Edition** (SM120, 96 GiB GDDR7, CUDA 13.0) with checkpoint `openai/gpt-oss-120b` revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` (`config.json` SHA-256 `933aeb666a3fd851133ddd7686414f369bc564c4185fb5704416550879f10566`):

### Cold Prefill (`q4_bench --mode gptoss`)

| Prompt Length | Latency | Throughput |
|---:|---:|---:|
| `1K` | `63.65 ms` | `16,089 tok/s` |
| `4K` | `168.13 ms` | `24,362 tok/s` |
| `16K` | `726.35 ms` | `22,557 tok/s` |

### Decode (`decode_steps = 64`)

| Batch Size | Aggregate Decode Throughput | Notes |
|---:|---:|---|
| `B = 1` | `271.0 tok/s` | `3.69 ms` TPOT |
| `B = 4` | `544.2 tok/s` | — |
| `B = 8` | `672.5 tok/s` | — |
| `B = 16` | `932.0 tok/s` | — |
| `B = 32` | `1,305.6 tok/s` | — |
| `B = 64` | `1,987.9 tok/s` | `26.95 ms` TPOT |

---

## 6. Verification

```bash
# CPU unit tests (0 VRAM)
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ctest --test-dir build -L cpu --no-tests=error --output-on-failure \
  -R 'engine_(gptoss|moe_routing|mxfp4_moe|gqa)'

# Offline SASS compliance check (0 VRAM)
./scripts/run_gpu_sanitizers.sh --sass-only --build-dir build

# Real-checkpoint GPU verification (requires exclusive idle GPU window)
flock /tmp/q4_gpu.lock ./build/engine_gptoss_gpu_test /path/to/gpt-oss-120b
```
