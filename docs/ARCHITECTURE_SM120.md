# Q4Engine SM120 Architecture Overview

This document describes how the single-GPU native C++20/CUDA inference engine (`native/engine/`) executes **Qwen4-35B-A3B-FP8** on a single **NVIDIA RTX PRO 6000 Blackwell Workstation Edition** (SM120).

---

## Key Terminology

| Term | Meaning |
|---|---|
| Streaming Multiprocessor (SM) | Fundamental compute unit on the GPU; this card has 188 SMs. |
| Thread block | A cooperative group of GPU threads scheduled onto an SM for parallel execution. |
| Shared memory | High-speed on-chip scratchpad memory inside an SM used for intra-block data exchange to reduce global VRAM traffic. |
| 256-bit streaming load with L2 evict-first | Loads 32 bytes per instruction; weights read once are marked for early L2 cache eviction so they do not displace hot, reused activations. |
| Programmatic Dependent Launch (PDL) | Launches the next kernel while the preceding kernel is still finalizing its writes, allowing weight prefetching and hiding launch latency. |
| CUDA Graph | Records a recurring sequence of GPU operations in the decode path for single-call replay, eliminating per-kernel CPU launch overhead. |
| Copy-on-write (CoW) | Forked or shared sessions alias existing KV pages and state slots in VRAM until a mutation forces a private copy. |
| Split-K parallel reduction | For narrow/small-batch matmuls, splits the inner dot-product dimension across multiple thread blocks and reduces partial sums afterward to saturate the GPU. |
| ULP rounding error | Tiny numerical difference (typically ~1 unit in the last place) caused by different floating-point reduction orders. |
| Precision formats (FP32 / BF16 / FP8 / NVFP4) | 32-bit float, 16-bit bfloat16, 8-bit float, and 4-bit float; critical recurrent states and matmul accumulators strictly remain FP32. |
| Gated DeltaNet (GDN) / Qwen Sparse Attention (QSA) | The two alternating attention types in Qwen4: 30 GDN layers with fixed-size FP32 recurrent state, and 10 QSA layers selecting the top 512 compressed history blocks per step. |
| Mixture of Experts (MoE) / Multi-Token Prediction (MTP) | Each MoE layer routes to 8 out of 256 experts per token; MTP uses a 1-layer draft head to speculate ahead while the main model verifies losslessly. |

---

## 1. Target hardware

| Component | Specification |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (compute capability 12.0, `sm_120`) |
| Streaming multiprocessors | 188, as defined by `kSm120DefaultSms` in [gemm.hpp](../native/engine/ops/gemm.hpp) |
| L2 cache | 128 MiB |
| VRAM | 96 GiB GDDR7 |
| Nominal memory bandwidth | 1,792 GB/s |
| Build requirements | CUDA 12.8+, C++20 and CMake 3.25+ (see [CMakeLists.txt](../CMakeLists.txt)) |

Q4Engine uses custom SM120 Tensor Core and 256-bit vectorized kernels for small batches and routed FP8 experts with native `128×128` block scales. Larger BF16 prefill GEMMs (`>= 65` tokens) dispatch to `cublasLtMatmul` with strict FP32 accumulation.

---

## 2. 40-Layer Model Architecture (Single GPU)

Global constants ([weights.hpp](../native/engine/models/qwen4/weights.hpp)):

- **Total layers**: `40` — **30 Gated DeltaNet (GDN) layers** + **10 Qwen Sparse Attention (QSA) layers** at indices `3, 7, 11, 15, 19, 23, 27, 31, 35, 39` (`layer % 4 == 3`).
- **Dimensions / vocabulary / max context**: `kHidden = 2048`, `kVocab = 248,320`, `kMaxLength = 1,048,576` (1M tokens).
- **Hyper-Connection (HC) multi-stream residuals**: `4` parallel residual streams (total width `4 × 2048 = 8192`), low-rank projection dimension `kHcRank = 256`.
- **Per-Layer Embedding (PLE)**: Attached only at layer `1` (`kPleLayer = 1`).
- **Mixture of Experts (MoE)**: Present in all `40` layers — `256` routed experts (top-`8` active per token) plus `1` shared expert.
- **MTP draft head**: Standalone `1`-layer head (QSA + MoE, 29 dense BF16 tensors + 256 native FP8 routed experts) supporting `1..5` autoregressive draft steps (`kMaxMtpDepth = 5`).

```mermaid
flowchart TD
    IN["Input token IDs [M]"] --> EMB["BF16 Embedding [248320, 2048] -> 4-stream residual [M, 8192]"]
    EMB --> LLOOP["40 Transformer Layers (0..39)"]

    subgraph LLOOP ["Per-Layer Compute Flow (0..39)"]
        direction TB
        L1{"layer == 1?"} -->|Yes| PLE["Layer-1 PLE Lookup: 16x128 FP8 N-gram table + BF16 kv_proj + dilated conv (width 4, dilation 3, history 9)"]
        L1 -->|No| AHC["Pre-Attn HC: group norm + packed down-proj/inject + fused activation & stream mix"]
        PLE --> AHC
        AHC --> SPLIT{"layer % 4 == 3?"}
        SPLIT -->|"No (30 layers)"| GDN["Gated DeltaNet (GDN): proj -> conv -> FP32 recurrence -> gated norm -> out_proj"]
        SPLIT -->|"Yes (10 layers)"| QSA["Sparse Attention (QSA): proj -> M-RoPE + compressed cache -> top-512 blocks -> sparse attn + gate -> out_proj"]
        GDN --> MHC["HC merge & norm -> Pre-MLP HC"]
        QSA --> MHC
        MHC --> MOE["MoE (40 layers): 256-choose-8 FP8 routed || BF16 shared (dual-stream)"]
        MOE --> HCR["Deferred FP32 gated merge (shared + routed + residual inject)"]
    end

    LLOOP --> FHC["Final HC mix [8192 -> 2048]"]
    FHC --> LMH["Target BF16 lm_head [248320, 2048] (fused argmax / fused top-k / full vocab)"]
    LLOOP -. "Layer-39 HC hidden [M, 8192]" .-> MTP["Optional 1-layer recurrent MTP draft (1..5 steps, int4 draft head only)"]
```

### 2.1 Gated DeltaNet Layers (GDN, 30 layers, [gdn.hpp](../native/engine/models/qwen4/gdn.hpp), [gdn.cu](../native/engine/models/qwen4/gdn.cu))

- **Geometry**: `16` Q heads, `16` K heads, `32` V heads (2 V heads per Q/K group), head dim `128`, scale `128^-0.5`.
- **BF16 weights**: `in_proj_qkvz [12288, 2048]`, `in_proj_ba [64, 2048]`, `out_proj [2048, 4096]`, 1D conv `[8192, 4]`, `A_log [32]`, `dt_bias [32]`, output norm weight `[128]`.
- **Resident per-session state**:
  - FP32 recurrent state: `32 × 128 × 128 × 4 B = 2 MiB`/layer → **60 MiB/session** across 30 layers.
  - BF16 conv history: `8192 × 3 × 2 B = 48 KiB`/layer → **1.41 MiB/session** across 30 layers.
- **Execution paths**:
  - **Prefill** uses a striped convolution kernel and parallel factorization across 32 heads and all 64-token chunks. The recurrence scan across chunks uses precision splitting and updates the recurrent state `H` in strict FP32 with TF32 disabled.
  - **Decode**: Fuses the recurrent state update and gated norm into one kernel, split 8-way along the V dimension (`8 × 32 = 256` thread blocks at batch size 1, easily filling 188 SMs), using a self-resetting completion counter (no per-step memset, CUDA Graph safe).
  - **Speculative multi-step verify**: Each GDN layer fuses up to `6` convolution steps and snapshot capture in a single launch. Recurrent verification uses indirect state slots for constant-time rollback.

### 2.2 Qwen Sparse Attention Layers (QSA, 10 layers, [qsa.hpp](../native/engine/models/qwen4/qsa.hpp), [qsa.cu](../native/engine/models/qwen4/qsa.cu))

- **Geometry**: `16` Q heads, `2` KV heads (GQA ratio 8), head dim `256`, scale `0.0625`; indexer uses `4` Q heads, `1` K head, dim `128`.
- **Positional encoding**: Interleaved M-RoPE (dim `64`, base `1e7`), precomputed at startup as a resident `[1,048,576, 64]` BF16 table (`128 MiB`).
- **Paged KV cache layout**:
  - Page capacity: **`2,112` tokens** (`528` index blocks at compression ratio 4; at most `497` pages for 1M tokens).
  - **NVFP4 primary KV cache**: `144` B K + `144` B V = `288` B per `(token, KV head)` (`5,760` B/token across 10 layers; `1,216,512` B/page/layer).
  - **FP8 index K cache**: `128` B per compressed block (`675,840` B/page across 10 layers).
  - **Total page size (all 10 layers)**: **`12,840,960` bytes (~12.25 MiB/page)**.
  - **Unfilled tail raw buffer**: Up to 4 uncompressed tail positions per layer per session (`11,200` B/session across 10 layers).
- **Pipeline stages**:
  - **Cache preprocessing**: Token-major 12-way split with lightweight thread blocks that quantize and pack K and V concurrently.
  - **Indexer scoring**: 4-head FP8 dot product with ReLU sum, automatically dispatching 32-query / 8-query / 1-query kernels based on token count; scoring scratch is capped at `260 MiB` inside the preallocated arena.
  - **Top-512 block selection**: Collision-resistant sampling threshold plus warp-level selection picking up to `512` compressed blocks (`2,048` tokens) plus up to `3` tail tokens, for at most **`2,051` attended tokens**. Exact ties deterministically prefer the lower block index.
  - **Sparse attention**: Prefill uses an adaptive 2-query / 4-query bucketed kernel (splitting a 4-query group in half when candidate sets diverge strongly). Decode uses split-K across `94, 47, 24, 12, 6, 3` partitions (for batch sizes `1, 2, 4, 8, 16, 32`), keeping total grid size near ~188–192 blocks to saturate the GPU.

### 2.3 Mixture of Experts Layers (MoE, all 40 layers, [moe.hpp](../native/engine/models/qwen4/moe.hpp), [moe.cu](../native/engine/models/qwen4/moe.cu))

- **Geometry**: `256` routed experts, top-`8` active per token with renormalization; hidden dim `2048`, expert intermediate dim `512`, scale block size `128×128`.
- **Weight layout (struct-of-arrays, contiguous per field)**:
  - Routed `w13 [256, 1024, 2048]` FP8 (`512 MiB`/layer) and native FP32 scales `[256, 8, 16]`.
  - Routed `w2 [256, 2048, 512]` FP8 (`256 MiB`/layer) and native FP32 scales `[256, 16, 4]`.
  - Router & shared BF16 weights: `router [256, 2048]`, `shared_gate_up [1024, 2048]`, `shared_down [2048, 512]`, `shared_gate [1, 2048]`.
- **Batch-tiered execution**:
  - **Router & shared expert (`M <= 64`)**: Custom fused BF16 Tensor Core kernels (strict FP32 accumulation); larger batches dispatch to cuBLAS/cuBLASLt.
  - **Tiny-batch routed experts (`M = 1..8`)**: Fuses top-8 routing, dynamic FP8 activation quantization, and hit-expert deduplication into a single launch. `M = 1` runs all 8 experts directly in parallel; `M = 2..8` deduplicates active experts to avoid redundant weight reads, then reduces in deterministic FP32 order (no floating-point atomics).
  - **Medium/large-batch routed experts (`M = 9..8192`)**: Buckets tokens by expert ID and runs tiled FP8 grouped GEMM (automatically switching across 8/16/32/64 tile sizes to improve L2 reuse), followed by deterministic inverse-map accumulation.
  - **Dual-stream overlap**: Runs the BF16 shared expert on an auxiliary CUDA stream concurrently with the routed FP8 experts, joining before the HC merge.

### 2.4 Layer-1 PLE and Hyper-Connection (HC) ([hc.hpp](../native/engine/models/qwen4/hc.hpp), [hc.cu](../native/engine/models/qwen4/hc.cu))

- **PLE (layer 1 only)**: Native FP8 lookup table with `128` shards × `1,250,028` rows × `128` B ≈ **`19.07 GiB` (`20,480,458,752` bytes)**. Supports two placement modes:
  - **VRAM-resident (default fast path)**: Eliminates host page-cache misses and PCIe transfers, and enables GPU-side N-gram hashing inside CUDA Graphs.
  - **Host-resident (`--ple-on-cpu`, high-concurrency mode)**: Frees ~`19.07 GiB` VRAM for roughly `1,450` additional KV cache pages.
  - Subsequent compute runs BF16 projections, gated math preserving exact intermediate BF16 rounding boundaries, and a dilated conv (width 4, dilation 3, saving `9 × 8192` BF16 = `144 KiB` history per session).
- **Hyper-Connection (HC)**: A fused merge kernel combines shared expert output, routed expert output, injected residual, and group norm in one pass. For `M <= 16`, SiLU activation, up-projection, and 4-stream gated mixing are fused into a single kernel while strictly preserving intermediate BF16 rounding points.

### 2.5 Small-Batch GEMMs, Prefill Library Calls, and `lm_head` ([gemm.hpp](../native/engine/ops/gemm.hpp), [gemm_bf16.cu](../native/engine/ops/gemm_bf16.cu), [gemm_bf16_tc.cu](../native/engine/ops/gemm_bf16_tc.cu), [gemm_lmhead_fused.cu](../native/engine/ops/gemm_lmhead_fused.cu))

- **Tiny batches (`M = 1..6`)**: Zero-workspace, 256-bit vectorized dual-prefetch GEMV/GEMM kernels approaching the SM120 read-only bandwidth ceiling on wide projections, with optional Programmatic Dependent Launch (PDL).
- **Small-to-medium batches (`M = 3..64`)**: Zero-workspace, spill-free single-CTA Tensor Core GEMM kernels with strict FP32 accumulation, avoiding multi-kernel split-K launch overhead in generic libraries.
- **Large prefill (`M >= 65`)**: Selects the best `cublasLtMatmul` heuristic candidate using an SM120 wave-utilization and dual-CTA occupancy scorer, always enforcing strict FP32 accumulation.
- **`lm_head` (`[248320, 2048]` BF16, ~`1.017 GB` read per pass)**:
  - Greedy sampling with `M <= 6`: Fuses GEMM and argmax so the full `[M, 248320]` logits tensor is never written to VRAM.
  - Stochastic sampling with `M <= 16` and `1 <= top_k <= 64`: Fuses GEMM and exact top-k selection, likewise avoiding full-vocab VRAM traffic.

---

## 3. VRAM Layout and Zero Runtime Allocation

[weights.hpp](../native/engine/models/qwen4/weights.hpp) packs all 40 layers into **3 contiguous 256-byte-aligned VRAM pools** (plus the optional VRAM-resident FP8 PLE table). [arena.hpp](../native/engine/core/arena.hpp) preallocates every activation and scratch buffer at startup. **No `cudaMalloc`/`cudaFree` calls occur during inference**, guaranteeing stable addresses for CUDA Graphs.

### VRAM Budget (Speculation Disabled, `512` KV Pages, `64` State Slots, PLE on GPU)

| Component | Exact Bytes | Size | Notes |
|---|---:|---:|---|
| Dense BF16 weight pool | `5,666,445,056` | `5.28 GiB` | Embeddings, `lm_head`, HC, GDN, QSA, MoE router/shared, PLE dense weights |
| Native FP8 routed expert pool | `32,212,254,720` | `30.00 GiB` | 40 layers × 256 experts × 3 MiB |
| FP32 expert block scales | `7,864,320` | `7.50 MiB` | Native FP32 scales, unmodified |
| PLE FP8 table (when GPU-resident) | `20,480,458,752` | `19.07 GiB` | Native FP8 shards |
| **Weights subtotal** | **`58,367,022,848`** | **`54.36 GiB`** | |
| PLE staging buffer | `16,777,216` | `16.00 MiB` | `8192 × 2048` bytes |
| Preallocated compute arena | `4,164,524,032` | `3.88 GiB` | Covers max `8192`-token prefill and `260 MiB` QSA indexer scratch |
| Paged QSA KV cache (512 pages) | `6,574,571,520` | `6.12 GiB` | Capacity: `1,081,344` tokens (> 1M) |
| Resident state slot pool (64 slots) | `4,131,057,664` | `3.85 GiB` | GDN FP32 state + GDN conv + PLE conv + QSA tail ring |
| CUDA Graph buffers + RoPE table | `141,577,472` | `135.02 MiB` | Includes `128 MiB` 1M-context M-RoPE table and per-bucket fixed I/O |
| **Total planned VRAM (no speculation)** | **`73,395,530,752`** | **`68.36 GiB`** | **`27.65 GiB` headroom on a 96 GiB GPU** |
| Host RAM footprint | `16,777,496` | `16.00 MiB` | With PLE on GPU; `--ple-on-cpu` requires an extra `19.07 GiB` host RAM |

Enabling speculative decoding (`mtp_depth > 0`) adds:
- 1-layer MTP draft weights: ~`805 MiB` FP8 experts + ~`106 MiB` BF16 dense weights.
- Int4 draft `lm_head`: `270,172,160` bytes (`257.66 MiB`, pure FP32 scales).
- Speculative snapshot state slots: `max(min(max_batch_size, 16) * min(mtp_depth, 5) + 1, 6)` slots (includes 1 dummy isolation slot for graph capture).

### Decoupled Session Pool ([session.hpp](../native/engine/core/session.hpp))

- **Independent paging and recurrent state**: QSA KV pages (`2,112` tokens/page) and trailing GDN/conv/PLE state slots (`64.55 MB`/slot) are reference-counted separately. Multi-turn continuations resume directly from the previous turn's exact tail state without recomputing back to a page boundary.
- **Exact prefix reuse**: Uses a 64-bit hash chain with exact token-by-token verification, distinguishing exact tail-state hits, saved checkpoint hits, and page-aligned prefix hits.
- **O(1) fork and copy-on-write**: `fork_session` increments reference counts without copying memory; actual page or state copies run asynchronously only upon mutation.

---

## 4. CUDA Graph Execution Design

[engine.hpp](../native/engine/models/qwen4/engine.hpp) and [engine.cu](../native/engine/models/qwen4/engine.cu) capture fixed-address CUDA Graphs for low-latency decode and speculative paths:

1. **Standard decode buckets (`batch = 1, 2, 4, 8, 16, 32`; some paths include `3, 6`)**:
   - Each bucket owns dedicated fixed buffers populated by a single pinned host-to-device copy containing metadata and lookup indices.
   - A brief `40 µs` coalescing window on concurrent wakeups prevents two nearly simultaneous requests from being split into separate `bs=1` steps. Prompt completions promptly snapshot tail state for next-turn reuse.
   - Three graph variants per bucket: fused greedy (`<= 6` batch, no full-vocab write), fused top-k stochastic (`<= 16` batch, `top_k <= 64`, no full-vocab write), and full-vocab fallback (arbitrary sampling parameters and penalties).
   - Main-stream and auxiliary-stream event dependencies are captured natively inside the graph.
2. **Single-stream pipelined speculative graphs**:
   - **Verify graphs**: Pre-captured for `1..5` draft steps in both greedy and stochastic top-k modes, with dedicated dirty block-table tracking and GPU-side N-gram hashing.
   - **Draft graphs**: Cover `1..6` input tokens × `0..mtp_depth` draft steps (including `draft_steps = 0` to sync caches without drafting), using a separate block table from verify graphs to prevent clobbering.
   - **Single-sync pipeline**: Verification writes results to pinned host memory. The CPU updates the policy and launches the draft graph asynchronously. Session commits, history updates, and SSE streaming overlap with GPU draft execution.
3. **Multi-batch speculative graphs (`2, 4, 8, 16`)**: Captured in step-major, batch-minor layout; unused padding lanes point to the dedicated dummy isolation slot.

---

## 5. Constant-Time State Rollback

Each active request carries **`60 MiB`** of FP32 GDN recurrent state (30 layers × 2 MiB). Copying 60 MiB back whenever a speculative draft is rejected would burn severe memory bandwidth per rolled-back request.

Q4Engine eliminates that copy via a **logical-to-physical slot indirection table**:

1. At startup, `gdn_ssm_slot_map_dev_` maps all resident slots and speculative snapshot slots (`map[i] = i`).
2. During multi-step verify, each speculative step writes its updated state into its corresponding snapshot physical slot, while current-state reads go through the indirection map.
3. On partial acceptance, a single GPU warp **swaps two integer slot IDs in the indirection table** — zero host sync and zero 60 MiB copy.
4. Remaining lightweight state (GDN conv + PLE conv + QSA tail ring, ~`1.56 MiB` total) is restored by a single 256-bit coalesced copy kernel.
5. Normal decode and prefill paths perform one trivial lookup to translate logical slot IDs to physical indices, leaving their kernels untouched.

---

## 6. Lossless Hybrid Speculative Decoding (MTP + N-Gram)

At batch size 1, Q4Engine combines neural MTP drafting with prompt-history N-gram lookup while remaining **100% lossless** — every drafted token is verified against the target model's BF16 `lm_head` via exact greedy matching or standard rejection sampling:

- **Adaptive depth controller (`MtpAdaptiveDepthController`)**:
  - Tracks an exponential moving average of recent acceptance rates and consecutive full-rejection streaks per request.
  - Full acceptance increments draft depth by 1 (up to the configured cap); sustained low acceptance or repeated misses automatically dial depth back to 2 or 1 to avoid wasted draft compute.
- **Prompt-history N-gram lookup (`PromptHistoryNgramIndex`)**:
  - Maintains two CPU open-addressing hash tables indexing 3/4/5-grams over the most recent `65,536` tokens.
  - Once cooldown expires and match length meets the confidence threshold (3-gram on consecutive hits, 4-gram when MTP acceptance is weak, 5-gram when MTP acceptance is strong), it proposes `3..5` candidate tokens directly.
  - **Cache coherence**: Even when N-gram lookup bypasses neural drafting, the GPU still launches a lightweight `draft_steps = 0` graph asynchronously so the MTP KV cache stays synchronized with the target model.

---

## 7. SM120 Cache and Memory Access Guidelines

Kernels targeting SM120's 128 MiB L2 cache and 256-bit memory paths follow a unified policy:

| Access Pattern | Cache Policy | Where & Why |
|---|---|---|
| Read-once large weights / recurrent state (32-byte aligned) | Bypass L1, L2 evict-first | Small-batch GEMMs, HC projections, GDN state reads. Prevents streaming weights from thrashing hot activations. |
| Read-once streaming inputs / FP8 experts | L1 & L2 evict-first (read-only cache allowed for read-only experts only) | QSA, GDN, MoE. Reduces cache footprint and register pressure. |
| Weights shared across warps within one thread block | Normal L1, L2 evict-first | Cooperative GEMMs. Intra-block reuse hits L1, then evicts cleanly from L2. |
| Smaller weights reused across multiple thread blocks | L1 evict-first, normal L2 retention | Large multi-CTA GEMMs and large-tile MoE, leveraging the 128 MiB L2 cache. |
| Hot reused activations & writable buffers | Normal/persistent caching; **never read-only cache** | All writable tensors, KV caches, state slots, and routing indices, ensuring coherence. |

Three hard engineering rules apply across all CUDA kernels:
1. **32-byte alignment and 256-bit vector accesses**, allowing 4 contiguous threads to fetch a full 128-byte cache line in one transaction.
2. **Direct L2 eviction modifiers** where possible to avoid consuming uniform registers for cache policy descriptors.
3. **No read-only cache hints on writable memory and no unnecessary heavy barriers**, plus zero stack frames, zero register spills to local memory, and zero TF32 tensor instructions.

---

## 8. Precision Contract (Strictly Enforced)

Weight loading validates these invariants automatically (`validate_checkpoint_layout()` and `validate_mtp_checkpoint_layout()`):

| Component | Required Precision & Behavior | Strictly Forbidden |
|---|---|---|
| Official checkpoint | Model directory (via `--model` or `Q4_MODEL_DIR`, e.g., `/path/to/Qwen4-35B-A3B-FP8`) is strictly read-only; only bit-exact lossless repacking is allowed | Modifying checkpoint files or lossy offline conversion |
| MoE routed weights | Native **FP8 E4M3** + original **FP32 `128×128` scales**; top-8 of 256 + shared expert | **Re-encoding scales as E8M0 (lossy)**, pruning experts, or reducing active experts |
| Dense projections & main `lm_head` | **BF16 storage + strict FP32 accumulation** | Lowering accumulator precision (e.g., TF32) or quantizing the target `lm_head` |
| GDN recurrent state | Strictly **FP32** state and **BF16** conv history, preserving full update equations | Storing state in BF16/FP16/FP8 or truncating conv history |
| Layer-1 PLE | Original **FP8 E4M3** table and BF16 scales, preserving dilated conv history and intermediate BF16 rounding | Re-quantizing the table or dropping history |
| QSA KV cache & context | **NVFP4 primary KV + FP8 index K** (top-512 blocks, compression ratio 4), full **1,048,576 tokens** | Silently truncating context, shrinking block budget, or breaking deterministic tie-breaking |
| Speculative decoding (MTP + N-gram) | Int4 `lm_head` (pure FP32 scales) is **draft-only**; verification always uses target BF16 `lm_head` with exact match / rejection sampling | Using int4 `lm_head` for verification, skipping rollback, or altering output distribution |
| Sampling pipeline | Exact order: penalties (repeat → frequency → presence) → `min_p` → `top_k` → **FP64** `top_p` & sampling (lower index breaks ties) | Approximate softmax, skipping penalties, or ignoring stop rules |

---

## 9. Production Serving, Operations, and Verification

Alongside the core engine, the repository ships zero-extra-dependency production tooling (see [PRODUCTION_RUNBOOK.md](PRODUCTION_RUNBOOK.md)):

- **Scheduling and cache management** (`scheduler.{hpp,cpp}`, `session.{hpp,cpp}`): Priority queueing, anti-starvation aging, overload admission control, shortest-request-first, longest-prefix-first matching, shared-prefix compute coalescing, and KV watermark protection.
- **OpenAI-compatible HTTP server** (`serve.cpp`, `server.{hpp,cpp}`): Model metadata endpoints, streaming usage reporting, JSON object validation, request tracing IDs, proxy-buffer disabling (`X-Accel-Buffering: no`), Bearer auth, CORS, and single-line JSON structured logs.
- **Zero-dependency Python client** ([python/q4engine_client/](../python/q4engine_client/)): Standard library only, covered by [tests/test_prod_client_sdk.py](../tests/test_prod_client_sdk.py).
- **Deployment and observability** (`ops/`): [prometheus_alerts.yml](../ops/prometheus_alerts.yml) (**37 alert rules**), [grafana_q4engine_dashboard.json](../ops/grafana_q4engine_dashboard.json) (**49 panels**: 37 data/status panels + 12 section headers), [q4-serve.service](../ops/q4-serve.service), and [docker-compose.prod.yml](../ops/docker-compose.prod.yml).
- **Quality verification scripts** (`scripts/`): [run_ci_sanitizers.sh](../scripts/run_ci_sanitizers.sh) (CPU ASan/UBSan/TSan, syntax checks, client tests) and [run_gpu_sanitizers.sh](../scripts/run_gpu_sanitizers.sh) (offline SASS compliance checks and GPU `compute-sanitizer` checks).
