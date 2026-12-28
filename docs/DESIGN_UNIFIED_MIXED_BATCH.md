# Unified Mixed-Batch Execution Design (Combined Prefill and Decode)

This document explains how Q4Engine merges chunked prefill and autoregressive decode into a **single 40-layer forward pass**, eliminating redundant weight reads across **Qwen4-35B-A3B-FP8** (single GPU: 30 GDN layers, 10 QSA layers, 40 MoE layers; FP8, BF16, and strict FP32) on an **NVIDIA RTX PRO 6000 Blackwell** (SM120, 188 SMs, 128 MiB L2, 96 GiB GDDR7, 1,792 GB/s nominal bandwidth).

## 1. Mixed-batch execution

The scheduler can pack a prefill chunk and multiple decode requests into one step. The default mixed prefill cap is `1024` tokens. Short prompts with up to `512` tokens remaining can run alongside decode. The scheduler reserves two decode-only steps after each long prefill chunk.

```mermaid
flowchart LR
    A["Prefill and decode requests"] --> B["Pack decode rows and prefill segments"]
    B --> C["forward_mixed with segmented GDN and QSA"]
    C --> D["Gather emitting rows for lm_head"]
    D --> E["Synchronize and commit results"]
```

Mixed batches use the startup compute arena (`3.88 GiB` for up to `8192` tokens), cache pools and less than `40 KiB` of fixed metadata buffers.

### Weight and state traffic per pass

| Weight Component | Exact Bytes Read / Pass | Notes |
|---|---:|---|
| 80 attention/MLP Hyper-Connection weights | `693,370,880 B` (`661.25 MiB`) | Read every pass |
| Final Hyper-Connection weights | `8,404,992 B` (`8.02 MiB`) | Read every pass |
| Layer-1 PLE dense weights | `42,057,728 B` (`40.11 MiB`) | Read every pass |
| 30 GDN dense layers | `2,023,107,840 B` (`1,929.39 MiB`) | Read every pass |
| 10 QSA dense layers | `571,489,280 B` (`545.01 MiB`) | Read every pass |
| 40 MoE router & shared weights | `293,765,120 B` (`280.16 MiB`) | Read every pass |
| Primary BF16 `lm_head` `[248320, 2048]` | `1,017,118,720 B` (`970.00 MiB`) | Read only when at least one row emits a token |
| **Dense BF16 subtotal per pass** | **`4,649,314,560 B` (`4.649 GB`)** | Token embedding is sparse lookup (`4 KiB/token`) |
| 40-layer routed FP8 experts | `E(M) × 125.83 MB` (~`1.007 GB` for 1 token; ~`32.212 GB` for `M >= 256`) | Active expert count approaches 256 quickly with `M` |
| **Total large-batch weight traffic / pass** | **`36.861 GB`** | `20.57 ms` theoretical floor at nominal bandwidth |

Per-session recurrent and cache traffic (independent of merging once GDN is segmented):
- **GDN FP32 recurrent state**: `30 × 2 MiB` read + `30 × 2 MiB` write = **`120 MiB` (`125.83 MB`)** per session.
- **GDN conv history**: ~`2.81 MiB` read/write per session.
- **PLE dilated conv history**: ~`144 KiB` read/write per session.
- **QSA cache & index**: Up to `11.81 MB` primary cache + index scan (~`10.5 MB` at 32K, ~`41.9 MB` at 128K, ~`167.8 MB` at 512K).

## 2. Dispatch rules

Segmenting stateful operations lets requests with different context lengths share dense projections and expert weights.

- **GDN** uses a single-token kernel for decode and a chunked kernel for prefill. The decode segment skips the chunked FP32 intermediate matrix.
- **QSA** selects blocks and runs attention independently for each segment. For example, a decode request at `512K` tokens can use split-K parallelism while a cold `1024`-token prefill allocates only the scoring tiles it needs.

1. **Graphs for pure decode, `forward_mixed` for mixed steps**: Zero prefill tokens always executes via CUDA Graph. Any step containing both prefill and decode tokens within capacity limits (and free of penalty-isolated requests) takes `forward_mixed`.
2. **Output rows**. The engine gathers decode rows and final prefill rows using `emit_token_indices`. It skips `lm_head` when there are no output rows.
3. **Speculative decoding coordination**:
   - During mixed steps, decode requests advance by 1 normal token (or enter mixed multi-step speculative verify when eligible) while keeping the MTP KV cache synced.
   - Paired with `--decode-steps-per-prefill 2` (2 pure-decode steps after each long prefill), pure decode steps immediately return to full CUDA-Graph speculative decoding, balancing throughput and single-user latency.

---

## 3. Token Layout and Subsystem Integration

### 3.1 Decode-First, Prefill-After Contiguous Packing

To eliminate intermediate tensor shuffles, tokens are packed with **all decode tokens first, followed by contiguous prefill segments**:

```text
Token index:  0  1 ... D-1 | D ... end(prefill_0) | prefill_1 ... | total_tokens-1
              <-- decode -> <-- prefill seg 0 ---> <- prefill 1 -> ...
```

Because every arena base address is `256`-byte aligned and every per-row byte stride is a multiple of `32` bytes (e.g., `gdn_qkvz`: `24,576 B`/row, `qsa_attn_out`: `8,192 B`/row, `qsa_iq_out`: `512 B`/row, `qsa_selected_blocks`: `2,048 B`/row), **slicing at any decode count yields naturally 32-byte-aligned pointers for zero-copy wide-vector kernel dispatch**.

### 3.2 Per-Subsystem Behavior

| Subsystem | Execution in mixed steps |
|---|---|
| Embedding and HC | All tokens share the same kernels and HC weights. |
| Layer-1 PLE | Hashing and dilated convolution respect request boundaries. |
| GDN | Decode runs on the auxiliary stream and prefill on the main stream. They share the input and output projections and use separate state slots. |
| QSA | Input projection, preprocessing, tail writes and output projection are shared. Each segment uses its own block selection and sparse attention. |
| MoE | All tokens share routing and expert GEMMs. The shared expert runs on the auxiliary stream. |
| `lm_head` | A row gather selects only positions in `emit_token_indices`. |
| MTP draft layer | Single-step mixed batches synchronize the draft cache. Multi-step verification supports up to four speculative decode lanes. |
| Requests with sampling penalties | Requests with repetition, frequency or presence penalties run separately to preserve penalty ordering and the target distribution. |

---

## 4. Precision and Stability Guarantees

Unified mixed-batch execution satisfies every invariant defined in [ARCHITECTURE_SM120.md](ARCHITECTURE_SM120.md):

- **GDN recurrent state**: Strictly FP32 (`<= 2e-7` max error vs. reference, no TF32).
- **Dense projections & target `lm_head`**: BF16 storage + strict FP32 accumulation.
- **Routed MoE experts**: Native FP8 E4M3 + original FP32 scales (no E8M0 re-encoding).
- **Determinism**: No floating-point atomics; QSA block selection matches separated execution identically; row gather is a pure deterministic copy.
- **Zero-stale-state isolation**: New requests (`has_initial_states == 0`) reusing released slots must zero-initialize all four regions (GDN recurrent state, GDN conv, PLE conv, QSA tail) so stale bytes are never read.
- **Expected numerical delta vs. serial two-pass**: Stateful paths (GDN conv, PLE conv, QSA block selection) are bit-exact; GEMMs may pick different tile sizes at larger `M`, producing at most ~1 BF16 ULP rounding difference, well within the precision contract.

---

## 5. Verification and Acceptance Criteria

Before enabling mixed-batch execution by default in production, all five checks must pass:

1. **CPU memory and bounds tests**: Cover zero emissions, partial final chunks, asymmetric context lengths, mixed `has_initial_states` flags, and bounds guards with zero leaks and zero undefined behavior.
2. **GPU numerical parity**: Compare merged vs. serial two-pass across cold prefill, incremental continuation, heterogeneous lengths, mixed sampling, and MTP cache sync — zero NaN/Inf, zero block-selection divergence, zero state leakage.
3. **GPU runtime sanitizers**: `memcheck` zero out-of-bounds, `racecheck` zero races, and `initcheck` (with NaN-poisoned slots) zero uninitialized reads.
4. **Offline SASS compliance**: Zero TF32, zero floating-point atomics, zero read-only cache hints on writable buffers, zero invalid evict-first stores, and zero register spills.
5. **Performance acceptance**:
   - Pure-decode CUDA Graph latency shows no regression (within `±1.0%`).
   - Compare mixed steps and separate execution at `1024` prefill tokens with 1, 8, 16 and 32 decode lanes. Record latency and throughput for each case.
   - 100-request mixed long/short stress test passes with zero errors and zero resource leaks.
