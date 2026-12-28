#pragma once

#include "engine/core/dtype.hpp"
#include "engine/models/hy41/config.hpp"
#include "engine/models/hy41/weights.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/core/cuda_raii.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine::hy41 {

// ============================================================================
// Pure-CPU N-gram hashing and validity mask
// ============================================================================

struct Hy41EngramHashOutput {
    // Global row indices [num_tokens, 16] with per-head offsets already added,
    // ready to index Hy41EngramHostTable::data directly.
    std::vector<uint64_t> rows;
    // Token validity mask [num_tokens]: 1 = active text token, 0 = image/video/pad token.
    std::vector<uint8_t> ple_mask;
    size_t num_tokens = 0;
};

// Compute prefix-sum row offsets for all 16 hash heads of an Engram slot (0..3).
constexpr std::array<uint64_t, Hy41Config::kEngramTotalHeads>
compute_engram_head_offsets(size_t slot) noexcept {
    std::array<uint64_t, Hy41Config::kEngramTotalHeads> offsets{};
    if (slot >= Hy41Config::kNumEngramLayers) {
        return offsets;
    }
    uint64_t acc = 0;
    for (size_t h = 0; h < Hy41Config::kEngramTotalHeads; ++h) {
        offsets[h] = acc;
        acc += Hy41Config::kEngramHeadPrimes[slot][h];
    }
    return offsets;
}

// Compute 16 global Engram table row indices per token and the token validity mask.
// - slot: Engram slot index in [0..3] (layers {1, 11, 21, 31}).
// - token_ids: input token sequence [T].
// - doc_offsets: optional per-token document position [T]; when empty, defaults to 0..T-1.
// - lookup_table: frozen normalized-vocabulary mapping table (size 120818).
// - prev_token_1 / prev_token_2: previous 1 and 2 tokens before token_ids[0] for
//   single-step or chunked decode across chunk boundaries.
[[nodiscard]] Hy41EngramHashOutput compute_engram_hash_rows(
    size_t slot,
    std::span<const int32_t> token_ids,
    std::span<const int32_t> doc_offsets,
    std::span<const int32_t> lookup_table,
    int32_t prev_token_1 = Hy41Config::kEngramPadId,
    int32_t prev_token_2 = Hy41Config::kEngramPadId);

// Zero-allocation variant writing [T, 16] row indices into out_rows and [T] mask into out_mask.
void compute_engram_hash_rows_into(
    size_t slot,
    std::span<const int32_t> token_ids,
    std::span<const int32_t> doc_offsets,
    std::span<const int32_t> lookup_table,
    std::span<uint64_t> out_rows,
    std::span<uint8_t> out_mask,
    int32_t prev_token_1 = Hy41Config::kEngramPadId,
    int32_t prev_token_2 = Hy41Config::kEngramPadId);

// ============================================================================
// Native 16-bit BF16 mmap prefetch, multi-threaded CPU gather, and H2D staging
// ============================================================================

// Return the default host worker thread count for Engram gathering:
// scales to half the logical CPU cores clamped to [4, 16] (16 on a 32-core host),
// overridable via Q4_HY41_ENGRAM_THREADS.
[[nodiscard]] size_t default_engram_gather_threads() noexcept;

// Issue asynchronous OS read-ahead hints for a batch of global Engram table row indices.
void prefetch_engram_rows(const Hy41EngramHostTable& table,
                          std::span<const uint64_t> rows) noexcept;

// Gather native 16-bit BF16 rows [T, 16, 96] from the read-only host mmap table into dst_bf16.
// Keeps full 16-bit BF16 precision without re-quantization; positions with ple_mask[t] == 0
// are zero-filled to avoid unnecessary page faults.
void gather_engram_bf16_cpu(const Hy41EngramHostTable& table,
                            std::span<const uint64_t> rows,
                            std::span<const uint8_t> ple_mask,
                            uint16_t* dst_bf16,
                            size_t num_threads = default_engram_gather_threads());

// Reusable host/device staging buffer for asynchronous Engram gather and H2D transfer.
// Supports both CUDA-enabled and pure-CPU builds.
class Hy41EngramStaging {
public:
    Hy41EngramStaging() noexcept = default;
    ~Hy41EngramStaging() noexcept = default;

    Hy41EngramStaging(const Hy41EngramStaging&) = delete;
    Hy41EngramStaging& operator=(const Hy41EngramStaging&) = delete;
    Hy41EngramStaging(Hy41EngramStaging&&) noexcept = default;
    Hy41EngramStaging& operator=(Hy41EngramStaging&&) noexcept = default;

    // Grow staging buffers if max_tokens exceeds current capacity.
    void ensure_capacity(size_t max_tokens);

    // Release all host and device staging buffers.
    void reset() noexcept;

    [[nodiscard]] size_t capacity_tokens() const noexcept { return capacity_tokens_; }
    [[nodiscard]] size_t last_num_tokens() const noexcept { return last_num_tokens_; }

    [[nodiscard]] const uint16_t* host_bf16_data() const noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        return host_bf16_.data();
#else
        return host_bf16_.empty() ? nullptr : host_bf16_.data();
#endif
    }

    [[nodiscard]] const uint8_t* host_mask_data() const noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        return host_mask_.data();
#else
        return host_mask_.empty() ? nullptr : host_mask_.data();
#endif
    }

    // Prefetch and gather native 16-bit BF16 rows into host staging memory (CPU + CUDA builds).
    void prefetch_and_gather_host(const Hy41EngramHostTable& table,
                                  std::span<const uint64_t> rows,
                                  std::span<const uint8_t> ple_mask,
                                  size_t num_threads = default_engram_gather_threads());

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    // Prefetch rows, gather native 16-bit BF16 embeddings into pinned host memory,
    // enqueue asynchronous H2D copies on transfer_stream, and record the completion event.
    void prefetch_and_gather_async(const Hy41EngramHostTable& table,
                                   std::span<const uint64_t> rows,
                                   std::span<const uint8_t> ple_mask,
                                   cudaStream_t transfer_stream,
                                   size_t num_threads = default_engram_gather_threads());

    void prefetch_and_gather_async(const Hy41EngramHostTable& table,
                                   const Hy41EngramHashOutput& hash_output,
                                   cudaStream_t transfer_stream,
                                   size_t num_threads = default_engram_gather_threads());

    // Make compute_stream wait on the recorded H2D completion event.
    void wait_on_stream(cudaStream_t compute_stream) const;

    // Wait on the host until the latest asynchronous H2D transfer completes.
    void synchronize_ready() const;

    [[nodiscard]] const __nv_bfloat16* device_bf16() const noexcept { return dev_bf16_.data(); }
    [[nodiscard]] const uint8_t* device_mask() const noexcept { return dev_mask_.data(); }
    [[nodiscard]] cudaEvent_t ready_event() const noexcept { return ready_event_.get(); }
#endif

private:
    size_t capacity_tokens_ = 0;
    size_t last_num_tokens_ = 0;

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    CudaPinnedBuffer<uint16_t> host_bf16_{};
    CudaPinnedBuffer<uint8_t> host_mask_{};
    CudaDeviceBuffer<__nv_bfloat16> dev_bf16_{};
    CudaDeviceBuffer<uint8_t> dev_mask_{};
    CudaEvent ready_event_{};
#else
    std::vector<uint16_t> host_bf16_{};
    std::vector<uint8_t> host_mask_{};
#endif
};

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
// Device-side view of one ready Engram slot returned by Hy41EngramPipeline::wait_and_h2d_async.
// When all_active is true, device_mask is nullptr so the GPU forward kernel skips mask reads.
struct Hy41EngramSlotView {
    const __nv_bfloat16* device_bf16 = nullptr;
    const uint8_t* device_mask = nullptr;
    size_t num_tokens = 0;
    bool all_active = false;
};
#endif

// Descriptor for incremental DFly2.1 Engram prefetch overlapping GPU Draft execution.
// As GPU Draft publishes each draft slot k into host-mapped pinned memory (with system-scope
// fence), background CPU workers hash and gather that slot into the same [B * (S + 1), 16, 96]
// layout expected by Verify, eliminating host wait stalls before Layer 1.
struct Hy41EngramDfly2StreamingDesc {
    // Host-visible pinned buffer [B, draft_stride] written by GPU Draft; negative values fall
    // back to the sequence's anchor token.
    const volatile int32_t* mapped_draft_tokens = nullptr;
    // Optional host-visible buffer [B] storing per-sequence active draft counts before each
    // slot is published; when k >= mapped_draft_counts[b], falls back to the anchor token.
    const volatile int32_t* mapped_draft_counts = nullptr;
    // Host-visible counter published by GPU Draft after slot k (0-indexed) is written:
    // slot k is readable once *mapped_draft_ready_slot >= ready_slot_base + (k + 1).
    const volatile int32_t* mapped_draft_ready_slot = nullptr;
    size_t num_draft_slots = 0;      // S (e.g. 1..7); Verify token count is B * (S + 1)
    size_t draft_stride = 0;         // row stride in mapped_draft_tokens (0 -> num_draft_slots)
    int32_t ready_slot_base = 0;     // counter value before slot 0 is published (default 0 -> 1..S)
    uint32_t poll_timeout_ms = 5000; // safety timeout in ms (0 disables timeout)
};

// Asynchronous 2-bank double-buffered, 4-slot Engram prefetch/gather/H2D pipeline backed by
// a persistent background CPU worker thread pool.
// Works in both CUDA-enabled and pure-CPU builds.
class Hy41EngramPipeline {
public:
    explicit Hy41EngramPipeline(size_t num_threads = default_engram_gather_threads());
    ~Hy41EngramPipeline() noexcept;

    Hy41EngramPipeline(const Hy41EngramPipeline&) = delete;
    Hy41EngramPipeline& operator=(const Hy41EngramPipeline&) = delete;
    Hy41EngramPipeline(Hy41EngramPipeline&&) noexcept;
    Hy41EngramPipeline& operator=(Hy41EngramPipeline&&) noexcept;

    // Preallocate host and device buffers in both banks to avoid reallocations on the hot path.
    void ensure_capacity(size_t max_tokens);

    // Wait for any in-flight background work and release staging buffers while keeping workers alive.
    void reset() noexcept;

    // Submit all 4 Engram slots for a single sequence in the background (non-blocking).
    // Copies input token metadata internally so caller spans do not need to outlive this call.
    // All 4 slots run hash + optional read-ahead immediately; slot 0 is prioritized to finish first.
    void submit_layers(
        const std::array<Hy41EngramHostTable, Hy41Config::kNumEngramLayers>& tables,
        std::span<const int32_t> lookup_table,
        std::span<const int32_t> token_ids,
        std::span<const int32_t> doc_offsets,
        int32_t prev_token_1 = Hy41Config::kEngramPadId,
        int32_t prev_token_2 = Hy41Config::kEngramPadId);

    // Submit all 4 Engram slots for a batched multi-sequence step (non-blocking).
    // N-gram lookback respects sequence boundaries via seq_ids, falling back to
    // prev_token_1_per_seq[seq_id] and prev_token_2_per_seq[seq_id] at sequence boundaries.
    void submit_layers(
        const std::array<Hy41EngramHostTable, Hy41Config::kNumEngramLayers>& tables,
        std::span<const int32_t> lookup_table,
        std::span<const int32_t> token_ids,
        std::span<const int32_t> seq_ids,
        std::span<const int32_t> doc_offsets,
        std::span<const int32_t> prev_token_1_per_seq,
        std::span<const int32_t> prev_token_2_per_seq);

    // Submit incremental DFly2.1 Engram gathering (non-blocking): immediately starts hashing
    // and gathering all B anchor tokens (position 0 of each sequence) across Slots 0..3, then
    // polls desc.mapped_draft_ready_slot on a background worker to gather draft slots 0..S-1
    // as GPU Draft produces them. lookup_table and tables must remain valid until wait finishes.
    void submit_dfly2_streaming(
        const std::array<Hy41EngramHostTable, Hy41Config::kNumEngramLayers>& tables,
        std::span<const int32_t> lookup_table,
        std::span<const int32_t> anchor_token_ids,
        std::span<const int32_t> start_positions,
        std::span<const int32_t> prev_token_1_per_seq,
        std::span<const int32_t> prev_token_2_per_seq,
        const Hy41EngramDfly2StreamingDesc& desc);

    // Fire-and-forget speculative host-cache warmup for B anchor tokens across all 4 Engram
    // slots before DFly2 draft tokens are ready; does not disturb active bank staging buffers.
    void prefetch_anchor_tokens(
        const std::array<Hy41EngramHostTable, Hy41Config::kNumEngramLayers>& tables,
        std::span<const int32_t> lookup_table,
        std::span<const int32_t> anchor_token_ids,
        std::span<const int32_t> start_positions,
        std::span<const int32_t> prev_token_1_per_seq,
        std::span<const int32_t> prev_token_2_per_seq);

    // Signal any active submit_dfly2_streaming() poller to abort immediately.
    void cancel_streaming() noexcept;

    // Block on the host until background CPU gather completes for the given slot (0..3).
    void wait_slot_host(size_t slot);

    [[nodiscard]] const uint16_t* slot_host_bf16(size_t slot) const noexcept;
    [[nodiscard]] const uint8_t* slot_host_mask(size_t slot) const noexcept;
    [[nodiscard]] size_t slot_num_tokens(size_t slot) const noexcept;
    [[nodiscard]] bool slot_all_active(size_t slot) const noexcept;

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    // Wait for CPU gather of the given slot, enqueue asynchronous H2D copy on transfer_stream
    // (or compute_stream when transfer_stream is null), skip mask H2D when all tokens are active,
    // record completion event, and synchronize compute_stream with transfer_stream if distinct.
    [[nodiscard]] Hy41EngramSlotView wait_and_h2d_async(
        size_t slot,
        cudaStream_t compute_stream,
        cudaStream_t transfer_stream = nullptr);
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Engram forward options, workspace sizing, GPU launcher, and CPU reference
// ============================================================================

struct Hy41EngramOptions {
    // Keep false by default to preserve native 16-bit BF16 checkpoint precision.
    // Enable to match per-vector dynamic FP8 E4M3FN round-trip in unit tests.
    bool enable_fp8_round_trip = false;
    float rms_eps = Hy41Config::kEngramBf16Eps;
};

// Compute temporary device workspace bytes required by launch_hy41_engram_forward.
[[nodiscard]] size_t hy41_engram_workspace_bytes(size_t num_tokens) noexcept;

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
// Fused GPU Engram forward pass updating hidden_streams_inout [T, 4, 3072] in place.
// - gathered_bf16: [T, 16, 96] native BF16 embeddings on device.
// - ple_mask_dev: optional [T] validity mask on device (nullptr treats all tokens as active).
// - hidden_streams_inout: [T, 4, 3072] BF16 hidden streams updated in place for active tokens.
// - workspace: 256-byte aligned device buffer of at least hy41_engram_workspace_bytes(num_tokens).
void launch_hy41_engram_forward(cublasHandle_t blas,
                                const Hy41EngramLayerWeights& w,
                                const __nv_bfloat16* gathered_bf16,
                                const uint8_t* ple_mask_dev,
                                __nv_bfloat16* hidden_streams_inout,
                                size_t num_tokens,
                                void* workspace,
                                size_t workspace_bytes,
                                cudaStream_t stream,
                                const Hy41EngramOptions& opts = {});
#endif

// Host-memory mirror of Hy41EngramLayerWeights using raw 16-bit BF16 pointers.
// Callers may populate either the *_packed contiguous pointers, the per-head/per-stream
// pointer arrays, or both.
struct Hy41EngramHostLayerWeights {
    const uint16_t* lookup_per_head_norms_packed = nullptr;
    std::array<const uint16_t*, Hy41Config::kEngramTotalHeads> lookup_per_head_norms{};

    const uint16_t* value_proj_weight = nullptr;
    const uint16_t* value_proj_bias = nullptr;

    const uint16_t* key_proj_weights_packed = nullptr;
    const uint16_t* key_proj_biases_packed = nullptr;
    std::array<const uint16_t*, Hy41Config::kHcMult> key_proj_weights{};
    std::array<const uint16_t*, Hy41Config::kHcMult> key_proj_biases{};

    const uint16_t* norm_key_weights_packed = nullptr;
    const uint16_t* norm_query_weights_packed = nullptr;
    std::array<const uint16_t*, Hy41Config::kHcMult> norm_key_weights{};
    std::array<const uint16_t*, Hy41Config::kHcMult> norm_query_weights{};

    const uint16_t* unified_pre_gamma = nullptr;
    const uint16_t* unified_per_hc_scales_packed = nullptr;
    std::array<const uint16_t*, Hy41Config::kHcMult> unified_per_hc_scales{};
};

// Pure-CPU reference implementation matching launch_hy41_engram_forward formula-for-formula.
void engram_forward_cpu(const Hy41EngramHostLayerWeights& w,
                        const uint16_t* gathered_bf16,
                        const uint8_t* ple_mask,
                        uint16_t* hidden_streams_inout,
                        size_t num_tokens,
                        const Hy41EngramOptions& opts = {});

} // namespace q4::engine::hy41
