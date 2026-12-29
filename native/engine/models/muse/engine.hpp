#pragma once

#include "engine/core/arena.hpp"
#include "engine/core/fast_loader.hpp"
#include "engine/core/model_spec.hpp"
#include "engine/core/scheduler.hpp"
#include "engine/core/session.hpp"
#include "engine/core/stage_profiler.hpp"
#include "engine/core/weight_budget.hpp"
#include "engine/models/muse/weights.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// ============================================================================
// Muse Glimmer 1.5 30B NVFP4 Architectural Constants (aliased from weights.hpp)
// ============================================================================
inline constexpr size_t kMuseVocabSize = kMuseVocab;
inline constexpr size_t kMuseHiddenSize = kMuseHidden;
inline constexpr size_t kMuseIntermediateSize = kMuseIntermediate;
inline constexpr size_t kMuseNumLayers = kMuseLayers;
inline constexpr size_t kMuseNumQHeads = kMuseQHeads;
inline constexpr size_t kMuseNumKvHeads = kMuseKvHeads;
inline constexpr size_t kMuseQDim = kMuseQRows;                                // 4096
inline constexpr size_t kMuseKvDim = kMuseKvRows;                              // 256
inline constexpr size_t kMuseQkvGateDim = kMuseQkvgRows;                       // 8704
inline constexpr size_t kMuseGateUpDim = kMuseGateUpRows;                      // 39936
inline constexpr size_t kMuseNumLocalLayers = kMuseLocalLayers;                // 39
inline constexpr size_t kMuseNumGlobalLayers = kMuseGlobalLayers;              // 13
inline constexpr size_t kMusePageTokens = 256;
inline constexpr size_t kMuseMaxContextTokens = kMuseMaxPositionEmbeddings;    // 1M context
inline constexpr size_t kMuseMaxPagesPerSeq =
    (kMuseMaxContextTokens + kMusePageTokens - 1u) / kMusePageTokens;          // 4096

// DFlash2-16 assistant constants.
inline constexpr size_t kMuseDFlashNumTargetLayers = kMuseDFlash2TargetLayerCount;
inline constexpr std::array<int32_t, kMuseDFlashNumTargetLayers> kMuseDFlashTargetLayerIds = {
    1, 13, 25, 37, 49};
inline constexpr size_t kMuseDFlashTargetAuxDim =
    kMuseDFlashNumTargetLayers * kMuseHiddenSize;                              // 33280
inline constexpr size_t kMuseDFlashMaxBlockSize = kMuseDFlash2BlockSize;       // 16
inline constexpr size_t kMuseDFlashMaxDraftLen = kMuseDFlash2MaxDraftLen;      // 15
inline constexpr size_t kMuseDFlashMaxVerifyBatch = 8;
inline constexpr size_t kMuseDFlashSelectorTopK = kMuseDFlash2SelectorTopK;    // 16

inline constexpr float kMuseRmsNormEps = kMuseRmsEps;

// KV cache element byte geometry.
// Physical SWA ring capacity is 4096 (2x logical sliding_window=2048, power-of-2) so
// chunked prefill up to 2048 tokens AND multi-token DFlash2-16 verify never overwrite
// older slots still needed by token 0's 2048-token causal window!
inline constexpr size_t kMuseSwaRingCapacity = 2u * kMuseSlidingWindow;                 // 4096
inline constexpr size_t kMuseSwaSlotBytes =
    kMuseNumLocalLayers * kMuseSwaRingCapacity * 2u * kMuseNumKvHeads * kMuseHeadDim * 2u; // 163,577,856 B
inline constexpr size_t kMuseGlobalKvBf16PageBytes =
    kMusePageTokens * kMuseNumGlobalLayers * 2u * kMuseNumKvHeads * kMuseHeadDim * 2u;   // 3,407,872 B
// QAT-native NVFP4 unit-scale KV: 128 elements -> 64B packed E2M1 + 8B FP8 E4M3FN block-16 scales = 72B/head.
inline constexpr size_t kMuseGlobalKvNvfp4HeadBytes = (kMuseHeadDim / 2u) + (kMuseHeadDim / 16u); // 72 B
inline constexpr size_t kMuseGlobalKvNvfp4PageBytes =
    kMusePageTokens * kMuseNumGlobalLayers * 2u * kMuseNumKvHeads * kMuseGlobalKvNvfp4HeadBytes; // 958,464 B

inline constexpr size_t kMuseSm120VramBytes = size_t{96} * (size_t{1} << 30);
inline constexpr size_t kMuseDFlashWeightBytes = 1868000000ULL;                // ~1.74 GiB assistant
inline constexpr size_t kMuseDefaultScratchBytes = size_t{512} << 20;          // 512 MiB default floor

inline constexpr bool muse_is_global_layer(size_t layer_idx) noexcept {
    return is_muse_global_layer(layer_idx);
}
inline constexpr int muse_dflash_target_slot(size_t layer_idx) noexcept {
    for (size_t i = 0; i < kMuseDFlashNumTargetLayers; ++i) {
        if (static_cast<size_t>(kMuseDFlashTargetLayerIds[i]) == layer_idx) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// Runtime-selectable Global NoPE paged KV dtype.
enum class MuseGlobalKvDtype : uint8_t {
    Bf16 = 0,
    Nvfp4 = 1,
};

inline constexpr const char* muse_global_kv_dtype_name(MuseGlobalKvDtype dt) noexcept {
    return dt == MuseGlobalKvDtype::Nvfp4 ? "nvfp4" : "bf16";
}

inline constexpr size_t muse_global_kv_page_bytes(MuseGlobalKvDtype dt) noexcept {
    return dt == MuseGlobalKvDtype::Nvfp4 ? kMuseGlobalKvNvfp4PageBytes
                                          : kMuseGlobalKvBf16PageBytes;
}

inline constexpr size_t muse_serialized_kv_page_bytes(MuseGlobalKvDtype dt,
                                                      size_t valid_tokens) noexcept {
    const size_t toks = valid_tokens > kMusePageTokens ? kMusePageTokens : valid_tokens;
    if (toks == 0u) return 0u;
    if (dt == MuseGlobalKvDtype::Nvfp4) {
        return kMuseNumGlobalLayers * toks * 2u * kMuseNumKvHeads * kMuseGlobalKvNvfp4HeadBytes;
    }
    return kMuseNumGlobalLayers * 2u * toks * kMuseNumKvHeads * kMuseHeadDim * 2u;
}

inline constexpr size_t muse_serialized_swa_slot_bytes(size_t committed_pos) noexcept {
    const size_t win = committed_pos < kMuseSlidingWindow ? committed_pos : kMuseSlidingWindow;
    return kMuseNumLocalLayers * 2u * win * kMuseNumKvHeads * kMuseHeadDim * 2u;
}

// Pure-CPU configurable parameters for MuseEngine planning, dry-run, and runtime.
struct MuseEngineConfig {
    std::string model_dir;
    std::string dflash_model_dir;
    size_t dflash_block_size = kMuseDFlashMaxBlockSize; // [2, 16], default 16
    size_t max_batch_size = 32;
    size_t max_batched_tokens = 8192;
    size_t max_kv_pages = 512;          // 512 * 256 = 128K tokens (BF16: 1.63 GiB; NVFP4: 468 MiB)
    size_t max_swa_slots = 34;          // max_batch_size + 2 (active + scratch/pad slots)
    size_t scratch_bytes = 0;           // 0 => auto-size exact minimum temporary memory pool for max_batched_tokens
    MuseGlobalKvDtype global_kv_dtype = MuseGlobalKvDtype::Bf16;
    bool enable_cuda_graphs = true;
    bool use_w4a4_mlp = true;           // use fused W4A4 MLP (small-M kernel up to threshold, cuBLASLt above)
    size_t w4a4_min_m = 1;              // unify ALL M=1..4096 on QAT-native W4A4 (overridable via Q4_MUSE_W4A4_MIN_M)
    double gpu_memory_utilization = 0.0; // 0 => fixed max_kv_pages; [0.10..0.98] => auto-size KV
    bool max_kv_pages_explicit = false;
    size_t vram_capacity_bytes = kMuseSm120VramBytes;
    uint64_t config_hash = 0;
    std::vector<size_t> cuda_graph_buckets{1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64};
    bool enable_stage_profile = false;

    bool dflash_enabled() const noexcept { return !dflash_model_dir.empty(); }
};

size_t muse_resolve_w4a4_min_m(size_t fallback) noexcept;
std::vector<size_t> effective_muse_cuda_graph_buckets(const MuseEngineConfig& cfg);

// ============================================================================
// Stage-Level CUDA-Event Micro-Profiler (zero overhead when disabled)
// ============================================================================
enum class MuseStageProfileId : size_t {
    Embed = 0,
    Norm,
    QKVGate,
    AttnLocal,
    AttnGlobal,
    OProj,
    GateUpSwiGLU,
    Down,
    LmHead,
    DFlashDraft,
    Verify,
    HostSync,
    Count
};

const char* muse_stage_profile_name(MuseStageProfileId id) noexcept;
using MuseStageProfileReport = BasicStageProfileReport<MuseStageProfileId, &muse_stage_profile_name>;

std::string format_muse_stage_profile_text(const MuseStageProfileReport& rep);
std::string format_muse_stage_profile_json(const MuseStageProfileReport& rep);

// ============================================================================
// Pure-CPU Exact VRAM Planner & Auto KV-Sizing
// ============================================================================
struct MuseEngineMemoryPlan {
    size_t weight_vram_bytes = 0;
    size_t weights_total_vram_bytes = 0;

    MuseGlobalKvDtype global_kv_dtype = MuseGlobalKvDtype::Bf16;
    size_t max_kv_pages = 0;
    size_t kv_page_bytes = 0;
    size_t global_kv_pool_bytes = 0;

    size_t max_swa_slots = 0;
    size_t swa_slot_bytes = kMuseSwaSlotBytes;
    size_t swa_ring_pool_bytes = 0;

    size_t min_scratch_bytes = 0;
    size_t scratch_arena_bytes = 0;

    size_t cuda_graph_io_bytes = 0;
    size_t cuda_graph_driver_overhead_bytes = 0;
    size_t cuda_graphs_total_bytes = 0;

    size_t dflash_weights_bytes = 0;
    size_t dflash_kv_cache_bytes = 0;
    size_t dflash_workspace_bytes = 0;
    size_t dflash_total_vram_bytes = 0;

    size_t total_vram_bytes = 0;
    size_t vram_capacity_bytes = 0;
    int64_t headroom_bytes = 0;
    bool fits_vram = false;

    size_t pages_for_128k_single_seq = (131072u + kMusePageTokens - 1u) / kMusePageTokens;
    size_t pages_for_1m_single_seq = kMuseMaxPagesPerSeq;
    bool supports_128k_single_seq = false;
    bool supports_1m_single_seq = false;
};

MuseEngineMemoryPlan plan_muse_engine_memory(const MuseEngineConfig& cfg);

struct MuseKvAutoSizeResult {
    bool ok = false;
    std::string error;
    size_t device_total_vram_bytes = 0;
    size_t device_free_vram_bytes = 0;
    size_t fixed_non_kv_bytes = 0;
    size_t per_page_bytes = 0;
    size_t resolved_max_kv_pages = 0;
    size_t kv_cache_bytes = 0;
    bool capped_by_explicit = false;
};

MuseKvAutoSizeResult resolve_muse_auto_kv_pages(
    const MuseEngineConfig& cfg,
    size_t device_total_vram_bytes,
    size_t device_free_vram_bytes,
    double gpu_memory_utilization,
    bool explicit_kv_cap = false,
    size_t runtime_reserve_bytes = size_t{4} << 30);

// ============================================================================
// Pure-CPU Step Trace & Dry-Run Verification Helpers
// ============================================================================
struct MuseDryRunStats {
    MuseEngineMemoryPlan memory_plan{};
    size_t prompt_tokens = 0;
    size_t gen_tokens = 0;
    size_t prefill_steps = 0;
    size_t decode_steps = 0;
    size_t cuda_graph_launches = 0;
    size_t eager_launches = 0;
};

MuseDryRunStats dry_run_muse_step(const MuseEngineConfig& cfg,
                                  std::span<const int32_t> prompt_ids,
                                  size_t gen_tokens);

// ============================================================================
// Forward & DFlash2-16 Verification Input/Output Descriptors
// ============================================================================
struct MuseSamplingOptions {
    bool greedy = true;
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    double uniform_u = 0.5;
};

// Device pointers for one forward_prefill / forward_mixed / forward_decode step.
// All device pointers are pre-allocated by caller or MuseEngine's fixed graph I/O buffers;
// ZERO cudaMalloc happens during inference.
struct MuseForwardInputs {
    const int32_t* token_ids = nullptr;          // [total_tokens]
    const int32_t* positions = nullptr;          // [total_tokens]
    const int32_t* seq_ids = nullptr;            // [total_tokens] lane in [0, num_seqs)
    const int32_t* swa_slot_ids = nullptr;       // [num_seqs] persistent SWA ring slot in [0, max_swa_slots)
    const int32_t* cu_seqlens_q = nullptr;       // [num_seqs + 1] packed token offsets
    const int32_t* seq_lens = nullptr;           // [num_seqs] total seq len after appending this step
    const int32_t* block_table = nullptr;        // [num_seqs, max_pages] physical Global NoPE KV page IDs
    const int32_t* emit_token_indices = nullptr; // [num_emit_seqs] token rows to project through lm_head (nullable => last token of each seq)

    // Optional penalty buffers (for eager sampling with penalties).
    const int32_t* prompt_ids_i32 = nullptr;
    int prompt_len = 0;
    const int32_t* output_ids_i32 = nullptr;
    int output_len = 0;

    int num_seqs = 0;
    int total_tokens = 0;
    int max_pages = 0;
    int max_kv_len = 0;                          // upper bound across active seq_lens (helps Split-K heuristics)
    int num_emit_seqs = -1;                      // -1 => emit 1 row per seq (last token); 0 => skip lm_head

    // Unified mixed prefill+decode partition (0 when pure prefill or pure decode):
    // Decode lanes occupy [0, num_decode_seqs), prefill lanes occupy [num_decode_seqs, num_seqs).
    int num_decode_seqs = 0;
    int num_prefill_seqs = 0;
    const int32_t* prefill_cu_seqlens_q = nullptr; // [num_prefill_seqs + 1]

    // Optional DFlash2 target-layer hidden state capture buffer:
    // When non-null, layers {1, 13, 25, 37, 49} write [total_tokens, 6656] BF16 slices into
    // dflash_target_hidden_out [total_tokens, 5 * 6656 = 33280] (contiguous per-token concat).
    void* dflash_target_hidden_out = nullptr;

    MuseSamplingOptions sampling{};

    // Longest appended prefill chunk, excluding decode lanes and cached prefixes.
    // Zero keeps the packed-token grid when the host does not know the lengths.
    int max_prefill_q_len = 0;
};

bool validate_muse_forward_inputs(const MuseForwardInputs& in, std::string* err = nullptr);

// Flat POD output for one sequence in a DFlash2-16 parallel verify step (block_size <= 16).
struct MuseDFlashVerifySeqOutput {
    int32_t drafted = 0;                                         // K in [1..15]
    int32_t accepted = 0;                                        // accepted drafts in [0..K]
    int32_t rejected = 0;                                        // K - accepted
    int32_t needs_rollback = 0;                                  // 1 if accepted < K (rollback = seq_len decrement!)
    int32_t emitted_token = 0;                                   // bonus / corrected token
    int32_t committed_tokens[kMuseDFlashMaxBlockSize]{};         // [0..accepted] valid (accepted + 1 tokens)
};

// Pure-CPU lossless greedy verifier for DFlash2-16 (exact parity vs AR greedy).
inline MuseDFlashVerifySeqOutput muse_dflash_verify_greedy_cpu(
    std::span<const int32_t> drafts,
    std::span<const int32_t> target_tokens) {
    const size_t K = drafts.size();
    MuseDFlashVerifySeqOutput out{};
    out.drafted = static_cast<int32_t>(K);
    if (K == 0 || K > kMuseDFlashMaxDraftLen || target_tokens.size() < K + 1u) {
        return out;
    }
    int32_t acc = 0;
    while (acc < static_cast<int32_t>(K) &&
           drafts[static_cast<size_t>(acc)] == target_tokens[static_cast<size_t>(acc)]) {
        out.committed_tokens[static_cast<size_t>(acc)] = drafts[static_cast<size_t>(acc)];
        ++acc;
    }
    const int32_t emitted = target_tokens[static_cast<size_t>(acc)];
    out.accepted = acc;
    out.rejected = static_cast<int32_t>(K) - acc;
    out.needs_rollback = (acc < static_cast<int32_t>(K)) ? 1 : 0;
    out.emitted_token = emitted;
    out.committed_tokens[static_cast<size_t>(acc)] = emitted;
    return out;
}

// Pure-CPU lossless stochastic Block Verification (arXiv:2403.10444 Alg. 2) over sparse top-K.
MuseDFlashVerifySeqOutput muse_dflash_verify_stochastic_cpu(
    std::span<const float> target_topk_vals,   // [(K+1) * k_max]
    std::span<const int32_t> target_topk_ids,  // [(K+1) * k_max]
    std::span<const int32_t> drafts,           // [K]
    std::span<const int32_t> cand_ids,         // optional [K * 16]
    std::span<const float> draft_probs,        // optional [K * 16]
    float temperature,
    int32_t top_k,
    float top_p,
    std::span<const double> u_accept,          // [K]
    std::span<const double> u_sample,          // [K+1]
    int k_max);

inline constexpr int kMuseW2Stops = 16;
inline constexpr int kMuseW2Columns = 6 + kMuseW2Stops;

// One 8-byte-aligned transfer carries all DFlash2 stochastic controls to the GPU.
struct MuseDFlashStochSlabLayout {
    size_t off_u_accept = 0;               // double [V * K]
    size_t off_u_sample = 0;               // double [V * S]
    size_t off_selector_uniforms = 0;      // double [V * K]
    size_t off_seed_selector_uniforms = 0; // double [V * K]
    size_t off_temperatures = 0;           // float  [V]
    size_t off_top_ks = 0;                 // int32  [V]
    size_t off_target_top_ps = 0;          // float  [V]
    size_t off_top_ps = 0;                 // float  [V]
    size_t total_bytes = 0;
};

inline constexpr MuseDFlashStochSlabLayout muse_dflash_stoch_slab_layout(
    size_t max_batch, size_t block_size) noexcept {
    MuseDFlashStochSlabLayout l{};
    const size_t k = (block_size > 1u) ? (block_size - 1u) : 1u;
    size_t off = 0;
    l.off_u_accept = off;
    off += max_batch * k * sizeof(double);
    l.off_u_sample = off;
    off += max_batch * block_size * sizeof(double);
    l.off_selector_uniforms = off;
    off += max_batch * k * sizeof(double);
    l.off_seed_selector_uniforms = off;
    off += max_batch * k * sizeof(double);
    l.off_temperatures = off;
    off += max_batch * sizeof(float);
    l.off_top_ks = off;
    off += max_batch * sizeof(int32_t);
    l.off_target_top_ps = off;
    off += max_batch * sizeof(float);
    l.off_top_ps = off;
    off += max_batch * sizeof(float);
    l.total_bytes = (off + 7u) & ~size_t{7u};
    return l;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Fixed-address device I/O buffer for lazy per-bucket CUDA Graph decode replay.
struct MuseDecodeGraphIO {
    size_t max_batch = 0;
    size_t max_pages = 0;
    int32_t* input_slab = nullptr;      // owns five SoA vectors + pitched block_table
    int32_t* token_ids = nullptr;       // [max_batch]
    int32_t* positions = nullptr;       // [max_batch]
    int32_t* seq_ids = nullptr;         // [max_batch]
    int32_t* swa_slot_ids = nullptr;    // [max_batch]
    int32_t* seq_lens = nullptr;        // [max_batch]
    int32_t* block_table = nullptr;     // [max_batch, max_pages]
    int32_t* out_token_ids = nullptr;   // [max_batch]
    float* out_topk_vals = nullptr;     // [max_batch, 64]
    int32_t* out_topk_ids = nullptr;    // [max_batch, 64]
};

// Fixed-address device I/O buffer for DFlash2-16 verify + draft pipeline.
struct MuseDFlashVerifyIO {
    size_t max_batch = 0;               // <= kMuseDFlashMaxVerifyBatch (8)
    size_t block_size = 16;
    size_t max_pages = 0;
    int32_t* input_slab = nullptr;      // [(kMuseW2Columns + max_pages) * max_batch]
    int32_t* start_pos_dev = nullptr;   // [V] column 0
    int32_t* anchor_dev = nullptr;      // [V] column 2 (column 1 is swa_slot_ids)
    int32_t* valid_start_dev = nullptr; // [V] column 3
    int32_t* remaining_dev = nullptr;   // [V] column 4
    int32_t* stop_count_dev = nullptr;  // [V] column 5
    int32_t* stops_dev = nullptr;       // [V, kMuseW2Stops]
    int32_t* draft_tokens_dev = nullptr; // [V, K] stable current snapshot
    MuseDFlashVerifySeqOutput* out_verify_dev = nullptr; // [V]
    int32_t* scatter_count_dev = nullptr;
    int32_t* next_anchor_tokens_dev = nullptr;
    int32_t* draft_prefix_dev = nullptr; // safe draft prefix (clamped for terminal/max_ctx)
    int32_t* next_draft_tokens_dev = nullptr; // [V, K]
    int32_t* next_cand_ids_dev = nullptr;     // [V, K, 16]
    float* next_draft_probs_dev = nullptr;    // [V, K, 16]
    // Coalesced per-lane stochastic draft selector + GPU Block Verification controls.
    void* stoch_slab = nullptr;
    size_t stoch_slab_bytes = 0;
    float* temperatures_dev = nullptr;        // [V]
    int32_t* top_ks_dev = nullptr;            // [V]
    float* target_top_ps_dev = nullptr;       // [V]
    float* top_ps_dev = nullptr;              // [V] draft selector top_p (1.0f)
    double* u_accept_dev = nullptr;           // [V, K]
    double* u_sample_dev = nullptr;           // [V, S]
    double* selector_uniforms_dev = nullptr;  // [V, K] next-round draft uniforms
    double* seed_selector_uniforms_dev = nullptr; // [V, K] bootstrap-only draft uniforms
    int32_t* token_ids = nullptr;       // [max_batch * block_size]
    int32_t* positions = nullptr;       // [max_batch * block_size]
    int32_t* seq_ids = nullptr;         // [max_batch * block_size]
    int32_t* swa_slot_ids = nullptr;    // [max_batch] (column 1 of input_slab)
    int32_t* seq_lens = nullptr;        // [max_batch]
    int32_t* cu_seqlens_q = nullptr;    // [max_batch + 1]
    int32_t* block_table = nullptr;     // [max_batch, max_pages] (suffix of input_slab)
    int32_t* target_tokens_out = nullptr; // [max_batch * block_size] greedy argmax
    float* target_topk_vals_out = nullptr; // [max_batch * block_size * 64]
    int32_t* target_topk_ids_out = nullptr; // [max_batch * block_size * 64]
    nv_bfloat16* captured_hidden = nullptr; // [max_batch * block_size, 33280]
};

// ============================================================================
// MuseEngine: 52-Layer Dense NVFP4 SM120 Inference Engine
// ============================================================================
class MuseEngine {
public:
    explicit MuseEngine(MuseEngineConfig cfg);
    ~MuseEngine();

    // The caller drains requests and resets all session metadata before replacing KV storage.
    void reconfigure_runtime(MuseEngineConfig next);

    MuseEngine(const MuseEngine&) = delete;
    MuseEngine& operator=(const MuseEngine&) = delete;

    const MuseEngineConfig& config() const noexcept;
    const MuseEngineMemoryPlan& memory_plan() const noexcept;
    const ColdStartProfile& cold_start_profile() const noexcept;
    cudaStream_t primary_stream() const noexcept;

    bool has_dflash2() const noexcept;
    size_t dflash_block_size() const noexcept;

    // Access fixed-address CUDA Graph I/O buffers (caller stages pinned H2D into these
    // before launch_decode_graph / forward_dflash_verify_and_draft).
    const MuseDecodeGraphIO& decode_graph_io() const noexcept;
    const MuseDFlashVerifyIO& dflash_verify_io() const noexcept;

    // ------------------------------------------------------------------------
    // Eager Forward Paths (Prefill, Unified Mixed, Decode, Multi-Token Verify)
    // ------------------------------------------------------------------------
    // Runs all 52 layers + final norm + optional fused lm_head.
    // - If token_ids_out != nullptr and logits_out == nullptr: uses fused W4A16 lm_head +
    //   output_multiplier + softcap + greedy argmax (ZERO [M, 202048] logits DRAM!).
    // - If logits_out != nullptr: writes scaled + softcapped BF16 logits [num_emit, 202048]
    //   and (if token_ids_out != nullptr) samples according to in.sampling.
    void forward_prefill(const MuseForwardInputs& in,
                         nv_bfloat16* logits_out,
                         int32_t* token_ids_out,
                         cudaStream_t stream = nullptr);

    // Fused W4A16 lm_head + top-K (k <= 64) for batched penalty-free stochastic prefill
    // without materializing full [num_emit, 202048] logits in DRAM.
    void forward_prefill_topk(const MuseForwardInputs& in,
                              float* topk_vals_out,
                              int32_t* topk_ids_out,
                              int top_k = 64,
                              cudaStream_t stream = nullptr);

    void forward_mixed(const MuseForwardInputs& in,
                       nv_bfloat16* logits_out,
                       int32_t* token_ids_out,
                       cudaStream_t stream = nullptr);

    // Fused W4A16 lm_head + top-K (k <= 64) for mixed prefill+decode steps with
    // penalty-free stochastic sampling, without writing full [num_emit, 202048] logits to VRAM.
    void forward_mixed_topk(const MuseForwardInputs& in,
                            float* topk_vals_out,
                            int32_t* topk_ids_out,
                            int top_k = 64,
                            cudaStream_t stream = nullptr);

    void forward_decode(const MuseForwardInputs& in,
                        nv_bfloat16* logits_out,
                        int32_t* token_ids_out,
                        cudaStream_t stream = nullptr);

    // Fused W4A16 lm_head + top-K (k <= 64) for stochastic decode / verify without
    // materializing full [M, 202048] logits in DRAM.
    void forward_decode_topk(const MuseForwardInputs& in,
                             float* topk_vals_out,
                             int32_t* topk_ids_out,
                             int top_k = 64,
                             cudaStream_t stream = nullptr);

    // ------------------------------------------------------------------------
    // Lazy Per-Bucket CUDA Graph Capture & Replay
    // ------------------------------------------------------------------------
    bool has_decode_graph(size_t bucket, bool topk_mode = false) const noexcept;
    bool capture_decode_graph(size_t bucket, bool topk_mode = false, int top_k = 64);
    void launch_decode_graph(size_t bucket, bool topk_mode = false, cudaStream_t stream = nullptr);

    // ------------------------------------------------------------------------
    // DFlash2-16 Speculative Drafting & Parallel Block Verify
    // ------------------------------------------------------------------------
    // Feed captured 5-layer target hidden states [num_tokens, 33280] into DFlash2 Draft KV
    // for a single slot or batch of slots.
    void dflash_reset_slot(int32_t swa_slot, cudaStream_t stream = nullptr);
    void dflash_commit_context(int32_t swa_slot,
                               const nv_bfloat16* target_hidden_5l,
                               int32_t num_tokens,
                               int32_t start_pos,
                               cudaStream_t stream = nullptr);
    // Run 5-layer DFlash2-16 draft model from anchor token -> block_size-1 draft tokens
    // (and optional top-16 candidate IDs & draft probabilities for lossless stochastic verify).
    void dflash_draft_step(const int32_t* swa_slots_dev,
                           const int32_t* anchor_tokens_dev,
                           const int32_t* anchor_positions_dev,
                           int32_t batch_size,
                           int32_t* draft_tokens_out_dev,      // [B, block_size - 1]
                           int32_t* cand_ids_out_dev = nullptr, // optional [B, (block_size-1)*16]
                           float* draft_probs_out_dev = nullptr, // optional [B, (block_size-1)*16]
                           cudaStream_t stream = nullptr,
                           const int32_t* valid_starts_dev = nullptr,
                           const float* temperatures_dev = nullptr,
                           const float* top_ps_dev = nullptr,
                           const double* selector_uniforms_dev = nullptr);

    // Zero-sync combined DFlash2-16 verify + async L49 precompute + scatter + next draft.
    // Single worker, primary stream only. When cpu_verify=true, leaves precommit staging live
    // for scatter_dflash_verified(B) after CPU Block Verification.
    void forward_dflash_verify_and_draft(int32_t batch_size,
                                         bool cpu_verify,
                                         bool topk,
                                         bool seed);
    void scatter_dflash_verified(int32_t batch_size);

    // Zero-sync single-CTA GPU draft slot compactor: permutes resident next_draft_tokens
    // (and optionally next_cand_ids + next_draft_probs) from old lane indices packed in
    // src_lanes_packed (4 bits/dst lane) into [0..new_batch-1], eliminating seed=true
    // re-drafts on bucket shrink transitions (8->6->4->3->2->1)!
    void compact_dflash_draft_slots(uint32_t src_lanes_packed,
                                    int32_t new_batch,
                                    bool copy_stochastic,
                                    cudaStream_t stream = nullptr);

    // ------------------------------------------------------------------------
    // KV Page & SWA Ring Slot Copy (for SessionPool COW & Prefix Caching)
    // ------------------------------------------------------------------------
    void copy_kv_page_async(PageId dst_page,
                            PageId src_page,
                            size_t valid_tokens = kMusePageTokens,
                            cudaStream_t stream = nullptr);
    void copy_swa_slot_async(int32_t dst_slot,
                             int32_t src_slot,
                             cudaStream_t stream = nullptr);

    // ------------------------------------------------------------------------
    // L2/L4 Tiered KV/State Cache Host Serialization (Dedicated Transfer Stream)
    // ------------------------------------------------------------------------
    size_t serialized_kv_page_bytes(size_t valid_tokens) const noexcept;
    size_t serialized_swa_slot_bytes(size_t committed_pos) const noexcept;
    bool export_kv_page_to_host(PageId page,
                                size_t valid_tokens,
                                void* host_dst,
                                size_t dst_bytes);
    bool import_kv_page_from_host(PageId page,
                                  size_t valid_tokens,
                                  const void* host_src,
                                  size_t src_bytes);
    bool export_swa_slot_to_host(int32_t swa_slot,
                                 size_t committed_pos,
                                 void* host_dst,
                                 size_t dst_bytes);
    bool import_swa_slot_from_host(int32_t swa_slot,
                                   size_t committed_pos,
                                   const void* host_src,
                                   size_t src_bytes);

    // ------------------------------------------------------------------------
    // Stage-Level CUDA-Event Micro-Profiler
    // ------------------------------------------------------------------------
    void set_stage_profile_enabled(bool enabled);
    void reset_stage_profile();
    MuseStageProfileReport stage_profile_report() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
