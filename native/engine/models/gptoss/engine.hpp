#pragma once

#include "engine/core/arena.hpp"
#include "engine/core/fast_loader.hpp"
#include "engine/core/model_spec.hpp"
#include "engine/core/scheduler.hpp"
#include "engine/core/session.hpp"
#include "engine/core/stage_profiler.hpp"
#include "engine/core/weight_budget.hpp"
#include "engine/models/gptoss/config.hpp"
#include "engine/models/gptoss/weights.hpp"

#include <algorithm>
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

using gptoss::GptOssConfig;
using gptoss::GptOssRuntimeShape;
using gptoss::GptOssWeightBudget;

// ============================================================================
// OpenAI gpt-oss Architectural & KV Geometry Constants
// ============================================================================
inline constexpr size_t kGptOssNumLayers = GptOssConfig::kNumLayers;               // 36
inline constexpr size_t kGptOssNumSwaLayers = GptOssConfig::kNumSwaLayers;         // 18
inline constexpr size_t kGptOssNumGlobalLayers = GptOssConfig::kNumGlobalLayers;   // 18
inline constexpr size_t kGptOssVocabSize = GptOssConfig::kVocabSize;               // 201088
inline constexpr size_t kGptOssHiddenSize = GptOssConfig::kHiddenSize;             // 2880
inline constexpr size_t kGptOssIntermediateSize = GptOssConfig::kIntermediateSize; // 2880
inline constexpr size_t kGptOssGateUpDim = GptOssConfig::kGateUpRows;              // 5760
inline constexpr size_t kGptOssNumQHeads = GptOssConfig::kNumQHeads;               // 64
inline constexpr size_t kGptOssNumKvHeads = GptOssConfig::kNumKvHeads;             // 8
inline constexpr size_t kGptOssGqaGroup = GptOssConfig::kGqaGroup;                 // 8
inline constexpr size_t kGptOssHeadDim = GptOssConfig::kHeadDim;                   // 64
inline constexpr size_t kGptOssQDim = GptOssConfig::kQDim;                         // 4096
inline constexpr size_t kGptOssKvDim = GptOssConfig::kKvDim;                       // 512
inline constexpr size_t kGptOssQkvDim = GptOssConfig::kQkvDim;                     // 5120
inline constexpr size_t kGptOssNumExperts = GptOssConfig::kNumExperts;             // 128
inline constexpr size_t kGptOssTopK = GptOssConfig::kTopK;                         // 4
inline constexpr size_t kGptOssMaxContextTokens = GptOssConfig::kMaxPositionEmbeddings; // 131072
inline constexpr size_t kGptOssSlidingWindow = GptOssConfig::kSlidingWindow;       // 128
inline constexpr size_t kGptOssSwaRingCapacity = GptOssConfig::kSwaRingCapacity;   // 256
inline constexpr size_t kGptOssPageTokens = GptOssConfig::kPageTokens;             // 256
inline constexpr size_t kGptOssMaxPagesPerSeq = GptOssConfig::kMaxPagesPerSeq;     // 512

inline constexpr size_t kGptOssGlobalKvPageBytes = GptOssConfig::kGlobalKvPageBytes; // 9,437,184 B
inline constexpr size_t kGptOssSwaSlotBytes = GptOssConfig::kSwaSlotBytes;           // 9,437,184 B
inline constexpr size_t kGptOssSm120VramBytes = size_t{96} * (size_t{1} << 30);
inline constexpr size_t kGptOssDefaultScratchBytes = size_t{256} << 20;            // 256 MiB floor
inline constexpr int kGptOssDecodeTopK = 64;

// Runtime-shape layer and KV byte geometry helpers (supports both 120b and 20b).
inline constexpr size_t gptoss_num_swa_layers(
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b()) noexcept {
    return (shape.num_layers + 1u) / 2u;
}

inline constexpr size_t gptoss_num_global_layers(
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b()) noexcept {
    return shape.num_layers / 2u;
}

inline constexpr bool gptoss_is_swa_layer(size_t layer_idx,
                                          size_t num_layers = kGptOssNumLayers) noexcept {
    return layer_idx < num_layers && ((layer_idx & 1u) == 0u);
}

inline constexpr bool gptoss_is_global_layer(size_t layer_idx,
                                             size_t num_layers = kGptOssNumLayers) noexcept {
    return layer_idx < num_layers && ((layer_idx & 1u) == 1u);
}

inline constexpr size_t gptoss_swa_layer_index(size_t layer_idx,
                                               size_t num_layers = kGptOssNumLayers) noexcept {
    return gptoss_is_swa_layer(layer_idx, num_layers) ? (layer_idx >> 1) : ~size_t{0};
}

inline constexpr size_t gptoss_global_layer_index(size_t layer_idx,
                                                  size_t num_layers = kGptOssNumLayers) noexcept {
    return gptoss_is_global_layer(layer_idx, num_layers) ? (layer_idx >> 1) : ~size_t{0};
}

inline constexpr size_t gptoss_swa_ring_capacity(
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b()) noexcept {
    return 2u * shape.sliding_window;
}

inline constexpr size_t gptoss_max_pages_per_seq(
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b()) noexcept {
    return (shape.max_position_embeddings + kGptOssPageTokens - 1u) / kGptOssPageTokens;
}

inline constexpr size_t gptoss_global_kv_page_bytes(
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b()) noexcept {
    return gptoss_num_global_layers(shape) * 2u * kGptOssPageTokens *
           shape.num_kv_heads * shape.head_dim * sizeof(uint16_t);
}

inline constexpr size_t gptoss_swa_slot_bytes(
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b()) noexcept {
    return gptoss_num_swa_layers(shape) * 2u * gptoss_swa_ring_capacity(shape) *
           shape.num_kv_heads * shape.head_dim * sizeof(uint16_t);
}

inline constexpr size_t gptoss_serialized_kv_page_bytes(
    size_t valid_tokens,
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b()) noexcept {
    const size_t toks = valid_tokens > kGptOssPageTokens ? kGptOssPageTokens : valid_tokens;
    if (toks == 0u) return 0u;
    return gptoss_num_global_layers(shape) * 2u * toks *
           shape.num_kv_heads * shape.head_dim * sizeof(uint16_t);
}

inline constexpr size_t gptoss_serialized_swa_slot_bytes(
    size_t committed_pos,
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b()) noexcept {
    const size_t win = committed_pos < shape.sliding_window ? committed_pos : shape.sliding_window;
    if (win == 0u) return 0u;
    return gptoss_num_swa_layers(shape) * 2u * win *
           shape.num_kv_heads * shape.head_dim * sizeof(uint16_t);
}

// ============================================================================
// Pure-CPU Engine Configuration (compiled under both Q4_CUDA=ON and Q4_CUDA=OFF)
// ============================================================================
struct GptOssEngineConfig {
    std::string model_dir;
    size_t max_batch_size = 64;
    size_t max_batched_tokens = 8192;
    size_t max_kv_pages = 512;          // 512 * 256 = 128K tokens (4.5 GiB BF16)
    size_t max_swa_slots = 66;          // max_batch_size + 2 (active + pad/spare slots)
    size_t scratch_bytes = 0;           // 0 => auto-size exact scratch arena for max_batched_tokens
    bool enable_cuda_graphs = true;
    double gpu_memory_utilization = 0.0; // 0 => fixed max_kv_pages; [0.10..0.98] => auto-size KV
    bool max_kv_pages_explicit = false;
    size_t vram_capacity_bytes = kGptOssSm120VramBytes;
    uint64_t config_hash = 0;
    std::vector<size_t> cuda_graph_buckets{1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64};
    bool enable_stage_profile = false;
    GptOssRuntimeShape shape = GptOssRuntimeShape::gptoss_120b();
};

std::vector<size_t> effective_gptoss_cuda_graph_buckets(const GptOssEngineConfig& cfg);

inline size_t select_gptoss_decode_graph_bucket(size_t batch_size,
                                                std::span<const size_t> buckets) noexcept {
    if (batch_size == 0u) return 0u;
    size_t best = 0u;
    for (size_t b : buckets) {
        if (b >= batch_size && (best == 0u || b < best)) {
            best = b;
        }
    }
    return best;
}

// ============================================================================
// Stage-Level CUDA-Event Micro-Profiler (zero overhead when disabled)
// ============================================================================
enum class GptOssStageProfileId : size_t {
    Embed = 0,
    Norm,
    QKV,
    AttnSwa,
    AttnGlobal,
    OProj,
    Router,
    MoeMxfp4,
    LmHead,
    HostSync,
    Count
};

const char* gptoss_stage_profile_name(GptOssStageProfileId id) noexcept;
using GptOssStageProfileReport =
    BasicStageProfileReport<GptOssStageProfileId, &gptoss_stage_profile_name>;

std::string format_gptoss_stage_profile_text(const GptOssStageProfileReport& rep);
std::string format_gptoss_stage_profile_json(const GptOssStageProfileReport& rep);

// ============================================================================
// Pure-CPU Exact VRAM Planner & Auto KV-Sizing
// ============================================================================
size_t compute_gptoss_min_scratch_bytes(
    size_t max_tokens,
    size_t max_batch,
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b()) noexcept;

struct GptOssEngineMemoryPlan {
    GptOssWeightBudget weights{};
    size_t weight_vram_bytes = 0;       // unaligned checkpoint weight bytes
    size_t weights_total_vram_bytes = 0; // 256B-aligned total weights (BF16 + MXFP4 pools)
    size_t bf16_weights_vram_bytes = 0;
    size_t mxfp4_weights_vram_bytes = 0;

    size_t max_kv_pages = 0;
    size_t kv_page_bytes = kGptOssGlobalKvPageBytes;
    size_t global_kv_pool_bytes = 0;

    size_t max_swa_slots = 0;
    size_t swa_slot_bytes = kGptOssSwaSlotBytes;
    size_t swa_ring_pool_bytes = 0;

    size_t min_scratch_bytes = 0;
    size_t scratch_arena_bytes = 0;

    size_t cuda_graph_io_bytes = 0;
    size_t cuda_graph_driver_overhead_bytes = 0;
    size_t cuda_graphs_total_bytes = 0;

    size_t total_vram_bytes = 0;
    size_t vram_capacity_bytes = 0;
    int64_t headroom_bytes = 0;
    bool fits_vram = false;

    size_t pages_for_128k_single_seq = kGptOssMaxPagesPerSeq;
    bool supports_128k_single_seq = false;
};

GptOssEngineMemoryPlan plan_gptoss_engine_memory(const GptOssEngineConfig& cfg);

struct GptOssKvAutoSizeResult {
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

GptOssKvAutoSizeResult resolve_gptoss_auto_kv_pages(
    const GptOssEngineConfig& cfg,
    size_t device_total_vram_bytes,
    size_t device_free_vram_bytes,
    double gpu_memory_utilization,
    bool explicit_kv_cap = false,
    size_t runtime_reserve_bytes = size_t{2} << 30);

// ============================================================================
// Pure-CPU Step Trace & Dry-Run Verification Helpers
// ============================================================================
struct GptOssDryRunStats {
    GptOssEngineMemoryPlan memory_plan{};
    size_t prompt_tokens = 0;
    size_t gen_tokens = 0;
    size_t prefill_steps = 0;
    size_t decode_steps = 0;
    size_t cuda_graph_launches = 0;
    size_t eager_launches = 0;
};

GptOssDryRunStats dry_run_gptoss_step(const GptOssEngineConfig& cfg,
                                      std::span<const int32_t> prompt_ids,
                                      size_t gen_tokens);

// ============================================================================
// Forward Input/Sampling Descriptors (zero cudaMalloc during inference)
// ============================================================================
struct GptOssSamplingOptions {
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
// All device pointers are pre-allocated by caller or GptOssEngine's fixed graph I/O buffers.
struct GptOssForwardInputs {
    const int32_t* token_ids = nullptr;          // [total_tokens]
    const int32_t* positions = nullptr;          // [total_tokens]
    const int32_t* seq_ids = nullptr;            // [total_tokens] lane in [0, num_seqs)
    const int32_t* swa_slot_ids = nullptr;       // [num_seqs] persistent SWA ring slot in [0, max_swa_slots)
    const int32_t* cu_seqlens_q = nullptr;       // [num_seqs + 1] packed token offsets
    const int32_t* seq_lens = nullptr;           // [num_seqs] total seq len after appending this step
    const int32_t* block_table = nullptr;        // [num_seqs, max_pages] physical Global KV page IDs
    const int32_t* emit_token_indices = nullptr; // [num_emit_seqs] token rows for lm_head (nullable => last token of each seq)

    // Optional penalty buffers (for eager sampling with penalties).
    const int32_t* prompt_ids_i32 = nullptr;
    int prompt_len = 0;
    const int32_t* output_ids_i32 = nullptr;
    int output_len = 0;

    int num_seqs = 0;
    int total_tokens = 0;
    int max_pages = 0;
    int max_kv_len = 0;                          // upper bound across active seq_lens for Split-K planning
    int num_emit_seqs = -1;                      // -1 => emit 1 row per seq (last token); 0 => skip lm_head

    // Unified mixed prefill+decode partition (0 when pure prefill or pure decode):
    // Decode lanes occupy [0, num_decode_seqs), prefill lanes occupy [num_decode_seqs, num_seqs).
    int num_decode_seqs = 0;
    int num_prefill_seqs = 0;
    const int32_t* prefill_cu_seqlens_q = nullptr; // [num_prefill_seqs + 1]

    GptOssSamplingOptions sampling{};

    // Longest appended prefill chunk, excluding decode lanes and cached prefixes.
    // Zero keeps the packed-token grid bound when the host does not know the lengths.
    int max_prefill_q_len = 0;
};

bool validate_gptoss_forward_inputs(const GptOssForwardInputs& in, std::string* err = nullptr);

namespace detail {
void set_gptoss_mixed_prefill_max_kv_len_hint(int32_t max_kv_len) noexcept;
} // namespace detail

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Fixed-address device I/O buffer for lazy per-bucket CUDA Graph decode replay.
struct GptOssDecodeGraphIO {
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

// ============================================================================
// GptOssEngine: 36-Layer (or 24-Layer 20B) MXFP4 MoE SM120 Inference Engine
// ============================================================================
class GptOssEngine {
public:
    explicit GptOssEngine(GptOssEngineConfig cfg);
    ~GptOssEngine();

    GptOssEngine(const GptOssEngine&) = delete;
    GptOssEngine& operator=(const GptOssEngine&) = delete;

    // Rebuilds KV pools, SWA ring pool, scratch arena, fixed Graph I/O slabs, and
    // captured CUDA Graphs while keeping the loaded weights resident in VRAM.
    // Caller must drain active requests and reset session metadata beforehand.
    void reconfigure_pools_keeping_weights(GptOssEngineConfig next);
    void reconfigure_for_hot_reload(GptOssEngineConfig next) {
        reconfigure_pools_keeping_weights(std::move(next));
    }
    void reconfigure_runtime(GptOssEngineConfig next) {
        reconfigure_pools_keeping_weights(std::move(next));
    }

    const GptOssEngineConfig& config() const noexcept;
    const GptOssEngineMemoryPlan& memory_plan() const noexcept;
    const ColdStartProfile& cold_start_profile() const noexcept;
    const gptoss::GptOssWeights& weights() const noexcept;
    cudaStream_t primary_stream() const noexcept;

    // Access fixed-address CUDA Graph I/O buffers (caller stages pinned H2D into these
    // before launch_decode_graph).
    const GptOssDecodeGraphIO& decode_graph_io() const noexcept;

    // ------------------------------------------------------------------------
    // Eager Forward Paths (Prefill, Unified Mixed, Decode)
    // ------------------------------------------------------------------------
    // Runs all layers (alternating SWA-128 / Full-128K) + final norm + optional lm_head.
    // - If token_ids_out != nullptr and logits_out == nullptr: uses fused BF16 lm_head
    //   greedy argmax (zero [M, vocab] logits DRAM).
    // - If logits_out != nullptr: computes full [num_emit, vocab] BF16 logits via gemm_bf16
    //   and (if token_ids_out != nullptr) samples according to in.sampling.
    void forward_prefill(const GptOssForwardInputs& in,
                         nv_bfloat16* logits_out,
                         int32_t* token_ids_out,
                         cudaStream_t stream = nullptr);

    void forward_prefill_topk(const GptOssForwardInputs& in,
                              float* topk_vals_out,
                              int32_t* topk_ids_out,
                              int top_k = kGptOssDecodeTopK,
                              cudaStream_t stream = nullptr);

    void forward_mixed(const GptOssForwardInputs& in,
                       nv_bfloat16* logits_out,
                       int32_t* token_ids_out,
                       cudaStream_t stream = nullptr);

    void forward_mixed_topk(const GptOssForwardInputs& in,
                            float* topk_vals_out,
                            int32_t* topk_ids_out,
                            int top_k = kGptOssDecodeTopK,
                            cudaStream_t stream = nullptr);

    void forward_decode(const GptOssForwardInputs& in,
                        nv_bfloat16* logits_out,
                        int32_t* token_ids_out,
                        cudaStream_t stream = nullptr);

    void forward_decode_topk(const GptOssForwardInputs& in,
                             float* topk_vals_out,
                             int32_t* topk_ids_out,
                             int top_k = kGptOssDecodeTopK,
                             cudaStream_t stream = nullptr);

    // Convenience aliases matching direct batch naming.
    void prefill_batch(const GptOssForwardInputs& in,
                       nv_bfloat16* logits_out,
                       int32_t* token_ids_out,
                       cudaStream_t stream = nullptr) {
        forward_prefill(in, logits_out, token_ids_out, stream);
    }

    void decode_batch(const GptOssForwardInputs& in,
                      nv_bfloat16* logits_out,
                      int32_t* token_ids_out,
                      cudaStream_t stream = nullptr) {
        forward_decode(in, logits_out, token_ids_out, stream);
    }

    // ------------------------------------------------------------------------
    // Lazy Per-Bucket CUDA Graph Capture, Replay & Prewarm
    // ------------------------------------------------------------------------
    bool has_decode_graph(size_t bucket, bool topk_mode = false) const noexcept;
    bool capture_decode_graph(size_t bucket, bool topk_mode = false, int top_k = kGptOssDecodeTopK);
    void launch_decode_graph(size_t bucket, bool topk_mode = false, cudaStream_t stream = nullptr);
    size_t prewarm_decode_graphs(std::span<const size_t> buckets = {},
                                 bool include_topk = false,
                                 int top_k = kGptOssDecodeTopK);

    // ------------------------------------------------------------------------
    // KV Page & SWA Ring Slot Copy (for SessionPool COW & Prefix Caching)
    // ------------------------------------------------------------------------
    void copy_kv_page_async(PageId dst_page,
                            PageId src_page,
                            size_t valid_tokens = kGptOssPageTokens,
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
    GptOssStageProfileReport stage_profile_report() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

namespace gptoss {

using ::q4::engine::GptOssDryRunStats;
using ::q4::engine::GptOssEngineConfig;
using ::q4::engine::GptOssEngineMemoryPlan;
using ::q4::engine::GptOssForwardInputs;
using ::q4::engine::GptOssKvAutoSizeResult;
using ::q4::engine::GptOssSamplingOptions;
using ::q4::engine::GptOssStageProfileId;
using ::q4::engine::GptOssStageProfileReport;
using ::q4::engine::compute_gptoss_min_scratch_bytes;
using ::q4::engine::dry_run_gptoss_step;
using ::q4::engine::effective_gptoss_cuda_graph_buckets;
using ::q4::engine::format_gptoss_stage_profile_json;
using ::q4::engine::format_gptoss_stage_profile_text;
using ::q4::engine::gptoss_stage_profile_name;
using ::q4::engine::plan_gptoss_engine_memory;
using ::q4::engine::resolve_gptoss_auto_kv_pages;
using ::q4::engine::select_gptoss_decode_graph_bucket;
using ::q4::engine::validate_gptoss_forward_inputs;

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
using ::q4::engine::GptOssDecodeGraphIO;
using ::q4::engine::GptOssEngine;
#endif

} // namespace gptoss

} // namespace q4::engine
