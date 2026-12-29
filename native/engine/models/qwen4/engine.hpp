#pragma once

#include "engine/core/arena.hpp"
#ifdef Q4_ENGINE_HAS_DFLASH2
#include "engine/models/qwen4/dflash2.hpp"
#endif
#include "engine/models/qwen4/mtp.hpp"
#include "engine/core/scheduler.hpp"
#include "engine/core/session.hpp"
#include "engine/core/stage_profiler.hpp"
#include "engine/models/qwen4/weights.hpp"

#define Q4_ENGINE_HAS_MTP_WIRE 1

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/core/cuda_raii.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// RTX PRO 6000 Blackwell Workstation Edition (SM120) nominal VRAM capacity.
inline constexpr size_t kSm120VramBytes = size_t{96} * (size_t{1} << 30);
inline constexpr size_t kEngineRopeTableBytes =
    kMaxLength * 64u * sizeof(uint16_t); // [1M, 64] BF16 = 128 MiB
inline constexpr size_t kEngineRawTailRingSlots = 4u; // matches qsa_prepare ring indexed by pos % 4
inline constexpr size_t kEngineRawTailPerLayerSlotBytes =
    kEngineRawTailRingSlots * (128u * sizeof(uint16_t) + 3u * sizeof(int64_t));
inline constexpr size_t kEngineMainKvPagePerLayerBytes =
    SessionGeometry::kPageTokens * 2u * 2u * (256u / 2u + 256u / 16u); // 1,216,512 B
inline constexpr size_t kEngineIndexKvPagePerLayerBytes =
    SessionGeometry::kCompressedBlocksPerPage * 128u; // 67,584 B
inline constexpr size_t kEngineGraphNodeOverheadBytes = 1024u; // conservative driver estimate per node
inline constexpr size_t kEngineLmHeadArgmaxMaxBlocks = 752u; // 188 个计算单元 × 每单元 4 个线程块
inline constexpr int kEngineGdnDecodeVSplits = 8; // 8 * 32 heads = 256 blocks at B=1

// One cache entry per batch and QSA indexer shape. The bool constructor keeps
// existing callers' short/full selection. Longer prompts never use a shorter cap.
class DecodeVisibility {
public:
    static constexpr size_t kTiers = 4;
    constexpr DecodeVisibility(bool short_only = false) : index_(short_only ? 1 : 0) {}
    static constexpr DecodeVisibility select(size_t visible, bool intermediate) noexcept {
        DecodeVisibility tier(visible <= 512u);
        if (intermediate && visible > 512u) {
            tier.index_ = visible <= 4096u ? 2 : (visible <= 32768u ? 3 : 0);
        }
        return tier;
    }
    constexpr size_t index() const noexcept { return index_; }
    constexpr size_t key(size_t batch) const noexcept { return batch * kTiers + index_; }
    constexpr int cap(int pool_limit) const noexcept {
        constexpr int limits[kTiers] = {static_cast<int>(kMaxLength / 4u), 512, 4096, 32768};
        return pool_limit < limits[index_] ? pool_limit : limits[index_];
    }
private:
    uint8_t index_;
};

// Pure-CPU parser for Q4_DFLASH_TREE environment variable:
//   0 ("0"/"off"/"false"): disable B=1 2-branch DFlash2 tree (pure linear chain)
//   1 ("1"/"on"/"true"/"auto" or unset): adaptive 2-branch tree (2 x blk=4 = M=8) whenever B=1 runs blk=4
//   2 ("2"/"force"/"always"): force 2-branch tree (2 x blk=4 = M=8) from step 0 at solitary B=1
//   3 ("3"/"router"/"router3"/"dynamic"): zero-lag per-step 3-way dynamic router (Lin8 vs Tree 2x4 vs Lin4)
inline int parse_dflash_tree_mode(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 1;
    if ((v[0] == '0' && v[1] == '\0') ||
        std::string_view(v) == "off" || std::string_view(v) == "false") {
        return 0;
    }
    if ((v[0] == '2' && v[1] == '\0') ||
        std::string_view(v) == "force" || std::string_view(v) == "always") {
        return 2;
    }
    if ((v[0] == '3' && v[1] == '\0') ||
        std::string_view(v) == "router" || std::string_view(v) == "router3" ||
        std::string_view(v) == "dynamic") {
        return 3;
    }
    return 1;
}

// Mode 3 scores both proposals after sampling branch B. Conditioning
// acceptance on the resulting choice of verifier would change q_B while
// the residual sampler still uses the original probabilities. Select the
// tree before drawing either branch when sampling stochastically.
inline constexpr int dflash_verification_mode(int requested, bool stochastic) noexcept {
    return stochastic && requested == 3 ? 1 : requested;
}

// Pure-CPU configurable parameters for Q4Engine planning, CPU-only simulation, and runtime.
struct EngineConfig {
    std::string model_dir;
    std::string index_path;
    size_t max_batch_size = 32;
    size_t max_batched_tokens = 8192;
    size_t max_kv_pages = 512;
    size_t max_resident_states = 32;
    size_t scratch_bytes = 0; // 0 => auto-size exact minimum scratch pool for max_batched_tokens
    bool enable_cuda_graphs = true;
    bool intermediate_decode_graphs = false;
    bool dflash_sync_greedy = false;
    bool mtp_sync_greedy = false; // Commit a common prefix for the backend's greedy decode batch.
    bool cache_prompt_hidden = false;
    size_t mtp_depth = 0;
    bool speculation_enabled = true;
    std::string dflash_model_dir;
    size_t dflash_block_size = 8; // DFlash2 block size in [2, 8] (default 8 -> 7 drafts)
    bool enable_dual_stream = true;
    bool enable_prefix_cache = true;
    bool enable_resident_tail = true;
    bool enable_checkpoints = true;
    size_t checkpoint_interval = 0;
    bool ple_table_on_gpu = false;
    bool force_ple_on_cpu = false;       // true => keep 19 GiB PLE table in Host RAM for max KV cache
    bool pin_full_ple_table = false;
    double gpu_memory_utilization = 0.0; // 0 => fixed max_kv_pages; [0.10..0.98] => auto-size KV cache
    bool max_kv_pages_explicit = false;  // true => cap auto-sized pages by max_kv_pages when > 0
    size_t vram_capacity_bytes = kSm120VramBytes;
    uint64_t config_hash = 0;
    std::vector<size_t> cuda_graph_buckets{1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    bool enable_stage_profile = false;
    // Additional worker-only graphs do not change scheduler or verification widths.
    bool enable_compact_ar_graphs = false;

    bool dflash_enabled() const noexcept { return !dflash_model_dir.empty(); }
    size_t sampling_bytes_per_slot() const noexcept {
        return cache_prompt_hidden ? kHidden * sizeof(uint16_t) : 0u;
    }
};

// Returns the smallest bucket >= batch_size from buckets, or 0 if batch_size == 0
// or no bucket fits.
inline size_t select_decode_graph_bucket(size_t batch_size,
                                         std::span<const size_t> buckets) noexcept {
    if (batch_size == 0) return 0;
    size_t best = 0;
    for (size_t b : buckets) {
        if (b >= batch_size && (best == 0 || b < best)) {
            best = b;
        }
    }
    return best;
}

// Keep scheduler and verification bucket widths stable. The extra physical
// buckets are used only for greedy/top-K decode with one otherwise unused row.
inline bool compact_ar_bucket(const EngineConfig& cfg, size_t rows) noexcept {
    return (rows == 5u || rows == 7u) && cfg.enable_compact_ar_graphs &&
           cfg.enable_cuda_graphs && cfg.mtp_depth == 0 && cfg.max_batch_size >= 8u &&
           cfg.max_resident_states >= 8u && cfg.max_batched_tokens >= 8u &&
           select_decode_graph_bucket(rows, cfg.cuda_graph_buckets) == rows + 1u;
}

// Returns effective sorted unique decode CUDA Graph buckets for cfg.
// Keeps default max_batch_size<=32 identical ({1,2,3,4,6,8,12,16,24,32}), and automatically
// includes 64 when max_batch_size >= 64 && max_resident_states >= 64 if using the default list.
std::vector<size_t> effective_cuda_graph_buckets(const EngineConfig& cfg);

// Stage-level CUDA-Event micro-profiler identifiers (zero overhead when enable_stage_profile==false).
enum class StageProfileId : size_t {
    EmbedPle = 0,
    Hc,
    Gdn,
    GdnConv,
    GdnRecurrent,
    Qsa,
    QsaPrepare,
    QsaIndex,
    QsaAttn,
    QsaOProj,
    Moe,
    LmHead,
    DFlashCapture,
    DFlashCommit,
    DFlashDraft,
    VerifyRollback,
    HostSync,
    Count
};

const char* stage_profile_name(StageProfileId id) noexcept;
using StageProfileReport = BasicStageProfileReport<StageProfileId, &stage_profile_name>;

std::string format_stage_profile_text(const StageProfileReport& rep);
std::string format_stage_profile_json(const StageProfileReport& rep);

// Convenience preset configs matching PLAN.md capacity targets on 96 GiB SM120.
EngineConfig make_1m_single_seq_config(size_t max_batched_tokens = 8192);
EngineConfig make_128k_x32_config(size_t max_batched_tokens = 8192);

struct CudaGraphBucketPlan {
    size_t bucket_size = 0;
    size_t fixed_io_bytes = 0;
    size_t estimated_nodes = 0;
    size_t driver_overhead_bytes = 0;
    size_t total_bytes = 0;
};

struct EngineMemoryPlan {
    // Model weights & staging.
    WeightBudget weights_budget{};
    size_t dense_bf16_bytes = 0;
    size_t fp8_expert_bytes = 0;
    size_t fp32_scale_bytes = 0;
    size_t ple_table_fp8_bytes = 0;
    size_t ple_staging_device_bytes = 0;
    size_t ple_staging_host_bytes = 0;
    size_t weights_total_vram_bytes = 0;

    // Paged QSA KV cache (NVFP4 main KV + FP8 E4M3 indexer K).
    size_t max_kv_pages = 0;
    size_t main_kv_page_bytes = 0;
    size_t index_kv_page_bytes = 0;
    size_t kv_page_bytes = 0;
    size_t kv_cache_total_bytes = 0;

    // Resident states per active/cached sequence slot (FP32 GDN + BF16 Conv + BF16 PLE + QSA raw tail ring).
    size_t max_resident_states = 0;
    size_t gdn_recurrent_state_bytes = 0;
    size_t gdn_conv_state_bytes = 0;
    size_t ple_history_state_bytes = 0;
    size_t qsa_raw_tail_state_bytes = 0;
    size_t resident_state_slot_bytes = 0;
    size_t resident_states_total_bytes = 0;

    // Shared M-RoPE table [1M, 64] BF16.
    size_t rope_table_bytes = 0;

    // Pre-allocated decode CUDA Graph buckets & estimated driver graph memory.
    bool enable_cuda_graphs = true;
    std::vector<CudaGraphBucketPlan> graph_buckets;
    size_t cuda_graph_fixed_buffers_bytes = 0;
    size_t cuda_graph_driver_overhead_bytes = 0;
    size_t cuda_graphs_total_bytes = 0;

    // 临时显存池（运行时零 cudaMalloc）。
    size_t min_scratch_bytes = 0;
    size_t scratch_arena_bytes = 0;

    // Optional MTP (1-layer looped draft + draft-only INT4 lm_head + dynamic snapshot slots) VRAM breakdown.
    size_t mtp_weights_bytes = 0;
    size_t mtp_draft_lm_head_bytes = 0;
    size_t mtp_kv_cache_bytes = 0;
    size_t mtp_snapshot_states_bytes = 0;
    size_t mtp_total_vram_bytes = 0;

    // Optional DFlash2 (5-layer block-diffusion drafter + 2048-ring BF16 Draft KV + snapshot slots) VRAM breakdown.
    size_t dflash_weights_bytes = 0;
    size_t dflash_kv_cache_bytes = 0;
    size_t dflash_workspace_bytes = 0;
    size_t dflash_snapshot_states_bytes = 0;
    size_t dflash_total_vram_bytes = 0;

    // Totals & feasibility against vram_capacity_bytes (default 96 GiB).
    size_t total_vram_bytes = 0;
    size_t vram_capacity_bytes = 0;
    int64_t headroom_bytes = 0;
    bool fits_vram = false;
    size_t host_ram_bytes = 0;

    // Capacity flags for configured KV/state pools and theoretical 96 GiB check.
    size_t pages_for_1m_single_seq = 0;
    size_t pages_for_128k_x32 = 0;
    bool supports_1m_single_seq = false;
    bool supports_128k_x32 = false;
    size_t max_single_seq_tokens_in_pool = 0;
};

// Pure-CPU exact VRAM & host-RAM planner for Q4Engine (no CUDA runtime required).
EngineMemoryPlan plan_engine_memory(const EngineConfig& cfg);

// vLLM-style KV-cache auto-sizing reserves.
inline constexpr size_t kDefaultAutoKvRuntimeReserveBytes = size_t{4} << 30;  // 4.0 GiB (CUDA ctx + cuBLASLt)
inline constexpr size_t kMinAutoKvFreeSafetyBytes = size_t{1536} << 20;     // 1.5 GiB free-VRAM floor
inline constexpr double kMinGpuMemoryUtilization = 0.10;
inline constexpr double kMaxGpuMemoryUtilization = 0.98;

struct KvAutoSizeResult {
    bool ok = false;
    std::string error;
    size_t device_total_vram_bytes = 0;
    size_t device_free_vram_bytes = 0;
    size_t other_used_vram_bytes = 0;
    size_t target_total_vram_bytes = 0;
    size_t budget_for_engine_bytes = 0;
    size_t fixed_non_kv_bytes = 0;
    size_t per_page_bytes = 0;
    size_t resolved_max_kv_pages = 0;
    size_t kv_cache_bytes = 0;
    size_t runtime_reserve_bytes = 0;
    bool ple_table_on_gpu = false;
    bool capped_by_explicit = false;
};

// Pure-CPU vLLM-style automatic KV page sizing against device total/free VRAM.
KvAutoSizeResult resolve_auto_kv_pages(
    const EngineConfig& cfg,
    size_t device_total_vram_bytes,
    size_t device_free_vram_bytes,
    double gpu_memory_utilization,
    bool explicit_kv_cap = false,
    size_t runtime_reserve_bytes = kDefaultAutoKvRuntimeReserveBytes);

// 将 QSA FP8 索引打分临时缓冲严格限制在预留的临时显存池预算内。
// Guarantees query_chunk_size * logits_stride_elems * 4 <= reserved_bytes for all M and contexts.
struct QsaIndexChunkPlan {
    size_t query_chunk_size = 1;
    size_t logits_stride_elems = 0;
    size_t buffer_bytes = 0;
    size_t reserved_bytes = 0;
    size_t num_chunks = 1;
};

QsaIndexChunkPlan plan_qsa_index_chunks(size_t max_batch_size,
                                        size_t num_queries,
                                        size_t max_visible_blocks) noexcept;

// Exact per-layer kernel launch & stream accounting trace produced by dry_run_step.
struct LayerLaunchTrace {
    size_t layer_index = 0;
    bool is_qsa = false;
    bool has_ple = false;
    size_t primary_launches = 0;
    size_t aux_launches = 0;
    size_t dual_stream_overlaps = 0;
    size_t graph_nodes = 0;
};

struct StepTrace {
    uint64_t step_index = 0;
    bool is_prefill = false;
    bool is_decode = false;
    bool used_cuda_graph = false;
    size_t cuda_graph_bucket = 0;
    size_t batch_size = 0;
    size_t total_tokens = 0;
    size_t gdn_layers_executed = 0;
    size_t qsa_layers_executed = 0;
    size_t ple_layers_executed = 0;
    size_t moe_layers_executed = 0;
    size_t dual_stream_gdn_overlaps = 0;
    size_t dual_stream_moe_overlaps = 0;
    size_t page_copy_ops = 0;
    size_t state_copy_ops = 0;
    bool used_greedy_m1_fast_path = false;
    bool used_full_lm_head_sampler = false;
    size_t primary_kernel_launches = 0;
    size_t aux_kernel_launches = 0;
    size_t total_kernel_launches = 0;
    size_t estimated_graph_nodes = 0;
    std::vector<LayerLaunchTrace> layers;
};

struct EngineDryRunStats {
    EngineMemoryPlan memory_plan{};
    size_t prompt_tokens = 0;
    size_t gen_tokens = 0;
    size_t prefill_steps = 0;
    size_t decode_steps = 0;
    size_t total_steps = 0;
    size_t total_layers_executed = 0;
    size_t gdn_layers_per_step = 0;
    size_t qsa_layers_per_step = 0;
    size_t ple_layer_index = kPleLayer;
    size_t ple_h2d_transfers = 0;
    size_t total_dual_stream_gdn_overlaps = 0;
    size_t total_dual_stream_moe_overlaps = 0;
    size_t total_page_copy_ops = 0;
    size_t total_state_copy_ops = 0;
    size_t greedy_m1_fast_path_steps = 0;
    size_t full_sampler_steps = 0;
    size_t cuda_graph_launches = 0;
    size_t eager_launches = 0;
    size_t prefix_matched_tokens = 0;
    size_t recompute_tokens = 0;
    size_t aligned_vllm_recompute_tokens = 0;
    size_t resident_tail_saved_tokens = 0;
    size_t mtp_depth = 0;
    size_t mtp_drafted_tokens = 0;
    size_t mtp_accepted_tokens = 0;
    std::vector<size_t> cuda_graph_buckets_used;
    std::vector<StepTrace> step_traces;
    SessionStats session_stats{};
    SchedulerStats scheduler_stats{};
    MtpStats mtp_stats{};
};

// Pure-CPU end-to-end step simulator running SessionPool + Scheduler + MtpController
// and emitting exact 40-layer (30 GDN + 10 QSA + Layer-1 PLE + MoE + final HC + LM Head)
// kernel launch, stream overlap, CUDA Graph bucket, and copy-op traces.
EngineDryRunStats dry_run_step(const EngineConfig& cfg,
                               std::span<const int64_t> prompt_ids,
                               size_t gen_tokens,
                               bool greedy = true);

// Pure-CPU helper verifying exact resident tail reuse vs 2176-token aligned recompute.
EngineDryRunStats dry_run_resident_tail_reuse(const EngineConfig& cfg,
                                              std::span<const int64_t> base_prompt_ids,
                                              std::span<const int64_t> extended_prompt_ids,
                                              size_t gen_tokens = 1,
                                              bool greedy = true);

// 纯 CPU 辅助函数，验证写时复制分叉与按需页/状态拷贝的执行逻辑。
EngineDryRunStats dry_run_cow_fork(const EngineConfig& cfg,
                                   std::span<const int64_t> base_prompt_ids,
                                   std::span<const int64_t> branch_a_ext_ids,
                                   std::span<const int64_t> branch_b_ext_ids,
                                   size_t gen_tokens = 1,
                                   bool greedy = true);

// Compute exact per-step trace matching Q4Engine::forward_{prefill,decode} launch topology.
StepTrace trace_forward_step(const EngineConfig& cfg,
                             uint64_t step_index,
                             bool is_prefill,
                             size_t batch_size,
                             size_t total_tokens,
                             bool greedy,
                             size_t page_copy_ops = 0,
                             size_t state_copy_ops = 0);

// Exact device sampling config mirrored into EngineStepOptions (matches sampler.hpp).
struct EngineSamplingOptions {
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

// Per-step device metadata bound before forward_prefill / forward_mixed / forward_decode.
// All pointers are caller-owned or taken from Q4Engine's pre-allocated bucket buffers;
// zero cudaMalloc occurs inside forward_prefill, forward_mixed, forward_decode, or step.
struct EngineForwardInputs {
    bool tree_verify = false;  // Two branches of a single request.
    const int64_t* token_ids = nullptr;          // [total_tokens] device token IDs
    const int64_t* positions = nullptr;          // [total_tokens] (or [3, total_tokens] if 2D M-RoPE)
    const int32_t* positions_i32 = nullptr;      // [total_tokens] int32 positions for QSA attn
    const int32_t* seq_ids = nullptr;            // [total_tokens] slot in [0, num_seqs)
    const int32_t* state_indices = nullptr;      // [num_seqs] resident state slot IDs
    const int32_t* cu_seqlens_q = nullptr;       // [num_seqs + 1] packed token offsets
    const int32_t* chunk_offsets = nullptr;      // [num_seqs + 1] prefix sum of ceil(len/64) for GDN CP
    const int32_t* seq_lens = nullptr;           // [num_seqs] total seq len after appending step
    const int32_t* visible_blocks = nullptr;     // [num_queries] (pos + 1) / 4 for QSA indexer
    const int32_t* block_table = nullptr;        // [num_seqs, max_pages] physical QSA page IDs
    const uint8_t* has_initial_states = nullptr; // [num_seqs] nullable (all true if null)
    const int32_t* prompt_ids_i32 = nullptr;     // optional for penalty sampling
    int prompt_len = 0;
    const int32_t* output_ids_i32 = nullptr;     // optional for penalty sampling
    int output_len = 0;

    // Host token IDs for Layer-1 demand-only PLE lookup (prefill / mixed / eager decode).
    // Ignored when inside CUDA Graph capture (graph reads pre-staged ple_staging().device_raw()).
    // On eager decode with empty host_tokens_for_ple, whatever is already in
    // ple_staging().device_raw() is reused as-is.
    std::span<const int64_t> host_tokens_for_ple{};
    std::array<int64_t, 2> ple_prior{q4::PleTable::eos, q4::PleTable::eos};
    std::array<int64_t, 2>* ple_next_prior = nullptr;
    // Optional per-sequence PLE state for batched steps (B > 1).
    // When non-empty, each sequence's (t-2, t-1) history is hashed independently
    // across host_cu_seqlens_q boundaries (or 1 token per seq if host_cu_seqlens_q is empty).
    std::span<const q4::PleTable::History> ple_priors{};
    std::span<const int32_t> host_cu_seqlens_q{};
    std::span<q4::PleTable::History> next_ple_priors{};

    int num_seqs = 0;
    int total_tokens = 0;
    int total_chunks = 0;                        // sum of ceil(seq_len_i / 64) for GDN CP prefill
    int max_pages = 0;
    int max_visible_blocks = 0;
    bool is_2d_mrope = false;
    EngineSamplingOptions sampling{};

    // 混合批处理（预填充与解码合并执行）分区参数（纯预填充/纯解码时全为 0/空/-1）。
    // Invariants when is_mixed == (num_decode_seqs > 0 && num_prefill_seqs > 0):
    //   - num_decode_seqs + num_prefill_seqs == num_seqs
    //   - decode_mtp_tokens_per_seq 取值 [1, 6]（1 表示单步混合；>1 表示每路解码带草稿多步验证）
    //   - M_d = num_decode_seqs * decode_mtp_tokens_per_seq; decode tokens occupy [0, M_d)
    //     (step-major [decode_mtp_tokens_per_seq, num_decode_seqs] when > 1), prefill occupies [M_d, M)
    //   - prefill_cu_seqlens_q[0..num_prefill_seqs] is 0-based ending at (total_tokens - M_d)
    //   - prefill_seq_ids[0..M_p-1] is 0-based in [0, num_prefill_seqs) for QSA prefill indexer/attn
    //   - chunk_offsets[0..num_prefill_seqs] is 0-based over prefill sequences ONLY (total_chunks = C_p)
    //   - emit_token_indices[0..num_emit_seqs-1] lists exact token rows in [0, total_tokens) to project
    //     through target BF16 lm_head (all M_d decode rows + only is_last_prefill_chunk prefill seqs).
    int num_decode_seqs = 0;
    int num_prefill_seqs = 0;
    int decode_mtp_tokens_per_seq = 1;             // 1=单步混合；>1=每路解码带 K+1 个词元验证
    int max_prefill_seq_len = 0;
    int max_visible_blocks_decode = 0;
    int max_visible_blocks_prefill = 0;
    const int32_t* prefill_cu_seqlens_q = nullptr; // [num_prefill_seqs + 1]
    const int32_t* prefill_seq_ids = nullptr;      // [total_tokens - M_d]
    const int32_t* emit_token_indices = nullptr;   // [num_emit_seqs] (null selects all B sequences)
    int num_emit_seqs = -1;                        // -1 selects all B sequences, 0 skips lm_head
};

// 纯 CPU 校验混合批处理输入参数的合法性。
// Returns true iff all mixed-batch & selective lm_head invariants hold.
bool validate_mixed_forward_inputs(const EngineForwardInputs& in,
                                   std::string* err = nullptr);

// DFlash2 speculative verify constants & flat POD device output (supports block_size <= 8, draft_len <= 7).
// Declared unconditionally so pure-CPU memory planning & tests (-DQ4_CUDA=OFF) compile cleanly.
inline constexpr size_t kEngineDFlash2MaxBlockSize = 8u;
inline constexpr size_t kEngineDFlash2MaxDraftLen = kEngineDFlash2MaxBlockSize - 1u; // 7
inline constexpr size_t kEngineDFlash2MaxVerifyBatch = 8u;
inline constexpr size_t kEngineDFlash2TargetAuxDim = 5u * kHidden; // 10240
inline constexpr size_t kEngineDFlash2SlidingWindow = 2048u;
inline constexpr size_t kEngineDFlash2SelectorTopK = 16u;

// Configured DFlash2 GDN verify snapshot mode (default 2 = Zero-Snapshot Out-of-Place).
// Runtime override via Q4_GDN_VERIFY_MODE=zero|midpoint|stride2|all (2|3|1|0).
inline int dflash_configured_gdn_verify_mode(const char* env_override = nullptr) noexcept {
    const char* env_gdn =
        (env_override != nullptr) ? env_override : std::getenv("Q4_GDN_VERIFY_MODE");
    if (env_gdn != nullptr && env_gdn[0] != '\0') {
        if (std::strcmp(env_gdn, "zero") == 0 || std::strcmp(env_gdn, "2") == 0) return 2;
        if (std::strcmp(env_gdn, "midpoint") == 0 || std::strcmp(env_gdn, "mid") == 0 ||
            std::strcmp(env_gdn, "3") == 0) {
            return 3;
        }
        if (std::strcmp(env_gdn, "stride2") == 0 || std::strcmp(env_gdn, "1") == 0) return 1;
        if (std::strcmp(env_gdn, "all") == 0 || std::strcmp(env_gdn, "0") == 0) return 0;
    }
    return 2;
}

inline size_t dflash_gdn_ssm_snapshot_stride_for_mode(size_t df_draft_len,
                                                     int gdn_verify_mode) noexcept {
    if (gdn_verify_mode == 2) return 1u;
    if (gdn_verify_mode == 3) return 2u;
    return std::max<size_t>(1u, df_draft_len);
}

inline size_t dflash_gdn_ssm_snapshot_slots_for_mode(size_t df_max_b,
                                                     size_t df_draft_len,
                                                     int gdn_verify_mode) noexcept {
    const size_t base =
        df_max_b * dflash_gdn_ssm_snapshot_stride_for_mode(df_draft_len, gdn_verify_mode) + 1u;
    // B=1 2-branch tree (2 x blk=4, K=3) CUDA Graph capture uses dummy0 = R and
    // dummy1 = snap_base + 3 = R + 4, requiring >= 5 GDN SSM snapshot slots when B_max >= 2.
    return (df_max_b >= 2u && df_draft_len >= 3u) ? std::max<size_t>(base, 5u) : base;
}

struct DFlash2VerifyDeviceOutput {
    int32_t drafted = 0;                                       // K in [1..7]
    int32_t accepted = 0;                                      // num_correct in [0..K]
    int32_t rejected = 0;                                      // K - accepted
    int32_t needs_rollback = 0;                                // 1 if accepted < K, else 0
    int32_t emitted_token = 0;                                 // bonus / corrected token
    int32_t committed_tokens[kEngineDFlash2MaxBlockSize]{};    // [0..accepted] valid (accepted + 1 tokens)
};
static_assert(sizeof(DFlash2VerifyDeviceOutput) == 52, "DFlash2VerifyDeviceOutput ABI size mismatch");

// B=1 2-Branch DFlash2 Tree verify output (2 x blk<=4 -> M<=8, K = block_size - 1 <= 3).
struct DFlash2TreeVerifyDeviceOutput {
    int32_t winning_branch = 0;                                // 0 = Branch A, 1 = Branch B
    int32_t drafted = 0;                                       // K in [1..3]
    int32_t accepted = 0;                                      // accepted drafts along winning branch in [0..K]
    int32_t rejected = 0;                                      // K - accepted
    int32_t needs_rollback = 0;                                // 1 if accepted < K, else 0
    int32_t emitted_token = 0;                                 // bonus / corrected token
    int32_t committed_tokens[kEngineDFlash2MaxBlockSize]{};    // [0..accepted] valid (accepted + 1 tokens)
};
static_assert(sizeof(DFlash2TreeVerifyDeviceOutput) == 56, "DFlash2TreeVerifyDeviceOutput ABI size mismatch");

// Only a verified common prefix can precede a switch to branch B.
// Use A's target at the split. Subsequent rows belong to the winner.
struct DFlashGreedyTreeMatch { int32_t branch, accepted, emitted; };

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
DFlashGreedyTreeMatch match_dflash_greedy_tree(
    const int32_t* a, const int32_t* b, int k,
    const int32_t* ta, const int32_t* tb, int stride) noexcept {
    int i = 0;
    while (i < k && a[i] == b[i] && a[i] == ta[i * stride]) ++i;
    const bool take_b = i < k && b[i] != a[i] && b[i] == ta[i * stride];
    const int32_t* draft = take_b ? b : a;
    const int32_t* target = take_b ? tb : ta;
    if (take_b) ++i;
    while (i < k && draft[i] == target[i * stride]) ++i;
    return {take_b ? 1 : 0, i, target[i * stride]};
}

// Pure-CPU lossless 2-branch greedy DFlash2 tree verifier (exact parity vs standard greedy decode).
// target_tokens_a / target_tokens_b: [K + 1] target argmax tokens along each branch.
inline DFlash2TreeVerifyDeviceOutput dflash2_verify_tree_2branch_greedy_cpu(
    std::span<const int32_t> drafts_a,
    std::span<const int32_t> drafts_b,
    std::span<const int32_t> target_tokens_a,
    std::span<const int32_t> target_tokens_b) {
    const size_t K = drafts_a.size();
    if (K == 0 || K > 3u || drafts_b.size() != K ||
        target_tokens_a.size() < K + 1u || target_tokens_b.size() < K + 1u) {
        throw std::invalid_argument("dflash2_verify_tree_2branch_greedy_cpu: invalid shapes");
    }
    DFlash2TreeVerifyDeviceOutput out{};
    out.drafted = static_cast<int32_t>(K);
    const auto [win, acc, emitted] = match_dflash_greedy_tree(
        drafts_a.data(), drafts_b.data(), static_cast<int>(K),
        target_tokens_a.data(), target_tokens_b.data(), 1);
    out.winning_branch = win;
    out.accepted = acc;
    out.rejected = static_cast<int32_t>(K) - acc;
    out.needs_rollback = (acc < static_cast<int32_t>(K)) ? 1 : 0;
    out.emitted_token = emitted;
    const auto& win_d = (win == 0) ? drafts_a : drafts_b;
    for (int i = 0; i < acc; ++i) {
        out.committed_tokens[static_cast<size_t>(i)] = win_d[static_cast<size_t>(i)];
    }
    out.committed_tokens[static_cast<size_t>(acc)] = emitted;
    return out;
}

// CPU reference for the verifier's sorted LM-head rows. Reproduce both
// warp scan layouts so top-p boundary tests also exercise the 33..64 path.
inline int dflash_target_topk_row_cpu(
    std::span<const float> vals, std::span<const int32_t> ids,
    float temp, float top_p, double (&probs)[64], int32_t (&tokens)[64]) {
    if (vals.empty() || vals.size() > 64 || ids.size() != vals.size()) {
        throw std::invalid_argument("dflash_target_topk_row_cpu: invalid top-k row");
    }
    const int k = static_cast<int>(vals.size());
    const auto fallback = [&](int32_t id) {
        probs[0] = 1.0;
        tokens[0] = id;
        return 1;
    };
    if (k == 1 || !(temp > 0.0f)) {
        return fallback(!std::isnan(vals[0]) && ids[0] >= 0 && ids[0] < static_cast<int>(kVocab)
                            ? ids[0] : 0);
    }
    temp = std::fmax(temp, 0.01f);
    const float mx = vals[0];
    const float scaled_max = mx / temp;
    int keep = 0;
    const int stride = k > 32 ? 2 : 1;
    std::array<double, 32> prefix{};
    for (int i = 0; i < k; ++i) {
        tokens[i] = ids[i];
        const float v = vals[i];
        double w = 0.0;
        if (ids[i] >= 0 && ids[i] < static_cast<int>(kVocab) &&
            !std::isnan(v) && !(std::isinf(v) && v < 0)) {
            if (std::isinf(mx) && mx > 0) {
                w = v == mx ? 1.0 : 0.0;
            } else if (std::isfinite(scaled_max)) {
                w = std::exp(static_cast<double>(v / temp) - static_cast<double>(scaled_max));
            } else {
                w = std::exp((static_cast<double>(v) - static_cast<double>(mx)) *
                             (1.0 / static_cast<double>(temp)));
            }
        }
        probs[i] = w;
        prefix[i / stride] += w;
        if (w > 0.0) keep = i + 1;
    }
    for (int off = 1; off < 32; off *= 2) {
        for (int i = 31; i >= off; --i) prefix[i] += prefix[i - off];
    }
    if (!(prefix[31] > 0.0) || !std::isfinite(prefix[31])) return fallback(0);
    if (top_p < 1.0f) {
        const double cutoff = static_cast<double>(top_p) * prefix[31];
        for (int i = 0; i < keep; ++i) {
            double inc = prefix[i / stride];
            if (stride == 2 && i % 2 == 0) {
                const double pair = probs[i] + (i + 1 < k ? probs[i + 1] : 0.0);
                inc = (inc - pair) + probs[i];
            }
            if (inc >= cutoff) {
                keep = i + 1;
                break;
            }
        }
    }
    std::array<double, 32> kept{};
    for (int i = 0; i < keep; ++i) kept[i / stride] += probs[i];
    for (int off = 16; off > 0; off /= 2) {
        for (int i = 0; i < off; ++i) kept[i] += kept[i + off];
    }
    for (int i = 0; i < keep; ++i) probs[i] /= kept[0];
    return keep;
}

// Pure-CPU exact lossless 2-branch stochastic DFlash2 tree verifier:
//   - Step 0: SpecInfer 2-branch rejection sampling on shared root target distribution p_0
//     against sparse 16-candidate proposals q_A[0] and q_B[0] (exact marginal p_0).
//   - Steps 1..K-1 along winning branch w: Block Verification (arXiv:2403.10444 Alg. 2)
//     against (p_w[1..K], q_w[1..K-1]) (exact conditional joint distribution!).
// topk_vals_{a,b} / topk_ids_{a,b}: [(K + 1) * k_max] target BF16 LM-head top-k (k_max <= 64).
// cand_ids: optional [K * 16] shared candidate IDs; draft_probs_{a,b}: optional [K * 16].
inline DFlash2TreeVerifyDeviceOutput dflash2_verify_tree_2branch_stochastic_cpu(
    std::span<const float> topk_vals_a,
    std::span<const int32_t> topk_ids_a,
    std::span<const float> topk_vals_b,
    std::span<const int32_t> topk_ids_b,
    std::span<const int32_t> drafts_a,
    std::span<const int32_t> drafts_b,
    std::span<const int32_t> cand_ids,
    std::span<const float> draft_probs_a,
    std::span<const float> draft_probs_b,
    float temperature,
    int32_t top_k,
    float top_p,
    std::span<const double> u_accept_a,
    std::span<const double> u_accept_b,
    std::span<const double> u_sample,
    int k_max) {
    const size_t K = drafts_a.size();
    const size_t steps = K + 1u;
    if (K == 0 || K > 3u || drafts_b.size() != K || k_max <= 0 || k_max > 64 ||
        topk_vals_a.size() < steps * static_cast<size_t>(k_max) ||
        topk_ids_a.size() < steps * static_cast<size_t>(k_max) ||
        topk_vals_b.size() < steps * static_cast<size_t>(k_max) ||
        topk_ids_b.size() < steps * static_cast<size_t>(k_max) ||
        u_accept_a.size() < K || u_accept_b.size() < K || u_sample.size() < steps) {
        throw std::invalid_argument("dflash2_verify_tree_2branch_stochastic_cpu: invalid shapes");
    }
    const int eff_k = (temperature <= 0.0f)
                          ? 1
                          : ((top_k > 0 && top_k < k_max) ? top_k : k_max);
    const bool has_q = !cand_ids.empty() && !draft_probs_a.empty() && !draft_probs_b.empty();
    if (has_q && (cand_ids.size() < K * kEngineDFlash2SelectorTopK ||
                  draft_probs_a.size() < K * kEngineDFlash2SelectorTopK ||
                  draft_probs_b.size() < K * kEngineDFlash2SelectorTopK)) {
        throw std::invalid_argument("dflash2_verify_tree_2branch_stochastic_cpu: invalid q shapes");
    }

    double p_tbl[2][4][64]{};
    int32_t id_tbl[2][4][64]{};
    int ak_tbl[2][4]{};

    auto normalize_row = [&](int br, size_t row, std::span<const float> vals, std::span<const int32_t> ids) {
        const size_t off = row * static_cast<size_t>(k_max);
        const size_t n = static_cast<size_t>(eff_k);
        ak_tbl[br][row] = dflash_target_topk_row_cpu(
            vals.subspan(off, n), ids.subspan(off, n), temperature, top_p,
            p_tbl[br][row], id_tbl[br][row]);
    };

    for (size_t r = 0; r < steps; ++r) {
        normalize_row(0, r, topk_vals_a, topk_ids_a);
        normalize_row(1, r, topk_vals_b, topk_ids_b);
    }

    auto clamp_u01 = [](double u) noexcept -> double {
        if (std::isnan(u) || u < 0.0) return 0.0;
        if (u >= 1.0) return 0.9999999999999999;
        return u;
    };
    auto lookup_p = [&](int br, size_t row, int32_t tok) noexcept -> double {
        const int ak = ak_tbl[br][row];
        for (int i = 0; i < ak; ++i) {
            if (id_tbl[br][row][i] == tok) return static_cast<double>(p_tbl[br][row][i]);
        }
        return 0.0;
    };
    auto lookup_q = [&](int br, size_t row, int32_t tok) noexcept -> double {
        if (!has_q) {
            const auto& d = (br == 0) ? drafts_a : drafts_b;
            return (tok == d[row]) ? 1.0 : 0.0;
        }
        const int32_t* c_row = cand_ids.data() + row * kEngineDFlash2SelectorTopK;
        const float* q_row = ((br == 0) ? draft_probs_a.data() : draft_probs_b.data()) +
                             row * kEngineDFlash2SelectorTopK;
        for (size_t c = 0; c < kEngineDFlash2SelectorTopK; ++c) {
            if (c_row[c] == tok) {
                const float qv = q_row[c];
                return (std::isfinite(qv) && qv > 0.0f && qv <= 1.0f) ? static_cast<double>(qv) : 0.0;
            }
        }
        return 0.0;
    };
    auto residual_mass = [&](int br, size_t row, double scale) noexcept -> double {
        double R = 0.0;
        const int ak = ak_tbl[br][row];
        for (int i = 0; i < ak; ++i) {
            const double diff = scale * static_cast<double>(p_tbl[br][row][i]) -
                                lookup_q(br, row, id_tbl[br][row][i]);
            if (diff > 0.0) R += diff;
        }
        return R;
    };
    auto sample_pure_p = [&](int br, size_t row, double u) noexcept -> int32_t {
        const int ak = ak_tbl[br][row];
        int32_t last_nz = id_tbl[br][row][0];
        double cdf = 0.0;
        for (int i = 0; i < ak; ++i) {
            const double pi = static_cast<double>(p_tbl[br][row][i]);
            if (pi > 0.0) {
                last_nz = id_tbl[br][row][i];
                cdf += pi;
                if (cdf > u) return last_nz;
            }
        }
        return last_nz;
    };

    // Step 0: exact SpecInfer 2-branch test over root distribution p_0 = p_tbl[0][0].
    int32_t win = 0;
    int32_t acc = 0;
    int32_t emitted = id_tbl[0][0][0];
    bool step0_accepted = false;

    const int ak0 = ak_tbl[0][0];
    const double p_a0 = lookup_p(0, 0, drafts_a[0]);
    const double q_a0 = lookup_q(0, 0, drafts_a[0]);
    const double z1 = residual_mass(0, 0, 1.0);
    const double alpha_a = (p_a0 > 0.0) ? ((q_a0 <= 0.0) ? 1.0 : std::fmin(1.0, p_a0 / q_a0)) : 0.0;
    const double ua0 = clamp_u01(u_accept_a[0]);

    if (p_a0 > 0.0 && (ua0 < alpha_a || z1 <= 1.0e-12)) {
        win = 0;
        step0_accepted = true;
    } else {
        double p1_res[64]{};
        double p1_b0 = 0.0;
        if (z1 > 1.0e-12) {
            const double inv_z1 = 1.0 / z1;
            for (int i = 0; i < ak0; ++i) {
                const double w = std::fmax(static_cast<double>(p_tbl[0][0][i]) -
                                           lookup_q(0, 0, id_tbl[0][0][i]), 0.0) * inv_z1;
                p1_res[i] = w;
                if (id_tbl[0][0][i] == drafts_b[0]) p1_b0 = w;
            }
        } else {
            for (int i = 0; i < ak0; ++i) {
                p1_res[i] = static_cast<double>(p_tbl[0][0][i]);
                if (id_tbl[0][0][i] == drafts_b[0]) p1_b0 = p1_res[i];
            }
        }
        const double q_b0 = lookup_q(1, 0, drafts_b[0]);
        double z2 = 0.0;
        for (int i = 0; i < ak0; ++i) {
            const double diff = p1_res[i] - lookup_q(1, 0, id_tbl[0][0][i]);
            if (diff > 0.0) z2 += diff;
        }
        const double alpha_b =
            (p1_b0 > 0.0) ? ((q_b0 <= 0.0) ? 1.0 : std::fmin(1.0, p1_b0 / q_b0)) : 0.0;
        const double ub0 = clamp_u01(u_accept_b[0]);

        if (p1_b0 > 0.0 && (ub0 < alpha_b || z2 <= 1.0e-12)) {
            win = 1;
            step0_accepted = true;
        } else {
            // Both branches rejected -> draw from norm(max(0, p'_0 - q_B[0])).
            const double u0 = clamp_u01(u_sample[0]);
            if (z2 > 1.0e-12) {
                const double thresh = u0 * z2;
                int32_t last_nz = id_tbl[0][0][0];
                double cdf = 0.0;
                bool picked = false;
                for (int i = 0; i < ak0; ++i) {
                    const double wi = std::fmax(p1_res[i] - lookup_q(1, 0, id_tbl[0][0][i]), 0.0);
                    if (wi > 0.0) {
                        last_nz = id_tbl[0][0][i];
                        cdf += wi;
                        if (cdf > thresh) {
                            emitted = last_nz;
                            picked = true;
                            break;
                        }
                    }
                }
                if (!picked) emitted = last_nz;
            } else {
                int32_t last_nz = id_tbl[0][0][0];
                double cdf = 0.0;
                bool picked = false;
                for (int i = 0; i < ak0; ++i) {
                    if (p1_res[i] > 0.0) {
                        last_nz = id_tbl[0][0][i];
                        cdf += p1_res[i];
                        if (cdf > u0) {
                            emitted = last_nz;
                            picked = true;
                            break;
                        }
                    }
                }
                if (!picked) emitted = last_nz;
            }
            win = 0;
            acc = 0;
        }
    }

    // Steps 1..K-1 along winning branch via exact Block Verification (arXiv:2403.10444 Alg. 2).
    if (step0_accepted) {
        const auto& win_d = (win == 0) ? drafts_a : drafts_b;
        const auto& win_ua = (win == 0) ? u_accept_a : u_accept_b;
        const size_t suf_k = K - 1u;
        double r_suf[4]{};
        r_suf[0] = 1.0;
        for (size_t s = 1; s <= suf_k; ++s) {
            const double ps = lookup_p(win, s, win_d[s]);
            const double qs = lookup_q(win, s, win_d[s]);
            r_suf[s] = (qs > 0.0) ? std::fmin(r_suf[s - 1u] * (ps / qs), 1.0) : 0.0;
        }
        size_t k_suf = 0;
        double residual_scale = 1.0;
        double cached_R = -1.0;
        for (size_t s = suf_k; s >= 1u; --s) {
            const double rs = r_suf[s];
            const double coin = clamp_u01(win_ua[s]);
            if (rs <= 0.0 || coin >= rs) continue;
            if (s == suf_k) {
                k_suf = suf_k;
                residual_scale = rs;
                break;
            }
            if (rs >= 1.0) {
                k_suf = s;
                residual_scale = 1.0;
                cached_R = -1.0;
                break;
            }
            const double R = residual_mass(win, 1u + s, rs);
            const double accept_prob = (R > 0.0) ? (R / (R + 1.0 - rs)) : 0.0;
            if (coin < accept_prob) {
                k_suf = s;
                residual_scale = rs;
                cached_R = R;
                break;
            }
        }
        acc = static_cast<int32_t>(1u + k_suf);
        const size_t row = static_cast<size_t>(acc);
        const double u_fin = clamp_u01(u_sample[row]);
        if (row == K || temperature <= 0.0f || eff_k <= 1) {
            emitted = sample_pure_p(win, row, u_fin);
        } else {
            const double Z = (cached_R >= 0.0) ? cached_R : residual_mass(win, row, residual_scale);
            if (Z > 0.0) {
                const double thresh = u_fin * Z;
                const int ak = ak_tbl[win][row];
                int32_t last_nz = id_tbl[win][row][0];
                double cdf = 0.0;
                bool picked = false;
                for (int i = 0; i < ak; ++i) {
                    const double wi = std::fmax(
                        residual_scale * static_cast<double>(p_tbl[win][row][i]) -
                        lookup_q(win, row, id_tbl[win][row][i]), 0.0);
                    if (wi > 0.0) {
                        last_nz = id_tbl[win][row][i];
                        cdf += wi;
                        if (cdf > thresh) {
                            emitted = last_nz;
                            picked = true;
                            break;
                        }
                    }
                }
                if (!picked) emitted = last_nz;
            } else {
                emitted = sample_pure_p(win, row, u_fin);
            }
        }
    }

    DFlash2TreeVerifyDeviceOutput out{};
    out.winning_branch = win;
    out.drafted = static_cast<int32_t>(K);
    out.accepted = acc;
    out.rejected = static_cast<int32_t>(K) - acc;
    out.needs_rollback = (acc < static_cast<int32_t>(K)) ? 1 : 0;
    out.emitted_token = emitted;
    const auto& win_d = (win == 0) ? drafts_a : drafts_b;
    for (int i = 0; i < acc; ++i) {
        out.committed_tokens[static_cast<size_t>(i)] = win_d[static_cast<size_t>(i)];
    }
    out.committed_tokens[static_cast<size_t>(acc)] = emitted;
    return out;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

struct EngineForwardOutputs {
    int32_t* out_token_ids = nullptr; // [num_seqs] (or [total_tokens] when all_token_outputs)
    q4::BF16* out_logits = nullptr;   // optional [num_seqs, kVocab] (unused on M=1 greedy fast path)
    float* out_topk_vals = nullptr;   // optional [lm_rows, topk_k] fused LM-head Top-K vals (M<=32, K<=64)
    int32_t* out_topk_ids = nullptr;  // optional [lm_rows, topk_k] fused LM-head Top-K ids
    int topk_k = 0;                   // >0 when out_topk_vals/out_topk_ids are requested (1..64)
    q4::BF16* out_multi_hidden = nullptr; // optional [total_tokens, kHcDim] Layer-39 pre-final-mixer
    q4::BF16* out_dflash_aux = nullptr;   // optional [num_aux_rows, 10240] BF16 (layers 20,24,28,32,36 block_in)
    int dflash_aux_row_offset = 0;        // starting token row in [0, total_tokens) to capture for DFlash2
    int dflash_aux_max_rows = 0;          // 0 => all rows [row_offset, total_tokens); >0 => clamp to max_rows (e.g. mixed-batch B_d decode rows)
    bool all_token_outputs = false;   // when true, compute LM head + argmax/sample for all M tokens
    q4::BF16* out_prompt_hidden = nullptr;  // optional single prefill final row [kHidden]
    // Host list indexed by emitted row. Mixed standard decode rows must be null.
    // Each non-null device pointer owns kHidden BF16s.
    std::span<q4::BF16* const> packed_prompt_rows{};
};

// Device-side state copy op and persistent pool pointer table (< 1 KiB total) for
// 单次启动的 256 位宽状态拷贝与 GPU 端投机校验回滚。
struct DeviceStateCopyOp {
    int32_t src_slot = -1;
    int32_t dst_slot = -1;
};

struct StateCopyPoolTable {
    float* const* gdn_ssm_ptrs = nullptr;          // [kGdnLayers] = [30]
    q4::BF16* const* gdn_conv_ptrs = nullptr;      // [kGdnLayers] = [30]
    q4::BF16* ple_conv_state = nullptr;            // 1 pool
    q4::BF16* const* qsa_raw_k_ptrs = nullptr;     // [kQsaLayers] = [10]
    int64_t* const* qsa_raw_pos_ptrs = nullptr;    // [kQsaLayers] = [10]
    q4::BF16* mtp_raw_k = nullptr;                 // optional (null if MTP disabled or verify rollback)
    int64_t* mtp_raw_pos = nullptr;                // optional
    const int32_t* gdn_ssm_slot_map = nullptr;     // optional logical->physical SSM slot map
};

struct StateCopyLayout {
    // 各状态池每个槽位对应的精确 32 字节向量数量。
    // Defaults match Qwen4-35B-A3B-FP8 exact resident state slot geometry:
    //   GDN SSM:     32 * 128 * 128 * 4 B = 2,097,152 B = 65,536 vec32
    //   GDN Conv:    8192 * 3 * 2 B       =    49,152 B =  1,536 vec32
    //   PLE Conv:    9 * 8192 * 2 B       =   147,456 B =  4,608 vec32
    //   QSA 原始 K:   4 * 128 * 2 B        =     1,024 B =     32 vec32
    //   QSA 原始 Pos: 4 * 3 * 8 B          =        96 B =      3 vec32
    int32_t ssm_vecs32 = 65536;
    int32_t conv_vecs32 = 1536;
    int32_t ple_vecs32 = 4608;
    int32_t raw_k_vecs32 = 32;
    int32_t raw_pos_vecs32 = 3;
};

void launch_fused_state_copy(
    const StateCopyPoolTable& ptrs,
    const StateCopyLayout& layout,
    const DeviceStateCopyOp* ops_dev,
    int32_t num_ops,
    int32_t inline_src_slot,
    int32_t inline_dst_slot,
    int32_t max_resident_states,
    cudaStream_t stream,
    bool skip_gdn_ssm = false);

void launch_fused_mtp_verify_rollback(
    const StateCopyPoolTable& ptrs,
    const StateCopyLayout& layout,
    const MtpVerifyDeviceOutput* verify_results,
    const int32_t* state_indices,
    const int32_t* active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    cudaStream_t stream,
    bool skip_gdn_ssm = false);

// O(1) zero-copy GDN SSM rollback via logical->physical slot map swap (CUDA-Graph safe).
// For each active lane b with 0 <= verify_results[b].accepted < draft_len, swaps
// gdn_ssm_slot_map[state_indices[b]] <-> gdn_ssm_slot_map[snap_base + b * snap_stride + accepted].
void launch_mtp_verify_swap_gdn_ssm_slots(
    int32_t* gdn_ssm_slot_map,
    const MtpVerifyDeviceOutput* verify_results,
    const int32_t* state_indices,
    const int32_t* active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    int32_t slot_map_size,
    cudaStream_t stream);

void launch_fused_dflash2_verify_rollback(
    const StateCopyPoolTable& ptrs,
    const StateCopyLayout& layout,
    const DFlash2VerifyDeviceOutput* verify_results,
    const int32_t* state_indices,
    const int32_t* active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    cudaStream_t stream,
    bool skip_gdn_ssm = false);

void launch_dflash2_verify_swap_gdn_ssm_slots(
    int32_t* gdn_ssm_slot_map,
    const DFlash2VerifyDeviceOutput* verify_results,
    const int32_t* state_indices,
    const int32_t* active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    int32_t slot_map_size,
    cudaStream_t stream,
    bool stride2_only = false);

// O(1) slot-map swap for out-of-place zero-snapshot / 1-midpoint GDN verify:
// - If accepted == draft_len (full accept): swaps map[L_act] <-> map[snap_base + b*snap_stride + 0].
// - Else if midpoint_step >= 0 && accepted == midpoint_step: swaps map[L_act] <-> map[snap_base + b*snap_stride + 1].
// - Else: leaves map[L_act] (holding H_{-1}) and map[snap+1] (holding H_mid) untouched for k-step recompute.
void launch_dflash2_verify_swap_gdn_ssm_slots_oop(
    int32_t* gdn_ssm_slot_map,
    const DFlash2VerifyDeviceOutput* verify_results,
    const int32_t* state_indices,
    const int32_t* active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    int32_t midpoint_step,
    int32_t slot_map_size,
    cudaStream_t stream);

// Resolves logical resident state_indices[0..batch_size-1] through gdn_ssm_slot_map
// into physical SSM slot indices (1-warp, CUDA-Graph safe).
void launch_resolve_gdn_ssm_indices(
    const int32_t* logical_state_indices,
    const int32_t* gdn_ssm_slot_map,
    int32_t* out_physical_indices,
    int32_t batch_size,
    int32_t slot_map_size,
    cudaStream_t stream);

// Unified SM120 C++20/CUDA inference engine for Qwen4-35B-A3B-FP8.
// Owns EngineWeights, scratch memory pool, SessionPool, Scheduler, MtpController,
// dual non-blocking CUDA streams + FP32-accumulating cuBLAS handles, events,
// persistent paged KV & resident state pools, M-RoPE table, and CUDA Graph
// capture/replay state for decode buckets B in {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}.
class Q4Engine {
public:
    explicit Q4Engine(const EngineConfig& cfg);
    ~Q4Engine();

    Q4Engine(const Q4Engine&) = delete;
    Q4Engine& operator=(const Q4Engine&) = delete;

    // 执行 SessionPool::prepare_write 返回的写时复制页/状态拷贝任务（在主流上异步执行设备到设备拷贝）。
    void execute_write_plan(const WritePlan& plan);
    void execute_page_copies(std::span<const PageCopyOp> ops);
    void execute_state_copies(std::span<const StateCopyOp> ops);

    // Tiered KV/State cache transfer helpers (pure cudaMemcpyAsync on dedicated
    // non-blocking transfer_stream_, zero custom CUDA kernels, strict precision).
    size_t serialized_kv_page_bytes(size_t valid_tokens) const noexcept;
    size_t serialized_state_slot_bytes() const noexcept;
    bool export_kv_page_to_host(PageId page, size_t valid_tokens,
                                void* host_dst, size_t dst_bytes);
    bool import_kv_page_from_host(PageId page, size_t valid_tokens,
                                  const void* host_src, size_t src_bytes);
    bool export_state_slot_to_host(StateSlotId logical_slot,
                                   void* host_dst, size_t dst_bytes);
    bool import_state_slot_from_host(StateSlotId logical_slot,
                                     const void* host_src, size_t src_bytes);

    // Stage Layer-1 PLE raw FP8 rows into device staging buffer on the primary stream.
    size_t stage_ple_async(std::span<const int64_t> tokens,
                           q4::PleTable::History prior,
                           q4::PleTable::History& next_prior);
    // Batched variant hashing each sequence independently across host_cu_seqlens_q
    // (or 1 token per sequence when host_cu_seqlens_q is empty).
    size_t stage_ple_async(std::span<const int64_t> tokens,
                           std::span<const int32_t> host_cu_seqlens_q,
                           std::span<const q4::PleTable::History> priors,
                           std::span<q4::PleTable::History> next_priors);
    // Step-major [steps, num_seqs] variant used by batched MTP speculative verify.
    size_t stage_ple_step_major_async(std::span<const int64_t> tokens_step_major,
                                      size_t num_seqs,
                                      size_t steps,
                                      std::span<const q4::PleTable::History> priors,
                                      std::span<q4::PleTable::History> next_priors);

    // Full 40-layer forward passes (zero cudaMalloc, zero host sync on decode path).
    void forward_prefill(const EngineForwardInputs& in, EngineForwardOutputs& out);
    void sample_prompt_hidden(const q4::BF16* hidden, const EngineForwardInputs& in,
                              int32_t* out_token_id);
    void forward_prefill_and_sample(const EngineForwardInputs& in,
                                    int32_t* out_token_ids,
                                    const float* host_temperatures,
                                    const int32_t* host_top_ks,
                                    const float* host_top_ps,
                                    const double* host_uniform_us,
                                    q4::BF16* out_multi_hidden = nullptr,
                                    q4::BF16* out_dflash_aux = nullptr,
                                    std::span<q4::BF16* const> packed_prompt_rows = {});
    void forward_mixed(const EngineForwardInputs& in, EngineForwardOutputs& out);
    void forward_mixed_and_sample(const EngineForwardInputs& in,
                                  int32_t* out_token_ids,
                                  const float* host_temperatures,
                                  const int32_t* host_top_ks,
                                  const float* host_top_ps,
                                  const double* host_uniform_us,
                                  q4::BF16* out_multi_hidden = nullptr,
                                  q4::BF16* out_dflash_aux = nullptr,
                                  int dflash_aux_max_rows = 0,
                                  std::span<q4::BF16* const> packed_prompt_rows = {});
    void forward_decode(const EngineForwardInputs& in, EngineForwardOutputs& out);

    // 由调度器驱动的连续批处理单步（分发预填充、CUDA Graph 解码或动态解码；支持精确尾部复用与写时复制计划）。
    StepTrace step(ScheduleOutput& sched,
                   const EngineForwardInputs& in,
                   EngineForwardOutputs& out,
                   std::span<const WritePlan> write_plans = {});

    // CUDA Graph capture / replay for fixed decode batch buckets B in {1,2,3,4,6,8,12,16,24,32}.
    // Non-greedy captures require device-side RNG/params if sampling varies per step.
    // The short tier captures with max_visible_blocks=512 (ctx<=2048), hitting QSA implicit
    // identity selected_blocks==nullptr and skipping 20 qsa_index_score+qsa_topk512 launches/step.
    void capture_decode_graph(size_t bucket_size, bool greedy = true, DecodeVisibility visibility = {});
    void capture_decode_graph(size_t bucket_size,
                              const EngineSamplingOptions& sampling,
                              DecodeVisibility visibility = {});
    void launch_decode_graph(size_t bucket_size, DecodeVisibility visibility = {});
    bool has_captured_graph(size_t bucket_size, DecodeVisibility visibility = {}) const noexcept;
    void capture_decode_logits_graph(size_t bucket_size, DecodeVisibility visibility = {});
    bool has_captured_logits_graph(size_t bucket_size, DecodeVisibility visibility = {}) const noexcept;
    void launch_decode_logits_graph_and_sample(size_t bucket_size,
                                               int active_batch_size,
                                               const float* host_temperatures,
                                               const int32_t* host_top_ks,
                                               const float* host_top_ps,
                                               const double* host_uniform_us,
                                               DecodeVisibility visibility = {});
    // Single-request logits replay followed by the full history-aware sampler.
    void launch_decode_penalty_graph(const EngineForwardInputs& in, int32_t* out_token_id,
                                     DecodeVisibility visibility);
    void capture_decode_topk_graph(size_t bucket_size,
                                   int capture_top_k = 64,
                                   DecodeVisibility visibility = {});
    bool has_captured_topk_graph(size_t bucket_size, DecodeVisibility visibility = {}) const noexcept;
    int captured_decode_topk_k(size_t bucket_size, DecodeVisibility visibility = {}) const noexcept;
    void launch_decode_topk_graph_and_sample(size_t bucket_size,
                                             int active_batch_size,
                                             const float* host_temperatures,
                                             const int32_t* host_top_ks,
                                             const float* host_top_ps,
                                             const double* host_uniform_us,
                                             DecodeVisibility visibility = {});
    void destroy_cuda_graphs() noexcept;

    // Stage-level CUDA-Event micro-profiler (zero overhead when disabled).
    bool stage_profile_enabled() const noexcept { return enable_stage_profile_; }
    void set_stage_profile_enabled(bool enabled);
    void reset_stage_profile();
    void record_host_sync_us(double us);
    StageProfileReport stage_profile_report() const;
    // Executes an already-staged decode graph bucket eagerly with full per-stage CUDA Events.
    void run_decode_bucket_eager_profiled(size_t bucket_size,
                                          bool greedy,
                                          int active_batch_size = 0,
                                          const float* host_temperatures = nullptr,
                                          const int32_t* host_top_ks = nullptr,
                                          const float* host_top_ps = nullptr,
                                          const double* host_uniform_us = nullptr);

    void synchronize() const;

    // Read-only accessors.
    const EngineConfig& config() const noexcept { return cfg_; }
    const EngineMemoryPlan& memory_plan() const noexcept { return mem_plan_; }
    const EngineWeights& weights() const noexcept { return weights_; }
    EngineWeights& weights() noexcept { return weights_; }
    const Arena& arena() const noexcept { return arena_; }
    Arena& arena() noexcept { return arena_; }
    const SessionPool& sessions() const noexcept { return sessions_; }
    SessionPool& sessions() noexcept { return sessions_; }
    const Scheduler& scheduler() const noexcept { return scheduler_; }
    Scheduler& scheduler() noexcept { return scheduler_; }
    const MtpController& mtp() const noexcept { return mtp_; }
    MtpController& mtp() noexcept { return mtp_; }

    cudaStream_t primary_stream() const noexcept { return primary_stream_; }
    cudaStream_t aux_stream() const noexcept { return aux_stream_; }
    cudaStream_t transfer_stream() const noexcept { return transfer_stream_.get(); }
    cublasHandle_t aux_blas() const noexcept { return aux_blas_.handle; }

    // Pre-allocated persistent KV & state pool pointers (for testing / graph staging).
    q4::BF16* ple_conv_state() const noexcept { return ple_conv_states_; }
    q4::BF16* rope_table() const noexcept { return rope_table_; }
    const int32_t* gdn_ssm_slot_map() const noexcept { return gdn_ssm_slot_map_dev_; }

    // Fixed device I/O buffers for a captured CUDA Graph decode bucket.
    struct GraphBucketBuffers {
        size_t bucket_size = 0;
        int64_t* token_ids = nullptr;          // [B]
        int64_t* positions = nullptr;          // [B]
        int32_t* positions_i32 = nullptr;      // [B]
        int32_t* seq_ids = nullptr;            // [B]
        int32_t* state_indices = nullptr;      // [B]
        int32_t* cu_seqlens_q = nullptr;       // [B + 1]
        int32_t* seq_lens = nullptr;           // [B]
        int32_t* visible_blocks = nullptr;     // [B]
        int32_t* block_table = nullptr;        // [B, kMaxPagesPerSequence]
        uint8_t* has_initial_states = nullptr; // [B]
        int32_t* out_token_ids = nullptr;      // [B]
        q4::BF16* out_logits = nullptr;        // [B, kVocab], null for B=1 and compact decode
        struct GraphSet {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t graph_exec = nullptr;
            bool captured_greedy = true;
            cudaGraph_t logits_graph = nullptr;
            cudaGraphExec_t logits_graph_exec = nullptr;
            q4::BF16* logits_graph_out = nullptr;
            cudaGraph_t topk_graph = nullptr;
            cudaGraphExec_t topk_graph_exec = nullptr;
            float* topk_graph_vals = nullptr;
            int32_t* topk_graph_ids = nullptr;
            int topk_graph_k = 0;
        };
        std::array<GraphSet, DecodeVisibility::kTiers> graphs{};
    };
    static constexpr size_t kDecodeGraphMetaMaxBatch = 64u;
    struct alignas(16) DecodeGraphLaneMeta {
        int64_t token_id = 0;
        int64_t position = 0;
        int64_t ple_prior_0 = 0;
        int64_t ple_prior_1 = 0;
        int32_t position_i32 = 0;
        int32_t state_index = 0;
        int32_t seq_len = 1;
        int32_t visible_blocks = 0;
        uint8_t has_initial_state = 1u;
        uint8_t pad[15]{};
    };
    const GraphBucketBuffers* bucket_buffers(size_t bucket_size) const noexcept;
    bool can_stage_decode_graph_meta_fast(size_t bucket_size) const noexcept;
    void stage_decode_graph_meta_and_ple_async(size_t bucket_size,
                                               std::span<const DecodeGraphLaneMeta> lanes);

    struct MtpSyncInputs {
        const int64_t* draft_token_ids = nullptr;
        const int64_t* positions = nullptr;
        const int32_t* positions_i32 = nullptr;
        const int32_t* seq_ids = nullptr;
        const int32_t* state_indices = nullptr;
        const int32_t* cu_seqlens_q = nullptr;
        const int32_t* seq_lens = nullptr;
        const int32_t* visible_blocks = nullptr;
        const int32_t* block_table = nullptr;
        const q4::BF16* multi_hidden_in = nullptr;
        int num_seqs = 0;
        int total_tokens = 0;
        int max_pages = 0;
        int max_visible_blocks = 0;
        int draft_steps = 0;
        bool is_2d_mrope = false;
        StateSlotId pad_state_slot = kInvalidStateSlot;
        PageId pad_page_id = kInvalidPage;
    };
    struct MtpDraftBatchOutputs {
        int32_t* draft_tokens = nullptr; // [num_seqs, draft_steps] device
    };
    struct MtpVerifyStepInputs {
        EngineForwardInputs forward{};
        int draft_len = 0;
        const int32_t* draft_tokens = nullptr;
        const int64_t* host_verify_tokens = nullptr;
        // Optional stochastic rejection sampling params (required when !forward.sampling.greedy).
        const float* host_temperatures = nullptr; // [1]
        const int32_t* host_top_ks = nullptr;     // [1]
        const float* host_top_ps = nullptr;       // [1]
        const double* host_u_accept = nullptr;    // [draft_len]
        const double* host_u_sample = nullptr;    // [draft_len + 1]
    };
    struct MtpVerifyStepResult {
        int32_t drafted = 0;
        int32_t accepted = 0;
        int32_t rejected = 0;
        int32_t emitted_token = 0;
        std::array<int32_t, kMtpMaxDraftSteps + 1> committed_tokens{};
        q4::BF16* accepted_multi_hidden = nullptr;
    };
    struct MtpVerifyBatchStepInputs {
        EngineForwardInputs forward{}; // num_seqs = B_cap, total_tokens = B_cap * (K + 1), step-major
        int draft_len = 0;             // uniform K in [1, kMtpMaxDraftSteps]
        const int32_t* draft_tokens = nullptr;       // [B_cap, K] seq-major device
        const int64_t* host_verify_tokens = nullptr; // [B_cap * (K + 1)] step-major host
        int active_batch_size = 0;     // 0 => equals forward.num_seqs; >0 skips padded tail lanes
        const int32_t* host_state_indices = nullptr; // optional [>=active_batch_size] avoids D2H copy
        // Optional per-lane stochastic rejection sampling params (required when !forward.sampling.greedy).
        const float* host_temperatures = nullptr; // [active_batch_size]
        const int32_t* host_top_ks = nullptr;     // [active_batch_size]
        const float* host_top_ps = nullptr;       // [active_batch_size]
        const double* host_u_accept = nullptr;    // [active_batch_size * draft_len]
        const double* host_u_sample = nullptr;    // [active_batch_size * (draft_len + 1)]
    };
    struct MtpVerifyBatchStepResult {
        int batch_size = 0;
        std::array<MtpVerifyStepResult, kMtpMaxBatchSize> lanes{};
        q4::BF16* accepted_multi_hidden = nullptr; // step-major [K + 1, B_cap, kHcDim]
    };
    struct MtpVerifyGraphBuffers {
        size_t bucket_size = 0;
        int64_t* token_ids = nullptr;          // [B * (K + 1)]
        int64_t* positions = nullptr;          // [B * (K + 1)]
        int32_t* positions_i32 = nullptr;      // [B * (K + 1)]
        int32_t* seq_ids = nullptr;            // [B * (K + 1)]
        int32_t* state_indices = nullptr;      // [B]
        int32_t* cu_seqlens_q = nullptr;       // [B + 1]
        int32_t* seq_lens = nullptr;           // [B]
        int32_t* visible_blocks = nullptr;     // [B * (K + 1)]
        int32_t* block_table = nullptr;        // [B * kMaxPagesPerSequence]
        uint8_t* has_initial_states = nullptr; // [B]
        int32_t* draft_tokens = nullptr;       // [B * K]
    };
    struct alignas(16) MtpB1VerifyMetaSlab {
        int64_t pending_tok = 0;
        int64_t ple_prior[2]{};
        int64_t positions[kMtpMaxDraftSteps + 1u]{};
        int32_t positions_i32[kMtpMaxDraftSteps + 1u]{};
        int32_t visible_blocks[kMtpMaxDraftSteps + 1u]{};
        int32_t inline_draft_tokens[kMtpMaxDraftSteps]{};
        int32_t state_index = 0;
        int32_t seq_len = 0;
        int32_t total_tokens = 0;
        int32_t draft_len = 0;
        uint8_t has_initial_state = 1u;
        uint8_t use_inline_drafts = 0u;
    };
    struct alignas(16) MtpB1DraftMetaSlab {
        int64_t draft_token_ids[kMtpMaxDraftSteps + 1u]{};
        int64_t positions[kMtpMaxDraftSteps + 1u]{};
        int32_t positions_i32[kMtpMaxDraftSteps + 1u]{};
        int32_t visible_blocks[kMtpMaxDraftSteps + 1u]{};
        int32_t state_index = 0;
        int32_t cu_seqlens_q[2]{};
        int32_t seq_len = 0;
        int32_t total_tokens = 0;
    };
    struct alignas(16) GpuPleHashConstants {
        uint64_t multipliers[3]{};
        uint64_t d[kPleHeads]{};
        uint64_t m_lo[kPleHeads]{};
        uint64_t neg_bias[kPleHeads]{};
        int64_t offsets[kPleHeads]{};
        int32_t shift[kPleHeads]{};
    };
    struct MtpB1DraftInputs {
        std::span<const int64_t> shifted_tokens{};
        size_t start_pos = 0;
        StateSlotId state_slot = kInvalidStateSlot;
        std::span<const PageId> pages{};
        bool block_table_dirty = true;
        int draft_steps = 0;
    };
    struct MtpB1PipelinedVerifyInputs {
        int64_t pending_tok = 0;
        q4::PleTable::History ple_prior = q4::PleTable::initial;
        size_t start_pos = 0;
        StateSlotId state_slot = kInvalidStateSlot;
        std::span<const PageId> pages{};
        bool block_table_dirty = true;
        int draft_len = 0;
        bool is_stochastic = false;
        const int32_t* src_draft_tokens_dev = nullptr; // null => mtp_draft_full_buf_.draft_out
        const int32_t* host_inline_draft_tokens = nullptr; // optional [draft_len] inline in staging buffer (N-gram)
        const float* host_temperatures = nullptr;      // [1] when is_stochastic
        const int32_t* host_top_ks = nullptr;          // [1] when is_stochastic
        const float* host_top_ps = nullptr;            // [1] when is_stochastic
        const double* host_u_accept = nullptr;         // [draft_len] when is_stochastic
        const double* host_u_sample = nullptr;         // [draft_len + 1] when is_stochastic
    };
    bool mtp_enabled() const noexcept {
        return cfg_.speculation_enabled && cfg_.mtp_depth > 0 && mtp_weights_ != nullptr;
    }
    bool dflash_enabled() const noexcept { return cfg_.speculation_enabled && cfg_.dflash_enabled(); }
    size_t dflash_block_size() const noexcept {
        if (!cfg_.dflash_enabled()) return 0u;
        return std::clamp<size_t>(cfg_.dflash_block_size, 2u, kEngineDFlash2MaxBlockSize);
    }
    size_t dflash_draft_len() const noexcept {
        return dflash_block_size() > 1u ? (dflash_block_size() - 1u) : 0u;
    }
    size_t dflash_max_batch_size() const noexcept {
        return cfg_.dflash_enabled()
                   ? std::min<size_t>(std::max<size_t>(1u, cfg_.max_batch_size),
                                      kEngineDFlash2MaxVerifyBatch)
                   : 0u;
    }
    size_t mtp_snapshot_stride() const noexcept { return mtp_clamped_depth(cfg_.mtp_depth); }
    size_t spec_snapshot_stride() const noexcept {
        if (cfg_.dflash_enabled()) return dflash_draft_len();
        return mtp_snapshot_stride();
    }
    size_t mtp_b1_max_verify_depth() const noexcept {
        return cfg_.mtp_depth > 0 ? kMtpMaxDraftSteps : 0u;
    }
    size_t mtp_allocated_snapshot_slot_count() const noexcept {
        if (cfg_.mtp_depth == 0) return 0u;
        const size_t base = mtp_verify_snapshot_slot_count(cfg_.max_batch_size, cfg_.mtp_depth);
        return std::max<size_t>(base, kMtpMaxDraftSteps + 1u);
    }
    size_t dflash_allocated_snapshot_slot_count() const noexcept {
        if (!cfg_.dflash_enabled()) return 0u;
        return dflash_max_batch_size() * dflash_draft_len() + 1u;
    }
    size_t dflash_gdn_ssm_allocated_snapshot_slot_count() const noexcept {
        if (!cfg_.dflash_enabled()) return 0u;
        return dflash_gdn_ssm_snapshot_slots_for_mode(
            dflash_max_batch_size(), dflash_draft_len(), dflash_configured_gdn_mode_);
    }
    size_t spec_allocated_snapshot_slot_count() const noexcept {
        if (cfg_.dflash_enabled()) return dflash_allocated_snapshot_slot_count();
        return mtp_allocated_snapshot_slot_count();
    }
    size_t dflash_snap_base() const noexcept {
        // Slot cfg_.max_resident_states is reserved as the shared dummy slot for BOTH
        // the compact GDN SSM pool and the full-stride conv/PLE/raw-tail pools;
        // DFlash2 verify snapshot slots start at cfg_.max_resident_states + 1u.
        return cfg_.max_resident_states + 1u;
    }
    size_t mtp_b1_dummy_slot() const noexcept {
        if (cfg_.dflash_enabled()) return cfg_.max_resident_states;
        return cfg_.max_resident_states + spec_allocated_snapshot_slot_count() - 1u;
    }
    size_t mtp_max_batch_size() const noexcept {
        return mtp_max_verify_batch(cfg_.max_batch_size);
    }
    const MtpVerifyGraphBuffers* verify_batch_graph_buffers(size_t bucket_size) const noexcept;
    bool has_captured_mtp_verify_graph(size_t bucket_size) const noexcept;
    bool has_captured_mtp_verify_logits_graph(size_t bucket_size) const noexcept;
    bool has_captured_mtp_verify_topk_graph(size_t bucket_size) const noexcept;
    bool has_captured_mtp_verify_graph_b1(int draft_len) const noexcept;
    bool has_captured_mtp_verify_logits_graph_b1(int draft_len) const noexcept;
    bool has_captured_mtp_verify_topk_graph_b1(int draft_len) const noexcept;
    bool has_captured_mtp_draft_full_graph(int total_tokens) const noexcept;
    bool has_captured_mtp_draft_full_graph(int total_tokens, int draft_steps) const noexcept;
    bool can_pipeline_b1_mtp_verify(int draft_len, bool is_stochastic, int top_k) const noexcept;
    void precapture_b1_mtp_graphs_if_needed(bool is_stochastic, int top_k);
    q4::BF16* mtp_last_multi_hidden_buf() const noexcept { return mtp_last_multi_hidden_buf_; }
    q4::BF16* mtp_gather_multi_hidden(const int32_t* src_row_indices_dev, int num_rows);
    void mtp_sync_and_draft(const MtpSyncInputs& in, MtpDraftBatchOutputs& out);
    void mtp_sync_and_draft_b1_fast(const MtpB1DraftInputs& in,
                                    int32_t* pinned_draft_out_host,
                                    cudaEvent_t done_event);
    // 2-Branch Tree MTP (B=1 Top-2 branching at step 0 -> B=2 steps 1..K-1 -> B=2 target verify).
    struct MtpTreeDraftInputs {
        const int64_t* shifted_token_ids = nullptr; // [total_tokens] device
        const int64_t* positions = nullptr;         // [total_tokens] device
        const int32_t* positions_i32 = nullptr;     // [total_tokens] device
        const int32_t* seq_ids = nullptr;           // [total_tokens] device (nullable if T==1)
        const int32_t* cu_seqlens_q = nullptr;      // [2] = {0, T} (nullable if T==1)
        const int32_t* seq_lens = nullptr;          // [1] device (seq_len after Step 0)
        const int32_t* visible_blocks = nullptr;    // [total_tokens] device
        const int32_t* block_table_a = nullptr;     // [max_pages] device (Branch A / main pages)
        const int32_t* block_table_b = nullptr;     // [max_pages] device (Branch B / scratch pages; required if K>=2)
        const q4::BF16* multi_hidden_in = nullptr;  // [total_tokens, kHcDim] device (null => mtp_last_multi_hidden_buf_)
        StateSlotId slot_main = kInvalidStateSlot;
        StateSlotId slot_scratch = kInvalidStateSlot; // required if draft_steps >= 2
        int total_tokens = 0;                       // T >= 1
        int max_pages = 0;
        int max_visible_blocks = 0;
        int draft_steps = 0;                        // K in [0, configured_k]
        bool is_2d_mrope = false;
    };
    struct MtpTreeDraftOutputs {
        int32_t* draft_tokens_a = nullptr;          // [K] device (Branch A: a_0..a_{K-1})
        int32_t* draft_tokens_b = nullptr;          // [K] device (Branch B: b_0..b_{K-1})
        float* out_step0_top2_logits = nullptr;     // optional [2] device (logit_a0, logit_b0)
    };
    struct MtpTreeVerifyStepInputs {
        EngineForwardInputs forward{};              // B=2, M=2*(K+1), step-major [K+1, 2]: lane 0=A, lane 1=B
        int draft_len = 0;                          // K in [1, configured_k]
        StateSlotId slot_main = kInvalidStateSlot;
        StateSlotId slot_scratch = kInvalidStateSlot;
        bool copy_root_state_to_scratch = true;     // copies slot_main -> slot_scratch before verify
        const int32_t* draft_tokens_a = nullptr;    // [K] device
        const int32_t* draft_tokens_b = nullptr;    // [K] device
        const int64_t* host_verify_tokens = nullptr; // optional [2*(K+1)] step-major host for PLE
        // Optional stochastic SpecInfer tree verify params (required when !forward.sampling.greedy).
        const float* host_temperature = nullptr;    // [1]
        const int32_t* host_top_k = nullptr;        // [1]
        const float* host_top_p = nullptr;          // [1]
        const double* host_u_accept_a = nullptr;    // [K]
        const double* host_u_accept_b = nullptr;    // [K]
        const double* host_u_sample = nullptr;      // [K + 1]
        const float* draft_topk_probs_a = nullptr;  // optional [K, k_max] device (null => one-hot)
        const float* draft_topk_probs_b = nullptr;  // optional [K, k_max] device (null => one-hot)
    };
    struct MtpTreeVerifyStepResult {
        MtpTree2BranchVerifyDeviceOutput verify{};  // host copy (winning_branch, accepted_len, emitted_tokens...)
        q4::BF16* accepted_multi_hidden = nullptr;  // step-major [K + 1, 2, kHcDim]
    };

    // GPU 串联/流水线化批量 MTP（B=2..16）：单次主机到显存连续缓冲区 + GPU 端草稿转校验 + GPU 端 PLE 聚合。
    struct alignas(16) MtpBatchVerifyLaneMeta {
        int64_t pending_tok = 0;
        int64_t ple_prior[2]{};
        int64_t start_pos = 0;
        int32_t inline_draft_tokens[kMtpMaxDraftSteps]{};
        int32_t state_index = 0;
        int32_t draft_src_lane = -1;                // >=0 => read src_draft_tokens_dev[lane * src_draft_stride + d]; <0 => inline
        uint8_t has_initial_state = 1u;
        uint8_t pad[3]{};
    };
    struct MtpBatchPipelinedVerifyInputs {
        size_t bucket_size = 0;                     // B_cap in {2, 4, 8, 16}
        int active_batch_size = 0;                  // B_active in [1, bucket_size]
        int draft_len = 0;                          // K == configured_k
        int src_draft_stride = 0;                   // stride in src_draft_tokens_dev (0 => draft_len)
        bool is_stochastic = false;
        const int32_t* src_draft_tokens_dev = nullptr; // [src_lanes, src_draft_stride] device from async draft
        std::span<const MtpBatchVerifyLaneMeta> lanes{}; // [bucket_size]
        std::span<const std::span<const PageId>> lane_pages{}; // optional [bucket_size]
        std::span<const uint8_t> lane_block_table_dirty{};     // optional [bucket_size] (empty => copy all)
        // Optional stochastic per-lane sampling params (required when is_stochastic).
        const float* host_temperatures = nullptr;   // [active_batch_size]
        const int32_t* host_top_ks = nullptr;       // [active_batch_size]
        const float* host_top_ps = nullptr;         // [active_batch_size]
        const double* host_u_accept = nullptr;      // [active_batch_size * draft_len]
        const double* host_u_sample = nullptr;      // [active_batch_size * (draft_len + 1)]
    };

    // 混合批多步投机验证（1..4 路解码各带 K+1 词元 + 预填充块 M_p）。
    struct MixedMtpStepInputs {
        EngineForwardInputs forward{};              // is_mixed == true, decode_mtp_tokens_per_seq == draft_len + 1
        int draft_len = 0;                          // K in [1, configured_k]
        const int32_t* draft_tokens = nullptr;      // [B_d, K] seq-major device
        // Optional per-lane stochastic params (required when !forward.sampling.greedy).
        const float* host_decode_temperatures = nullptr;  // [B_d]
        const int32_t* host_decode_top_ks = nullptr;      // [B_d]
        const float* host_decode_top_ps = nullptr;        // [B_d]
        const double* host_decode_u_accept = nullptr;     // [B_d * K]
        const double* host_decode_u_sample = nullptr;     // [B_d * (K + 1)]
        // Optional per-prefill-emit-row stochastic params (when num_emit_seqs > B_d*(K+1) && !greedy).
        const float* host_prefill_temperatures = nullptr; // [num_prefill_emit]
        const int32_t* host_prefill_top_ks = nullptr;     // [num_prefill_emit]
        const float* host_prefill_top_ps = nullptr;       // [num_prefill_emit]
        const double* host_prefill_u_sample = nullptr;    // [num_prefill_emit]
    };
    struct MixedMtpStepResult {
        MtpVerifyBatchStepResult decode_verify{};   // [0..B_d-1] verified & selectively rolled back
        int num_prefill_emitted = 0;                // num_emit_seqs - B_d * (K + 1)
        q4::BF16* out_multi_hidden = nullptr;       // [total_tokens, kHcDim]
    };

    void mtp_sync_and_draft_tree_b1(const MtpTreeDraftInputs& in, MtpTreeDraftOutputs& out);
    MtpTreeVerifyStepResult forward_decode_mtp_tree_b1(const MtpTreeVerifyStepInputs& in);
    bool can_pipeline_batch_mtp_verify(size_t bucket_size,
                                       int draft_len,
                                       bool is_stochastic,
                                       int max_top_k = 0) const noexcept;
    void mtp_sync_and_draft_batch_async(const MtpSyncInputs& in,
                                        int32_t* dev_draft_out,
                                        int32_t* pinned_draft_out_host = nullptr,
                                        cudaEvent_t done_event = nullptr);
    MtpVerifyBatchStepResult forward_decode_mtp_verify_batch_pipelined(
        const MtpBatchPipelinedVerifyInputs& in);
    void forward_decode_mtp_verify_batch_async(const MtpVerifyBatchStepInputs& in,
                                               MtpVerifyDeviceOutput* pinned_out_host = nullptr,
                                               cudaEvent_t done_event = nullptr);
    MtpVerifyBatchStepResult collect_mtp_verify_batch_result(
        const MtpVerifyBatchStepInputs& in,
        const MtpVerifyDeviceOutput* host_dev_out = nullptr) const;
    MixedMtpStepResult forward_mixed_mtp(const MixedMtpStepInputs& in,
                                         int32_t* out_prefill_token_ids = nullptr);

    MtpVerifyStepResult forward_decode_mtp_verify(const MtpVerifyStepInputs& in);
    MtpVerifyStepResult forward_decode_mtp_verify_b1_pipelined(
        const MtpB1PipelinedVerifyInputs& in);
    MtpVerifyBatchStepResult forward_decode_mtp_verify_batch(const MtpVerifyBatchStepInputs& in);

    // ========================================================================
    // DFlash2 5-layer block-diffusion speculative decoding (block_size=2..8)
    // ========================================================================
    struct alignas(16) DFlash2B1VerifyMetaSlab {
        int64_t anchor_tok = 0;
        int64_t ple_prior[2]{};
        int64_t positions[kEngineDFlash2MaxBlockSize]{};
        int32_t positions_i32[kEngineDFlash2MaxBlockSize]{};
        int32_t visible_blocks[kEngineDFlash2MaxBlockSize]{};
        int32_t inline_draft_tokens[kEngineDFlash2MaxDraftLen]{};
        int32_t state_index = 0;
        int32_t start_pos = 0;
        int32_t kv_valid_start = 0;
        int32_t seq_len = 0;
        int32_t total_tokens = 0;
        int32_t draft_len = 0;
        float temperature = 0.0f;
        float top_p = 1.0f;
        uint8_t has_initial_state = 1u;
        uint8_t use_inline_drafts = 0u;
        uint8_t pad[2]{};
        int32_t next_sel_u_count = 0;
        int32_t pad_r3 = 0;
        double next_selector_uniforms[kEngineDFlash2MaxDraftLen]{};
        double next_selector_uniforms_b[3]{};
    };

    struct DFlash2B1VerifyInputs {
        int64_t anchor_tok = 0;
        q4::PleTable::History ple_prior = q4::PleTable::initial;
        size_t start_pos = 0;
        size_t kv_valid_start = 0;
        StateSlotId state_slot = kInvalidStateSlot;
        std::span<const PageId> pages{};
        bool block_table_dirty = true;
        int block_size = static_cast<int>(kEngineDFlash2MaxBlockSize); // 2..8
        bool is_stochastic = false;
        bool launch_next_draft = true;
        // When true (Q4_DFLASH_TREE=3 at blk=4), launches blk=4 2-branch tree + router metrics
        // next draft (`dslot`) so the next step can zero-lag choose Lin4 vs Tree 2x4.
        bool use_router3_next_draft = false;
        // Optional inline drafts (if null, reads device dflash_draft_tokens_dev_ from prior draft).
        const int32_t* host_inline_draft_tokens = nullptr;
        // Stochastic params (required when is_stochastic):
        float temperature = 0.0f;
        int32_t top_k = -1;
        float top_p = 1.0f;
        const double* host_u_accept = nullptr;               // [block_size - 1]
        const double* host_u_sample = nullptr;               // [block_size]
        const double* host_next_selector_uniforms = nullptr; // [block_size - 1]
        const double* host_next_selector_uniforms_b = nullptr; // optional [3] for blk=4 tree Branch B
        float host_inline_expected_accept = -1.0f; // Belongs to the inline proposal.
    };

    struct DFlash2VerifyStepResult {
        int32_t drafted = 0;
        int32_t accepted = 0;
        int32_t rejected = 0;
        int32_t emitted_token = 0;
        std::array<int32_t, kEngineDFlash2MaxBlockSize> committed_tokens{};
        bool next_draft_launched = false;
        float expected_accept = 0.0f;
    };

    // Greedy and stochastic verifies are mutually exclusive. Reuse the stochastic
    // acceptance uniforms so capture sees the same buffer size and member offsets.
    static constexpr size_t kDFlashMaxSyncStops = 8u;
    struct DFlash2GreedyLimits {
        int32_t max_accepted[kEngineDFlash2MaxVerifyBatch];
        int32_t stop_count[kEngineDFlash2MaxVerifyBatch];
        int32_t stop_ids[kEngineDFlash2MaxVerifyBatch][kDFlashMaxSyncStops];
    };
    static_assert(sizeof(DFlash2GreedyLimits) <=
                  sizeof(double) * kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen);

    struct alignas(16) DFlash2BatchVerifyMetaSlab {
        int64_t anchor_tok[kEngineDFlash2MaxVerifyBatch]{};
        int64_t ple_prior[kEngineDFlash2MaxVerifyBatch][2]{};
        int32_t state_index[kEngineDFlash2MaxVerifyBatch]{};
        int32_t kv_slot[kEngineDFlash2MaxVerifyBatch]{};
        int32_t start_pos[kEngineDFlash2MaxVerifyBatch]{};
        int32_t kv_valid_start[kEngineDFlash2MaxVerifyBatch]{};
        int32_t seq_len[kEngineDFlash2MaxVerifyBatch]{};
        int32_t inline_draft_tokens[kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen]{};
        int32_t src_draft_lane[kEngineDFlash2MaxVerifyBatch]{};
        float temperature[kEngineDFlash2MaxVerifyBatch]{};
        int32_t top_k[kEngineDFlash2MaxVerifyBatch]{};
        float top_p[kEngineDFlash2MaxVerifyBatch]{};
        uint8_t has_initial_state[kEngineDFlash2MaxVerifyBatch]{};
        uint8_t is_active[kEngineDFlash2MaxVerifyBatch]{};
        int32_t batch_size = 0;
        int32_t active_batch_size = 0;
        int32_t block_size = 0;
        int32_t draft_len = 0;
        int32_t src_draft_stride = 0;
        int32_t is_stochastic = 0;
        union {
            double u_accept[kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen]{};
            DFlash2GreedyLimits greedy_limits;
        };
        double u_sample[kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxBlockSize]{};
        double next_selector_uniforms[kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen]{};
        // Ragged per-lane block_size in [1..8] (cu_seqlens_q prefix sum, total_tokens = sum).
        int32_t lane_block_size[kEngineDFlash2MaxVerifyBatch]{};
        int32_t cu_seqlens_q[kEngineDFlash2MaxVerifyBatch + 1u]{};
        int32_t total_tokens = 0;
        int32_t pad_ragged = 0;
    };

    struct DFlash2BatchLaneInput {
        int64_t anchor_tok = 0;
        q4::PleTable::History ple_prior = q4::PleTable::initial;
        size_t start_pos = 0;
        size_t kv_valid_start = 0;
        StateSlotId state_slot = kInvalidStateSlot;
        std::span<const PageId> pages{};
        bool block_table_dirty = true;
        // When >= 0, reads drafts directly on GPU from dflash_draft_tokens_dev_
        // at row `device_draft_lane` with stride `in.device_draft_stride` (zero host sync).
        int32_t device_draft_lane = -1;
        std::span<const int32_t> drafts{}; // required when device_draft_lane < 0 and lane block_size >= 2
        float temperature = 0.0f;
        int32_t top_k = -1;
        float top_p = 1.0f;
        // Optional per-lane block_size in [1..8] for forward_decode_dflash_verify_ragged
        // (1 = pure 1-token decode with K_b=0; 2..8 = verify K_b = block_size - 1 drafts; 0 => use in.block_size).
        int block_size = 0;
        float host_inline_expected_accept = -1.0f; // Belongs to the inline proposal.
    };

    struct DFlash2BatchVerifyInputs {
        std::span<const DFlash2BatchLaneInput> lanes{}; // 1..dflash_max_batch_size()
        int block_size = static_cast<int>(kEngineDFlash2MaxBlockSize);
        bool is_stochastic = false;
        bool launch_next_draft = false;
        int32_t device_draft_stride = 0; // K of prior async device draft when any lane has device_draft_lane >= 0
        const double* host_u_accept = nullptr;               // [B * (block_size - 1)]
        const double* host_u_sample = nullptr;               // [B * block_size]
        const double* host_next_selector_uniforms = nullptr; // optional [B * (block_size - 1)]
        const DFlash2GreedyLimits* greedy_limits = nullptr; // required for synchronized greedy B >= 2
    };

    struct DFlash2VerifyBatchResult {
        int batch_size = 0;
        int bucket_batch_size = 0; // actual batch width, including any graph padding
        std::array<DFlash2VerifyStepResult, kEngineDFlash2MaxVerifyBatch> lanes{};
    };

    // B=1 2-Branch DFlash2 Tree (2 x blk<=4 -> M<=8 verify budget, lossless greedy & stochastic).
    struct alignas(16) DFlash2TreeB1VerifyMetaSlab {
        int64_t anchor_tok = 0;
        int64_t ple_prior[2]{};
        int64_t positions[4]{};
        int32_t positions_i32[4]{};
        int32_t visible_blocks[4]{};
        int32_t inline_drafts_a[3]{};
        int32_t inline_drafts_b[3]{};
        int32_t slot_main = 0;
        int32_t slot_scratch = 0;
        int32_t start_pos = 0;
        int32_t kv_valid_start = 0;
        int32_t seq_len = 0;
        int32_t block_size = 4;
        int32_t draft_len = 3;
        float temperature = 0.0f;
        float top_p = 1.0f;
        uint8_t has_initial_state = 1u;
        uint8_t use_inline_drafts = 0u;
        uint8_t pad[2]{};
        int32_t next_sel_u_a_count = 3;
        int32_t pad_r3 = 0;
        double next_selector_uniforms_a[kEngineDFlash2MaxDraftLen]{};
        double next_selector_uniforms_b[3]{};
    };

    struct DFlash2TreeB1VerifyInputs {
        int64_t anchor_tok = 0;
        q4::PleTable::History ple_prior = q4::PleTable::initial;
        size_t start_pos = 0;
        size_t kv_valid_start = 0;
        StateSlotId slot_main = kInvalidStateSlot;
        StateSlotId slot_scratch = kInvalidStateSlot;
        std::span<const PageId> pages_a{};
        std::span<const PageId> pages_b{};
        int block_size = 4; // 2..4 (default 4 -> 2x4 = M=8)
        bool is_stochastic = false;
        bool launch_next_draft = true;
        // Optional inline drafts (if either null, reads device drafts from prior tree draft).
        const int32_t* host_inline_drafts_a = nullptr; // [block_size - 1]
        const int32_t* host_inline_drafts_b = nullptr; // [block_size - 1]
        // Stochastic params (required when is_stochastic):
        float temperature = 0.0f;
        int32_t top_k = -1;
        float top_p = 1.0f;
        const double* host_u_accept_a = nullptr;               // [block_size - 1]
        const double* host_u_accept_b = nullptr;               // [block_size - 1]
        const double* host_u_sample = nullptr;                 // [block_size]
        const double* host_next_selector_uniforms_a = nullptr; // [block_size - 1]
        const double* host_next_selector_uniforms_b = nullptr; // [block_size - 1]
        float host_inline_expected_accept = -1.0f; // Belongs to the inline proposal.
    };

    struct DFlash2TreeVerifyStepResult {
        int32_t winning_branch = 0; // 0 = Branch A, 1 = Branch B
        int32_t drafted = 0;
        int32_t accepted = 0;
        int32_t rejected = 0;
        int32_t emitted_token = 0;
        std::array<int32_t, kEngineDFlash2MaxBlockSize> committed_tokens{};
        bool next_draft_launched = false;
        float expected_accept = 0.0f;
    };

    q4::BF16* dflash_prefill_aux_buf() const noexcept { return dflash_prefill_aux_buf_; }
    q4::BF16* dflash_decode_fallback_aux_buf() const noexcept { return dflash_decode_fallback_aux_buf_; }
    bool dflash_runtime_ready() const noexcept;
    bool dflash_tree_b1_supported() const noexcept;
    bool dflash_can_use_batch_graph(size_t batch_size,
                                    int block_size,
                                    bool is_stochastic,
                                    int max_top_k = 0) const noexcept;
    void dflash_copy_kv_slot(int src_slot, int dst_slot);
    void dflash_commit_prefill_kv(int kv_slot, int start_pos, int num_tokens);
    void dflash_commit_prefill_kv_slice(int aux_row_offset, int kv_slot, int start_pos, int num_tokens);
    void dflash_commit_decode_fallback_kv(std::span<const int32_t> kv_slots,
                                          std::span<const int32_t> start_pos);
    void dflash_wait_precommit_if_needed();
    void dflash_draft_initial(int kv_slot,
                              int prefix_len,
                              int kv_valid_start,
                              int32_t anchor_token,
                              int block_size,
                              bool greedy,
                              float temperature,
                              const double* host_uniforms,
                              int32_t* host_out_drafts,
                              float top_p = 1.0f,
                              float* host_out_expected_accept = nullptr);
    void dflash_draft_initial_tree_b1(int kv_slot,
                                      int prefix_len,
                                      int kv_valid_start,
                                      int32_t anchor_token,
                                      int block_size,
                                      bool greedy,
                                      float temperature,
                                      const double* host_uniforms_a,
                                      const double* host_uniforms_b,
                                      int32_t* host_out_drafts_a,
                                      int32_t* host_out_drafts_b,
                                      float top_p = 1.0f,
                                      float* host_out_expected_accept = nullptr,
                                      std::array<float, 3>* host_out_router_metrics = nullptr);
    // Waits on dflash_router3_draft_done_evt_ and returns {E_lin4, E_tree, E_lin8}.
    std::array<float, 3> dflash_sync_router3_metrics();
    // Pre-captures B=1 DFlash2 verify + next-draft CUDA Graphs (tier 0) at startup
    // using the isolated dummy slot to avoid capturing on the first live request.
    void prewarm_dflash_b1_graphs();
    // Returns true iff both B=1 verify and commit+draft CUDA Graphs for this exact shape
    // are already captured and ready (guaranteeing zero lazy-capture dummy overwrite).
    bool dflash_b1_graphs_ready(int block_size, bool is_stochastic, int top_k, int vis_tier) const noexcept;
    // Returns true iff both B=1 2-branch tree verify and next-draft CUDA Graphs (blk=4)
    // are already captured and ready (guaranteeing zero lazy-capture dummy overwrite).
    bool dflash_tree_b1_graphs_ready(int block_size, bool is_stochastic, int top_k, int vis_tier) const noexcept;
    // Returns true iff both blk=4 verify graphs (Lin4 + Tree2x4) and shared blk=4 tree+metrics
    // draft graph are captured and ready (guaranteeing zero lazy-capture dummy overwrite).
    bool dflash_router3_b1_graphs_ready(bool is_stochastic, int top_k, int vis_tier) const noexcept;

    void dflash_draft_batch(std::span<const int32_t> kv_slots,
                            std::span<const int32_t> prefix_lens,
                            std::span<const int32_t> kv_valid_starts,
                            std::span<const int32_t> anchor_tokens,
                            int block_size,
                            bool greedy,
                            const float* host_temperatures,
                            const double* host_uniforms,
                            int32_t* host_out_drafts,
                            const float* host_top_ps = nullptr,
                            float* host_out_expected_accept = nullptr);
    // Keep drafts on device for the next verify. Host consumers explicitly read
    // tokens via dflash_sync_pending_draft(). Returns the device batch size.
    int dflash_draft_batch_async(std::span<const int32_t> kv_slots,
                                 std::span<const int32_t> prefix_lens,
                                 std::span<const int32_t> kv_valid_starts,
                                 std::span<const int32_t> anchor_tokens,
                                 int block_size,
                                 bool greedy,
                                 const float* host_temperatures,
                                 const double* host_uniforms,
                                 const float* host_top_ps = nullptr);
    // Optional confidence is indexed by the original device lane, before compaction.
    void dflash_sync_pending_draft(int32_t* host_out_drafts = nullptr, int draft_len = 0,
                                   std::span<float> host_out_expected_accept = {});
    void dflash_sync_pending_tree_draft(int32_t* host_out_drafts_a = nullptr,
                                        int32_t* host_out_drafts_b = nullptr,
                                        int draft_len = 0,
                                        float* host_out_expected_accept = nullptr);
    DFlash2VerifyStepResult forward_decode_dflash_verify_b1(const DFlash2B1VerifyInputs& in);
    DFlash2TreeVerifyStepResult forward_decode_dflash_verify_tree_b1(const DFlash2TreeB1VerifyInputs& in);
    DFlash2VerifyBatchResult forward_decode_dflash_verify_batch(const DFlash2BatchVerifyInputs& in);
    // Per-lane variable K_b ragged verify (lane.block_size in {1, 2, 4, 8}, M = sum(block_size)).
    // Uses single pinned DFlash2BatchVerifyMetaSlab + GPU PLE + ragged CUDA Graph cache.
    // For stochastic mode, host_u_accept has fixed stride kEngineDFlash2MaxDraftLen (7) per lane
    // and host_u_sample has fixed stride kEngineDFlash2MaxBlockSize (8) per lane.
    DFlash2VerifyBatchResult forward_decode_dflash_verify_ragged(const DFlash2BatchVerifyInputs& in);

private:
    static constexpr size_t kDFlashBlkTiers = 2;      // 0 => blk=4, 1 => blk=8
    static constexpr size_t kDFlashVisTiers = 3;      // 0 => <=512, 1 => <=4096, 2 => full 262144
    static constexpr size_t kDFlashBatchBuckets = 6;  // B=2,4,8 and stochastic B=5,6,7
    static constexpr size_t kDFlashBatchBlkTiers = 3; // 0 => blk=2, 1 => blk=4, 2 => blk=8
    struct DFlashGraphSlot {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        float* topk_vals = nullptr;
        int32_t* topk_ids = nullptr;
        int topk_k = 0;
        int block_size = 0;
        bool deferred_rollback = false;
        bool failed = false;
    };

    void allocate_persistent_pools();
    void allocate_mtp_pools();
    void allocate_dflash_pools();
    void cleanup_all_resources() noexcept;
    void free_dflash_pools() noexcept;
    void free_mtp_pools() noexcept;
    void free_persistent_pools() noexcept;
    bool dflash_overlap_rollback_enabled_for_batch(int batch_size) const noexcept {
        if (dflash_overlap_rollback_mode_ <= 0) return false;
        if (dflash_overlap_rollback_mode_ >= 2) return true;
        return batch_size <= 1;
    }
    bool ensure_dflash_b1_graphs_captured(int block_size, bool is_stochastic, int top_k, int vis_tier = 2);
    bool ensure_dflash_tree_b1_graphs_captured(int block_size, bool is_stochastic, int top_k, int vis_tier = 2);
    bool ensure_dflash_batch_graphs_captured(size_t bucket_b, int block_size, bool is_stochastic, int top_k, int vis_tier = 2);
    bool ensure_dflash_ragged_graph_captured(size_t batch_size, int total_tokens, bool is_stochastic, int top_k, int vis_tier = 2);
    void launch_dflash_batch_greedy(int batch_size, int draft_len);
    void launch_dflash_verify_rollback_impl(const int32_t* state_indices_dev,
                                            const int32_t* active_batch_size_dev,
                                            int max_batch_size,
                                            int draft_len,
                                            int snap_base,
                                            int snap_stride,
                                            int gdn_verify_mode = 0,
                                            int gdn_steps = 0,
                                            const int32_t* ragged_cu_seqlens_q = nullptr,
                                            int ragged_total_tokens = 0,
                                            cudaStream_t stream = nullptr);
    void dflash_wait_rollback_if_needed();
    // Stage profiler internals (lazily initialized ONLY when enable_stage_profile_ is enabled).
    struct StageEventPair {
        StageProfileId id = StageProfileId::EmbedPle;
        size_t start_idx = 0;
        size_t end_idx = 0;
    };
    void ensure_stage_profile_events_allocated();
    void free_stage_profile_events() noexcept;
    size_t stage_prof_record_event(cudaStream_t stream);
    void stage_prof_add_span(StageProfileId id, size_t start_idx, size_t end_idx);
    void stage_prof_flush_events(bool count_step = true);
    void init_gdn_decode_scratch();
    void init_gpu_ple_hash_constants();
    void ensure_mtp_draft_full_graph_captured(int total_tokens, int draft_steps);
    void precapture_all_mtp_draft_full_graphs();
    void ensure_mtp_verify_b1_graph_captured(int draft_len, bool is_stochastic, int top_k);
    void run_mtp_sync_only_impl(const int64_t* draft_token_ids,
                                const q4::BF16* multi_hidden_in,
                                const int64_t* positions,
                                const int32_t* positions_i32,
                                const int32_t* seq_ids,
                                const int32_t* state_indices,
                                const int32_t* cu_seqlens_q,
                                const int32_t* seq_lens,
                                const int32_t* block_table,
                                int num_seqs,
                                int total_tokens,
                                int max_pages,
                                bool is_decode_sync,
                                bool is_2d_mrope);
    StateCopyPoolTable state_copy_pool_table(bool include_mtp_raw_tail) const noexcept;
    void wait_ple_h2d_if_pending();
    void record_ple_h2d();
    const q4::BF16* replay_decode_logits_graph(size_t bucket_size, DecodeVisibility visibility);
    void sample_logits(const q4::BF16* logits, int32_t* out_token_ids, int rows,
                       const EngineForwardInputs& in);
    void run_lm_head(const q4::BF16* lm_input, int lm_rows, const EngineForwardInputs& in,
                     EngineForwardOutputs& out, void* gemv_ws, size_t gemv_ws_bytes,
                     bool in_graph_capture);
    void run_forward_impl(const EngineForwardInputs& in,
                          EngineForwardOutputs& out,
                          bool is_decode,
                          bool in_graph_capture,
                          int verify_snapshot_base_slot = -1);
    void reset_mtp_verify_graph_buf_for_capture(MtpVerifyGraphBuffers& vb,
                                                size_t bucket_size,
                                                size_t draft_len_override = 0u);
    void launch_mtp_verify_rollback_impl(const int32_t* state_indices_dev,
                                         const int32_t* active_batch_size_dev,
                                         int max_batch_size,
                                         int draft_len,
                                         int snap_base,
                                         int snap_stride);
    void stage_stochastic_sampling_params(int active_b,
                                          int draft_len,
                                          const float* host_temperatures,
                                          const int32_t* host_top_ks,
                                          const float* host_top_ps,
                                          const double* host_u_accept,
                                          const double* host_u_sample,
                                          bool& out_needs_radix);
    GraphBucketBuffers* find_bucket_mut(size_t bucket_size) noexcept;

    // Only one runtime may use the resident weights and PLE staging buffers at a time.
    friend class Q4EngineBackend;
    struct ResidentWeights {
        explicit ResidentWeights(const EngineConfig& cfg);
        q4::Model model;
        EngineWeights weights;
        std::unique_ptr<MtpWeights> mtp;
        CudaDeviceBuffer<uint32_t> mtp_head;
        CudaDeviceBuffer<float> mtp_scales;
#ifdef Q4_ENGINE_HAS_DFLASH2
        std::unique_ptr<DFlash2Model> dflash;
#endif
    };
    Q4Engine(const EngineConfig& cfg, std::shared_ptr<ResidentWeights> resident);

    EngineConfig cfg_;
    EngineMemoryPlan mem_plan_;
    std::shared_ptr<ResidentWeights> resident_;
    q4::Model& model_;
    EngineWeights& weights_;
    std::unique_ptr<MtpWeights>& mtp_weights_;
#ifdef Q4_ENGINE_HAS_DFLASH2
    std::unique_ptr<DFlash2Model>& dflash_model_;
#endif
    Arena arena_;
    SessionPool sessions_;
    Scheduler scheduler_;
    MtpController mtp_;

    q4::Stream primary_stream_;
    q4::Stream aux_stream_;
    CudaStream transfer_stream_;
    CudaEvent transfer_sync_event_;
    q4::Blas primary_blas_;
    q4::Blas aux_blas_;
    q4::Event gdn_fork_evt_;
    q4::Event gdn_join_evt_;
    q4::Event moe_fork_evt_;
    q4::Event moe_join_evt_;
    q4::Event qsa_fork_evt_;
    q4::Event qsa_join_evt_;
    q4::Event ple_h2d_evt_;
    bool ple_h2d_evt_recorded_ = false;

    // Persistent device pools (zero runtime cudaMalloc).
    std::array<uint8_t*, kQsaLayers> kv_main_caches_{};
    std::array<uint8_t*, kQsaLayers> kv_index_caches_{};
    std::array<q4::BF16*, kQsaLayers> qsa_raw_tail_k_{};
    std::array<int64_t*, kQsaLayers> qsa_raw_tail_pos_{};
    std::array<float*, kGdnLayers> gdn_ssm_states_{};
    std::array<q4::BF16*, kGdnLayers> gdn_conv_states_{};
    q4::BF16* ple_conv_states_ = nullptr;
    q4::BF16* rope_table_ = nullptr;

    // Tiny device pointer table (< 1 KiB) + StateCopyOp staging for single-launch 256-bit state copy.
    float** gdn_ssm_ptrs_dev_ = nullptr;
    q4::BF16** gdn_conv_ptrs_dev_ = nullptr;
    q4::BF16** qsa_raw_k_ptrs_dev_ = nullptr;
    int64_t** qsa_raw_pos_ptrs_dev_ = nullptr;
    DeviceStateCopyOp* state_copy_ops_dev_ = nullptr;
    size_t state_copy_ops_cap_ = 0;

    // Logical -> physical GDN SSM slot map (identity-initialized) + resolved indices buffer
    // for O(1) zero-copy SSM rollback once paired with mapped verify_multistep.
    int32_t* gdn_ssm_slot_map_dev_ = nullptr;
    size_t gdn_ssm_slot_map_size_ = 0;
    int32_t* gdn_resolved_state_indices_dev_ = nullptr;

    // Optional MTP persistent KV cache, draft-only INT4 lm_head, raw tail backup, top-k buffer,
    // and verify scratch (all null when cfg_.mtp_depth == 0 for zero overhead).
    // STRICT INVARIANT: mtp_draft_lm_head_int4_ is NEVER touched by target model forward paths.
    uint32_t* mtp_draft_lm_head_int4_ = nullptr;
    float* mtp_draft_lm_head_scales_ = nullptr;
    uint8_t* mtp_kv_main_cache_ = nullptr;
    uint8_t* mtp_kv_index_cache_ = nullptr;
    q4::BF16* mtp_qsa_raw_tail_k_ = nullptr;
    int64_t* mtp_qsa_raw_tail_pos_ = nullptr;
    q4::BF16* mtp_raw_tail_k_bak_ = nullptr;
    int64_t* mtp_raw_tail_pos_bak_ = nullptr;
    int32_t* mtp_shared_topk_indices_ = nullptr;
    int32_t* mtp_compact_topk_indices_ = nullptr;
    q4::BF16* mtp_last_multi_hidden_buf_ = nullptr;
    q4::BF16* mtp_step_hidden_a_ = nullptr;
    q4::BF16* mtp_step_hidden_b_ = nullptr;
    q4::BF16* mtp_step_sample_hidden_ = nullptr;
    int64_t* mtp_step_positions_ = nullptr;
    int32_t* mtp_step_positions_i32_ = nullptr;
    int32_t* mtp_step_seq_ids_ = nullptr;
    int32_t* mtp_step_cu_seqlens_q_ = nullptr;
    int32_t* mtp_step_seq_lens_ = nullptr;
    int32_t* mtp_step_visible_blocks_ = nullptr;
    int32_t* mtp_step_last_row_indices_ = nullptr;
    int64_t* mtp_step_token_ids_i64_ = nullptr;
    int32_t* mtp_step_token_ids_i32_ = nullptr;
    int32_t* mtp_verify_cu_ = nullptr;
    int32_t* mtp_verify_zero_i32_ = nullptr;
    int32_t* mtp_verify_seq_lens_ = nullptr;
    int64_t* mtp_verify_pos_2d_ = nullptr;
    int32_t* mtp_verify_out_tokens_ = nullptr;
    MtpVerifyDeviceOutput* mtp_verify_result_dev_ = nullptr;
    MtpVerifyDeviceOutput* mtp_verify_result_host_ = nullptr; // pinned host [kMtpMaxBatchSize]
    int32_t* mtp_verify_active_b_dev_ = nullptr;
    int32_t* mtp_verify_active_b_host_ = nullptr;             // pinned host [1]
    int32_t mtp_verify_active_b_cached_ = -1;
    q4::BF16* mtp_sync_multi_hidden_ = nullptr;
    size_t mtp_sync_multi_hidden_cap_rows_ = 0;

    // Pre-allocated pinned-host + device buffers for single-H2D B=1 pipelined MTP verify & draft.
    MtpB1VerifyMetaSlab* mtp_b1_verify_meta_host_ = nullptr;
    MtpB1VerifyMetaSlab* mtp_b1_verify_meta_dev_ = nullptr;
    MtpB1DraftMetaSlab* mtp_b1_draft_meta_host_ = nullptr;
    MtpB1DraftMetaSlab* mtp_b1_draft_meta_dev_ = nullptr;
    int32_t* mtp_b1_draft_bt_host_ = nullptr;  // pinned host [kMaxPagesPerSequence] for draft BT H2D
    int32_t* mtp_b1_verify_bt_host_ = nullptr; // pinned host [kMaxPagesPerSequence] for verify BT H2D

    // Tiny pre-allocated buffers for 2-branch Tree MTP verify & pipelined B=2..16 verify (~33 KiB total).
    MtpTree2BranchVerifyDeviceOutput* mtp_tree_verify_result_dev_ = nullptr;
    MtpTree2BranchVerifyDeviceOutput* mtp_tree_verify_result_host_ = nullptr; // pinned host [1]
    MtpBatchVerifyLaneMeta* mtp_batch_verify_meta_host_ = nullptr;            // pinned host [kMtpMaxBatchSize]
    MtpBatchVerifyLaneMeta* mtp_batch_verify_meta_dev_ = nullptr;             // device [kMtpMaxBatchSize]
    int32_t* mtp_batch_verify_bt_host_ = nullptr; // pinned host [kMtpMaxBatchSize * kMaxPagesPerSequence]

    // Pre-allocated pinned-host + device buffers for single-H2D decode graph metadata + GPU PLE gather.
    DecodeGraphLaneMeta* decode_graph_meta_host_ = nullptr;
    DecodeGraphLaneMeta* decode_graph_meta_dev_ = nullptr;

    // 极小的常驻显存 PLE 哈希常数（避免整数除法，不使用非一致性只读纹理缓存），
    // 用于启用 ple_table_on_gpu() 时的零同步 GPU PLE 聚合。
    GpuPleHashConstants* ple_hash_consts_dev_ = nullptr;

    MtpVerifyGraphBuffers mtp_verify_graph_buf_{};
    // Per-depth B=1 verify CUDA Graphs indexed by (K - 1) for K in [1, kMtpMaxDraftSteps].
    std::array<cudaGraph_t, kMtpMaxDraftSteps> mtp_verify_b1_graph_{};
    std::array<cudaGraphExec_t, kMtpMaxDraftSteps> mtp_verify_b1_graph_exec_{};
    std::array<bool, kMtpMaxDraftSteps> mtp_verify_b1_graph_capture_failed_{};
    std::array<cudaGraph_t, kMtpMaxDraftSteps> mtp_verify_b1_logits_graph_{};
    std::array<cudaGraphExec_t, kMtpMaxDraftSteps> mtp_verify_b1_logits_graph_exec_{};
    std::array<q4::BF16*, kMtpMaxDraftSteps> mtp_verify_b1_logits_graph_out_{};
    std::array<bool, kMtpMaxDraftSteps> mtp_verify_b1_logits_graph_capture_failed_{};
    std::array<cudaGraph_t, kMtpMaxDraftSteps> mtp_verify_b1_topk_graph_{};
    std::array<cudaGraphExec_t, kMtpMaxDraftSteps> mtp_verify_b1_topk_graph_exec_{};
    std::array<float*, kMtpMaxDraftSteps> mtp_verify_b1_topk_graph_vals_{};
    std::array<int32_t*, kMtpMaxDraftSteps> mtp_verify_b1_topk_graph_ids_{};
    std::array<int, kMtpMaxDraftSteps> mtp_verify_b1_topk_graph_k_{};
    std::array<bool, kMtpMaxDraftSteps> mtp_verify_b1_topk_graph_capture_failed_{};

    std::array<MtpVerifyGraphBuffers, kMtpGraphBuckets.size()> mtp_verify_batch_graph_buf_{};
    std::array<cudaGraph_t, kMtpGraphBuckets.size()> mtp_verify_batch_graph_{};
    std::array<cudaGraphExec_t, kMtpGraphBuckets.size()> mtp_verify_batch_graph_exec_{};
    std::array<bool, kMtpGraphBuckets.size()> mtp_verify_batch_graph_capture_failed_{};
    std::array<cudaGraph_t, kMtpGraphBuckets.size()> mtp_verify_batch_logits_graph_{};
    std::array<cudaGraphExec_t, kMtpGraphBuckets.size()> mtp_verify_batch_logits_graph_exec_{};
    std::array<q4::BF16*, kMtpGraphBuckets.size()> mtp_verify_batch_logits_graph_out_{};
    std::array<bool, kMtpGraphBuckets.size()> mtp_verify_batch_logits_graph_capture_failed_{};
    std::array<cudaGraph_t, kMtpGraphBuckets.size()> mtp_verify_batch_topk_graph_{};
    std::array<cudaGraphExec_t, kMtpGraphBuckets.size()> mtp_verify_batch_topk_graph_exec_{};
    std::array<float*, kMtpGraphBuckets.size()> mtp_verify_batch_topk_graph_vals_{};
    std::array<int32_t*, kMtpGraphBuckets.size()> mtp_verify_batch_topk_graph_ids_{};
    std::array<int, kMtpGraphBuckets.size()> mtp_verify_batch_topk_graph_k_{};
    std::array<bool, kMtpGraphBuckets.size()> mtp_verify_batch_topk_graph_capture_failed_{};

    struct MtpDraftTailBatchGraphBuffers {
        size_t bucket_size = 0;
        int32_t* block_table = nullptr;   // [B * kMaxPagesPerSequence]
        int32_t* state_indices = nullptr; // [B]
        int64_t* init_pos = nullptr;      // [B]
        int32_t* init_seq_len = nullptr;  // [B]
        int32_t* cu_seqlens_q = nullptr;  // [B + 1] = {0, 1, ..., B}
        int32_t* draft_out = nullptr;     // [B * 3]
    };
    std::array<MtpDraftTailBatchGraphBuffers, kMtpGraphBuckets.size()> mtp_draft_tail_batch_buf_{};
    std::array<cudaGraph_t, kMtpGraphBuckets.size()> mtp_draft_tail_batch_graph_{};
    std::array<cudaGraphExec_t, kMtpGraphBuckets.size()> mtp_draft_tail_batch_graph_exec_{};
    std::array<bool, kMtpGraphBuckets.size()> mtp_draft_tail_batch_graph_capture_failed_{};

    int32_t* mtp_draft_tail_out_ = nullptr;          // [3]
    int32_t* mtp_draft_tail_block_table_ = nullptr;  // [kMaxPagesPerSequence]
    int32_t* mtp_draft_tail_state_idx_ = nullptr;    // [1]
    int64_t* mtp_draft_tail_init_pos_ = nullptr;     // [1]
    int32_t* mtp_draft_tail_init_seq_len_ = nullptr; // [1]
    int32_t* mtp_draft_tail_cu_ = nullptr;           // [2] = {0, 1}
    cudaGraph_t mtp_draft_tail_graph_ = nullptr;
    cudaGraphExec_t mtp_draft_tail_graph_exec_ = nullptr;
    bool mtp_draft_tail_graph_capture_failed_ = false;

    struct MtpDraftFullGraphBuffers {
        int64_t* draft_token_ids = nullptr; // [kMtpMaxDraftSteps + 1]
        int64_t* positions = nullptr;       // [kMtpMaxDraftSteps + 1]
        int32_t* positions_i32 = nullptr;   // [kMtpMaxDraftSteps + 1]
        int32_t* seq_ids = nullptr;         // [kMtpMaxDraftSteps + 1]
        int32_t* state_indices = nullptr;   // [1]
        int32_t* cu_seqlens_q = nullptr;    // [2]
        int32_t* seq_lens = nullptr;        // [1]
        int32_t* visible_blocks = nullptr;  // [kMtpMaxDraftSteps + 1]
        int32_t* block_table = nullptr;     // [kMaxPagesPerSequence]
        int32_t* draft_out = nullptr;       // [kMtpMaxDraftSteps]
    };
    MtpDraftFullGraphBuffers mtp_draft_full_buf_{};
    // 2D table indexed by [T - 1][draft_steps] for T in [1, 6], draft_steps in [0, configured_k].
    // draft_steps == 0 is lightweight mtp_sync_only (QSA KV cache sync only, ZERO lm_head/MoE).
    std::array<std::array<cudaGraph_t, kMtpMaxDraftSteps + 1u>, kMtpMaxDraftSteps + 1u>
        mtp_draft_full_graph_{};
    std::array<std::array<cudaGraphExec_t, kMtpMaxDraftSteps + 1u>, kMtpMaxDraftSteps + 1u>
        mtp_draft_full_graph_exec_{};
    std::array<std::array<bool, kMtpMaxDraftSteps + 1u>, kMtpMaxDraftSteps + 1u>
        mtp_draft_full_graph_capture_failed_{};

    // Pre-zeroed self-resetting scratch for fused GDN decode norm.
    float* gdn_fused_core_fp32_ = nullptr;
    float* gdn_fused_partial_sq_ = nullptr;
    int32_t* gdn_fused_done_count_ = nullptr;

    // Pre-allocated single contiguous device & pinned-host sampling param staging buffers (~2 KiB total)
    // so stage_stochastic_sampling_params performs 1 cudaMemcpyAsync instead of 4-5.
    std::byte* samp_param_slab_dev_ = nullptr;
    std::byte* samp_param_slab_host_ = nullptr;
    size_t samp_param_slab_bytes_ = 0;
    float* samp_temps_dev_ = nullptr;
    int32_t* samp_top_ks_dev_ = nullptr;
    float* samp_top_ps_dev_ = nullptr;
    double* samp_u_accept_dev_ = nullptr;
    double* samp_u_sample_dev_ = nullptr;
    float* samp_temps_host_ = nullptr;
    int32_t* samp_top_ks_host_ = nullptr;
    float* samp_top_ps_host_ = nullptr;
    double* samp_u_accept_host_ = nullptr;
    double* samp_u_sample_host_ = nullptr;
    size_t samp_param_cap_batch_ = 0;

    // Pre-allocated fixed device buffers for CUDA Graph decode buckets.
    std::vector<GraphBucketBuffers> graph_buckets_;
    bool in_graph_capture_ = false;
    // Pre-allocated host scratch for batched per-sequence PLE n-gram IDs.
    std::vector<int64_t> ple_ngram_ids_;

    // Optional DFlash2 runtime model, pre-allocated capture/verify/draft buffers,
    // and B=1 CUDA Graph capture state (all null when !cfg_.dflash_enabled()).
#ifdef Q4_ENGINE_HAS_DFLASH2
#endif
    q4::Stream dflash_precommit_stream_;
    q4::Blas dflash_precommit_blas_;
    q4::Event dflash_precommit_fork_evt_;
    q4::Event dflash_precommit_join_evt_;
    q4::Event dflash_rollback_fork_evt_;
    q4::Event dflash_rollback_join_evt_;
    q4::Event dflash_verify_done_evt_;
    q4::Event dflash_router3_draft_done_evt_;
    q4::Event dflash_aux_fork_evt_;
    q4::Event dflash_aux_join_evt_;
    q4::BF16* dflash_prefill_aux_buf_ = nullptr;         // [2048, 10240] BF16
    q4::BF16* dflash_decode_fallback_aux_buf_ = nullptr; // [16, 10240] BF16 (warm fallback B<=16)
    q4::BF16* dflash_verify_aux_buf_ = nullptr;          // [dflash_max_b * 8, 10240] BF16
    q4::BF16* dflash_lane_aux_tmp_ = nullptr;            // [8, 10240] BF16 (B>1 lane de-interleave)
    q4::BF16* dflash_gdn_conv_qkv_all_ = nullptr;        // [30, dflash_max_b * 8, 8192] BF16 (stride-2 odd rollback)
    q4::BF16* dflash_gdn_ba_all_ = nullptr;              // [30, dflash_max_b * 8, 64] BF16 (stride-2 odd rollback)
    const q4::BF16** gdn_a_log_ptrs_dev_ = nullptr;      // [30] device pointer table
    const q4::BF16** gdn_dt_bias_ptrs_dev_ = nullptr;    // [30] device pointer table
    int32_t* dflash_verify_out_tokens_ = nullptr;        // [dflash_max_b * 8] int32
    // Non-owning views into the verification snapshots, after the confidence arrays.
    DFlash2VerifyDeviceOutput* dflash_verify_result_dev_ = nullptr;  // [dflash_max_b]
    DFlash2VerifyDeviceOutput* dflash_verify_result_host_ = nullptr; // pinned [dflash_max_b]
    int32_t* dflash_draft_tokens_dev_ = nullptr;  // [dflash_max_b * 7]
    int32_t* dflash_draft_tokens_host_ = nullptr; // pinned [dflash_max_b * 7]
    int32_t* dflash_cand_ids_dev_ = nullptr;        // [dflash_max_b * 7 * 16] active-batch scratch
    float* dflash_draft_probs_dev_ = nullptr;       // [dflash_max_b * 7 * 16] active-batch scratch
    int32_t* dflash_slot_cand_ids_dev_ = nullptr;   // [max_resident_states * 7 * 16] per-slot persistent
    float* dflash_slot_draft_probs_dev_ = nullptr;  // [max_resident_states * 7 * 16] per-slot persistent
    // B=1 / batch small device parameter arrays (zero runtime malloc):
    int32_t* dflash_commit_count_dev_ = nullptr;    // [dflash_max_b] = accepted + 1
    int32_t* dflash_accepted_dev_ = nullptr;        // [dflash_max_b] = accepted (for GDN odd rollback)
    int32_t* dflash_next_anchor_dev_ = nullptr;     // [dflash_max_b]
    int32_t* dflash_next_prefix_len_dev_ = nullptr; // [dflash_max_b]
    int32_t* dflash_kv_slots_dev_ = nullptr;        // [dflash_max_b]
    int32_t* dflash_kv_valid_starts_dev_ = nullptr; // [dflash_max_b]
    int32_t* dflash_verify_start_pos_dev_ = nullptr; // [dflash_max_b]
    int32_t* dflash_fallback_slots_dev_ = nullptr;  // [16] warm decode fallback commit
    int32_t* dflash_fallback_pos_dev_ = nullptr;    // [16] warm decode fallback commit
    float* dflash_temps_dev_ = nullptr;             // [dflash_max_b]
    float* dflash_top_ps_dev_ = nullptr;            // [dflash_max_b]
    // Each snapshot owns space for all confidence lanes followed by dflash_max_b results.
    float* dflash_expected_accept_dev_ = nullptr;      // device snapshot base
    float* dflash_expected_accept_host_ = nullptr;  // pinned [dflash_max_b]
    float* dflash_prev_expected_accept_host_ = nullptr; // pinned snapshot of the prior draft and verification
    double* dflash_sel_uniforms_dev_ = nullptr;     // [dflash_max_b * 7]
    DFlash2B1VerifyMetaSlab* dflash_b1_meta_host_ = nullptr; // pinned [1]
    DFlash2B1VerifyMetaSlab* dflash_b1_meta_dev_ = nullptr;  // device [1]
    int32_t* dflash_b1_bt_host_ = nullptr;                   // pinned [kMaxPagesPerSequence]
    DFlash2BatchVerifyMetaSlab* dflash_batch_meta_host_ = nullptr; // pinned [1]
    DFlash2BatchVerifyMetaSlab* dflash_batch_meta_dev_ = nullptr;  // device [1]
    int32_t* dflash_batch_bt_host_ = nullptr;                      // pinned [dflash_max_b * kMaxPagesPerSequence]
#ifdef Q4_ENGINE_HAS_DFLASH2
    using DFlashPageRow = detail::DFlashPageRow;
    std::array<DFlashPageRow, kEngineDFlash2MaxVerifyBatch> dflash_page_rows_{};
    void stage_dflash_page_row(size_t lane, std::span<const PageId> pages,
                               bool dirty, DFlashPageRow owner);
#endif
    // Fixed device I/O buffers for B=1 and batched DFlash2 verify CUDA Graphs:
    int64_t* dflash_io_token_ids_ = nullptr;          // [dflash_max_b * 8]
    int64_t* dflash_io_positions_ = nullptr;          // [dflash_max_b * 8]
    int32_t* dflash_io_positions_i32_ = nullptr;      // [dflash_max_b * 8]
    int32_t* dflash_io_seq_ids_ = nullptr;            // [dflash_max_b * 8]
    int32_t* dflash_io_state_indices_ = nullptr;      // [dflash_max_b]
    int32_t* dflash_io_cu_seqlens_q_ = nullptr;       // [dflash_max_b + 1]
    int32_t* dflash_io_seq_lens_ = nullptr;           // [dflash_max_b]
    int32_t* dflash_io_visible_blocks_ = nullptr;     // [dflash_max_b * 8]
    int32_t* dflash_io_block_table_ = nullptr;        // [dflash_max_b * kMaxPagesPerSequence]
    uint8_t* dflash_io_has_initial_states_ = nullptr; // [dflash_max_b]
    int32_t* dflash_io_draft_tokens_ = nullptr;       // [dflash_max_b * 7]
    // Tiered B=1 and batched DFlash2 CUDA Graphs:
    DFlashGraphSlot dflash_verify_b1_graphs_[kDFlashBlkTiers][kDFlashVisTiers][2]{};
    DFlashGraphSlot dflash_commit_draft_b1_graphs_[kDFlashBlkTiers][2]{};
    DFlashGraphSlot dflash_verify_batch_graphs_[kDFlashBatchBuckets][kDFlashBatchBlkTiers][kDFlashVisTiers][2]{};
    DFlashGraphSlot dflash_commit_draft_batch_graphs_[kDFlashBatchBuckets][kDFlashBatchBlkTiers][2]{};
    // Single-slot pointers for block sizes other than 4 and 8.
    DFlashGraphSlot dflash_verify_b1_custom_[2]{};
    DFlashGraphSlot dflash_commit_draft_b1_custom_[2]{};
    // B=1 2-Branch DFlash2 Tree (2 x blk=4 = M=8) buffers & CUDA Graphs:
    int32_t* dflash_tree_draft_tokens_b_dev_ = nullptr;      // [7] Branch B drafts
    int32_t* dflash_tree_draft_tokens_b_host_ = nullptr;     // pinned [7]
    float* dflash_tree_draft_probs_b_dev_ = nullptr;         // [7 * 16] Branch B sparse q_B
    float* dflash_tree_slot_draft_probs_b_dev_ = nullptr;    // [max_resident_states * 7 * 16]
    double* dflash_tree_sel_uniforms_b_dev_ = nullptr;       // [7] Branch B selector uniforms
    DFlash2TreeVerifyDeviceOutput* dflash_tree_verify_result_dev_ = nullptr;  // [1]
    DFlash2TreeVerifyDeviceOutput* dflash_tree_verify_result_host_ = nullptr; // pinned [1]
    DFlash2TreeB1VerifyMetaSlab* dflash_tree_meta_host_ = nullptr;            // pinned [1]
    DFlash2TreeB1VerifyMetaSlab* dflash_tree_meta_dev_ = nullptr;             // device [1]
    int32_t* dflash_tree_bt_host_ = nullptr;                 // pinned [2 * kMaxPagesPerSequence]
    DeviceStateCopyOp* dflash_tree_state_copy_op_dev_ = nullptr; // [1]
    int32_t* dflash_tree_saved_phys_scratch_dev_ = nullptr;  // [1]
    int32_t* dflash_tree_winning_slot_dev_ = nullptr;        // [1]
    int32_t* dflash_tree_draft_kv_slot_dev_ = nullptr;       // [1]
    DFlashGraphSlot dflash_tree_verify_b1_graphs_[kDFlashVisTiers][2]{};
    DFlashGraphSlot dflash_tree_draft_b1_graphs_[2]{};
    // B=1 3-Way Zero-Lag Dynamic Router (Q4_DFLASH_TREE=3) metrics & unified blk=8 draft graph:
    float* dflash_router3_metrics_dev_ = nullptr;   // [3] {E_lin4, E_tree, E_lin8}
    float* dflash_router3_metrics_host_ = nullptr;  // pinned [3]
    // On-demand CUDA Graph cache for ragged per-lane K_b verify keyed by (B, M, vis_tier, mode_idx).
    static constexpr size_t kDFlashRaggedGraphCacheMaxEntries = 32u;
    std::unordered_map<uint64_t, DFlashGraphSlot> dflash_verify_ragged_graphs_;
    std::unordered_map<uint64_t, uint32_t> dflash_ragged_shape_hits_;
    std::unordered_map<uint64_t, DFlashGraphSlot> dflash_draft_ragged_graphs_;
    // Active GDN verify snapshot mode for current run_forward_impl:
    // 0 = all-steps, 1 = stride2 in-place, 2 = zero-snap out-of-place, 3 = midpoint out-of-place.
    int dflash_gdn_verify_mode_ = 0;
    int dflash_configured_gdn_mode_ = 2;
    // Cached per-instance env toggles (read once in Q4Engine constructor, never on hot decode path):
    bool dflash_precommit_enabled_ = true;
    int dflash_overlap_rollback_mode_ = 1;
    bool dflash_async_fallback_commit_enabled_ = true;
    int dflash_tree_mode_ = 1;
    bool dflash_verify_is_ragged_ = false;
    bool dflash_precommit_active_ = false;
    bool dflash_precommit_is_ragged_ = false;
    bool dflash_precommit_in_flight_ = false;
    bool dflash_rollback_in_flight_ = false;
    int dflash_precommit_batch_size_ = 0;
    int dflash_precommit_block_size_ = 0;
    int dflash_precommit_total_tokens_ = 0;
    size_t dflash_precommit_prof_start_ = 0;

    // Stage-level CUDA-Event micro-profiler state (zero overhead when enable_stage_profile_==false).
    bool enable_stage_profile_ = false;
    std::vector<CudaEvent> stage_prof_events_;
    size_t stage_prof_next_evt_ = 0;
    std::vector<StageEventPair> stage_prof_pending_;
    StageProfileReport stage_prof_report_{};
};


#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
