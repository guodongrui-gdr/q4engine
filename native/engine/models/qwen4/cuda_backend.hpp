#pragma once

#include "engine/core/app_backend.hpp"
#include "engine/core/kv_tier/coordinator.hpp"
#include "engine/core/sampling.hpp"
#include "engine/models/qwen4/backend_register.hpp"
#include "engine/models/qwen4/engine.hpp"
#include "engine/core/spec_drafter.hpp"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/core/cuda_raii.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace q4::engine {

// Maximum tokens processed in a single Q4Engine::forward_prefill call.
inline constexpr size_t kCudaBackendMaxPrefillChunk = 8192;

// Startup pre-warm decode graph buckets (subset of kDefaultCudaGraphBuckets).
inline constexpr std::array<size_t, 5> kPrewarmSmallGraphBuckets = {1u, 2u, 3u, 4u, 6u};

// 单个混合批+投机验证步骤中最多打包的解码请求数。
inline constexpr size_t kMixedMtpMaxDecodeBatch = 4u;

// Pure-CPU helpers (always available even in CPU-only builds).

// 将 BackendConfig 字段忠实映射到 EngineConfig。
// 当 scratch_arena_bytes 为 0 或 DryRunBackend 默认值（256 MiB）时，
// 将 EngineConfig::scratch_bytes 设为 0，让 Q4Engine 自动计算 max_batched_tokens
// 所需的最小临时显存池大小。
EngineConfig to_engine_config(const BackendConfig& cfg);

// Compute a BudgetSnapshot whose total_vram_bytes() and total_host_ram_bytes()
// match plan_engine_memory(to_engine_config(cfg)) exactly.
// The shared M-RoPE table bytes are folded into cuda_graph_overhead_bytes so
// BudgetSnapshot preserves WeightBudget::scratch_arena_bytes == plan.scratch_arena_bytes.
BudgetSnapshot backend_budget_from_engine(const BackendConfig& cfg);

// 纯 CPU 准入规划器：最长前缀匹配优先排序、短请求优先、
// 相同长前缀在途合并以及 KV Cache 高水位准入保护。
struct AdmissionPlanConfig {
    bool enable_lpm = true;
    bool short_prefill_first = true;
    size_t prefix_coalesce_min_tokens = 4096;
    double kv_admission_watermark = 0.90; // 0 disables watermark gating
    size_t max_wait_ticks = 32;
};

struct AdmissionCandidate {
    size_t index = 0;
    size_t prompt_len = 0;
    size_t matched_tokens = 0;
    size_t recompute_tokens = 0;
    uint64_t prefix_fingerprint = 0;
    size_t needed_pages = 1;
    size_t wait_ticks = 0;
    bool has_large_prefix = false;
    size_t needed_states = 1;
};

struct AdmissionPlanResult {
    std::vector<size_t> admit_indices;
    size_t deferred_prefix_coalesce = 0;
    size_t deferred_kv_watermark = 0;
};

AdmissionPlanResult plan_pending_admissions(
    std::span<const AdmissionCandidate> candidates,
    std::span<const uint64_t> active_prefill_fingerprints,
    size_t avail_slots,
    size_t active_count,
    const SessionCapacitySnapshot& cap,
    const AdmissionPlanConfig& cfg);

inline EngineSamplingOptions make_qwen4_sampling_options(const GenerationRequest& req) {
    const bool penalties = has_sampling_penalties(req);
    EngineSamplingOptions opts{};
    // Sampling from the single best candidate is deterministic. Keep the same
    // target reductions and the same tie breaking for all argmax requests.
    const bool argmax = req.greedy || req.temperature <= 0.0 || req.top_k == 1;
    opts.greedy = argmax && !penalties;
    // Penalized requests use the general sampler, where zero temperature
    // selects argmax after applying the penalties.
    opts.temperature = argmax ? 0.0f : static_cast<float>(req.temperature);
    opts.top_k = req.top_k > 0 ? static_cast<int>(req.top_k) : 0;
    opts.top_p = static_cast<float>(req.top_p);
    opts.min_p = 0.0f;
    opts.repetition_penalty = static_cast<float>(req.repetition_penalty);
    opts.frequency_penalty = static_cast<float>(req.frequency_penalty);
    opts.presence_penalty = static_cast<float>(req.presence_penalty);
    return opts;
}

// ExactResidentTail full-prompt pending_token reuse guard:
// Only reuse a cached pending_token when the incoming request is greedy without
// sampling penalties, the token is within vocab bounds, and it is not a stop token
// for the incoming request (stale stop tokens from a prior request fall back cleanly).
inline bool can_reuse_exact_tail_pending_token(
    bool req_greedy,
    bool req_penalties_active,
    std::optional<int32_t> cached_pending,
    bool is_stop_for_req,
    size_t vocab_size = kVocab) noexcept {
    if (!req_greedy || req_penalties_active || !cached_pending.has_value()) {
        return false;
    }
    const int32_t tok = *cached_pending;
    if (tok < 0 || static_cast<uint64_t>(tok) >= vocab_size) {
        return false;
    }
    return !is_stop_for_req;
}

// Rows 1..8 use the same fused top-k projection as a single-row replay.
// A single positive-temperature radix lane sends the whole batch through GEMM.
inline constexpr size_t kPackedPromptRows = 8;
enum class PromptCapture { None, Single, PackedTopK };
inline bool packed_prompt_topk_eligible(const EngineSamplingOptions& opts) noexcept {
    return !opts.greedy && opts.temperature > 0.0f && opts.top_k >= 2 && opts.top_k <= 64 &&
           opts.min_p == 0.0f && opts.repetition_penalty == 1.0f &&
           opts.frequency_penalty == 0.0f && opts.presence_penalty == 0.0f;
}

// Only an idle session that still owns the exact recorded state slot may
// reuse its final hidden row. A reused slot or a longer tail is a cache miss.
struct PromptHiddenTag {
    SessionId owner = kInvalidSession;
    size_t length = 0;
    PromptCapture capture = PromptCapture::Single;
    bool supports(const EngineSamplingOptions& opts) const noexcept {
        return capture == PromptCapture::Single ||
               (capture == PromptCapture::PackedTopK && packed_prompt_topk_eligible(opts));
    }
    bool matches(const SessionView& source, StateSlotId slot, size_t tokens) const noexcept {
        return owner != kInvalidSession && owner == source.id && !source.active &&
               source.state_valid && slot != kInvalidStateSlot && source.state_slot == slot &&
               tokens > 0 && length == tokens && source.committed_pos == tokens;
    }
};

// The stop token itself is delivered. A stop in the final position still
// permits retaining the exact computed tail with its pending token cleared.
struct VerifiedOutputLimit {
    size_t count;
    bool hit_stop;
};

inline VerifiedOutputLimit verified_output_limit(const GenerationRequest& req,
                                              size_t emitted,
                                              std::span<const int32_t> verified) noexcept {
    const size_t remaining = emitted < req.max_tokens ? req.max_tokens - emitted : 0u;
    const size_t count = std::min(remaining, verified.size());
    for (size_t i = 0; i < count; ++i) {
        if (is_generation_stop_token(req, verified[i])) return {i + 1u, true};
    }
    return {count, false};
}

// Whether finalize_request() must clear the cached session's pending_token before
// retaining its KV/state in SessionPool (so non-greedy, penalized, or stop tokens
// never poison a future full-prompt ExactResidentTail hit).
inline bool should_clear_cached_pending_token(
    bool req_greedy,
    bool req_penalties_active,
    bool pending_is_stop_token) noexcept {
    return !req_greedy || req_penalties_active || pending_is_stop_token;
}

// 计算 maybe_snapshot_prompt_tail() 在创建提示词末尾快照并对活跃会话调用 prepare_write()
// 之前所需的最少空闲 KV 页数：计入未满尾页的写时复制以及预分配但尚未提交的尾页
// （例如 max_tokens > kPageTokens = 2112 时），确保创建快照不会触发意外的缓存回收淘汰，
// 并至少保留 1 页空闲余量。
inline size_t prompt_tail_snapshot_required_free_pages(
    size_t prompt_len,
    size_t target_end_pos,
    size_t current_pages,
    size_t page_tokens = SessionGeometry::kPageTokens,
    ForkPages pages = ForkPages::All) noexcept {
    if (page_tokens == 0) return 2u;
    const auto pages_for = [page_tokens](size_t tokens) noexcept -> size_t {
        return tokens == 0 ? 0u : ((tokens + page_tokens - 1u) / page_tokens);
    };
    const size_t committed_pages = pages_for(prompt_len);
    const size_t target_pages = pages_for(target_end_pos);
    const bool needs_tail_cow =
        (prompt_len % page_tokens) != 0 &&
        target_end_pos > prompt_len &&
        (prompt_len / page_tokens) < current_pages;
    // Admission already reserved exclusive continuation pages for the live request.
    const size_t shared_end = pages == ForkPages::CommittedOnly
        ? committed_pages : std::min(current_pages, target_pages);
    const size_t trailing_replacements =
        shared_end > committed_pages ? (shared_end - committed_pages) : 0u;
    const size_t appended_pages =
        target_pages > current_pages ? (target_pages - current_pages) : 0u;
    const size_t additional_needed =
        (needs_tail_cow ? 1u : 0u) + trailing_replacements + appended_pages;
    return std::max<size_t>(2u, additional_needed + 1u);
}

// Pure-CPU capacity gate for maybe_snapshot_prompt_tail(): counts BOTH free AND
// reclaimable idle pages/state-slots (because prepare_write() reclaims idle LRU entries
// on demand). Prevents prompt-tail snapshotting from permanently self-disabling once KV warms up.
inline bool can_snapshot_prompt_tail(const SessionCapacitySnapshot& cap,
                                     size_t req_free_pages) noexcept {
    const size_t avail_states = cap.free_state_slots + cap.reclaimable_idle_state_slots;
    const size_t avail_pages = cap.free_pages + cap.reclaimable_idle_pages;
    return avail_states >= 2u && avail_pages >= req_free_pages;
}

// Before attach_prefix an idle source is still counted as reclaimable. Charge
// only newly protected pages plus any private tail and unallocated continuation.
inline PrefixReservation prompt_write_reservation(PrefixReservation source, size_t matched,
                                                   size_t target_end) noexcept {
    constexpr size_t page = SessionGeometry::kPageTokens;
    if (!source.valid || target_end < matched) return {0, 0, false};
    const size_t target_pages = (target_end + page - 1u) / page;
    const size_t shared_pages = (matched + page - 1u) / page;
    source.pages += target_pages - shared_pages;
    if (matched % page != 0 && target_end > matched) ++source.pages;
    ++source.state_slots;  // writable COW state for the new request
    return source;
}

inline bool can_attach_prompt_tail(const SessionCapacitySnapshot& cap,
                                   const PrefixReservation& need) noexcept {
    return need.valid && cap.free_pages + cap.reclaimable_idle_pages >= need.pages &&
           cap.free_state_slots + cap.reclaimable_idle_state_slots >= need.state_slots;
}

// Descriptor for one sequence packed into a batched Q4Engine::forward_prefill call.
struct BatchedPrefillSeqDesc {
    std::span<const int32_t> prompt_ids{};
    size_t start_pos = 0;
    size_t num_tokens = 0;
    StateSlotId state_slot = kInvalidStateSlot;
    std::span<const PageId> pages{};
    bool has_initial_state = false;
};

// Reusable host buffers produced by pack_batched_prefill_inputs().
struct BatchedPrefillPack {
    std::vector<int64_t> token_ids;
    std::vector<int64_t> positions;
    std::vector<int32_t> positions_i32;
    std::vector<int32_t> seq_ids;
    std::vector<int32_t> state_indices;
    std::vector<int32_t> cu_seqlens_q;
    std::vector<int32_t> chunk_offsets;
    std::vector<int32_t> seq_lens;
    std::vector<int32_t> visible_blocks;
    std::vector<int32_t> block_table;
    std::vector<uint8_t> has_initial_states;

    int32_t num_seqs = 0;
    int32_t total_tokens = 0;
    int32_t total_chunks = 0;
    int32_t max_pages_used = 1;
    int32_t max_visible_blocks = 1;
    bool use_chunked_cp = false;

    void clear() noexcept {
        token_ids.clear();
        positions.clear();
        positions_i32.clear();
        seq_ids.clear();
        state_indices.clear();
        cu_seqlens_q.clear();
        chunk_offsets.clear();
        seq_lens.clear();
        visible_blocks.clear();
        block_table.clear();
        has_initial_states.clear();
        num_seqs = 0;
        total_tokens = 0;
        total_chunks = 0;
        max_pages_used = 1;
        max_visible_blocks = 1;
        use_chunked_cp = false;
    }
};

// Pure-CPU packer for batched multi-sequence prefill inputs.
// Concatenates per-sequence token/position/seq_id/visible_blocks arrays, builds
// cu_seqlens_q and chunk_offsets, zero-pads [num_seqs, max_pages_used] block_table rows,
// and sets use_chunked_cp whenever total_chunks > 0 and (any n_i > 64 or total_tokens > 64).
void pack_batched_prefill_inputs(std::span<const BatchedPrefillSeqDesc> seqs,
                                 size_t max_pages_cap,
                                 BatchedPrefillPack& out);

// ============================================================================
// 统一混合批处理（预填充与单步解码合并）打包与调度策略（纯 CPU）
// ============================================================================
struct MixedDecodeSeqDesc {
    int32_t token_id = 0;
    size_t pos = 0;
    StateSlotId state_slot = kInvalidStateSlot;
    std::span<const PageId> pages{};
};

struct MixedPrefillSeqDesc {
    std::span<const int32_t> prompt_ids{};
    size_t start_pos = 0;
    size_t num_tokens = 0;
    bool is_last_chunk = false;
    StateSlotId state_slot = kInvalidStateSlot;
    std::span<const PageId> pages{};
    bool has_initial_state = false;
};

struct MixedBatchPack {
    // Full unified arrays (length total_tokens or num_seqs).
    std::vector<int64_t> token_ids;
    std::vector<int64_t> positions;
    std::vector<int32_t> positions_i32;
    std::vector<int32_t> seq_ids;               // [M]: [0..Bd-1, Bd..B-1]
    std::vector<int32_t> state_indices;         // [B]
    std::vector<int32_t> cu_seqlens_q;          // [B + 1]
    std::vector<int32_t> seq_lens;              // [B]
    std::vector<int32_t> visible_blocks;        // [M]
    std::vector<int32_t> block_table;           // [B, max_pages_used]
    std::vector<uint8_t> has_initial_states;    // [B]: 1 for [0..Bd), per-seq for [Bd..B)

    // Prefill-relative & selective-emission arrays.
    std::vector<int32_t> prefill_cu_seqlens_q;  // [Bp + 1]: 0..Mp
    std::vector<int32_t> prefill_seq_ids;       // [Mp]: 0..Bp-1
    std::vector<int32_t> prefill_chunk_offsets; // [Bp + 1]: 0..prefill_total_chunks
    std::vector<int32_t> emit_token_indices;    // [num_emit_seqs]
    std::vector<int32_t> emit_to_decode_idx;    // [num_emit_seqs]: lane in decode_seqs or -1
    std::vector<int32_t> emit_to_prefill_idx;   // [num_emit_seqs]: lane in prefill_seqs or -1

    int32_t num_decode_seqs = 0;
    int32_t num_prefill_seqs = 0;
    int32_t num_seqs = 0;
    int32_t prefill_tokens = 0;
    int32_t total_tokens = 0;
    int32_t max_prefill_seq_len = 0;
    int32_t prefill_total_chunks = 0;
    int32_t max_pages_used = 1;
    int32_t max_visible_blocks_decode = 1;
    int32_t max_visible_blocks_prefill = 1;
    int32_t num_emit_seqs = 0;
    bool use_chunked_cp_prefill = false;

    void clear() noexcept {
        token_ids.clear();
        positions.clear();
        positions_i32.clear();
        seq_ids.clear();
        state_indices.clear();
        cu_seqlens_q.clear();
        seq_lens.clear();
        visible_blocks.clear();
        block_table.clear();
        has_initial_states.clear();
        prefill_cu_seqlens_q.clear();
        prefill_seq_ids.clear();
        prefill_chunk_offsets.clear();
        emit_token_indices.clear();
        emit_to_decode_idx.clear();
        emit_to_prefill_idx.clear();
        num_decode_seqs = 0;
        num_prefill_seqs = 0;
        num_seqs = 0;
        prefill_tokens = 0;
        total_tokens = 0;
        max_prefill_seq_len = 0;
        prefill_total_chunks = 0;
        max_pages_used = 1;
        max_visible_blocks_decode = 1;
        max_visible_blocks_prefill = 1;
        num_emit_seqs = 0;
        use_chunked_cp_prefill = false;
    }
};

// Pure-CPU decode-first packer for Q4Engine::forward_mixed / forward_mixed_and_sample.
// Places decode seqs in [0, B_d) (tokens [0, B_d), always has_initial_states=1 and emitting)
// and prefill seqs in [B_d, B_d + B_p) (tokens [B_d, B_d + M_p), emitting only when is_last_chunk).
void pack_mixed_batch_inputs(std::span<const MixedDecodeSeqDesc> decode_seqs,
                             std::span<const MixedPrefillSeqDesc> prefill_seqs,
                             size_t max_pages_cap,
                             MixedBatchPack& out,
                             size_t max_batch_cap = 0,
                             size_t max_tokens_cap = 0);

// 混合批处理合并执行判定策略的输入参数。
struct MixedBatchPolicyInput {
    bool enable_mixed_batch = true;
    size_t num_decode_seqs = 0;
    size_t num_prefill_seqs = 0;
    size_t prefill_tokens = 0;
    size_t max_batch_size = 32;
    size_t max_batched_tokens = 8192;
    size_t mtp_depth = 0;
    size_t decode_steps_per_prefill_chunk = 0;
    bool decode_has_ready_drafts = false;
    float max_decode_mtp_ewma = 0.0f;
};

// 纯 CPU 收支平衡判定阈值，对应 DESIGN_UNIFIED_MIXED_BATCH.md 第 2.5 节阈值 #1-#3：
// - Pure decode (M_p == 0) ALWAYS returns false (stays on CUDA Graph path).
// - Pure prefill (B_d == 0) or disabled flag or capacity overflow returns false.
// - MTP Rule B: when mtp_depth > 0, B_d in {1, 2}, ready drafts with EWMA >= 0.50,
//   decode_steps_per_prefill_chunk == 0, and M_p >= 512, returns false so low-batch
//   speculative decode stays on serial prefill + pipelined MTP verify.
// - MTP Rule A & MTP=0 mixed steps: returns true.
inline bool should_use_mixed_batch(const MixedBatchPolicyInput& in) noexcept {
    if (!in.enable_mixed_batch || in.num_decode_seqs == 0 ||
        in.num_prefill_seqs == 0 || in.prefill_tokens == 0) {
        return false;
    }
    if (in.num_decode_seqs > in.max_batch_size ||
        in.num_prefill_seqs > in.max_batch_size - in.num_decode_seqs) {
        return false;
    }
    if (in.num_decode_seqs > in.max_batched_tokens ||
        in.prefill_tokens > in.max_batched_tokens - in.num_decode_seqs) {
        return false;
    }
    if (in.mtp_depth > 0 &&
        in.num_decode_seqs <= 2u &&
        in.decode_has_ready_drafts &&
        in.max_decode_mtp_ewma >= 0.50f &&
        in.decode_steps_per_prefill_chunk == 0 &&
        in.prefill_tokens >= 512u) {
        return false;
    }
    return true;
}

// Eligibility inputs for folding 1-token prefix-hit prefill lanes into the
// regular batched autoregressive decode CUDA Graph alongside active decode lanes.
struct MixedFoldN1PolicyInput {
    bool enabled = true;
    bool enable_cuda_graphs = true;
    bool mtp_enabled = false;
    bool cache_packed_hidden_needed = false;
    bool unify_mixed_temp = true;
    bool any_greedy = false;
    bool any_stochastic = false;
    size_t num_decode_seqs = 0;
    size_t num_prefill_seqs = 0;
    bool all_prefill_are_warm_n1 = false;
    size_t graph_bucket = 0;
};

inline bool can_fold_mixed_n1_to_decode_graph(const MixedFoldN1PolicyInput& in) noexcept {
    if (!in.enabled || !in.enable_cuda_graphs || in.mtp_enabled ||
        in.cache_packed_hidden_needed) {
        return false;
    }
    if (in.num_decode_seqs == 0u || in.num_prefill_seqs == 0u ||
        !in.all_prefill_are_warm_n1) {
        return false;
    }
    if (in.any_greedy && in.any_stochastic && !in.unify_mixed_temp) {
        return false;
    }
    const size_t total_b = in.num_decode_seqs + in.num_prefill_seqs;
    return in.graph_bucket >= total_b;
}

// ============================================================================
// 混合批处理 + 多步投机验证的策略与打包（纯 CPU）
// ============================================================================
struct MixedMtpPolicyInput {
    bool enable_mixed_batch = true;
    bool enable_mixed_mtp = true;
    size_t mtp_depth = 0;
    size_t num_decode_seqs = 0;
    size_t num_prefill_seqs = 0;
    size_t prefill_tokens = 0;
    size_t draft_len = 0; // uniform K (min ready K across decode lanes, capped by mtp_depth)
    bool all_decode_have_ready_drafts = false;
    bool any_penalties_active = false;
    size_t max_batch_size = 32;
    size_t max_batched_tokens = 8192;
    size_t max_mtp_batch = kMtpMaxBatchSize;
};

// 纯 CPU 判定是否进入“混合批处理 + 多步投机验证”路径：
// - 要求启用混合批处理与混合多步投机验证，mtp_depth > 0，且无任何惩罚项激活。
// - 要求解码批大小 B_d 在 [1..min(4, max_mtp_batch, max_batch_size)] 内，所有解码请求都有就绪草稿，
//   草稿步长 K 统一在 [1..min(mtp_depth, kMaxMtpDepth)] 内，且预填充请求数 B_p >= 1、词元数 M_p >= 1。
// - 要求 B_d + B_p <= max_batch_size 且 B_d * (K + 1) + M_p <= max_batched_tokens。
// - 不满足条件时返回 false，调用方自动退回单步混合批路径。
inline bool should_use_mixed_mtp(const MixedMtpPolicyInput& in) noexcept {
    if (!in.enable_mixed_batch || !in.enable_mixed_mtp ||
        in.mtp_depth == 0 || in.any_penalties_active ||
        !in.all_decode_have_ready_drafts) {
        return false;
    }
    const size_t max_d =
        std::min<size_t>({kMixedMtpMaxDecodeBatch, in.max_mtp_batch, in.max_batch_size});
    if (in.num_decode_seqs == 0 || in.num_decode_seqs > max_d) {
        return false;
    }
    if (in.num_prefill_seqs == 0 || in.prefill_tokens == 0) {
        return false;
    }
    const size_t cap_k = std::min<size_t>(in.mtp_depth, kMaxMtpDepth);
    if (in.draft_len == 0 || in.draft_len > cap_k) {
        return false;
    }
    if (in.num_prefill_seqs > in.max_batch_size - in.num_decode_seqs) {
        return false;
    }
    const size_t decode_tokens = in.num_decode_seqs * (in.draft_len + 1u);
    if (decode_tokens > in.max_batched_tokens ||
        in.prefill_tokens > in.max_batched_tokens - decode_tokens) {
        return false;
    }
    return true;
}

// Effective adaptive MTP depth cap: min(adaptive_mtp_max_depth, mtp_depth, kSpecMaxDraftLen)
// (when adaptive_mtp_max_depth == 0, defaults to min(mtp_depth, kSpecMaxDraftLen)).
inline size_t effective_adaptive_mtp_depth(const BackendConfig& cfg) noexcept {
    if (cfg.mtp_depth == 0) {
        return 0u;
    }
    const size_t mtp_cap = std::min<size_t>(cfg.mtp_depth, kSpecMaxDraftLen);
    if (cfg.adaptive_mtp_max_depth == 0) {
        return mtp_cap;
    }
    return std::min<size_t>(cfg.adaptive_mtp_max_depth, mtp_cap);
}

// Pure-CPU builder for per-request HybridSpecDrafterConfig (lightweight bounded tables
// sized for pooled reuse across concurrent requests with zero hot-path allocations).
inline HybridSpecDrafterConfig make_hybrid_spec_drafter_config(
    const BackendConfig& cfg) noexcept {
    HybridSpecDrafterConfig hcfg{};
    const size_t max_k = effective_adaptive_mtp_depth(cfg);
    hcfg.depth_cfg.min_depth = 1u;
    hcfg.depth_cfg.max_depth = max_k;
    hcfg.depth_cfg.initial_depth = std::min<size_t>(max_k, 3u);
    hcfg.suffix_cfg.ring_capacity = 16384u;
    hcfg.suffix_cfg.buckets_per_order = 1024u;
    hcfg.enable_tool_template = cfg.enable_tool_spec;
    hcfg.enable_suffix_index = true;
    hcfg.suffix_min_drafts = 3u;
    hcfg.suffix_reject_cooldown = 2u;
    return hcfg;
}

// Pure-CPU proposal helper combining ToolTemplate -> Suffix -> None fallback while
// clamping draft length to min(max_verify_depth, remaining_tokens_including_current - 1)
// and incrementing optional tool_hits_counter when DraftSource::ToolTemplate hits.
inline DraftProposal propose_spec_draft_for_step(
    const HybridSpecDrafter& drafter,
    size_t remaining_tokens_including_current,
    size_t max_verify_depth,
    size_t* tool_hits_counter = nullptr) noexcept {
    DraftProposal prop{};
    if (remaining_tokens_including_current <= 1u || max_verify_depth == 0u) {
        return prop;
    }
    const size_t max_k = std::min<size_t>({
        max_verify_depth, kSpecMaxDraftLen, remaining_tokens_including_current - 1u});
    if (max_k == 0u) {
        return prop;
    }
    prop = drafter.propose(max_k);
    if (prop.source == DraftSource::ToolTemplate && prop.count > 0u) {
        if (tool_hits_counter != nullptr) {
            ++(*tool_hits_counter);
        }
    }
    return prop;
}

// 纯 CPU 批量 MTP 投机校验 / 回滚 / 重生成草稿辅助结构与函数。
struct MtpBatchLaneCandidate {
    uint64_t request_id = 0;
    bool use_greedy = true;
    bool has_mtp_drafts = false;
    int num_drafts = 0;
    size_t remaining_tokens = 0;
    bool has_pending_tok = false;
    bool penalties_active = false;
};

// 将整组贪心普通逐词生成请求保持在一起，所有请求使用相同的可用 K，
// 防止吞吐选择器把状态冷或即将结束的请求拆出去。
// 校验器会在设备上回滚前先同步已提交前缀。
inline void align_mtp_greedy_candidates(std::span<MtpBatchLaneCandidate> lanes,
                                        const EngineConfig& cfg,
                                        size_t max_tokens,
                                        bool mixed_unified,
                                        bool custom_stops) noexcept {
    size_t greedy = 0;
    bool stochastic = false;
    size_t k = kMaxMtpDepth;
    for (const auto& c : lanes) {
        if (c.penalties_active) continue;
        if (!c.use_greedy) {
            stochastic = true;
            continue;
        }
        ++greedy;
        if (!c.has_pending_tok || !c.has_mtp_drafts || c.num_drafts <= 0 ||
            c.remaining_tokens <= 1u) {
            k = 0;
        } else {
            k = std::min({k, static_cast<size_t>(c.num_drafts), c.remaining_tokens - 1u});
        }
    }
    if (!greedy) return;
    if (mixed_unified && stochastic) {
        // 普通逐词生成对该组使用单一 logits 执行图。
        for (auto& c : lanes) c.has_mtp_drafts = false;
        return;
    }
    if (greedy == 1u) return;
    const size_t rows = select_decode_graph_bucket(greedy, cfg.cuda_graph_buckets);
    if (!cfg.enable_cuda_graphs || custom_stops || rows == 0 || rows > 8 ||
        rows > cfg.max_batch_size || max_tokens < 2u * rows) {
        k = 0;
    } else {
        k = std::min(k, std::min<size_t>(max_tokens, 32u) / rows - 1u);
    }
    for (auto& c : lanes) {
        if (c.use_greedy && !c.penalties_active) c.num_drafts = static_cast<int>(k);
    }
}

struct MtpBatchSelection {
    std::vector<size_t> verify_indices;   // up to max_mtp_batch lanes sharing uniform draft_len
    std::vector<size_t> fallback_indices; // lanes routed to Path B/C this step
    int draft_len = 0;                    // uniform K in [1, kMaxMtpDepth], 0 if none
};

struct MtpVerifyPartitionedSelection {
    std::vector<size_t> greedy_verify_indices;     // greedy, !penalties_active
    int greedy_draft_len = 0;
    std::vector<size_t> stochastic_verify_indices; // !greedy, !penalties_active
    int stochastic_draft_len = 0;
    std::vector<size_t> fallback_indices;          // penalties, no drafts, rem<=1, >cap
};

enum class DecodeRoute {
    GreedyGraph,
    StochasticGraph,
    Eager,
};

inline bool should_use_mtp_prefill(size_t mtp_depth,
                                   bool engine_mtp_enabled,
                                   bool penalties_active) noexcept {
    return mtp_depth > 0 && engine_mtp_enabled && !penalties_active;
}

inline bool should_batch_prefill_item(bool penalties_active,
                                      bool mtp_for_req,
                                      size_t num_tokens,
                                      size_t max_tokens) noexcept {
    return !penalties_active && !mtp_for_req && num_tokens > 0 && num_tokens <= max_tokens;
}

inline bool should_batch_mtp_prefill_item(bool penalties_active,
                                          bool mtp_for_req,
                                          bool is_last_prefill_chunk,
                                          size_t max_new_tokens,
                                          size_t num_tokens,
                                          size_t max_tokens) noexcept {
    return !penalties_active && mtp_for_req && is_last_prefill_chunk &&
           max_new_tokens > 0 && num_tokens > 0 && num_tokens <= max_tokens;
}

inline DecodeRoute classify_decode_route(bool enable_cuda_graphs,
                                         bool use_greedy,
                                         bool penalties_active,
                                         bool unify_mixed_temp_with_stochastic = false) noexcept {
    if (penalties_active || !enable_cuda_graphs) {
        return DecodeRoute::Eager;
    }
    if (use_greedy && !unify_mixed_temp_with_stochastic) {
        return DecodeRoute::GreedyGraph;
    }
    return DecodeRoute::StochasticGraph;
}

// Selects the highest-throughput uniform-K batch of greedy requests eligible for MTP verify.
// Picks K in {1..kMaxMtpDepth} maximizing count(lane_k >= K) * (K + 1) (ties prefer larger K).
// Routes lanes beyond max_mtp_batch, non-greedy, penalized, missing drafts, or remaining_tokens <= 1
// to fallback_indices.
MtpBatchSelection select_mtp_verify_batch(
    std::span<const MtpBatchLaneCandidate> candidates,
    size_t mtp_depth,
    size_t max_mtp_batch,
    size_t max_tokens_cap = kCudaBackendMaxPrefillChunk);

// Partitions decode candidates into separate greedy and stochastic penalty-free uniform-K
// MTP verify batches (so greedy B=1 fused argmax is never slowed down), routing penalized
// or ineligible lanes cleanly to fallback_indices.
MtpVerifyPartitionedSelection select_mtp_verify_lanes(
    std::span<const MtpBatchLaneCandidate> candidates,
    size_t mtp_depth,
    size_t max_mtp_batch,
    size_t max_tokens_cap = kCudaBackendMaxPrefillChunk);

struct MtpVerifyLaneDesc {
    int32_t pending_tok = 0;
    std::span<const int32_t> drafts{}; // length >= draft_len
    size_t start_pos = 0;
    StateSlotId state_slot = kInvalidStateSlot;
    std::span<const PageId> pages{};
    q4::PleTable::History ple_prior = q4::PleTable::initial;
};

struct MtpVerifyPack {
    std::vector<int64_t> token_ids;      // [steps, B] step-major
    std::vector<int64_t> positions;      // [steps, B] step-major
    std::vector<int32_t> positions_i32;  // [steps, B] step-major
    std::vector<int32_t> seq_ids;        // [steps, B] step-major
    std::vector<int32_t> visible_blocks; // [steps, B] step-major
    std::vector<int32_t> state_indices;  // [B]
    std::vector<int32_t> cu_seqlens_q;   // [B + 1] = {0, 1, ..., B}
    std::vector<int32_t> seq_lens;       // [B] = start_pos + K + 1
    std::vector<int32_t> block_table;    // [B, max_pages_used] zero-padded
    std::vector<uint8_t> has_initial_states; // [B] = 1
    std::vector<int32_t> draft_tokens;   // [B, K] seq-major
    std::vector<q4::PleTable::History> ple_priors;      // [B]
    std::vector<q4::PleTable::History> next_ple_priors; // [B]

    int32_t batch_size = 0;
    int32_t active_batch_size = 0;
    int32_t draft_len = 0;
    int32_t steps = 0;
    int32_t total_tokens = 0;
    int32_t max_pages_used = 1;
    int32_t max_visible_blocks = 1;

    void clear() noexcept {
        token_ids.clear();
        positions.clear();
        positions_i32.clear();
        seq_ids.clear();
        visible_blocks.clear();
        state_indices.clear();
        cu_seqlens_q.clear();
        seq_lens.clear();
        block_table.clear();
        has_initial_states.clear();
        draft_tokens.clear();
        ple_priors.clear();
        next_ple_priors.clear();
        batch_size = 0;
        active_batch_size = 0;
        draft_len = 0;
        steps = 0;
        total_tokens = 0;
        max_pages_used = 1;
        max_visible_blocks = 1;
    }
};

// Packs B sequences each with (pending_tok + K drafts) into step-major [K + 1, B_cap] layout.
// When target_batch_size > lanes.size(), tail lanes [B, B_cap) are padded cleanly using
// (pad_state_slot, pad_page_id) with has_initial_states == 0 for CUDA Graph bucket replay.
void pack_mtp_verify_step_major(std::span<const MtpVerifyLaneDesc> lanes,
                                size_t draft_len,
                                size_t max_pages_cap,
                                MtpVerifyPack& out,
                                size_t target_batch_size = 0,
                                StateSlotId pad_state_slot = kInvalidStateSlot,
                                PageId pad_page_id = kInvalidPage);

struct MixedMtpBatchPack {
    // Unified arrays: [0, M_d) step-major decode [K+1, B_d], [M_d, M_d + M_p) seq-major prefill.
    std::vector<int64_t> token_ids;             // [M]
    std::vector<int64_t> positions;             // [M]
    std::vector<int32_t> positions_i32;         // [M]
    std::vector<int32_t> seq_ids;               // [M]
    std::vector<int32_t> state_indices;         // [B]
    std::vector<int32_t> cu_seqlens_q;          // [B + 1]
    std::vector<int32_t> seq_lens;              // [B]
    std::vector<int32_t> visible_blocks;        // [M]
    std::vector<int32_t> block_table;           // [B, max_pages_used]
    std::vector<uint8_t> has_initial_states;    // [B]
    std::vector<int32_t> draft_tokens;          // [B_d, K] seq-major

    // Prefill-relative & selective-emission arrays.
    std::vector<int32_t> prefill_cu_seqlens_q;  // [B_p + 1]
    std::vector<int32_t> prefill_seq_ids;       // [M_p]
    std::vector<int32_t> prefill_chunk_offsets; // [B_p + 1]
    std::vector<int32_t> emit_token_indices;    // [M_d + num_prefill_emit]
    std::vector<int32_t> prefill_emit_to_lane;  // [num_prefill_emit] -> lane in prefill_seqs

    int32_t num_decode_seqs = 0;
    int32_t num_prefill_seqs = 0;
    int32_t num_seqs = 0;
    int32_t draft_len = 0;
    int32_t decode_steps = 0;
    int32_t decode_tokens = 0;
    int32_t prefill_tokens = 0;
    int32_t total_tokens = 0;
    int32_t max_prefill_seq_len = 0;
    int32_t prefill_total_chunks = 0;
    int32_t max_pages_used = 1;
    int32_t max_visible_blocks_decode = 1;
    int32_t max_visible_blocks_prefill = 1;
    int32_t num_emit_seqs = 0;
    int32_t num_prefill_emit = 0;
    bool use_chunked_cp_prefill = false;

    void clear() noexcept {
        token_ids.clear();
        positions.clear();
        positions_i32.clear();
        seq_ids.clear();
        state_indices.clear();
        cu_seqlens_q.clear();
        seq_lens.clear();
        visible_blocks.clear();
        block_table.clear();
        has_initial_states.clear();
        draft_tokens.clear();
        prefill_cu_seqlens_q.clear();
        prefill_seq_ids.clear();
        prefill_chunk_offsets.clear();
        emit_token_indices.clear();
        prefill_emit_to_lane.clear();
        num_decode_seqs = 0;
        num_prefill_seqs = 0;
        num_seqs = 0;
        draft_len = 0;
        decode_steps = 0;
        decode_tokens = 0;
        prefill_tokens = 0;
        total_tokens = 0;
        max_prefill_seq_len = 0;
        prefill_total_chunks = 0;
        max_pages_used = 1;
        max_visible_blocks_decode = 1;
        max_visible_blocks_prefill = 1;
        num_emit_seqs = 0;
        num_prefill_emit = 0;
        use_chunked_cp_prefill = false;
    }
};

// 纯 CPU 打包器：把按步优先排布的解码投机验证段 [0, M_d) 与按序列排布的
// B_p 个预填充段 [M_d, M_d + M_p) 合并，供 Q4Engine::forward_mixed_mtp 使用。
void pack_mixed_mtp_batch_inputs(std::span<const MtpVerifyLaneDesc> decode_lanes,
                                 size_t draft_len,
                                 std::span<const MixedPrefillSeqDesc> prefill_seqs,
                                 size_t max_pages_cap,
                                 MixedMtpBatchPack& out,
                                 size_t max_batch_cap = 0,
                                 size_t max_tokens_cap = 0);

struct MtpSyncLaneInput {
    size_t orig_lane = 0;
    int32_t accepted = 0;
    int32_t emitted_token = 0;
    bool finished = false;
    size_t next_decode_pos = 0; // already advanced by (accepted + 1)
    size_t remaining_after_commit = 0;
    StateSlotId state_slot = kInvalidStateSlot;
    std::span<const PageId> pages{};
    std::span<const int32_t> drafts{}; // length >= accepted
};

// 在提交后、重新生成草稿前评估单一同步组。
// 只要有新请求或高收益请求就会否决跳过草稿。使用请求级计数器，
// 这样新一批请求即使复用了槽位或编号，也会重新开始统计。
template <class SummaryAt>
inline bool should_skip_mtp_redraft(std::span<const MtpSyncLaneInput> lanes,
                                    int depth, bool stochastic,
                                    SummaryAt summary_at) noexcept {
    if (stochastic || depth != 3 || lanes.size() < 4 || lanes.size() > 8) return false;
    // 在 K=3 时，较大并发批每次校验大约需要多接受 1 个词元才划算。
    // 在盈亏平衡线下方保留余量，且至少经过 3 次完整校验后才允许跳过草稿。
    const size_t denominator = lanes.size() == 4 ? 4u : 3u;
    const size_t remaining = lanes.front().remaining_after_commit;
    for (const auto& lane : lanes) {
        if (lane.finished || lane.remaining_after_commit != remaining) return false;
        const auto& s = summary_at(lane.orig_lane);
        if (s.mtp_drafted_tokens < 9u ||
            s.mtp_accepted_tokens * denominator >= s.mtp_drafted_tokens) return false;
    }
    return true;
}

struct MtpSyncPack {
    std::vector<int64_t> draft_token_ids; // [total_tokens] shifted +1
    std::vector<int64_t> positions;       // [total_tokens] unshifted
    std::vector<int32_t> positions_i32;   // [total_tokens] unshifted
    std::vector<int32_t> seq_ids;         // [total_tokens]
    std::vector<int32_t> visible_blocks;  // [total_tokens]
    std::vector<int32_t> src_row_indices; // [total_tokens] into step-major [K+1, B_verify]
    std::vector<int32_t> state_indices;   // [num_seqs]
    std::vector<int32_t> cu_seqlens_q;    // [num_seqs + 1]
    std::vector<int32_t> seq_lens;        // [num_seqs]
    std::vector<int32_t> block_table;     // [num_seqs, max_pages_used]
    std::vector<size_t> orig_lanes;       // [num_seqs]
    std::vector<int> lane_next_k;         // [num_seqs] per-lane desired draft count in [1, K_max]

    int32_t num_seqs = 0;
    int32_t total_tokens = 0;
    int32_t max_pages_used = 1;
    int32_t max_visible_blocks = 1;
    int32_t draft_steps = 0;

    void clear() noexcept {
        draft_token_ids.clear();
        positions.clear();
        positions_i32.clear();
        seq_ids.clear();
        visible_blocks.clear();
        src_row_indices.clear();
        state_indices.clear();
        cu_seqlens_q.clear();
        seq_lens.clear();
        block_table.clear();
        orig_lanes.clear();
        lane_next_k.clear();
        num_seqs = 0;
        total_tokens = 0;
        max_pages_used = 1;
        max_visible_blocks = 1;
        draft_steps = 0;
    }
};

// Advance a lane's PLE prior strictly over the committed verify input tokens
// [pending_tok, d_0..d_{accepted-1}] (never rejected drafts).
inline q4::PleTable::History advance_ple_prior_for_accepted(
    q4::PleTable::History prior,
    std::span<const int64_t> verify_tokens_step_major,
    size_t verify_batch_size,
    size_t lane,
    size_t accepted_count) noexcept {
    const size_t n_commit = accepted_count + 1u;
    for (size_t i = 0; i < n_commit; ++i) {
        prior[0] = prior[1];
        prior[1] = verify_tokens_step_major[i * verify_batch_size + lane];
    }
    return prior;
}

// Packs continuing lanes after batched MTP verify into exact seq-major inputs for
// Q4Engine::mtp_sync_and_draft, mapping each accepted token back to its step-major
// multi-hidden row (i * verify_batch_size + orig_lane).
void pack_mtp_sync_from_verify(std::span<const MtpSyncLaneInput> lanes,
                               size_t verify_batch_size,
                               size_t mtp_depth,
                               size_t max_pages_cap,
                               MtpSyncPack& out);

// ============================================================================
// Mechanism A: Lossless Adaptive B=1 MTP Depth Controller (K in {1..configured_k})
// ============================================================================
struct MtpAdaptiveDepthConfig {
    float alpha = 0.25f;
    float drop_to_2_thresh = 0.26f;
    float drop_to_1_thresh = 0.16f;
    int zero_streak_to_2 = 3;
    int zero_streak_to_1 = 4;
    int step_up_streak_from_1 = 1;
    float initial_ewma = 0.65f;
    bool allow_downshift = true;

    static constexpr MtpAdaptiveDepthConfig for_stochastic() noexcept {
        return MtpAdaptiveDepthConfig{};
    }

    static constexpr MtpAdaptiveDepthConfig for_greedy() noexcept {
        // Reduce draft depth on low acceptance and use streaks to limit oscillation.
        MtpAdaptiveDepthConfig cfg{};
        cfg.drop_to_2_thresh = 0.42f;
        cfg.drop_to_1_thresh = 0.28f;
        cfg.zero_streak_to_2 = 2;
        cfg.zero_streak_to_1 = 3;
        cfg.step_up_streak_from_1 = 2;
        return cfg;
    }
};

class MtpAdaptiveDepthController {
public:
    explicit MtpAdaptiveDepthController(int configured_k = 0,
                                        MtpAdaptiveDepthConfig cfg = {}) noexcept
        : cfg_(cfg) {
        reset(configured_k);
    }

    void reset(int configured_k) noexcept {
        configured_k_ = configured_k < 0
                            ? 0
                            : (configured_k > static_cast<int>(kMaxMtpDepth)
                                   ? static_cast<int>(kMaxMtpDepth)
                                   : configured_k);
        current_k_ = configured_k_;
        ewma_accept_ = cfg_.initial_ewma;
        zero_streak_ = 0;
        full_streak_ = 0;
    }

    void reset(int configured_k, MtpAdaptiveDepthConfig cfg) noexcept {
        cfg_ = cfg;
        reset(configured_k);
    }

    void reset_for_mode(int configured_k, bool is_stochastic) noexcept {
        reset(configured_k,
              is_stochastic ? MtpAdaptiveDepthConfig::for_stochastic()
                            : MtpAdaptiveDepthConfig::for_greedy());
    }

    int configured_k() const noexcept { return configured_k_; }
    int current_k() const noexcept { return current_k_; }
    float ewma_accept() const noexcept { return ewma_accept_; }
    int zero_streak() const noexcept { return zero_streak_; }
    bool allow_downshift() const noexcept { return cfg_.allow_downshift; }

    // Update controller after an MTP-drafted verify cycle.
    // Returns the updated desired draft depth in [1, configured_k] (or 0 if configured_k == 0).
    int on_verify(int accepted, int drafted_k) noexcept {
        if (configured_k_ <= 1 || drafted_k <= 0) {
            current_k_ = configured_k_;
            return current_k_;
        }
        const int acc = accepted < 0 ? 0 : (accepted > drafted_k ? drafted_k : accepted);
        const float rate = static_cast<float>(acc) / static_cast<float>(drafted_k);
        ewma_accept_ = (1.0f - cfg_.alpha) * ewma_accept_ + cfg_.alpha * rate;
        if (acc == 0) {
            ++zero_streak_;
        } else {
            zero_streak_ = 0;
        }
        if (acc == drafted_k) {
            ++full_streak_;
        } else {
            full_streak_ = 0;
        }

        if (!cfg_.allow_downshift) {
            current_k_ = configured_k_;
            return current_k_;
        }

        if (acc == drafted_k) {
            const int need_streak =
                (current_k_ == 1 && cfg_.step_up_streak_from_1 > 1)
                    ? cfg_.step_up_streak_from_1
                    : 1;
            if (full_streak_ >= need_streak) {
                current_k_ = (current_k_ + 1 < configured_k_) ? (current_k_ + 1) : configured_k_;
                full_streak_ = 0;
            }
        } else if (ewma_accept_ < cfg_.drop_to_1_thresh ||
                   zero_streak_ >= cfg_.zero_streak_to_1) {
            current_k_ = 1;
        } else if (ewma_accept_ < cfg_.drop_to_2_thresh ||
                   zero_streak_ >= cfg_.zero_streak_to_2) {
            const int target_k = (configured_k_ < 2) ? configured_k_ : 2;
            if (target_k < current_k_) {
                current_k_ = target_k;
            }
        }
        return current_k_;
    }

    // Desired next draft length clamped to [0, min(configured_k, rem_after_pre - 1)].
    int next_draft_k(size_t rem_after_pre) const noexcept {
        if (configured_k_ <= 0 || rem_after_pre <= 1u) {
            return 0;
        }
        const size_t max_rem = rem_after_pre - 1u;
        const size_t want = static_cast<size_t>(current_k_ > 0 ? current_k_ : 1);
        const size_t clamped = std::min<size_t>({want, static_cast<size_t>(configured_k_), max_rem});
        return static_cast<int>(clamped);
    }

private:
    MtpAdaptiveDepthConfig cfg_{};
    int configured_k_ = 0;
    int current_k_ = 0;
    float ewma_accept_ = 0.75f;
    int zero_streak_ = 0;
    int full_streak_ = 0;
};

// ============================================================================
// Mechanism B: Lossless Context N-Gram Suffix Speculator (O(1) flat hash index)
// ============================================================================
class PromptHistoryNgramIndex {
public:
    static constexpr size_t kMaxHistoryTokens = 65536u;
    static constexpr size_t kInitialTableCapacity = 512u;
    static constexpr size_t kMaxProbeSteps = 8u;
    static constexpr int kDefaultCooldownOnReject = 2;

    PromptHistoryNgramIndex() = default;

    void clear() noexcept {
        tokens_.clear();
        indexed_len_ = 0;
        cooldown_ = 0;
        table4_.clear();
        table3_.clear();
        count4_ = 0;
        count3_ = 0;
    }

    // Reset history from prompt_ids (retaining up to the most recent kMaxHistoryTokens).
    void reset(std::span<const int32_t> prompt_ids) {
        tokens_.clear();
        indexed_len_ = 0;
        cooldown_ = 0;
        if (!table4_.empty()) {
            std::fill(table4_.begin(), table4_.end(), Entry{});
        }
        if (!table3_.empty()) {
            std::fill(table3_.begin(), table3_.end(), Entry{});
        }
        count4_ = 0;
        count3_ = 0;

        if (prompt_ids.empty()) {
            return;
        }
        const size_t start = prompt_ids.size() > kMaxHistoryTokens
                                 ? (prompt_ids.size() - kMaxHistoryTokens)
                                 : 0u;
        const size_t keep = prompt_ids.size() - start;
        tokens_.reserve(keep + 128u);
        tokens_.insert(tokens_.end(),
                       prompt_ids.begin() + static_cast<ptrdiff_t>(start),
                       prompt_ids.end());
    }

    void append(int32_t token_id) {
        if (tokens_.size() >= kMaxHistoryTokens) {
            return;
        }
        tokens_.push_back(token_id);
    }

    void append(std::span<const int32_t> toks) {
        for (int32_t t : toks) {
            if (tokens_.size() >= kMaxHistoryTokens) {
                break;
            }
            tokens_.push_back(t);
        }
    }

    bool can_propose() const noexcept { return cooldown_ == 0; }
    int cooldown() const noexcept { return cooldown_; }
    size_t size() const noexcept { return tokens_.size(); }

    void on_verify_result(int accepted) noexcept {
        if (accepted <= 0) {
            cooldown_ = kDefaultCooldownOnReject;
        } else {
            cooldown_ = 0;
        }
    }

    void tick_cooldown() noexcept {
        if (cooldown_ > 0) {
            --cooldown_;
        }
    }

    // Look up trailing N-gram strictly before the current tail:
    // - Always checks 4-gram (and verifies 5th token when min_gram_len >= 5) first.
    // - Falls back to 3-gram when min_gram_len <= 3.
    // If a match with at least min_len continuation tokens exists, writes L in [min_len, max_len]
    // draft tokens to out_drafts and returns L; otherwise returns 0.
    int propose(std::span<int32_t> out_drafts,
                int min_len = 3,
                int max_len = 5,
                int min_gram_len = 3) {
        if (cooldown_ > 0 || min_len < 1 || max_len < min_len ||
            out_drafts.size() < static_cast<size_t>(min_len)) {
            return 0;
        }
        const size_t n = tokens_.size();
        if (n >= kMaxHistoryTokens) {
            return 0;
        }
        const size_t clamped_min_gram =
            min_gram_len <= 3 ? 3u : (min_gram_len >= 5 ? 5u : 4u);
        if (n < clamped_min_gram + static_cast<size_t>(min_len)) {
            return 0;
        }
        // Lazily index all n-grams ending strictly before n (up to end_pos == n - 1).
        advance_index(n - 1u);

        const size_t cap_len = std::min<size_t>(static_cast<size_t>(max_len), out_drafts.size());
        const size_t min_l = static_cast<size_t>(min_len);

        // Prefer 5-gram / 4-gram match (indexed in flat table4_).
        if (n >= std::max<size_t>(4u, clamped_min_gram) + min_l && !table4_.empty()) {
            const size_t check_gram = (clamped_min_gram >= 5u) ? 5u : 4u;
            const uint32_t ep = find_best_match(table4_, 4u, check_gram, n, min_l);
            if (ep > 0u) {
                const size_t avail = n - static_cast<size_t>(ep);
                const size_t L = std::min(avail, cap_len);
                for (size_t i = 0; i < L; ++i) {
                    out_drafts[i] = tokens_[static_cast<size_t>(ep) + i];
                }
                return static_cast<int>(L);
            }
        }
        if (clamped_min_gram <= 3u && !table3_.empty()) {
            const uint32_t ep = find_best_match(table3_, 3u, 3u, n, min_l);
            if (ep > 0u) {
                const size_t avail = n - static_cast<size_t>(ep);
                const size_t L = std::min(avail, cap_len);
                for (size_t i = 0; i < L; ++i) {
                    out_drafts[i] = tokens_[static_cast<size_t>(ep) + i];
                }
                return static_cast<int>(L);
            }
        }
        return 0;
    }

private:
    struct Entry {
        uint64_t hash = 0;
        uint32_t end_pos = 0;      // 1-based end index (0 == empty)
        uint32_t prev_end_pos = 0; // second most recent end index
    };

    static uint64_t mix64(uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    static uint64_t hash_ngram3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t h = mix64(static_cast<uint64_t>(static_cast<uint32_t>(a)) + 0x9e3779b97f4a7c15ULL);
        h = mix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xd6e8feb86659fd93ULL));
        h = mix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0xa5a3564e27f8862dULL));
        return h;
    }

    static uint64_t hash_ngram4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t h = hash_ngram3(a, b, c);
        h = mix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0x517cc1b727220a95ULL));
        return h;
    }

    void ensure_capacity(std::vector<Entry>& tbl, size_t& count, size_t min_needed) {
        if (tbl.empty()) {
            size_t cap = kInitialTableCapacity;
            while (cap < min_needed * 2u) {
                cap <<= 1;
            }
            tbl.assign(cap, Entry{});
            return;
        }
        if ((count + 1u) * 2u <= tbl.size()) {
            return;
        }
        const size_t new_cap = tbl.size() * 2u;
        std::vector<Entry> next(new_cap);
        const size_t mask = new_cap - 1u;
        for (const Entry& e : tbl) {
            if (e.end_pos == 0u) continue;
            size_t idx = static_cast<size_t>(e.hash) & mask;
            for (size_t p = 0; p < new_cap; ++p) {
                if (next[idx].end_pos == 0u) {
                    next[idx] = e;
                    break;
                }
                idx = (idx + 1u) & mask;
            }
        }
        tbl.swap(next);
    }

    void insert_entry(std::vector<Entry>& tbl, size_t& count, uint64_t h, uint32_t ep) {
        ensure_capacity(tbl, count, count + 1u);
        const size_t mask = tbl.size() - 1u;
        size_t idx = static_cast<size_t>(h) & mask;
        for (size_t p = 0; p < kMaxProbeSteps; ++p) {
            Entry& e = tbl[idx];
            if (e.end_pos == 0u) {
                e.hash = h;
                e.end_pos = ep;
                e.prev_end_pos = 0u;
                ++count;
                return;
            }
            if (e.hash == h) {
                if (e.end_pos != ep) {
                    e.prev_end_pos = e.end_pos;
                    e.end_pos = ep;
                }
                return;
            }
            idx = (idx + 1u) & mask;
        }
        // Bounded-probe replacement at home bucket (recency-biased O(1) guarantee).
        Entry& home = tbl[static_cast<size_t>(h) & mask];
        home.hash = h;
        home.end_pos = ep;
        home.prev_end_pos = 0u;
    }

    void advance_index(size_t target_end) {
        if (target_end <= indexed_len_) {
            return;
        }
        if (table3_.empty() && target_end >= 3u) {
            ensure_capacity(table3_, count3_, target_end);
        }
        if (table4_.empty() && target_end >= 4u) {
            ensure_capacity(table4_, count4_, target_end);
        }
        for (size_t ep = indexed_len_ + 1u; ep <= target_end; ++ep) {
            if (ep >= 3u) {
                const uint64_t h3 =
                    hash_ngram3(tokens_[ep - 3u], tokens_[ep - 2u], tokens_[ep - 1u]);
                insert_entry(table3_, count3_, h3, static_cast<uint32_t>(ep));
            }
            if (ep >= 4u) {
                const uint64_t h4 = hash_ngram4(
                    tokens_[ep - 4u], tokens_[ep - 3u], tokens_[ep - 2u], tokens_[ep - 1u]);
                insert_entry(table4_, count4_, h4, static_cast<uint32_t>(ep));
            }
        }
        indexed_len_ = target_end;
    }

    bool matches_exact(uint32_t ep, size_t gram_len, size_t n, size_t min_len) const noexcept {
        if (ep < gram_len || static_cast<size_t>(ep) + min_len > n) {
            return false;
        }
        const size_t base = static_cast<size_t>(ep) - gram_len;
        const size_t tail = n - gram_len;
        for (size_t i = 0; i < gram_len; ++i) {
            if (tokens_[base + i] != tokens_[tail + i]) {
                return false;
            }
        }
        return true;
    }

    uint32_t find_best_match(const std::vector<Entry>& tbl,
                             size_t hash_gram_len,
                             size_t verify_gram_len,
                             size_t n,
                             size_t min_len) const noexcept {
        const uint64_t h = (hash_gram_len == 4u)
                               ? hash_ngram4(tokens_[n - 4u], tokens_[n - 3u],
                                             tokens_[n - 2u], tokens_[n - 1u])
                               : hash_ngram3(tokens_[n - 3u], tokens_[n - 2u], tokens_[n - 1u]);
        const size_t mask = tbl.size() - 1u;
        size_t idx = static_cast<size_t>(h) & mask;
        for (size_t p = 0; p < kMaxProbeSteps; ++p) {
            const Entry& e = tbl[idx];
            if (e.end_pos == 0u) {
                return 0u;
            }
            if (e.hash == h) {
                if (matches_exact(e.end_pos, verify_gram_len, n, min_len)) {
                    return e.end_pos;
                }
                if (e.prev_end_pos != 0u &&
                    matches_exact(e.prev_end_pos, verify_gram_len, n, min_len)) {
                    return e.prev_end_pos;
                }
            }
            idx = (idx + 1u) & mask;
        }
        return 0u;
    }

    std::vector<int32_t> tokens_;
    size_t indexed_len_ = 0;
    int cooldown_ = 0;
    std::vector<Entry> table4_;
    std::vector<Entry> table3_;
    size_t count4_ = 0;
    size_t count3_ = 0;
};

// ============================================================================
// DFlash2 Pure-CPU Helpers: Prefix-Cache KV Ring Reuse, Gating, & Adaptive Controller
// ============================================================================
inline constexpr size_t kBackendDFlash2SlidingWindow = 2048u;
inline constexpr int kBackendDFlash2MaxBlockSize = 8;
inline constexpr int kBackendDFlash2MaxFastTopK = 64;

// Pure-CPU parser for Q4_AR_VIS_TIER environment variable:
//   0 ("0"/"off"/"false"): disable visibility tiering
//   1 (default / unset / "1"): short-vs-full 2-tier visibility
//   2 ("2"): enable intermediate visibility tiers as well
inline int parse_ar_vis_tier_mode(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 1;
    const std::string_view sv(v);
    if (sv == "0" || sv == "off" || sv == "false") return 0;
    if (sv == "2") return 2;
    return 1;
}

struct DFlashKvMeta {
    size_t kv_len = 0;
    size_t valid_start = 0;
};

// Pure-CPU resolver for Draft KV sliding-window ring reuse on prefix cache hits
// (ExactResidentTail or CheckpointStateHit).
// If the state slot's stored kv_len >= matched_tokens and (kv_len - matched_tokens) < window,
// the 2048-entry circular Draft KV ring still retains intact context before matched_tokens
// (accounting for any wrapped positions overwritten by [matched_tokens, kv_len)).
inline DFlashKvMeta resolve_dflash_prefix_kv_meta(
    PrefixMatchKind match_kind,
    size_t matched_tokens,
    std::optional<DFlashKvMeta> slot_meta,
    size_t sliding_window = kBackendDFlash2SlidingWindow) noexcept {
    if (matched_tokens == 0u) {
        return {0u, 0u};
    }
    const bool reusable_kind =
        (match_kind == PrefixMatchKind::ExactResidentTail ||
         match_kind == PrefixMatchKind::CheckpointStateHit);
    if (!reusable_kind || !slot_meta.has_value() || sliding_window == 0u) {
        return {matched_tokens, matched_tokens};
    }
    if (slot_meta->kv_len >= matched_tokens &&
        (slot_meta->kv_len - matched_tokens) < sliding_window) {
        const size_t ring_floor =
            (slot_meta->kv_len > sliding_window) ? (slot_meta->kv_len - sliding_window) : 0u;
        const size_t valid_start =
            std::min(std::max(slot_meta->valid_start, ring_floor), matched_tokens);
        return {matched_tokens, valid_start};
    }
    return {matched_tokens, matched_tokens};
}

// Pure-CPU DFlash2 sampling eligibility guard:
// Routes penalized requests and stochastic requests with top_k <= 0 or top_k > 64 cleanly
// to regular decode so they never hit the slow CPU full-vocab sort path in DFlash2 verify.
inline bool is_dflash_sampling_eligible(bool use_greedy,
                                        float temperature,
                                        int top_k,
                                        bool penalties_active = false) noexcept {
    if (penalties_active) {
        return false;
    }
    if (!use_greedy && temperature > 0.0f && (top_k <= 0 || top_k > kBackendDFlash2MaxFastTopK)) {
        return false;
    }
    return true;
}

enum class DFlashPrefillBatchMode {
    Disabled,          // DFlash2 not enabled
    SkipDraftKv,       // B > df_max_b: batch prefill with out_dflash_aux = nullptr (0 overhead)
    CaptureAndCommit,  // Packed aux rows fit in the draft KV staging buffer.
    FallbackSingleSeq, // Window overflow or stochastic batch capture disabled.
};

inline DFlashPrefillBatchMode select_dflash_prefill_batch_mode(
    bool dflash_hw_enabled,
    size_t active_batch_size,
    size_t dflash_max_batch_size,
    size_t total_prefill_tokens,
    bool any_stochastic_emit,
    size_t sliding_window = kBackendDFlash2SlidingWindow,
    bool batch_stochastic = false) noexcept {
    if (!dflash_hw_enabled) {
        return DFlashPrefillBatchMode::Disabled;
    }
    if (active_batch_size > dflash_max_batch_size) {
        return DFlashPrefillBatchMode::SkipDraftKv;
    }
    if (total_prefill_tokens > 0u && total_prefill_tokens <= sliding_window &&
        (!any_stochastic_emit || batch_stochastic)) {
        return DFlashPrefillBatchMode::CaptureAndCommit;
    }
    return DFlashPrefillBatchMode::FallbackSingleSeq;
}

// Selectors use a packed [neural_lanes, K] array. Hybrid matches have no
// neural row and greedy rows must not advance the request RNG.
struct DFlashDraftSampling {
    std::array<float, kEngineDFlash2MaxVerifyBatch> temperatures{};
    std::array<float, kEngineDFlash2MaxVerifyBatch> top_ps{};
    std::array<double, kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen> uniforms{};
    bool greedy = true;

    void set_lane(size_t lane, size_t k, bool use_greedy, float temperature,
                  float top_p, RequestRng& rng) noexcept {
        temperatures[lane] = use_greedy ? 0.0f : temperature;
        top_ps[lane] = use_greedy ? 1.0f : top_p;
        if (!use_greedy) {
            greedy = false;
            for (size_t i = 0; i < k; ++i) {
                uniforms[lane * k + i] = rng.next_uniform();
            }
        }
    }
};

// Initial DFlash2 block size before adaptive steps:
// B <= 1 uses cfg_blk; B >= 2 caps at min(cfg_blk, 4) unless allow_b2_blk8 && B == 2.
inline int select_dflash_initial_block_size(int cfg_blk,
                                            size_t active_batch_size,
                                            bool allow_b2_blk8 = false) noexcept {
    if (cfg_blk < 2) {
        return 0;
    }
    if (active_batch_size <= 1u) {
        return cfg_blk;
    }
    if (allow_b2_blk8 && active_batch_size == 2u) {
        return cfg_blk;
    }
    return std::min(cfg_blk, 4);
}

// Re-enables mixed_batch when DFlash2 is disabled, active batch > df_max_b,
// or no decode lane currently holds active DFlash2 drafts.
inline bool allow_mixed_batch_with_dflash(bool dflash_enabled,
                                          size_t active_batch_size,
                                          size_t dflash_max_batch_size,
                                          bool any_decode_has_dflash_drafts) noexcept {
    if (!dflash_enabled) {
        return true;
    }
    return active_batch_size > dflash_max_batch_size || !any_decode_has_dflash_drafts;
}

// 纯 CPU 辅助函数：为混合批合并传输（主机到设备）的锁页连续缓冲区计算
// 256 字节对齐的最大容量（把 14-15 次独立的 cudaMemcpyAsync 合并为 1 次）。
inline size_t round_up_slab_256(size_t n) noexcept {
    return (n + 255u) & ~size_t{255u};
}

inline size_t compute_mixed_h2d_slab_bytes(size_t max_tokens,
                                           size_t max_batch,
                                           size_t max_pages,
                                           size_t mtp_max_verify_drafts = 0u) noexcept {
    const size_t b = std::max<size_t>(2u, max_batch);
    const size_t t = std::max<size_t>(1u, max_tokens);
    size_t total = 0u;
    total += round_up_slab_256(t * sizeof(int64_t));          // token_ids
    total += round_up_slab_256(t * sizeof(int64_t));          // positions
    total += round_up_slab_256(t * sizeof(int32_t));          // positions_i32
    total += round_up_slab_256(t * sizeof(int32_t));          // seq_ids
    total += round_up_slab_256(b * sizeof(int32_t));          // state_indices
    total += round_up_slab_256((b + 1u) * sizeof(int32_t));   // cu_seqlens_q
    total += round_up_slab_256((b + 1u) * sizeof(int32_t));   // chunk_offsets
    total += round_up_slab_256((b + 1u) * sizeof(int32_t));   // prefill_cu_seqlens_q
    total += round_up_slab_256(t * sizeof(int32_t));          // prefill_seq_ids
    total += round_up_slab_256(t * sizeof(int32_t));          // emit_token_indices
    total += round_up_slab_256(b * sizeof(int32_t));          // seq_lens
    total += round_up_slab_256(t * sizeof(int32_t));          // visible_blocks
    total += round_up_slab_256(b * max_pages * sizeof(int32_t)); // block_table
    total += round_up_slab_256(b * sizeof(uint8_t));          // has_initial_states
    if (mtp_max_verify_drafts > 0u) {
        total += round_up_slab_256(mtp_max_verify_drafts * sizeof(int32_t)); // mtp_verify_drafts
    }
    return total;
}

// Pure-CPU DFlash2 HybridSpecDrafter match selector:
// Returns chosen block size (target_blk, 4, or 0 if no exact match qualifies to skip neural draft).
inline int select_dflash_hybrid_spec_block_size(int target_blk,
                                                  size_t matched_count,
                                                  bool allow_downsize_to_4) noexcept {
    if (target_blk < 2) return 0;
    const size_t target_k = static_cast<size_t>(target_blk - 1);
    if (matched_count >= target_k) {
        return target_blk;
    }
    if (allow_downsize_to_4 && target_blk > 4 && matched_count >= 3u) {
        return 4;
    }
    return 0;
}

// Pure-CPU policy for whether a regular decode fallback pass (Path B1/B2/C) should
// commit its aux hidden states into DFlash2 Draft KV via dflash_commit_decode_fallback_kv.
// - Commits for B <= 8, or whenever any lane in a sub-batch (pad <= 16) has commit_to_cache
//   or rem == 1 (keeping multi-turn prefix cache & bypass probes warm).
// - 对于无缓存的纯 B > 8 并发批直接跳过（零开销）。
inline bool should_warm_dflash_fallback_decode(bool dflash_hw_enabled,
                                               size_t total_decode_batch_size,
                                               size_t sub_batch_pad_size,
                                               bool any_commit_to_cache,
                                               bool any_rem_is_one) noexcept {
    if (!dflash_hw_enabled || sub_batch_pad_size == 0u || sub_batch_pad_size > 16u) {
        return false;
    }
    return total_decode_batch_size <= 8u || any_commit_to_cache || any_rem_is_one;
}

enum class DFlashStochBatchGateMode : uint8_t {
    Legacy = 0,
    IncludeB3 = 1,
};

inline DFlashStochBatchGateMode parse_dflash_stoch_gate_mode(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') {
        return DFlashStochBatchGateMode::IncludeB3;
    }
    const std::string_view sv(v);
    if (sv == "legacy" || sv == "0") {
        return DFlashStochBatchGateMode::Legacy;
    }
    // Retired cost-aware aliases ("cost", "cost_aware", "2") and unknown strings
    // fall back to IncludeB3 (the default).
    return DFlashStochBatchGateMode::IncludeB3;
}

inline const char* dflash_stoch_gate_mode_name(DFlashStochBatchGateMode mode) noexcept {
    switch (mode) {
        case DFlashStochBatchGateMode::Legacy: return "legacy";
        case DFlashStochBatchGateMode::IncludeB3: return "b3";
    }
    return "b3";
}

struct DFlashAdaptiveConfig {
    float alpha = 0.35f;               // EWMA smoothing factor for accepted drafts per step
    float initial_ewma = 3.0f;         // optimistic initial EWMA (AL = 4.0)
    int warmup_steps = 2;              // verify steps before stepping down / bypassing
    float down_to_4_thresh = 1.50f;    // EWMA accepted < 1.50 (AL < 2.50) -> 8 -> 4
    float bypass_ewma_thresh = 0.45f;  // B=1 threshold: EWMA < 0.45 (AL < 1.45) ...
    float bypass_exp_acc_thresh = 1.15f; // ... AND calibrated expected_accept < 1.15 -> bypass
    float up_to_8_thresh = 2.15f;      // EWMA accepted >= 2.15 while at blk=4 -> 4 -> 8
    float up_to_8_exp_acc_thresh = 2.10f; // calibrated expected_accept >= 2.10 while at blk=4 -> 4 -> 8
    int up_to_8_full_streak = 2;       // 2 consecutive 3/3 accepts at blk=4 -> 4 -> 8
    int probe_interval = 8;            // regular decode steps in bypass before probing blk=4
    float batch_min_mean_al = 1.75f;   // B in 3..4: mean rolling AL < 1.75 -> regular decode
    float batch_b2_min_mean_al = 1.80f; // B == 2: tighter guard to avoid prose-tail slowdown
    float batch_b5_8_min_mean_al = 1.90f; // B in 5..8: higher break-even AL vs regular decode
    float batch_keep_exp_acc_thresh = 1.80f; // B in 2..8: keep DFlash2 if any lane cal_exp >= 1.80
    // Per-request EMA calibration for drafter expected_accept (actual / predicted).
    float cal_alpha = 0.30f;           // EMA update factor for ratio = actual / predicted
    float cal_min_ratio = 0.15f;       // lower clamp (prevents overconfident prose vetoing bypass)
    float cal_max_ratio = 1.50f;       // upper clamp (prevents runaway inflation)

    // Stochastic batch-level fallback gate controls (Q4_DFLASH_STOCH_GATE_MODE / MIN_B).
    DFlashStochBatchGateMode stoch_gate_mode = DFlashStochBatchGateMode::IncludeB3;
    size_t stoch_gate_min_batch = 3;    // 3 in IncludeB3 (default); 4 in Legacy; override [2, 8]
    bool stoch_gate_min_batch_explicit = false;
};

inline DFlashAdaptiveConfig parse_dflash_adaptive_config(
    const char* probe_interval_env,
    const char* gate_mode_env,
    const char* gate_min_b_env) noexcept {
    DFlashAdaptiveConfig cfg{};
    if (probe_interval_env != nullptr && probe_interval_env[0] != '\0') {
        const int parsed = std::atoi(probe_interval_env);
        if (parsed >= 1 && parsed <= 1024) {
            cfg.probe_interval = parsed;
        }
    }
    cfg.stoch_gate_mode = parse_dflash_stoch_gate_mode(gate_mode_env);
    cfg.stoch_gate_min_batch =
        (cfg.stoch_gate_mode == DFlashStochBatchGateMode::Legacy) ? 4u : 3u;
    if (gate_min_b_env != nullptr && gate_min_b_env[0] != '\0') {
        const int parsed = std::atoi(gate_min_b_env);
        if (parsed >= 2 && parsed <= 8) {
            cfg.stoch_gate_min_batch = static_cast<size_t>(parsed);
            cfg.stoch_gate_min_batch_explicit = true;
        }
    }
    return cfg;
}

struct RaggedBatchPlan {
    bool all_bypass = false;       // 所有请求都在跳过草稿状态 -> 走普通逐词生成固化执行图。
    bool is_uniform = false;       // all lanes share same blk >= 2 (may use uniform batch graph)
    int uniform_blk = 0;           // valid when is_uniform
    int total_tokens = 0;          // sum(lane_blk[0..B-1])
    std::array<int, 8> lane_blk{}; // per-lane blk_b in {1, 2, 4, 8}
};

// Pure-CPU adaptive DFlash2 block-size controller (8 -> 4 -> 0 -> probe -> 4 -> 8)
// with per-request EWMA of accepted drafts, EMA-calibrated expected_accept confidence signal,
// hysteresis, transition prediction (to skip wasted async drafts), and B=2..8 batch routing.
class DFlashAdaptiveController {
public:
    using RaggedBatchPlan = q4::engine::RaggedBatchPlan;
    explicit DFlashAdaptiveController(int cfg_blk = 0,
                                      DFlashAdaptiveConfig cfg = {}) noexcept
        : cfg_(cfg) {
        reset(cfg_blk);
    }

    void reset(int cfg_blk) noexcept {
        cfg_blk_ = (cfg_blk < 2)
                       ? 0
                       : (cfg_blk > kBackendDFlash2MaxBlockSize ? kBackendDFlash2MaxBlockSize
                                                                : cfg_blk);
        active_blk_ = cfg_blk_;
        ewma_accepted_ = cfg_.initial_ewma;
        last_calibrated_exp_accept_ = -1.0f;
        exp_cal_ratio_ = 1.0f;
        verify_steps_ = 0;
        bypass_steps_ = 0;
        full_blk4_streak_ = 0;
        probing_ = false;
    }

    void reset(int cfg_blk, DFlashAdaptiveConfig cfg) noexcept {
        cfg_ = cfg;
        reset(cfg_blk);
    }

    int configured_block_size() const noexcept { return cfg_blk_; }
    int active_block_size() const noexcept {
        if (cfg_blk_ < 2) return 0;
        if (active_blk_ == 0 && probing_) {
            return std::min(cfg_blk_, 4);
        }
        return active_blk_;
    }
    bool in_bypass() const noexcept { return cfg_blk_ >= 2 && active_blk_ == 0 && !probing_; }
    bool is_probing() const noexcept { return probing_; }
    bool is_last_bypass_step() const noexcept {
        return in_bypass() && cfg_.probe_interval > 0 &&
               bypass_steps_ + 1 >= cfg_.probe_interval;
    }
    float ewma_accepted() const noexcept { return ewma_accepted_; }
    float rolling_al() const noexcept { return ewma_accepted_ + 1.0f; }
    float calibrated_expected_accept() const noexcept { return last_calibrated_exp_accept_; }
    float exp_cal_ratio() const noexcept { return exp_cal_ratio_; }
    int verify_steps() const noexcept { return verify_steps_; }
    int bypass_steps() const noexcept { return bypass_steps_; }

    // A synchronized probe pays for all lanes, but advances by the shortest
    // accepted prefix. Retry after the configured number of full blocks.
    size_t synchronized_probe_delay() const noexcept {
        if (cfg_blk_ < 2 || cfg_.probe_interval < 1) return 0;
        return static_cast<size_t>(cfg_blk_) * static_cast<size_t>(cfg_.probe_interval);
    }

    size_t initial_synchronized_delay(size_t lanes, int drafts, float expected) const noexcept {
        if (lanes < 2 || drafts < 1 || verify_steps_ != 0 || !(expected >= 0.0f)) return 0;
        const float threshold = (lanes == 2 || drafts <= 3) ? 1.80f : 2.40f;
        return expected < std::min(threshold, static_cast<float>(drafts))
                   ? synchronized_probe_delay() : 0;
    }

    // The initial EWMA can mask two very short common prefixes.
    bool slow_synchronized_start(size_t accepted_total) const noexcept {
        return verify_steps_ == 2 && accepted_total <= 1;
    }

    // True when the upcoming verify step is on a probe or near a block-size transition
    // boundary (8->4, 4->0, or 4->8), so launching an async draft for the *current*
    // block size before verify resolves risks wasting a neural draft.
    bool may_transition_block_size() const noexcept {
        if (cfg_blk_ < 2) return false;
        if (probing_) return true;
        if (verify_steps_ + 1 < cfg_.warmup_steps) return false;
        if (active_blk_ > 4) {
            return ewma_accepted_ < cfg_.down_to_4_thresh + 0.40f;
        }
        if (active_blk_ > 0 && active_blk_ <= 4) {
            const bool near_bypass = ewma_accepted_ < cfg_.bypass_ewma_thresh + 0.40f;
            const bool near_promote =
                (cfg_blk_ > 4) &&
                (full_blk4_streak_ >= std::max(1, cfg_.up_to_8_full_streak - 1) ||
                 ewma_accepted_ >= cfg_.up_to_8_thresh - 0.35f);
            return near_bypass || near_promote;
        }
        return false;
    }

    // Update controller after a DFlash2 verify step (or probe verify step).
    // expected_accept: drafter expected accepted drafts (< 0 if unavailable -> treated as 0).
    int on_verify(int accepted, int drafted_k, float expected_accept = -1.0f) noexcept {
        if (cfg_blk_ < 2 || drafted_k <= 0) {
            active_blk_ = 0;
            full_blk4_streak_ = 0;
            probing_ = false;
            return 0;
        }
        const int acc = accepted < 0 ? 0 : (accepted > drafted_k ? drafted_k : accepted);
        ewma_accepted_ =
            (1.0f - cfg_.alpha) * ewma_accepted_ + cfg_.alpha * static_cast<float>(acc);
        ++verify_steps_;
        float eff_cal_exp = 0.0f;
        if (expected_accept >= 0.0f) {
            if (expected_accept > 0.05f) {
                const float raw_ratio =
                    std::clamp(static_cast<float>(acc) / expected_accept, 0.0f, 2.0f);
                exp_cal_ratio_ = std::clamp(
                    (1.0f - cfg_.cal_alpha) * exp_cal_ratio_ + cfg_.cal_alpha * raw_ratio,
                    cfg_.cal_min_ratio, cfg_.cal_max_ratio);
            }
            eff_cal_exp = expected_accept * exp_cal_ratio_;
            last_calibrated_exp_accept_ = eff_cal_exp;
        } else {
            last_calibrated_exp_accept_ = -1.0f;
        }

        // 同批调度的请求可能在定时器到期前就完成了校验。它真实的接受数本身就是
        // 一次探测结果，并结束连续普通逐词生成的计数。
        bypass_steps_ = 0;
        if (probing_ || active_blk_ == 0) {
            probing_ = false;
            if (active_blk_ == 0) {
                if (acc >= 2 || ewma_accepted_ >= cfg_.bypass_ewma_thresh ||
                    eff_cal_exp >= cfg_.bypass_exp_acc_thresh) {
                    if (acc >= 2 && ewma_accepted_ < cfg_.bypass_ewma_thresh) {
                        ewma_accepted_ = cfg_.bypass_ewma_thresh;
                    }
                    active_blk_ = std::min(cfg_blk_, 4);
                    full_blk4_streak_ = (drafted_k >= 3 && acc == 3) ? 1 : 0;
                    if (cfg_blk_ > 4 && ewma_accepted_ >= cfg_.up_to_8_thresh) {
                        active_blk_ = cfg_blk_;
                        full_blk4_streak_ = 0;
                    }
                    return active_blk_;
                }
                active_blk_ = 0;
                full_blk4_streak_ = 0;
                return 0;
            }
        }

        if (active_blk_ > 0 && active_blk_ <= 4 && drafted_k >= 3 && acc == 3) {
            ++full_blk4_streak_;
        } else {
            full_blk4_streak_ = 0;
        }

        if (verify_steps_ >= cfg_.warmup_steps) {
            if (ewma_accepted_ < cfg_.bypass_ewma_thresh &&
                eff_cal_exp < cfg_.bypass_exp_acc_thresh) {
                active_blk_ = 0;
                bypass_steps_ = 0;
                full_blk4_streak_ = 0;
                probing_ = false;
                return 0;
            }
            if (active_blk_ > 4 && ewma_accepted_ < cfg_.down_to_4_thresh) {
                active_blk_ = 4;
                full_blk4_streak_ = 0;
            } else if (active_blk_ > 0 && active_blk_ <= 4 && cfg_blk_ > 4 &&
                       (ewma_accepted_ >= cfg_.up_to_8_thresh ||
                        full_blk4_streak_ >= cfg_.up_to_8_full_streak ||
                        eff_cal_exp >= cfg_.up_to_8_exp_acc_thresh)) {
                active_blk_ = cfg_blk_;
                full_blk4_streak_ = 0;
            }
        }
        return active_blk_;
    }

    // Advance bypass counter on a regular decode step; arms a blk=4 probe every probe_interval.
    void on_bypass_step() noexcept {
        if (cfg_blk_ < 2) return;
        ++bypass_steps_;
        if (bypass_steps_ >= cfg_.probe_interval) {
            probing_ = true;
        }
    }

    // Batch-level block size routing for B in 1..8:
    // - B == 1: delegates to lanes[0]->active_block_size().
    // - B in 2..8: caps block_size at min(cfg_blk, 4). Uses cost-aware minimum mean rolling AL:
    //   1.80 (B=2), 1.75 (B=3..4), 1.90 (B=5..8). Checks calibrated expected_accept (not raw!)
    //   so overconfident prose never vetoes bypass.
    static int select_batch_block_size(
        int cfg_blk,
        std::span<const DFlashAdaptiveController* const> lanes,
        const DFlashAdaptiveConfig& cfg = {}) noexcept {
        if (cfg_blk < 2 || lanes.empty()) {
            return 0;
        }
        const size_t n = lanes.size();
        if (n == 1u) {
            return lanes[0]->active_block_size();
        }
        const int batch_blk = std::min(cfg_blk, 4);
        const float min_mean_al = (n == 2u) ? cfg.batch_b2_min_mean_al
                                            : (n >= 5u ? cfg.batch_b5_8_min_mean_al
                                                       : cfg.batch_min_mean_al);
        float sum_al = 0.0f;
        bool any_warmed = false;
        bool any_probing = false;
        bool any_high_exp = false;
        for (const DFlashAdaptiveController* c : lanes) {
            sum_al += c->rolling_al();
            if (c->verify_steps() >= cfg.warmup_steps) {
                any_warmed = true;
            }
            if (c->is_probing()) {
                any_probing = true;
            }
            if (c->calibrated_expected_accept() >= cfg.batch_keep_exp_acc_thresh) {
                any_high_exp = true;
            }
        }
        const float mean_al = sum_al / static_cast<float>(n);
        if (any_warmed && mean_al < min_mean_al && !any_probing && !any_high_exp) {
            return 0;
        }
        return batch_blk;
    }

    // Per-lane variable block-size selector for ragged DFlash2 verify (Q4_DFLASH_RAGGED_KB=1).
    // Maps active/probing/bypass lanes independently to lane_blk[i] in {1, 2, 4, 8},
    // caps sum(lane_blk) <= max_total_tokens by demoting lowest rolling_al() lanes
    // (8 -> 4 first, then 4 -> 2), and flags all_bypass / is_uniform for fast-path routing.
    static RaggedBatchPlan select_ragged_lane_block_sizes(
        int cfg_blk,
        std::span<const DFlashAdaptiveController* const> lanes,
        int max_total_tokens = 32) noexcept {
        RaggedBatchPlan plan{};
        if (cfg_blk < 2 || lanes.empty()) {
            plan.all_bypass = true;
            return plan;
        }
        const int clamped_cfg =
            cfg_blk > kBackendDFlash2MaxBlockSize ? kBackendDFlash2MaxBlockSize : cfg_blk;
        const size_t n = std::min<size_t>(lanes.size(), plan.lane_blk.size());
        bool any_spec = false;
        int sum = 0;
        for (size_t i = 0; i < n; ++i) {
            const int act = (lanes[i] != nullptr) ? lanes[i]->active_block_size() : 0;
            const int blk = (act < 2) ? 1 : std::min(clamped_cfg, act);
            plan.lane_blk[i] = blk;
            if (blk >= 2) {
                any_spec = true;
            }
            sum += blk;
        }
        if (!any_spec) {
            plan.all_bypass = true;
            plan.total_tokens = sum;
            return plan;
        }

        // Co-scheduled marginal break-even: when another lane is already paying the fixed
        // dense/lm_head/draft cost of a speculative batch step, keeping bypassed lanes
        // with non-zero acceptance (ewma >= 0.05) at blk=4 (demoting 4->2->1 first if
        // max_total_tokens is tight) prevents straggler starvation while letting high-AL lanes
        // run at blk=8 in the exact same forward pass. Truly 0%-accept lanes (ewma < 0.05)
        // stay at blk=1 (zero wasted draft/verify tokens).
        for (size_t i = 0; i < n; ++i) {
            if (plan.lane_blk[i] == 1 && lanes[i] != nullptr && lanes[i]->in_bypass()) {
                const float ewma = lanes[i]->ewma_accepted();
                if (ewma >= 0.05f) {
                    const int hitch = std::min(clamped_cfg, 4);
                    sum += (hitch - 1);
                    plan.lane_blk[i] = hitch;
                }
            }
        }

        // Ensure all active speculative lanes fit in ONE single M<=32 pipelined draft call
        // to avoid two sequential draft passes for mixed block sizes.
        size_t spec_lanes = 0;
        for (size_t i = 0; i < n; ++i) {
            if (plan.lane_blk[i] >= 2) ++spec_lanes;
        }
        if (spec_lanes > 4u) {
            for (size_t i = 0; i < n; ++i) {
                if (plan.lane_blk[i] > 4) {
                    sum -= (plan.lane_blk[i] - 4);
                    plan.lane_blk[i] = 4;
                }
            }
        }

        if (max_total_tokens > 0) {
            while (sum > max_total_tokens) {
                size_t best_idx = n;
                float best_al = 0.0f;
                // 先将 rolling_al() 最低且 lane_blk[i] > 4 的请求下调（8 -> 4）。
                for (size_t i = 0; i < n; ++i) {
                    if (plan.lane_blk[i] > 4) {
                        const float al = (lanes[i] != nullptr) ? lanes[i]->rolling_al() : 0.0f;
                        if (best_idx == n || al < best_al) {
                            best_idx = i;
                            best_al = al;
                        }
                    }
                }
                if (best_idx < n) {
                    sum -= (plan.lane_blk[best_idx] - 4);
                    plan.lane_blk[best_idx] = 4;
                    continue;
                }
                // 如果没有 > 4 的请求，再将 rolling_al() 最低且 lane_blk[i] > 2 的请求下调（4 -> 2）。
                for (size_t i = 0; i < n; ++i) {
                    if (plan.lane_blk[i] > 2) {
                        const float al = (lanes[i] != nullptr) ? lanes[i]->rolling_al() : 0.0f;
                        if (best_idx == n || al < best_al) {
                            best_idx = i;
                            best_al = al;
                        }
                    }
                }
                if (best_idx < n) {
                    sum -= (plan.lane_blk[best_idx] - 2);
                    plan.lane_blk[best_idx] = 2;
                    continue;
                }
                // 如果仍超出预算，再将 rolling_al() 最低且 lane_blk[i] > 1 的请求下调（2 -> 1）。
                for (size_t i = 0; i < n; ++i) {
                    if (plan.lane_blk[i] > 1) {
                        const float al = (lanes[i] != nullptr) ? lanes[i]->rolling_al() : 0.0f;
                        if (best_idx == n || al < best_al) {
                            best_idx = i;
                            best_al = al;
                        }
                    }
                }
                if (best_idx < n) {
                    sum -= (plan.lane_blk[best_idx] - 1);
                    plan.lane_blk[best_idx] = 1;
                    continue;
                }
                break;
            }
        }

        plan.total_tokens = sum;
        const int first_blk = plan.lane_blk[0];
        bool uniform = (first_blk >= 2);
        for (size_t i = 1; i < n && uniform; ++i) {
            if (plan.lane_blk[i] != first_blk) {
                uniform = false;
            }
        }
        plan.is_uniform = uniform;
        plan.uniform_blk = uniform ? first_blk : 0;
        return plan;
    }

    // Effective minimum batch width for stochastic batch-level fallback gating.
    static size_t effective_stoch_gate_min_batch(const DFlashAdaptiveConfig& cfg) noexcept {
        if (!cfg.stoch_gate_min_batch_explicit) {
            if (cfg.stoch_gate_mode == DFlashStochBatchGateMode::Legacy &&
                cfg.stoch_gate_min_batch == 3u) {
                return 4u;
            }
            if (cfg.stoch_gate_mode != DFlashStochBatchGateMode::Legacy &&
                cfg.stoch_gate_min_batch == 4u) {
                return 3u;
            }
        }
        return std::clamp<size_t>(cfg.stoch_gate_min_batch, 2u, 8u);
    }

    // Pure-CPU stochastic batch-level fallback gate predicate used by worker_plan_ragged_dflash.
    static bool should_trigger_stoch_batch_fallback(
        int cfg_blk,
        std::span<const DFlashAdaptiveController* const> lanes,
        bool gate_stoch_batch,
        bool stochastic,
        const DFlashAdaptiveConfig& cfg = {}) noexcept {
        if (!gate_stoch_batch || !stochastic || cfg_blk < 2 || lanes.empty()) {
            return false;
        }
        if (lanes.size() < effective_stoch_gate_min_batch(cfg)) {
            return false;
        }
        return select_batch_block_size(cfg_blk, lanes, cfg) == 0;
    }

private:
    DFlashAdaptiveConfig cfg_{};
    int cfg_blk_ = 0;
    int active_blk_ = 0;
    float ewma_accepted_ = 3.0f;
    float last_calibrated_exp_accept_ = -1.0f;
    float exp_cal_ratio_ = 1.0f;
    int verify_steps_ = 0;
    int bypass_steps_ = 0;
    int full_blk4_streak_ = 0;
    bool probing_ = false;
};

// Pure-CPU multi-turn resident-state superseding planner:
// When `current_sid` finishes committing `current_committed_pos > parent_committed_pos`
// after extending `parent_sid` (ExactResidentTail), returns idle superseded ancestor
// sessions safe to destroy (reclaiming state slots while keeping shared KV pages alive
// via refcounting and preserving `parent_sid` for 1-turn retry/fork):
//   - `parent_sid`'s prompt-end snapshot (turn N-1 prompt snapshot)
//   - `parent_sid`'s parent / grandparent (turn N-2 completion)
// Never returns `kInvalidSession`, `pad_sid`, `current_sid`, `parent_sid`, active/pinned
// sessions, or duplicates.
inline std::vector<SessionId> collect_superseded_ancestor_sessions(
    SessionId current_sid,
    SessionId parent_sid,
    size_t current_committed_pos,
    size_t parent_committed_pos,
    SessionId pad_sid,
    const std::unordered_map<SessionId, SessionId>& session_parent_sid,
    const std::unordered_map<SessionId, SessionId>& session_prompt_snap_sid,
    const SessionPool& pool) {
    std::vector<SessionId> dead;
    if (current_sid == kInvalidSession || parent_sid == kInvalidSession ||
        current_sid == parent_sid || current_committed_pos <= parent_committed_pos) {
        return dead;
    }
    auto maybe_add = [&](SessionId cand) {
        if (cand == kInvalidSession || cand == pad_sid ||
            cand == current_sid || cand == parent_sid) {
            return;
        }
        if (std::find(dead.begin(), dead.end(), cand) != dead.end()) {
            return;
        }
        const auto view = pool.inspect_session(cand);
        if (!view.has_value() || view->active || view->pinned) {
            return;
        }
        dead.push_back(cand);
    };

    if (const auto sit = session_prompt_snap_sid.find(parent_sid);
        sit != session_prompt_snap_sid.end()) {
        maybe_add(sit->second);
    }
    if (const auto pit = session_parent_sid.find(parent_sid);
        pit != session_parent_sid.end()) {
        maybe_add(pit->second);
    }
    return dead;
}

// Check whether a compatible SM120 CUDA device is visible without hanging or
// crashing when CUDA_VISIBLE_DEVICES is empty. Always returns false in CPU-only builds.
bool cuda_backend_device_available(std::string* error = nullptr) noexcept;

// Factory registration status and explicit registration hook for Q4EngineBackend.
bool q4_cuda_backend_registered() noexcept;
void register_q4_cuda_backend() noexcept;

// 纯 CPU 与运行时桥接接口（保持 app_backend.hpp 不变，同时向应用层暴露
// 分阶段 CUDA 事件耗时统计和扩展的 B=64 固化执行图分档计数器；
// 在 CUDA 和纯 CPU 构建下都可安全调用，对 DryRunBackend 返回 false/空/0）。
bool set_backend_stage_profile_enabled(IEngineBackend& backend, bool enabled);
void reset_backend_stage_profile(IEngineBackend& backend);
StageProfileReport get_backend_stage_profile(const IEngineBackend& backend);
uint64_t get_backend_extra_graph_bucket_hits(const IEngineBackend& backend, size_t bucket);

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

static_assert(kBackendDFlash2SlidingWindow == kEngineDFlash2SlidingWindow,
              "kBackendDFlash2SlidingWindow must match kEngineDFlash2SlidingWindow");
static_assert(kBackendDFlash2MaxBlockSize == static_cast<int>(kEngineDFlash2MaxBlockSize),
              "kBackendDFlash2MaxBlockSize must match kEngineDFlash2MaxBlockSize");

// Thin GPU KV/State codec adapter for Qwen4-35B-A3B-FP8 (NVFP4 QSA + FP8 Index + FP32 GDN).
// Delegates all transfers to Q4Engine's dedicated transfer_stream_ (pure cudaMemcpyAsync).
class Qwen4KvCodec final : public kv_tier::IKvPageCodec {
public:
    Qwen4KvCodec(Q4Engine& engine, std::string model_id, uint64_t config_hash);

    const kv_tier::ModelCacheIdentity& identity() const noexcept override { return identity_; }
    size_t serialized_kv_page_bytes(size_t valid_tokens) const noexcept override;
    size_t serialized_state_bytes(size_t committed_pos) const noexcept override;
    bool export_kv_page(int32_t page_id,
                        size_t valid_tokens,
                        void* host_dst,
                        size_t host_dst_bytes) override;
    bool import_kv_page(int32_t page_id,
                        size_t valid_tokens,
                        const void* host_src,
                        size_t host_src_bytes) override;
    bool export_state_slot(int32_t state_slot_id,
                           size_t committed_pos,
                           void* host_dst,
                           size_t host_dst_bytes) override;
    bool import_state_slot(int32_t state_slot_id,
                           size_t committed_pos,
                           const void* host_src,
                           size_t host_src_bytes) override;

private:
    Q4Engine& engine_;
    kv_tier::ModelCacheIdentity identity_{};
};

// 封装 Q4Engine 的真实 SM120 IEngineBackend 适配器。
// 构造时会干净地检测 CUDA 设备可用性（CUDA_VISIBLE_DEVICES 为空时不会卡死或崩溃）。
// 内部运行持续批处理工作线程（B = 1..max_batch_size，CUDA 固化执行图分档
// {1, 2, 3, 4, 6, 8, 16, 32[, 64]}，并支持可选的投机解码 / 双分支树状投机 /
// 混合批投机验证调度），使并发的 HTTP 请求处理线程可并行执行，
// 同时词元回调在各自调用线程运行而不阻塞 GPU 步骤。
class Q4EngineBackend final : public IEngineBackend {
public:
    explicit Q4EngineBackend(BackendConfig cfg = {});
    ~Q4EngineBackend() override;

    Q4EngineBackend(const Q4EngineBackend&) = delete;
    Q4EngineBackend& operator=(const Q4EngineBackend&) = delete;

    const BackendConfig& config() const noexcept override { return cfg_; }
    bool is_dry_run() const noexcept override { return false; }
    bool is_ready() const noexcept override {
        std::lock_guard lock(mu_);
        return engine_ != nullptr && !stop_;
    }
    BudgetSnapshot budget() const override { return budget_; }
    BackendMetrics metrics() const override;

    GenerationSummary generate(const GenerationRequest& req,
                               const TokenCallback& on_token = {}) override;
    void reset_session_cache() override;
    std::optional<BudgetSnapshot> resident_budget(const BackendConfig& next) const override;
    void reconfigure(const BackendConfig& next) override;

    // Optional tokenizer-free pre-tokenized tool markers & specs hook for ToolTemplateDrafter.
    // Disabled by default until configured (SuffixDraftIndex & AdaptiveDepthControllerV2 work
    // immediately with zero external setup).
    void configure_tool_spec(ToolMarkers markers, std::vector<PreTokenizedToolSpec> specs);
    void clear_tool_spec();

    Q4Engine& engine() { return *engine_; }
    const Q4Engine& engine() const { return *engine_; }

    // 分阶段 CUDA 事件微基准统计开关（关闭时零开销）。
    void set_stage_profile_enabled(bool enabled) override;
    bool stage_profile_enabled() const noexcept;
    void reset_stage_profile() override;
    StageProfileReport stage_profile_report() const;
    std::optional<GenericStageProfileReport> generic_stage_profile_report() const override;
    uint64_t extra_graph_bucket_hits(size_t bucket) const;
    uint64_t dflash_batch_fallbacks_total() const noexcept {
        return dflash_batch_fallbacks_total_.load(std::memory_order_relaxed);
    }

private:
    struct DeviceStepBuffers {
        size_t max_tokens = 0;
        size_t max_batch = 0;
        size_t max_pages = 0;
        CudaDeviceBuffer<int64_t> token_ids{};            // [max_tokens]
        CudaDeviceBuffer<int64_t> positions{};            // [max_tokens]
        CudaDeviceBuffer<int32_t> positions_i32{};        // [max_tokens]
        CudaDeviceBuffer<int32_t> seq_ids{};              // [max_tokens]
        CudaDeviceBuffer<int32_t> state_indices{};        // [max_batch]
        CudaDeviceBuffer<int32_t> cu_seqlens_q{};         // [max_batch + 1]
        CudaDeviceBuffer<int32_t> chunk_offsets{};        // [max_batch + 1]
        CudaDeviceBuffer<int32_t> prefill_cu_seqlens_q{}; // [max_batch + 1]
        CudaDeviceBuffer<int32_t> prefill_seq_ids{};      // [max_tokens]
        CudaDeviceBuffer<int32_t> emit_token_indices{};   // [max_tokens]
        CudaDeviceBuffer<int32_t> seq_lens{};             // [max_batch]
        CudaDeviceBuffer<int32_t> visible_blocks{};       // [max_tokens]
        CudaDeviceBuffer<int32_t> block_table{};          // [max_batch * max_pages]
        CudaDeviceBuffer<uint8_t> has_initial_states{};   // [max_batch]
        CudaDeviceBuffer<int32_t> out_token_ids{};        // [max_batch]
        CudaDeviceBuffer<int32_t> prompt_ids_i32{};
        size_t prompt_ids_cap = 0;
        CudaDeviceBuffer<int32_t> output_ids_i32{};
        size_t output_ids_cap = 0;
        CudaDeviceBuffer<q4::BF16> prompt_hidden{};       // [logical state slots, kHidden]
#ifdef Q4_ENGINE_HAS_MTP_WIRE
        CudaDeviceBuffer<int64_t> mtp_draft_token_ids{};  // [max_tokens]
        CudaDeviceBuffer<int32_t> mtp_draft_out{};        // [max_batch * kMaxMtpDepth]
        CudaDeviceBuffer<int32_t> mtp_verify_drafts{};    // [kMtpMaxBatchSize * kMaxMtpDepth]
        CudaDeviceBuffer<int32_t> mtp_sync_src_rows{};    // [kMtpMaxBatchSize * (kMaxMtpDepth + 1)]
#endif
        CudaDeviceBuffer<uint8_t> mixed_h2d_slab_dev{};   // 合并后的显存连续缓冲区（1 次 cudaMemcpyAsync）
        size_t mixed_h2d_slab_bytes = 0;
    };

    struct PinnedHostBuffers {
        size_t max_tokens = 0;
        size_t max_batch = 0;
        size_t max_pages = 0;
        CudaPinnedBuffer<int64_t> token_ids{};            // [max_tokens]
        CudaPinnedBuffer<int64_t> positions{};            // [max_tokens]
        CudaPinnedBuffer<int32_t> positions_i32{};        // [max_tokens]
        CudaPinnedBuffer<int32_t> seq_ids{};              // [max_tokens]
        CudaPinnedBuffer<int32_t> state_indices{};        // [max_batch]
        CudaPinnedBuffer<int32_t> cu_seqlens_q{};         // [max_batch + 1]
        CudaPinnedBuffer<int32_t> chunk_offsets{};        // [max_batch + 1]
        CudaPinnedBuffer<int32_t> prefill_cu_seqlens_q{}; // [max_batch + 1]
        CudaPinnedBuffer<int32_t> prefill_seq_ids{};      // [max_tokens]
        CudaPinnedBuffer<int32_t> emit_token_indices{};   // [max_tokens]
        CudaPinnedBuffer<int32_t> seq_lens{};             // [max_batch]
        CudaPinnedBuffer<int32_t> visible_blocks{};       // [max_tokens]
        CudaPinnedBuffer<int32_t> block_table{};          // [max_batch * max_pages]
        CudaPinnedBuffer<uint8_t> has_initial_states{};   // [max_batch]
        CudaPinnedBuffer<int32_t> out_token_ids{};        // [max_batch]
#ifdef Q4_ENGINE_HAS_MTP_WIRE
        CudaPinnedBuffer<int64_t> mtp_draft_token_ids{};  // [max_tokens]
        CudaPinnedBuffer<int32_t> mtp_draft_out{};        // [max_batch * kMaxMtpDepth]
        CudaPinnedBuffer<int32_t> mtp_verify_drafts{};    // [kMtpMaxBatchSize * kMaxMtpDepth]
        CudaPinnedBuffer<int32_t> mtp_sync_src_rows{};    // [kMtpMaxBatchSize * (kMaxMtpDepth + 1)]
#endif
        CudaPinnedBuffer<uint8_t> mixed_h2d_slab_host{};  // 混合批主机到设备合并传输的锁页连续缓冲区
        size_t mixed_h2d_slab_bytes = 0;
    };

    struct BlockTableLaneKey {
        SessionId sid = kInvalidSession;
        size_t num_pages = 0;
        bool operator==(const BlockTableLaneKey& o) const noexcept {
            return sid == o.sid && num_pages == o.num_pages;
        }
    };

    struct RequestState;
    struct WorkerContext;
    struct ReusablePrefix;
    struct PromptSampling;

    void allocate_step_buffers();
    void ensure_penalty_buffers(size_t prompt_need, size_t output_need);
    void free_step_buffers() noexcept;
    void allocate_pad_session_locked();
    void destroy_pad_session_locked() noexcept;
    void stage_step_metadata(const std::vector<int64_t>& host_tokens,
                             const std::vector<int64_t>& host_positions,
                             const std::vector<int32_t>& host_positions_i32,
                             const std::vector<int32_t>& host_seq_ids,
                             StateSlotId state_slot,
                             int32_t seq_len,
                             const std::vector<int32_t>& host_visible_blocks,
                             const std::vector<PageId>& pages,
                             bool has_initial_state,
                             bool use_graph_bucket_1);
    int32_t read_first_output_token(bool from_graph_bucket_1);
    void record_graph_bucket_locked(size_t bucket);
    template <typename Capture>
    void capture_padded_decode_locked(size_t bucket, const Q4Engine::GraphBucketBuffers* buffers,
                                      Capture capture);
    bool ensure_decode_graph_bucket_locked(size_t bucket, DecodeVisibility visibility = {});
    bool ensure_decode_logits_graph_bucket_locked(size_t bucket, DecodeVisibility visibility = {});
    bool ensure_decode_topk_graph_bucket_locked(size_t bucket,
                                                int required_top_k = 64,
                                                DecodeVisibility visibility = {});

    // Continuous-batching worker loop and decomposed execution helpers (cuda_backend_worker.cpp).
    static bool worker_is_cancelled(const std::shared_ptr<RequestState>& rs);
    static bool worker_is_stop_token(const std::shared_ptr<RequestState>& rs,
                                     int32_t tok_id) noexcept;
    EngineConfig prepare_reconfiguration(const BackendConfig& next) const;
    void start_runtime(std::shared_ptr<Q4Engine::ResidentWeights> resident);
    void release_runtime();
    void clear_runtime_metadata();
    void stop_worker();
    void start_worker(bool prewarm);
    void worker_loop(WorkerContext& ctx, bool prewarm);
    void worker_propagate_write_plan_dflash_meta(const WritePlan& plan);
    void worker_sync_drafter_tool_config(RequestState& rs);
    void worker_ensure_spec_drafter(WorkerContext& ctx,
                                    const std::shared_ptr<RequestState>& rs,
                                    std::span<const int32_t> prompt_ids,
                                    std::optional<int32_t> first_tok);
    void worker_release_spec_drafter(WorkerContext& ctx,
                                     const std::shared_ptr<RequestState>& rs) noexcept;
    void worker_sync_stream_profiled(cudaStream_t stream);
    void worker_sync_dflash_pending_profiled(int32_t* host_out_drafts,
                                             int draft_len,
                                             std::span<float> confidence = {});
    void worker_flush_pending_b1_mtp_drafts(WorkerContext& ctx);
    void worker_materialize_pending_batch_drafts_no_sync(WorkerContext& ctx);
    void worker_flush_pending_batch_mtp_drafts(WorkerContext& ctx);
    int32_t worker_find_pending_dflash_lane(const WorkerContext& ctx,
                                            const RequestState* rs) const noexcept;
    void worker_flush_pending_dflash_draft(WorkerContext& ctx);
    void worker_flush_all_pending_mtp_drafts(WorkerContext& ctx);
    int32_t worker_find_pending_batch_lane(const WorkerContext& ctx,
                                           uint64_t req_id) const noexcept;
    bool worker_push_token(const std::shared_ptr<RequestState>& rs,
                           int32_t tok_id,
                           size_t pos,
                           bool from_mtp_draft);
    void worker_transfer_tree_ancestry(SessionId from, SessionId to);
    void worker_write_through_session_to_kv_tier(SessionPool& pool,
                                                 const std::shared_ptr<RequestState>& rs,
                                                 SessionId target_sid,
                                                 bool export_tail_state);
    void worker_finish_request(const std::shared_ptr<RequestState>& rs,
                               bool cancelled,
                               std::exception_ptr err,
                               bool exact_tail,
                               std::chrono::steady_clock::time_point t_end);
    void worker_finalize_request(WorkerContext& ctx,
                                 const std::shared_ptr<RequestState>& rs,
                                 bool cancelled,
                                 std::exception_ptr err = nullptr,
                                 bool exact_tail = true);
    void worker_drain_deliveries(WorkerContext& ctx, bool discard_cache);
    void worker_reap_cancelled_request(
        WorkerContext& ctx,
        std::unordered_map<uint64_t, std::shared_ptr<RequestState>>::iterator it);
    void worker_prune_evicted_sessions(SessionPool& pool);
    void worker_stage_penalties(RequestState& rs, EngineForwardInputs& fin, bool decode);
    void worker_maybe_snapshot_prompt_tail(SessionPool& pool,
                                           const std::shared_ptr<RequestState>& rs,
                                           bool finished,
                                           PromptCapture capture = PromptCapture::None);
    size_t worker_target_end(const RequestState& rs) const noexcept;
    ReusablePrefix worker_reusable_prefix(const std::shared_ptr<RequestState>& rs,
                                          const PrefixMatch& raw) const;
    void worker_admit_request(WorkerContext& ctx,
                              const std::shared_ptr<RequestState>& rs,
                              bool defer_initial_draft,
                              const PrefixMatch* cached_match = nullptr,
                              uint64_t cached_epoch = 0,
                              SessionId cached_preferred = kInvalidSession);
    bool worker_admit_pending_requests(WorkerContext& ctx);
    void worker_sync_scheduler_stats(WorkerContext& ctx);
    template <typename RequestAt>
    PromptSampling worker_prepare_prompt_sampling(WorkerContext& ctx,
                                                  size_t emit_count,
                                                  size_t decode_count,
                                                  bool cache_enabled,
                                                  const RequestAt& request_at);
    bool worker_run_mixed_batch_step(WorkerContext& ctx);
    void worker_run_prefill_step(WorkerContext& ctx);
    void worker_run_ar_decode_step(WorkerContext& ctx, size_t df_total_live_b);

    // Speculative decoding execution helpers (cuda_backend_spec.cpp).
    RaggedBatchPlan worker_plan_ragged_dflash(
        const WorkerContext& ctx,
        int block_size,
        std::span<const DFlashAdaptiveController* const> lanes,
        bool stochastic) const;
    bool worker_try_hybrid_spec_dflash_draft(const WorkerContext& ctx,
                                             const std::shared_ptr<RequestState>& rs,
                                             int target_blk,
                                             bool allow_downsize_to_4,
                                             int& out_blk);
    bool worker_try_tree_mtp_draft_b1(WorkerContext& ctx,
                                      const std::shared_ptr<RequestState>& rs,
                                      std::span<const int64_t> shifted_toks,
                                      size_t start_pos,
                                      const q4::BF16* multi_hidden_in,
                                      int draft_steps,
                                      int32_t max_vis);
    bool worker_run_mixed_mtp_step(WorkerContext& ctx,
                                   const MixedMtpPolicyInput& mix_mtp_policy,
                                   size_t min_ready_k);
    void worker_prepare_dflash_group(
        WorkerContext& ctx,
        bool sync_greedy,
        size_t df_live_count,
        int df_cfg_blk,
        const std::vector<std::shared_ptr<RequestState>>& cand_reqs,
        const std::vector<ScheduledItem>& cand_items,
        bool is_stochastic,
        std::vector<std::shared_ptr<RequestState>>& out_reqs,
        int& out_blk,
        bool& out_is_ragged,
        std::array<int, kEngineDFlash2MaxVerifyBatch>& out_lane_blk,
        std::vector<ScheduledItem>& df_fallback_items);
    bool worker_commit_dflash_lane_result(WorkerContext& ctx,
                                          bool sync_greedy,
                                          const std::shared_ptr<RequestState>& rs,
                                          const Q4Engine::DFlash2VerifyStepResult& res,
                                          int32_t prev_anchor,
                                          std::span<const int32_t> verified_drafts,
                                          int group_k,
                                          bool next_draft_is_async,
                                          int* out_next_blk = nullptr);
    void worker_abort_dflash_verify(WorkerContext& ctx);
    void worker_run_dflash2_ragged_step(
        WorkerContext& ctx,
        bool sync_greedy,
        int df_cfg_blk,
        std::vector<std::shared_ptr<RequestState>>& group_reqs,
        bool is_stochastic,
        const std::array<int, kEngineDFlash2MaxVerifyBatch>& group_lane_blk,
        bool use_limits,
        const Q4Engine::DFlash2GreedyLimits& limits);
    void worker_run_dflash2_b1_step(WorkerContext& ctx,
                                    bool sync_greedy,
                                    std::shared_ptr<RequestState> rs,
                                    int group_blk,
                                    bool is_stochastic);
    void worker_run_dflash2_batch_step(WorkerContext& ctx,
                                       bool sync_greedy,
                                       std::vector<std::shared_ptr<RequestState>>& group_reqs,
                                       int group_blk,
                                       bool is_stochastic,
                                       bool use_limits,
                                       const Q4Engine::DFlash2GreedyLimits& limits);
    bool worker_run_dflash2_step(WorkerContext& ctx, size_t& df_total_live_b);
    void worker_run_mtp_verify_group(WorkerContext& ctx,
                                     const std::vector<size_t>& verify_indices,
                                     int K,
                                     bool is_stochastic);
    bool worker_run_mtp_step(WorkerContext& ctx);

    bool ar_vis_tier_enabled() const noexcept { return ar_vis_tier_mode_ > 0; }
    int dflash_tree_mode(bool stochastic = false) const noexcept {
        return dflash_verification_mode(dflash_tree_mode_, stochastic);
    }

    BackendConfig cfg_;
    EngineConfig engine_cfg_;
    BudgetSnapshot budget_;
    int ar_vis_tier_mode_ = 1;
    int dflash_tree_mode_ = 1;
    std::unique_ptr<Q4Engine> engine_;
    std::unique_ptr<kv_tier::TieredKvCoordinator> kv_tier_;
    DeviceStepBuffers step_buf_{};
    std::vector<PromptHiddenTag> prompt_hidden_tags_;
    PinnedHostBuffers host_buf_{};

    // 常驻固定的占位空会话，用于填充 CUDA 固化执行图分档并隔离录制过程。
    SessionId pad_session_id_ = kInvalidSession;
    StateSlotId pad_state_slot_ = kInvalidStateSlot;
    PageId pad_page_id_ = kInvalidPage;

    std::unordered_set<size_t> captured_buckets_;
    std::unordered_set<size_t> bucket_capture_failed_;
    std::unordered_set<size_t> captured_logits_buckets_;
    std::unordered_set<size_t> logits_bucket_capture_failed_;
    std::unordered_set<size_t> captured_topk_buckets_;
    std::unordered_set<size_t> topk_bucket_capture_failed_;
    std::unordered_map<size_t, std::vector<BlockTableLaneKey>> bucket_staged_lanes_;
    std::unordered_map<size_t, std::vector<BlockTableLaneKey>> mtp_batch_verify_staged_lanes_;
    std::unordered_map<size_t, int> mtp_batch_verify_captured_topk_k_;
    BlockTableLaneKey mtp_b1_verify_bt_key_{};
    BlockTableLaneKey mtp_b1_draft_bt_key_{};
    BlockTableLaneKey dflash_b1_verify_bt_key_{};
    std::array<BlockTableLaneKey, kEngineDFlash2MaxVerifyBatch> dflash_batch_verify_bt_keys_{};
    CudaEvent mtp_draft_done_evt_{};
    std::unordered_map<SessionId, q4::PleTable::History> ple_histories_;
    std::unordered_map<StateSlotId, DFlashKvMeta> dflash_slot_kv_meta_;
    std::unordered_map<SessionId, SessionId> session_parent_sid_;
    std::unordered_map<SessionId, SessionId> session_prompt_snap_sid_;
    std::unordered_map<SessionId, size_t> kv_tier_exported_full_pages_;
    ToolMarkers tool_markers_{};
    std::vector<PreTokenizedToolSpec> tool_specs_{};
    uint64_t tool_spec_version_ = 0;

    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    mutable std::condition_variable idle_cv_;
    std::deque<std::shared_ptr<RequestState>> incoming_queue_;
    std::atomic<size_t> inflight_enqueues_{0};
    bool delivery_ready_ = false;
    bool stop_ = false;
    bool worker_busy_ = true;
    size_t active_count_ = 0;
    size_t reset_waiters_ = 0;
    mutable size_t pause_waiters_ = 0;
    bool worker_paused_ = false;
    std::atomic<bool> stage_profile_enabled_{false};

    BackendMetrics metrics_{};
    std::unordered_map<size_t, uint64_t> extra_graph_bucket_hits_;
    std::atomic<uint64_t> dflash_batch_fallbacks_total_{0};
    uint64_t next_req_id_ = 1;
    SessionId last_session_id_ = kInvalidSession;

    std::thread worker_;
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
