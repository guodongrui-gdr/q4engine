#include "engine/models/qwen4/engine_internal.cuh"

#include <array>
#include <chrono>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace q4::engine {

namespace {

// Opt-in switch to omit unused legacy GDN chunked-prefill U_tmp and W_tmp buffers
// from scratch planning and runtime allocation (default 0 for baseline parity).
inline bool gdn_skip_unused_uw_tmp_enabled() noexcept {
    const char* v = std::getenv("Q4_GDN_SKIP_UNUSED_UW_TMP");
    return (v && v[0] && std::atoi(v) != 0);
}

inline size_t estimate_min_scratch_bytes(const EngineConfig& cfg) noexcept {
    const size_t max_m = std::max<size_t>(1u, cfg.max_batched_tokens);
    const size_t max_b = std::max<size_t>(1u, cfg.max_batch_size);
    const size_t max_chunks = ceil_div(max_m, 64u) + max_b; // upper bound across batched seqs

    size_t total = 0;
    auto bump = [&](size_t bytes) {
        total += round_up_256(bytes);
    };

    // Persistent-for-step hidden / HC / projection ping-pong buffers.
    bump(max_m * kHcDim * sizeof(uint16_t));       // hidden A [M, 8192]
    bump(max_m * kHcDim * sizeof(uint16_t));       // hidden B [M, 8192]
    bump(max_m * kHcDim * sizeof(uint16_t));       // hc_norm [M, 8192]
    bump(max_m * kHcPackedRows * sizeof(uint16_t)); // hc_packed [M, 272]
    bump(max_m * kHcPackedRows * sizeof(uint16_t)); // hc_packed_next [M, 272] (double-buffered)
    bump(max_m * kHcRank * sizeof(uint16_t));      // hc_low_act [M, 256]
    bump(max_m * kHcDim * sizeof(uint16_t));       // hc_up_out [M, 8192]
    bump(max_m * kHidden * sizeof(uint16_t));      // block_in / moe_in / attn_out [M, 2048]
    bump(max_m * kHidden * sizeof(uint16_t));      // moe_routed [M, 2048]
    bump(max_m * kHidden * sizeof(uint16_t));      // moe_shared [M, 2048]
    bump(max_m * sizeof(uint16_t));                // moe_shared_gate [M, 1]
    bump(max_m * kHidden * sizeof(uint16_t));      // attn_out [M, 2048]
    bump(max_m * kHidden * sizeof(uint16_t));      // sample_hidden [M, 2048]
    bump(max_b * kHidden * sizeof(uint16_t));      // selected_last_hidden [B, 2048]

    // Layer-1 PLE scratch (dequant FP8->BF16, kv_proj, gated, normed).
    bump(max_m * kPleEmbedDim * sizeof(uint16_t)); // ple_embed BF16
    bump(max_m * kPleKvRows * sizeof(uint16_t));   // ple_kv BF16
    bump(max_m * kHcDim * sizeof(uint16_t));       // ple_gated BF16
    bump(max_m * kHcDim * sizeof(uint16_t));       // ple_normed BF16

    // GDN buffers (qkvz, ba, conv_qkv, core_gated, prefill workspace, CP workspace).
    bump(max_m * kGdnQkvzRows * sizeof(uint16_t)); // qkvz [M, 12288]
    bump(max_m * kGdnBaRows * sizeof(uint16_t));   // ba [M, 64]
    bump(max_m * kGdnQkvRows * sizeof(uint16_t));  // conv_qkv [M, 8192]
    bump(max_m * kGdnOutCols * sizeof(uint16_t));  // core_gated [M, 4096]
    // GDN prefill workspace: q [M,2048], k [M,2048], v [M,4096], g [M,32], beta [M,32], core [M,4096]
    bump(max_m * 2048u * sizeof(uint16_t));
    bump(max_m * 2048u * sizeof(uint16_t));
    bump(max_m * 4096u * sizeof(uint16_t));
    bump(max_m * 32u * sizeof(float));
    bump(max_m * 32u * sizeof(float));
    bump(max_m * 4096u * sizeof(uint16_t));
    // GDN CP workspace (capped at practical chunk count per step when max_m <= 8192).
    // U_tmp and W_tmp are unused by the current chunked-prefill kernels and can be
    // omitted when Q4_GDN_SKIP_UNUSED_UW_TMP=1.
    const size_t cp_per_chunk = kGdnHeads *
        (2u * kGdnHeadDim * kGdnHeadDim +
         (gdn_skip_unused_uw_tmp_enabled() ? 0u : 2u * 64u * kGdnHeadDim)) *
        sizeof(float);
    bump(max_chunks * cp_per_chunk + max_m * 2u * kGdnOutCols * sizeof(float));

    // QSA buffers (qkv [M,9216], idx [M,640], q_out [M,4096], gate [M,4096], iq [M,512] FP8,
    // attn_out [M,4096], selected_blocks [M,512] i32, raw_tail scratch [B,4,128],
    // index logits workspace, FlashDecoding split-K partials).
    bump(max_m * kQsaQkvRows * sizeof(uint16_t));
    bump(max_m * kQsaIdxRows * sizeof(uint16_t));
    bump(max_m * kQsaOCols * sizeof(uint16_t));
    bump(max_m * kQsaOCols * sizeof(uint16_t));
    bump(max_m * 512u); // iq FP8 [M, 4, 128]
    bump(max_m * kQsaOCols * sizeof(uint16_t));
    bump(max_m * 512u * sizeof(int32_t));
    bump(max_b * kEngineRawTailRingSlots * 128u * sizeof(uint16_t));
    bump(max_b * kEngineRawTailRingSlots * 3u * sizeof(int64_t));
    // Indexer logits bounded strictly by plan_qsa_index_chunks (1 MiB/row, >= 260 MiB floor so
    // all 512 queries at 128K+512 and 512K+512 run in 1 single chunk saturating all 188 SMs).
    const size_t max_visible = kMaxLength / 4u; // 262,144 compressed blocks
    const size_t max_idx_queries = std::max<size_t>(max_b, size_t{260});
    bump(max_idx_queries * max_visible * sizeof(float));
    // Up to 96 K splits across the standard decode batch, repeated for at most eight
    // steps in a speculative verification pass. Include all query heads.
    // A two-branch greedy MTP tree also has up to eight rows at B=1 split-K.
    const size_t verify_steps = cfg.dflash_enabled() || cfg.mtp_depth > 0
        ? kEngineDFlash2MaxBlockSize : 1u;
    const size_t fd_qhs = std::max<size_t>(max_b * 3u, 96u * verify_steps) * 16u;
    bump(fd_qhs * 256u * sizeof(float));
    bump(fd_qhs * sizeof(float));
    bump(fd_qhs * sizeof(float));

    // MoE workspace for max_batched_tokens.
    bump(estimate_moe_workspace_bytes(max_m));

    // Split-K BF16 GEMV FP32 partials (cap 64 MiB matching gemm.hpp default) + aux_stream_ (4 MiB).
    bump(size_t{64} << 20);
    bump(kAuxGemvWsBytes);

    // M=1..64 fused LM Head argmax workspace + batched sampler workspace + logits scratch.
    size_t max_lm_argmax_rows = std::max<size_t>(max_b, kEngineDFlash2MaxBlockSize);
    size_t max_logits_rows = max_b;
    if (cfg.mtp_depth > 0) {
        max_logits_rows = std::max<size_t>(
            max_logits_rows,
            mtp_max_verify_batch(max_b) * (mtp_clamped_depth(cfg.mtp_depth) + 1u));
        max_lm_argmax_rows = std::max<size_t>(
            max_lm_argmax_rows, std::min<size_t>(max_logits_rows, size_t{64}));
    } else if (cfg.dflash_enabled()) {
        const size_t df_b = std::min<size_t>(std::max<size_t>(1u, max_b), kEngineDFlash2MaxVerifyBatch);
        const size_t df_blk = std::clamp<size_t>(cfg.dflash_block_size, 2u, kEngineDFlash2MaxBlockSize);
        max_logits_rows = std::max<size_t>(max_logits_rows, df_b * df_blk);
        max_lm_argmax_rows = std::max<size_t>(
            max_lm_argmax_rows, std::min<size_t>(df_b * df_blk, size_t{64}));
    }
    bump(max_lm_argmax_rows * kEngineLmHeadArgmaxMaxBlocks * (sizeof(float) + sizeof(int32_t)) + 512u);
    bump(estimate_batched_sampler_workspace_bytes(max_logits_rows, kVocab, /*include_radix_fallback=*/true));
    bump(max_logits_rows * kVocab * sizeof(uint16_t)); // [max_logits_rows, vocab] BF16 logits

    return round_up_256(total);
}

inline size_t bucket_fixed_io_bytes(size_t b) noexcept {
    size_t bytes = 0;
    bytes += round_up_256(b * sizeof(int64_t));                                  // token_ids
    bytes += round_up_256(b * sizeof(int64_t));                                  // positions
    bytes += round_up_256(b * sizeof(int32_t));                                  // positions_i32
    bytes += round_up_256(b * sizeof(int32_t));                                  // seq_ids
    bytes += round_up_256(b * sizeof(int32_t));                                  // state_indices
    bytes += round_up_256((b + 1u) * sizeof(int32_t));                           // cu_seqlens_q
    bytes += round_up_256(b * sizeof(int32_t));                                  // seq_lens
    bytes += round_up_256(b * sizeof(int32_t));                                  // visible_blocks
    bytes += round_up_256(b * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t)); // block_table
    bytes += round_up_256(b * sizeof(uint8_t));                                  // has_initial_states
    bytes += round_up_256(b * sizeof(int32_t));                                  // out_token_ids
    return bytes;
}

inline size_t select_bucket_from_cfg(const EngineConfig& cfg, size_t batch_size) noexcept {
    if (!cfg.enable_cuda_graphs || batch_size == 0) return 0;
    const auto buckets = effective_cuda_graph_buckets(cfg);
    size_t best = 0;
    for (size_t b : buckets) {
        if (b >= batch_size && (best == 0 || b < best)) {
            best = b;
        }
    }
    return best;
}

} // namespace

std::vector<size_t> effective_cuda_graph_buckets(const EngineConfig& cfg) {
    if (!cfg.enable_cuda_graphs) {
        return {};
    }
    std::vector<size_t> buckets = cfg.cuda_graph_buckets;
    static const std::vector<size_t> kDefaultBuckets{1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    if (cfg.max_batch_size >= 64u && cfg.max_resident_states >= 64u &&
        buckets == kDefaultBuckets) {
        buckets.push_back(64u);
    }
    std::sort(buckets.begin(), buckets.end());
    buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
    buckets.erase(std::remove_if(buckets.begin(), buckets.end(),
                                 [&](size_t b) {
                                     if (b == 0 || b > cfg.max_batch_size) return true;
                                     if (b > 32u && b > cfg.max_resident_states) return true;
                                     return false;
                                 }),
                  buckets.end());
    return buckets;
}

const char* stage_profile_name(StageProfileId id) noexcept {
    switch (id) {
        case StageProfileId::EmbedPle: return "embed+ple";
        case StageProfileId::Hc: return "hc";
        case StageProfileId::Gdn: return "gdn";
        case StageProfileId::GdnConv: return "gdn_conv";
        case StageProfileId::GdnRecurrent: return "gdn_recurrent";
        case StageProfileId::Qsa: return "qsa";
        case StageProfileId::QsaPrepare: return "qsa_prepare";
        case StageProfileId::QsaIndex: return "qsa_index";
        case StageProfileId::QsaAttn: return "qsa_attn";
        case StageProfileId::QsaOProj: return "qsa_o_proj";
        case StageProfileId::Moe: return "moe";
        case StageProfileId::LmHead: return "lm_head";
        case StageProfileId::DFlashCapture: return "dflash_capture";
        case StageProfileId::DFlashCommit: return "dflash_commit";
        case StageProfileId::DFlashDraft: return "dflash_draft";
        case StageProfileId::VerifyRollback: return "verify+rollback";
        case StageProfileId::HostSync: return "host_sync";
        case StageProfileId::Count: break;
    }
    return "unknown";
}

std::string format_stage_profile_text(const StageProfileReport& rep) {
    constexpr uint64_t kSubStageMask =
        (uint64_t{1} << static_cast<size_t>(StageProfileId::GdnConv)) |
        (uint64_t{1} << static_cast<size_t>(StageProfileId::GdnRecurrent)) |
        (uint64_t{1} << static_cast<size_t>(StageProfileId::QsaPrepare)) |
        (uint64_t{1} << static_cast<size_t>(StageProfileId::QsaIndex)) |
        (uint64_t{1} << static_cast<size_t>(StageProfileId::QsaAttn)) |
        (uint64_t{1} << static_cast<size_t>(StageProfileId::QsaOProj));
    return format_stage_profile_text(
        rep.profiled_steps,
        rep.total_measured_us,
        rep.stages,
        StageProfileTextOptions{"Stage Profile", /*tabular=*/true, kSubStageMask});
}

std::string format_stage_profile_json(const StageProfileReport& rep) {
    return format_stage_profile_json(
        rep.enabled,
        rep.profiled_steps,
        rep.total_measured_us,
        rep.stages,
        StageProfileJsonOptions{
            /*stages_as_object=*/false,
            /*include_per_step_us=*/true,
            /*skip_zero_calls=*/true});
}

QsaIndexChunkPlan plan_qsa_index_chunks(size_t max_batch_size,
                                        size_t num_queries,
                                        size_t max_visible_blocks) noexcept {
    constexpr size_t kMaxVisible = kMaxLength / 4u; // 262,144 compressed blocks
    constexpr size_t kMinReservedRows = 260u;       // 260 MiB: fits 512Q @ 512K+512 (vis=131,200) in 1 chunk
    const size_t reserved_rows = std::max<size_t>(max_batch_size, kMinReservedRows);
    const size_t reserved_bytes = reserved_rows * kMaxVisible * sizeof(float);
    const size_t clamped_vis = std::min<size_t>(std::max<size_t>(max_visible_blocks, 1u), kMaxVisible);
    const size_t stride_bytes = round_up_256(clamped_vis * sizeof(float));
    const size_t logits_stride_elems = stride_bytes / sizeof(float);
    const size_t max_rows_fit = std::max<size_t>(1u, reserved_bytes / stride_bytes);
    const size_t q = std::max<size_t>(num_queries, 1u);
    const size_t chunk = std::min<size_t>(q, max_rows_fit);

    QsaIndexChunkPlan p{};
    p.query_chunk_size = chunk;
    p.logits_stride_elems = logits_stride_elems;
    p.buffer_bytes = chunk * stride_bytes;
    p.reserved_bytes = reserved_bytes;
    p.num_chunks = ceil_div(q, chunk);
    return p;
}

namespace {

// Runtime QSA index chunk planner: keeps long-context score buffers L2-resident
// (default 128 MiB cap when visible blocks >= 131072, keeping query_chunk_size <= SM count
// so qsa_topk512 selects the 1024-thread kernel) and rounds multi-chunk sizes down to a
// multiple of 32 to avoid partial 32-query CTA tails. Controlled by
// Q4_QSA_INDEX_QUERY_CHUNK (explicit override > 0, 0 = auto) and
// Q4_QSA_PREFILL_LOGIT_CAP_MIB (0 reverts to the full reserved scratch budget).
[[maybe_unused]] QsaIndexChunkPlan plan_qsa_index_chunks_runtime(size_t max_batch_size,
                                                                 size_t num_queries,
                                                                 size_t max_visible_blocks) noexcept {
    QsaIndexChunkPlan p = plan_qsa_index_chunks(
        max_batch_size, num_queries, max_visible_blocks);
    const size_t q = std::max<size_t>(num_queries, 1u);
    const size_t stride_bytes = p.logits_stride_elems * sizeof(float);
    const size_t reserved_max_rows = std::max<size_t>(1u, p.reserved_bytes / stride_bytes);
    const size_t clamped_vis = std::min<size_t>(
        std::max<size_t>(max_visible_blocks, 1u), kMaxLength / 4u);

    size_t chunk_override = 0u;
    if (const char* env_chunk = std::getenv("Q4_QSA_INDEX_QUERY_CHUNK");
        env_chunk && env_chunk[0]) {
        char* end = nullptr;
        const long val = std::strtol(env_chunk, &end, 10);
        if (end != env_chunk && val > 0) {
            chunk_override = static_cast<size_t>(val);
        }
    }

    size_t chunk = p.query_chunk_size;
    if (chunk_override > 0u) {
        chunk = std::min<size_t>(q, std::min<size_t>(chunk_override, reserved_max_rows));
    } else {
        size_t cap_mib = (clamped_vis >= size_t{131072}) ? size_t{128} : size_t{0};
        bool cap_explicit_zero = false;
        if (const char* env_cap = std::getenv("Q4_QSA_PREFILL_LOGIT_CAP_MIB");
            env_cap && env_cap[0]) {
            char* end = nullptr;
            const long val = std::strtol(env_cap, &end, 10);
            if (end != env_cap) {
                if (val <= 0) {
                    cap_mib = 0u;
                    cap_explicit_zero = true;
                } else {
                    cap_mib = static_cast<size_t>(val);
                }
            }
        }
        const size_t avail_bytes = (cap_mib > 0u && cap_mib < (p.reserved_bytes >> 20))
            ? (cap_mib << 20)
            : p.reserved_bytes;
        const size_t eff_max_rows = std::max<size_t>(1u, avail_bytes / stride_bytes);
        chunk = std::min<size_t>(q, eff_max_rows);
        if (!cap_explicit_zero && chunk < q && chunk >= 32u) {
            chunk &= ~size_t{31u};
        }
    }

    chunk = std::max<size_t>(1u, std::min<size_t>(chunk, reserved_max_rows));
    p.query_chunk_size = chunk;
    p.buffer_bytes = chunk * stride_bytes;
    p.num_chunks = ceil_div(q, chunk);
    return p;
}

} // namespace

EngineConfig make_1m_single_seq_config(size_t max_batched_tokens) {
    EngineConfig cfg{};
    cfg.max_batch_size = 1;
    cfg.max_batched_tokens = std::max<size_t>(1u, max_batched_tokens);
    cfg.max_kv_pages = SessionGeometry::kMaxPagesPerSequence; // 497 pages for 1,048,576 tokens
    cfg.max_resident_states = 2; // active + 1 checkpoint/tail slot
    cfg.enable_cuda_graphs = true;
    cfg.cuda_graph_buckets = {1};
    cfg.scratch_bytes = 0;
    return cfg;
}

EngineConfig make_128k_x32_config(size_t max_batched_tokens) {
    EngineConfig cfg{};
    cfg.max_batch_size = 32;
    cfg.max_batched_tokens = std::max<size_t>(32u, max_batched_tokens);
    const size_t pages_per_128k = ceil_div(size_t{131072}, SessionGeometry::kPageTokens); // 63
    cfg.max_kv_pages = 32u * pages_per_128k; // 2,016 pages
    cfg.max_resident_states = 32;
    cfg.enable_cuda_graphs = true;
    cfg.cuda_graph_buckets = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    cfg.scratch_bytes = 0;
    return cfg;
}

EngineMemoryPlan plan_engine_memory(const EngineConfig& cfg) {
    EngineMemoryPlan plan{};

    LoadOptions wopts{};
    wopts.ple_max_staging_tokens = std::max<size_t>(1u, cfg.max_batched_tokens);
    wopts.scratch_arena_bytes = 0;
    wopts.ple_table_on_gpu = cfg.ple_table_on_gpu;
    wopts.pin_full_ple_table = cfg.pin_full_ple_table;
    plan.weights_budget = calculate_weight_budget(wopts);

    plan.dense_bf16_bytes = plan.weights_budget.dense_bf16_aligned_bytes;
    plan.fp8_expert_bytes = plan.weights_budget.fp8_expert_weights_aligned_bytes;
    plan.fp32_scale_bytes = plan.weights_budget.fp32_expert_scales_aligned_bytes;
    plan.ple_table_fp8_bytes = plan.weights_budget.ple_table_fp8_bytes;
    plan.ple_staging_device_bytes = plan.weights_budget.ple_staging_device_bytes;
    plan.ple_staging_host_bytes = plan.weights_budget.ple_staging_host_bytes;
    plan.weights_total_vram_bytes =
        plan.weights_budget.total_vram_weights_bytes() + plan.ple_staging_device_bytes;

    // Paged QSA KV cache breakdown (NVFP4 main + FP8 E4M3 indexer).
    plan.max_kv_pages = cfg.max_kv_pages;
    plan.main_kv_page_bytes = kQsaLayers * kEngineMainKvPagePerLayerBytes;
    plan.index_kv_page_bytes = kQsaLayers * kEngineIndexKvPagePerLayerBytes;
    plan.kv_page_bytes = plan.main_kv_page_bytes + plan.index_kv_page_bytes;
    plan.kv_cache_total_bytes = cfg.max_kv_pages * plan.kv_page_bytes;

    // Resident states per slot: 30x FP32 GDN + 30x BF16 conv + Layer-1 PLE + 10x 4-slot QSA raw tail ring.
    plan.max_resident_states = cfg.max_resident_states;
    const size_t per_slot_gdn_ssm = kGdnLayers * 32u * 128u * 128u * sizeof(float);
    const size_t per_slot_gdn_conv = kGdnLayers * 8192u * 3u * sizeof(uint16_t);
    const size_t per_slot_ple = 9u * 8192u * sizeof(uint16_t);
    const size_t per_slot_raw_ring = kQsaLayers * kEngineRawTailPerLayerSlotBytes;
    plan.resident_state_slot_bytes =
        per_slot_gdn_ssm + per_slot_gdn_conv + per_slot_ple + per_slot_raw_ring;
    plan.gdn_recurrent_state_bytes = cfg.max_resident_states * per_slot_gdn_ssm;
    plan.gdn_conv_state_bytes = cfg.max_resident_states * per_slot_gdn_conv;
    plan.ple_history_state_bytes = cfg.max_resident_states * per_slot_ple;
    plan.qsa_raw_tail_state_bytes = cfg.max_resident_states * per_slot_raw_ring;
    plan.resident_states_total_bytes =
        plan.gdn_recurrent_state_bytes + plan.gdn_conv_state_bytes +
        plan.ple_history_state_bytes + plan.qsa_raw_tail_state_bytes +
        cfg.sampling_bytes_per_slot() * cfg.max_resident_states;

    // Shared M-RoPE table [1M, 64] BF16.
    plan.rope_table_bytes = kEngineRopeTableBytes;

    // Per-bucket CUDA Graph overhead (fixed IO buffers + driver node estimate).
    plan.enable_cuda_graphs = cfg.enable_cuda_graphs;
    if (cfg.enable_cuda_graphs) {
        auto buckets = effective_cuda_graph_buckets(cfg);
        for (size_t rows : {5u, 7u}) {
            if (compact_ar_bucket(cfg, rows)) {
                buckets.insert(std::lower_bound(buckets.begin(), buckets.end(), rows), rows);
            }
        }
        for (size_t b : buckets) {
            const bool compact = compact_ar_bucket(cfg, b);
            const StepTrace tr = trace_forward_step(cfg, 0, /*is_prefill=*/false, b, b, /*greedy=*/true);
            CudaGraphBucketPlan bp{};
            bp.bucket_size = b;
            bp.fixed_io_bytes = bucket_fixed_io_bytes(b);
            bp.estimated_nodes = tr.estimated_graph_nodes;
            // Intermediate tiers reuse the same IO, but can each add greedy,
            // logits and top-K graph nodes for this bucket.
            const size_t extra_graphs = cfg.intermediate_decode_graphs
                ? (DecodeVisibility::kTiers - 2u) * (b <= 32u ? 3u : 2u) : 0u;
            const size_t graph_count = compact
                ? 2u * (cfg.intermediate_decode_graphs ? DecodeVisibility::kTiers : 2u)
                : 1u + extra_graphs;
            bp.driver_overhead_bytes =
                graph_count * bp.estimated_nodes * kEngineGraphNodeOverheadBytes;
            bp.total_bytes = bp.fixed_io_bytes + bp.driver_overhead_bytes;
            plan.graph_buckets.push_back(bp);
            plan.cuda_graph_fixed_buffers_bytes += bp.fixed_io_bytes;
            plan.cuda_graph_driver_overhead_bytes += bp.driver_overhead_bytes;
        }
    }
    plan.cuda_graphs_total_bytes =
        plan.cuda_graph_fixed_buffers_bytes + plan.cuda_graph_driver_overhead_bytes;

    // 临时显存池（运行时零 cudaMalloc）。
    plan.min_scratch_bytes = estimate_min_scratch_bytes(cfg);
    plan.scratch_arena_bytes =
        cfg.scratch_bytes > 0 ? std::max(cfg.scratch_bytes, plan.min_scratch_bytes)
                              : plan.min_scratch_bytes;

    // Optional MTP (1-layer looped draft + draft-only INT4 lm_head + dynamic snapshot slots) VRAM accounting.
    if (cfg.mtp_depth > 0) {
        const MtpBudget mb = calculate_mtp_budget();
        plan.mtp_weights_bytes = mb.total_vram_weights_bytes();
        plan.mtp_draft_lm_head_bytes = kMtpDraftLmHeadTotalBytes;
        plan.mtp_kv_cache_bytes =
            cfg.max_kv_pages * (kEngineMainKvPagePerLayerBytes + kEngineIndexKvPagePerLayerBytes) +
            cfg.max_resident_states * kEngineRawTailPerLayerSlotBytes;
        const size_t mtp_alloc_snaps = std::max<size_t>(
            mtp_verify_snapshot_slot_count(cfg.max_batch_size, cfg.mtp_depth),
            size_t{kMtpMaxDraftSteps + 1u});
        plan.mtp_snapshot_states_bytes =
            mtp_alloc_snaps * plan.resident_state_slot_bytes;
        plan.mtp_total_vram_bytes =
            plan.mtp_weights_bytes + plan.mtp_draft_lm_head_bytes +
            plan.mtp_kv_cache_bytes + plan.mtp_snapshot_states_bytes;
    }

    // Optional DFlash2 (5-layer block-diffusion drafter + 2048-ring BF16 Draft KV + snapshot slots) VRAM accounting.
    if (cfg.dflash_enabled()) {
        const size_t df_blk = std::clamp<size_t>(cfg.dflash_block_size, 2u, kEngineDFlash2MaxBlockSize);
        const size_t df_draft_len = df_blk - 1u;
        const size_t df_max_b = std::min<size_t>(std::max<size_t>(1u, cfg.max_batch_size), kEngineDFlash2MaxVerifyBatch);
        // 81 BF16 tensors (395,158,784 params * 2 B = 790,317,568 B + 256B alignment padding ~790.4 MiB).
        constexpr size_t kDFlash2ApproxWeightsBytes = 790500000u;
        constexpr size_t kDFlash2KvSlotBytes =
            5u * 2u * kEngineDFlash2SlidingWindow * 2u * 128u * sizeof(uint16_t); // 10 MiB / slot
        plan.dflash_weights_bytes = kDFlash2ApproxWeightsBytes;
        plan.dflash_kv_cache_bytes = cfg.max_resident_states * kDFlash2KvSlotBytes;
        // Prefill aux capture buffer [2048, 10240] BF16 (40 MiB) + DFlash2 internal scratch (~64 MiB).
        const size_t prefill_aux_bytes =
            kEngineDFlash2SlidingWindow * kEngineDFlash2TargetAuxDim * sizeof(uint16_t);
        plan.dflash_workspace_bytes = prefill_aux_bytes + (size_t{64} << 20);
        const int df_gdn_mode = dflash_configured_gdn_verify_mode();
        const size_t df_ssm_alloc_snaps =
            dflash_gdn_ssm_snapshot_slots_for_mode(df_max_b, df_draft_len, df_gdn_mode);
        const size_t df_small_alloc_snaps = df_max_b * df_draft_len + 1u;
        const size_t per_slot_small_state =
            per_slot_gdn_conv + per_slot_ple + per_slot_raw_ring;
        plan.dflash_snapshot_states_bytes =
            df_ssm_alloc_snaps * per_slot_gdn_ssm +
            df_small_alloc_snaps * per_slot_small_state;
        plan.dflash_total_vram_bytes =
            plan.dflash_weights_bytes + plan.dflash_kv_cache_bytes +
            plan.dflash_workspace_bytes + plan.dflash_snapshot_states_bytes;
    }

    plan.total_vram_bytes =
        plan.weights_total_vram_bytes +
        plan.kv_cache_total_bytes +
        plan.resident_states_total_bytes +
        plan.rope_table_bytes +
        plan.cuda_graphs_total_bytes +
        plan.scratch_arena_bytes +
        plan.mtp_total_vram_bytes +
        plan.dflash_total_vram_bytes;
    plan.vram_capacity_bytes = cfg.vram_capacity_bytes;
    if (plan.total_vram_bytes <= plan.vram_capacity_bytes) {
        plan.headroom_bytes = static_cast<int64_t>(plan.vram_capacity_bytes - plan.total_vram_bytes);
        plan.fits_vram = true;
    } else {
        plan.headroom_bytes = -static_cast<int64_t>(plan.total_vram_bytes - plan.vram_capacity_bytes);
        plan.fits_vram = false;
    }
    plan.host_ram_bytes = plan.weights_budget.total_host_ram_bytes();

    // Capacity feasibility checks.
    plan.pages_for_1m_single_seq = SessionGeometry::kMaxPagesPerSequence; // 497
    const size_t pages_per_128k = ceil_div(size_t{131072}, SessionGeometry::kPageTokens); // 63
    plan.pages_for_128k_x32 = 32u * pages_per_128k; // 2,016
    plan.max_single_seq_tokens_in_pool =
        std::min(kMaxLength, cfg.max_kv_pages * SessionGeometry::kPageTokens);

    const size_t extra_kv_per_page =
        cfg.mtp_depth > 0 ? (kEngineMainKvPagePerLayerBytes + kEngineIndexKvPagePerLayerBytes) : 0u;
    const size_t extra_state_per_slot = cfg.sampling_bytes_per_slot() +
        (cfg.mtp_depth > 0
            ? kEngineRawTailPerLayerSlotBytes
            : (cfg.dflash_enabled()
                   ? (5u * 2u * kEngineDFlash2SlidingWindow * 2u * 128u * sizeof(uint16_t))
                   : 0u));
    const size_t fixed_base =
        plan.weights_total_vram_bytes + plan.rope_table_bytes +
        plan.cuda_graphs_total_bytes + plan.scratch_arena_bytes +
        plan.mtp_weights_bytes + plan.mtp_draft_lm_head_bytes +
        plan.mtp_snapshot_states_bytes +
        plan.dflash_weights_bytes + plan.dflash_workspace_bytes +
        plan.dflash_snapshot_states_bytes;
    const size_t bytes_1m_single =
        fixed_base + plan.pages_for_1m_single_seq * (plan.kv_page_bytes + extra_kv_per_page) +
        1u * (plan.resident_state_slot_bytes + extra_state_per_slot);
    const size_t bytes_128k_x32 =
        fixed_base + plan.pages_for_128k_x32 * (plan.kv_page_bytes + extra_kv_per_page) +
        32u * (plan.resident_state_slot_bytes + extra_state_per_slot);
    plan.supports_1m_single_seq = (bytes_1m_single <= plan.vram_capacity_bytes);
    plan.supports_128k_x32 = (bytes_128k_x32 <= plan.vram_capacity_bytes);

    return plan;
}

KvAutoSizeResult resolve_auto_kv_pages(const EngineConfig& cfg,
                                       size_t device_total_vram_bytes,
                                       size_t device_free_vram_bytes,
                                       double gpu_memory_utilization,
                                       bool explicit_kv_cap,
                                       size_t runtime_reserve_bytes) {
    KvAutoSizeResult res{};
    res.device_total_vram_bytes = device_total_vram_bytes;
    res.device_free_vram_bytes = device_free_vram_bytes;
    res.runtime_reserve_bytes = runtime_reserve_bytes;

    if (!std::isfinite(gpu_memory_utilization) ||
        gpu_memory_utilization < kMinGpuMemoryUtilization ||
        gpu_memory_utilization > kMaxGpuMemoryUtilization) {
        res.error = "gpu_memory_utilization must be a finite value in [0.10, 0.98]";
        return res;
    }
    if (device_total_vram_bytes == 0) {
        res.error = "device_total_vram_bytes must be > 0";
        return res;
    }

    const size_t clamped_free = std::min(device_free_vram_bytes, device_total_vram_bytes);
    res.other_used_vram_bytes = device_total_vram_bytes - clamped_free;
    res.target_total_vram_bytes = static_cast<size_t>(
        static_cast<double>(device_total_vram_bytes) * gpu_memory_utilization);
    const size_t target_for_process =
        (res.target_total_vram_bytes > res.other_used_vram_bytes)
            ? (res.target_total_vram_bytes - res.other_used_vram_bytes)
            : 0u;
    const size_t free_after_floor =
        (clamped_free > kMinAutoKvFreeSafetyBytes)
            ? (clamped_free - kMinAutoKvFreeSafetyBytes)
            : 0u;
    res.budget_for_engine_bytes = std::min(target_for_process, free_after_floor);

    auto probe_pages = [&](bool ple_on_gpu, size_t& fixed_out, size_t& per_page_out) -> size_t {
        EngineConfig probe = cfg;
        probe.max_kv_pages = 0;
        probe.ple_table_on_gpu = ple_on_gpu;
        probe.vram_capacity_bytes = device_total_vram_bytes;
        const EngineMemoryPlan p0 = plan_engine_memory(probe);
        const size_t extra_kv_per_page =
            cfg.mtp_depth > 0 ? (kEngineMainKvPagePerLayerBytes + kEngineIndexKvPagePerLayerBytes) : 0u;
        per_page_out = p0.kv_page_bytes + extra_kv_per_page;
        if (runtime_reserve_bytes >
            std::numeric_limits<size_t>::max() - p0.total_vram_bytes) {
            fixed_out = std::numeric_limits<size_t>::max();
            return 0u;
        }
        fixed_out = p0.total_vram_bytes + runtime_reserve_bytes;
        if (per_page_out == 0 || res.budget_for_engine_bytes <= fixed_out) {
            return 0u;
        }
        return (res.budget_for_engine_bytes - fixed_out) / per_page_out;
    };

    size_t pages = 0;
    bool chosen_ple_gpu = false;
    size_t chosen_fixed = 0;
    size_t chosen_per_page = 0;

    if (!cfg.force_ple_on_cpu) {
        size_t fixed_gpu = 0;
        size_t per_page_gpu = 0;
        pages = probe_pages(/*ple_on_gpu=*/true, fixed_gpu, per_page_gpu);
        chosen_ple_gpu = true;
        chosen_fixed = fixed_gpu;
        chosen_per_page = per_page_gpu;
    }

    if (cfg.force_ple_on_cpu || pages < 64u) {
        size_t fixed_cpu = 0;
        size_t per_page_cpu = 0;
        const size_t pages_cpu = probe_pages(/*ple_on_gpu=*/false, fixed_cpu, per_page_cpu);
        chosen_ple_gpu = false;
        pages = pages_cpu;
        chosen_fixed = fixed_cpu;
        chosen_per_page = per_page_cpu;
    }

    res.ple_table_on_gpu = chosen_ple_gpu;
    res.fixed_non_kv_bytes = chosen_fixed;
    res.per_page_bytes = chosen_per_page;

    if (explicit_kv_cap && cfg.max_kv_pages > 0 && pages > cfg.max_kv_pages) {
        pages = cfg.max_kv_pages;
        res.capped_by_explicit = true;
    }
    res.resolved_max_kv_pages = pages;
    res.kv_cache_bytes = pages * chosen_per_page;

    if (pages < 2u) {
        res.error = "insufficient free VRAM for auto KV cache sizing (resolved < 2 pages; "
                    "budget=" + std::to_string(res.budget_for_engine_bytes) +
                    " B, fixed_non_kv=" + std::to_string(chosen_fixed) + " B)";
        return res;
    }
    res.ok = true;
    return res;
}

StepTrace trace_forward_step(const EngineConfig& cfg,
                             uint64_t step_index,
                             bool is_prefill,
                             size_t batch_size,
                             size_t total_tokens,
                             bool greedy,
                             size_t page_copy_ops,
                             size_t state_copy_ops) {
    StepTrace tr{};
    tr.step_index = step_index;
    tr.is_prefill = is_prefill;
    tr.is_decode = !is_prefill;
    tr.batch_size = batch_size;
    tr.total_tokens = total_tokens;
    tr.page_copy_ops = page_copy_ops;
    tr.state_copy_ops = state_copy_ops;

    if (!is_prefill && cfg.enable_cuda_graphs) {
        const size_t bucket = select_bucket_from_cfg(cfg, batch_size);
        if (bucket > 0) {
            tr.used_cuda_graph = true;
            tr.cuda_graph_bucket = bucket;
        }
    }

    // Embedding gather on primary stream.
    tr.primary_kernel_launches += 1;
    tr.estimated_graph_nodes += 1;
    // 写时复制异步设备到设备拷贝操作（在层前向计算前执行）。
    tr.estimated_graph_nodes += page_copy_ops * (kQsaLayers * 2u) +
                                state_copy_ops * (kGdnLayers * 2u + 1u + kQsaLayers * 2u);

    tr.layers.reserve(kLayers);
    for (size_t i = 0; i < kLayers; ++i) {
        LayerLaunchTrace lt{};
        lt.layer_index = i;
        lt.is_qsa = is_qsa_layer(i);
        lt.has_ple = (i == kPleLayer);

        // Layer-1 PLE: hc_combine + dequant_scale + kv_proj GEMM + ple_gate + dilated_conv
        if (lt.has_ple) {
            tr.ple_layers_executed += 1;
            lt.primary_launches += 5; // combine + dequant + kv_proj + gate + conv
            lt.graph_nodes += 6;      // includes async H2D memcpy node (when pre-staged)
        }

        // Pre-mixer HC: (combine_norm or rmsnorm) + packed_down_inject + silu + up + gate_mix
        lt.primary_launches += 5;
        lt.graph_nodes += 5;

        if (lt.is_qsa) {
            tr.qsa_layers_executed += 1;
            // qkv_idx_proj (1 fused GEMM for M==1, 2 GEMMs for M>1) +
            // qsa_prepare (3 kernels: main/iq, compress_k, raw_tail) +
            // raw_tail gather/scatter (2) +
            // qsa_index_score (1) + qsa_topk512 (1) +
            // qsa_sparse_attn_{decode(2 w/ splitK),prefill(1)} + o_proj (1)
            const size_t qkv_prim = 1;
            const size_t qkv_aux = (!is_prefill || total_tokens == 1) ? 0 : (cfg.enable_dual_stream ? 1 : 0);
            const size_t qkv_extra_prim = (total_tokens > 1 && !cfg.enable_dual_stream) ? 1 : 0;
            const size_t attn_launches = is_prefill ? 1 : (batch_size <= 32 ? 2 : 1);
            lt.primary_launches += qkv_prim + qkv_extra_prim + 2 + 3 + 2 + attn_launches + 1;
            lt.aux_launches += qkv_aux;
            if (qkv_aux > 0) {
                lt.dual_stream_overlaps += 1;
                lt.graph_nodes += 2; // fork + join events
            }
            lt.graph_nodes += qkv_prim + qkv_extra_prim + qkv_aux + 2 + 3 + 2 + attn_launches + 1;
        } else {
            tr.gdn_layers_executed += 1;
            // GDN: in_proj_qkvz || in_proj_ba (dual-stream) +
            // decode: conv1d_decode + recurrent_decode_fused_norm (2 kernels)
            // prefill: conv1d_prefill + cp_local + cp_fixup + out_rmsnorm_gate (4 kernels)
            // + out_proj (1)
            const size_t core_launches = is_prefill ? 4 : 2;
            if (cfg.enable_dual_stream) {
                lt.primary_launches += 1 + core_launches + 1;
                lt.aux_launches += 1; // in_proj_ba overlapped with in_proj_qkvz
                lt.dual_stream_overlaps += 1;
                tr.dual_stream_gdn_overlaps += 1;
                lt.graph_nodes += 1 + 1 + 2 + core_launches + 1; // +2 for fork/join events
            } else {
                lt.primary_launches += 2 + core_launches + 1;
                lt.graph_nodes += 2 + core_launches + 1;
            }
        }

        // Pre-MLP HC: combine_norm + packed_down_inject + silu + up + gate_mix
        lt.primary_launches += 5;
        lt.graph_nodes += 5;

        // MoE: router + topk + quant_a1 + routed_fp8 + (shared_expert on aux if dual-stream)
        tr.moe_layers_executed += 1;
        if (cfg.enable_dual_stream) {
            const size_t routed_kernels = is_prefill ? 7 : 5;
            const size_t shared_kernels = 4; // gate_up + silu_mul + down + gate_dot
            lt.primary_launches += routed_kernels;
            lt.aux_launches += shared_kernels;
            lt.dual_stream_overlaps += 1;
            tr.dual_stream_moe_overlaps += 1;
            lt.graph_nodes += routed_kernels + shared_kernels + 2; // +2 fork/join events
        } else {
            const size_t moe_kernels = is_prefill ? 11 : 9;
            lt.primary_launches += moe_kernels;
            lt.graph_nodes += moe_kernels;
        }

        tr.primary_kernel_launches += lt.primary_launches;
        tr.aux_kernel_launches += lt.aux_launches;
        tr.estimated_graph_nodes += lt.graph_nodes;
        tr.layers.push_back(lt);
    }

    // Final HC: combine_norm + down + silu + up + gate_mix (5 kernels)
    tr.primary_kernel_launches += 5;
    tr.estimated_graph_nodes += 5;

    // LM Head + selection:
    if (total_tokens == 1 && greedy) {
        tr.used_greedy_m1_fast_path = true;
        tr.used_full_lm_head_sampler = false;
        tr.primary_kernel_launches += 2; // fused lm_head_greedy_argmax (partial + final reduce)
        tr.estimated_graph_nodes += 2;
    } else {
        tr.used_greedy_m1_fast_path = false;
        tr.used_full_lm_head_sampler = true;
        const size_t select_rows = (is_prefill && total_tokens != batch_size) ? 1 : 0;
        const size_t sample_kernels = greedy ? 2 : 8; // greedy argmax (2) vs full radix sample (~8)
        tr.primary_kernel_launches += select_rows + 1 + sample_kernels;
        tr.estimated_graph_nodes += select_rows + 1 + sample_kernels;
    }

    tr.total_kernel_launches = tr.primary_kernel_launches + tr.aux_kernel_launches;
    return tr;
}

namespace {

inline std::vector<int32_t> to_i32_tokens(std::span<const int64_t> ids) {
    std::vector<int32_t> out;
    out.reserve(ids.size());
    for (int64_t id : ids) {
        if (id < 0 || id >= static_cast<int64_t>(kVocab)) {
            throw std::invalid_argument("token id out of vocab range [0, 248320)");
        }
        out.push_back(static_cast<int32_t>(id));
    }
    return out;
}

inline void finalize_dry_run_stats(const EngineConfig& cfg,
                                   const SessionPool& pool,
                                   const Scheduler& sched,
                                   EngineDryRunStats& stats) {
    stats.session_stats = pool.stats();
    stats.scheduler_stats = sched.stats();
    stats.mtp_stats = stats.scheduler_stats.aggregate_mtp;
    stats.mtp_depth = cfg.mtp_depth;
    stats.mtp_drafted_tokens = stats.mtp_stats.drafted_tokens;
    stats.mtp_accepted_tokens = stats.mtp_stats.accepted_tokens;
    stats.total_steps = stats.step_traces.size();
    std::unordered_set<size_t> bucket_set;
    for (const auto& st : stats.step_traces) {
        stats.total_layers_executed += st.layers.size();
        stats.total_dual_stream_gdn_overlaps += st.dual_stream_gdn_overlaps;
        stats.total_dual_stream_moe_overlaps += st.dual_stream_moe_overlaps;
        stats.total_page_copy_ops += st.page_copy_ops;
        stats.total_state_copy_ops += st.state_copy_ops;
        if (st.ple_layers_executed > 0) stats.ple_h2d_transfers += st.ple_layers_executed;
        if (st.used_greedy_m1_fast_path) stats.greedy_m1_fast_path_steps += 1;
        if (st.used_full_lm_head_sampler) stats.full_sampler_steps += 1;
        if (st.used_cuda_graph) {
            stats.cuda_graph_launches += 1;
            bucket_set.insert(st.cuda_graph_bucket);
        } else {
            stats.eager_launches += 1;
        }
        if (st.is_prefill) {
            stats.prefill_steps += 1;
        } else {
            stats.decode_steps += 1;
        }
    }
    stats.cuda_graph_buckets_used.assign(bucket_set.begin(), bucket_set.end());
    std::sort(stats.cuda_graph_buckets_used.begin(), stats.cuda_graph_buckets_used.end());
    stats.gdn_layers_per_step = kGdnLayers;
    stats.qsa_layers_per_step = kQsaLayers;
    stats.ple_layer_index = kPleLayer;
}

} // namespace

EngineDryRunStats dry_run_step(const EngineConfig& cfg,
                               std::span<const int64_t> prompt_ids,
                               size_t gen_tokens,
                               bool greedy) {
    if (prompt_ids.empty()) {
        throw std::invalid_argument("dry_run_step: prompt_ids must be non-empty");
    }
    EngineDryRunStats stats{};
    stats.memory_plan = plan_engine_memory(cfg);
    stats.prompt_tokens = prompt_ids.size();
    stats.gen_tokens = gen_tokens;

    SessionPoolConfig spc{};
    spc.max_pages = cfg.max_kv_pages;
    spc.max_state_slots = cfg.max_resident_states;
    spc.config_hash = cfg.config_hash;
    spc.enable_prefix_cache = cfg.enable_prefix_cache;
    spc.enable_resident_tail = cfg.enable_resident_tail;
    spc.enable_checkpoints = cfg.enable_checkpoints;
    spc.checkpoint_interval = cfg.checkpoint_interval;
    SessionPool pool(spc);

    SchedulerConfig sc{};
    sc.max_batched_tokens = cfg.max_batched_tokens;
    sc.max_batch_size = cfg.max_batch_size;
    sc.max_prefill_chunk = cfg.max_batched_tokens;
    sc.mtp_depth = cfg.mtp_depth;
    sc.cuda_graph_buckets = effective_cuda_graph_buckets(cfg);
    Scheduler sched(sc);

    std::vector<int32_t> prompt_i32 = to_i32_tokens(prompt_ids);
    const SessionId sid = pool.create_session(cfg.config_hash);
    const PrefixMatch pm = pool.lookup_prefix(prompt_i32, cfg.config_hash);
    stats.prefix_matched_tokens = pm.matched_tokens;
    stats.recompute_tokens = pm.recompute_tokens;
    stats.aligned_vllm_recompute_tokens = pm.aligned_vllm_recompute_tokens;
    stats.resident_tail_saved_tokens = pm.resident_tail_saved_tokens;
    if (!pool.attach_prefix(sid, pm, prompt_i32)) {
        throw std::runtime_error("dry_run_step: attach_prefix failed");
    }
    pool.set_active(sid, true);

    const size_t max_new = std::max<size_t>(1u, gen_tokens);
    const ScheduleStatus st = sched.enqueue(1, sid, prompt_i32, max_new, pm.matched_tokens);
    if (st != ScheduleStatus::Ok) {
        throw std::runtime_error("dry_run_step: enqueue failed");
    }

    ScheduleOutput so;
    while (!sched.empty()) {
        sched.schedule_step(so);
        if (so.items.empty()) break;

        size_t page_copies = 0;
        size_t state_copies = 0;
        for (const auto& item : so.items) {
            const size_t write_end = item.start_pos + item.num_tokens;
            auto wp = pool.prepare_write(item.session_id, write_end);
            if (!wp.has_value()) {
                throw std::runtime_error("dry_run_step: prepare_write failed");
            }
            page_copies += wp->page_copies.size();
            state_copies += wp->state_copy.has_value() ? 1u : 0u;
        }

        const bool is_prefill = so.has_prefill;
        stats.step_traces.push_back(trace_forward_step(
            cfg, so.step_index, is_prefill,
            so.items.size(), so.total_scheduled_tokens,
            greedy, page_copies, state_copies));

        for (const auto& item : so.items) {
            if (item.is_prefill) {
                std::span<const int32_t> chunk(prompt_i32.data() + item.start_pos, item.num_tokens);
                pool.commit_tokens(item.session_id, chunk);
                const size_t emitted = (item.is_last_prefill_chunk && gen_tokens > 0) ? 1u : 0u;
                const bool done_gen = item.is_last_prefill_chunk && (gen_tokens <= 1);
                sched.on_step_complete(item.request_id, item.num_tokens, emitted, done_gen);
            } else {
                SchedulerRequest* req = sched.find_request(item.request_id);
                size_t committed = 1;
                if (req != nullptr && cfg.mtp_depth > 0) {
                    req->mtp.reset(req->total_len());
                    if (req->mtp.begin_draft()) {
                        const size_t rem = req->max_new_tokens > req->generated_tokens
                                               ? req->max_new_tokens - req->generated_tokens
                                               : 1u;
                        const size_t n_draft = std::min(cfg.mtp_depth, rem > 0 ? rem - 1u : 0u);
                        for (size_t d = 0; d < n_draft; ++d) {
                            req->mtp.push_draft_token(static_cast<int32_t>((item.start_pos + d) % kVocab));
                        }
                        req->mtp.begin_verify();
                        auto vr = req->mtp.resolve_verify_count(
                            n_draft, static_cast<int32_t>((item.start_pos + n_draft) % kVocab));
                        if (vr.has_value()) {
                            committed = std::min(vr->committed_tokens.size(), rem);
                        }
                    }
                }
                std::vector<int32_t> gen_chunk(committed, 42);
                pool.commit_tokens(item.session_id, gen_chunk);
                const bool done = (req != nullptr) && (req->generated_tokens + committed >= gen_tokens);
                sched.on_step_complete(item.request_id, item.num_tokens, committed, done);
            }
        }
    }

    finalize_dry_run_stats(cfg, pool, sched, stats);
    return stats;
}

EngineDryRunStats dry_run_resident_tail_reuse(const EngineConfig& cfg,
                                              std::span<const int64_t> base_prompt_ids,
                                              std::span<const int64_t> extended_prompt_ids,
                                              size_t gen_tokens,
                                              bool greedy) {
    if (base_prompt_ids.empty() || extended_prompt_ids.size() <= base_prompt_ids.size()) {
        throw std::invalid_argument("dry_run_resident_tail_reuse: invalid prompt lengths");
    }
    EngineDryRunStats stats{};
    stats.memory_plan = plan_engine_memory(cfg);
    stats.prompt_tokens = extended_prompt_ids.size();
    stats.gen_tokens = gen_tokens;

    SessionPoolConfig spc{};
    spc.max_pages = cfg.max_kv_pages;
    spc.max_state_slots = cfg.max_resident_states;
    spc.config_hash = cfg.config_hash;
    spc.enable_prefix_cache = cfg.enable_prefix_cache;
    spc.enable_resident_tail = cfg.enable_resident_tail;
    spc.enable_checkpoints = cfg.enable_checkpoints;
    SessionPool pool(spc);

    SchedulerConfig sc{};
    sc.max_batched_tokens = cfg.max_batched_tokens;
    sc.max_batch_size = cfg.max_batch_size;
    sc.max_prefill_chunk = cfg.max_batched_tokens;
    sc.mtp_depth = cfg.mtp_depth;
    sc.cuda_graph_buckets = effective_cuda_graph_buckets(cfg);
    Scheduler sched(sc);

    // 第一步：将基础提示词提交到常驻会话。
    const std::vector<int32_t> base_i32 = to_i32_tokens(base_prompt_ids);
    const std::vector<int32_t> ext_i32 = to_i32_tokens(extended_prompt_ids);
    const SessionId sid = pool.create_session(cfg.config_hash);
    if (!pool.prepare_write(sid, base_i32.size()).has_value()) {
        throw std::runtime_error("dry_run_resident_tail_reuse: base prepare_write failed");
    }
    if (!pool.commit_tokens(sid, base_i32)) {
        throw std::runtime_error("dry_run_resident_tail_reuse: base commit failed");
    }
    pool.set_active(sid, false);

    // 第二步：查找扩展提示词——必须精确命中常驻尾部（避免按 2176 对齐重新计算）。
    const PrefixMatch pm = pool.lookup_prefix(ext_i32, cfg.config_hash, sid);
    stats.prefix_matched_tokens = pm.matched_tokens;
    stats.recompute_tokens = pm.recompute_tokens;
    stats.aligned_vllm_recompute_tokens = pm.aligned_vllm_recompute_tokens;
    stats.resident_tail_saved_tokens = pm.resident_tail_saved_tokens;

    const SessionId sid2 = pool.create_session(cfg.config_hash);
    if (!pool.attach_prefix(sid2, pm, ext_i32)) {
        throw std::runtime_error("dry_run_resident_tail_reuse: attach_prefix failed");
    }
    pool.set_active(sid2, true);

    const ScheduleStatus st = sched.enqueue(1, sid2, ext_i32, std::max<size_t>(1u, gen_tokens), pm.matched_tokens);
    if (st != ScheduleStatus::Ok) {
        throw std::runtime_error("dry_run_resident_tail_reuse: enqueue failed");
    }

    ScheduleOutput so;
    while (!sched.empty()) {
        sched.schedule_step(so);
        if (so.items.empty()) break;
        size_t page_copies = 0;
        size_t state_copies = 0;
        for (const auto& item : so.items) {
            auto wp = pool.prepare_write(item.session_id, item.start_pos + item.num_tokens);
            if (!wp.has_value()) {
                throw std::runtime_error("dry_run_resident_tail_reuse: prepare_write failed");
            }
            page_copies += wp->page_copies.size();
            state_copies += wp->state_copy.has_value() ? 1u : 0u;
        }
        stats.step_traces.push_back(trace_forward_step(
            cfg, so.step_index, so.has_prefill,
            so.items.size(), so.total_scheduled_tokens,
            greedy, page_copies, state_copies));
        for (const auto& item : so.items) {
            if (item.is_prefill) {
                std::span<const int32_t> chunk(ext_i32.data() + item.start_pos, item.num_tokens);
                pool.commit_tokens(item.session_id, chunk);
                const size_t emitted = (item.is_last_prefill_chunk && gen_tokens > 0) ? 1u : 0u;
                sched.on_step_complete(item.request_id, item.num_tokens, emitted,
                                       item.is_last_prefill_chunk && gen_tokens <= 1);
            } else {
                const int32_t tok = 99;
                pool.commit_tokens(item.session_id, std::span<const int32_t>(&tok, 1));
                SchedulerRequest* req = sched.find_request(item.request_id);
                const bool done = (req != nullptr) && (req->generated_tokens + 1 >= gen_tokens);
                sched.on_step_complete(item.request_id, item.num_tokens, 1, done);
            }
        }
    }

    finalize_dry_run_stats(cfg, pool, sched, stats);
    return stats;
}

EngineDryRunStats dry_run_cow_fork(const EngineConfig& cfg,
                                   std::span<const int64_t> base_prompt_ids,
                                   std::span<const int64_t> branch_a_ext_ids,
                                   std::span<const int64_t> branch_b_ext_ids,
                                   size_t gen_tokens,
                                   bool greedy) {
    if (base_prompt_ids.empty() || branch_a_ext_ids.empty() || branch_b_ext_ids.empty()) {
        throw std::invalid_argument("dry_run_cow_fork: inputs must be non-empty");
    }
    EngineDryRunStats stats{};
    stats.memory_plan = plan_engine_memory(cfg);
    stats.prompt_tokens = base_prompt_ids.size() + branch_a_ext_ids.size() + branch_b_ext_ids.size();
    stats.gen_tokens = gen_tokens * 2u;

    SessionPoolConfig spc{};
    spc.max_pages = cfg.max_kv_pages;
    spc.max_state_slots = cfg.max_resident_states;
    spc.config_hash = cfg.config_hash;
    spc.enable_prefix_cache = cfg.enable_prefix_cache;
    spc.enable_resident_tail = cfg.enable_resident_tail;
    SessionPool pool(spc);

    SchedulerConfig sc{};
    sc.max_batched_tokens = cfg.max_batched_tokens;
    sc.max_batch_size = cfg.max_batch_size;
    sc.max_prefill_chunk = cfg.max_batched_tokens;
    sc.mtp_depth = cfg.mtp_depth;
    sc.cuda_graph_buckets = effective_cuda_graph_buckets(cfg);
    Scheduler sched(sc);

    const std::vector<int32_t> base_i32 = to_i32_tokens(base_prompt_ids);
    const std::vector<int32_t> ext_a = to_i32_tokens(branch_a_ext_ids);
    const std::vector<int32_t> ext_b = to_i32_tokens(branch_b_ext_ids);

    // Commit parent session.
    const SessionId parent = pool.create_session(cfg.config_hash);
    if (!pool.prepare_write(parent, base_i32.size()).has_value()) {
        throw std::runtime_error("dry_run_cow_fork: parent prepare_write failed");
    }
    if (!pool.commit_tokens(parent, base_i32)) {
        throw std::runtime_error("dry_run_cow_fork: parent commit failed");
    }

    // O(1) 写时复制分叉（真正修改前不执行数据拷贝）。
    const SessionId child_a = pool.fork_session(parent);
    const SessionId child_b = pool.fork_session(parent);
    if (child_a == kInvalidSession || child_b == kInvalidSession) {
        throw std::runtime_error("dry_run_cow_fork: fork_session failed");
    }
    pool.set_active(child_a, true);
    pool.set_active(child_b, true);

    std::vector<int32_t> full_a = base_i32;
    full_a.insert(full_a.end(), ext_a.begin(), ext_a.end());
    std::vector<int32_t> full_b = base_i32;
    full_b.insert(full_b.end(), ext_b.begin(), ext_b.end());

    sched.enqueue(1, child_a, full_a, std::max<size_t>(1u, gen_tokens), base_i32.size());
    sched.enqueue(2, child_b, full_b, std::max<size_t>(1u, gen_tokens), base_i32.size());

    ScheduleOutput so;
    while (!sched.empty()) {
        sched.schedule_step(so);
        if (so.items.empty()) break;
        size_t page_copies = 0;
        size_t state_copies = 0;
        for (const auto& item : so.items) {
            auto wp = pool.prepare_write(item.session_id, item.start_pos + item.num_tokens);
            if (!wp.has_value()) {
                throw std::runtime_error("dry_run_cow_fork: prepare_write failed");
            }
            page_copies += wp->page_copies.size();
            state_copies += wp->state_copy.has_value() ? 1u : 0u;
        }
        stats.step_traces.push_back(trace_forward_step(
            cfg, so.step_index, so.has_prefill,
            so.items.size(), so.total_scheduled_tokens,
            greedy, page_copies, state_copies));
        for (const auto& item : so.items) {
            const auto& full = (item.request_id == 1) ? full_a : full_b;
            if (item.is_prefill) {
                std::span<const int32_t> chunk(full.data() + item.start_pos, item.num_tokens);
                pool.commit_tokens(item.session_id, chunk);
                const size_t emitted = (item.is_last_prefill_chunk && gen_tokens > 0) ? 1u : 0u;
                sched.on_step_complete(item.request_id, item.num_tokens, emitted,
                                       item.is_last_prefill_chunk && gen_tokens <= 1);
            } else {
                const int32_t tok = (item.request_id == 1) ? 101 : 202;
                pool.commit_tokens(item.session_id, std::span<const int32_t>(&tok, 1));
                SchedulerRequest* req = sched.find_request(item.request_id);
                const bool done = (req != nullptr) && (req->generated_tokens + 1 >= gen_tokens);
                sched.on_step_complete(item.request_id, item.num_tokens, 1, done);
            }
        }
    }

    finalize_dry_run_stats(cfg, pool, sched, stats);
    return stats;
}

bool validate_mixed_forward_inputs(const EngineForwardInputs& in, std::string* err) {
    auto fail = [&](const char* msg) -> bool {
        if (err != nullptr) {
            *err = msg;
        }
        return false;
    };
    if (in.num_seqs <= 0) {
        return fail("validate_mixed_forward_inputs: num_seqs must be > 0");
    }
    if (in.total_tokens <= 0) {
        return fail("validate_mixed_forward_inputs: total_tokens must be > 0");
    }
    if (in.num_decode_seqs <= 0 || in.num_prefill_seqs <= 0) {
        return fail("validate_mixed_forward_inputs: num_decode_seqs and num_prefill_seqs must both be > 0");
    }
    if (static_cast<int64_t>(in.num_decode_seqs) + static_cast<int64_t>(in.num_prefill_seqs) !=
        static_cast<int64_t>(in.num_seqs)) {
        return fail("validate_mixed_forward_inputs: num_decode_seqs + num_prefill_seqs != num_seqs");
    }
    if (in.decode_mtp_tokens_per_seq < 1 ||
        in.decode_mtp_tokens_per_seq > static_cast<int>(kMtpMaxDraftSteps + 1u)) {
        return fail("validate_mixed_forward_inputs: decode_mtp_tokens_per_seq must be in [1, 6]");
    }
    const int64_t decode_tokens_64 =
        static_cast<int64_t>(in.num_decode_seqs) *
        static_cast<int64_t>(in.decode_mtp_tokens_per_seq);
    if (static_cast<int64_t>(in.total_tokens) <= decode_tokens_64) {
        return fail("validate_mixed_forward_inputs: total_tokens must be > num_decode_seqs * decode_mtp_tokens_per_seq");
    }
    const int decode_tokens = static_cast<int>(decode_tokens_64);
    const int prefill_tokens = in.total_tokens - decode_tokens;
    if (prefill_tokens < in.num_prefill_seqs) {
        return fail("validate_mixed_forward_inputs: prefill tokens must be >= num_prefill_seqs");
    }
    if (in.max_prefill_seq_len <= 0) {
        return fail("validate_mixed_forward_inputs: max_prefill_seq_len must be > 0");
    }
    if (in.max_prefill_seq_len > prefill_tokens) {
        return fail("validate_mixed_forward_inputs: max_prefill_seq_len exceeds prefill tokens");
    }
    if (in.prefill_cu_seqlens_q == nullptr) {
        return fail("validate_mixed_forward_inputs: prefill_cu_seqlens_q must be non-null");
    }
    if (in.prefill_seq_ids == nullptr) {
        return fail("validate_mixed_forward_inputs: prefill_seq_ids must be non-null");
    }
    if (in.total_chunks < 0) {
        return fail("validate_mixed_forward_inputs: total_chunks must be >= 0");
    }
    if (in.total_chunks > 0 && in.chunk_offsets == nullptr) {
        return fail("validate_mixed_forward_inputs: total_chunks > 0 requires non-null chunk_offsets");
    }
    if (in.max_visible_blocks_decode < 0 || in.max_visible_blocks_prefill < 0) {
        return fail("validate_mixed_forward_inputs: max_visible_blocks_{decode,prefill} must be >= 0");
    }
    if (in.num_emit_seqs < -1) {
        return fail("validate_mixed_forward_inputs: num_emit_seqs must be >= -1");
    }
    if (in.num_emit_seqs == 0) {
        return fail("validate_mixed_forward_inputs: num_emit_seqs == 0 is invalid in mixed mode");
    }
    const int max_emit = decode_tokens + in.num_prefill_seqs;
    if (in.num_emit_seqs > max_emit) {
        return fail("validate_mixed_forward_inputs: num_emit_seqs exceeds decode_tokens + num_prefill_seqs");
    }
    if (in.num_emit_seqs > 0 && in.emit_token_indices == nullptr) {
        return fail("validate_mixed_forward_inputs: num_emit_seqs > 0 requires non-null emit_token_indices");
    }
    return true;
}

// ============================================================================
// CUDA / SM120 Q4Engine Implementation
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

namespace {

// Per-engine 4-slot pinned host ring for async Layer-1 PLE prior uploads so
// cudaMemcpyAsync never falls back to synchronous pageable staging.
struct PinnedPlePriorsStaging {
    static constexpr size_t kSlots = 4;
    struct Slot {
        int64_t* ptr = nullptr;
        size_t cap = 0;
        cudaEvent_t done_evt = nullptr;
        bool in_flight = false;
    };
    std::array<Slot, kSlots> slots{};
    size_t cursor = 0;

    int64_t* acquire(size_t need_elems,
                     cudaStream_t stream,
                     cudaEvent_t*& out_evt,
                     bool*& out_in_flight) {
        Slot& slot = slots[cursor];
        cursor = (cursor + 1u) % kSlots;
        if (slot.in_flight && slot.done_evt != nullptr) {
            Q4_CHECK(cudaEventSynchronize(slot.done_evt));
            slot.in_flight = false;
        }
        if (slot.ptr == nullptr || slot.cap < need_elems) {
            if (slot.ptr != nullptr) {
                Q4_CHECK(cudaStreamSynchronize(stream));
                cudaFreeHost(slot.ptr);
                slot.ptr = nullptr;
                slot.cap = 0;
            }
            const size_t alloc_elems = std::max<size_t>(need_elems, 128u);
            Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&slot.ptr),
                                   alloc_elems * sizeof(int64_t),
                                   cudaHostAllocDefault));
            slot.cap = alloc_elems;
        }
        if (slot.done_evt == nullptr) {
            Q4_CHECK(cudaEventCreateWithFlags(&slot.done_evt, cudaEventDisableTiming));
        }
        out_evt = &slot.done_evt;
        out_in_flight = &slot.in_flight;
        return slot.ptr;
    }

    void release() noexcept {
        for (auto& slot : slots) {
            if (slot.done_evt != nullptr) {
                cudaEventDestroy(slot.done_evt);
                slot.done_evt = nullptr;
            }
            if (slot.ptr != nullptr) {
                cudaFreeHost(slot.ptr);
                slot.ptr = nullptr;
            }
            slot.cap = 0;
            slot.in_flight = false;
        }
        cursor = 0;
    }

    ~PinnedPlePriorsStaging() { release(); }
};

std::mutex& ple_priors_staging_mutex() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const Q4Engine*, std::unique_ptr<PinnedPlePriorsStaging>>&
ple_priors_staging_registry() {
    static std::unordered_map<const Q4Engine*, std::unique_ptr<PinnedPlePriorsStaging>> reg;
    return reg;
}

PinnedPlePriorsStaging& ple_priors_staging_for(const Q4Engine* engine) {
    std::lock_guard<std::mutex> lock(ple_priors_staging_mutex());
    auto& entry = ple_priors_staging_registry()[engine];
    if (!entry) {
        entry = std::make_unique<PinnedPlePriorsStaging>();
    }
    return *entry;
}

void release_ple_priors_staging(const Q4Engine* engine) noexcept {
    try {
        std::lock_guard<std::mutex> lock(ple_priors_staging_mutex());
        ple_priors_staging_registry().erase(engine);
    } catch (...) {
    }
}

// Replicates embed_tokens[token_ids[t]] across all 4 HC streams into [M, 8192] BF16.
__global__ void embed_tokens_gather_kernel(
    const int64_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ out_hc,
    int total_tokens,
    int hidden_size,
    int hc_streams) {
    const int vec_w = hidden_size / 8; // 256 uint4 vectors per row
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_vecs = total_tokens * vec_w;
    if (idx >= total_vecs) return;
    const int tok = idx / vec_w;
    const int col = idx % vec_w;
    const int64_t tid = eng_ld_ca_s64(token_ids + tok);
    const uint4* src = reinterpret_cast<const uint4*>(embed_table + tid * hidden_size);
    const uint4 v = src[col];
    uint4* dst = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * hidden_size * hc_streams);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s < hc_streams) {
            dst[s * vec_w + col] = v;
        }
    }
}

// Selects the last token row per sequence using cu_seqlens_q [num_seqs + 1].
__global__ void copy_last_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ cu_seqlens_q,
    __nv_bfloat16* __restrict__ dst,
    int num_seqs,
    int hidden_size) {
    const int vec_w = hidden_size / 8;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_seqs * vec_w) return;
    const int seq = idx / vec_w;
    const int col = idx % vec_w;
    const int last_tok = eng_ld_ca_s32(cu_seqlens_q + seq + 1) - 1;
    const uint4* s = reinterpret_cast<const uint4*>(src + static_cast<size_t>(last_tok) * hidden_size);
    uint4* d = reinterpret_cast<uint4*>(dst + static_cast<size_t>(seq) * hidden_size);
    d[col] = eng_ld_ca_uint4(s + col);
}

// Gathers arbitrary token rows specified by row_indices[0..num_rows-1] into [num_rows, hidden_size].
// 使用一致性全局读取（eng_ld_ca_s32 / eng_ld_ca_uint4），不用非一致性只读纹理缓存，零原子操作，零寄存器溢出。
__global__ void gather_rows_by_index_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_indices,
    __nv_bfloat16* __restrict__ dst,
    int num_rows,
    int total_tokens,
    int hidden_size) {
    const int vec_w = hidden_size / 8;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_rows * vec_w) return;
    const int row = idx / vec_w;
    const int col = idx % vec_w;
    const int tok = eng_ld_ca_s32(row_indices + row);
    if (tok < 0 || tok >= total_tokens) return;
    const uint4* s = reinterpret_cast<const uint4*>(src + static_cast<size_t>(tok) * hidden_size);
    uint4* d = reinterpret_cast<uint4*>(dst + static_cast<size_t>(row) * hidden_size);
    d[col] = eng_ld_ca_uint4(s + col);
}

// 在常驻状态槽与稠密 [num_seqs] 布局之间聚合/散写 QSA 原始尾部环条目。
// When has_initial_states[seq] == 0 (fresh request or reused freed slot), zero-fills dense buffers
// to guarantee 100% isolation from previously-freed state slots.
__global__ void gather_qsa_raw_tail_kernel(
    const __nv_bfloat16* __restrict__ pool_k,
    const int64_t* __restrict__ pool_pos,
    const int32_t* __restrict__ state_indices,
    const uint8_t* __restrict__ has_initial_states,
    __nv_bfloat16* __restrict__ dense_k,
    int64_t* __restrict__ dense_pos,
    int num_seqs,
    bool copy_pos) {
    const int seq = blockIdx.x;
    const int tid = threadIdx.x;
    if (seq >= num_seqs) return;
    const int slot = eng_ld_ca_s32(state_indices + seq);
    const bool has_init = (slot >= 0) &&
        (has_initial_states == nullptr || eng_ld_ca_u8(has_initial_states + seq) != 0u);
    uint4* dk = reinterpret_cast<uint4*>(
        dense_k + static_cast<size_t>(seq) * kEngineRawTailRingSlots * 128u);
    if (!has_init) {
        if (tid < 64) {
            dk[tid] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (copy_pos && dense_pos != nullptr && tid < 12) {
            dense_pos[seq * 12 + tid] = 0;
        }
        return;
    }
    const uint4* sk = reinterpret_cast<const uint4*>(
        pool_k + static_cast<size_t>(slot) * kEngineRawTailRingSlots * 128u);
    // 4 * 128 BF16 = 1024 B = 64 uint4 vectors.
    if (tid < 64) {
        dk[tid] = eng_ld_ca_uint4(sk + tid);
    }
    if (copy_pos && pool_pos != nullptr && dense_pos != nullptr && tid < 12) {
        dense_pos[seq * 12 + tid] = eng_ld_ca_s64(pool_pos + slot * 12 + tid);
    }
}

__global__ void scatter_qsa_raw_tail_kernel(
    const __nv_bfloat16* __restrict__ dense_k,
    const int64_t* __restrict__ dense_pos,
    const int32_t* __restrict__ state_indices,
    __nv_bfloat16* __restrict__ pool_k,
    int64_t* __restrict__ pool_pos,
    int num_seqs,
    bool copy_pos) {
    const int seq = blockIdx.x;
    const int tid = threadIdx.x;
    if (seq >= num_seqs) return;
    const int slot = eng_ld_ca_s32(state_indices + seq);
    if (slot < 0) return;
    const uint4* sk = reinterpret_cast<const uint4*>(
        dense_k + static_cast<size_t>(seq) * kEngineRawTailRingSlots * 128u);
    uint4* dk = reinterpret_cast<uint4*>(
        pool_k + static_cast<size_t>(slot) * kEngineRawTailRingSlots * 128u);
    if (tid < 64) {
        dk[tid] = eng_ld_ca_uint4(sk + tid);
    }
    if (copy_pos && pool_pos != nullptr && dense_pos != nullptr && tid < 12) {
        pool_pos[slot * 12 + tid] = eng_ld_ca_s64(dense_pos + seq * 12 + tid);
    }
}

// 128 位宽写回存储（不使用会立即淘汰缓存的写回指令）。
__device__ __forceinline__ void st_cs_uint4(uint4* ptr, uint4 v) {
    asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// Device-indexed snapshot kernels for zero-replay batched MTP verification rollback.
// blockIdx.y indexes verify lane b in [0, B-1]; reads src slot from state_indices[b] on device
// and writes snapshot slot (snap_base + b * snap_stride + step). Zero host sync.
__global__ void snapshot_ple_state_kernel(
    __nv_bfloat16* __restrict__ pool,
    const int32_t* __restrict__ state_indices,
    int snap_base,
    int snap_stride,
    int step) {
    constexpr int kPleVecs = (9 * 8192) / 8; // 9,216 uint4 vectors (147,456 B)
    const int b = static_cast<int>(blockIdx.y);
    const int src_slot = eng_ld_ca_s32(state_indices + b);
    if (src_slot < 0) return;
    const int dst_slot = snap_base + b * snap_stride + step;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
        pool + static_cast<size_t>(src_slot) * 9u * 8192u);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(
        pool + static_cast<size_t>(dst_slot) * 9u * 8192u);
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < kPleVecs; i += stride) {
        st_cs_uint4(dst + i, eng_ld_ca_uint4(src + i));
    }
}

// Lightweight conv-only device-indexed snapshot kernel used with
// launch_gdn_recurrent_verify_multistep (which writes FP32 SSM snapshots directly
// from registers). Copies 48 KiB (3,072 uint4 vectors) per lane.
__global__ void snapshot_gdn_conv_state_kernel(
    __nv_bfloat16* __restrict__ conv_pool,
    const int32_t* __restrict__ state_indices,
    int snap_base,
    int snap_stride,
    int step) {
    constexpr int kConvVecs = (8192 * 3) / 8; // 3,072 uint4 vectors (48 KiB)
    const int b = static_cast<int>(blockIdx.y);
    const int src_slot = eng_ld_ca_s32(state_indices + b);
    if (src_slot < 0) return;
    const int dst_slot = snap_base + b * snap_stride + step;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const uint4* __restrict__ c_src = reinterpret_cast<const uint4*>(
        conv_pool + static_cast<size_t>(src_slot) * 8192u * 3u);
    uint4* __restrict__ c_dst = reinterpret_cast<uint4*>(
        conv_pool + static_cast<size_t>(dst_slot) * 8192u * 3u);
    for (int i = idx; i < kConvVecs; i += stride) {
        st_cs_uint4(c_dst + i, eng_ld_ca_uint4(c_src + i));
    }
}

// SSM-only device-indexed snapshot kernel used at chunk boundaries when verify_steps > 6
// (conv snapshots are already captured per step). Resolves both src & dst through ssm_slot_map
// when non-null to stay 100% consistent with O(1) zero-copy GDN SSM rollback.
__global__ void snapshot_gdn_ssm_state_kernel(
    float* __restrict__ ssm_pool,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ ssm_slot_map,
    int snap_base,
    int snap_stride,
    int step) {
    constexpr int kSsmVecs = (32 * 128 * 128) / 4; // 131,072 uint4 vectors (2 MiB)
    const int b = static_cast<int>(blockIdx.y);
    const int logical_src = eng_ld_ca_s32(state_indices + b);
    if (logical_src < 0) return;
    const int logical_dst = snap_base + b * snap_stride + step;
    const int src_slot =
        (ssm_slot_map != nullptr) ? eng_ld_ca_s32(ssm_slot_map + logical_src) : logical_src;
    const int dst_slot =
        (ssm_slot_map != nullptr) ? eng_ld_ca_s32(ssm_slot_map + logical_dst) : logical_dst;
    if (src_slot < 0 || dst_slot < 0) return;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const uint4* __restrict__ s_src = reinterpret_cast<const uint4*>(
        ssm_pool + static_cast<size_t>(src_slot) * 32u * 128u * 128u);
    uint4* __restrict__ s_dst = reinterpret_cast<uint4*>(
        ssm_pool + static_cast<size_t>(dst_slot) * 32u * 128u * 128u);
    #pragma unroll 4
    for (int i = idx; i < kSsmVecs; i += stride) {
        st_cs_uint4(s_dst + i, eng_ld_ca_uint4(s_src + i));
    }
}

__global__ void snapshot_gdn_state_kernel(
    float* __restrict__ ssm_pool,
    __nv_bfloat16* __restrict__ conv_pool,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ ssm_slot_map,
    int snap_base,
    int snap_stride,
    int step) {
    constexpr int kSsmVecs = (32 * 128 * 128) / 4; // 131,072 uint4 vectors (2 MiB)
    constexpr int kConvVecs = (8192 * 3) / 8;      // 3,072 uint4 vectors (48 KiB)
    const int b = static_cast<int>(blockIdx.y);
    const int logical_src = eng_ld_ca_s32(state_indices + b);
    if (logical_src < 0) return;
    const int logical_dst = snap_base + b * snap_stride + step;
    const int ssm_src =
        (ssm_slot_map != nullptr) ? eng_ld_ca_s32(ssm_slot_map + logical_src) : logical_src;
    const int ssm_dst =
        (ssm_slot_map != nullptr) ? eng_ld_ca_s32(ssm_slot_map + logical_dst) : logical_dst;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if (ssm_src >= 0 && ssm_dst >= 0) {
        const uint4* __restrict__ s_src = reinterpret_cast<const uint4*>(
            ssm_pool + static_cast<size_t>(ssm_src) * 32u * 128u * 128u);
        uint4* __restrict__ s_dst = reinterpret_cast<uint4*>(
            ssm_pool + static_cast<size_t>(ssm_dst) * 32u * 128u * 128u);
        #pragma unroll 4
        for (int i = idx; i < kSsmVecs; i += stride) {
            st_cs_uint4(s_dst + i, eng_ld_ca_uint4(s_src + i));
        }
    }
    const uint4* __restrict__ c_src = reinterpret_cast<const uint4*>(
        conv_pool + static_cast<size_t>(logical_src) * 8192u * 3u);
    uint4* __restrict__ c_dst = reinterpret_cast<uint4*>(
        conv_pool + static_cast<size_t>(logical_dst) * 8192u * 3u);
    for (int i = idx; i < kConvVecs; i += stride) {
        st_cs_uint4(c_dst + i, eng_ld_ca_uint4(c_src + i));
    }
}

__global__ void snapshot_dense_raw_tail_to_slot_kernel(
    const __nv_bfloat16* __restrict__ dense_k,
    const int64_t* __restrict__ dense_pos,
    __nv_bfloat16* __restrict__ pool_k,
    int64_t* __restrict__ pool_pos,
    int snap_base,
    int snap_stride,
    int step,
    bool copy_pos) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int dst_slot = snap_base + b * snap_stride + step;
    const uint4* sk = reinterpret_cast<const uint4*>(
        dense_k + static_cast<size_t>(b) * kEngineRawTailRingSlots * 128u);
    uint4* dk = reinterpret_cast<uint4*>(
        pool_k + static_cast<size_t>(dst_slot) * kEngineRawTailRingSlots * 128u);
    if (tid < 64) {
        dk[tid] = eng_ld_ca_uint4(sk + tid);
    }
    if (copy_pos && pool_pos != nullptr && dense_pos != nullptr && tid < 12) {
        pool_pos[static_cast<size_t>(dst_slot) * 12u + tid] =
            eng_ld_ca_s64(dense_pos + static_cast<size_t>(b) * 12u + tid);
    }
}

// Single-block fused staging + GPU PLE hash & gather kernel for zero-sync pipelined B=1 MTP verify.
// 融合单次主机到显存传输的解码图元数据散写与 GPU PLE n-gram 聚合（B_pad 取值 [1..32]）。
// 将 7 次小型 H2D cudaMemcpyAsync、wait_ple_h2d_if_pending、CPU 端 PLE 哈希及独立 PLE H2D
// 合并为 1 次连续固定内存拷贝和 1 次核函数启动。
// 网格: 1，块大小 256。零本地显存/栈帧，不使用会立即淘汰缓存的写回指令，可变缓冲不用非一致性只读纹理缓存。
__global__ __launch_bounds__(256, 4) void decode_graph_prepare_meta_and_ple_kernel(
    const Q4Engine::DecodeGraphLaneMeta* __restrict__ lanes,
    int batch_size,
    int64_t* __restrict__ dst_token_ids,
    int64_t* __restrict__ dst_positions,
    int32_t* __restrict__ dst_positions_i32,
    int32_t* __restrict__ dst_state_indices,
    int32_t* __restrict__ dst_seq_lens,
    int32_t* __restrict__ dst_visible_blocks,
    uint8_t* __restrict__ dst_has_initial_states,
    const Q4Engine::GpuPleHashConstants* __restrict__ ple_consts,
    const uint8_t* __restrict__ ple_table_gpu,
    uint8_t* __restrict__ ple_device_raw) {
    __shared__ uint64_t s_row_ids[Q4Engine::kDecodeGraphMetaMaxBatch * kPleHeads];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < batch_size) {
        const Q4Engine::DecodeGraphLaneMeta* lane = lanes + tid;
        dst_token_ids[tid] = eng_ld_ca_s64(&lane->token_id);
        dst_positions[tid] = eng_ld_ca_s64(&lane->position);
        dst_positions_i32[tid] = eng_ld_ca_s32(&lane->position_i32);
        dst_state_indices[tid] = eng_ld_ca_s32(&lane->state_index);
        dst_seq_lens[tid] = eng_ld_ca_s32(&lane->seq_len);
        dst_visible_blocks[tid] = eng_ld_ca_s32(&lane->visible_blocks);
        dst_has_initial_states[tid] = eng_ld_ca_u8(&lane->has_initial_state);
    }

    const int total_rows = batch_size * static_cast<int>(kPleHeads);
    const uint64_t a = eng_ld_ca_u64(&ple_consts->multipliers[0]);
    const uint64_t b_mul = eng_ld_ca_u64(&ple_consts->multipliers[1]);
    const uint64_t c_mul = eng_ld_ca_u64(&ple_consts->multipliers[2]);
    for (int row = tid; row < total_rows; row += 256) {
        const int lane_idx = row >> 4;
        const int h = row & 15;
        const Q4Engine::DecodeGraphLaneMeta* lane = lanes + lane_idx;
        const int64_t x = eng_ld_ca_s64(&lane->token_id);
        const int64_t prev1 = eng_ld_ca_s64(&lane->ple_prior_1);
        const int64_t prev0 = eng_ld_ca_s64(&lane->ple_prior_0);
        const uint64_t pair = static_cast<uint64_t>(x) * a ^ static_cast<uint64_t>(prev1) * b_mul;
        int64_t key = 0;
        if (h < static_cast<int>(kPleHeads / 2u)) {
            key = static_cast<int64_t>(pair);
        } else {
            const int64_t older = (prev1 == q4::PleTable::eos) ? q4::PleTable::eos : prev0;
            key = static_cast<int64_t>(pair ^ static_cast<uint64_t>(older) * c_mul);
        }
        const uint64_t d = eng_ld_ca_u64(&ple_consts->d[h]);
        const uint64_t m_lo = eng_ld_ca_u64(&ple_consts->m_lo[h]);
        const uint64_t neg_bias = eng_ld_ca_u64(&ple_consts->neg_bias[h]);
        const int32_t shift = eng_ld_ca_s32(&ple_consts->shift[h]);
        const int64_t off = eng_ld_ca_s64(&ple_consts->offsets[h]);
        s_row_ids[row] =
            static_cast<uint64_t>(off + eng_ple_fast_rem_nonneg(key, d, m_lo, neg_bias, shift));
    }
    __syncthreads();

    const int total_vecs32 = total_rows * 4;
    for (int idx = tid; idx < total_vecs32; idx += 256) {
        const int row = idx >> 2;
        const int vec = idx & 3;
        const uint64_t src_off = s_row_ids[row] * 128ull + static_cast<uint64_t>(vec) * 32ull;
        const eng_u32x8 v = eng_ld_en_v8(ple_table_gpu + src_off);
        eng_st_wb_v8(ple_device_raw + static_cast<size_t>(idx) * 32u, v);
    }
}

// GPU-resident prefill and mixed PLE n-gram hash and 256-bit FP8 gather.
// Grid: M (1 CTA per token), Block: 64 (2 warps = 64 vec32 = 16 heads * 128 B = 2048 B/token).
// Zero spills, 128 B SMEM, bit-identical to PleTable::ids via Hacker's Delight fast mod.
__global__ __launch_bounds__(64, 8) void prefill_ple_hash_and_gather_kernel(
    const int64_t* __restrict__ token_ids,       // [M]
    const int32_t* __restrict__ seq_ids,         // [M]
    const int32_t* __restrict__ cu_seqlens_q,    // [B + 1]
    const int64_t* __restrict__ seq_priors,      // [B, 2] (prior_0, prior_1)
    int num_tokens,
    const Q4Engine::GpuPleHashConstants* __restrict__ ple_consts,
    const uint8_t* __restrict__ ple_table_gpu,
    uint8_t* __restrict__ ple_device_raw) {
    __shared__ uint64_t s_row_ids[kPleHeads];
    const int t = static_cast<int>(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);

    if (tid < static_cast<int>(kPleHeads)) {
        const int b = eng_ld_ca_s32(seq_ids + t);
        const int seq_start = eng_ld_ca_s32(cu_seqlens_q + b);
        const int local_t = t - seq_start;
        const int64_t x = eng_ld_ca_s64(token_ids + t);
        const int64_t prev1 = (local_t >= 1)
                                  ? eng_ld_ca_s64(token_ids + (t - 1))
                                  : eng_ld_ca_s64(seq_priors + b * 2 + 1);
        const int64_t prev0 = (local_t >= 2)
                                  ? eng_ld_ca_s64(token_ids + (t - 2))
                                  : ((local_t == 1) ? eng_ld_ca_s64(seq_priors + b * 2 + 1)
                                                    : eng_ld_ca_s64(seq_priors + b * 2 + 0));
        const uint64_t a = eng_ld_ca_u64(&ple_consts->multipliers[0]);
        const uint64_t b_mul = eng_ld_ca_u64(&ple_consts->multipliers[1]);
        const uint64_t c_mul = eng_ld_ca_u64(&ple_consts->multipliers[2]);
        const uint64_t pair = static_cast<uint64_t>(x) * a ^ static_cast<uint64_t>(prev1) * b_mul;
        int64_t key = 0;
        if (tid < static_cast<int>(kPleHeads / 2u)) {
            key = static_cast<int64_t>(pair);
        } else {
            const int64_t older = (prev1 == q4::PleTable::eos) ? q4::PleTable::eos : prev0;
            key = static_cast<int64_t>(pair ^ static_cast<uint64_t>(older) * c_mul);
        }
        const uint64_t d = eng_ld_ca_u64(&ple_consts->d[tid]);
        const uint64_t m_lo = eng_ld_ca_u64(&ple_consts->m_lo[tid]);
        const uint64_t neg_bias = eng_ld_ca_u64(&ple_consts->neg_bias[tid]);
        const int32_t shift = eng_ld_ca_s32(&ple_consts->shift[tid]);
        const int64_t off = eng_ld_ca_s64(&ple_consts->offsets[tid]);
        s_row_ids[tid] =
            static_cast<uint64_t>(off + eng_ple_fast_rem_nonneg(key, d, m_lo, neg_bias, shift));
    }
    __syncthreads();

    const int head = tid >> 2;
    const int vec = tid & 3;
    const uint64_t src_off = s_row_ids[head] * 128ull + static_cast<uint64_t>(vec) * 32ull;
    const eng_u32x8 v = eng_ld_en_v8(ple_table_gpu + src_off);
    const size_t dst_off =
        (static_cast<size_t>(t) * static_cast<size_t>(kPleHeads) * 4u + static_cast<size_t>(tid)) * 32u;
    eng_st_wb_v8(ple_device_raw + dst_off, v);
}

// 为混合批投机验证初始化解码段 [0, B_d) 的稀疏注意力元数据。
__global__ void init_mixed_mtp_qsa_meta_kernel(
    const int32_t* __restrict__ final_seq_lens,
    int32_t* __restrict__ out_step_seq_lens,
    int32_t* __restrict__ out_step_cu,
    int32_t* __restrict__ out_step_sids,
    int num_decode_seqs,
    int steps) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = num_decode_seqs * steps;
    if (tid < total) {
        const int t = tid / num_decode_seqs;
        const int b = tid % num_decode_seqs;
        out_step_seq_lens[tid] = eng_ld_ca_s32(final_seq_lens + b) - (steps - 1 - t);
    }
    if (tid < num_decode_seqs) {
        out_step_sids[tid] = tid;
        out_step_cu[tid] = tid;
    }
    if (tid == num_decode_seqs) {
        out_step_cu[num_decode_seqs] = num_decode_seqs;
    }
}

// ============================================================================
// Single-launch fused PLE dilated conv verify multistep (steps in 1..8, B >= 1)
// 用一次通过提前启动信号衔接的核函数替代 8 次 ple_dilated_conv_decode_pdl + 7 次 snapshot_ple_state + D2D 拷贝
// （寄存器保存 9 抽头环，零栈帧/本地显存溢出）。
// ============================================================================
__device__ __forceinline__ float eng_ple_sigmoid_fast(float x) {
    // Match the single-token PLE convolution in hc.cu, including rounding.
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ uint2 eng_ld_en_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.L1::evict_normal.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 eng_ld_nc_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

template <bool kPdlWait>
__global__ __launch_bounds__(64, 8) void ple_dilated_conv_verify_multistep_kernel(
    const __nv_bfloat16* __restrict__ normed_x,       // [steps * B, 8192]
    __nv_bfloat16* __restrict__ conv_state,           // [total_slots, 9, 8192]
    const __nv_bfloat16* __restrict__ conv_weights,   // [8192, 4]
    const __nv_bfloat16* __restrict__ gated_residual, // [steps * B, 8192]
    const __nv_bfloat16* __restrict__ outer_residual, // [steps * B, 8192]
    __nv_bfloat16* __restrict__ out_hidden,           // [steps * B, 8192]
    const int32_t* __restrict__ state_indices,        // [B]
    const uint8_t* __restrict__ has_initial_states,   // [B] nullable
    int steps,
    int batch_size,
    int snap_base_slot,
    int snap_stride,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int channels,
    const int32_t* __restrict__ cu_seqlens_q = nullptr) {
    const int b = static_cast<int>(blockIdx.x);
    const int col = (static_cast<int>(blockIdx.y) * 64 + static_cast<int>(threadIdx.x)) * 4;
    if (b >= batch_size || col >= channels) return;

    // 在等待前序核函数完成同步之前，先预取只读的卷积权重 conv_weights [col..col+3, 0..3]。
    // Layout of conv_weights is [channels, 4] BF16 (row-major: 4 taps per channel).
    // Transpose 4x4 into w0..w3 each holding uint2 (4 BF16s across channels col..col+3).
    uint2 cw0 = eng_ld_nc_u2(conv_weights + static_cast<int64_t>(col + 0) * 4);
    uint2 cw1 = eng_ld_nc_u2(conv_weights + static_cast<int64_t>(col + 1) * 4);
    uint2 cw2 = eng_ld_nc_u2(conv_weights + static_cast<int64_t>(col + 2) * 4);
    uint2 cw3 = eng_ld_nc_u2(conv_weights + static_cast<int64_t>(col + 3) * 4);
    const uint32_t w0_lo = __byte_perm(cw0.x, cw1.x, 0x5410u);
    const uint32_t w0_hi = __byte_perm(cw2.x, cw3.x, 0x5410u);
    const uint32_t w1_lo = __byte_perm(cw0.x, cw1.x, 0x7632u);
    const uint32_t w1_hi = __byte_perm(cw2.x, cw3.x, 0x7632u);
    const uint32_t w2_lo = __byte_perm(cw0.y, cw1.y, 0x5410u);
    const uint32_t w2_hi = __byte_perm(cw2.y, cw3.y, 0x5410u);
    const uint32_t w3_lo = __byte_perm(cw0.y, cw1.y, 0x7632u);
    const uint32_t w3_hi = __byte_perm(cw2.y, cw3.y, 0x7632u);

    if constexpr (kPdlWait) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
#endif
    }

    const int sid = eng_ld_ca_s32(state_indices + b);
    if (sid < 0) return;
    const int row_start = (cu_seqlens_q != nullptr) ? eng_ld_ca_s32(cu_seqlens_q + b) : 0;
    const int lane_steps =
        (cu_seqlens_q != nullptr) ? (eng_ld_ca_s32(cu_seqlens_q + b + 1) - row_start) : steps;
    if (lane_steps <= 0) return;
    const bool has_init = (has_initial_states == nullptr) || (eng_ld_ca_u8(has_initial_states + b) != 0u);
    __nv_bfloat16* base_st = conv_state + static_cast<int64_t>(sid) * state_slot_stride + col;

    uint2 s[9];
    if (has_init) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            s[k] = eng_ld_en_u2(base_st + static_cast<int64_t>(k) * state_time_stride);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            s[k] = make_uint2(0u, 0u);
        }
    }

    const float2 w0f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0_lo));
    const float2 w0f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0_hi));
    const float2 w1f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1_lo));
    const float2 w1f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1_hi));
    const float2 w2f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2_lo));
    const float2 w2f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2_hi));
    const float2 w3f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w3_lo));
    const float2 w3f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w3_hi));

    for (int t = 0; t < lane_steps; ++t) {
        const int64_t tok_idx =
            (cu_seqlens_q != nullptr)
                ? static_cast<int64_t>(row_start + t)
                : (static_cast<int64_t>(t) * static_cast<int64_t>(batch_size) + static_cast<int64_t>(b));
        const int64_t row_off = tok_idx * static_cast<int64_t>(channels) + col;
        const uint2 cur_x = eng_ld_en_u2(normed_x + row_off);
        const uint2 g_v = eng_ld_en_u2(gated_residual + row_off);
        const uint2 o_v = eng_ld_en_u2(outer_residual + row_off);

        auto eval_pair = [&](uint32_t p0, uint32_t p3, uint32_t p6, uint32_t px,
                             uint32_t pg, uint32_t po,
                             float2 wf0, float2 wf1, float2 wf2, float2 wf3) -> uint32_t {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p0));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p3));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p6));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&px));
            const float a0 = fmaf(wf3.x, f3.x, fmaf(wf2.x, f2.x, fmaf(wf1.x, f1.x, wf0.x * f0.x)));
            const float a1 = fmaf(wf3.y, f3.y, fmaf(wf2.y, f2.y, fmaf(wf1.y, f1.y, wf0.y * f0.y)));
            const float2 cf = __bfloat1622float2(__floats2bfloat162_rn(a0, a1));
            const __nv_bfloat162 co2 = __floats2bfloat162_rn(
                cf.x * eng_ple_sigmoid_fast(cf.x), cf.y * eng_ple_sigmoid_fast(cf.y));
            const float2 cof = __bfloat1622float2(co2);
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
            const float2 of = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&po));
            const float2 pf = __bfloat1622float2(__floats2bfloat162_rn(gf.x + cof.x, gf.y + cof.y));
            const __nv_bfloat162 res = __floats2bfloat162_rn(of.x + pf.x, of.y + pf.y);
            uint32_t bits;
            static_assert(sizeof(res) == sizeof(bits));
            std::memcpy(&bits, &res, sizeof(bits));
            return bits;
        };

        uint2 out_v;
        out_v.x = eval_pair(s[0].x, s[3].x, s[6].x, cur_x.x, g_v.x, o_v.x, w0f0, w1f0, w2f0, w3f0);
        out_v.y = eval_pair(s[0].y, s[3].y, s[6].y, cur_x.y, g_v.y, o_v.y, w0f1, w1f1, w2f1, w3f1);
        *reinterpret_cast<uint2*>(out_hidden + row_off) = out_v;

        // Shift 9-tap ring in registers.
        s[0] = s[1]; s[1] = s[2]; s[2] = s[3]; s[3] = s[4];
        s[4] = s[5]; s[5] = s[6]; s[6] = s[7]; s[7] = s[8];
        s[8] = cur_x;

        if (snap_base_slot >= 0 && t < lane_steps - 1) {
            const int snap_slot = snap_base_slot + b * snap_stride + t;
            __nv_bfloat16* snap_st =
                conv_state + static_cast<int64_t>(snap_slot) * state_slot_stride + col;
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                *reinterpret_cast<uint2*>(snap_st + static_cast<int64_t>(k) * state_time_stride) = s[k];
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        *reinterpret_cast<uint2*>(base_st + static_cast<int64_t>(k) * state_time_stride) = s[k];
    }
}

inline void launch_ple_dilated_conv_verify_multistep_pdl(
    const __nv_bfloat16* normed_x,
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* conv_weights,
    const __nv_bfloat16* gated_residual,
    const __nv_bfloat16* outer_residual,
    __nv_bfloat16* out_hidden,
    const int32_t* state_indices,
    const uint8_t* has_initial_states,
    int steps,
    int batch_size,
    int snap_base_slot,
    int snap_stride,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int channels,
    cudaStream_t stream,
    bool pdl_wait,
    const int32_t* cu_seqlens_q = nullptr) {
    if ((cu_seqlens_q == nullptr && steps <= 0) || batch_size <= 0) return;
    const dim3 grid(static_cast<unsigned>(batch_size), static_cast<unsigned>((channels + 255) / 256));
    if (pdl_wait) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(64);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        Q4_CHECK(cudaLaunchKernelEx(
            &cfg, ple_dilated_conv_verify_multistep_kernel<true>,
            normed_x, conv_state, conv_weights, gated_residual, outer_residual, out_hidden,
            state_indices, has_initial_states, steps, batch_size, snap_base_slot, snap_stride,
            state_slot_stride, state_time_stride, channels, cu_seqlens_q));
    } else {
        ple_dilated_conv_verify_multistep_kernel<false><<<grid, 64, 0, stream>>>(
            normed_x, conv_state, conv_weights, gated_residual, outer_residual, out_hidden,
            state_indices, has_initial_states, steps, batch_size, snap_base_slot, snap_stride,
            state_slot_stride, state_time_stride, channels, cu_seqlens_q);
        Q4_CHECK(cudaGetLastError());
    }
}

// ============================================================================
// DFlash2 5-layer capture, B=1 prepare/PLE, and lossless greedy/stochastic verify kernels
// ============================================================================

// Copies block_in [num_rows, 2048] BF16 into target_aux [num_rows, 10240] BF16
// at column offset capture_slot * 2048 (capture_slot in 0..4 for layers {20,24,28,32,36}).
// Grid: (num_rows), Block: 256 (8 BF16 = 16B per thread -> 2048 BF16/row in 1 vectorized pass).
__global__ __launch_bounds__(256, 4) void capture_dflash_layer_hidden_kernel(
    const q4::BF16* __restrict__ block_in,
    q4::BF16* __restrict__ target_aux,
    int num_rows,
    int capture_slot) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_rows) return;
    const int vec = static_cast<int>(threadIdx.x); // 0..255 -> 8 BF16 each = 2048
    const uint4* src = reinterpret_cast<const uint4*>(
        block_in + static_cast<size_t>(row) * kHidden) + vec;
    uint4* dst = reinterpret_cast<uint4*>(
        target_aux + static_cast<size_t>(row) * kEngineDFlash2TargetAuxDim +
        static_cast<size_t>(capture_slot) * kHidden) + vec;
    *dst = *src;
}

// Extracts strided [M, 64] BF16 GDN b/a slice from fused [M, 12352] qkvzba output
// into packed [M, 64] BF16 dflash_gdn_ba_all_ layer buffer for stride-2/mode>=1 verify rollback.
// 64 BF16 = 128 B = 8 x uint4 per row -> 8 threads/row, 32 rows per 256-thread CTA (1 CTA for M<=32).
__global__ __launch_bounds__(256, 4) void copy_gdn_ba_strided_kernel(
    const q4::BF16* __restrict__ src_ba,
    q4::BF16* __restrict__ dst_ba,
    int num_rows,
    int src_stride) {
    const int row = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x >> 3);
    if (row >= num_rows) return;
    const int vec = static_cast<int>(threadIdx.x & 7); // 0..7 -> 8 BF16 each = 64
    const uint4* src = reinterpret_cast<const uint4*>(
        src_ba + static_cast<size_t>(row) * static_cast<size_t>(src_stride)) + vec;
    uint4* dst = reinterpret_cast<uint4*>(
        dst_ba + static_cast<size_t>(row) * kGdnBaRows) + vec;
    *dst = *src;
}

} // namespace

Q4Engine::ResidentWeights::ResidentWeights(const EngineConfig& cfg)
    : model(cfg.model_dir, cfg.index_path),
      weights(model, [&]() {
          LoadOptions opts{};
          opts.model_dir = cfg.model_dir;
          opts.num_threads = 12u;
          opts.enable_readahead = true;
          opts.ple_max_staging_tokens = std::max<size_t>(1u, cfg.max_batched_tokens);
          opts.ple_table_on_gpu = cfg.ple_table_on_gpu;
          opts.pin_full_ple_table = cfg.pin_full_ple_table;
          return opts;
      }()) {
    if (cfg.mtp_depth > 0) {
        LoadOptions mopts{};
        mopts.model_dir = cfg.model_dir;
        mopts.num_threads = 12u;
        mopts.enable_readahead = true;
        mopts.load_experts = true;
        mtp = std::make_unique<MtpWeights>(model, mopts);
    }
}

Q4Engine::Q4Engine(const EngineConfig& cfg)
    : Q4Engine(cfg, nullptr) {}

Q4Engine::Q4Engine(const EngineConfig& cfg, std::shared_ptr<ResidentWeights> resident)
    : cfg_(cfg),
      mem_plan_(plan_engine_memory(cfg_)),
      resident_(resident ? std::move(resident) : std::make_shared<ResidentWeights>(cfg_)),
      model_(resident_->model),
      weights_(resident_->weights),
      mtp_weights_(resident_->mtp),
#ifdef Q4_ENGINE_HAS_DFLASH2
      dflash_model_(resident_->dflash),
#endif
      arena_(mem_plan_.scratch_arena_bytes),
      sessions_([&]() {
          SessionPoolConfig spc{};
          spc.max_pages = cfg_.max_kv_pages;
          spc.max_state_slots = cfg_.max_resident_states;
          spc.config_hash = cfg_.config_hash;
          spc.enable_prefix_cache = cfg_.enable_prefix_cache;
          spc.enable_resident_tail = cfg_.enable_resident_tail;
          spc.enable_checkpoints = cfg_.enable_checkpoints;
          spc.checkpoint_interval = cfg_.checkpoint_interval;
          return spc;
      }()),
      scheduler_([&]() {
          SchedulerConfig sc{};
          sc.max_batched_tokens = cfg_.max_batched_tokens;
          sc.max_batch_size = cfg_.max_batch_size;
          sc.max_prefill_chunk = cfg_.max_batched_tokens;
          sc.mtp_depth = cfg_.speculation_enabled ? cfg_.mtp_depth : 0u;
          sc.cuda_graph_buckets = effective_cuda_graph_buckets(cfg_);
          return sc;
      }()),
      mtp_(cfg_.mtp_depth),
      dflash_precommit_enabled_(read_dflash_precommit_env()),
      dflash_overlap_rollback_mode_(read_dflash_overlap_rollback_mode_env()),
      dflash_async_fallback_commit_enabled_(read_dflash_async_fallback_commit_env()),
      dflash_tree_mode_(parse_dflash_tree_mode(std::getenv("Q4_DFLASH_TREE"))),
      enable_stage_profile_(cfg_.enable_stage_profile) {
    try {
    if (!mem_plan_.fits_vram) {
        throw std::runtime_error(
            "Q4Engine VRAM budget exceeded: need " + std::to_string(mem_plan_.total_vram_bytes) +
            " B > capacity " + std::to_string(mem_plan_.vram_capacity_bytes) + " B");
    }

    if (cfg_.mtp_depth > 0 && cfg_.dflash_enabled()) {
        throw std::invalid_argument(
            "Q4Engine: dflash_model_dir and mtp_depth > 0 are mutually exclusive");
    }

    // Bind primary, auxiliary, and DFlash2 precommit cuBLAS handles with strict FP32 accumulation.
    primary_blas_.bind(primary_stream_);
    aux_blas_.bind(aux_stream_);
    dflash_precommit_blas_.bind(dflash_precommit_stream_);
    EngineWeights::enforce_fp32_accumulation(primary_blas_.handle);
    EngineWeights::enforce_fp32_accumulation(aux_blas_.handle);
    EngineWeights::enforce_fp32_accumulation(dflash_precommit_blas_.handle);
    if (enable_stage_profile_) {
        ensure_stage_profile_events_allocated();
        stage_prof_report_.enabled = true;
    }

    // Default DFlash2 GDN verify to Zero-Snapshot Out-of-Place (mode=2, eliminates 240 MiB/step);
    // runtime A/B toggle via Q4_GDN_VERIFY_MODE=zero|midpoint|stride2|all.
    dflash_configured_gdn_mode_ = dflash_configured_gdn_verify_mode();

    transfer_stream_ = CudaStream::create(cudaStreamNonBlocking);
    transfer_sync_event_ = CudaEvent::create(cudaEventDisableTiming);

    allocate_persistent_pools();
    allocate_mtp_pools();
    allocate_dflash_pools();
    init_gdn_decode_scratch();
    init_gpu_ple_hash_constants();
    ple_ngram_ids_.resize(weights_.ple_staging().max_tokens() * kPleHeads);

    // Build shared [1M, 64] BF16 M-RoPE table once at initialization.
    qsa_build_rope_table(rope_table_, static_cast<int>(kMaxLength), primary_stream_);

    // Pre-warm cublasLt handle + strict-FP32 GPU kernel/context init + canonical prefill
    // heuristic entries during engine startup so lazy cuBLASLt initialization never
    // stalls the first timed prefill or live serve request.
    {
        auto scope = arena_.scope();
        constexpr size_t kWarmLtWsCap = size_t{32} << 20;
        const size_t avail0 =
            arena_.capacity() > arena_.used() ? (arena_.capacity() - arena_.used()) : 0u;
        const size_t warm_ws_bytes =
            (avail0 > (size_t{8} << 20)
                 ? std::min<size_t>(kWarmLtWsCap, avail0 - (size_t{8} << 20))
                 : 0u) &
            ~(kArenaAlignment - 1u);
        void* warm_ws =
            warm_ws_bytes > 0 ? arena_.alloc_bytes(warm_ws_bytes, kArenaAlignment) : nullptr;
        // Pre-populate CPU heuristic cache for canonical prefill shapes (512, 4096, 8192).
        constexpr std::array<std::pair<int, int>, 12> kPrefillNk = {{
            {static_cast<int>(kHcPackedRows), static_cast<int>(kHcDim)},
            {static_cast<int>(kHcDim), static_cast<int>(kHcRank)},
            {static_cast<int>(kPleKvRows), static_cast<int>(kPleEmbedDim)},
            {static_cast<int>(kGdnQkvzbaRows), static_cast<int>(kHidden)},
            {static_cast<int>(kGdnQkvzRows), static_cast<int>(kHidden)},
            {static_cast<int>(kGdnBaRows), static_cast<int>(kHidden)},
            {static_cast<int>(kHidden), static_cast<int>(kGdnOutCols)},
            {static_cast<int>(kQsaQkvIdxRows), static_cast<int>(kHidden)},
            {static_cast<int>(kExperts), static_cast<int>(kHidden)},
            {static_cast<int>(kExpertGateUpRows), static_cast<int>(kHidden)},
            {static_cast<int>(kHidden), static_cast<int>(kHidden)},
            {static_cast<int>(kHcRank), static_cast<int>(kHcDim)},
        }};
        for (int warm_m : {512, 4096, 8192}) {
            if (static_cast<size_t>(warm_m) > cfg_.max_batched_tokens) continue;
            for (const auto& [n, k] : kPrefillNk) {
                (void)warmup_gemm_bf16_lt(warm_m, n, k, warm_ws_bytes, primary_stream_);
            }
        }
        // 引擎启动时执行严格 FP32 gemm_bf16 预热调用，
        // 触发 cuBLASLt 上下文延迟初始化及 SM120 编译后显卡指令核函数模块加载。
        auto run_lt_warm = [&](int m, int n, int k) {
            const size_t x_elems = static_cast<size_t>(m) * static_cast<size_t>(k);
            const size_t w_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
            const size_t y_elems = static_cast<size_t>(m) * static_cast<size_t>(n);
            const size_t need = (x_elems + w_elems + y_elems) * sizeof(q4::BF16) + 1024u;
            if (arena_.capacity() <= arena_.used() || (arena_.capacity() - arena_.used()) < need) {
                return;
            }
            auto s = arena_.scope();
            q4::BF16* wx = arena_.alloc<q4::BF16>(x_elems);
            q4::BF16* ww = arena_.alloc<q4::BF16>(w_elems);
            q4::BF16* wy = arena_.alloc<q4::BF16>(y_elems);
            Q4_CHECK(cudaMemsetAsync(wx, 0, x_elems * sizeof(q4::BF16), primary_stream_));
            Q4_CHECK(cudaMemsetAsync(ww, 0, w_elems * sizeof(q4::BF16), primary_stream_));
            (void)warmup_gemm_bf16_lt(m, n, k, warm_ws_bytes, primary_stream_);
            gemm_bf16(primary_blas_.handle, wx, ww, wy,
                      m, n, k, warm_ws, warm_ws_bytes, primary_stream_, q4_get_device_sm_count());
        };
        run_lt_warm(128, 256, 256);
        if (cfg_.max_batched_tokens >= 4096u) {
            for (const auto& [n, k] : kPrefillNk) {
                run_lt_warm(4096, n, k);
            }
        }
        Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    }
    } catch (...) {
        cleanup_all_resources();
        throw;
    }
}

void Q4Engine::cleanup_all_resources() noexcept {
    if (primary_stream_.handle != nullptr) {
        (void)cudaStreamSynchronize(primary_stream_);
    }
    // An exception can interrupt a launch before its join event or in-flight flag is set.
    if (aux_stream_.handle != nullptr) {
        (void)cudaStreamSynchronize(aux_stream_);
    }
    if (transfer_stream_) {
        (void)cudaStreamSynchronize(transfer_stream_.get());
    }
    if (dflash_precommit_stream_.handle != nullptr) {
        (void)cudaStreamSynchronize(dflash_precommit_stream_);
    }
    dflash_precommit_in_flight_ = false;
    dflash_rollback_in_flight_ = false;
    free_stage_profile_events();
    destroy_cuda_graphs();
    free_dflash_pools();
    free_mtp_pools();
    free_persistent_pools();
    transfer_sync_event_.reset();
    transfer_stream_.reset();
}

Q4Engine::~Q4Engine() {
    cleanup_all_resources();
}

void Q4Engine::allocate_persistent_pools() {
    const size_t total_small_state_slots =
        cfg_.max_resident_states + spec_allocated_snapshot_slot_count();
    const size_t total_ssm_state_slots =
        cfg_.max_resident_states +
        (cfg_.dflash_enabled() ? dflash_gdn_ssm_allocated_snapshot_slot_count()
                               : spec_allocated_snapshot_slot_count());
    const size_t main_kv_bytes = cfg_.max_kv_pages * kEngineMainKvPagePerLayerBytes;
    const size_t idx_kv_bytes = cfg_.max_kv_pages * kEngineIndexKvPagePerLayerBytes;
    const size_t raw_tail_k_bytes =
        total_small_state_slots * kEngineRawTailRingSlots * 128u * sizeof(q4::BF16);
    const size_t raw_tail_pos_bytes =
        total_small_state_slots * kEngineRawTailRingSlots * 3u * sizeof(int64_t);

    for (size_t i = 0; i < kQsaLayers; ++i) {
        if (main_kv_bytes > 0) Q4_CHECK(cudaMalloc(&kv_main_caches_[i], main_kv_bytes));
        if (idx_kv_bytes > 0) Q4_CHECK(cudaMalloc(&kv_index_caches_[i], idx_kv_bytes));
        if (raw_tail_k_bytes > 0) {
            Q4_CHECK(cudaMalloc(&qsa_raw_tail_k_[i], raw_tail_k_bytes));
            Q4_CHECK(cudaMemsetAsync(qsa_raw_tail_k_[i], 0, raw_tail_k_bytes, primary_stream_));
        }
        if (raw_tail_pos_bytes > 0) {
            Q4_CHECK(cudaMalloc(&qsa_raw_tail_pos_[i], raw_tail_pos_bytes));
            Q4_CHECK(cudaMemsetAsync(qsa_raw_tail_pos_[i], 0, raw_tail_pos_bytes, primary_stream_));
        }
    }

    const size_t ssm_bytes = total_ssm_state_slots * 32u * 128u * 128u * sizeof(float);
    const size_t conv_bytes = total_small_state_slots * 8192u * 3u * sizeof(q4::BF16);
    for (size_t i = 0; i < kGdnLayers; ++i) {
        if (ssm_bytes > 0) {
            Q4_CHECK(cudaMalloc(&gdn_ssm_states_[i], ssm_bytes));
            Q4_CHECK(cudaMemsetAsync(gdn_ssm_states_[i], 0, ssm_bytes, primary_stream_));
        }
        if (conv_bytes > 0) {
            Q4_CHECK(cudaMalloc(&gdn_conv_states_[i], conv_bytes));
            Q4_CHECK(cudaMemsetAsync(gdn_conv_states_[i], 0, conv_bytes, primary_stream_));
        }
    }

    const size_t ple_bytes = total_small_state_slots * 9u * 8192u * sizeof(q4::BF16);
    if (ple_bytes > 0) {
        Q4_CHECK(cudaMalloc(&ple_conv_states_, ple_bytes));
        Q4_CHECK(cudaMemsetAsync(ple_conv_states_, 0, ple_bytes, primary_stream_));
    }

    // Populate tiny device pointer table (< 1 KiB) + StateCopyOp staging once at construction.
    Q4_CHECK(cudaMalloc(&gdn_ssm_ptrs_dev_, kGdnLayers * sizeof(float*)));
    Q4_CHECK(cudaMalloc(&gdn_conv_ptrs_dev_, kGdnLayers * sizeof(q4::BF16*)));
    Q4_CHECK(cudaMalloc(&qsa_raw_k_ptrs_dev_, kQsaLayers * sizeof(q4::BF16*)));
    Q4_CHECK(cudaMalloc(&qsa_raw_pos_ptrs_dev_, kQsaLayers * sizeof(int64_t*)));
    Q4_CHECK(cudaMemcpyAsync(gdn_ssm_ptrs_dev_, gdn_ssm_states_.data(),
                             kGdnLayers * sizeof(float*),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(gdn_conv_ptrs_dev_, gdn_conv_states_.data(),
                             kGdnLayers * sizeof(q4::BF16*),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(qsa_raw_k_ptrs_dev_, qsa_raw_tail_k_.data(),
                             kQsaLayers * sizeof(q4::BF16*),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(qsa_raw_pos_ptrs_dev_, qsa_raw_tail_pos_.data(),
                             kQsaLayers * sizeof(int64_t*),
                             cudaMemcpyHostToDevice, primary_stream_));
    state_copy_ops_cap_ = std::max<size_t>({cfg_.max_batch_size, kMtpMaxBatchSize, size_t{1}});
    Q4_CHECK(cudaMalloc(&state_copy_ops_dev_, state_copy_ops_cap_ * sizeof(DeviceStateCopyOp)));
    Q4_CHECK(cudaMemsetAsync(state_copy_ops_dev_, 0,
                             state_copy_ops_cap_ * sizeof(DeviceStateCopyOp), primary_stream_));

    // Identity-initialized logical->physical GDN SSM slot map for O(1) zero-copy rollback
    // plumbing (+ resolved state index scratch for non-verify GDN launchers).
    gdn_ssm_slot_map_size_ = total_ssm_state_slots;
    if (total_ssm_state_slots > 0) {
        Q4_CHECK(cudaMalloc(&gdn_ssm_slot_map_dev_, total_ssm_state_slots * sizeof(int32_t)));
        std::vector<int32_t> id_map(total_ssm_state_slots);
        for (size_t i = 0; i < total_ssm_state_slots; ++i) {
            id_map[i] = static_cast<int32_t>(i);
        }
        Q4_CHECK(cudaMemcpyAsync(gdn_ssm_slot_map_dev_, id_map.data(),
                                 total_ssm_state_slots * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
    }
    const size_t max_resolved_b = std::max<size_t>({cfg_.max_batch_size, kMtpMaxBatchSize, size_t{1}});
    Q4_CHECK(cudaMalloc(&gdn_resolved_state_indices_dev_, max_resolved_b * sizeof(int32_t)));
    Q4_CHECK(cudaMemsetAsync(gdn_resolved_state_indices_dev_, 0,
                             max_resolved_b * sizeof(int32_t), primary_stream_));

    Q4_CHECK(cudaMalloc(&rope_table_, kEngineRopeTableBytes));

    // Pre-allocate fixed device I/O buffers for CUDA Graph decode buckets.
    if (cfg_.enable_cuda_graphs) {
        Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&decode_graph_meta_host_),
                               kDecodeGraphMetaMaxBatch * sizeof(DecodeGraphLaneMeta),
                               cudaHostAllocDefault));
        Q4_CHECK(cudaMalloc(&decode_graph_meta_dev_,
                            kDecodeGraphMetaMaxBatch * sizeof(DecodeGraphLaneMeta)));
        init_pinned_graph_metadata(decode_graph_meta_host_, kDecodeGraphMetaMaxBatch);
        Q4_CHECK(cudaMemsetAsync(decode_graph_meta_dev_, 0,
                                 kDecodeGraphMetaMaxBatch * sizeof(DecodeGraphLaneMeta),
                                 primary_stream_));
        graph_buckets_.reserve(mem_plan_.graph_buckets.size());
        for (const auto& bp : mem_plan_.graph_buckets) {
            const size_t b = bp.bucket_size;
            GraphBucketBuffers& buf = graph_buckets_.emplace_back();
            buf.bucket_size = b;
            Q4_CHECK(cudaMalloc(&buf.token_ids, b * sizeof(int64_t)));
            Q4_CHECK(cudaMalloc(&buf.positions, b * sizeof(int64_t)));
            Q4_CHECK(cudaMalloc(&buf.positions_i32, b * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&buf.seq_ids, b * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&buf.state_indices, b * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&buf.cu_seqlens_q, (b + 1u) * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&buf.seq_lens, b * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&buf.visible_blocks, b * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&buf.block_table,
                                b * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&buf.has_initial_states, b * sizeof(uint8_t)));
            Q4_CHECK(cudaMalloc(&buf.out_token_ids, b * sizeof(int32_t)));
            // Greedy and top-K compact graphs never materialize full logits.
            // Full-logits replay on the worker still uses the logical bucket.
            if (b > 1 && !compact_ar_bucket(cfg_, b)) {
                Q4_CHECK(cudaMalloc(&buf.out_logits, b * kVocab * sizeof(q4::BF16)));
            }
            // Initialize safe default metadata so initial graph capture never reads garbage.
            std::vector<int32_t> iota_seq(b);
            std::vector<int32_t> iota_state(b);
            std::vector<int32_t> cu(b + 1u);
            std::vector<int32_t> ones(b, 1);
            std::vector<int32_t> vis(b, 0);
            std::vector<int32_t> bt(b * SessionGeometry::kMaxPagesPerSequence, 0);
            std::vector<uint8_t> has_init(b, 1);
            const size_t safe_slots = std::max<size_t>(1u, cfg_.max_resident_states);
            for (size_t i = 0; i < b; ++i) {
                iota_seq[i] = static_cast<int32_t>(i);
                iota_state[i] = static_cast<int32_t>(i % safe_slots);
                cu[i] = static_cast<int32_t>(i);
            }
            cu[b] = static_cast<int32_t>(b);
            Q4_CHECK(cudaMemsetAsync(buf.token_ids, 0, b * sizeof(int64_t), primary_stream_));
            Q4_CHECK(cudaMemsetAsync(buf.positions, 0, b * sizeof(int64_t), primary_stream_));
            Q4_CHECK(cudaMemsetAsync(buf.positions_i32, 0, b * sizeof(int32_t), primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(buf.seq_ids, iota_seq.data(), b * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(buf.state_indices, iota_state.data(), b * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(buf.cu_seqlens_q, cu.data(), (b + 1u) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(buf.seq_lens, ones.data(), b * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(buf.visible_blocks, vis.data(), b * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(buf.block_table, bt.data(),
                                     bt.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(buf.has_initial_states, has_init.data(),
                                     b * sizeof(uint8_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
        }
    }

    // Pre-allocate single contiguous device + pinned-host buffers for batched stochastic sampling
    // params so stage_stochastic_sampling_params uses 1 cudaMemcpyAsync instead of 4-5.
    size_t max_samp_b = std::max<size_t>(
        {cfg_.max_batch_size, kMtpMaxBatchSize, dflash_max_batch_size(), size_t{1}});
    for (const auto& buf : graph_buckets_) {
        max_samp_b = std::max(max_samp_b, buf.bucket_size);
    }
    samp_param_cap_batch_ = max_samp_b;
    const size_t off_temps = 0u;
    const size_t off_top_ks = round_up_256(off_temps + max_samp_b * sizeof(float));
    const size_t off_top_ps = round_up_256(off_top_ks + max_samp_b * sizeof(int32_t));
    const size_t off_u_sample = round_up_256(off_top_ps + max_samp_b * sizeof(float));
    const size_t off_u_accept =
        round_up_256(off_u_sample + max_samp_b * kEngineDFlash2MaxBlockSize * sizeof(double));
    samp_param_slab_bytes_ =
        round_up_256(off_u_accept + max_samp_b * kEngineDFlash2MaxDraftLen * sizeof(double));

    Q4_CHECK(cudaMalloc(&samp_param_slab_dev_, samp_param_slab_bytes_));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&samp_param_slab_host_),
                           samp_param_slab_bytes_, cudaHostAllocDefault));
    std::memset(samp_param_slab_host_, 0, samp_param_slab_bytes_);
    Q4_CHECK(cudaMemsetAsync(samp_param_slab_dev_, 0, samp_param_slab_bytes_, primary_stream_));

    samp_temps_dev_ = reinterpret_cast<float*>(samp_param_slab_dev_ + off_temps);
    samp_top_ks_dev_ = reinterpret_cast<int32_t*>(samp_param_slab_dev_ + off_top_ks);
    samp_top_ps_dev_ = reinterpret_cast<float*>(samp_param_slab_dev_ + off_top_ps);
    samp_u_sample_dev_ = reinterpret_cast<double*>(samp_param_slab_dev_ + off_u_sample);
    samp_u_accept_dev_ = reinterpret_cast<double*>(samp_param_slab_dev_ + off_u_accept);
    samp_temps_host_ = reinterpret_cast<float*>(samp_param_slab_host_ + off_temps);
    samp_top_ks_host_ = reinterpret_cast<int32_t*>(samp_param_slab_host_ + off_top_ks);
    samp_top_ps_host_ = reinterpret_cast<float*>(samp_param_slab_host_ + off_top_ps);
    samp_u_sample_host_ = reinterpret_cast<double*>(samp_param_slab_host_ + off_u_sample);
    samp_u_accept_host_ = reinterpret_cast<double*>(samp_param_slab_host_ + off_u_accept);
}

void Q4Engine::init_gpu_ple_hash_constants() {
    if (!weights_.ple_table_on_gpu()) return;
    constexpr const char* kPlePrefix = "model.language_model.layers.1.ple.ple_embedding.";
    std::array<int64_t, 3> mults{};
    std::array<int64_t, kPleHeads> sizes{};
    std::array<int64_t, kPleHeads> offsets{};
    model_.read(std::string(kPlePrefix) + "layer_multipliers", 0,
                std::as_writable_bytes(std::span<int64_t, 3>(mults)));
    model_.read(std::string(kPlePrefix) + "ngram_heads_vocab_sizes", 0,
                std::as_writable_bytes(std::span<int64_t, kPleHeads>(sizes)));
    model_.read(std::string(kPlePrefix) + "ngram_heads_offsets", 0,
                std::as_writable_bytes(std::span<int64_t, kPleHeads>(offsets)));

    GpuPleHashConstants host_c{};
    for (size_t i = 0; i < 3u; ++i) {
        host_c.multipliers[i] = static_cast<uint64_t>(mults[i]);
    }
    using u128 = unsigned __int128;
    for (size_t h = 0; h < kPleHeads; ++h) {
        if (sizes[h] <= 0) {
            throw std::runtime_error("Q4Engine::init_gpu_ple_hash_constants: non-positive head size");
        }
        const uint64_t d = static_cast<uint64_t>(sizes[h]);
        host_c.d[h] = d;
        host_c.offsets[h] = offsets[h];
        if (d > 1ull) {
            const int l = std::bit_width(d - 1ull);
            const u128 pow2 = static_cast<u128>(1) << (64 + l);
            const u128 m_hi = (pow2 + d - 1ull) / d;
            host_c.m_lo[h] = static_cast<uint64_t>(m_hi);
            host_c.shift[h] = static_cast<int32_t>(l - 1);
            const uint64_t two64_mod_d = static_cast<uint64_t>((static_cast<u128>(1) << 64) % d);
            host_c.neg_bias[h] = (two64_mod_d == 0ull) ? 0ull : (d - two64_mod_d);
        } else {
            host_c.m_lo[h] = 0ull;
            host_c.shift[h] = 0;
            host_c.neg_bias[h] = 0ull;
        }
    }

    // Startup self-check against PleTable::ids on a 4-token probe (including EOS prior).
    const std::array<int64_t, 4> probe_toks{11, 42, 999, 12345};
    std::array<int64_t, 4 * kPleHeads> ref_ids{};
    (void)weights_.ple_table().ids(probe_toks, ref_ids, q4::PleTable::initial);
    q4::PleTable::History pr = q4::PleTable::initial;
    for (size_t t = 0; t < probe_toks.size(); ++t) {
        const int64_t x = probe_toks[t];
        const uint64_t pair = static_cast<uint64_t>(x) * host_c.multipliers[0] ^
                              static_cast<uint64_t>(pr[1]) * host_c.multipliers[1];
        const int64_t older = (pr[1] == q4::PleTable::eos) ? q4::PleTable::eos : pr[0];
        const uint64_t triple = pair ^ static_cast<uint64_t>(older) * host_c.multipliers[2];
        for (size_t h = 0; h < kPleHeads; ++h) {
            const int64_t key = (h < kPleHeads / 2u)
                                    ? static_cast<int64_t>(pair)
                                    : static_cast<int64_t>(triple);
            uint64_t r = 0;
            if (host_c.d[h] > 1ull) {
                const uint64_t u = static_cast<uint64_t>(key);
                const uint64_t tt = static_cast<uint64_t>((static_cast<u128>(u) * host_c.m_lo[h]) >> 64);
                const uint64_t q = (tt + ((u - tt) >> 1)) >> host_c.shift[h];
                r = u - q * host_c.d[h];
                if (key < 0) {
                    r += host_c.neg_bias[h];
                    if (r >= host_c.d[h]) r -= host_c.d[h];
                }
            }
            if (host_c.offsets[h] + static_cast<int64_t>(r) != ref_ids[t * kPleHeads + h]) {
                throw std::runtime_error("Q4Engine::init_gpu_ple_hash_constants: mismatch with PleTable::ids");
            }
        }
        pr = {pr[1], x};
    }

    Q4_CHECK(cudaMalloc(&ple_hash_consts_dev_, sizeof(GpuPleHashConstants)));
    Q4_CHECK(cudaMemcpy(ple_hash_consts_dev_, &host_c, sizeof(GpuPleHashConstants),
                        cudaMemcpyHostToDevice));
}

void Q4Engine::init_gdn_decode_scratch() {
    const int max_b = static_cast<int>(
        std::max<size_t>(cfg_.mtp_depth > 0 ? 2u : 1u, cfg_.max_batch_size));
    const size_t core_elems = engine_gdn_verify_core_fp32_elems(kEngineGdnMaxVerifySteps, max_b);
    const size_t partial_elems = engine_gdn_verify_partial_sq_elems(kEngineGdnMaxVerifySteps, max_b);
    const size_t done_elems = engine_gdn_verify_done_count_elems(max_b);
    Q4_CHECK(cudaMalloc(&gdn_fused_core_fp32_, core_elems * sizeof(float)));
    Q4_CHECK(cudaMalloc(&gdn_fused_partial_sq_, partial_elems * sizeof(float)));
    Q4_CHECK(cudaMalloc(&gdn_fused_done_count_, done_elems * sizeof(int32_t)));
    // Zero once at init; kernel self-resets after each last-block RMSNorm reduction.
    Q4_CHECK(cudaMemsetAsync(gdn_fused_done_count_, 0, done_elems * sizeof(int32_t), primary_stream_));
}

void Q4Engine::destroy_cuda_graphs() noexcept {
    for (auto& buf : graph_buckets_) {
        for (auto& graphs : buf.graphs) {
            if (graphs.graph_exec) cudaGraphExecDestroy(graphs.graph_exec);
            if (graphs.graph) cudaGraphDestroy(graphs.graph);
            if (graphs.logits_graph_exec) cudaGraphExecDestroy(graphs.logits_graph_exec);
            if (graphs.logits_graph) cudaGraphDestroy(graphs.logits_graph);
            if (graphs.topk_graph_exec) cudaGraphExecDestroy(graphs.topk_graph_exec);
            if (graphs.topk_graph) cudaGraphDestroy(graphs.topk_graph);
            graphs = {};
        }
    }
    for (size_t k = 0; k < kMtpMaxDraftSteps; ++k) {
        if (mtp_verify_b1_graph_exec_[k] != nullptr) {
            cudaGraphExecDestroy(mtp_verify_b1_graph_exec_[k]);
            mtp_verify_b1_graph_exec_[k] = nullptr;
        }
        if (mtp_verify_b1_graph_[k] != nullptr) {
            cudaGraphDestroy(mtp_verify_b1_graph_[k]);
            mtp_verify_b1_graph_[k] = nullptr;
        }
        mtp_verify_b1_graph_capture_failed_[k] = false;
        if (mtp_verify_b1_logits_graph_exec_[k] != nullptr) {
            cudaGraphExecDestroy(mtp_verify_b1_logits_graph_exec_[k]);
            mtp_verify_b1_logits_graph_exec_[k] = nullptr;
        }
        if (mtp_verify_b1_logits_graph_[k] != nullptr) {
            cudaGraphDestroy(mtp_verify_b1_logits_graph_[k]);
            mtp_verify_b1_logits_graph_[k] = nullptr;
        }
        mtp_verify_b1_logits_graph_out_[k] = nullptr;
        mtp_verify_b1_logits_graph_capture_failed_[k] = false;
        if (mtp_verify_b1_topk_graph_exec_[k] != nullptr) {
            cudaGraphExecDestroy(mtp_verify_b1_topk_graph_exec_[k]);
            mtp_verify_b1_topk_graph_exec_[k] = nullptr;
        }
        if (mtp_verify_b1_topk_graph_[k] != nullptr) {
            cudaGraphDestroy(mtp_verify_b1_topk_graph_[k]);
            mtp_verify_b1_topk_graph_[k] = nullptr;
        }
        mtp_verify_b1_topk_graph_vals_[k] = nullptr;
        mtp_verify_b1_topk_graph_ids_[k] = nullptr;
        mtp_verify_b1_topk_graph_k_[k] = 0;
        mtp_verify_b1_topk_graph_capture_failed_[k] = false;
    }
    if (mtp_draft_tail_graph_exec_ != nullptr) {
        cudaGraphExecDestroy(mtp_draft_tail_graph_exec_);
        mtp_draft_tail_graph_exec_ = nullptr;
    }
    if (mtp_draft_tail_graph_ != nullptr) {
        cudaGraphDestroy(mtp_draft_tail_graph_);
        mtp_draft_tail_graph_ = nullptr;
    }
    mtp_draft_tail_graph_capture_failed_ = false;
    auto destroy_df_slot = [](DFlashGraphSlot& s) {
        if (s.exec != nullptr) {
            cudaGraphExecDestroy(s.exec);
            s.exec = nullptr;
        }
        if (s.graph != nullptr) {
            cudaGraphDestroy(s.graph);
            s.graph = nullptr;
        }
        s.topk_vals = nullptr;
        s.topk_ids = nullptr;
        s.topk_k = 0;
        s.block_size = 0;
        s.deferred_rollback = false;
        s.failed = false;
    };
    for (size_t bi = 0; bi < kDFlashBlkTiers; ++bi) {
        for (size_t vi = 0; vi < kDFlashVisTiers; ++vi) {
            destroy_df_slot(dflash_verify_b1_graphs_[bi][vi][0]);
            destroy_df_slot(dflash_verify_b1_graphs_[bi][vi][1]);
        }
        destroy_df_slot(dflash_commit_draft_b1_graphs_[bi][0]);
        destroy_df_slot(dflash_commit_draft_b1_graphs_[bi][1]);
    }
    for (size_t bi = 0; bi < kDFlashBatchBuckets; ++bi) {
        for (size_t blki = 0; blki < kDFlashBatchBlkTiers; ++blki) {
            for (size_t vi = 0; vi < kDFlashVisTiers; ++vi) {
                destroy_df_slot(dflash_verify_batch_graphs_[bi][blki][vi][0]);
                destroy_df_slot(dflash_verify_batch_graphs_[bi][blki][vi][1]);
            }
            destroy_df_slot(dflash_commit_draft_batch_graphs_[bi][blki][0]);
            destroy_df_slot(dflash_commit_draft_batch_graphs_[bi][blki][1]);
        }
    }
    destroy_df_slot(dflash_verify_b1_custom_[0]);
    destroy_df_slot(dflash_verify_b1_custom_[1]);
    destroy_df_slot(dflash_commit_draft_b1_custom_[0]);
    destroy_df_slot(dflash_commit_draft_b1_custom_[1]);
    for (size_t vi = 0; vi < kDFlashVisTiers; ++vi) {
        destroy_df_slot(dflash_tree_verify_b1_graphs_[vi][0]);
        destroy_df_slot(dflash_tree_verify_b1_graphs_[vi][1]);
    }
    destroy_df_slot(dflash_tree_draft_b1_graphs_[0]);
    destroy_df_slot(dflash_tree_draft_b1_graphs_[1]);
    for (auto& kv : dflash_verify_ragged_graphs_) {
        destroy_df_slot(kv.second);
    }
    dflash_verify_ragged_graphs_.clear();
    dflash_ragged_shape_hits_.clear();
    for (auto& kv : dflash_draft_ragged_graphs_) {
        destroy_df_slot(kv.second);
    }
    dflash_draft_ragged_graphs_.clear();
    for (size_t t = 0; t < mtp_draft_full_graph_.size(); ++t) {
        for (size_t k = 0; k < mtp_draft_full_graph_[t].size(); ++k) {
            if (mtp_draft_full_graph_exec_[t][k] != nullptr) {
                cudaGraphExecDestroy(mtp_draft_full_graph_exec_[t][k]);
                mtp_draft_full_graph_exec_[t][k] = nullptr;
            }
            if (mtp_draft_full_graph_[t][k] != nullptr) {
                cudaGraphDestroy(mtp_draft_full_graph_[t][k]);
                mtp_draft_full_graph_[t][k] = nullptr;
            }
            mtp_draft_full_graph_capture_failed_[t][k] = false;
        }
    }
    for (size_t i = 0; i < kMtpGraphBuckets.size(); ++i) {
        if (mtp_verify_batch_graph_exec_[i] != nullptr) {
            cudaGraphExecDestroy(mtp_verify_batch_graph_exec_[i]);
            mtp_verify_batch_graph_exec_[i] = nullptr;
        }
        if (mtp_verify_batch_graph_[i] != nullptr) {
            cudaGraphDestroy(mtp_verify_batch_graph_[i]);
            mtp_verify_batch_graph_[i] = nullptr;
        }
        mtp_verify_batch_graph_capture_failed_[i] = false;
        if (mtp_verify_batch_logits_graph_exec_[i] != nullptr) {
            cudaGraphExecDestroy(mtp_verify_batch_logits_graph_exec_[i]);
            mtp_verify_batch_logits_graph_exec_[i] = nullptr;
        }
        if (mtp_verify_batch_logits_graph_[i] != nullptr) {
            cudaGraphDestroy(mtp_verify_batch_logits_graph_[i]);
            mtp_verify_batch_logits_graph_[i] = nullptr;
        }
        mtp_verify_batch_logits_graph_out_[i] = nullptr;
        mtp_verify_batch_logits_graph_capture_failed_[i] = false;
        if (mtp_verify_batch_topk_graph_exec_[i] != nullptr) {
            cudaGraphExecDestroy(mtp_verify_batch_topk_graph_exec_[i]);
            mtp_verify_batch_topk_graph_exec_[i] = nullptr;
        }
        if (mtp_verify_batch_topk_graph_[i] != nullptr) {
            cudaGraphDestroy(mtp_verify_batch_topk_graph_[i]);
            mtp_verify_batch_topk_graph_[i] = nullptr;
        }
        mtp_verify_batch_topk_graph_vals_[i] = nullptr;
        mtp_verify_batch_topk_graph_ids_[i] = nullptr;
        mtp_verify_batch_topk_graph_k_[i] = 0;
        mtp_verify_batch_topk_graph_capture_failed_[i] = false;
        if (mtp_draft_tail_batch_graph_exec_[i] != nullptr) {
            cudaGraphExecDestroy(mtp_draft_tail_batch_graph_exec_[i]);
            mtp_draft_tail_batch_graph_exec_[i] = nullptr;
        }
        if (mtp_draft_tail_batch_graph_[i] != nullptr) {
            cudaGraphDestroy(mtp_draft_tail_batch_graph_[i]);
            mtp_draft_tail_batch_graph_[i] = nullptr;
        }
        mtp_draft_tail_batch_graph_capture_failed_[i] = false;
    }
}

void Q4Engine::free_persistent_pools() noexcept {
    for (auto& buf : graph_buckets_) {
        if (buf.token_ids) cudaFree(buf.token_ids);
        if (buf.positions) cudaFree(buf.positions);
        if (buf.positions_i32) cudaFree(buf.positions_i32);
        if (buf.seq_ids) cudaFree(buf.seq_ids);
        if (buf.state_indices) cudaFree(buf.state_indices);
        if (buf.cu_seqlens_q) cudaFree(buf.cu_seqlens_q);
        if (buf.seq_lens) cudaFree(buf.seq_lens);
        if (buf.visible_blocks) cudaFree(buf.visible_blocks);
        if (buf.block_table) cudaFree(buf.block_table);
        if (buf.has_initial_states) cudaFree(buf.has_initial_states);
        if (buf.out_token_ids) cudaFree(buf.out_token_ids);
        if (buf.out_logits) cudaFree(buf.out_logits);
    }
    graph_buckets_.clear();

    if (gdn_fused_core_fp32_) cudaFree(gdn_fused_core_fp32_);
    if (gdn_fused_partial_sq_) cudaFree(gdn_fused_partial_sq_);
    if (gdn_fused_done_count_) cudaFree(gdn_fused_done_count_);
    gdn_fused_core_fp32_ = nullptr;
    gdn_fused_partial_sq_ = nullptr;
    gdn_fused_done_count_ = nullptr;

    if (samp_param_slab_dev_) cudaFree(samp_param_slab_dev_);
    if (samp_param_slab_host_) cudaFreeHost(samp_param_slab_host_);
    samp_param_slab_dev_ = nullptr;
    samp_param_slab_host_ = nullptr;
    samp_param_slab_bytes_ = 0;
    samp_temps_dev_ = nullptr;
    samp_top_ks_dev_ = nullptr;
    samp_top_ps_dev_ = nullptr;
    samp_u_accept_dev_ = nullptr;
    samp_u_sample_dev_ = nullptr;
    samp_temps_host_ = nullptr;
    samp_top_ks_host_ = nullptr;
    samp_top_ps_host_ = nullptr;
    samp_u_accept_host_ = nullptr;
    samp_u_sample_host_ = nullptr;
    samp_param_cap_batch_ = 0;

    if (gdn_ssm_slot_map_dev_) cudaFree(gdn_ssm_slot_map_dev_);
    if (gdn_resolved_state_indices_dev_) cudaFree(gdn_resolved_state_indices_dev_);
    gdn_ssm_slot_map_dev_ = nullptr;
    gdn_ssm_slot_map_size_ = 0;
    gdn_resolved_state_indices_dev_ = nullptr;

    if (decode_graph_meta_dev_) cudaFree(decode_graph_meta_dev_);
    if (decode_graph_meta_host_) cudaFreeHost(decode_graph_meta_host_);
    decode_graph_meta_dev_ = nullptr;
    decode_graph_meta_host_ = nullptr;

    if (rope_table_) cudaFree(rope_table_);
    if (ple_conv_states_) cudaFree(ple_conv_states_);
    if (ple_hash_consts_dev_) cudaFree(ple_hash_consts_dev_);
    rope_table_ = nullptr;
    ple_conv_states_ = nullptr;
    ple_hash_consts_dev_ = nullptr;
    release_ple_priors_staging(this);

    if (gdn_ssm_ptrs_dev_) cudaFree(gdn_ssm_ptrs_dev_);
    if (gdn_conv_ptrs_dev_) cudaFree(gdn_conv_ptrs_dev_);
    if (qsa_raw_k_ptrs_dev_) cudaFree(qsa_raw_k_ptrs_dev_);
    if (qsa_raw_pos_ptrs_dev_) cudaFree(qsa_raw_pos_ptrs_dev_);
    if (state_copy_ops_dev_) cudaFree(state_copy_ops_dev_);
    gdn_ssm_ptrs_dev_ = nullptr;
    gdn_conv_ptrs_dev_ = nullptr;
    qsa_raw_k_ptrs_dev_ = nullptr;
    qsa_raw_pos_ptrs_dev_ = nullptr;
    state_copy_ops_dev_ = nullptr;
    state_copy_ops_cap_ = 0;

    for (size_t i = 0; i < kGdnLayers; ++i) {
        if (gdn_ssm_states_[i]) cudaFree(gdn_ssm_states_[i]);
        if (gdn_conv_states_[i]) cudaFree(gdn_conv_states_[i]);
        gdn_ssm_states_[i] = nullptr;
        gdn_conv_states_[i] = nullptr;
    }
    for (size_t i = 0; i < kQsaLayers; ++i) {
        if (kv_main_caches_[i]) cudaFree(kv_main_caches_[i]);
        if (kv_index_caches_[i]) cudaFree(kv_index_caches_[i]);
        if (qsa_raw_tail_k_[i]) cudaFree(qsa_raw_tail_k_[i]);
        if (qsa_raw_tail_pos_[i]) cudaFree(qsa_raw_tail_pos_[i]);
        kv_main_caches_[i] = nullptr;
        kv_index_caches_[i] = nullptr;
        qsa_raw_tail_k_[i] = nullptr;
        qsa_raw_tail_pos_[i] = nullptr;
    }
}

Q4Engine::GraphBucketBuffers* Q4Engine::find_bucket_mut(size_t bucket_size) noexcept {
    for (auto& buf : graph_buckets_) {
        if (buf.bucket_size == bucket_size) return &buf;
    }
    return nullptr;
}

const Q4Engine::GraphBucketBuffers* Q4Engine::bucket_buffers(size_t bucket_size) const noexcept {
    for (const auto& buf : graph_buckets_) {
        if (buf.bucket_size == bucket_size) return &buf;
    }
    return nullptr;
}

bool Q4Engine::can_stage_decode_graph_meta_fast(size_t bucket_size) const noexcept {
    return cfg_.enable_cuda_graphs &&
           bucket_size >= 1u &&
           bucket_size <= kDecodeGraphMetaMaxBatch &&
           bucket_size <= weights_.ple_staging().max_tokens() &&
           weights_.ple_table_on_gpu() &&
           ple_hash_consts_dev_ != nullptr &&
           decode_graph_meta_host_ != nullptr &&
           decode_graph_meta_dev_ != nullptr &&
           bucket_buffers(bucket_size) != nullptr;
}

void Q4Engine::stage_decode_graph_meta_and_ple_async(
    size_t bucket_size, std::span<const DecodeGraphLaneMeta> lanes) {
    const GraphBucketBuffers* gb = bucket_buffers(bucket_size);
    if (gb == nullptr || !can_stage_decode_graph_meta_fast(bucket_size) ||
        lanes.size() != bucket_size) {
        throw std::invalid_argument(
            "Q4Engine::stage_decode_graph_meta_and_ple_async: invalid bucket or lane span");
    }
    const size_t copy_bytes = bucket_size * sizeof(DecodeGraphLaneMeta);
    std::memcpy(decode_graph_meta_host_, lanes.data(), copy_bytes);
    Q4_CHECK(cudaMemcpyAsync(decode_graph_meta_dev_, decode_graph_meta_host_,
                             copy_bytes, cudaMemcpyHostToDevice, primary_stream_));
    decode_graph_prepare_meta_and_ple_kernel<<<1, 256, 0, primary_stream_>>>(
        decode_graph_meta_dev_,
        static_cast<int>(bucket_size),
        gb->token_ids,
        gb->positions,
        gb->positions_i32,
        gb->state_indices,
        gb->seq_lens,
        gb->visible_blocks,
        gb->has_initial_states,
        ple_hash_consts_dev_,
        weights_.ple_table_gpu(),
        weights_.ple_staging().device_raw());
    Q4_CHECK(cudaGetLastError());
}

void Q4Engine::execute_page_copies(std::span<const PageCopyOp> ops) {
    for (const auto& op : ops) {
        if (op.src_page == kInvalidPage || op.dst_page == kInvalidPage || op.src_page == op.dst_page) {
            continue;
        }
        const size_t main_off_src = static_cast<size_t>(op.src_page) * kEngineMainKvPagePerLayerBytes;
        const size_t main_off_dst = static_cast<size_t>(op.dst_page) * kEngineMainKvPagePerLayerBytes;
        const size_t idx_off_src = static_cast<size_t>(op.src_page) * kEngineIndexKvPagePerLayerBytes;
        const size_t idx_off_dst = static_cast<size_t>(op.dst_page) * kEngineIndexKvPagePerLayerBytes;
        for (size_t q = 0; q < kQsaLayers; ++q) {
            Q4_CHECK(cudaMemcpyAsync(
                kv_main_caches_[q] + main_off_dst,
                kv_main_caches_[q] + main_off_src,
                kEngineMainKvPagePerLayerBytes,
                cudaMemcpyDeviceToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(
                kv_index_caches_[q] + idx_off_dst,
                kv_index_caches_[q] + idx_off_src,
                kEngineIndexKvPagePerLayerBytes,
                cudaMemcpyDeviceToDevice, primary_stream_));
        }
        if (mtp_enabled()) {
            Q4_CHECK(cudaMemcpyAsync(
                mtp_kv_main_cache_ + main_off_dst,
                mtp_kv_main_cache_ + main_off_src,
                kEngineMainKvPagePerLayerBytes,
                cudaMemcpyDeviceToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(
                mtp_kv_index_cache_ + idx_off_dst,
                mtp_kv_index_cache_ + idx_off_src,
                kEngineIndexKvPagePerLayerBytes,
                cudaMemcpyDeviceToDevice, primary_stream_));
        }
    }
}

StateCopyPoolTable Q4Engine::state_copy_pool_table(bool include_mtp_raw_tail) const noexcept {
    StateCopyPoolTable t{};
    t.gdn_ssm_ptrs = gdn_ssm_ptrs_dev_;
    t.gdn_conv_ptrs = gdn_conv_ptrs_dev_;
    t.ple_conv_state = ple_conv_states_;
    t.qsa_raw_k_ptrs = qsa_raw_k_ptrs_dev_;
    t.qsa_raw_pos_ptrs = qsa_raw_pos_ptrs_dev_;
    t.gdn_ssm_slot_map = gdn_ssm_slot_map_dev_;
    if (include_mtp_raw_tail && mtp_enabled()) {
        t.mtp_raw_k = mtp_qsa_raw_tail_k_;
        t.mtp_raw_pos = mtp_qsa_raw_tail_pos_;
    }
    return t;
}

size_t Q4Engine::serialized_kv_page_bytes(size_t valid_tokens) const noexcept {
    if (valid_tokens == 0) {
        return 0;
    }
    constexpr size_t kMainKvBytesPerTokenPerLayer =
        kEngineMainKvPagePerLayerBytes / SessionGeometry::kPageTokens;
    constexpr size_t kIndexKvBytesPerBlockPerLayer =
        kEngineIndexKvPagePerLayerBytes / SessionGeometry::kCompressedBlocksPerPage;
    const size_t toks = std::min<size_t>(valid_tokens, SessionGeometry::kPageTokens);
    const size_t main_per_layer = toks * kMainKvBytesPerTokenPerLayer;
    const size_t idx_blocks =
        (toks + SessionGeometry::kCompressRatio - 1u) / SessionGeometry::kCompressRatio;
    const size_t idx_per_layer = std::min<size_t>(
        idx_blocks * kIndexKvBytesPerBlockPerLayer, kEngineIndexKvPagePerLayerBytes);
    const size_t num_layers = kQsaLayers + (mtp_enabled() ? 1u : 0u);
    return num_layers * (main_per_layer + idx_per_layer);
}

size_t Q4Engine::serialized_state_slot_bytes() const noexcept {
    constexpr size_t kGdnSsmSlotBytesPerLayer = 32u * 128u * 128u * sizeof(float);
    constexpr size_t kGdnConvSlotBytesPerLayer = 8192u * 3u * sizeof(q4::BF16);
    constexpr size_t kPleConvSlotBytes = 9u * 8192u * sizeof(q4::BF16);
    constexpr size_t kQsaRawKSlotBytesPerLayer =
        kEngineRawTailRingSlots * 128u * sizeof(q4::BF16);
    constexpr size_t kQsaRawPosSlotBytesPerLayer =
        kEngineRawTailRingSlots * 3u * sizeof(int64_t);
    size_t total = kGdnLayers * (kGdnSsmSlotBytesPerLayer + kGdnConvSlotBytesPerLayer) +
                   kPleConvSlotBytes +
                   kQsaLayers * (kQsaRawKSlotBytesPerLayer + kQsaRawPosSlotBytesPerLayer);
    if (mtp_enabled()) {
        total += kQsaRawKSlotBytesPerLayer + kQsaRawPosSlotBytesPerLayer;
    }
    return total;
}

bool Q4Engine::export_kv_page_to_host(PageId page, size_t valid_tokens,
                                      void* host_dst, size_t dst_bytes) {
    if (valid_tokens == 0) {
        return true;
    }
    if (page < 0 || static_cast<size_t>(page) >= cfg_.max_kv_pages ||
        valid_tokens > SessionGeometry::kPageTokens ||
        host_dst == nullptr || !transfer_stream_ ||
        !transfer_sync_event_) {
        return false;
    }
    const size_t needed = serialized_kv_page_bytes(valid_tokens);
    if (dst_bytes < needed) {
        return false;
    }
    constexpr size_t kMainKvBytesPerTokenPerLayer =
        kEngineMainKvPagePerLayerBytes / SessionGeometry::kPageTokens;
    constexpr size_t kIndexKvBytesPerBlockPerLayer =
        kEngineIndexKvPagePerLayerBytes / SessionGeometry::kCompressedBlocksPerPage;
    const size_t main_bytes = valid_tokens * kMainKvBytesPerTokenPerLayer;
    const size_t idx_blocks =
        (valid_tokens + SessionGeometry::kCompressRatio - 1u) / SessionGeometry::kCompressRatio;
    const size_t idx_bytes = std::min<size_t>(
        idx_blocks * kIndexKvBytesPerBlockPerLayer, kEngineIndexKvPagePerLayerBytes);
    const size_t main_off = static_cast<size_t>(page) * kEngineMainKvPagePerLayerBytes;
    const size_t idx_off = static_cast<size_t>(page) * kEngineIndexKvPagePerLayerBytes;

    if (cudaEventRecord(transfer_sync_event_.get(), primary_stream_) != cudaSuccess) {
        return false;
    }
    if (cudaStreamWaitEvent(transfer_stream_.get(), transfer_sync_event_.get(), 0) != cudaSuccess) {
        return false;
    }

    auto* dst = static_cast<uint8_t*>(host_dst);
    size_t offset = 0;
    for (size_t q = 0; q < kQsaLayers; ++q) {
        if (kv_main_caches_[q] == nullptr || kv_index_caches_[q] == nullptr) {
            return false;
        }
        if (cudaMemcpyAsync(dst + offset, kv_main_caches_[q] + main_off,
                            main_bytes, cudaMemcpyDeviceToHost, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += main_bytes;
        if (cudaMemcpyAsync(dst + offset, kv_index_caches_[q] + idx_off,
                            idx_bytes, cudaMemcpyDeviceToHost, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += idx_bytes;
    }
    if (mtp_enabled()) {
        if (mtp_kv_main_cache_ == nullptr || mtp_kv_index_cache_ == nullptr) {
            return false;
        }
        if (cudaMemcpyAsync(dst + offset, mtp_kv_main_cache_ + main_off,
                            main_bytes, cudaMemcpyDeviceToHost, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += main_bytes;
        if (cudaMemcpyAsync(dst + offset, mtp_kv_index_cache_ + idx_off,
                            idx_bytes, cudaMemcpyDeviceToHost, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += idx_bytes;
    }
    if (offset != needed) {
        return false;
    }
    return cudaStreamSynchronize(transfer_stream_.get()) == cudaSuccess;
}

bool Q4Engine::import_kv_page_from_host(PageId page, size_t valid_tokens,
                                        const void* host_src, size_t src_bytes) {
    if (valid_tokens == 0) {
        return true;
    }
    if (page < 0 || static_cast<size_t>(page) >= cfg_.max_kv_pages ||
        valid_tokens > SessionGeometry::kPageTokens ||
        host_src == nullptr || !transfer_stream_ ||
        !transfer_sync_event_) {
        return false;
    }
    const size_t needed = serialized_kv_page_bytes(valid_tokens);
    if (src_bytes < needed) {
        return false;
    }
    constexpr size_t kMainKvBytesPerTokenPerLayer =
        kEngineMainKvPagePerLayerBytes / SessionGeometry::kPageTokens;
    constexpr size_t kIndexKvBytesPerBlockPerLayer =
        kEngineIndexKvPagePerLayerBytes / SessionGeometry::kCompressedBlocksPerPage;
    const size_t main_bytes = valid_tokens * kMainKvBytesPerTokenPerLayer;
    const size_t idx_blocks =
        (valid_tokens + SessionGeometry::kCompressRatio - 1u) / SessionGeometry::kCompressRatio;
    const size_t idx_bytes = std::min<size_t>(
        idx_blocks * kIndexKvBytesPerBlockPerLayer, kEngineIndexKvPagePerLayerBytes);
    const size_t main_off = static_cast<size_t>(page) * kEngineMainKvPagePerLayerBytes;
    const size_t idx_off = static_cast<size_t>(page) * kEngineIndexKvPagePerLayerBytes;

    if (cudaEventRecord(transfer_sync_event_.get(), primary_stream_) != cudaSuccess) {
        return false;
    }
    if (cudaStreamWaitEvent(transfer_stream_.get(), transfer_sync_event_.get(), 0) != cudaSuccess) {
        return false;
    }

    const auto* src = static_cast<const uint8_t*>(host_src);
    size_t offset = 0;
    for (size_t q = 0; q < kQsaLayers; ++q) {
        if (kv_main_caches_[q] == nullptr || kv_index_caches_[q] == nullptr) {
            return false;
        }
        if (cudaMemcpyAsync(kv_main_caches_[q] + main_off, src + offset,
                            main_bytes, cudaMemcpyHostToDevice, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += main_bytes;
        if (cudaMemcpyAsync(kv_index_caches_[q] + idx_off, src + offset,
                            idx_bytes, cudaMemcpyHostToDevice, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += idx_bytes;
    }
    if (mtp_enabled()) {
        if (mtp_kv_main_cache_ == nullptr || mtp_kv_index_cache_ == nullptr) {
            return false;
        }
        if (cudaMemcpyAsync(mtp_kv_main_cache_ + main_off, src + offset,
                            main_bytes, cudaMemcpyHostToDevice, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += main_bytes;
        if (cudaMemcpyAsync(mtp_kv_index_cache_ + idx_off, src + offset,
                            idx_bytes, cudaMemcpyHostToDevice, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += idx_bytes;
    }
    if (offset != needed) {
        return false;
    }
    return cudaStreamSynchronize(transfer_stream_.get()) == cudaSuccess;
}

bool Q4Engine::export_state_slot_to_host(StateSlotId logical_slot,
                                         void* host_dst, size_t dst_bytes) {
    if (logical_slot < 0 || static_cast<size_t>(logical_slot) >= cfg_.max_resident_states ||
        host_dst == nullptr || !transfer_stream_ ||
        !transfer_sync_event_) {
        return false;
    }
    const size_t needed = serialized_state_slot_bytes();
    if (dst_bytes < needed) {
        return false;
    }

    // Join any deferred DFlash2 rollback updating gdn_ssm_slot_map_dev_ before reading.
    dflash_wait_precommit_if_needed();

    if (cudaEventRecord(transfer_sync_event_.get(), primary_stream_) != cudaSuccess) {
        return false;
    }
    if (cudaStreamWaitEvent(transfer_stream_.get(), transfer_sync_event_.get(), 0) != cudaSuccess) {
        return false;
    }

    // Resolve true physical GDN SSM slot through logical->physical slot map.
    int32_t phys_slot = static_cast<int32_t>(logical_slot);
    if (gdn_ssm_slot_map_dev_ != nullptr) {
        if (static_cast<size_t>(logical_slot) >= gdn_ssm_slot_map_size_) {
            return false;
        }
        if (cudaMemcpyAsync(&phys_slot, gdn_ssm_slot_map_dev_ + logical_slot,
                            sizeof(int32_t), cudaMemcpyDeviceToHost,
                            transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        if (cudaStreamSynchronize(transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        if (phys_slot < 0 || static_cast<size_t>(phys_slot) >= gdn_ssm_slot_map_size_) {
            return false;
        }
    }

    constexpr size_t kGdnSsmSlotBytesPerLayer = 32u * 128u * 128u * sizeof(float);
    constexpr size_t kGdnConvSlotBytesPerLayer = 8192u * 3u * sizeof(q4::BF16);
    constexpr size_t kPleConvSlotBytes = 9u * 8192u * sizeof(q4::BF16);
    constexpr size_t kQsaRawKSlotBytesPerLayer =
        kEngineRawTailRingSlots * 128u * sizeof(q4::BF16);
    constexpr size_t kQsaRawPosSlotBytesPerLayer =
        kEngineRawTailRingSlots * 3u * sizeof(int64_t);

    auto* dst = static_cast<uint8_t*>(host_dst);
    size_t offset = 0;

    // 1. 30 layers GDN FP32 SSM state (indexed by physical slot).
    const size_t ssm_off = static_cast<size_t>(phys_slot) * kGdnSsmSlotBytesPerLayer;
    for (size_t g = 0; g < kGdnLayers; ++g) {
        if (gdn_ssm_states_[g] == nullptr) {
            return false;
        }
        const auto* base = reinterpret_cast<const uint8_t*>(gdn_ssm_states_[g]);
        if (cudaMemcpyAsync(dst + offset, base + ssm_off, kGdnSsmSlotBytesPerLayer,
                            cudaMemcpyDeviceToHost, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kGdnSsmSlotBytesPerLayer;
    }

    // 2. 30 layers GDN BF16 Conv state (indexed by logical slot).
    const size_t conv_off = static_cast<size_t>(logical_slot) * kGdnConvSlotBytesPerLayer;
    for (size_t g = 0; g < kGdnLayers; ++g) {
        if (gdn_conv_states_[g] == nullptr) {
            return false;
        }
        const auto* base = reinterpret_cast<const uint8_t*>(gdn_conv_states_[g]);
        if (cudaMemcpyAsync(dst + offset, base + conv_off, kGdnConvSlotBytesPerLayer,
                            cudaMemcpyDeviceToHost, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kGdnConvSlotBytesPerLayer;
    }

    // 3. PLE BF16 Conv history (indexed by logical slot).
    if (ple_conv_states_ == nullptr) {
        return false;
    }
    const size_t ple_off = static_cast<size_t>(logical_slot) * kPleConvSlotBytes;
    if (cudaMemcpyAsync(dst + offset,
                        reinterpret_cast<const uint8_t*>(ple_conv_states_) + ple_off,
                        kPleConvSlotBytes, cudaMemcpyDeviceToHost,
                        transfer_stream_.get()) != cudaSuccess) {
        return false;
    }
    offset += kPleConvSlotBytes;

    // 4. 10 layers QSA raw tail ring (K + Pos, indexed by logical slot).
    const size_t raw_k_off = static_cast<size_t>(logical_slot) * kQsaRawKSlotBytesPerLayer;
    const size_t raw_pos_off = static_cast<size_t>(logical_slot) * kQsaRawPosSlotBytesPerLayer;
    for (size_t q = 0; q < kQsaLayers; ++q) {
        if (qsa_raw_tail_k_[q] == nullptr || qsa_raw_tail_pos_[q] == nullptr) {
            return false;
        }
        if (cudaMemcpyAsync(dst + offset,
                            reinterpret_cast<const uint8_t*>(qsa_raw_tail_k_[q]) + raw_k_off,
                            kQsaRawKSlotBytesPerLayer, cudaMemcpyDeviceToHost,
                            transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kQsaRawKSlotBytesPerLayer;
        if (cudaMemcpyAsync(dst + offset,
                            reinterpret_cast<const uint8_t*>(qsa_raw_tail_pos_[q]) + raw_pos_off,
                            kQsaRawPosSlotBytesPerLayer, cudaMemcpyDeviceToHost,
                            transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kQsaRawPosSlotBytesPerLayer;
    }

    // 5. Optional MTP QSA raw tail ring when MTP is enabled.
    if (mtp_enabled()) {
        if (mtp_qsa_raw_tail_k_ == nullptr || mtp_qsa_raw_tail_pos_ == nullptr) {
            return false;
        }
        if (cudaMemcpyAsync(dst + offset,
                            reinterpret_cast<const uint8_t*>(mtp_qsa_raw_tail_k_) + raw_k_off,
                            kQsaRawKSlotBytesPerLayer, cudaMemcpyDeviceToHost,
                            transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kQsaRawKSlotBytesPerLayer;
        if (cudaMemcpyAsync(dst + offset,
                            reinterpret_cast<const uint8_t*>(mtp_qsa_raw_tail_pos_) + raw_pos_off,
                            kQsaRawPosSlotBytesPerLayer, cudaMemcpyDeviceToHost,
                            transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kQsaRawPosSlotBytesPerLayer;
    }

    if (offset != needed) {
        return false;
    }
    return cudaStreamSynchronize(transfer_stream_.get()) == cudaSuccess;
}

bool Q4Engine::import_state_slot_from_host(StateSlotId logical_slot,
                                           const void* host_src, size_t src_bytes) {
    if (logical_slot < 0 || static_cast<size_t>(logical_slot) >= cfg_.max_resident_states ||
        host_src == nullptr || !transfer_stream_ ||
        !transfer_sync_event_) {
        return false;
    }
    const size_t needed = serialized_state_slot_bytes();
    if (src_bytes < needed) {
        return false;
    }

    // Join any deferred DFlash2 rollback updating gdn_ssm_slot_map_dev_ before writing.
    dflash_wait_precommit_if_needed();

    if (cudaEventRecord(transfer_sync_event_.get(), primary_stream_) != cudaSuccess) {
        return false;
    }
    if (cudaStreamWaitEvent(transfer_stream_.get(), transfer_sync_event_.get(), 0) != cudaSuccess) {
        return false;
    }

    // Resolve true physical GDN SSM slot through logical->physical slot map.
    int32_t phys_slot = static_cast<int32_t>(logical_slot);
    if (gdn_ssm_slot_map_dev_ != nullptr) {
        if (static_cast<size_t>(logical_slot) >= gdn_ssm_slot_map_size_) {
            return false;
        }
        if (cudaMemcpyAsync(&phys_slot, gdn_ssm_slot_map_dev_ + logical_slot,
                            sizeof(int32_t), cudaMemcpyDeviceToHost,
                            transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        if (cudaStreamSynchronize(transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        if (phys_slot < 0 || static_cast<size_t>(phys_slot) >= gdn_ssm_slot_map_size_) {
            return false;
        }
    }

    constexpr size_t kGdnSsmSlotBytesPerLayer = 32u * 128u * 128u * sizeof(float);
    constexpr size_t kGdnConvSlotBytesPerLayer = 8192u * 3u * sizeof(q4::BF16);
    constexpr size_t kPleConvSlotBytes = 9u * 8192u * sizeof(q4::BF16);
    constexpr size_t kQsaRawKSlotBytesPerLayer =
        kEngineRawTailRingSlots * 128u * sizeof(q4::BF16);
    constexpr size_t kQsaRawPosSlotBytesPerLayer =
        kEngineRawTailRingSlots * 3u * sizeof(int64_t);

    const auto* src = static_cast<const uint8_t*>(host_src);
    size_t offset = 0;

    // 1. 30 layers GDN FP32 SSM state (indexed by physical slot).
    const size_t ssm_off = static_cast<size_t>(phys_slot) * kGdnSsmSlotBytesPerLayer;
    for (size_t g = 0; g < kGdnLayers; ++g) {
        if (gdn_ssm_states_[g] == nullptr) {
            return false;
        }
        auto* base = reinterpret_cast<uint8_t*>(gdn_ssm_states_[g]);
        if (cudaMemcpyAsync(base + ssm_off, src + offset, kGdnSsmSlotBytesPerLayer,
                            cudaMemcpyHostToDevice, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kGdnSsmSlotBytesPerLayer;
    }

    // 2. 30 layers GDN BF16 Conv state (indexed by logical slot).
    const size_t conv_off = static_cast<size_t>(logical_slot) * kGdnConvSlotBytesPerLayer;
    for (size_t g = 0; g < kGdnLayers; ++g) {
        if (gdn_conv_states_[g] == nullptr) {
            return false;
        }
        auto* base = reinterpret_cast<uint8_t*>(gdn_conv_states_[g]);
        if (cudaMemcpyAsync(base + conv_off, src + offset, kGdnConvSlotBytesPerLayer,
                            cudaMemcpyHostToDevice, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kGdnConvSlotBytesPerLayer;
    }

    // 3. PLE BF16 Conv history (indexed by logical slot).
    if (ple_conv_states_ == nullptr) {
        return false;
    }
    const size_t ple_off = static_cast<size_t>(logical_slot) * kPleConvSlotBytes;
    if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(ple_conv_states_) + ple_off,
                        src + offset, kPleConvSlotBytes,
                        cudaMemcpyHostToDevice, transfer_stream_.get()) != cudaSuccess) {
        return false;
    }
    offset += kPleConvSlotBytes;

    // 4. 10 layers QSA raw tail ring (K + Pos, indexed by logical slot).
    const size_t raw_k_off = static_cast<size_t>(logical_slot) * kQsaRawKSlotBytesPerLayer;
    const size_t raw_pos_off = static_cast<size_t>(logical_slot) * kQsaRawPosSlotBytesPerLayer;
    for (size_t q = 0; q < kQsaLayers; ++q) {
        if (qsa_raw_tail_k_[q] == nullptr || qsa_raw_tail_pos_[q] == nullptr) {
            return false;
        }
        if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(qsa_raw_tail_k_[q]) + raw_k_off,
                            src + offset, kQsaRawKSlotBytesPerLayer,
                            cudaMemcpyHostToDevice, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kQsaRawKSlotBytesPerLayer;
        if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(qsa_raw_tail_pos_[q]) + raw_pos_off,
                            src + offset, kQsaRawPosSlotBytesPerLayer,
                            cudaMemcpyHostToDevice, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kQsaRawPosSlotBytesPerLayer;
    }

    // 5. Optional MTP QSA raw tail ring when MTP is enabled.
    if (mtp_enabled()) {
        if (mtp_qsa_raw_tail_k_ == nullptr || mtp_qsa_raw_tail_pos_ == nullptr) {
            return false;
        }
        if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(mtp_qsa_raw_tail_k_) + raw_k_off,
                            src + offset, kQsaRawKSlotBytesPerLayer,
                            cudaMemcpyHostToDevice, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kQsaRawKSlotBytesPerLayer;
        if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(mtp_qsa_raw_tail_pos_) + raw_pos_off,
                            src + offset, kQsaRawPosSlotBytesPerLayer,
                            cudaMemcpyHostToDevice, transfer_stream_.get()) != cudaSuccess) {
            return false;
        }
        offset += kQsaRawPosSlotBytesPerLayer;
    }

    if (offset != needed) {
        return false;
    }
    return cudaStreamSynchronize(transfer_stream_.get()) == cudaSuccess;
}

void Q4Engine::execute_state_copies(std::span<const StateCopyOp> ops) {
    if (ops.empty()) return;
    // An active prefix may have just completed verification without launching
    // a new draft. Join rollback before the fused copy reads the GDN slot map.
    dflash_wait_precommit_if_needed();

    const StateCopyPoolTable ptrs = state_copy_pool_table(/*include_mtp_raw_tail=*/true);
    const StateCopyLayout layout{};
    const int32_t max_res = static_cast<int32_t>(cfg_.max_resident_states);

    std::vector<DeviceStateCopyOp> batch;
    batch.reserve(std::min<size_t>(ops.size(), state_copy_ops_cap_));

    auto flush_batch = [&]() {
        if (batch.empty()) return;
        if (batch.size() == 1u) {
            launch_fused_state_copy(
                ptrs, layout, /*ops_dev=*/nullptr, 1,
                batch[0].src_slot, batch[0].dst_slot, max_res, primary_stream_);
        } else {
            Q4_CHECK(cudaMemcpyAsync(
                state_copy_ops_dev_, batch.data(),
                batch.size() * sizeof(DeviceStateCopyOp),
                cudaMemcpyHostToDevice, primary_stream_));
            launch_fused_state_copy(
                ptrs, layout, state_copy_ops_dev_, static_cast<int32_t>(batch.size()),
                -1, -1, max_res, primary_stream_);
        }
        batch.clear();
    };

    for (const auto& op : ops) {
        if (op.src_slot == kInvalidStateSlot || op.dst_slot == kInvalidStateSlot ||
            op.src_slot == op.dst_slot) {
            continue;
        }
        const int32_t src = static_cast<int32_t>(op.src_slot);
        const int32_t dst = static_cast<int32_t>(op.dst_slot);
        bool conflict = (batch.size() >= state_copy_ops_cap_);
        for (size_t i = 0; !conflict && i < batch.size(); ++i) {
            if (batch[i].dst_slot == src || batch[i].dst_slot == dst || batch[i].src_slot == dst) {
                conflict = true;
            }
        }
        if (conflict) {
            flush_batch();
        }
        batch.push_back(DeviceStateCopyOp{src, dst});
    }
    flush_batch();

#ifdef Q4_ENGINE_HAS_DFLASH2
    if (dflash_model_ != nullptr) {
        for (const auto& op : ops) {
            if (op.src_slot == kInvalidStateSlot || op.dst_slot == kInvalidStateSlot ||
                op.src_slot == op.dst_slot) {
                continue;
            }
            if (op.src_slot >= 0 && op.dst_slot >= 0 &&
                static_cast<size_t>(op.src_slot) < cfg_.max_resident_states &&
                static_cast<size_t>(op.dst_slot) < cfg_.max_resident_states) {
                dflash_model_->copy_kv_slot(
                    static_cast<int>(op.src_slot),
                    static_cast<int>(op.dst_slot),
                    primary_stream_);
            }
        }
    }
#endif
}

void Q4Engine::execute_write_plan(const WritePlan& plan) {
    execute_page_copies(plan.page_copies);
    if (plan.state_copy.has_value()) {
        execute_state_copies(std::span<const StateCopyOp>(&(*plan.state_copy), 1));
    }
}

void Q4Engine::wait_ple_h2d_if_pending() {
    if (ple_h2d_evt_recorded_) {
        Q4_CHECK(cudaEventSynchronize(ple_h2d_evt_.handle));
    }
}

void Q4Engine::record_ple_h2d() {
    ple_h2d_evt_.record(primary_stream_);
    ple_h2d_evt_recorded_ = true;
}

size_t Q4Engine::stage_ple_async(std::span<const int64_t> tokens,
                                 q4::PleTable::History prior,
                                 q4::PleTable::History& next_prior) {
    wait_ple_h2d_if_pending();
#ifdef Q4_ENGINE_HAS_GPU_PLE
    if (weights_.ple_table_on_gpu()) {
        PleStagingBuffer& staging = weights_.ple_staging();
        const size_t n_tokens = tokens.size();
        if (n_tokens == 0 || n_tokens > staging.max_tokens()) {
            throw std::invalid_argument("PLE staging token count out of bounds");
        }
        const size_t id_count = n_tokens * kPleHeads;
        if (ple_ngram_ids_.size() < id_count) {
            ple_ngram_ids_.resize(id_count);
        }
        const auto ids_mut = std::span<int64_t>(ple_ngram_ids_.data(), id_count);
        next_prior = weights_.ple_table().ids(tokens, ids_mut, prior);
        const auto all_ids = std::span<const int64_t>(ple_ngram_ids_.data(), id_count);
        weights_.stage_ple_ids_gpu_async(all_ids, primary_stream_);
        record_ple_h2d();
        return 0;
    }
#endif
    const size_t physical_reads = weights_.ple_staging().lookup_and_stage_async(
        weights_.ple_table(), tokens, prior, next_prior, primary_stream_);
    record_ple_h2d();
    return physical_reads;
}

size_t Q4Engine::stage_ple_async(std::span<const int64_t> tokens,
                                 std::span<const int32_t> host_cu_seqlens_q,
                                 std::span<const q4::PleTable::History> priors,
                                 std::span<q4::PleTable::History> next_priors) {
    PleStagingBuffer& staging = weights_.ple_staging();
    const size_t n_tokens = tokens.size();
    if (n_tokens == 0 || n_tokens > staging.max_tokens()) {
        throw std::invalid_argument("PLE staging token count out of bounds");
    }
    const size_t num_seqs = priors.size();
    if (num_seqs == 0) {
        throw std::invalid_argument("stage_ple_async: priors must be non-empty");
    }
    if (!next_priors.empty() && next_priors.size() != num_seqs) {
        throw std::invalid_argument("stage_ple_async: next_priors size mismatch");
    }
    if (!host_cu_seqlens_q.empty()) {
        if (host_cu_seqlens_q.size() != num_seqs + 1u ||
            host_cu_seqlens_q.front() != 0 ||
            static_cast<size_t>(host_cu_seqlens_q.back()) != n_tokens) {
            throw std::invalid_argument("stage_ple_async: invalid host_cu_seqlens_q");
        }
    } else if (num_seqs != n_tokens) {
        throw std::invalid_argument(
            "stage_ple_async: host_cu_seqlens_q required when num_seqs != num_tokens");
    }

    const size_t id_count = n_tokens * kPleHeads;
    if (ple_ngram_ids_.size() < id_count) {
        ple_ngram_ids_.resize(id_count);
    }
    const q4::PleTable& table = weights_.ple_table();
    for (size_t s = 0; s < num_seqs; ++s) {
        const size_t begin = host_cu_seqlens_q.empty()
                                 ? s
                                 : static_cast<size_t>(host_cu_seqlens_q[s]);
        const size_t end = host_cu_seqlens_q.empty()
                               ? (s + 1u)
                               : static_cast<size_t>(host_cu_seqlens_q[s + 1u]);
        if (end < begin || end > n_tokens) {
            throw std::invalid_argument("stage_ple_async: non-monotonic host_cu_seqlens_q");
        }
        const size_t seq_len = end - begin;
        if (seq_len == 0) {
            if (!next_priors.empty()) {
                next_priors[s] = priors[s];
            }
            continue;
        }
        const auto seq_tokens = tokens.subspan(begin, seq_len);
        const auto seq_ids = std::span<int64_t>(
            ple_ngram_ids_.data() + begin * kPleHeads, seq_len * kPleHeads);
        const q4::PleTable::History next_p = table.ids(seq_tokens, seq_ids, priors[s]);
        if (!next_priors.empty()) {
            next_priors[s] = next_p;
        }
    }

    wait_ple_h2d_if_pending();
    const size_t raw_bytes = n_tokens * kPleEmbedDim;
    const auto all_ids = std::span<const int64_t>(ple_ngram_ids_.data(), id_count);
#ifdef Q4_ENGINE_HAS_GPU_PLE
    if (weights_.ple_table_on_gpu()) {
        weights_.stage_ple_ids_gpu_async(all_ids, primary_stream_);
        record_ple_h2d();
        return 0;
    }
#endif
    const auto host_view = std::span<std::uint8_t>(staging.host_raw(), raw_bytes);
    const size_t physical_reads = table.lookup(all_ids, host_view);

    Q4_CHECK(cudaMemcpyAsync(staging.device_raw(), staging.host_raw(), raw_bytes,
                             cudaMemcpyHostToDevice, primary_stream_));
    record_ple_h2d();
    return physical_reads;
}

size_t Q4Engine::stage_ple_step_major_async(std::span<const int64_t> tokens_step_major,
                                            size_t num_seqs,
                                            size_t steps,
                                            std::span<const q4::PleTable::History> priors,
                                            std::span<q4::PleTable::History> next_priors) {
    PleStagingBuffer& staging = weights_.ple_staging();
    const size_t n_tokens = num_seqs * steps;
    if (num_seqs == 0 || steps == 0 || steps > kEngineDFlash2MaxBlockSize ||
        tokens_step_major.size() < n_tokens || n_tokens > staging.max_tokens()) {
        throw std::invalid_argument("stage_ple_step_major_async: invalid shape");
    }
    if (priors.size() != num_seqs) {
        throw std::invalid_argument("stage_ple_step_major_async: priors size mismatch");
    }
    if (!next_priors.empty() && next_priors.size() != num_seqs) {
        throw std::invalid_argument("stage_ple_step_major_async: next_priors size mismatch");
    }

    const size_t id_count = n_tokens * kPleHeads;
    if (ple_ngram_ids_.size() < id_count) {
        ple_ngram_ids_.resize(id_count);
    }
    const q4::PleTable& table = weights_.ple_table();
    std::array<int64_t, kEngineDFlash2MaxBlockSize> seq_toks{};
    std::array<int64_t, kEngineDFlash2MaxBlockSize * kPleHeads> seq_ids{};

    for (size_t b = 0; b < num_seqs; ++b) {
        for (size_t t = 0; t < steps; ++t) {
            seq_toks[t] = tokens_step_major[t * num_seqs + b];
        }
        const auto next_p = table.ids(
            std::span<const int64_t>(seq_toks.data(), steps),
            std::span<int64_t>(seq_ids.data(), steps * kPleHeads),
            priors[b]);
        if (!next_priors.empty()) {
            next_priors[b] = next_p;
        }
        for (size_t t = 0; t < steps; ++t) {
            const size_t dst_off = (t * num_seqs + b) * kPleHeads;
            std::copy_n(seq_ids.data() + t * kPleHeads, kPleHeads,
                        ple_ngram_ids_.data() + dst_off);
        }
    }

    wait_ple_h2d_if_pending();
    const size_t raw_bytes = n_tokens * kPleEmbedDim;
    const auto all_ids = std::span<const int64_t>(ple_ngram_ids_.data(), id_count);
#ifdef Q4_ENGINE_HAS_GPU_PLE
    if (weights_.ple_table_on_gpu()) {
        weights_.stage_ple_ids_gpu_async(all_ids, primary_stream_);
        record_ple_h2d();
        return 0;
    }
#endif
    const auto host_view = std::span<std::uint8_t>(staging.host_raw(), raw_bytes);
    const size_t physical_reads = table.lookup(all_ids, host_view);
    Q4_CHECK(cudaMemcpyAsync(staging.device_raw(), staging.host_raw(), raw_bytes,
                             cudaMemcpyHostToDevice, primary_stream_));
    record_ple_h2d();
    return physical_reads;
}

void Q4Engine::run_forward_impl(const EngineForwardInputs& in,
                                EngineForwardOutputs& out,
                                bool is_decode,
                                bool in_graph_capture,
                                int verify_snapshot_base_slot) {
    if (in.total_tokens <= 0 || in.num_seqs <= 0) {
        return;
    }
    const int M = in.total_tokens;
    const int B = in.num_seqs;
    const bool dual_stream = cfg_.enable_dual_stream;
    const bool verify_snap = (verify_snapshot_base_slot >= 0);
    const int snap_stride = static_cast<int>(spec_snapshot_stride());
    const bool is_mixed = (!is_decode && in.num_decode_seqs > 0 && in.num_prefill_seqs > 0);
    const int steps_d = is_mixed ? in.decode_mtp_tokens_per_seq : 1;
    const bool is_mixed_mtp = is_mixed && (steps_d > 1);
    if (!out.packed_prompt_rows.empty() &&
        (is_decode || steps_d != 1 || in_graph_capture || verify_snap || mtp_enabled() ||
         out.all_token_outputs || out.out_prompt_hidden || in.num_emit_seqs <= 0 ||
         in.num_emit_seqs > B || !in.emit_token_indices ||
         out.packed_prompt_rows.size() != static_cast<size_t>(in.num_emit_seqs))) {
        throw std::invalid_argument("packed prompt destinations require selective prefill rows");
    }
    if (is_mixed) {
        if (verify_snap && !is_mixed_mtp) {
            throw std::invalid_argument(
                "run_forward_impl: single-token mixed mode (decode_mtp_tokens_per_seq == 1) cannot run with MTP verify_snap");
        }
        std::string err;
        if (!validate_mixed_forward_inputs(in, &err)) {
            throw std::invalid_argument(err);
        }
        if (!out.packed_prompt_rows.empty() &&
            (in.num_emit_seqs <= in.num_decode_seqs ||
             std::any_of(out.packed_prompt_rows.begin(),
                         out.packed_prompt_rows.begin() + in.num_decode_seqs,
                         [](const q4::BF16* ptr) { return ptr != nullptr; }))) {
            throw std::invalid_argument("mixed prompt destinations require null decode rows");
        }
        if (is_mixed_mtp && in.is_2d_mrope) {
            throw std::invalid_argument(
                "run_forward_impl: mixed MTP does not support 2D M-RoPE");
        }
        if (in.num_decode_seqs > static_cast<int>(cfg_.max_batch_size)) {
            throw std::invalid_argument(
                "run_forward_impl: num_decode_seqs exceeds max_batch_size");
        }
    }
    const int B_d = is_mixed ? in.num_decode_seqs : (is_decode ? B : 0);
    const int M_d = is_mixed ? (B_d * steps_d) : (is_decode ? B : 0);
    const int B_p = is_mixed ? in.num_prefill_seqs : (is_decode ? 0 : B);
    const int M_p = is_mixed ? (M - M_d) : (is_decode ? 0 : M);
    static const int env_pdl_max_m = []() {
        const char* v = std::getenv("Q4_PDL_MAX_M");
        return (v && v[0]) ? std::atoi(v) : 16;
    }();
    static const int env_hc_pdl_pair_max_m = []() {
        const char* v = std::getenv("Q4_HC_PDL_PAIR_MAX_M");
        return (v && v[0]) ? std::atoi(v) : 64;
    }();
    static const int env_hc_down_max_m = []() {
        const char* v = std::getenv("Q4_HC_DOWN_MAX_M");
        return (v && v[0]) ? std::atoi(v) : 8;
    }();
    static const int env_hc_up_max_m = []() {
        const char* v = std::getenv("Q4_HC_UP_MAX_M");
        return (v && v[0]) ? std::atoi(v) : 64;
    }();
    static const int env_gdn_fused_decode = []() {
        const char* v = std::getenv("Q4_GDN_FUSED_DECODE");
        if (!v || !v[0]) return -1;  // auto: B <= 4
        return std::atoi(v);
    }();
    static const int env_gdn_fused_verify = []() {
        const char* v = std::getenv("Q4_GDN_FUSED_VERIFY");
        return (v && v[0]) ? std::atoi(v) : 1;
    }();
    static const int env_gdn_pf_fused_norm = []() {
        const char* v = std::getenv("Q4_GDN_PF_FUSED_NORM");
        return (v && v[0]) ? std::atoi(v) : 0;
    }();
    static const int env_gdn_skip_unused_uw_tmp = []() {
        return gdn_skip_unused_uw_tmp_enabled() ? 1 : 0;
    }();
    static const int env_gdn_fuse_qkvzba = []() {
        const char* v = std::getenv("Q4_GDN_FUSE_QKVZBA");
        return (v && v[0]) ? std::atoi(v) : 1;
    }();
    static const int env_qsa_fuse_qkvidx = []() {
        const char* v = std::getenv("Q4_QSA_FUSE_QKVIDX");
        return (v && v[0]) ? std::atoi(v) : 1;
    }();
    static const int env_qsa_tight_max_groups = []() {
        const char* v = std::getenv("Q4_QSA_TIGHT_MAX_GROUPS");
        return (v && v[0]) ? std::atoi(v) : 1;
    }();
    static const int env_moe_hc_pdl = []() {
        const char* v = std::getenv("Q4_MOE_HC_PDL");
        return (v && v[0]) ? std::atoi(v) : 1;
    }();
    const bool fuse_gdn_qkvzba = (env_gdn_fuse_qkvzba != 0);
    const bool fuse_qsa_qkvidx = (env_qsa_fuse_qkvidx != 0);
    const bool pdl_decode = (is_decode || is_mixed) && (M <= env_pdl_max_m);
    const bool hc_pdl_pair = (is_decode || is_mixed) && (M <= env_hc_pdl_pair_max_m);
    // Verify the whole draft together while matching the reduction order of a
    // target decode step. The two branches of a tree belong to one request.
    const bool greedy_verify = (cfg_.dflash_enabled() || cfg_.mtp_depth > 0) &&
        is_decode && verify_snap && in.sampling.greedy && M >= 2 && M <= 32;
    const int active_rows = in.tree_verify ? 1 : B;
    // Only the physical decode bucket is compact. Direct/eager forwards, mixed
    // batches and verification still use their original shapes.
    const auto* decode_bucket =
        is_decode && in_graph_capture && !verify_snap && M == B && compact_ar_bucket(cfg_, B)
            ? bucket_buffers(static_cast<size_t>(B)) : nullptr;
    const bool compact_ar = decode_bucket && in.token_ids == decode_bucket->token_ids;
    const int padded_rows = (greedy_verify || compact_ar) && cfg_.enable_cuda_graphs
        ? static_cast<int>(select_decode_graph_bucket(active_rows, cfg_.cuda_graph_buckets)) : 0;
    const int ar_rows = padded_rows > 0 ? padded_rows : active_rows;
    const bool ar_order = greedy_verify && ar_rows == 1 && M <= 8;
    const bool batch_ar_order = greedy_verify && ar_rows >= 2 && ar_rows <= 8;
    auto project_pdl = [=](cublasHandle_t blas, const q4::BF16* x, const q4::BF16* w,
                           q4::BF16* y, int m, int n, int k, void* work, size_t bytes,
                           cudaStream_t stream, bool wait, bool trigger, int sms) {
        if (ar_order) {
            gemm_bf16_ar_verify_pdl(blas, x, w, y, m, n, k, work, bytes, stream, wait, trigger, sms);
        } else if (batch_ar_order ||
                   (compact_ar && m == 5 && k == static_cast<int>(kHcDim) &&
                    (n == static_cast<int>(kHcPackedRows) || n == static_cast<int>(kHcRank)))) {
            // Unfused HC down crosses scalar -> TC at M=6. Use its 16-warp
            // reduction with the physical M=5 bounds, never a sixth input.
            gemm_bf16_batched_ar_verify_pdl(blas, x, w, y, m, n, k, work, bytes, stream,
                                            wait, trigger, ar_rows, sms);
        } else {
            gemm_bf16_pdl(blas, x, w, y, m, n, k, work, bytes, stream, wait, trigger, sms);
        }
    };
    auto project = [=](cublasHandle_t blas, const q4::BF16* x, const q4::BF16* w,
                       q4::BF16* y, int m, int n, int k, void* work, size_t bytes,
                       cudaStream_t stream, int sms) {
        if (ar_order || batch_ar_order || compact_ar) {
            project_pdl(blas, x, w, y, m, n, k, work, bytes, stream, false, false, sms);
        } else {
            gemm_bf16(blas, x, w, y, m, n, k, work, bytes, stream, sms);
        }
    };
    const bool prof = enable_stage_profile_ && !in_graph_capture;
    auto prof_begin = [&](cudaStream_t st) -> size_t {
        return __builtin_expect(prof, 0) ? stage_prof_record_event(st) : 0u;
    };
    auto prof_end = [&](StageProfileId id, size_t s_idx, cudaStream_t st) {
        if (__builtin_expect(prof, 0)) {
            const size_t e_idx = stage_prof_record_event(st);
            stage_prof_add_span(id, s_idx, e_idx);
        }
    };

    // Scoped fixed-offset scratch-pool allocations (zero cudaMalloc, CUDA-Graph safe).
    auto scope = arena_.scope();

    q4::BF16* hidden_a = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHcDim);
    q4::BF16* hidden_b = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHcDim);
    q4::BF16* hc_norm = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHcDim);
    q4::BF16* hc_packed = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHcPackedRows);
    q4::BF16* hc_packed_next = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHcPackedRows);
    q4::BF16* hc_low_act = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHcRank);
    q4::BF16* hc_up_out = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHcDim);
    q4::BF16* block_in = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHidden);
    q4::BF16* attn_out = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHidden);
    q4::BF16* moe_routed = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHidden);
    q4::BF16* moe_shared = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHidden);
    q4::BF16* moe_shared_gate = arena_.alloc<q4::BF16>(static_cast<size_t>(M));
    q4::BF16* sample_hidden = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHidden);

    // Scratch buffers shared across layers (non-overlapping lifetimes).
    q4::BF16* ple_embed = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kPleEmbedDim);
    q4::BF16* ple_kv = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kPleKvRows);
    q4::BF16* ple_gated = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHcDim);
    q4::BF16* ple_normed = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kHcDim);

    q4::BF16* gdn_qkvz_buf = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kGdnQkvzbaRows);
    q4::BF16* gdn_qkvz = gdn_qkvz_buf;
    q4::BF16* gdn_ba = gdn_qkvz_buf + static_cast<size_t>(M) * kGdnQkvzRows;
    q4::BF16* gdn_conv_qkv = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kGdnQkvRows);
    q4::BF16* gdn_core_gated = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kGdnOutCols);

    GdnPrefillWorkspace gdn_pf_ws{};
    GdnCpWorkspace gdn_cp_ws{};
    if (M_p > 0) {
        gdn_pf_ws.q = arena_.alloc<q4::BF16>(static_cast<size_t>(M_p) * 2048u);
        gdn_pf_ws.k = arena_.alloc<q4::BF16>(static_cast<size_t>(M_p) * 2048u);
        gdn_pf_ws.v = arena_.alloc<q4::BF16>(static_cast<size_t>(M_p) * 4096u);
        gdn_pf_ws.g = arena_.alloc<float>(static_cast<size_t>(M_p) * 32u);
        gdn_pf_ws.beta = arena_.alloc<float>(static_cast<size_t>(M_p) * 32u);
        gdn_pf_ws.core = arena_.alloc<q4::BF16>(static_cast<size_t>(M_p) * 4096u);
        if (in.chunk_offsets != nullptr && in.total_chunks > 0) {
            const size_t c = static_cast<size_t>(in.total_chunks);
            gdn_cp_ws.G = arena_.alloc<float>(c * 32u * 128u * 128u);
            gdn_cp_ws.dH = arena_.alloc<float>(c * 32u * 128u * 128u);
            if (env_gdn_skip_unused_uw_tmp == 0) {
                gdn_cp_ws.U_tmp = arena_.alloc<float>(c * 32u * 64u * 128u);
                gdn_cp_ws.W_tmp = arena_.alloc<float>(c * 32u * 64u * 128u);
            }
            gdn_cp_ws.Q_eff = arena_.alloc<float>(static_cast<size_t>(M_p) * 32u * 128u);
            gdn_cp_ws.O_local = arena_.alloc<float>(static_cast<size_t>(M_p) * 32u * 128u);
        }
    }

    q4::BF16* qsa_qkv_buf = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kQsaQkvIdxRows);
    q4::BF16* qsa_q_out = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kQsaOCols);
    q4::BF16* qsa_gate_out = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kQsaOCols);
    uint8_t* qsa_iq_out = arena_.alloc<uint8_t>(static_cast<size_t>(M) * 512u);
    q4::BF16* qsa_attn_out = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kQsaOCols);
    int32_t* qsa_selected_blocks = arena_.alloc<int32_t>(static_cast<size_t>(M) * 512u);
    q4::BF16* qsa_dense_raw_k = arena_.alloc<q4::BF16>(
        static_cast<size_t>(B) * kEngineRawTailRingSlots * 128u);
    int64_t* qsa_dense_raw_pos = arena_.alloc<int64_t>(
        static_cast<size_t>(B) * kEngineRawTailRingSlots * 3u);
    const int max_vis_decode = is_mixed
        ? ((in.max_visible_blocks_decode > 0) ? in.max_visible_blocks_decode
                                              : std::max(1, in.max_visible_blocks))
        : std::max(1, in.max_visible_blocks);
    const int max_vis_prefill = is_mixed
        ? ((in.max_visible_blocks_prefill > 0) ? in.max_visible_blocks_prefill
                                               : std::max(1, in.max_visible_blocks))
        : std::max(1, in.max_visible_blocks);
    const QsaIndexChunkPlan idx_plan = plan_qsa_index_chunks_runtime(
        cfg_.max_batch_size,
        static_cast<size_t>(M),
        static_cast<size_t>(std::max(1, in.max_visible_blocks)));
    const QsaIndexChunkPlan idx_plan_decode = is_mixed
        ? plan_qsa_index_chunks_runtime(cfg_.max_batch_size, static_cast<size_t>(M_d),
                                        static_cast<size_t>(max_vis_decode))
        : idx_plan;
    const QsaIndexChunkPlan idx_plan_prefill = is_mixed
        ? plan_qsa_index_chunks_runtime(cfg_.max_batch_size, static_cast<size_t>(M_p),
                                        static_cast<size_t>(max_vis_prefill))
        : idx_plan;
    const size_t idx_logits_elems = is_mixed
        ? std::max(idx_plan_decode.query_chunk_size * idx_plan_decode.logits_stride_elems,
                   idx_plan_prefill.query_chunk_size * idx_plan_prefill.logits_stride_elems)
        : (idx_plan.query_chunk_size * idx_plan.logits_stride_elems);
    float* qsa_index_logits = arena_.alloc<float>(idx_logits_elems);

    const int qsa_decode_queries = is_decode ? M : (is_mixed ? M_d : 0);
    const int split_rows = ar_order || batch_ar_order || compact_ar ? ar_rows : qsa_decode_queries;
    const int qsa_split_k = (split_rows > 0)
        ? effective_qsa_split_k(split_rows, default_qsa_split_k(split_rows))
        : 1;
    float* qsa_partial_acc = nullptr;
    float* qsa_partial_m = nullptr;
    float* qsa_partial_l = nullptr;
    if (qsa_decode_queries > 0 && qsa_split_k > 1) {
        const size_t qhs =
            static_cast<size_t>(qsa_decode_queries) * 16u * static_cast<size_t>(qsa_split_k);
        qsa_partial_acc = arena_.alloc<float>(qhs * 256u);
        qsa_partial_m = arena_.alloc<float>(qhs);
        qsa_partial_l = arena_.alloc<float>(qhs);
    }

    int32_t* mixed_mtp_seq_lens = nullptr;
    int32_t* mixed_mtp_step_cu = nullptr;
    int32_t* mixed_mtp_step_sids = nullptr;
    if (is_mixed_mtp) {
        mixed_mtp_seq_lens = arena_.alloc<int32_t>(static_cast<size_t>(M_d));
        mixed_mtp_step_cu = arena_.alloc<int32_t>(static_cast<size_t>(B_d + 1));
        mixed_mtp_step_sids = arena_.alloc<int32_t>(static_cast<size_t>(B_d));
        const int meta_n = std::max(M_d, B_d + 1);
        init_mixed_mtp_qsa_meta_kernel<<<(meta_n + 63) / 64, 64, 0, primary_stream_>>>(
            in.seq_lens, mixed_mtp_seq_lens, mixed_mtp_step_cu, mixed_mtp_step_sids,
            B_d, steps_d);
        Q4_CHECK(cudaGetLastError());
    }

    const MoeWorkspaceLayout moe_layout = moe_workspace_plan(M);
    void* moe_ws_mem = arena_.alloc_bytes(moe_layout.total_bytes, MoeConfig::kAlignBytes);
    MoeWorkspace moe_ws = MoeWorkspace::bind(moe_ws_mem, moe_layout);

    constexpr size_t kGemvWsBytes = size_t{64} << 20;
    void* gemv_ws = arena_.alloc_bytes(kGemvWsBytes, kArenaAlignment);
    void* aux_gemv_ws = arena_.alloc_bytes(kAuxGemvWsBytes, kArenaAlignment);

    // 1. Token embedding gather -> [M, 4, 2048] BF16.
    {
        const size_t t_emb = prof_begin(primary_stream_);
        const int vec_w = static_cast<int>(kHidden) / 8;
        const int total_vecs = M * vec_w;
        constexpr int kThreads = 256;
        embed_tokens_gather_kernel<<<(total_vecs + kThreads - 1) / kThreads, kThreads, 0, primary_stream_>>>(
            in.token_ids, weights_.embed_tokens(), hidden_a, M,
            static_cast<int>(kHidden), static_cast<int>(kHcStreams));
        Q4_CHECK(cudaGetLastError());
        prof_end(StageProfileId::EmbedPle, t_emb, primary_stream_);
    }

    q4::BF16* hidden = hidden_a;
    q4::BF16* next_hidden = hidden_b;
    bool has_pending = false;
    const q4::BF16* pending_routed = nullptr;
    const q4::BF16* pending_shared = nullptr;
    const q4::BF16* pending_shared_gate = nullptr;
    const q4::BF16* pending_inj = nullptr;
    int pending_inj_stride = 0;

    // SM120 graph dispatch for the HC merge and projection.
    // For M <= 8, fuse the merge, normalization and down projection.
    // For M >= 9, use separate merge-normalization, GEMM and SiLU gating kernels.
    const int kHcCombineNormDownFusedMaxM = batch_ar_order && ar_rows <= env_hc_down_max_m
        ? 32 : env_hc_down_max_m;
    auto run_hc_mix = [&](const HcWeights& hw,
                          const q4::BF16* routed,
                          const q4::BF16* shared,
                          const q4::BF16* shared_gate,
                          const q4::BF16* inj,
                          int inj_stride,
                          q4::BF16* out_block_in,
                          bool prev_triggered_pdl,
                          bool trigger_next_pdl,
                          q4::BF16* aux_capture_out = nullptr,
                          int aux_capture_stride = 0) {
        const size_t t_hc = prof_begin(primary_stream_);
        bool down_triggered_pdl = false;
        if (routed != nullptr && M <= kHcCombineNormDownFusedMaxM) {
            // Fused 4-stream HC combine + grouped Gemma RMSNorm + packed [272, 8192] down_inject.
            // Double-buffered hc_packed_next ensures out_packed never aliases inj (in hc_packed).
            launch_hc_combine_norm_down_fused_pdl(
                hidden, routed, shared, shared_gate, inj, hw.norm, hw.packed_down_inject,
                next_hidden, hc_norm, hc_packed_next,
                M, static_cast<int>(kHcPackedRows),
                static_cast<int>(kHcDim), static_cast<int>(kHidden),
                static_cast<int>(kHidden), inj_stride,
                static_cast<int>(kHcDim), static_cast<int>(kHcDim),
                static_cast<int>(kHcPackedRows),
                static_cast<int>(kHidden), static_cast<int>(kHcStreams),
                /*weight_shared=*/false, kEngineNormEps, primary_stream_,
                /*pdl_wait=*/(pdl_decode && prev_triggered_pdl),
                /*pdl_trigger=*/hc_pdl_pair);
            down_triggered_pdl = hc_pdl_pair;
            std::swap(hidden, next_hidden);
            std::swap(hc_packed, hc_packed_next);
        } else {
            const bool hc_down_pdl = (is_decode || is_mixed) && (M <= 32) && hc_pdl_pair;
            if (routed != nullptr) {
                launch_hc_combine_norm_pdl(
                    hidden, routed, shared, shared_gate, inj, hw.norm,
                    next_hidden, hc_norm,
                    M, static_cast<int>(kHcDim), static_cast<int>(kHidden),
                    static_cast<int>(kHidden), inj_stride,
                    static_cast<int>(kHcDim), static_cast<int>(kHcDim),
                    static_cast<int>(kHidden), static_cast<int>(kHcStreams),
                    /*weight_shared=*/false, kEngineNormEps, primary_stream_,
                    /*pdl_wait=*/(pdl_decode && prev_triggered_pdl),
                    /*pdl_trigger=*/hc_down_pdl);
                std::swap(hidden, next_hidden);
            } else {
                launch_grouped_gemma_rmsnorm(
                    hidden, hw.norm, hc_norm,
                    M, static_cast<int>(kHcDim), static_cast<int>(kHcDim),
                    static_cast<int>(kHcDim), static_cast<int>(kHcStreams),
                    /*weight_shared=*/false, kEngineNormEps, primary_stream_);
            }
            // Packed [272, 8192] = [256 down, 4 inject, 12 zero-pad].
            if (pdl_decode || hc_down_pdl) {
                project_pdl(primary_blas_.handle, hc_norm, hw.packed_down_inject, hc_packed_next,
                              M, static_cast<int>(kHcPackedRows), static_cast<int>(kHcDim),
                              gemv_ws, kGemvWsBytes, primary_stream_,
                              /*pdl_wait=*/(routed != nullptr && hc_down_pdl),
                              /*pdl_trigger=*/hc_pdl_pair, q4_get_device_sm_count());
                down_triggered_pdl = hc_pdl_pair;
            } else {
                project(primary_blas_.handle, hc_norm, hw.packed_down_inject, hc_packed_next,
                          M, static_cast<int>(kHcPackedRows), static_cast<int>(kHcDim),
                          gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
            }
            std::swap(hc_packed, hc_packed_next);
        }
        if (M <= env_hc_up_max_m) {
            launch_hc_silu_up_gate_mix_fused_pdl(
                hc_packed, hw.up, hc_norm, out_block_in, M,
                static_cast<int>(kHcPackedRows), static_cast<int>(kHcDim),
                static_cast<int>(kHidden), static_cast<int>(kHidden),
                static_cast<int>(kHcStreams), static_cast<int>(kHcRank),
                primary_stream_,
                /*pdl_wait=*/down_triggered_pdl,
                /*pdl_trigger=*/(pdl_decode && trigger_next_pdl),
                aux_capture_out,
                aux_capture_stride);
        } else {
            launch_hc_silu(hc_packed, hc_low_act, M,
                           static_cast<int>(kHcPackedRows), static_cast<int>(kHcRank),
                           static_cast<int>(kHcRank), static_cast<int>(kHcStreams),
                           primary_stream_);
            project(primary_blas_.handle, hc_low_act, hw.up, hc_up_out,
                      M, static_cast<int>(kHcDim), static_cast<int>(kHcRank),
                      gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
            launch_hc_gate_mix(hc_norm, hc_up_out, out_block_in, M,
                               static_cast<int>(kHcDim), static_cast<int>(kHcDim),
                               static_cast<int>(kHidden),
                               static_cast<int>(kHidden), static_cast<int>(kHcStreams),
                               primary_stream_);
        }
        prof_end(StageProfileId::Hc, t_hc, primary_stream_);
    };

    const auto& all_experts = weights_.layer_experts();

    // Post-merge O(1) zero-copy GDN SSM rollback hook:
    const int gdn_scratch_max_b = static_cast<int>(
        std::max<size_t>(cfg_.mtp_depth > 0 ? 2u : 1u, cfg_.max_batch_size));
    const bool is_ragged_verify =
        dflash_verify_is_ragged_ && verify_snap && !is_mixed &&
        (in.cu_seqlens_q != nullptr) && (in.seq_ids != nullptr) &&
        B > 0 && B <= gdn_scratch_max_b && M > 0;
    const int gdn_verify_steps = (!is_mixed && verify_snap && !is_ragged_verify && B > 0) ? (M / B) : 0;
    const bool gdn_verify_multistep_path =
        is_ragged_verify ||
        (!is_mixed && verify_snap && gdn_verify_steps >= 1 && (M % B) == 0 &&
         B <= gdn_scratch_max_b);
    const size_t max_resolved_b =
        std::max<size_t>({cfg_.max_batch_size, kMtpMaxBatchSize, size_t{1}});

#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
    const int32_t* gdn_ssm_indices = in.state_indices;
    if (!gdn_verify_multistep_path && gdn_ssm_slot_map_dev_ != nullptr) {
        int32_t* resolved_dst =
            (static_cast<size_t>(B) <= max_resolved_b && gdn_resolved_state_indices_dev_ != nullptr)
                ? gdn_resolved_state_indices_dev_
                : arena_.alloc<int32_t>(static_cast<size_t>(B));
        launch_resolve_gdn_ssm_indices(
            in.state_indices, gdn_ssm_slot_map_dev_, resolved_dst,
            B, static_cast<int32_t>(gdn_ssm_slot_map_size_), primary_stream_);
        gdn_ssm_indices = resolved_dst;
    }
#else
    const int32_t* gdn_ssm_indices = in.state_indices;
#endif

    // 2. All 40 layers (30 GDN + 10 QSA + Layer-1 PLE + MoE).
    for (size_t i = 0; i < kLayers; ++i) {
        const LayerWeights& lw = weights_.layer(i);

        // Layer-1 PLE materialized between Layer 0's deferred MoE output and Layer 1's HC.
        if (i == kPleLayer) {
            const size_t t_ple = prof_begin(primary_stream_);
            if (has_pending) {
                launch_hc_combine(
                    hidden, pending_routed, pending_shared, pending_shared_gate, pending_inj,
                    next_hidden, M, static_cast<int>(kHcDim), static_cast<int>(kHidden),
                    static_cast<int>(kHidden), pending_inj_stride,
                    static_cast<int>(kHcDim), static_cast<int>(kHidden),
                    static_cast<int>(kHcStreams), primary_stream_);
                std::swap(hidden, next_hidden);
                has_pending = false;
                pending_routed = pending_shared = pending_shared_gate = pending_inj = nullptr;
            }
            if (!in_graph_capture && !in.host_tokens_for_ple.empty()) {
                const bool gpu_prefill_ple =
                    weights_.ple_table_on_gpu() &&
                    ple_hash_consts_dev_ != nullptr &&
                    in.token_ids != nullptr &&
                    in.seq_ids != nullptr &&
                    in.cu_seqlens_q != nullptr &&
                    !is_decode && !is_mixed_mtp && !verify_snap &&
                    static_cast<size_t>(M) <= weights_.ple_staging().max_tokens() &&
                    (B == 1 || (!in.ple_priors.empty() && !in.host_cu_seqlens_q.empty() &&
                                in.ple_priors.size() >= static_cast<size_t>(B) &&
                                in.host_cu_seqlens_q.size() >= static_cast<size_t>(B + 1)));
                if (gpu_prefill_ple) {
                    // Zero CPU hashing stall: copy tiny [B, 2] priors and hash+gather all M*16
                    // FP8 PLE rows directly on GPU.
                    int64_t* priors_dev = arena_.alloc<int64_t>(static_cast<size_t>(B) * 2u);
                    const size_t prior_elems = static_cast<size_t>(B) * 2u;
                    cudaEvent_t* prior_done_evt = nullptr;
                    bool* prior_in_flight = nullptr;
                    int64_t* h_priors = ple_priors_staging_for(this).acquire(
                        prior_elems, primary_stream_, prior_done_evt, prior_in_flight);
                    for (int b = 0; b < B; ++b) {
                        const q4::PleTable::History pr =
                            !in.ple_priors.empty() ? in.ple_priors[static_cast<size_t>(b)] : in.ple_prior;
                        h_priors[static_cast<size_t>(b) * 2u + 0u] = pr[0];
                        h_priors[static_cast<size_t>(b) * 2u + 1u] = pr[1];
                        const size_t s = (B == 1) ? 0u : static_cast<size_t>(in.host_cu_seqlens_q[static_cast<size_t>(b)]);
                        const size_t e = (B == 1) ? in.host_tokens_for_ple.size()
                                                  : static_cast<size_t>(in.host_cu_seqlens_q[static_cast<size_t>(b + 1)]);
                        q4::PleTable::History next_pr = pr;
                        if (e > s && e <= in.host_tokens_for_ple.size()) {
                            const size_t len = e - s;
                            if (len == 1u) {
                                next_pr = {pr[1], in.host_tokens_for_ple[s]};
                            } else {
                                next_pr = {in.host_tokens_for_ple[e - 2u], in.host_tokens_for_ple[e - 1u]};
                            }
                        }
                        if (!in.next_ple_priors.empty() && static_cast<size_t>(b) < in.next_ple_priors.size()) {
                            in.next_ple_priors[static_cast<size_t>(b)] = next_pr;
                        }
                        if (in.ple_next_prior != nullptr && b == B - 1) {
                            *in.ple_next_prior = next_pr;
                        }
                    }
                    Q4_CHECK(cudaMemcpyAsync(priors_dev, h_priors,
                                             prior_elems * sizeof(int64_t),
                                             cudaMemcpyHostToDevice, primary_stream_));
                    Q4_CHECK(cudaEventRecord(*prior_done_evt, primary_stream_));
                    *prior_in_flight = true;
                    prefill_ple_hash_and_gather_kernel<<<M, 64, 0, primary_stream_>>>(
                        in.token_ids, in.seq_ids, in.cu_seqlens_q, priors_dev, M,
                        ple_hash_consts_dev_, weights_.ple_table_gpu(),
                        weights_.ple_staging().device_raw());
                    Q4_CHECK(cudaGetLastError());
                } else if (!in.ple_priors.empty()) {
                    stage_ple_async(in.host_tokens_for_ple,
                                    in.host_cu_seqlens_q,
                                    in.ple_priors,
                                    in.next_ple_priors);
                    if (in.ple_next_prior != nullptr && !in.next_ple_priors.empty()) {
                        *in.ple_next_prior = in.next_ple_priors.back();
                    }
                } else {
                    if (B > 1) {
                        throw std::invalid_argument(
                            "Q4Engine: batched PLE (B > 1) requires per-sequence ple_priors");
                    }
                    q4::PleTable::History next_prior{};
                    stage_ple_async(in.host_tokens_for_ple, in.ple_prior, next_prior);
                    if (in.ple_next_prior != nullptr) {
                        *in.ple_next_prior = next_prior;
                    }
                }
            }
            const PleDenseWeights& pw = weights_.ple_dense();
            launch_ple_fp8_dequant_scale(
                weights_.ple_staging().device_raw(), pw.weight_scale, ple_embed,
                M, static_cast<int>(kPleEmbedDim), primary_stream_);
            if (pdl_decode) {
                project_pdl(primary_blas_.handle, ple_embed, pw.kv_proj, ple_kv,
                              M, static_cast<int>(kPleKvRows), static_cast<int>(kPleEmbedDim),
                              gemv_ws, kGemvWsBytes, primary_stream_,
                              /*pdl_wait=*/false, /*pdl_trigger=*/true, q4_get_device_sm_count());
            } else {
                project(primary_blas_.handle, ple_embed, pw.kv_proj, ple_kv,
                          M, static_cast<int>(kPleKvRows), static_cast<int>(kPleEmbedDim),
                          gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
            }
            launch_ple_gate_pdl(
                ple_kv, ple_kv + kPleKeyRows, hidden,
                pw.norm_key, pw.norm_query, pw.norm_conv,
                ple_gated, ple_normed, M,
                static_cast<int>(kPleKvRows), static_cast<int>(kPleKvRows),
                static_cast<int>(kPleValueRows), static_cast<int>(kHcStreams),
                kEngineNormEps, primary_stream_,
                /*pdl_wait=*/pdl_decode, /*pdl_trigger=*/is_decode);
            const int64_t ple_slot_stride = 9LL * static_cast<int64_t>(kHcDim);
            const int64_t ple_time_stride = static_cast<int64_t>(kHcDim);
            if (is_mixed_mtp) {
                // 混合批投机验证：解码段按步排布在 [0, M_d)，预填充段在 [M_d, M)。
                for (int t = 0; t < steps_d; ++t) {
                    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(B_d) * kHcDim;
                    launch_ple_dilated_conv_decode_pdl(
                        ple_normed + row_off,
                        ple_conv_states_, pw.conv1d,
                        ple_gated + row_off,
                        hidden + row_off,
                        in.state_indices, (t == 0) ? in.has_initial_states : nullptr, B_d,
                        ple_slot_stride, ple_time_stride, 1,
                        static_cast<int>(kHcDim), static_cast<int>(kPleConvK), 3, -1,
                        primary_stream_, /*pdl_wait=*/false, /*pdl_trigger=*/false);
                    if (verify_snap && t < steps_d - 1) {
                        const dim3 snap_grid(36u, static_cast<unsigned>(B_d));
                        snapshot_ple_state_kernel<<<snap_grid, 256, 0, primary_stream_>>>(
                            ple_conv_states_, in.state_indices, verify_snapshot_base_slot, snap_stride, t);
                        Q4_CHECK(cudaGetLastError());
                    }
                }
                const size_t pf_off = static_cast<size_t>(M_d) * kHcDim;
                const uint8_t* pf_has_init =
                    (in.has_initial_states != nullptr) ? (in.has_initial_states + B_d) : nullptr;
                launch_ple_dilated_conv_prefill(
                    ple_normed + pf_off, ple_conv_states_, pw.conv1d,
                    ple_gated + pf_off, hidden + pf_off,
                    in.state_indices + B_d, in.prefill_cu_seqlens_q, pf_has_init, M_p, B_p,
                    ple_slot_stride, ple_time_stride, 1,
                    static_cast<int>(kHcDim), static_cast<int>(kPleConvK), 3, -1,
                    primary_stream_);
            } else if (verify_snap) {
                // Single-launch fused PLE dilated conv verify multistep (uniform step-major or ragged seq-major).
                const int verify_steps = is_ragged_verify ? 0 : (M / B);
                launch_ple_dilated_conv_verify_multistep_pdl(
                    ple_normed, ple_conv_states_, pw.conv1d,
                    ple_gated, hidden, next_hidden,
                    in.state_indices, in.has_initial_states,
                    verify_steps, B, verify_snapshot_base_slot, snap_stride,
                    ple_slot_stride, ple_time_stride, static_cast<int>(kHcDim),
                    primary_stream_, /*pdl_wait=*/is_decode,
                    is_ragged_verify ? in.cu_seqlens_q : nullptr);
                std::swap(hidden, next_hidden);
            } else if (is_decode) {
                launch_ple_dilated_conv_decode_pdl(
                    ple_normed, ple_conv_states_, pw.conv1d, ple_gated, hidden,
                    in.state_indices, in.has_initial_states, B,
                    ple_slot_stride, ple_time_stride, 1,
                    static_cast<int>(kHcDim), static_cast<int>(kPleConvK), 3, -1,
                    primary_stream_, /*pdl_wait=*/true, /*pdl_trigger=*/false);
                std::swap(hidden, ple_gated);
            } else {
                launch_ple_dilated_conv_prefill(
                    ple_normed, ple_conv_states_, pw.conv1d, ple_gated, hidden,
                    in.state_indices, in.cu_seqlens_q, in.has_initial_states, M, B,
                    ple_slot_stride, ple_time_stride, 1,
                    static_cast<int>(kHcDim), static_cast<int>(kPleConvK), 3, -1,
                    primary_stream_);
                std::swap(hidden, ple_gated);
            }
            if (is_mixed_mtp) {
                std::swap(hidden, ple_gated);
            }
            prof_end(StageProfileId::EmbedPle, t_ple, primary_stream_);
        }

        // 2a. Pre-mixer HC mix (preceded by embed_gather, PLE, or MoE stream join => pdl_wait=false).
        // DFlash2 target feature extraction (verified against SGLang PR #55681):
        // target_layer_ids=[19,23,27,31,35] -> capture block_in [M, 2048] immediately after
        // attn_hc.mix at 0-based engine layers {20, 24, 28, 32, 36} (all GDN layers).
        // When M <= env_hc_up_max_m and all [0..M) rows are captured, fuse directly into
        // launch_hc_silu_up_gate_mix_fused_pdl epilogue (zero extra launch, zero aux_stream_ sync,
        // full single-stream early-start chaining into GDN in_proj_qkvzba!).
        const bool capture_dflash_here =
            (out.out_dflash_aux != nullptr) &&
            (i == 20u || i == 24u || i == 28u || i == 32u || i == 36u);
        const int df_slot = capture_dflash_here ? static_cast<int>((i - 20u) / 4u) : 0; // 0..4
        const int df_row_off = capture_dflash_here ? std::clamp(out.dflash_aux_row_offset, 0, M) : 0;
        int df_num_rows = capture_dflash_here ? (M - df_row_off) : 0;
        if (capture_dflash_here && out.dflash_aux_max_rows > 0 && df_num_rows > out.dflash_aux_max_rows) {
            df_num_rows = out.dflash_aux_max_rows;
        }
        const bool capture_dflash_active = capture_dflash_here && (df_num_rows > 0);
        // The fused HC epilogue writes all M rows into aux_capture_out. Allow fused
        // prefix capture (df_num_rows <= M) only when the destination buffer can hold
        // all M rows safely (e.g. 64-row fallback buffer during mixed batches).
        const int fused_aux_cap =
            (out.out_dflash_aux == dflash_decode_fallback_aux_buf_)
                ? 64
                : ((out.out_dflash_aux == dflash_prefill_aux_buf_)
                       ? static_cast<int>(kEngineDFlash2SlidingWindow)
                       : ((out.out_dflash_aux == dflash_verify_aux_buf_)
                              ? static_cast<int>(dflash_max_batch_size() * kEngineDFlash2MaxBlockSize)
                              : df_num_rows));
        const bool capture_dflash_fused =
            capture_dflash_active && (M <= env_hc_up_max_m) && (df_row_off == 0) &&
            (df_num_rows <= M) && (M <= fused_aux_cap);
        const bool capture_dflash_on_aux =
            capture_dflash_active && !capture_dflash_fused && !fuse_gdn_qkvzba && dual_stream && !lw.is_qsa;
        const bool capture_dflash_inline =
            capture_dflash_active && !capture_dflash_fused && !capture_dflash_on_aux;
        q4::BF16* df_epilogue_out = capture_dflash_fused
            ? (out.out_dflash_aux + static_cast<size_t>(df_slot) * kHidden)
            : nullptr;
        const int df_epilogue_stride = capture_dflash_fused
            ? static_cast<int>(kEngineDFlash2TargetAuxDim)
            : 0;
        run_hc_mix(lw.attn_hc,
                   has_pending ? pending_routed : nullptr,
                   has_pending ? pending_shared : nullptr,
                   has_pending ? pending_shared_gate : nullptr,
                   has_pending ? pending_inj : nullptr,
                   pending_inj_stride,
                   block_in,
                   /*prev_triggered_pdl=*/false,
                   /*trigger_next_pdl=*/!capture_dflash_inline,
                   df_epilogue_out,
                   df_epilogue_stride);
        if (capture_dflash_inline) {
            const size_t t_dfc = prof_begin(primary_stream_);
            capture_dflash_layer_hidden_kernel<<<df_num_rows, 256, 0, primary_stream_>>>(
                block_in + static_cast<size_t>(df_row_off) * kHidden,
                out.out_dflash_aux,
                df_num_rows,
                df_slot);
            Q4_CHECK(cudaGetLastError());
            prof_end(StageProfileId::DFlashCapture, t_dfc, primary_stream_);
        }
#ifdef Q4_ENGINE_HAS_DFLASH2
        if ((capture_dflash_fused || capture_dflash_inline) &&
            i == 36u && dflash_precommit_active_ && dflash_runtime_ready() &&
            dflash_precommit_batch_size_ > 0 &&
            (dflash_precommit_is_ragged_ ? (dflash_precommit_total_tokens_ > 0)
                                         : (dflash_precommit_block_size_ > 0))) {
            dflash_precommit_fork_evt_.record(primary_stream_);
            Q4_CHECK(cudaStreamWaitEvent(dflash_precommit_stream_, dflash_precommit_fork_evt_.handle, 0));
            const size_t t_pc = prof_begin(dflash_precommit_stream_);
            if (dflash_precommit_is_ragged_) {
                dflash_model_->precompute_context_kv_ragged(
                    out.out_dflash_aux, dflash_precommit_total_tokens_, dflash_precommit_batch_size_,
                    in.cu_seqlens_q, in.seq_ids, dflash_verify_start_pos_dev_,
                    dflash_precommit_blas_.handle, dflash_precommit_stream_);
            } else {
                dflash_model_->precompute_context_kv(
                    out.out_dflash_aux, dflash_precommit_batch_size_, dflash_precommit_block_size_,
                    dflash_verify_start_pos_dev_, dflash_precommit_blas_.handle, dflash_precommit_stream_);
            }
            prof_end(StageProfileId::DFlashCommit, t_pc, dflash_precommit_stream_);
            dflash_precommit_join_evt_.record(dflash_precommit_stream_);
            dflash_precommit_in_flight_ = true;
        }
#endif
        const q4::BF16* attn_inj = hc_packed + kHcRank;
        has_pending = false;
        bool copy_gdn_ba_for_rollback = false;
        q4::BF16* copy_gdn_ba_dst = nullptr;

        // 2b. Sequence mixer: GDN (30 layers) or QSA (10 layers).
        if (!lw.is_qsa) {
            const size_t t_gdn_all = prof_begin(primary_stream_);
            const size_t gslot = gdn_layer_to_slot(i);
            const bool gdn_in_proj_pdl = pdl_decode && !capture_dflash_inline;
            const bool use_stride2_gdn =
                (dflash_gdn_verify_mode_ >= 1) && verify_snap && !is_mixed &&
                B > 0 &&
                (is_ragged_verify || ((M % B == 0) && ((M / B) <= kEngineGdnMaxVerifySteps))) &&
                (B <= gdn_scratch_max_b) &&
                (dflash_gdn_conv_qkv_all_ != nullptr) && (dflash_gdn_ba_all_ != nullptr) &&
                (static_cast<size_t>(M) <= dflash_max_batch_size() * kEngineDFlash2MaxBlockSize);
            q4::BF16* layer_gdn_ba = use_stride2_gdn
                ? (dflash_gdn_ba_all_ + gslot * static_cast<size_t>(M) * kGdnBaRows)
                : gdn_ba;
            q4::BF16* layer_gdn_conv_qkv = use_stride2_gdn
                ? (dflash_gdn_conv_qkv_all_ + gslot * static_cast<size_t>(M) * kGdnQkvRows)
                : gdn_conv_qkv;
            const int64_t gdn_qkvz_stride = fuse_gdn_qkvzba
                ? static_cast<int64_t>(kGdnQkvzbaRows)
                : static_cast<int64_t>(kGdnQkvzRows);
            const int64_t gdn_ba_stride = fuse_gdn_qkvzba
                ? static_cast<int64_t>(kGdnQkvzbaRows)
                : static_cast<int64_t>(kGdnBaRows);
            const q4::BF16* layer_gdn_ba_in = fuse_gdn_qkvzba
                ? (gdn_qkvz + kGdnQkvzRows)
                : layer_gdn_ba;
            if (fuse_gdn_qkvzba && use_stride2_gdn) {
                copy_gdn_ba_for_rollback = true;
                copy_gdn_ba_dst = layer_gdn_ba;
            }
            if (fuse_gdn_qkvzba) {
                // Single fused [12352, 2048] projection on primary_stream_ (eliminates 30 in_proj_ba GEMMs
                // + 60 dual-stream CUDA events/step and restores full single-stream early-start chaining into GDN!).
                if (gdn_in_proj_pdl) {
                    project_pdl(primary_blas_.handle, block_in, lw.gdn.in_proj_qkvzba, gdn_qkvz,
                                  M, static_cast<int>(kGdnQkvzbaRows), static_cast<int>(kHidden),
                                  gemv_ws, kGemvWsBytes, primary_stream_,
                                  /*pdl_wait=*/true, /*pdl_trigger=*/true, q4_get_device_sm_count());
                } else {
                    project(primary_blas_.handle, block_in, lw.gdn.in_proj_qkvzba, gdn_qkvz,
                              M, static_cast<int>(kGdnQkvzbaRows), static_cast<int>(kHidden),
                              gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
                }
            } else if (dual_stream) {
                // 双流并行：主流算 in_proj_qkvz（接续前序提前启动信号）|| 辅助流算 in_proj_ba (+ optional 5-layer capture)。
                gdn_fork_evt_.record(primary_stream_);
                Q4_CHECK(cudaStreamWaitEvent(aux_stream_, gdn_fork_evt_.handle, 0));
                if (capture_dflash_on_aux) {
                    const size_t t_dfc = prof_begin(aux_stream_);
                    capture_dflash_layer_hidden_kernel<<<df_num_rows, 256, 0, aux_stream_>>>(
                        block_in + static_cast<size_t>(df_row_off) * kHidden,
                        out.out_dflash_aux,
                        df_num_rows,
                        df_slot);
                    Q4_CHECK(cudaGetLastError());
                    prof_end(StageProfileId::DFlashCapture, t_dfc, aux_stream_);
#ifdef Q4_ENGINE_HAS_DFLASH2
                    if (i == 36u && dflash_precommit_active_ && dflash_runtime_ready() &&
                        dflash_precommit_batch_size_ > 0 &&
                        (dflash_precommit_is_ragged_ ? (dflash_precommit_total_tokens_ > 0)
                                                     : (dflash_precommit_block_size_ > 0))) {
                        // Fork onto dedicated 3rd stream so layers 37-39 on primary_stream_ &
                        // aux_stream_ never stall waiting for precompute_context_kv!
                        dflash_precommit_fork_evt_.record(aux_stream_);
                        Q4_CHECK(cudaStreamWaitEvent(dflash_precommit_stream_,
                                                     dflash_precommit_fork_evt_.handle, 0));
                        const size_t t_pc = prof_begin(dflash_precommit_stream_);
                        if (dflash_precommit_is_ragged_) {
                            dflash_model_->precompute_context_kv_ragged(
                                out.out_dflash_aux, dflash_precommit_total_tokens_,
                                dflash_precommit_batch_size_, in.cu_seqlens_q, in.seq_ids,
                                dflash_verify_start_pos_dev_, dflash_precommit_blas_.handle,
                                dflash_precommit_stream_);
                        } else {
                            dflash_model_->precompute_context_kv(
                                out.out_dflash_aux, dflash_precommit_batch_size_, dflash_precommit_block_size_,
                                dflash_verify_start_pos_dev_, dflash_precommit_blas_.handle, dflash_precommit_stream_);
                        }
                        prof_end(StageProfileId::DFlashCommit, t_pc, dflash_precommit_stream_);
                        dflash_precommit_join_evt_.record(dflash_precommit_stream_);
                        dflash_precommit_in_flight_ = true;
                    }
#endif
                }
                project(aux_blas_.handle, block_in, lw.gdn.in_proj_ba, layer_gdn_ba,
                          M, static_cast<int>(kGdnBaRows), static_cast<int>(kHidden),
                          aux_gemv_ws, kAuxGemvWsBytes, aux_stream_, q4_get_device_sm_count());
                gdn_join_evt_.record(aux_stream_);
                if (gdn_in_proj_pdl) {
                    project_pdl(primary_blas_.handle, block_in, lw.gdn.in_proj_qkvz, gdn_qkvz,
                                  M, static_cast<int>(kGdnQkvzRows), static_cast<int>(kHidden),
                                  gemv_ws, kGemvWsBytes, primary_stream_,
                                  /*pdl_wait=*/true, /*pdl_trigger=*/false, q4_get_device_sm_count());
                } else {
                    project(primary_blas_.handle, block_in, lw.gdn.in_proj_qkvz, gdn_qkvz,
                              M, static_cast<int>(kGdnQkvzRows), static_cast<int>(kHidden),
                              gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
                }
                Q4_CHECK(cudaStreamWaitEvent(primary_stream_, gdn_join_evt_.handle, 0));
            } else if (gdn_in_proj_pdl) {
                // Chained single-stream M=1..16 decode GEMVs: HC up -> in_proj_qkvz -> in_proj_ba -> GDN conv1d/fused_decode.
                project_pdl(primary_blas_.handle, block_in, lw.gdn.in_proj_qkvz, gdn_qkvz,
                              M, static_cast<int>(kGdnQkvzRows), static_cast<int>(kHidden),
                              gemv_ws, kGemvWsBytes, primary_stream_,
                              /*pdl_wait=*/true, /*pdl_trigger=*/true, q4_get_device_sm_count());
                project_pdl(primary_blas_.handle, block_in, lw.gdn.in_proj_ba, layer_gdn_ba,
                              M, static_cast<int>(kGdnBaRows), static_cast<int>(kHidden),
                              gemv_ws, kGemvWsBytes, primary_stream_,
                              /*pdl_wait=*/true, /*pdl_trigger=*/true, q4_get_device_sm_count());
            } else {
                project(primary_blas_.handle, block_in, lw.gdn.in_proj_qkvz, gdn_qkvz,
                          M, static_cast<int>(kGdnQkvzRows), static_cast<int>(kHidden),
                          gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
                project(primary_blas_.handle, block_in, lw.gdn.in_proj_ba, layer_gdn_ba,
                          M, static_cast<int>(kGdnBaRows), static_cast<int>(kHidden),
                          gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
            }
            const bool gdn_in_proj_triggers_pdl = (fuse_gdn_qkvzba || !dual_stream) && gdn_in_proj_pdl;

            GdnKernelWeightsMirror gw{};
            gw.conv_weight = lw.gdn.conv1d;
            gw.a_log = lw.gdn.a_log;
            gw.dt_bias = lw.gdn.dt_bias;
            gw.norm_weight = lw.gdn.norm;

            GdnConvStateDesc conv_desc{};
            conv_desc.data = gdn_conv_states_[gslot];
            GdnRecurrentStateDesc ssm_desc{};
            ssm_desc.data = gdn_ssm_states_[gslot];

            if (is_ragged_verify) {
                GdnDecodeFusedScratch fs{};
                fs.core_fp32 = gdn_fused_core_fp32_;
                fs.partial_sq = gdn_fused_partial_sq_;
                fs.done_count = gdn_fused_done_count_;
                const size_t t_gdn_conv = prof_begin(primary_stream_);
                launch_gdn_conv1d_verify_ragged_pdl(
                    gdn_qkvz,
                    lw.gdn.conv1d,
                    conv_desc,
                    in.state_indices,
                    in.cu_seqlens_q,
                    layer_gdn_conv_qkv,
                    B,
                    primary_stream_,
                    verify_snapshot_base_slot,
                    snap_stride,
                    gdn_qkvz_stride,
                    static_cast<int64_t>(kGdnQkvRows),
                    /*pdl_wait=*/gdn_in_proj_triggers_pdl);
                prof_end(StageProfileId::GdnConv, t_gdn_conv, primary_stream_);

                const size_t t_gdn_rec = prof_begin(primary_stream_);
                const int eff_mode =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
                    (use_stride2_gdn && dflash_gdn_verify_mode_ >= 2 && gdn_ssm_slot_map_dev_ != nullptr)
                        ? 2
                        : 0;
#else
                    0;
#endif
                const int ssm_snap_stride = (eff_mode >= 2)
                    ? static_cast<int>(dflash_gdn_ssm_snapshot_stride_for_mode(
                          static_cast<size_t>(std::max(1, snap_stride)), eff_mode))
                    : snap_stride;
                const int32_t* ssm_slot_map_ptr =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
                    gdn_ssm_slot_map_dev_;
#else
                    nullptr;
#endif
                launch_gdn_recurrent_verify_ragged_mapped_mode(
                    layer_gdn_conv_qkv,
                    gdn_qkvz + kGdnQkvRows,
                    layer_gdn_ba_in,
                    lw.gdn.a_log,
                    lw.gdn.dt_bias,
                    lw.gdn.norm,
                    ssm_desc,
                    in.state_indices,
                    ssm_slot_map_ptr,
                    in.cu_seqlens_q,
                    fs,
                    gdn_core_gated,
                    B,
                    primary_stream_,
                    verify_snapshot_base_slot,
                    ssm_snap_stride,
                    static_cast<int64_t>(kGdnQkvRows),
                    gdn_qkvz_stride,
                    gdn_ba_stride,
                    kEngineGdnScale,
                    kEngineNormEps,
                    /*use_qk_l2norm=*/true,
                    /*pdl_wait=*/true,
                    eff_mode);
                prof_end(StageProfileId::GdnRecurrent, t_gdn_rec, primary_stream_);
            } else if (verify_snap && !is_mixed) {
                const int verify_steps = M / B;
                GdnDecodeFusedScratch fs{};
                fs.core_fp32 = gdn_fused_core_fp32_;
                fs.partial_sq = gdn_fused_partial_sq_;
                fs.done_count = gdn_fused_done_count_;
                if (verify_steps >= 1 && (M % B) == 0 &&
                    env_gdn_fused_verify != 0 && verify_steps <= kEngineGdnMaxVerifySteps) {
                    // Single-kernel SM120 Cluster-DSMEM fused multi-step verify:
                    // Eliminates 30x conv1d_verify + 30x copy_gdn_ba_strided launches/step
                    // and 100% of global scratch/atomics (0-ULP bit-exact).
                    const size_t t_gdn_rec = prof_begin(primary_stream_);
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
                    const std::int32_t* ssm_map_ptr = gdn_ssm_slot_map_dev_;
                    const int verify_mode = use_stride2_gdn ? dflash_gdn_verify_mode_ : 0;
                    const int ssm_snap_stride =
                        (use_stride2_gdn && dflash_gdn_verify_mode_ >= 2)
                            ? static_cast<int>(dflash_gdn_ssm_snapshot_stride_for_mode(
                                  static_cast<size_t>(std::max(1, snap_stride)),
                                  dflash_gdn_verify_mode_))
                            : snap_stride;
#else
                    const std::int32_t* ssm_map_ptr = nullptr;
                    const int verify_mode = use_stride2_gdn ? 1 : 0;
                    const int ssm_snap_stride = snap_stride;
#endif
                    launch_gdn_verify_fused_conv_ssm_norm_mapped_mode(
                        gdn_qkvz,
                        layer_gdn_ba_in,
                        lw.gdn.conv1d,
                        lw.gdn.a_log,
                        lw.gdn.dt_bias,
                        lw.gdn.norm,
                        conv_desc,
                        ssm_desc,
                        in.state_indices,
                        in.state_indices,
                        ssm_map_ptr,
                        use_stride2_gdn ? layer_gdn_conv_qkv : nullptr,
                        copy_gdn_ba_for_rollback ? copy_gdn_ba_dst : nullptr,
                        gdn_core_gated,
                        verify_steps,
                        B,
                        primary_stream_,
                        verify_snapshot_base_slot,
                        snap_stride,
                        verify_snapshot_base_slot,
                        ssm_snap_stride,
                        gdn_qkvz_stride,
                        static_cast<int64_t>(kGdnQkvRows),
                        gdn_ba_stride,
                        kEngineGdnScale,
                        kEngineNormEps,
                        true,
                        /*pdl_wait=*/gdn_in_proj_triggers_pdl,
                        verify_mode);
                    copy_gdn_ba_for_rollback = false;
                    prof_end(StageProfileId::GdnRecurrent, t_gdn_rec, primary_stream_);
                } else if (verify_steps >= 1 && (M % B) == 0 && B <= gdn_scratch_max_b) {
                    const size_t t_gdn_conv = prof_begin(primary_stream_);
                    const dim3 conv_snap_grid(12u, static_cast<unsigned>(B));
                    for (int t0 = 0; t0 < verify_steps; t0 += kEngineGdnMaxVerifySteps) {
                        const int chunk_steps = std::min(kEngineGdnMaxVerifySteps, verify_steps - t0);
                        const size_t tok_off = static_cast<size_t>(t0) * static_cast<size_t>(B);
                        launch_gdn_conv1d_verify_multistep_pdl(
                            gdn_qkvz + tok_off * static_cast<size_t>(gdn_qkvz_stride),
                            lw.gdn.conv1d,
                            conv_desc,
                            in.state_indices,
                            layer_gdn_conv_qkv + tok_off * kGdnQkvRows,
                            chunk_steps,
                            B,
                            primary_stream_,
                            verify_snapshot_base_slot + t0,
                            snap_stride,
                            gdn_qkvz_stride,
                            static_cast<int64_t>(kGdnQkvRows),
                            /*pdl_wait=*/(gdn_in_proj_triggers_pdl && t0 == 0),
                            copy_gdn_ba_for_rollback ? (copy_gdn_ba_dst + tok_off * kGdnBaRows) : nullptr);
                        if (t0 + chunk_steps < verify_steps) {
                            snapshot_gdn_conv_state_kernel<<<conv_snap_grid, 256, 0, primary_stream_>>>(
                                gdn_conv_states_[gslot], in.state_indices,
                                verify_snapshot_base_slot, snap_stride, t0 + chunk_steps - 1);
                            Q4_CHECK(cudaGetLastError());
                        }
                    }
                    copy_gdn_ba_for_rollback = false; // already packed inline by gdn_conv1d_verify_multistep_pdl
                    prof_end(StageProfileId::GdnConv, t_gdn_conv, primary_stream_);
                    const size_t t_gdn_rec = prof_begin(primary_stream_);
                    const unsigned ssm_blocks = (B == 1) ? static_cast<unsigned>(q4_get_device_sm_count()) : 48u;
                    for (int t0 = 0; t0 < verify_steps; t0 += kEngineGdnMaxVerifySteps) {
                        const int chunk_steps = std::min(kEngineGdnMaxVerifySteps, verify_steps - t0);
                        const size_t tok_off = static_cast<size_t>(t0) * static_cast<size_t>(B);
                        const bool gdn_pdl_wait =
                            (t0 == 0 && verify_steps <= kEngineGdnMaxVerifySteps);
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
                        if (use_stride2_gdn && dflash_gdn_verify_mode_ >= 2) {
                            const int ssm_snap_stride = static_cast<int>(
                                dflash_gdn_ssm_snapshot_stride_for_mode(
                                    static_cast<size_t>(std::max(1, snap_stride)),
                                    dflash_gdn_verify_mode_));
                            launch_gdn_recurrent_verify_multistep_mapped_mode(
                                layer_gdn_conv_qkv + tok_off * kGdnQkvRows,
                                gdn_qkvz + tok_off * static_cast<size_t>(gdn_qkvz_stride) + kGdnQkvRows,
                                layer_gdn_ba_in + tok_off * static_cast<size_t>(gdn_ba_stride),
                                lw.gdn.a_log,
                                lw.gdn.dt_bias,
                                lw.gdn.norm,
                                ssm_desc,
                                in.state_indices,
                                gdn_ssm_slot_map_dev_,
                                fs,
                                gdn_core_gated + tok_off * kGdnOutCols,
                                chunk_steps,
                                B,
                                primary_stream_,
                                verify_snapshot_base_slot + t0,
                                ssm_snap_stride,
                                static_cast<int64_t>(kGdnQkvRows),
                                gdn_qkvz_stride,
                                gdn_ba_stride,
                                kEngineGdnScale,
                                kEngineNormEps,
                                true,
                                gdn_pdl_wait,
                                dflash_gdn_verify_mode_);
                        } else if (use_stride2_gdn) {
                            gdn_bridge_recurrent_verify_multistep_mapped_pdl_stride2(
                                layer_gdn_conv_qkv + tok_off * kGdnQkvRows,
                                gdn_qkvz + tok_off * static_cast<size_t>(gdn_qkvz_stride) + kGdnQkvRows,
                                layer_gdn_ba_in + tok_off * static_cast<size_t>(gdn_ba_stride),
                                gw,
                                ssm_desc,
                                in.state_indices,
                                gdn_ssm_slot_map_dev_,
                                fs,
                                gdn_core_gated + tok_off * kGdnOutCols,
                                chunk_steps,
                                B,
                                primary_stream_,
                                verify_snapshot_base_slot + t0,
                                snap_stride,
                                static_cast<int64_t>(kGdnQkvRows),
                                gdn_qkvz_stride,
                                gdn_ba_stride,
                                kEngineGdnScale,
                                kEngineNormEps,
                                true,
                                gdn_pdl_wait,
                                /*stride2_snapshots=*/true);
                        } else {
                            gdn_bridge_recurrent_verify_multistep_mapped_pdl(
                                layer_gdn_conv_qkv + tok_off * kGdnQkvRows,
                                gdn_qkvz + tok_off * static_cast<size_t>(gdn_qkvz_stride) + kGdnQkvRows,
                                layer_gdn_ba_in + tok_off * static_cast<size_t>(gdn_ba_stride),
                                gw,
                                ssm_desc,
                                in.state_indices,
                                gdn_ssm_slot_map_dev_,
                                fs,
                                gdn_core_gated + tok_off * kGdnOutCols,
                                chunk_steps,
                                B,
                                primary_stream_,
                                verify_snapshot_base_slot + t0,
                                snap_stride,
                                static_cast<int64_t>(kGdnQkvRows),
                                gdn_qkvz_stride,
                                gdn_ba_stride,
                                kEngineGdnScale,
                                kEngineNormEps,
                                true,
                                gdn_pdl_wait);
                        }
#else
                        if (use_stride2_gdn) {
                            gdn_bridge_recurrent_verify_multistep_pdl_stride2(
                                layer_gdn_conv_qkv + tok_off * kGdnQkvRows,
                                gdn_qkvz + tok_off * static_cast<size_t>(gdn_qkvz_stride) + kGdnQkvRows,
                                layer_gdn_ba_in + tok_off * static_cast<size_t>(gdn_ba_stride),
                                gw,
                                ssm_desc,
                                in.state_indices,
                                fs,
                                gdn_core_gated + tok_off * kGdnOutCols,
                                chunk_steps,
                                B,
                                primary_stream_,
                                verify_snapshot_base_slot + t0,
                                snap_stride,
                                static_cast<int64_t>(kGdnQkvRows),
                                gdn_qkvz_stride,
                                gdn_ba_stride,
                                kEngineGdnScale,
                                kEngineNormEps,
                                true,
                                gdn_pdl_wait,
                                /*stride2_snapshots=*/true);
                        } else {
                            gdn_bridge_recurrent_verify_multistep_pdl(
                                layer_gdn_conv_qkv + tok_off * kGdnQkvRows,
                                gdn_qkvz + tok_off * static_cast<size_t>(gdn_qkvz_stride) + kGdnQkvRows,
                                layer_gdn_ba_in + tok_off * static_cast<size_t>(gdn_ba_stride),
                                gw,
                                ssm_desc,
                                in.state_indices,
                                fs,
                                gdn_core_gated + tok_off * kGdnOutCols,
                                chunk_steps,
                                B,
                                primary_stream_,
                                verify_snapshot_base_slot + t0,
                                snap_stride,
                                static_cast<int64_t>(kGdnQkvRows),
                                gdn_qkvz_stride,
                                gdn_ba_stride,
                                kEngineGdnScale,
                                kEngineNormEps,
                                true,
                                gdn_pdl_wait);
                        }
#endif
                        if (t0 + chunk_steps < verify_steps) {
                            const dim3 ssm_snap_grid(ssm_blocks, static_cast<unsigned>(B));
                            const int32_t* snap_slot_map =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
                                gdn_ssm_slot_map_dev_;
#else
                                nullptr;
#endif
                            snapshot_gdn_ssm_state_kernel<<<ssm_snap_grid, 256, 0, primary_stream_>>>(
                                gdn_ssm_states_[gslot], in.state_indices, snap_slot_map,
                                verify_snapshot_base_slot, snap_stride, t0 + chunk_steps - 1);
                            Q4_CHECK(cudaGetLastError());
                        }
                    }
                    prof_end(StageProfileId::GdnRecurrent, t_gdn_rec, primary_stream_);
                } else {
                    const unsigned ssm_blocks = (B == 1) ? static_cast<unsigned>(q4_get_device_sm_count()) : 48u;
                    const int32_t* snap_slot_map =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
                        gdn_ssm_slot_map_dev_;
#else
                        nullptr;
#endif
                    for (int t = 0; t < verify_steps; ++t) {
                        const size_t tok_off = static_cast<size_t>(t) * static_cast<size_t>(B);
                        const size_t qkvz_off = tok_off * static_cast<size_t>(gdn_qkvz_stride);
                        const size_t ba_off = tok_off * static_cast<size_t>(gdn_ba_stride);
                        const size_t out_off = tok_off * kGdnOutCols;
                        launch_gdn_conv1d_decode(
                            gdn_qkvz + qkvz_off, lw.gdn.conv1d, conv_desc, in.state_indices,
                            gdn_conv_qkv, B, primary_stream_,
                            gdn_qkvz_stride);
                        gdn_bridge_recurrent_decode_fused_norm_pdl(
                            gdn_conv_qkv, gdn_qkvz + qkvz_off + kGdnQkvRows,
                            layer_gdn_ba_in + ba_off, gw, ssm_desc, gdn_ssm_indices, fs,
                            gdn_core_gated + out_off, B, primary_stream_,
                            gdn_qkvz_stride, gdn_ba_stride,
                            kEngineGdnScale, kEngineNormEps, true, /*pdl_wait=*/true);
                        if (t < verify_steps - 1) {
                            const dim3 snap_grid(ssm_blocks, static_cast<unsigned>(B));
                            snapshot_gdn_state_kernel<<<snap_grid, 256, 0, primary_stream_>>>(
                                gdn_ssm_states_[gslot], gdn_conv_states_[gslot],
                                in.state_indices, snap_slot_map,
                                verify_snapshot_base_slot, snap_stride, t);
                            Q4_CHECK(cudaGetLastError());
                        }
                    }
                }
            } else if (is_decode) {
                GdnDecodeFusedScratch fs{};
                fs.core_fp32 = gdn_fused_core_fp32_;
                fs.partial_sq = gdn_fused_partial_sq_;
                fs.done_count = gdn_fused_done_count_;
                const bool use_gdn_fused_decode =
                    (env_gdn_fused_decode < 0) ? (B <= 7) : (env_gdn_fused_decode != 0);
                if (use_gdn_fused_decode) {
                    const size_t t_gdn_rec = prof_begin(primary_stream_);
                    launch_gdn_decode_fused_conv_ssm_norm(
                        gdn_qkvz, layer_gdn_ba_in, lw.gdn.conv1d, lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.norm,
                        conv_desc, ssm_desc, in.state_indices, gdn_ssm_indices, fs, gdn_core_gated,
                        B, primary_stream_,
                        gdn_qkvz_stride, gdn_ba_stride,
                        kEngineGdnScale, kEngineNormEps, true,
                        /*pdl_wait=*/gdn_in_proj_triggers_pdl);
                    prof_end(StageProfileId::GdnRecurrent, t_gdn_rec, primary_stream_);
                } else {
                    const size_t t_gdn_conv = prof_begin(primary_stream_);
                    launch_gdn_conv1d_decode(
                        gdn_qkvz, lw.gdn.conv1d, conv_desc, in.state_indices,
                        gdn_conv_qkv, B, primary_stream_, gdn_qkvz_stride);
                    prof_end(StageProfileId::GdnConv, t_gdn_conv, primary_stream_);
                    const size_t t_gdn_rec = prof_begin(primary_stream_);
                    gdn_bridge_recurrent_decode_fused_norm_pdl(
                        gdn_conv_qkv, gdn_qkvz + kGdnQkvRows, layer_gdn_ba_in, gw,
                        ssm_desc, gdn_ssm_indices, fs, gdn_core_gated, B, primary_stream_,
                        gdn_qkvz_stride, gdn_ba_stride,
                        kEngineGdnScale, kEngineNormEps, true, /*pdl_wait=*/true);
                    prof_end(StageProfileId::GdnRecurrent, t_gdn_rec, primary_stream_);
                }
            } else if (is_mixed) {
                // GDN 分段处理：[0, M_d) 为解码段（单步或多步投机校验）
                // on aux_stream_ (when dual_stream) || [M_d, M_d + M_p) prefill slice on primary_stream_.
                // Decode & prefill use strictly disjoint scratch-pool slices (32B-8192B aligned) and
                // strictly disjoint resident state slots enforced by SessionPool::prepare_write.
                GdnDecodeFusedScratch fs{};
                fs.core_fp32 = gdn_fused_core_fp32_;
                fs.partial_sq = gdn_fused_partial_sq_;
                fs.done_count = gdn_fused_done_count_;

                const bool* has_init_b = reinterpret_cast<const bool*>(in.has_initial_states);
                const bool* prefill_has_init =
                    (has_init_b != nullptr) ? (has_init_b + B_d) : nullptr;
                const q4::BF16* gdn_qkvz_pf =
                    gdn_qkvz + static_cast<size_t>(M_d) * static_cast<size_t>(gdn_qkvz_stride);
                const q4::BF16* gdn_ba_pf =
                    layer_gdn_ba_in + static_cast<size_t>(M_d) * static_cast<size_t>(gdn_ba_stride);
                q4::BF16* gdn_core_gated_pf =
                    gdn_core_gated + static_cast<size_t>(M_d) * kGdnOutCols;

                const cudaStream_t gdn_dec_stream =
                    dual_stream ? aux_stream_.handle : primary_stream_.handle;
                if (dual_stream) {
                    gdn_fork_evt_.record(primary_stream_);
                    Q4_CHECK(cudaStreamWaitEvent(aux_stream_, gdn_fork_evt_.handle, 0));
                }
                if (is_mixed_mtp) {
                    const int mixed_snap_base = verify_snap ? verify_snapshot_base_slot : -1;
                    launch_gdn_conv1d_verify_multistep(
                        gdn_qkvz, lw.gdn.conv1d, conv_desc, in.state_indices,
                        gdn_conv_qkv, steps_d, B_d, gdn_dec_stream,
                        mixed_snap_base, snap_stride,
                        gdn_qkvz_stride,
                        static_cast<int64_t>(kGdnQkvRows));
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
                    gdn_bridge_recurrent_verify_multistep_mapped_pdl(
                        gdn_conv_qkv, gdn_qkvz + kGdnQkvRows, layer_gdn_ba_in, gw,
                        ssm_desc, in.state_indices, gdn_ssm_slot_map_dev_, fs,
                        gdn_core_gated, steps_d, B_d, gdn_dec_stream,
                        mixed_snap_base, snap_stride,
                        static_cast<int64_t>(kGdnQkvRows),
                        gdn_qkvz_stride,
                        gdn_ba_stride,
                        kEngineGdnScale, kEngineNormEps, true, /*pdl_wait=*/true);
#else
                    gdn_bridge_recurrent_verify_multistep_pdl(
                        gdn_conv_qkv, gdn_qkvz + kGdnQkvRows, layer_gdn_ba_in, gw,
                        ssm_desc, in.state_indices, fs,
                        gdn_core_gated, steps_d, B_d, gdn_dec_stream,
                        mixed_snap_base, snap_stride,
                        static_cast<int64_t>(kGdnQkvRows),
                        gdn_qkvz_stride,
                        gdn_ba_stride,
                        kEngineGdnScale, kEngineNormEps, true, /*pdl_wait=*/true);
#endif
                } else {
                    const bool use_gdn_fused_decode =
                        (env_gdn_fused_decode < 0) ? (B_d <= 7) : (env_gdn_fused_decode != 0);
                    if (use_gdn_fused_decode) {
                        launch_gdn_decode_fused_conv_ssm_norm(
                            gdn_qkvz, layer_gdn_ba_in, lw.gdn.conv1d, lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.norm,
                            conv_desc, ssm_desc, in.state_indices, gdn_ssm_indices, fs, gdn_core_gated,
                            B_d, gdn_dec_stream,
                            gdn_qkvz_stride, gdn_ba_stride,
                            kEngineGdnScale, kEngineNormEps, true,
                            /*pdl_wait=*/(!dual_stream && gdn_in_proj_triggers_pdl));
                    } else {
                        launch_gdn_conv1d_decode(
                            gdn_qkvz, lw.gdn.conv1d, conv_desc, in.state_indices,
                            gdn_conv_qkv, B_d, gdn_dec_stream, gdn_qkvz_stride);
                        gdn_bridge_recurrent_decode_fused_norm_pdl(
                            gdn_conv_qkv, gdn_qkvz + kGdnQkvRows, layer_gdn_ba_in, gw,
                            ssm_desc, gdn_ssm_indices, fs, gdn_core_gated, B_d, gdn_dec_stream,
                            gdn_qkvz_stride, gdn_ba_stride,
                            kEngineGdnScale, kEngineNormEps, true, /*pdl_wait=*/true);
                    }
                }
                if (dual_stream) {
                    gdn_join_evt_.record(aux_stream_);
                }

                launch_gdn_conv1d_prefill_hint(
                    gdn_qkvz_pf, gdn_ba_pf, lw.gdn.conv1d, lw.gdn.a_log, lw.gdn.dt_bias, conv_desc,
                    in.prefill_cu_seqlens_q, in.state_indices + B_d, prefill_has_init, B_p, M_p,
                    gdn_pf_ws, primary_stream_,
                    gdn_qkvz_stride, gdn_ba_stride);
                if (in.chunk_offsets != nullptr && in.total_chunks > 0 &&
                    env_gdn_pf_fused_norm != 0) {
                    launch_gdn_chunked_prefill_cp_fused_norm(
                        gdn_pf_ws.q, gdn_pf_ws.k, gdn_pf_ws.v, gdn_pf_ws.g, gdn_pf_ws.beta,
                        gdn_qkvz_pf + kGdnQkvRows, lw.gdn.norm,
                        ssm_desc.data, ssm_desc, in.prefill_cu_seqlens_q, in.chunk_offsets,
                        gdn_ssm_indices + B_d, prefill_has_init, B_p, in.total_chunks, gdn_cp_ws,
                        gdn_pf_ws.core, gdn_core_gated_pf, primary_stream_,
                        gdn_qkvz_stride, kEngineGdnScale, kEngineNormEps);
                } else {
                    if (in.chunk_offsets != nullptr && in.total_chunks > 0) {
                        launch_gdn_chunked_prefill_cp(
                            gdn_pf_ws.q, gdn_pf_ws.k, gdn_pf_ws.v, gdn_pf_ws.g, gdn_pf_ws.beta,
                            ssm_desc.data, ssm_desc, in.prefill_cu_seqlens_q, in.chunk_offsets,
                            gdn_ssm_indices + B_d, prefill_has_init, B_p, in.total_chunks, gdn_cp_ws,
                            gdn_pf_ws.core, primary_stream_, kEngineGdnScale);
                    } else {
                        launch_gdn_chunked_prefill(
                            gdn_pf_ws.q, gdn_pf_ws.k, gdn_pf_ws.v, gdn_pf_ws.g, gdn_pf_ws.beta,
                            ssm_desc.data, ssm_desc, in.prefill_cu_seqlens_q, gdn_ssm_indices + B_d,
                            prefill_has_init, B_p, gdn_pf_ws.core, primary_stream_, kEngineGdnScale);
                    }
                    launch_gdn_out_rmsnorm_gate(
                        gdn_pf_ws.core, gdn_qkvz_pf + kGdnQkvRows, lw.gdn.norm,
                        gdn_core_gated_pf, M_p, primary_stream_,
                        gdn_qkvz_stride, kEngineNormEps);
                }

                if (dual_stream) {
                    Q4_CHECK(cudaStreamWaitEvent(primary_stream_, gdn_join_evt_.handle, 0));
                }
            } else {
                const bool* has_init_b = reinterpret_cast<const bool*>(in.has_initial_states);
                const size_t t_gdn_conv = prof_begin(primary_stream_);
                launch_gdn_conv1d_prefill_hint(
                    gdn_qkvz, layer_gdn_ba_in, lw.gdn.conv1d, lw.gdn.a_log, lw.gdn.dt_bias, conv_desc,
                    in.cu_seqlens_q, in.state_indices, has_init_b, B, M,
                    gdn_pf_ws, primary_stream_,
                    gdn_qkvz_stride, gdn_ba_stride);
                prof_end(StageProfileId::GdnConv, t_gdn_conv, primary_stream_);
                const size_t t_gdn_rec = prof_begin(primary_stream_);
                if (in.chunk_offsets != nullptr && in.total_chunks > 0 &&
                    env_gdn_pf_fused_norm != 0) {
                    launch_gdn_chunked_prefill_cp_fused_norm(
                        gdn_pf_ws.q, gdn_pf_ws.k, gdn_pf_ws.v, gdn_pf_ws.g, gdn_pf_ws.beta,
                        gdn_qkvz + kGdnQkvRows, lw.gdn.norm,
                        ssm_desc.data, ssm_desc, in.cu_seqlens_q, in.chunk_offsets,
                        gdn_ssm_indices, has_init_b, B, in.total_chunks, gdn_cp_ws,
                        gdn_pf_ws.core, gdn_core_gated, primary_stream_,
                        gdn_qkvz_stride, kEngineGdnScale, kEngineNormEps);
                } else {
                    if (in.chunk_offsets != nullptr && in.total_chunks > 0) {
                        launch_gdn_chunked_prefill_cp(
                            gdn_pf_ws.q, gdn_pf_ws.k, gdn_pf_ws.v, gdn_pf_ws.g, gdn_pf_ws.beta,
                            ssm_desc.data, ssm_desc, in.cu_seqlens_q, in.chunk_offsets,
                            gdn_ssm_indices, has_init_b, B, in.total_chunks, gdn_cp_ws,
                            gdn_pf_ws.core, primary_stream_, kEngineGdnScale);
                    } else {
                        launch_gdn_chunked_prefill(
                            gdn_pf_ws.q, gdn_pf_ws.k, gdn_pf_ws.v, gdn_pf_ws.g, gdn_pf_ws.beta,
                            ssm_desc.data, ssm_desc, in.cu_seqlens_q, gdn_ssm_indices,
                            has_init_b, B, gdn_pf_ws.core, primary_stream_, kEngineGdnScale);
                    }
                    launch_gdn_out_rmsnorm_gate(
                        gdn_pf_ws.core, gdn_qkvz + kGdnQkvRows, lw.gdn.norm,
                        gdn_core_gated, M, primary_stream_,
                        gdn_qkvz_stride, kEngineNormEps);
                }
                prof_end(StageProfileId::GdnRecurrent, t_gdn_rec, primary_stream_);
            }

            const bool gdn_out_proj_pdl_wait =
                pdl_decode &&
                (is_decode || is_ragged_verify ||
                 (verify_snap && !is_mixed && (M % B) == 0 && B <= gdn_scratch_max_b));
            if (pdl_decode) {
                project_pdl(primary_blas_.handle, gdn_core_gated, lw.gdn.out_proj, attn_out,
                              M, static_cast<int>(kHidden), static_cast<int>(kGdnOutCols),
                              gemv_ws, kGemvWsBytes, primary_stream_,
                              /*pdl_wait=*/gdn_out_proj_pdl_wait, /*pdl_trigger=*/true, q4_get_device_sm_count());
            } else {
                project(primary_blas_.handle, gdn_core_gated, lw.gdn.out_proj, attn_out,
                          M, static_cast<int>(kHidden), static_cast<int>(kGdnOutCols),
                          gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
            }
            prof_end(StageProfileId::Gdn, t_gdn_all, primary_stream_);
        } else {
            const size_t t_qsa_all = prof_begin(primary_stream_);
            const size_t qslot = qsa_layer_to_slot(i);
            const bool use_fused_qsa_proj = (M == 1) || ar_order || fuse_qsa_qkvidx;
            q4::BF16* qsa_qkv = qsa_qkv_buf;
            q4::BF16* qsa_idx = use_fused_qsa_proj
                ? (qsa_qkv_buf + kQsaQkvRows)
                : (qsa_qkv_buf + static_cast<size_t>(M) * kQsaQkvRows);
            const int qsa_qkv_stride = use_fused_qsa_proj
                ? static_cast<int>(kQsaQkvIdxRows)
                : static_cast<int>(kQsaQkvRows);
            const int qsa_idx_stride = use_fused_qsa_proj
                ? static_cast<int>(kQsaQkvIdxRows)
                : static_cast<int>(kQsaIdxRows);
            if (use_fused_qsa_proj) {
                // Single fused [9856, 2048] projection with zero split copy and zero dual-stream events
                // across ALL M >= 1 (consumed directly via qkv_stride/idx_stride = 9856 in qsa_prepare).
                if (pdl_decode) {
                    project_pdl(primary_blas_.handle, block_in, lw.qsa.qkv_idx_proj, qsa_qkv_buf,
                                  M, static_cast<int>(kQsaQkvIdxRows), static_cast<int>(kHidden),
                                  gemv_ws, kGemvWsBytes, primary_stream_,
                                  /*pdl_wait=*/true, /*pdl_trigger=*/true, q4_get_device_sm_count());
                } else {
                    project(primary_blas_.handle, block_in, lw.qsa.qkv_idx_proj, qsa_qkv_buf,
                              M, static_cast<int>(kQsaQkvIdxRows), static_cast<int>(kHidden),
                              gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
                }
            } else if (dual_stream) {
                // Separate contiguous [M, 9216] and [M, 640] from packed weight matrix (zero copy).
                const q4::BF16* w_idx = lw.qsa.qkv_idx_proj + kQsaQkvRows * kHidden;
                qsa_fork_evt_.record(primary_stream_);
                Q4_CHECK(cudaStreamWaitEvent(aux_stream_, qsa_fork_evt_.handle, 0));
                project(aux_blas_.handle, block_in, w_idx, qsa_idx,
                          M, static_cast<int>(kQsaIdxRows), static_cast<int>(kHidden),
                          aux_gemv_ws, kAuxGemvWsBytes, aux_stream_, q4_get_device_sm_count());
                qsa_join_evt_.record(aux_stream_);
                if (pdl_decode) {
                    project_pdl(primary_blas_.handle, block_in, lw.qsa.qkv_idx_proj, qsa_qkv,
                                  M, static_cast<int>(kQsaQkvRows), static_cast<int>(kHidden),
                                  gemv_ws, kGemvWsBytes, primary_stream_,
                                  /*pdl_wait=*/true, /*pdl_trigger=*/false, q4_get_device_sm_count());
                } else {
                    project(primary_blas_.handle, block_in, lw.qsa.qkv_idx_proj, qsa_qkv,
                              M, static_cast<int>(kQsaQkvRows), static_cast<int>(kHidden),
                              gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
                }
                Q4_CHECK(cudaStreamWaitEvent(primary_stream_, qsa_join_evt_.handle, 0));
            } else if (pdl_decode) {
                const q4::BF16* w_idx = lw.qsa.qkv_idx_proj + kQsaQkvRows * kHidden;
                project_pdl(primary_blas_.handle, block_in, lw.qsa.qkv_idx_proj, qsa_qkv,
                              M, static_cast<int>(kQsaQkvRows), static_cast<int>(kHidden),
                              gemv_ws, kGemvWsBytes, primary_stream_,
                              /*pdl_wait=*/true, /*pdl_trigger=*/true, q4_get_device_sm_count());
                project_pdl(primary_blas_.handle, block_in, w_idx, qsa_idx,
                              M, static_cast<int>(kQsaIdxRows), static_cast<int>(kHidden),
                              gemv_ws, kGemvWsBytes, primary_stream_,
                              /*pdl_wait=*/true, /*pdl_trigger=*/false, q4_get_device_sm_count());
            } else {
                const q4::BF16* w_idx = lw.qsa.qkv_idx_proj + kQsaQkvRows * kHidden;
                project(primary_blas_.handle, block_in, lw.qsa.qkv_idx_proj, qsa_qkv,
                          M, static_cast<int>(kQsaQkvRows), static_cast<int>(kHidden),
                          gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
                project(primary_blas_.handle, block_in, w_idx, qsa_idx,
                          M, static_cast<int>(kQsaIdxRows), static_cast<int>(kHidden),
                          gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
            }

            const size_t t_qsa_prep = prof_begin(primary_stream_);
            if (verify_snap && !is_mixed) {
                // Single-launch fused QSA multi-step verify prepare (uniform step-major or ragged seq-major).
                const int verify_steps = is_ragged_verify ? 0 : (M / B);
                QsaPrepareVerifyMultistepParams vp{};
                vp.qkv = qsa_qkv;
                vp.index_qk = qsa_idx;
                vp.positions = in.positions;
                vp.final_seq_lens = in.seq_lens;
                vp.block_table = in.block_table;
                vp.state_indices = in.state_indices;
                vp.has_initial_states = in.has_initial_states;
                vp.rope_table = rope_table_;
                vp.q_norm_w = lw.qsa.q_norm;
                vp.k_norm_w = lw.qsa.k_norm;
                vp.iq_norm_w = lw.qsa.indexer_q_norm;
                vp.ik_norm_w = lw.qsa.indexer_k_norm;
                vp.q_out = qsa_q_out;
                vp.gate_out = qsa_gate_out;
                vp.iq_out = qsa_iq_out;
                vp.main_kv_cache = kv_main_caches_[qslot];
                vp.index_k_cache = kv_index_caches_[qslot];
                vp.raw_tail_k_pool = qsa_raw_tail_k_[qslot];
                vp.raw_tail_pos_pool = in.is_2d_mrope ? qsa_raw_tail_pos_[qslot] : nullptr;
                vp.num_seqs = B;
                vp.verify_steps = verify_steps;
                vp.snap_base_slot = verify_snapshot_base_slot;
                vp.snap_stride = snap_stride;
                vp.positions_stride = M;
                vp.num_pages = static_cast<int>(cfg_.max_kv_pages);
                vp.max_pages = in.max_pages;
                vp.max_context = static_cast<int>(kMaxLength);
                vp.eps = kEngineNormEps;
                vp.is_2d_mrope = in.is_2d_mrope;
                vp.qkv_stride = qsa_qkv_stride;
                vp.idx_stride = qsa_idx_stride;
                vp.cu_seqlens_q = is_ragged_verify ? in.cu_seqlens_q : nullptr;
                vp.seq_ids = is_ragged_verify ? in.seq_ids : nullptr;
                vp.total_tokens = is_ragged_verify ? M : 0;
                launch_qsa_prepare_verify_multistep(vp, primary_stream_);
            } else if (is_mixed_mtp) {
                // Gather raw tail ring from resident state slots into dense [num_seqs] buffer
                // for mixed-MTP snapshot_dense_raw_tail_to_slot_kernel.
                gather_qsa_raw_tail_kernel<<<B, 64, 0, primary_stream_>>>(
                    qsa_raw_tail_k_[qslot], qsa_raw_tail_pos_[qslot],
                    in.state_indices, in.has_initial_states,
                    qsa_dense_raw_k, qsa_dense_raw_pos, B, in.is_2d_mrope);
                Q4_CHECK(cudaGetLastError());

                // 混合批投机验证：解码段按步在 [0, M_d) 预处理，预填充段在 [M_d, M)。
                for (int t = 0; t < steps_d; ++t) {
                    const size_t tok_off = static_cast<size_t>(t) * static_cast<size_t>(B_d);
                    QsaPrepareParams pp{};
                    pp.qkv = qsa_qkv + tok_off * static_cast<size_t>(qsa_qkv_stride);
                    pp.index_qk = qsa_idx + tok_off * static_cast<size_t>(qsa_idx_stride);
                    pp.positions = in.positions + tok_off;
                    pp.seq_ids = mixed_mtp_step_sids;
                    pp.cu_seqlens_q = mixed_mtp_step_cu;
                    pp.seq_lens = mixed_mtp_seq_lens + tok_off;
                    pp.block_table = in.block_table;
                    pp.rope_table = rope_table_;
                    pp.q_norm_w = lw.qsa.q_norm;
                    pp.k_norm_w = lw.qsa.k_norm;
                    pp.iq_norm_w = lw.qsa.indexer_q_norm;
                    pp.ik_norm_w = lw.qsa.indexer_k_norm;
                    pp.q_out = qsa_q_out + tok_off * kQsaOCols;
                    pp.gate_out = qsa_gate_out + tok_off * kQsaOCols;
                    pp.iq_out = qsa_iq_out + tok_off * 512u;
                    pp.main_kv_cache = kv_main_caches_[qslot];
                    pp.index_k_cache = kv_index_caches_[qslot];
                    pp.raw_tail_k = qsa_dense_raw_k;
                    pp.raw_tail_pos = nullptr;
                    pp.num_tokens = B_d;
                    pp.num_seqs = B_d;
                    pp.num_pages = static_cast<int>(cfg_.max_kv_pages);
                    pp.max_pages = in.max_pages;
                    pp.max_context = static_cast<int>(kMaxLength);
                    pp.max_groups_per_seq = 1;
                    pp.eps = kEngineNormEps;
                    pp.is_2d_mrope = false;
                    pp.qkv_stride = qsa_qkv_stride;
                    pp.idx_stride = qsa_idx_stride;
                    qsa_prepare(pp, primary_stream_);

                    if (verify_snap && t < steps_d - 1) {
                        snapshot_dense_raw_tail_to_slot_kernel<<<B_d, 64, 0, primary_stream_>>>(
                            qsa_dense_raw_k, qsa_dense_raw_pos,
                            qsa_raw_tail_k_[qslot], qsa_raw_tail_pos_[qslot],
                            verify_snapshot_base_slot, snap_stride, t, false);
                        Q4_CHECK(cudaGetLastError());
                    }
                }
                const int32_t* prefill_bt =
                    in.block_table + static_cast<size_t>(B_d) * static_cast<size_t>(in.max_pages);
                QsaPrepareParams pp_pf{};
                pp_pf.qkv = qsa_qkv + static_cast<size_t>(M_d) * static_cast<size_t>(qsa_qkv_stride);
                pp_pf.index_qk = qsa_idx + static_cast<size_t>(M_d) * static_cast<size_t>(qsa_idx_stride);
                pp_pf.positions = in.positions + M_d;
                pp_pf.seq_ids = in.prefill_seq_ids;
                pp_pf.cu_seqlens_q = in.prefill_cu_seqlens_q;
                pp_pf.seq_lens = in.seq_lens + B_d;
                pp_pf.block_table = prefill_bt;
                pp_pf.rope_table = rope_table_;
                pp_pf.q_norm_w = lw.qsa.q_norm;
                pp_pf.k_norm_w = lw.qsa.k_norm;
                pp_pf.iq_norm_w = lw.qsa.indexer_q_norm;
                pp_pf.ik_norm_w = lw.qsa.indexer_k_norm;
                pp_pf.q_out = qsa_q_out + static_cast<size_t>(M_d) * kQsaOCols;
                pp_pf.gate_out = qsa_gate_out + static_cast<size_t>(M_d) * kQsaOCols;
                pp_pf.iq_out = qsa_iq_out + static_cast<size_t>(M_d) * 512u;
                pp_pf.main_kv_cache = kv_main_caches_[qslot];
                pp_pf.index_k_cache = kv_index_caches_[qslot];
                pp_pf.raw_tail_k = qsa_dense_raw_k +
                                   static_cast<size_t>(B_d) * kEngineRawTailRingSlots * 128u;
                pp_pf.raw_tail_pos = nullptr;
                pp_pf.num_tokens = M_p;
                pp_pf.num_seqs = B_p;
                pp_pf.num_pages = static_cast<int>(cfg_.max_kv_pages);
                pp_pf.max_pages = in.max_pages;
                pp_pf.max_context = static_cast<int>(kMaxLength);
                pp_pf.max_groups_per_seq = std::max(1, (in.max_prefill_seq_len + 3) / 4);
                pp_pf.eps = kEngineNormEps;
                pp_pf.is_2d_mrope = false;
                pp_pf.qkv_stride = qsa_qkv_stride;
                pp_pf.idx_stride = qsa_idx_stride;
                qsa_prepare(pp_pf, primary_stream_);

                // Scatter updated raw tail ring back into resident state slots.
                scatter_qsa_raw_tail_kernel<<<B, 64, 0, primary_stream_>>>(
                    qsa_dense_raw_k, qsa_dense_raw_pos, in.state_indices,
                    qsa_raw_tail_k_[qslot], qsa_raw_tail_pos_[qslot], B, in.is_2d_mrope);
                Q4_CHECK(cudaGetLastError());
            } else {
                // Direct resident-slot raw_tail_k/raw_tail_pos access via state_indices/has_initial_states:
                // eliminates 20 gather/scatter_qsa_raw_tail launches/step across all 10 QSA layers.
                QsaPrepareParams pp{};
                pp.qkv = qsa_qkv;
                pp.index_qk = qsa_idx;
                pp.positions = in.positions;
                pp.seq_ids = in.seq_ids;
                pp.cu_seqlens_q = in.cu_seqlens_q;
                pp.seq_lens = in.seq_lens;
                pp.block_table = in.block_table;
                pp.rope_table = rope_table_;
                pp.q_norm_w = lw.qsa.q_norm;
                pp.k_norm_w = lw.qsa.k_norm;
                pp.iq_norm_w = lw.qsa.indexer_q_norm;
                pp.ik_norm_w = lw.qsa.indexer_k_norm;
                pp.q_out = qsa_q_out;
                pp.gate_out = qsa_gate_out;
                pp.iq_out = qsa_iq_out;
                pp.main_kv_cache = kv_main_caches_[qslot];
                pp.index_k_cache = kv_index_caches_[qslot];
                pp.raw_tail_k = qsa_raw_tail_k_[qslot];
                pp.raw_tail_pos = in.is_2d_mrope ? qsa_raw_tail_pos_[qslot] : nullptr;
                pp.num_tokens = M;
                pp.num_seqs = B;
                pp.num_pages = static_cast<int>(cfg_.max_kv_pages);
                pp.max_pages = in.max_pages;
                pp.max_context = static_cast<int>(kMaxLength);
                pp.max_groups_per_seq = is_decode
                    ? 1
                    : (is_mixed
                           ? std::max(1, (in.max_prefill_seq_len + 3) / 4)
                           : (env_qsa_tight_max_groups != 0
                                  ? qsa_compute_prefill_max_groups_per_seq(
                                        M, B, in.max_prefill_seq_len, in.host_cu_seqlens_q)
                                  : std::max(1, (M + 3) / 4)));
                pp.eps = kEngineNormEps;
                pp.is_2d_mrope = in.is_2d_mrope;
                pp.qkv_stride = qsa_qkv_stride;
                pp.idx_stride = qsa_idx_stride;
                pp.state_indices = in.state_indices;
                pp.has_initial_states = in.has_initial_states;
                qsa_prepare(pp, primary_stream_);
            }
            prof_end(StageProfileId::QsaPrepare, t_qsa_prep, primary_stream_);

            // The last persistent writes are main KV, index KV and the tail ring.
            // The worker still commits the draft KV and synchronizes the stream.
            static_assert(kLayers == 40u && is_qsa_layer(kLayers - 1u) &&
                          is_gdn_layer(36u) && kEngineDFlash2TargetAuxDim == 5u * kHidden);
            if (i + 1u == kLayers && !is_decode && !in_graph_capture && !verify_snap &&
                !dflash_precommit_active_ && !dflash_precommit_in_flight_ &&
                !dflash_rollback_in_flight_ && !dflash_verify_is_ragged_ &&
                prefill_outputs_ready(in, out, out.out_dflash_aux && dflash_runtime_ready()
                    ? dflash_prefill_aux_buf_ : nullptr)) {
                prof_end(StageProfileId::Qsa, t_qsa_all, primary_stream_);
                return;
            }

            if (is_mixed) {
                const size_t t_qsa_idx = prof_begin(primary_stream_);
                // Split QSA Indexer & Top-512 (reuses qsa_index_logits sequentially on primary_stream_).
                const int clamped_vis_dec = static_cast<int>(std::min<size_t>(
                    static_cast<size_t>(std::max(1, max_vis_decode)), kMaxLength / 4u));
                const bool dec_identity_select = (clamped_vis_dec <= 512);
                if (!dec_identity_select) {
                    const int q_chunk_dec = static_cast<int>(idx_plan_decode.query_chunk_size);
                    for (int q_off = 0; q_off < M_d; q_off += q_chunk_dec) {
                        const int this_chunk = std::min(q_chunk_dec, M_d - q_off);
                        QsaIndexParams ip{};
                        ip.iq = qsa_iq_out + static_cast<size_t>(q_off) * 512u;
                        ip.index_k_cache = kv_index_caches_[qslot];
                        ip.block_table = in.block_table;
                        ip.seq_ids = in.seq_ids + q_off;
                        ip.visible_blocks = in.visible_blocks + q_off;
                        ip.logits_workspace = qsa_index_logits;
                        ip.selected_blocks = qsa_selected_blocks + static_cast<size_t>(q_off) * 512u;
                        ip.num_queries = this_chunk;
                        ip.num_seqs = B_d;
                        ip.num_pages = static_cast<int>(cfg_.max_kv_pages);
                        ip.max_pages = in.max_pages;
                        ip.max_visible_blocks = clamped_vis_dec;
                        ip.logits_stride = static_cast<int>(idx_plan_decode.logits_stride_elems);
                        qsa_index_select(ip, primary_stream_);
                    }
                }

                const int clamped_vis_pf = static_cast<int>(std::min<size_t>(
                    static_cast<size_t>(std::max(1, max_vis_prefill)), kMaxLength / 4u));
                const bool pf_identity_select = (clamped_vis_pf <= 512);
                const int32_t* prefill_block_table =
                    in.block_table + static_cast<size_t>(B_d) * static_cast<size_t>(in.max_pages);
                if (!pf_identity_select) {
                    const int q_chunk_pf = static_cast<int>(idx_plan_prefill.query_chunk_size);
                    for (int q_off = 0; q_off < M_p; q_off += q_chunk_pf) {
                        const int this_chunk = std::min(q_chunk_pf, M_p - q_off);
                        const size_t tok_off = static_cast<size_t>(M_d + q_off);
                        QsaIndexParams ip{};
                        ip.iq = qsa_iq_out + tok_off * 512u;
                        ip.index_k_cache = kv_index_caches_[qslot];
                        ip.block_table = prefill_block_table;
                        ip.seq_ids = in.prefill_seq_ids + q_off;
                        ip.visible_blocks = in.visible_blocks + tok_off;
                        ip.logits_workspace = qsa_index_logits;
                        ip.selected_blocks = qsa_selected_blocks + tok_off * 512u;
                        ip.num_queries = this_chunk;
                        ip.num_seqs = B_p;
                        ip.num_pages = static_cast<int>(cfg_.max_kv_pages);
                        ip.max_pages = in.max_pages;
                        ip.max_visible_blocks = clamped_vis_pf;
                        ip.logits_stride = static_cast<int>(idx_plan_prefill.logits_stride_elems);
                        qsa_index_select(ip, primary_stream_);
                    }
                }
                prof_end(StageProfileId::QsaIndex, t_qsa_idx, primary_stream_);

                // Split QSA Sparse Attention: decode Split-K [0, M_d) on aux_stream_ (when dual_stream)
                // || prefill [M_d, M_d + M_p) on primary_stream_. Outputs & partial scratch are disjoint.
                const size_t t_qsa_attn = prof_begin(primary_stream_);
                QsaAttnParams ap_dec{};
                ap_dec.q = qsa_q_out;
                ap_dec.gate = qsa_gate_out;
                ap_dec.main_kv_cache = kv_main_caches_[qslot];
                ap_dec.selected_blocks = dec_identity_select ? nullptr : qsa_selected_blocks;
                ap_dec.block_table = in.block_table;
                ap_dec.seq_ids = in.seq_ids;
                ap_dec.positions = in.positions_i32;
                ap_dec.out = qsa_attn_out;
                ap_dec.partial_acc = qsa_partial_acc;
                ap_dec.partial_m = qsa_partial_m;
                ap_dec.partial_l = qsa_partial_l;
                ap_dec.num_queries = M_d;
                ap_dec.num_seqs = B_d;
                ap_dec.num_pages = static_cast<int>(cfg_.max_kv_pages);
                ap_dec.max_pages = in.max_pages;
                ap_dec.split_k = qsa_split_k;
                ap_dec.sm_scale = kEngineQsaScale;

                QsaAttnParams ap_pf{};
                ap_pf.q = qsa_q_out + static_cast<size_t>(M_d) * kQsaOCols;
                ap_pf.gate = qsa_gate_out + static_cast<size_t>(M_d) * kQsaOCols;
                ap_pf.main_kv_cache = kv_main_caches_[qslot];
                ap_pf.selected_blocks =
                    pf_identity_select ? nullptr : (qsa_selected_blocks + static_cast<size_t>(M_d) * 512u);
                ap_pf.block_table = prefill_block_table;
                ap_pf.seq_ids = in.prefill_seq_ids;
                ap_pf.positions = in.positions_i32 + M_d;
                ap_pf.out = qsa_attn_out + static_cast<size_t>(M_d) * kQsaOCols;
                ap_pf.partial_acc = nullptr;
                ap_pf.partial_m = nullptr;
                ap_pf.partial_l = nullptr;
                ap_pf.num_queries = M_p;
                ap_pf.num_seqs = B_p;
                ap_pf.num_pages = static_cast<int>(cfg_.max_kv_pages);
                ap_pf.max_pages = in.max_pages;
                ap_pf.split_k = 1;
                ap_pf.sm_scale = kEngineQsaScale;

                if (dual_stream) {
                    qsa_fork_evt_.record(primary_stream_);
                    Q4_CHECK(cudaStreamWaitEvent(aux_stream_, qsa_fork_evt_.handle, 0));
                    qsa_sparse_attn_decode(ap_dec, aux_stream_);
                    qsa_join_evt_.record(aux_stream_);
                    qsa_sparse_attn_prefill(ap_pf, primary_stream_);
                    Q4_CHECK(cudaStreamWaitEvent(primary_stream_, qsa_join_evt_.handle, 0));
                } else {
                    qsa_sparse_attn_decode(ap_dec, primary_stream_);
                    qsa_sparse_attn_prefill(ap_pf, primary_stream_);
                }
                prof_end(StageProfileId::QsaAttn, t_qsa_attn, primary_stream_);
            } else {
                const size_t t_qsa_idx = prof_begin(primary_stream_);
                const int q_chunk_cap = static_cast<int>(idx_plan.query_chunk_size);
                const int clamped_max_vis = static_cast<int>(
                    std::min<size_t>(std::max<size_t>(static_cast<size_t>(std::max(1, in.max_visible_blocks)), 1u),
                                     kMaxLength / 4u));
                const bool identity_select = (clamped_max_vis <= 512);
                if (!identity_select) {
                    for (int q_off = 0; q_off < M; q_off += q_chunk_cap) {
                        const int this_chunk = std::min(q_chunk_cap, M - q_off);
                        QsaIndexParams ip{};
                        ip.iq = qsa_iq_out + static_cast<size_t>(q_off) * 512u;
                        ip.index_k_cache = kv_index_caches_[qslot];
                        ip.block_table = in.block_table;
                        ip.seq_ids = in.seq_ids + q_off;
                        ip.visible_blocks = in.visible_blocks + q_off;
                        ip.logits_workspace = qsa_index_logits;
                        ip.selected_blocks = qsa_selected_blocks + static_cast<size_t>(q_off) * 512u;
                        ip.num_queries = this_chunk;
                        ip.num_seqs = B;
                        ip.num_pages = static_cast<int>(cfg_.max_kv_pages);
                        ip.max_pages = in.max_pages;
                        ip.max_visible_blocks = clamped_max_vis;
                        ip.logits_stride = static_cast<int>(idx_plan.logits_stride_elems);
                        qsa_index_score(ip, primary_stream_);
                        qsa_topk512(ip, primary_stream_);
                    }
                }
                prof_end(StageProfileId::QsaIndex, t_qsa_idx, primary_stream_);

                const size_t t_qsa_attn = prof_begin(primary_stream_);
                QsaAttnParams ap{};
                ap.q = qsa_q_out;
                ap.gate = qsa_gate_out;
                ap.main_kv_cache = kv_main_caches_[qslot];
                ap.selected_blocks = identity_select ? nullptr : qsa_selected_blocks;
                ap.block_table = in.block_table;
                ap.seq_ids = in.seq_ids;
                ap.positions = in.positions_i32;
                ap.out = qsa_attn_out;
                ap.partial_acc = qsa_partial_acc;
                ap.partial_m = qsa_partial_m;
                ap.partial_l = qsa_partial_l;
                ap.num_queries = M;
                ap.num_seqs = B;
                ap.num_pages = static_cast<int>(cfg_.max_kv_pages);
                ap.max_pages = in.max_pages;
                ap.split_k = qsa_split_k;
                ap.sm_scale = kEngineQsaScale;
                if (is_decode) {
                    qsa_sparse_attn_decode(ap, primary_stream_, split_rows);
                } else {
                    qsa_sparse_attn_prefill(ap, primary_stream_);
                }
                prof_end(StageProfileId::QsaAttn, t_qsa_attn, primary_stream_);
            }

            const size_t t_qsa_o = prof_begin(primary_stream_);
            if (pdl_decode) {
                const bool wait_reduce = !is_mixed && !verify_snap &&
                    M == 1 && qsa_split_k >= 20;
                project_pdl(primary_blas_.handle, qsa_attn_out, lw.qsa.o_proj, attn_out,
                              M, static_cast<int>(kHidden), static_cast<int>(kQsaOCols),
                              gemv_ws, kGemvWsBytes, primary_stream_,
                              /*pdl_wait=*/wait_reduce, /*pdl_trigger=*/true, q4_get_device_sm_count());
            } else {
                project(primary_blas_.handle, qsa_attn_out, lw.qsa.o_proj, attn_out,
                          M, static_cast<int>(kHidden), static_cast<int>(kQsaOCols),
                          gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
            }
            prof_end(StageProfileId::QsaOProj, t_qsa_o, primary_stream_);
            prof_end(StageProfileId::Qsa, t_qsa_all, primary_stream_);
        }

        // 2c. MLP 前的多路残差混合（解码时接续前序提前启动信号，并在 M<=64 且无中间拷贝时通过提前启动信号预取 MoE 路由权重）。
        const bool mlp_hc_pdl_to_moe =
            (env_moe_hc_pdl != 0) && pdl_decode && (M <= env_hc_up_max_m) && (M <= 64) &&
            !copy_gdn_ba_for_rollback;
        run_hc_mix(lw.mlp_hc, attn_out, nullptr, nullptr, attn_inj,
                   static_cast<int>(kHcPackedRows), block_in,
                   /*prev_triggered_pdl=*/true,
                   /*trigger_next_pdl=*/mlp_hc_pdl_to_moe);
        const q4::BF16* mlp_inj = hc_packed + kHcRank;

        if (copy_gdn_ba_for_rollback) {
            // Copy [M, 64] GDN b/a slice from L2-hot fused gdn_qkvz [M, 12352] into packed
            // dflash_gdn_ba_all_ layer buffer (1 CTA for M<=32, zero early-start chaining disruption).
            const int copy_blocks = (M + 31) / 32;
            copy_gdn_ba_strided_kernel<<<copy_blocks, 256, 0, primary_stream_>>>(
                gdn_qkvz + kGdnQkvzRows, copy_gdn_ba_dst, M, static_cast<int>(kGdnQkvzbaRows));
            Q4_CHECK(cudaGetLastError());
        }

        // 2d. 混合专家层（按字段连续存放的原生 FP8 路由专家 || 辅助流上的 BF16 共享专家）。
        MoeLayerWeights mw{};
        mw.router = lw.mlp.router;
        mw.shared_gate_up = lw.mlp.shared_expert_gate_up;
        mw.shared_down = lw.mlp.shared_expert_down;
        mw.shared_gate = lw.mlp.shared_expert_gate;
        mw.w13 = all_experts[i].w13;
        mw.w13_scale_inv = all_experts[i].w13_scale_inv;
        mw.w2 = all_experts[i].w2;
        mw.w2_scale_inv = all_experts[i].w2_scale_inv;

        MoeOutput mo{};
        mo.routed = moe_routed;
        mo.shared = moe_shared;
        mo.shared_gate = moe_shared_gate;
        const size_t t_moe = prof_begin(primary_stream_);
        moe_forward_pdl(primary_blas_.handle, block_in, M, mw, moe_ws, mo, primary_stream_,
                        /*record_margins=*/false,
                        dual_stream ? aux_stream_.handle : nullptr,
                        dual_stream ? aux_blas_.handle : nullptr,
                        dual_stream ? moe_fork_evt_.handle : nullptr,
                        dual_stream ? moe_join_evt_.handle : nullptr,
                        /*pdl_wait_router=*/mlp_hc_pdl_to_moe, ar_order, batch_ar_order);
        prof_end(StageProfileId::Moe, t_moe, primary_stream_);

        has_pending = true;
        pending_routed = moe_routed;
        pending_shared = moe_shared;
        pending_shared_gate = moe_shared_gate;
        pending_inj = mlp_inj;
        pending_inj_stride = static_cast<int>(kHcPackedRows);
    }

    // 3. Final HC (combine + norm -> down -> silu -> up -> gate_mix).
    // 前序为第 39 层混合专家（不发提前启动信号 / 需要流汇合），因此 combine_norm_down 上 pdl_wait=false。
    // Never set pdl_wait=true on silu_up_gate_mix when out_multi_hidden != nullptr (cudaMemcpyAsync sits in between).
    const FinalHcWeights& fhc = weights_.final_hc();
    const size_t t_fhc = prof_begin(primary_stream_);
    const bool final_hc_chain_silu = hc_pdl_pair && (out.out_multi_hidden == nullptr);
    const bool fhc_down_pdl = (is_decode || is_mixed) && (M <= 32) && final_hc_chain_silu;
    const bool fhc_silu_pdl_wait =
        (M <= kHcCombineNormDownFusedMaxM) ? final_hc_chain_silu : fhc_down_pdl;
    if (M <= kHcCombineNormDownFusedMaxM) {
        launch_hc_combine_norm_down_fused_pdl(
            hidden, pending_routed, pending_shared, pending_shared_gate, pending_inj,
            fhc.norm, fhc.down,
            next_hidden, hc_norm, hc_low_act,
            M, static_cast<int>(kHcRank),
            static_cast<int>(kHcDim), static_cast<int>(kHidden),
            static_cast<int>(kHidden), pending_inj_stride,
            static_cast<int>(kHcDim), static_cast<int>(kHcDim),
            static_cast<int>(kHcRank),
            static_cast<int>(kHidden), static_cast<int>(kHcStreams),
            /*weight_shared=*/false, kEngineNormEps, primary_stream_,
            /*pdl_wait=*/false, /*pdl_trigger=*/final_hc_chain_silu);
    } else {
        launch_hc_combine_norm_pdl(
            hidden, pending_routed, pending_shared, pending_shared_gate, pending_inj, fhc.norm,
            next_hidden, hc_norm,
            M, static_cast<int>(kHcDim), static_cast<int>(kHidden),
            static_cast<int>(kHidden), pending_inj_stride,
            static_cast<int>(kHcDim), static_cast<int>(kHcDim),
            static_cast<int>(kHidden), static_cast<int>(kHcStreams),
            /*weight_shared=*/false, kEngineNormEps, primary_stream_,
            /*pdl_wait=*/false, /*pdl_trigger=*/fhc_down_pdl);
    }
    if (out.out_multi_hidden != nullptr) {
        Q4_CHECK(cudaMemcpyAsync(
            out.out_multi_hidden, next_hidden,
            static_cast<size_t>(M) * kHcDim * sizeof(q4::BF16),
            cudaMemcpyDeviceToDevice, primary_stream_));
    }
    if (M > kHcCombineNormDownFusedMaxM) {
        if (fhc_down_pdl) {
            project_pdl(primary_blas_.handle, hc_norm, fhc.down, hc_low_act,
                          M, static_cast<int>(kHcRank), static_cast<int>(kHcDim),
                          gemv_ws, kGemvWsBytes, primary_stream_,
                          /*pdl_wait=*/true, /*pdl_trigger=*/final_hc_chain_silu, q4_get_device_sm_count());
        } else {
            project(primary_blas_.handle, hc_norm, fhc.down, hc_low_act,
                      M, static_cast<int>(kHcRank), static_cast<int>(kHcDim),
                      gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
        }
    }
    if (M <= env_hc_up_max_m) {
        launch_hc_silu_up_gate_mix_fused_pdl(
            hc_low_act, fhc.up, hc_norm, sample_hidden, M,
            static_cast<int>(kHcRank), static_cast<int>(kHcDim),
            static_cast<int>(kHidden), static_cast<int>(kHidden),
            static_cast<int>(kHcStreams), static_cast<int>(kHcRank),
            primary_stream_,
            /*pdl_wait=*/fhc_silu_pdl_wait, /*pdl_trigger=*/false);
    } else {
        launch_hc_silu(hc_low_act, hc_low_act, M,
                       static_cast<int>(kHcRank), static_cast<int>(kHcRank),
                       static_cast<int>(kHcRank), static_cast<int>(kHcStreams),
                       primary_stream_);
        project(primary_blas_.handle, hc_low_act, fhc.up, hc_up_out,
                  M, static_cast<int>(kHcDim), static_cast<int>(kHcRank),
                  gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
        launch_hc_gate_mix(hc_norm, hc_up_out, sample_hidden, M,
                           static_cast<int>(kHcDim), static_cast<int>(kHcDim),
                           static_cast<int>(kHidden),
                           static_cast<int>(kHidden), static_cast<int>(kHcStreams),
                           primary_stream_);
    }
    prof_end(StageProfileId::Hc, t_fhc, primary_stream_);

    // 4. LM Head: fused batched greedy argmax or full projection + sampler.
    // STRICT INVARIANT: target model ALWAYS uses original BF16 weights_.lm_head().
    if (!is_decode && !out.all_token_outputs && in.num_emit_seqs == 0) {
        // Non-last prefill chunk: skip target BF16 lm_head completely (saves 1.017 GB weight read).
        return;
    }

    const size_t t_lm = prof_begin(primary_stream_);

    q4::BF16* lm_input = sample_hidden;
    int lm_rows = B;
    if (out.all_token_outputs) {
        lm_rows = M;
    } else if (!is_decode && in.num_emit_seqs > 0) {
        const int max_emit = is_mixed ? (M_d + B_p) : B;
        if (in.num_emit_seqs > max_emit) {
            throw std::invalid_argument("run_forward_impl: num_emit_seqs exceeds max emit rows");
        }
        if (in.emit_token_indices == nullptr) {
            throw std::invalid_argument(
                "run_forward_impl: num_emit_seqs > 0 requires non-null emit_token_indices");
        }
        q4::BF16* last_rows =
            arena_.alloc<q4::BF16>(static_cast<size_t>(in.num_emit_seqs) * kHidden);
        const int vec_w = static_cast<int>(kHidden) / 8;
        const int total_vecs = in.num_emit_seqs * vec_w;
        constexpr int kThreads = 256;
        gather_rows_by_index_kernel<<<(total_vecs + kThreads - 1) / kThreads, kThreads, 0, primary_stream_>>>(
            sample_hidden, in.emit_token_indices, last_rows,
            in.num_emit_seqs, M, static_cast<int>(kHidden));
        Q4_CHECK(cudaGetLastError());
        lm_input = last_rows;
        lm_rows = in.num_emit_seqs;
    } else if (!is_decode && M != B && in.cu_seqlens_q != nullptr) {
        q4::BF16* last_rows = arena_.alloc<q4::BF16>(static_cast<size_t>(B) * kHidden);
        const int vec_w = static_cast<int>(kHidden) / 8;
        const int total_vecs = B * vec_w;
        constexpr int kThreads = 256;
        copy_last_rows_kernel<<<(total_vecs + kThreads - 1) / kThreads, kThreads, 0, primary_stream_>>>(
            sample_hidden, in.cu_seqlens_q, last_rows, B, static_cast<int>(kHidden));
        Q4_CHECK(cudaGetLastError());
        lm_input = last_rows;
    }

    if (out.out_prompt_hidden) {
        if (lm_rows != 1 || is_decode) {
            throw std::invalid_argument("out_prompt_hidden requires a single prompt row");
        }
        Q4_CHECK(cudaMemcpyAsync(out.out_prompt_hidden, lm_input, kHidden * sizeof(q4::BF16),
                                 cudaMemcpyDeviceToDevice, primary_stream_));
    }
    // Copy after selective gather, before the scratch pool can recycle lm_input.
    for (size_t e = 0; e < out.packed_prompt_rows.size(); ++e) {
        if (auto* dst = out.packed_prompt_rows[e]) {
            Q4_CHECK(cudaMemcpyAsync(dst, lm_input + e * kHidden, kHidden * sizeof(q4::BF16),
                                     cudaMemcpyDeviceToDevice, primary_stream_));
        }
    }
    run_lm_head(lm_input, lm_rows, in, out, gemv_ws, kGemvWsBytes, in_graph_capture);
    prof_end(StageProfileId::LmHead, t_lm, primary_stream_);
}

void Q4Engine::sample_prompt_hidden(const q4::BF16* hidden, const EngineForwardInputs& in,
                                    int32_t* out_token_id) {
    if (!hidden || !out_token_id) {
        throw std::invalid_argument("sample_prompt_hidden: null buffer");
    }
    dflash_wait_precommit_if_needed();
    auto scope = arena_.scope();
    constexpr size_t kWorkspace = size_t{64} << 20;
    void* workspace = arena_.alloc_bytes(kWorkspace, kArenaAlignment);
    EngineForwardOutputs out{};
    out.out_token_ids = out_token_id;
    const size_t begin = enable_stage_profile_ ? stage_prof_record_event(primary_stream_) : 0u;
    run_lm_head(hidden, 1, in, out, workspace, kWorkspace, false);
    if (enable_stage_profile_) {
        stage_prof_add_span(StageProfileId::LmHead, begin, stage_prof_record_event(primary_stream_));
        stage_prof_flush_events(/*count_step=*/true);
    }
}

void Q4Engine::run_lm_head(const q4::BF16* lm_input, int lm_rows, const EngineForwardInputs& in,
                           EngineForwardOutputs& out, void* gemv_ws, size_t gemv_ws_bytes,
                           bool in_graph_capture) {
    static const int env_lm_argmax_max_m = []() {
        const char* v = std::getenv("Q4_LM_ARGMAX_MAX_M");
        return (v && v[0]) ? std::atoi(v) : 64;
    }();
    if (in.sampling.greedy && out.out_logits == nullptr && out.out_topk_vals == nullptr &&
        out.out_token_ids != nullptr &&
        lm_rows >= 1 && lm_rows <= env_lm_argmax_max_m) {
        const size_t lm_ws_bytes =
            static_cast<size_t>(lm_rows) * kEngineLmHeadArgmaxMaxBlocks *
                (sizeof(float) + sizeof(int32_t)) +
            512u;
        void* lm_ws = arena_.alloc_bytes(lm_ws_bytes, kArenaAlignment);
        launch_lm_head_greedy_argmax_batched(
            lm_input, weights_.lm_head(), out.out_token_ids,
            lm_ws, lm_ws_bytes, lm_rows, static_cast<int>(kVocab), static_cast<int>(kHidden),
            primary_stream_, q4_get_device_sm_count());
    } else if (out.out_topk_vals != nullptr && out.out_topk_ids != nullptr &&
               out.out_logits == nullptr &&
               out.topk_k >= 1 && out.topk_k <= 64 &&
               lm_rows >= 1 && lm_rows <= kLmHeadMaxBatchM) {
        const size_t topk_ws_bytes = estimate_lm_head_topk_workspace_bytes(
            kVocab, static_cast<size_t>(out.topk_k), static_cast<size_t>(lm_rows),
            static_cast<size_t>(q4_get_device_sm_count()));
        void* topk_ws = arena_.alloc_bytes(topk_ws_bytes, kArenaAlignment);
        launch_lm_head_topk_bf16_batched(
            lm_input, weights_.lm_head(), out.out_topk_vals, out.out_topk_ids,
            topk_ws, topk_ws_bytes, lm_rows, static_cast<int>(kVocab), static_cast<int>(kHidden),
            out.topk_k, primary_stream_, q4_get_device_sm_count());
    } else if (!in_graph_capture && !in.sampling.greedy &&
               out.out_logits == nullptr && out.out_topk_vals == nullptr &&
               out.out_token_ids != nullptr &&
               lm_rows >= 1 && lm_rows <= kLmHeadMaxBatchM &&
               in.sampling.temperature > 0.0f &&
               in.sampling.top_k >= 1 && in.sampling.top_k <= 64 &&
               in.sampling.min_p == 0.0f &&
               in.sampling.repetition_penalty == 1.0f &&
               in.sampling.frequency_penalty == 0.0f &&
               in.sampling.presence_penalty == 0.0f) {
        // Zero-DRAM-logits fast path for single-seq / small-batch penalty-free stochastic
        // prefill & eager decode with 1 <= top_k <= 64 (avoids [lm_rows, 248320] logits write/read).
        const int topk_k = in.sampling.top_k;
        float* topk_vals =
            arena_.alloc<float>(static_cast<size_t>(lm_rows) * static_cast<size_t>(topk_k));
        int32_t* topk_ids =
            arena_.alloc<int32_t>(static_cast<size_t>(lm_rows) * static_cast<size_t>(topk_k));
        const size_t topk_ws_bytes = estimate_lm_head_topk_workspace_bytes(
            kVocab, static_cast<size_t>(topk_k), static_cast<size_t>(lm_rows),
            static_cast<size_t>(q4_get_device_sm_count()));
        void* topk_ws = arena_.alloc_bytes(topk_ws_bytes, kArenaAlignment);
        launch_lm_head_topk_bf16_batched(
            lm_input, weights_.lm_head(), topk_vals, topk_ids,
            topk_ws, topk_ws_bytes, lm_rows, static_cast<int>(kVocab), static_cast<int>(kHidden),
            topk_k, primary_stream_, q4_get_device_sm_count());
        std::array<float, kLmHeadMaxBatchM> temps{};
        std::array<int32_t, kLmHeadMaxBatchM> top_ks{};
        std::array<float, kLmHeadMaxBatchM> top_ps{};
        std::array<double, kLmHeadMaxBatchM> us{};
        for (int r = 0; r < lm_rows; ++r) {
            temps[static_cast<size_t>(r)] = in.sampling.temperature;
            top_ks[static_cast<size_t>(r)] = topk_k;
            top_ps[static_cast<size_t>(r)] = in.sampling.top_p;
            us[static_cast<size_t>(r)] = in.sampling.uniform_u;
        }
        bool staged_radix = false;
        stage_stochastic_sampling_params(lm_rows, /*draft_len=*/0,
                                         temps.data(), top_ks.data(), top_ps.data(),
                                         nullptr, us.data(), staged_radix);
        launch_sample_from_topk_f32_batched(
            topk_vals, topk_ids, out.out_token_ids,
            samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_, samp_u_sample_dev_,
            lm_rows, topk_k, static_cast<int>(kVocab), primary_stream_);
    } else {
        q4::BF16* logits = out.out_logits != nullptr
                               ? out.out_logits
                               : arena_.alloc<q4::BF16>(static_cast<size_t>(lm_rows) * kVocab);
        gemm_bf16(primary_blas_.handle, lm_input, weights_.lm_head(), logits,
                  lm_rows, static_cast<int>(kVocab), static_cast<int>(kHidden),
                  gemv_ws, gemv_ws_bytes, primary_stream_, q4_get_device_sm_count());
        if (out.out_token_ids != nullptr) {
            if (in.sampling.greedy) {
                constexpr int kBlocksPerRow = 128;
                float* pvals = arena_.alloc<float>(static_cast<size_t>(lm_rows) * kBlocksPerRow);
                int32_t* pids = arena_.alloc<int32_t>(static_cast<size_t>(lm_rows) * kBlocksPerRow);
                launch_greedy_argmax_bf16(
                    logits, out.out_token_ids, pvals, pids,
                    lm_rows, static_cast<int>(kVocab), kBlocksPerRow, primary_stream_);
            } else {
                sample_logits(logits, out.out_token_ids, lm_rows, in);
            }
        }
    }
}

void Q4Engine::sample_logits(const q4::BF16* logits, int32_t* out_token_ids, int rows,
                             const EngineForwardInputs& in) {
    const size_t samp_ws_bytes = estimate_sampler_workspace_bytes(kVocab);
    void* samp_ws = arena_.alloc_bytes(samp_ws_bytes, kArenaAlignment);
    SamplingConfig scfg{};
    scfg.temperature = in.sampling.temperature;
    scfg.top_k = in.sampling.top_k;
    scfg.top_p = in.sampling.top_p;
    scfg.min_p = in.sampling.min_p;
    scfg.repetition_penalty = in.sampling.repetition_penalty;
    scfg.frequency_penalty = in.sampling.frequency_penalty;
    scfg.presence_penalty = in.sampling.presence_penalty;
    for (int row = 0; row < rows; ++row) {
        launch_sample_bf16(
            logits + static_cast<size_t>(row) * kVocab,
            out_token_ids + row, scfg,
            in.prompt_ids_i32, in.prompt_len,
            in.output_ids_i32, in.output_len,
            in.sampling.uniform_u, static_cast<int>(kVocab),
            samp_ws, samp_ws_bytes, primary_stream_);
    }
}

void Q4Engine::forward_prefill(const EngineForwardInputs& in, EngineForwardOutputs& out) {
    dflash_wait_precommit_if_needed();
    run_forward_impl(in, out, /*is_decode=*/false, /*in_graph_capture=*/false);
    if (__builtin_expect(enable_stage_profile_, 0)) {
        stage_prof_flush_events(/*count_step=*/true);
    }
}

void Q4Engine::forward_prefill_and_sample(const EngineForwardInputs& in,
                                          int32_t* out_token_ids,
                                          const float* host_temperatures,
                                          const int32_t* host_top_ks,
                                          const float* host_top_ps,
                                          const double* host_uniform_us,
                                          q4::BF16* out_multi_hidden,
                                          q4::BF16* out_dflash_aux,
                                          std::span<q4::BF16* const> packed_prompt_rows) {
    dflash_wait_precommit_if_needed();
    const int B = in.num_seqs;
    if (B <= 0 || in.total_tokens <= 0) {
        return;
    }
    const int E = (in.num_emit_seqs >= 0) ? in.num_emit_seqs : B;
    // The draft KV needs every packed input row, including unfinished chunks.
    // Only the target head uses the reduced emission count E.
    if (out_dflash_aux && in.total_tokens > static_cast<int>(kEngineDFlash2SlidingWindow)) {
        throw std::invalid_argument("forward_prefill_and_sample: DFlash2 auxiliary buffer too small");
    }
    EngineForwardOutputs fout{};
    fout.out_multi_hidden = out_multi_hidden;
    fout.out_dflash_aux = out_dflash_aux;
    fout.packed_prompt_rows = packed_prompt_rows;
    if (E == 0) {
        run_forward_impl(in, fout, /*is_decode=*/false, /*in_graph_capture=*/false);
        if (__builtin_expect(enable_stage_profile_, 0)) {
            stage_prof_flush_events(/*count_step=*/true);
        }
        return;
    }
    if (E > B) {
        throw std::invalid_argument("forward_prefill_and_sample: num_emit_seqs exceeds num_seqs");
    }
    if (in.num_emit_seqs > 0 && in.emit_token_indices == nullptr) {
        throw std::invalid_argument(
            "forward_prefill_and_sample: num_emit_seqs > 0 requires non-null emit_token_indices");
    }
    if (out_token_ids == nullptr || host_temperatures == nullptr || host_top_ks == nullptr ||
        host_top_ps == nullptr || host_uniform_us == nullptr) {
        throw std::invalid_argument("forward_prefill_and_sample: null output or sampling param array");
    }

    auto scope = arena_.scope();
    bool needs_radix = false;
    int max_active_k = 1;
    for (int i = 0; i < E; ++i) {
        const float t = host_temperatures[i];
        const int32_t k = host_top_ks[i];
        if (t > 0.0f) {
            if (k <= 0 || k > 64) {
                needs_radix = true;
            } else if (k > max_active_k) {
                max_active_k = k;
            }
        }
    }
    const bool use_fused_topk = (!needs_radix && E >= 1 && E <= 32);

    EngineForwardInputs fwd = in;
    fwd.sampling.greedy = false;
    fwd.sampling.temperature = 1.0f;

    if (use_fused_topk) {
        float* topk_vals =
            arena_.alloc<float>(static_cast<size_t>(E) * static_cast<size_t>(max_active_k));
        int32_t* topk_ids =
            arena_.alloc<int32_t>(static_cast<size_t>(E) * static_cast<size_t>(max_active_k));
        fout.out_topk_vals = topk_vals;
        fout.out_topk_ids = topk_ids;
        fout.topk_k = max_active_k;
        run_forward_impl(fwd, fout, /*is_decode=*/false, /*in_graph_capture=*/false);

        bool staged_radix = false;
        stage_stochastic_sampling_params(E, /*draft_len=*/0,
                                         host_temperatures, host_top_ks, host_top_ps,
                                         nullptr, host_uniform_us, staged_radix);
        launch_sample_from_topk_f32_batched(
            topk_vals, topk_ids, out_token_ids,
            samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_, samp_u_sample_dev_,
            E, max_active_k, static_cast<int>(kVocab), primary_stream_);
        if (__builtin_expect(enable_stage_profile_, 0)) {
            stage_prof_flush_events(/*count_step=*/true);
        }
        return;
    }

    q4::BF16* logits = arena_.alloc<q4::BF16>(static_cast<size_t>(E) * kVocab);
    fout.out_logits = logits;
    run_forward_impl(fwd, fout, /*is_decode=*/false, /*in_graph_capture=*/false);

    stage_stochastic_sampling_params(E, /*draft_len=*/0,
                                     host_temperatures, host_top_ks, host_top_ps,
                                     nullptr, host_uniform_us, needs_radix);
    const size_t samp_ws_bytes =
        estimate_batched_sampler_workspace_bytes(static_cast<size_t>(E), kVocab, needs_radix);
    void* samp_ws = arena_.alloc_bytes(samp_ws_bytes, kArenaAlignment);

    launch_sample_bf16_batched(
        logits, out_token_ids,
        samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_, samp_u_sample_dev_,
        E, static_cast<int>(kVocab),
        samp_ws, samp_ws_bytes, primary_stream_, needs_radix);
    if (__builtin_expect(enable_stage_profile_, 0)) {
        stage_prof_flush_events(/*count_step=*/true);
    }
}

void Q4Engine::forward_mixed(const EngineForwardInputs& in, EngineForwardOutputs& out) {
    std::string err;
    if (!validate_mixed_forward_inputs(in, &err)) {
        throw std::invalid_argument(err);
    }
    dflash_wait_precommit_if_needed();
    run_forward_impl(in, out, /*is_decode=*/false, /*in_graph_capture=*/false);
    if (__builtin_expect(enable_stage_profile_, 0)) {
        stage_prof_flush_events(/*count_step=*/true);
    }
}

void Q4Engine::forward_mixed_and_sample(const EngineForwardInputs& in,
                                        int32_t* out_token_ids,
                                        const float* host_temperatures,
                                        const int32_t* host_top_ks,
                                        const float* host_top_ps,
                                        const double* host_uniform_us,
                                        q4::BF16* out_multi_hidden,
                                        q4::BF16* out_dflash_aux,
                                        int dflash_aux_max_rows,
                                        std::span<q4::BF16* const> packed_prompt_rows) {
    std::string err;
    if (!validate_mixed_forward_inputs(in, &err)) {
        throw std::invalid_argument(err);
    }
    const int E = (in.num_emit_seqs >= 0) ? in.num_emit_seqs : in.num_seqs;
    if (E <= 0) {
        return;
    }
    if (out_token_ids == nullptr || host_temperatures == nullptr || host_top_ks == nullptr ||
        host_top_ps == nullptr || host_uniform_us == nullptr) {
        throw std::invalid_argument("forward_mixed_and_sample: null output or sampling param array");
    }
    dflash_wait_precommit_if_needed();

    auto scope = arena_.scope();
    bool all_greedy = true;
    bool needs_radix = false;
    int max_active_k = 1;
    for (int i = 0; i < E; ++i) {
        const float t = host_temperatures[i];
        const int32_t k = host_top_ks[i];
        if (t > 0.0f) {
            all_greedy = false;
            if (k <= 0 || k > 64) {
                needs_radix = true;
            } else if (k > max_active_k) {
                max_active_k = k;
            }
        }
    }

    EngineForwardInputs fwd = in;
    EngineForwardOutputs fout{};
    fout.out_multi_hidden = out_multi_hidden;
    fout.out_dflash_aux = out_dflash_aux;
    fout.dflash_aux_row_offset = 0;
    fout.dflash_aux_max_rows = dflash_aux_max_rows;
    fout.packed_prompt_rows = packed_prompt_rows;
    if (all_greedy && E <= static_cast<int>(kMtpMaxDraftSteps + 1u)) {
        fwd.sampling.greedy = true;
        fwd.sampling.temperature = 0.0f;
        fout.out_token_ids = out_token_ids;
        run_forward_impl(fwd, fout, /*is_decode=*/false, /*in_graph_capture=*/false);
        if (__builtin_expect(enable_stage_profile_, 0)) {
            stage_prof_flush_events(/*count_step=*/true);
        }
        return;
    }

    const bool use_fused_topk = (!needs_radix && E >= 1 && E <= 32);
    fwd.sampling.greedy = false;
    fwd.sampling.temperature = 1.0f;
    fout.out_token_ids = nullptr; // sample in one batched GPU pass right after BF16 LM head
    if (use_fused_topk) {
        float* topk_vals =
            arena_.alloc<float>(static_cast<size_t>(E) * static_cast<size_t>(max_active_k));
        int32_t* topk_ids =
            arena_.alloc<int32_t>(static_cast<size_t>(E) * static_cast<size_t>(max_active_k));
        fout.out_topk_vals = topk_vals;
        fout.out_topk_ids = topk_ids;
        fout.topk_k = max_active_k;
        run_forward_impl(fwd, fout, /*is_decode=*/false, /*in_graph_capture=*/false);

        bool staged_radix = false;
        stage_stochastic_sampling_params(E, /*draft_len=*/0,
                                         host_temperatures, host_top_ks, host_top_ps,
                                         nullptr, host_uniform_us, staged_radix);
        launch_sample_from_topk_f32_batched(
            topk_vals, topk_ids, out_token_ids,
            samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_, samp_u_sample_dev_,
            E, max_active_k, static_cast<int>(kVocab), primary_stream_);
        if (__builtin_expect(enable_stage_profile_, 0)) {
            stage_prof_flush_events(/*count_step=*/true);
        }
        return;
    }

    q4::BF16* logits = arena_.alloc<q4::BF16>(static_cast<size_t>(E) * kVocab);
    fout.out_logits = logits;
    run_forward_impl(fwd, fout, /*is_decode=*/false, /*in_graph_capture=*/false);

    stage_stochastic_sampling_params(E, /*draft_len=*/0,
                                     host_temperatures, host_top_ks, host_top_ps,
                                     nullptr, host_uniform_us, needs_radix);
    const size_t samp_ws_bytes =
        estimate_batched_sampler_workspace_bytes(static_cast<size_t>(E), kVocab, needs_radix);
    void* samp_ws = arena_.alloc_bytes(samp_ws_bytes, kArenaAlignment);

    launch_sample_bf16_batched(
        logits, out_token_ids,
        samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_, samp_u_sample_dev_,
        E, static_cast<int>(kVocab),
        samp_ws, samp_ws_bytes, primary_stream_, needs_radix);
    if (__builtin_expect(enable_stage_profile_, 0)) {
        stage_prof_flush_events(/*count_step=*/true);
    }
}

void Q4Engine::forward_decode(const EngineForwardInputs& in, EngineForwardOutputs& out) {
    if (!in_graph_capture_) {
        dflash_wait_precommit_if_needed();
    }
    run_forward_impl(in, out, /*is_decode=*/true, /*in_graph_capture=*/in_graph_capture_);
}

void Q4Engine::capture_decode_graph(size_t bucket_size, bool greedy, DecodeVisibility visibility) {
    EngineSamplingOptions sampling{};
    sampling.greedy = greedy;
    sampling.temperature = greedy ? 0.0f : 1.0f;
    capture_decode_graph(bucket_size, sampling, visibility);
}

void Q4Engine::capture_decode_graph(size_t bucket_size,
                                    const EngineSamplingOptions& sampling,
                                    DecodeVisibility visibility) {
    if (!sampling.greedy && sampling.temperature == 0.0f) {
        throw std::invalid_argument(
            "capture_decode_graph: non-greedy sampling requires temperature > 0");
    }
    GraphBucketBuffers* buf = find_bucket_mut(bucket_size);
    if (buf == nullptr) {
        throw std::invalid_argument("capture_decode_graph: bucket not configured");
    }
    auto& graphs = buf->graphs[visibility.index()];
    cudaGraph_t& g_ref = graphs.graph;
    cudaGraphExec_t& ge_ref = graphs.graph_exec;
    bool& cg_ref = graphs.captured_greedy;
    if (ge_ref != nullptr) {
        cudaGraphExecDestroy(ge_ref);
        ge_ref = nullptr;
    }
    if (g_ref != nullptr) {
        cudaGraphDestroy(g_ref);
        g_ref = nullptr;
    }

    EngineForwardInputs in{};
    in.token_ids = buf->token_ids;
    in.positions = buf->positions;
    in.positions_i32 = buf->positions_i32;
    in.seq_ids = buf->seq_ids;
    in.state_indices = buf->state_indices;
    in.cu_seqlens_q = buf->cu_seqlens_q;
    in.seq_lens = buf->seq_lens;
    in.visible_blocks = buf->visible_blocks;
    in.block_table = buf->block_table;
    in.has_initial_states = buf->has_initial_states;
    in.num_seqs = static_cast<int>(bucket_size);
    in.total_tokens = static_cast<int>(bucket_size);
    in.max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    const int full_max_vis = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));
    in.max_visible_blocks = visibility.cap(full_max_vis);
    in.sampling = sampling;

    EngineForwardOutputs out{};
    out.out_token_ids = buf->out_token_ids;
    // Greedy B<=64 buckets use fused single-pass TC launch_lm_head_greedy_argmax_batched
    // (zero [B, kVocab] BF16 DRAM logits write/read and zero extra argmax launches).
    static const int env_lm_argmax_cap = []() {
        const char* v = std::getenv("Q4_LM_ARGMAX_MAX_M");
        return (v && v[0]) ? std::atoi(v) : 64;
    }();
    out.out_logits =
        (sampling.greedy && bucket_size <= static_cast<size_t>(env_lm_argmax_cap))
            ? nullptr
            : buf->out_logits;
    // Warm fallback Draft KV capture on B<=16 decode graphs on aux_stream_.
    if (dflash_runtime_ready() && bucket_size <= 16u && dflash_decode_fallback_aux_buf_ != nullptr) {
        out.out_dflash_aux = dflash_decode_fallback_aux_buf_;
        out.dflash_aux_row_offset = 0;
    }

    dflash_wait_precommit_if_needed();
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
    in_graph_capture_ = true;
    try {
        forward_decode(in, out);
    } catch (...) {
        in_graph_capture_ = false;
        cudaGraph_t discarded = nullptr;
        cudaStreamEndCapture(primary_stream_, &discarded);
        if (discarded != nullptr) cudaGraphDestroy(discarded);
        throw;
    }
    in_graph_capture_ = false;
    cudaGraph_t captured = nullptr;
    Q4_CHECK(cudaStreamEndCapture(primary_stream_, &captured));
    const cudaError_t inst = cudaGraphInstantiate(&ge_ref, captured, nullptr, nullptr, 0);
    if (captured != nullptr) cudaGraphDestroy(captured);
    g_ref = nullptr;
    Q4_CHECK(inst);
    cg_ref = sampling.greedy;
}

void Q4Engine::launch_decode_graph(size_t bucket_size, DecodeVisibility visibility) {
    GraphBucketBuffers* buf = find_bucket_mut(bucket_size);
    cudaGraphExec_t exec = (buf != nullptr)
        ? buf->graphs[visibility.index()].graph_exec
        : nullptr;
    if (exec == nullptr) {
        throw std::runtime_error("launch_decode_graph: graph not captured for bucket");
    }
    dflash_wait_precommit_if_needed();
    Q4_CHECK(cudaGraphLaunch(exec, primary_stream_));
}

bool Q4Engine::has_captured_graph(size_t bucket_size, DecodeVisibility visibility) const noexcept {
    const GraphBucketBuffers* buf = bucket_buffers(bucket_size);
    if (buf == nullptr) return false;
    return buf->graphs[visibility.index()].graph_exec != nullptr;
}

void Q4Engine::stage_stochastic_sampling_params(int active_b,
                                                int draft_len,
                                                const float* host_temperatures,
                                                const int32_t* host_top_ks,
                                                const float* host_top_ps,
                                                const double* host_u_accept,
                                                const double* host_u_sample,
                                                bool& out_needs_radix) {
    if (active_b <= 0 || static_cast<size_t>(active_b) > samp_param_cap_batch_) {
        throw std::invalid_argument("Q4Engine::stage_stochastic_sampling_params: invalid batch size");
    }
    bool needs_radix = false;
    for (int i = 0; i < active_b; ++i) {
        const float t = host_temperatures[i];
        const int32_t k = host_top_ks[i];
        samp_temps_host_[i] = t;
        samp_top_ks_host_[i] = k;
        samp_top_ps_host_[i] = host_top_ps[i];
        if (t > 0.0f && (k <= 0 || k > 64)) {
            needs_radix = true;
        }
    }
    out_needs_radix = needs_radix;

    const size_t ub = static_cast<size_t>(active_b);
    size_t copy_bytes = 0;
    if (draft_len > 0) {
        const size_t ua_count = ub * static_cast<size_t>(draft_len);
        const size_t us_count = ub * static_cast<size_t>(draft_len + 1);
        std::memcpy(samp_u_sample_host_, host_u_sample, us_count * sizeof(double));
        std::memcpy(samp_u_accept_host_, host_u_accept, ua_count * sizeof(double));
        copy_bytes = static_cast<size_t>(
            reinterpret_cast<const std::byte*>(samp_u_accept_host_ + ua_count) -
            samp_param_slab_host_);
    } else {
        std::memcpy(samp_u_sample_host_, host_u_sample, ub * sizeof(double));
        copy_bytes = static_cast<size_t>(
            reinterpret_cast<const std::byte*>(samp_u_sample_host_ + ub) -
            samp_param_slab_host_);
    }
    Q4_CHECK(cudaMemcpyAsync(samp_param_slab_dev_, samp_param_slab_host_, copy_bytes,
                             cudaMemcpyHostToDevice, primary_stream_));
}

void Q4Engine::capture_decode_logits_graph(size_t bucket_size, DecodeVisibility visibility) {
    GraphBucketBuffers* buf = find_bucket_mut(bucket_size);
    if (buf == nullptr) {
        throw std::invalid_argument("capture_decode_logits_graph: bucket not configured");
    }
    auto& graphs = buf->graphs[visibility.index()];
    cudaGraph_t& g_ref = graphs.logits_graph;
    cudaGraphExec_t& ge_ref = graphs.logits_graph_exec;
    q4::BF16*& out_ref = graphs.logits_graph_out;
    if (ge_ref != nullptr) {
        cudaGraphExecDestroy(ge_ref);
        ge_ref = nullptr;
    }
    if (g_ref != nullptr) {
        cudaGraphDestroy(g_ref);
        g_ref = nullptr;
    }
    out_ref = nullptr;

    auto scope = arena_.scope();
    q4::BF16* logits_out = buf->out_logits != nullptr
                               ? buf->out_logits
                               : arena_.alloc<q4::BF16>(bucket_size * kVocab);

    EngineForwardInputs in{};
    in.token_ids = buf->token_ids;
    in.positions = buf->positions;
    in.positions_i32 = buf->positions_i32;
    in.seq_ids = buf->seq_ids;
    in.state_indices = buf->state_indices;
    in.cu_seqlens_q = buf->cu_seqlens_q;
    in.seq_lens = buf->seq_lens;
    in.visible_blocks = buf->visible_blocks;
    in.block_table = buf->block_table;
    in.has_initial_states = buf->has_initial_states;
    in.num_seqs = static_cast<int>(bucket_size);
    in.total_tokens = static_cast<int>(bucket_size);
    in.max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    const int full_max_vis = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));
    in.max_visible_blocks = visibility.cap(full_max_vis);
    in.sampling.greedy = false;
    in.sampling.temperature = 1.0f;

    EngineForwardOutputs out{};
    out.out_token_ids = nullptr; // graph outputs logits only; sampling runs post-replay
    out.out_logits = logits_out;
    if (dflash_runtime_ready() && bucket_size <= 16u && dflash_decode_fallback_aux_buf_ != nullptr) {
        out.out_dflash_aux = dflash_decode_fallback_aux_buf_;
        out.dflash_aux_row_offset = 0;
    }

    dflash_wait_precommit_if_needed();
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
    in_graph_capture_ = true;
    try {
        forward_decode(in, out);
    } catch (...) {
        in_graph_capture_ = false;
        cudaGraph_t discarded = nullptr;
        cudaStreamEndCapture(primary_stream_, &discarded);
        if (discarded != nullptr) cudaGraphDestroy(discarded);
        throw;
    }
    in_graph_capture_ = false;
    cudaGraph_t captured = nullptr;
    Q4_CHECK(cudaStreamEndCapture(primary_stream_, &captured));
    const cudaError_t inst = cudaGraphInstantiate(&ge_ref, captured, nullptr, nullptr, 0);
    if (captured != nullptr) cudaGraphDestroy(captured);
    g_ref = nullptr;
    Q4_CHECK(inst);
    out_ref = logits_out;
}

bool Q4Engine::has_captured_logits_graph(size_t bucket_size, DecodeVisibility visibility) const noexcept {
    const GraphBucketBuffers* buf = bucket_buffers(bucket_size);
    if (buf == nullptr) return false;
    const auto& graphs = buf->graphs[visibility.index()];
    return graphs.logits_graph_exec && graphs.logits_graph_out;
}

// The caller's scratch-pool scope must cover both replay and sampling. B=1 can use
// the first buffer rows for logits, which must stay allocated for the sampler.
const q4::BF16* Q4Engine::replay_decode_logits_graph(size_t bucket_size, DecodeVisibility visibility) {
    GraphBucketBuffers* buf = find_bucket_mut(bucket_size);
    cudaGraphExec_t exec = (buf != nullptr)
        ? buf->graphs[visibility.index()].logits_graph_exec
        : nullptr;
    q4::BF16* logits_out = (buf != nullptr)
        ? buf->graphs[visibility.index()].logits_graph_out
        : nullptr;
    if (exec == nullptr || logits_out == nullptr) {
        throw std::runtime_error(
            "launch_decode_logits_graph_and_sample: logits graph not captured for bucket");
    }
    if (buf->out_logits == nullptr) {
        q4::BF16* arena_logits = arena_.alloc<q4::BF16>(bucket_size * kVocab);
        if (arena_logits != logits_out) {
            throw std::logic_error(
                "launch_decode_logits_graph_and_sample: arena logits address drift");
        }
    }

    dflash_wait_precommit_if_needed();
    Q4_CHECK(cudaGraphLaunch(exec, primary_stream_));
    return logits_out;
}

void Q4Engine::launch_decode_penalty_graph(const EngineForwardInputs& in, int32_t* out_token_id,
                                           DecodeVisibility visibility) {
    auto scope = arena_.scope();
    const auto* logits = replay_decode_logits_graph(1, visibility);
    sample_logits(logits, out_token_id, 1, in);
}

void Q4Engine::launch_decode_logits_graph_and_sample(size_t bucket_size,
                                                     int active_batch_size,
                                                     const float* host_temperatures,
                                                     const int32_t* host_top_ks,
                                                     const float* host_top_ps,
                                                     const double* host_uniform_us,
                                                     DecodeVisibility visibility) {
    if (active_batch_size <= 0 || static_cast<size_t>(active_batch_size) > bucket_size) {
        throw std::invalid_argument(
            "launch_decode_logits_graph_and_sample: invalid active_batch_size");
    }
    if (host_temperatures == nullptr || host_top_ks == nullptr ||
        host_top_ps == nullptr || host_uniform_us == nullptr) {
        throw std::invalid_argument(
            "launch_decode_logits_graph_and_sample: null sampling parameter array");
    }

    auto scope = arena_.scope();
    const auto* logits_out = replay_decode_logits_graph(bucket_size, visibility);
    const auto* buf = bucket_buffers(bucket_size);
    bool needs_radix = false;
    stage_stochastic_sampling_params(active_batch_size, /*draft_len=*/0,
                                     host_temperatures, host_top_ks, host_top_ps,
                                     nullptr, host_uniform_us, needs_radix);
    const size_t samp_ws_bytes = estimate_batched_sampler_workspace_bytes(
        static_cast<size_t>(active_batch_size), kVocab, needs_radix);
    void* samp_ws = arena_.alloc_bytes(samp_ws_bytes, kArenaAlignment);

    launch_sample_bf16_batched(
        logits_out, buf->out_token_ids,
        samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_, samp_u_sample_dev_,
        active_batch_size, static_cast<int>(kVocab),
        samp_ws, samp_ws_bytes, primary_stream_, needs_radix);
}

void Q4Engine::capture_decode_topk_graph(size_t bucket_size,
                                         int capture_top_k,
                                         DecodeVisibility visibility) {
    if (bucket_size == 0 || bucket_size > 32u) {
        throw std::invalid_argument(
            "capture_decode_topk_graph: bucket_size must be in [1, 32]");
    }
    if (capture_top_k < 1 || capture_top_k > 64) {
        throw std::invalid_argument(
            "capture_decode_topk_graph: capture_top_k must be in [1, 64]");
    }
    GraphBucketBuffers* buf = find_bucket_mut(bucket_size);
    if (buf == nullptr) {
        throw std::invalid_argument("capture_decode_topk_graph: bucket not configured");
    }
    auto& graphs = buf->graphs[visibility.index()];
    cudaGraph_t& g_ref = graphs.topk_graph;
    cudaGraphExec_t& ge_ref = graphs.topk_graph_exec;
    float*& vals_ref = graphs.topk_graph_vals;
    int32_t*& ids_ref = graphs.topk_graph_ids;
    int& k_ref = graphs.topk_graph_k;
    if (ge_ref != nullptr) {
        cudaGraphExecDestroy(ge_ref);
        ge_ref = nullptr;
    }
    if (g_ref != nullptr) {
        cudaGraphDestroy(g_ref);
        g_ref = nullptr;
    }
    vals_ref = nullptr;
    ids_ref = nullptr;
    k_ref = 0;

    const int kCaptureTopK = capture_top_k;
    auto scope = arena_.scope();
    float* topk_vals = arena_.alloc<float>(bucket_size * static_cast<size_t>(kCaptureTopK));
    int32_t* topk_ids = arena_.alloc<int32_t>(bucket_size * static_cast<size_t>(kCaptureTopK));

    EngineForwardInputs in{};
    in.token_ids = buf->token_ids;
    in.positions = buf->positions;
    in.positions_i32 = buf->positions_i32;
    in.seq_ids = buf->seq_ids;
    in.state_indices = buf->state_indices;
    in.cu_seqlens_q = buf->cu_seqlens_q;
    in.seq_lens = buf->seq_lens;
    in.visible_blocks = buf->visible_blocks;
    in.block_table = buf->block_table;
    in.has_initial_states = buf->has_initial_states;
    in.num_seqs = static_cast<int>(bucket_size);
    in.total_tokens = static_cast<int>(bucket_size);
    in.max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    const int full_max_vis = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));
    in.max_visible_blocks = visibility.cap(full_max_vis);
    in.sampling.greedy = false;
    in.sampling.temperature = 1.0f;

    EngineForwardOutputs out{};
    out.out_token_ids = nullptr; // graph emits sorted top-K only; sampling runs post-replay
    out.out_logits = nullptr;
    out.out_topk_vals = topk_vals;
    out.out_topk_ids = topk_ids;
    out.topk_k = kCaptureTopK;
    if (dflash_runtime_ready() && bucket_size <= 16u && dflash_decode_fallback_aux_buf_ != nullptr) {
        out.out_dflash_aux = dflash_decode_fallback_aux_buf_;
        out.dflash_aux_row_offset = 0;
    }

    dflash_wait_precommit_if_needed();
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
    in_graph_capture_ = true;
    try {
        forward_decode(in, out);
    } catch (...) {
        in_graph_capture_ = false;
        cudaGraph_t discarded = nullptr;
        cudaStreamEndCapture(primary_stream_, &discarded);
        if (discarded != nullptr) cudaGraphDestroy(discarded);
        throw;
    }
    in_graph_capture_ = false;
    cudaGraph_t captured = nullptr;
    Q4_CHECK(cudaStreamEndCapture(primary_stream_, &captured));
    const cudaError_t inst = cudaGraphInstantiate(&ge_ref, captured, nullptr, nullptr, 0);
    if (captured != nullptr) cudaGraphDestroy(captured);
    g_ref = nullptr;
    Q4_CHECK(inst);
    vals_ref = topk_vals;
    ids_ref = topk_ids;
    k_ref = kCaptureTopK;
}

bool Q4Engine::has_captured_topk_graph(size_t bucket_size, DecodeVisibility visibility) const noexcept {
    const GraphBucketBuffers* buf = bucket_buffers(bucket_size);
    if (buf == nullptr) return false;
    const auto& graphs = buf->graphs[visibility.index()];
    return graphs.topk_graph_exec && graphs.topk_graph_vals && graphs.topk_graph_ids &&
           graphs.topk_graph_k >= 1;
}

int Q4Engine::captured_decode_topk_k(size_t bucket_size, DecodeVisibility visibility) const noexcept {
    const GraphBucketBuffers* buf = bucket_buffers(bucket_size);
    if (buf == nullptr) return 0;
    const auto& graphs = buf->graphs[visibility.index()];
    return graphs.topk_graph_exec ? graphs.topk_graph_k : 0;
}

void Q4Engine::launch_decode_topk_graph_and_sample(size_t bucket_size,
                                                   int active_batch_size,
                                                   const float* host_temperatures,
                                                   const int32_t* host_top_ks,
                                                   const float* host_top_ps,
                                                   const double* host_uniform_us,
                                                   DecodeVisibility visibility) {
    GraphBucketBuffers* buf = find_bucket_mut(bucket_size);
    cudaGraphExec_t exec = (buf != nullptr)
        ? buf->graphs[visibility.index()].topk_graph_exec
        : nullptr;
    float* g_vals = (buf != nullptr)
        ? buf->graphs[visibility.index()].topk_graph_vals
        : nullptr;
    int32_t* g_ids = (buf != nullptr)
        ? buf->graphs[visibility.index()].topk_graph_ids
        : nullptr;
    const int kCaptureTopK = (buf != nullptr)
        ? buf->graphs[visibility.index()].topk_graph_k
        : 0;
    if (exec == nullptr || g_vals == nullptr || g_ids == nullptr || kCaptureTopK < 1) {
        throw std::runtime_error(
            "launch_decode_topk_graph_and_sample: topk graph not captured for bucket");
    }
    if (active_batch_size <= 0 || static_cast<size_t>(active_batch_size) > bucket_size) {
        throw std::invalid_argument(
            "launch_decode_topk_graph_and_sample: invalid active_batch_size");
    }
    if (host_temperatures == nullptr || host_top_ks == nullptr ||
        host_top_ps == nullptr || host_uniform_us == nullptr) {
        throw std::invalid_argument(
            "launch_decode_topk_graph_and_sample: null sampling parameter array");
    }

    auto scope = arena_.scope();
    float* arena_vals = arena_.alloc<float>(bucket_size * static_cast<size_t>(kCaptureTopK));
    int32_t* arena_ids = arena_.alloc<int32_t>(bucket_size * static_cast<size_t>(kCaptureTopK));
    if (arena_vals != g_vals || arena_ids != g_ids) {
        throw std::logic_error(
            "launch_decode_topk_graph_and_sample: arena topk address drift");
    }

    dflash_wait_precommit_if_needed();
    Q4_CHECK(cudaGraphLaunch(exec, primary_stream_));

    bool needs_radix = false;
    stage_stochastic_sampling_params(active_batch_size, /*draft_len=*/0,
                                     host_temperatures, host_top_ks, host_top_ps,
                                     nullptr, host_uniform_us, needs_radix);
    if (needs_radix) {
        throw std::invalid_argument(
            "launch_decode_topk_graph_and_sample: all active lanes must satisfy temp <= 0 or 1 <= top_k <= 64");
    }
    launch_sample_from_topk_f32_batched(
        g_vals, g_ids, buf->out_token_ids,
        samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_, samp_u_sample_dev_,
        active_batch_size, kCaptureTopK, static_cast<int>(kVocab), primary_stream_);
}

StepTrace Q4Engine::step(ScheduleOutput& sched,
                         const EngineForwardInputs& in,
                         EngineForwardOutputs& out,
                         std::span<const WritePlan> write_plans) {
    size_t page_copies = 0;
    size_t state_copies = 0;
    for (const auto& wp : write_plans) {
        execute_write_plan(wp);
        page_copies += wp.page_copies.size();
        state_copies += wp.state_copy.has_value() ? 1u : 0u;
    }

    const bool is_prefill = sched.has_prefill;
    if (is_prefill) {
        forward_prefill(in, out);
    } else if (cfg_.enable_cuda_graphs && sched.cuda_graph_bucket > 0 &&
               has_captured_graph(sched.cuda_graph_bucket)) {
        launch_decode_graph(sched.cuda_graph_bucket);
    } else {
        forward_decode(in, out);
    }

    return trace_forward_step(cfg_, sched.step_index, is_prefill,
                              sched.items.size(), sched.total_scheduled_tokens,
                              in.sampling.greedy, page_copies, state_copies);
}

void Q4Engine::ensure_stage_profile_events_allocated() {
    if (!stage_prof_events_.empty()) return;
    constexpr size_t kInitialEventPool = 1024u;
    stage_prof_events_.reserve(kInitialEventPool);
    for (size_t i = 0; i < kInitialEventPool; ++i) {
        stage_prof_events_.push_back(CudaEvent::create(cudaEventDefault));
    }
    stage_prof_pending_.reserve(512u);
    stage_prof_next_evt_ = 0;
}

void Q4Engine::free_stage_profile_events() noexcept {
    stage_prof_events_.clear();
    stage_prof_pending_.clear();
    stage_prof_next_evt_ = 0;
}

void Q4Engine::set_stage_profile_enabled(bool enabled) {
    if (enabled && stage_prof_events_.empty()) {
        ensure_stage_profile_events_allocated();
    }
    enable_stage_profile_ = enabled;
    stage_prof_report_.enabled = enabled;
}

void Q4Engine::reset_stage_profile() {
    stage_prof_pending_.clear();
    stage_prof_next_evt_ = 0;
    const bool was_enabled = enable_stage_profile_;
    stage_prof_report_ = StageProfileReport{};
    stage_prof_report_.enabled = was_enabled;
}

void Q4Engine::record_host_sync_us(double us) {
    if (!enable_stage_profile_ || !std::isfinite(us) || us < 0.0) return;
    auto& e = stage_prof_report_.stages[static_cast<size_t>(StageProfileId::HostSync)];
    if (e.calls == 0 || us < e.min_us) e.min_us = us;
    if (us > e.max_us) e.max_us = us;
    e.total_us += us;
    ++e.calls;
}

StageProfileReport Q4Engine::stage_profile_report() const {
    return stage_prof_report_;
}

size_t Q4Engine::stage_prof_record_event(cudaStream_t stream) {
    if (stage_prof_next_evt_ >= stage_prof_events_.size()) {
        const size_t old_n = stage_prof_events_.size();
        const size_t new_n = std::max<size_t>(old_n * 2u, 1024u);
        stage_prof_events_.reserve(new_n);
        for (size_t i = old_n; i < new_n; ++i) {
            stage_prof_events_.push_back(CudaEvent::create(cudaEventDefault));
        }
    }
    const size_t idx = stage_prof_next_evt_++;
    stage_prof_events_[idx].record(stream);
    return idx;
}

void Q4Engine::stage_prof_add_span(StageProfileId id, size_t start_idx, size_t end_idx) {
    stage_prof_pending_.push_back(StageEventPair{id, start_idx, end_idx});
}

void Q4Engine::stage_prof_flush_events(bool count_step) {
    if (stage_prof_pending_.empty()) return;
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    Q4_CHECK(cudaStreamSynchronize(aux_stream_));
    if (dflash_precommit_in_flight_ || dflash_rollback_in_flight_) {
        Q4_CHECK(cudaStreamSynchronize(dflash_precommit_stream_));
        dflash_precommit_in_flight_ = false;
        dflash_rollback_in_flight_ = false;
    }
    for (const auto& sp : stage_prof_pending_) {
        const float ms = stage_prof_events_[sp.end_idx].elapsed_ms(stage_prof_events_[sp.start_idx]);
        const double us = static_cast<double>(ms) * 1000.0;
        const size_t sidx = static_cast<size_t>(sp.id);
        auto& e = stage_prof_report_.stages[sidx];
        if (e.calls == 0 || us < e.min_us) e.min_us = us;
        if (us > e.max_us) e.max_us = us;
        e.total_us += us;
        ++e.calls;
        const bool is_sub = (sp.id == StageProfileId::GdnConv ||
                             sp.id == StageProfileId::GdnRecurrent ||
                             sp.id == StageProfileId::QsaPrepare ||
                             sp.id == StageProfileId::QsaIndex ||
                             sp.id == StageProfileId::QsaAttn ||
                             sp.id == StageProfileId::QsaOProj ||
                             sp.id == StageProfileId::HostSync);
        if (!is_sub) {
            stage_prof_report_.total_measured_us += us;
        }
    }
    if (count_step) {
        ++stage_prof_report_.profiled_steps;
    }
    stage_prof_pending_.clear();
    stage_prof_next_evt_ = 0;
}

void Q4Engine::run_decode_bucket_eager_profiled(size_t bucket_size,
                                                bool greedy,
                                                int active_batch_size,
                                                const float* host_temperatures,
                                                const int32_t* host_top_ks,
                                                const float* host_top_ps,
                                                const double* host_uniform_us) {
    GraphBucketBuffers* buf = find_bucket_mut(bucket_size);
    if (buf == nullptr) {
        throw std::invalid_argument("run_decode_bucket_eager_profiled: bucket not configured");
    }
    dflash_wait_precommit_if_needed();
    const int eff_active = (active_batch_size > 0 && static_cast<size_t>(active_batch_size) <= bucket_size)
                               ? active_batch_size
                               : static_cast<int>(bucket_size);

    EngineForwardInputs in{};
    in.token_ids = buf->token_ids;
    in.positions = buf->positions;
    in.positions_i32 = buf->positions_i32;
    in.seq_ids = buf->seq_ids;
    in.state_indices = buf->state_indices;
    in.cu_seqlens_q = buf->cu_seqlens_q;
    in.seq_lens = buf->seq_lens;
    in.visible_blocks = buf->visible_blocks;
    in.block_table = buf->block_table;
    in.has_initial_states = buf->has_initial_states;
    in.num_seqs = static_cast<int>(bucket_size);
    in.total_tokens = static_cast<int>(bucket_size);
    in.max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    in.max_visible_blocks = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));
    in.sampling.greedy = greedy;
    in.sampling.temperature = greedy ? 0.0f : 1.0f;

    auto scope = arena_.scope();
    EngineForwardOutputs out{};
    if (dflash_runtime_ready() && bucket_size <= 16u && dflash_decode_fallback_aux_buf_ != nullptr) {
        out.out_dflash_aux = dflash_decode_fallback_aux_buf_;
        out.dflash_aux_row_offset = 0;
    }

    if (greedy) {
        static const int env_lm_argmax_cap = []() {
            const char* v = std::getenv("Q4_LM_ARGMAX_MAX_M");
            return (v && v[0]) ? std::atoi(v) : 64;
        }();
        out.out_token_ids = buf->out_token_ids;
        out.out_logits = (bucket_size <= static_cast<size_t>(env_lm_argmax_cap)) ? nullptr : buf->out_logits;
        run_forward_impl(in, out, /*is_decode=*/true, /*in_graph_capture=*/false);
    } else {
        if (host_temperatures == nullptr || host_top_ks == nullptr ||
            host_top_ps == nullptr || host_uniform_us == nullptr) {
            throw std::invalid_argument(
                "run_decode_bucket_eager_profiled: null stochastic sampling parameter array");
        }
        bool needs_radix = false;
        int max_k = 1;
        for (int i = 0; i < eff_active; ++i) {
            if (host_temperatures[i] > 0.0f) {
                if (host_top_ks[i] <= 0 || host_top_ks[i] > 64) {
                    needs_radix = true;
                } else if (host_top_ks[i] > max_k) {
                    max_k = host_top_ks[i];
                }
            }
        }
        const bool use_topk = !needs_radix && bucket_size <= static_cast<size_t>(kLmHeadMaxBatchM);
        out.out_token_ids = nullptr;
        if (use_topk) {
            float* topk_vals = arena_.alloc<float>(bucket_size * static_cast<size_t>(max_k));
            int32_t* topk_ids = arena_.alloc<int32_t>(bucket_size * static_cast<size_t>(max_k));
            out.out_topk_vals = topk_vals;
            out.out_topk_ids = topk_ids;
            out.topk_k = max_k;
            run_forward_impl(in, out, /*is_decode=*/true, /*in_graph_capture=*/false);
            bool staged_radix = false;
            stage_stochastic_sampling_params(eff_active, /*draft_len=*/0,
                                             host_temperatures, host_top_ks, host_top_ps,
                                             nullptr, host_uniform_us, staged_radix);
            launch_sample_from_topk_f32_batched(
                topk_vals, topk_ids, buf->out_token_ids,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_, samp_u_sample_dev_,
                eff_active, max_k, static_cast<int>(kVocab), primary_stream_);
        } else {
            q4::BF16* logits = buf->out_logits != nullptr
                                   ? buf->out_logits
                                   : arena_.alloc<q4::BF16>(bucket_size * kVocab);
            out.out_logits = logits;
            run_forward_impl(in, out, /*is_decode=*/true, /*in_graph_capture=*/false);
            stage_stochastic_sampling_params(eff_active, /*draft_len=*/0,
                                             host_temperatures, host_top_ks, host_top_ps,
                                             nullptr, host_uniform_us, needs_radix);
            const size_t samp_ws_bytes = estimate_batched_sampler_workspace_bytes(
                static_cast<size_t>(eff_active), kVocab, needs_radix);
            void* samp_ws = arena_.alloc_bytes(samp_ws_bytes, kArenaAlignment);
            launch_sample_bf16_batched(
                logits, buf->out_token_ids,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_, samp_u_sample_dev_,
                eff_active, static_cast<int>(kVocab),
                samp_ws, samp_ws_bytes, primary_stream_, needs_radix);
        }
    }
    if (__builtin_expect(enable_stage_profile_, 0)) {
        stage_prof_flush_events(/*count_step=*/true);
    }
}

void Q4Engine::synchronize() const {
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    Q4_CHECK(cudaStreamSynchronize(aux_stream_));
    Q4_CHECK(cudaStreamSynchronize(dflash_precommit_stream_));
}


#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
