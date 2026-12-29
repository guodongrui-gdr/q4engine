#include "engine/models/muse/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/core/cuda_graph_cache.hpp"
#include "engine/core/cuda_raii.hpp"
#include "engine/ops/nvfp4_gemm.hpp"
#include "engine/ops/paged_gqa_attn.hpp"
#include "engine/ops/sampler.hpp"
#include "engine/models/muse/dflash2.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

namespace detail {
namespace {
thread_local int32_t g_muse_mixed_prefill_max_kv_len_hint = 0;
} // namespace

void set_muse_mixed_prefill_max_kv_len_hint(int32_t max_kv_len) noexcept {
    g_muse_mixed_prefill_max_kv_len_hint = max_kv_len;
}

int32_t take_muse_mixed_prefill_max_kv_len_hint() noexcept {
    const int32_t v = g_muse_mixed_prefill_max_kv_len_hint;
    g_muse_mixed_prefill_max_kv_len_hint = 0;
    return v;
}
} // namespace detail

// ============================================================================
// Pure-CPU Helpers, Memory Planner, Stage Profiler Formatting & Verifiers
// ============================================================================

size_t muse_resolve_w4a4_min_m(size_t fallback) noexcept {
    const char* p = std::getenv("Q4_MUSE_W4A4_MIN_M");
    if (!p || !*p) return fallback;
    size_t m = 0;
    for (; *p; ++p) {
        if (*p < '0' || *p > '9') return fallback;
        m = 10u * m + static_cast<size_t>(*p - '0');
        if (m > 4096u) return fallback;
    }
    return m > 0u ? m : fallback;
}

std::vector<size_t> effective_muse_cuda_graph_buckets(const MuseEngineConfig& cfg) {
    std::vector<size_t> out;
    out.reserve(cfg.cuda_graph_buckets.size());
    for (size_t b : cfg.cuda_graph_buckets) {
        if (b >= 1u && b <= cfg.max_batch_size) {
            out.push_back(b);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

const char* muse_stage_profile_name(MuseStageProfileId id) noexcept {
    switch (id) {
        case MuseStageProfileId::Embed: return "Embed";
        case MuseStageProfileId::Norm: return "Norm";
        case MuseStageProfileId::QKVGate: return "QKVGate";
        case MuseStageProfileId::AttnLocal: return "AttnLocal";
        case MuseStageProfileId::AttnGlobal: return "AttnGlobal";
        case MuseStageProfileId::OProj: return "OProj";
        case MuseStageProfileId::GateUpSwiGLU: return "GateUpSwiGLU";
        case MuseStageProfileId::Down: return "Down";
        case MuseStageProfileId::LmHead: return "LmHead";
        case MuseStageProfileId::DFlashDraft: return "DFlashDraft";
        case MuseStageProfileId::Verify: return "Verify";
        case MuseStageProfileId::HostSync: return "HostSync";
        case MuseStageProfileId::Count: break;
    }
    return "Unknown";
}

std::string format_muse_stage_profile_text(const MuseStageProfileReport& rep) {
    return format_stage_profile_text(
        rep.profiled_steps,
        rep.total_measured_us,
        rep.stages,
        StageProfileTextOptions{"Muse Stage Profile", /*tabular=*/false, 0u});
}

std::string format_muse_stage_profile_json(const MuseStageProfileReport& rep) {
    return format_stage_profile_json(
        rep.enabled,
        rep.profiled_steps,
        rep.total_measured_us,
        rep.stages,
        StageProfileJsonOptions{
            /*stages_as_object=*/true,
            /*include_per_step_us=*/false,
            /*skip_zero_calls=*/false});
}

namespace {

inline constexpr size_t kMuseW4A16WorkspaceBytes = size_t{64} << 20; // 64 MiB (full B8tile 8+56 MiB peak)

size_t compute_muse_min_scratch_bytes(size_t max_tokens, size_t max_batch) noexcept {
    const size_t M = std::max<size_t>(max_tokens, 16u);
    const size_t B = std::max<size_t>(max_batch, 1u);
    // Live activation buffers needed simultaneously in the temporary memory pool:
    //   x_hidden     [M, 6656] BF16
    //   norm_buf     [M, 6656] BF16
    //   proj_out_buf [M, 6656] BF16
    //   qkvg_buf     [M, 8704] BF16  (or gate_up_buf [M, 39936] BF16 — overlapped via pool scope!)
    //   q_buf        [M, 4096] BF16  (or mlp_mid_buf [M, 19968] BF16)
    //   attn_out_buf [M, 4096] BF16
    //   emit_buf     [B * 16, 6656] BF16
    //   tok_swa_slots[M] int32
    //   split_k_ws   (decode/verify GQA Split-K workspace, max_m = max(B, 8*16)=128, split_k=64)
    //   w4a4_ws      (A_fp4 + A_sf + A_gscale + 64 MiB workspace)
    //   lm_head_ws   (fused greedy/top-k workspace)
    //   sampler_ws   (single-row full-vocab radix sampler workspace for penalty fallback)
    auto a256 = [](size_t n) noexcept -> size_t { return (n + 255u) & ~size_t{255u}; };

    const size_t persistent_step =
        a256(M * kMuseHiddenSize * 2u) * 3u +        // x_hidden, norm_buf, proj_out_buf
        a256(M * sizeof(int32_t)) +                  // tok_swa_slots
        a256(std::max<size_t>(B * 16u, 128u) * kMuseHiddenSize * 2u); // emit_buf

    // Attention branch peak vs MLP branch peak (scoped inside each layer):
    const size_t attn_branch =
        a256(M * kMuseQkvGateDim * 2u) +             // qkvg_buf [M, 8704]
        a256(M * kMuseQDim * 2u) * 2u +              // q_buf + attn_out_buf
        a256(size_t{128} * kMuseNumQHeads * 64u * (kMuseHeadDim + 2u) * sizeof(float)) + // split-K ws (~136 MiB max)
        kMuseW4A16WorkspaceBytes;                    // 64 MiB W4A16 B8tile / Split-K GEMM workspace

    const size_t mlp_w4a4_a =
        a256(M * (kMuseIntermediateSize / 2u)) +
        a256(((M + 127u) / 128u) * 128u * (((kMuseIntermediateSize / 16u) + 3u) / 4u) * 4u) +
        a256(M * sizeof(float) + 256u) +
        kMuseW4A16WorkspaceBytes;                    // 64 MiB cublasLt / W4A16 workspace
    const size_t mlp_branch =
        a256(M * kMuseGateUpDim * 2u) +              // gate_up_buf [M, 39936]
        a256(M * kMuseIntermediateSize * 2u) +       // mlp_mid_buf [M, 19968]
        mlp_w4a4_a;

    const size_t lm_head_and_sampler =
        a256(size_t{128} * 752u * 64u * (sizeof(float) + sizeof(int32_t))) + // top-64 ws
        (size_t{8} << 20);                           // sampler radix ws

    const size_t peak = persistent_step + std::max({attn_branch, mlp_branch, lm_head_and_sampler});
    return std::max(kMuseDefaultScratchBytes, a256(peak + (size_t{16} << 20)));
}

} // namespace

MuseEngineMemoryPlan plan_muse_engine_memory(const MuseEngineConfig& cfg) {
    MuseEngineMemoryPlan p{};
    p.vram_capacity_bytes = cfg.vram_capacity_bytes > 0 ? cfg.vram_capacity_bytes : kMuseSm120VramBytes;
    p.global_kv_dtype = cfg.global_kv_dtype;

    MuseLoadOptions lo{};
    lo.swizzle_mode = cfg.use_w4a4_mlp ? MuseScaleSwizzleMode::AllLinear : MuseScaleSwizzleMode::None;
    const MuseWeightBudget wb = calculate_muse_weight_budget(lo);
    p.weight_vram_bytes = wb.nvfp4_data_aligned_bytes + wb.fp8_scale_linear_aligned_bytes +
                          wb.bf16_aligned_bytes + wb.fp32_meta_aligned_bytes;
    p.weights_total_vram_bytes = wb.total_vram_weights_bytes();

    p.max_kv_pages = std::max<size_t>(cfg.max_kv_pages, 2u);
    p.kv_page_bytes = muse_global_kv_page_bytes(cfg.global_kv_dtype);
    p.global_kv_pool_bytes = p.max_kv_pages * p.kv_page_bytes;

    p.max_swa_slots = std::max<size_t>(cfg.max_swa_slots, cfg.max_batch_size + 2u);
    p.swa_slot_bytes = kMuseSwaSlotBytes;
    p.swa_ring_pool_bytes = p.max_swa_slots * p.swa_slot_bytes;

    p.min_scratch_bytes = compute_muse_min_scratch_bytes(cfg.max_batched_tokens, cfg.max_batch_size);
    p.scratch_arena_bytes = (cfg.scratch_bytes > 0)
                                ? std::max(cfg.scratch_bytes, p.min_scratch_bytes)
                                : p.min_scratch_bytes;

    if (cfg.enable_cuda_graphs) {
        const auto buckets = effective_muse_cuda_graph_buckets(cfg);
        p.cuda_graph_io_bytes =
            (cfg.max_batch_size * p.max_kv_pages * sizeof(int32_t)) + (size_t{4} << 20);
        p.cuda_graph_driver_overhead_bytes = buckets.size() * (size_t{8} << 20);
        p.cuda_graphs_total_bytes = p.cuda_graph_io_bytes + p.cuda_graph_driver_overhead_bytes;
    }

    if (cfg.dflash_enabled()) {
        const MuseDFlash2WeightBudget dfb = calculate_muse_dflash2_weight_budget(lo);
        p.dflash_weights_bytes = dfb.total_vram_weights_bytes();
        // 5 layers * 2 * 2048 * 8 * 128 * 2B = 40 MiB per SWA slot.
        constexpr size_t kDfSlotBytes = size_t{5} * 2u * 2048u * 8u * 128u * 2u;
        p.dflash_kv_cache_bytes = p.max_swa_slots * kDfSlotBytes;
        // Account for fixed verify I/O buffer + captured_hidden conservatively (even in eager mode).
        const size_t V = kMuseDFlashMaxVerifyBatch;
        const size_t T = V * std::clamp<size_t>(cfg.dflash_block_size, 2u, kMuseDFlashMaxBlockSize);
        const size_t G = T - V;
        const size_t words = V * (static_cast<size_t>(kMuseW2Columns) + kMuseMaxPagesPerSeq + 11u) + 1u +
                             T * (4u + 2u * 64u) + G * (2u + 2u * kMuseDFlashSelectorTopK);
        p.dflash_workspace_bytes = (size_t{256} << 20) +
                                   words * sizeof(int32_t) +
                                   (3u * G + T) * sizeof(double) +
                                   V * sizeof(MuseDFlashVerifySeqOutput) +
                                   T * kMuseDFlashTargetAuxDim * sizeof(uint16_t);
        p.dflash_total_vram_bytes =
            p.dflash_weights_bytes + p.dflash_kv_cache_bytes + p.dflash_workspace_bytes;
    }

    p.total_vram_bytes = p.weights_total_vram_bytes +
                         p.global_kv_pool_bytes +
                         p.swa_ring_pool_bytes +
                         p.scratch_arena_bytes +
                         p.cuda_graphs_total_bytes +
                         p.dflash_total_vram_bytes;

    p.fits_vram = p.total_vram_bytes <= p.vram_capacity_bytes;
    if (p.total_vram_bytes <= p.vram_capacity_bytes) {
        p.headroom_bytes = static_cast<int64_t>(p.vram_capacity_bytes - p.total_vram_bytes);
    } else {
        p.headroom_bytes = -static_cast<int64_t>(p.total_vram_bytes - p.vram_capacity_bytes);
    }

    p.supports_128k_single_seq = p.max_kv_pages >= p.pages_for_128k_single_seq;
    p.supports_1m_single_seq = p.max_kv_pages >= p.pages_for_1m_single_seq;
    return p;
}

MuseKvAutoSizeResult resolve_muse_auto_kv_pages(
    const MuseEngineConfig& cfg,
    size_t device_total_vram_bytes,
    size_t device_free_vram_bytes,
    double gpu_memory_utilization,
    bool explicit_kv_cap,
    size_t runtime_reserve_bytes) {
    MuseKvAutoSizeResult res{};
    res.device_total_vram_bytes = device_total_vram_bytes;
    res.device_free_vram_bytes = device_free_vram_bytes;
    res.per_page_bytes = muse_global_kv_page_bytes(cfg.global_kv_dtype);

    if (!std::isfinite(gpu_memory_utilization) ||
        gpu_memory_utilization < 0.10 ||
        gpu_memory_utilization > 0.98) {
        res.error = "gpu_memory_utilization must be in [0.10, 0.98]";
        return res;
    }

    MuseEngineConfig probe = cfg;
    probe.max_kv_pages = 2u;
    const MuseEngineMemoryPlan base_plan = plan_muse_engine_memory(probe);
    const size_t fixed_non_kv =
        base_plan.total_vram_bytes - base_plan.global_kv_pool_bytes;
    res.fixed_non_kv_bytes = fixed_non_kv;

    const size_t target_total = static_cast<size_t>(
        static_cast<double>(device_total_vram_bytes) * gpu_memory_utilization);
    const size_t other_used =
        device_total_vram_bytes > device_free_vram_bytes
            ? (device_total_vram_bytes - device_free_vram_bytes)
            : 0u;
    const size_t cap_by_util =
        target_total > (other_used + runtime_reserve_bytes)
            ? (target_total - other_used - runtime_reserve_bytes)
            : 0u;
    const size_t cap_by_free =
        device_free_vram_bytes > runtime_reserve_bytes
            ? (device_free_vram_bytes - runtime_reserve_bytes)
            : 0u;
    const size_t budget = std::min(cap_by_util, cap_by_free);

    if (budget <= fixed_non_kv || res.per_page_bytes == 0) {
        res.error = "insufficient VRAM headroom for Muse auto KV cache sizing";
        return res;
    }

    size_t pages = (budget - fixed_non_kv) / res.per_page_bytes;
    if (explicit_kv_cap && cfg.max_kv_pages > 0 && pages > cfg.max_kv_pages) {
        pages = cfg.max_kv_pages;
        res.capped_by_explicit = true;
    }
    if (pages < 2u) {
        res.error = "auto KV cache sizing yielded < 2 pages";
        return res;
    }
    res.ok = true;
    res.resolved_max_kv_pages = pages;
    res.kv_cache_bytes = pages * res.per_page_bytes;
    return res;
}

MuseDryRunStats dry_run_muse_step(const MuseEngineConfig& cfg,
                                  std::span<const int32_t> prompt_ids,
                                  size_t gen_tokens) {
    MuseDryRunStats st{};
    st.memory_plan = plan_muse_engine_memory(cfg);
    st.prompt_tokens = prompt_ids.size();
    st.gen_tokens = gen_tokens;
    const size_t chunk = std::max<size_t>(cfg.max_batched_tokens, 64u);
    st.prefill_steps = (prompt_ids.size() + chunk - 1u) / chunk;
    st.decode_steps = gen_tokens;
    if (cfg.enable_cuda_graphs) {
        st.cuda_graph_launches = gen_tokens;
        st.eager_launches = st.prefill_steps;
    } else {
        st.cuda_graph_launches = 0;
        st.eager_launches = st.prefill_steps + gen_tokens;
    }
    return st;
}

bool validate_muse_forward_inputs(const MuseForwardInputs& in, std::string* err) {
    auto fail = [&](const char* msg) -> bool {
        if (err != nullptr) *err = msg;
        return false;
    };
    if (in.num_seqs <= 0) return fail("num_seqs must be > 0");
    if (in.total_tokens <= 0) return fail("total_tokens must be > 0");
    if (in.max_pages <= 0) return fail("max_pages must be > 0");
    if (in.token_ids == nullptr) return fail("token_ids must be non-null");
    if (in.positions == nullptr) return fail("positions must be non-null");
    if (in.seq_ids == nullptr) return fail("seq_ids must be non-null");
    if (in.swa_slot_ids == nullptr) return fail("swa_slot_ids must be non-null");
    if (in.seq_lens == nullptr) return fail("seq_lens must be non-null");
    if (in.block_table == nullptr) return fail("block_table must be non-null");
    if (in.num_decode_seqs < 0 || in.num_prefill_seqs < 0) {
        return fail("num_decode_seqs and num_prefill_seqs must be >= 0");
    }
    if (in.num_decode_seqs > 0 && in.num_prefill_seqs > 0) {
        if (in.num_decode_seqs + in.num_prefill_seqs != in.num_seqs) {
            return fail("mixed batch: num_decode_seqs + num_prefill_seqs != num_seqs");
        }
        if (in.prefill_cu_seqlens_q == nullptr) {
            return fail("mixed batch: prefill_cu_seqlens_q must be non-null");
        }
    }
    if (in.max_prefill_q_len != 0) {
        const int prefill_tokens = in.total_tokens - in.num_decode_seqs;
        const int prefill_seqs = in.num_seqs - in.num_decode_seqs;
        if (in.max_prefill_q_len < 0 || in.max_prefill_q_len > prefill_tokens ||
            static_cast<int64_t>(in.max_prefill_q_len) * prefill_seqs < prefill_tokens) {
            return fail("max_prefill_q_len is inconsistent with the packed prefill batch");
        }
    }
    return true;
}

MuseDFlashVerifySeqOutput muse_dflash_verify_stochastic_cpu(
    std::span<const float> target_topk_vals,
    std::span<const int32_t> target_topk_ids,
    std::span<const int32_t> drafts,
    std::span<const int32_t> cand_ids,
    std::span<const float> draft_probs,
    float temperature,
    int32_t top_k,
    float top_p,
    std::span<const double> u_accept,
    std::span<const double> u_sample,
    int k_max) {
    const size_t K = drafts.size();
    const size_t steps = K + 1u;
    if (K == 0 || K > kMuseDFlashMaxDraftLen || k_max <= 0 || k_max > 64 ||
        target_topk_vals.size() < steps * static_cast<size_t>(k_max) ||
        target_topk_ids.size() < steps * static_cast<size_t>(k_max) ||
        u_accept.size() < K || u_sample.size() < steps) {
        throw std::invalid_argument("muse_dflash_verify_stochastic_cpu: invalid shapes");
    }
    const int eff_k = (temperature <= 0.0f)
                          ? 1
                          : ((top_k > 0 && top_k < k_max) ? top_k : k_max);
    const bool has_q = !cand_ids.empty() && !draft_probs.empty();
    if (has_q && (cand_ids.size() < K * kMuseDFlashSelectorTopK ||
                  draft_probs.size() < K * kMuseDFlashSelectorTopK)) {
        throw std::invalid_argument("muse_dflash_verify_stochastic_cpu: invalid q shapes");
    }

    std::array<std::array<float, 64>, kMuseDFlashMaxBlockSize> p_tbl{};
    std::array<std::array<int32_t, 64>, kMuseDFlashMaxBlockSize> id_tbl{};
    std::array<int, kMuseDFlashMaxBlockSize> ak_tbl{};

    for (size_t r = 0; r < steps; ++r) {
        const size_t off = r * static_cast<size_t>(k_max);
        for (int i = 0; i < eff_k; ++i) {
            p_tbl[r][static_cast<size_t>(i)] = target_topk_vals[off + static_cast<size_t>(i)];
            id_tbl[r][static_cast<size_t>(i)] = target_topk_ids[off + static_cast<size_t>(i)];
        }
        if (temperature <= 0.0f || eff_k <= 1) {
            p_tbl[r][0] = 1.0f;
            ak_tbl[r] = 1;
            continue;
        }
        const float inv_t = 1.0f / std::fmax(temperature, 1.0e-5f);
        float max_v = p_tbl[r][0];
        for (int i = 1; i < eff_k; ++i) {
            max_v = std::fmax(max_v, p_tbl[r][static_cast<size_t>(i)]);
        }
        float sum_e = 0.0f;
        for (int i = 0; i < eff_k; ++i) {
            const float e = std::exp((p_tbl[r][static_cast<size_t>(i)] - max_v) * inv_t);
            p_tbl[r][static_cast<size_t>(i)] = e;
            sum_e += e;
        }
        const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (int i = 0; i < eff_k; ++i) {
            p_tbl[r][static_cast<size_t>(i)] *= inv_e;
        }
        int active_k = eff_k;
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            float kept = 0.0f;
            active_k = 0;
            for (int i = 0; i < eff_k; ++i) {
                const float pi = p_tbl[r][static_cast<size_t>(i)];
                if (i == 0 || cum < top_p) {
                    cum += pi;
                    kept += pi;
                    active_k = i + 1;
                } else {
                    p_tbl[r][static_cast<size_t>(i)] = 0.0f;
                }
            }
            const float inv_kept = (kept > 0.0f) ? (1.0f / kept) : 0.0f;
            for (int i = 0; i < active_k; ++i) {
                p_tbl[r][static_cast<size_t>(i)] *= inv_kept;
            }
        }
        ak_tbl[r] = (active_k > 0) ? active_k : 1;
    }

    auto clamp_u01 = [](double u) noexcept -> double {
        if (std::isnan(u) || u < 0.0) return 0.0;
        if (u >= 1.0) return 0.9999999999999999;
        return u;
    };
    auto lookup_p = [&](size_t row, int32_t tok) noexcept -> double {
        const int ak = ak_tbl[row];
        for (int i = 0; i < ak; ++i) {
            if (id_tbl[row][static_cast<size_t>(i)] == tok) {
                return static_cast<double>(p_tbl[row][static_cast<size_t>(i)]);
            }
        }
        return 0.0;
    };
    auto lookup_q = [&](size_t row, int32_t tok) noexcept -> double {
        if (!has_q) {
            return (tok == drafts[row]) ? 1.0 : 0.0;
        }
        const int32_t* c_row = cand_ids.data() + row * kMuseDFlashSelectorTopK;
        const float* q_row = draft_probs.data() + row * kMuseDFlashSelectorTopK;
        for (size_t c = 0; c < kMuseDFlashSelectorTopK; ++c) {
            if (c_row[c] == tok) {
                const float qv = q_row[c];
                return (std::isfinite(qv) && qv > 0.0f && qv <= 1.0f) ? static_cast<double>(qv) : 0.0;
            }
        }
        return 0.0;
    };
    auto residual_mass = [&](size_t row, double scale) noexcept -> double {
        double R = 0.0;
        const int ak = ak_tbl[row];
        for (int i = 0; i < ak; ++i) {
            const double diff = scale * static_cast<double>(p_tbl[row][static_cast<size_t>(i)]) -
                                lookup_q(row, id_tbl[row][static_cast<size_t>(i)]);
            if (diff > 0.0) R += diff;
        }
        return R;
    };
    auto sample_pure_p = [&](size_t row, double u) noexcept -> int32_t {
        const int ak = ak_tbl[row];
        int32_t last_nz = id_tbl[row][0];
        double cdf = 0.0;
        for (int i = 0; i < ak; ++i) {
            const double pi = static_cast<double>(p_tbl[row][static_cast<size_t>(i)]);
            if (pi > 0.0) {
                last_nz = id_tbl[row][static_cast<size_t>(i)];
                cdf += pi;
                if (cdf > u) return last_nz;
            }
        }
        return last_nz;
    };

    // Exact lossless Block Verification (arXiv:2403.10444 Alg. 2) backward pass.
    // Preserves the exact joint target distribution p(x_1..x_{K+1}) with zero bias.
    std::array<double, kMuseDFlashMaxBlockSize> r{};
    r[0] = 1.0;
    for (size_t s = 1; s <= K; ++s) {
        const double ps = lookup_p(s - 1u, drafts[s - 1u]);
        const double qs = lookup_q(s - 1u, drafts[s - 1u]);
        r[s] = (qs > 0.0) ? std::fmin(r[s - 1u] * (ps / qs), 1.0)
                          : ((ps > 0.0) ? r[s - 1u] : 0.0);
    }

    size_t accepted = 0;
    double reject_scale = 1.0;
    double cached_R = -1.0;
    for (size_t s = K; s >= 1u; --s) {
        const double rs = r[s];
        const double coin = clamp_u01(u_accept[s - 1u]);
        if (rs <= 0.0 || coin >= rs) continue;
        if (s == K) {
            accepted = K;
            reject_scale = rs;
            break;
        }
        if (rs >= 1.0) {
            accepted = s;
            reject_scale = 1.0;
            cached_R = -1.0;
            break;
        }
        const double R = residual_mass(s, rs);
        const double accept_prob = (R > 0.0) ? (R / (R + 1.0 - rs)) : 0.0;
        if (coin < accept_prob) {
            accepted = s;
            reject_scale = rs;
            cached_R = R;
            break;
        }
    }

    int32_t emitted = id_tbl[accepted][0];
    const double u_s = clamp_u01(u_sample[accepted]);
    if (accepted == K || temperature <= 0.0f || eff_k <= 1) {
        emitted = sample_pure_p(accepted, u_s);
    } else {
        const double R = (cached_R >= 0.0) ? cached_R : residual_mass(accepted, reject_scale);
        if (R > 1.0e-12) {
            const double thresh = u_s * R;
            const int ak = ak_tbl[accepted];
            int32_t last_nz = id_tbl[accepted][0];
            double cdf = 0.0;
            bool picked = false;
            for (int i = 0; i < ak; ++i) {
                const double w =
                    std::fmax(reject_scale * static_cast<double>(p_tbl[accepted][static_cast<size_t>(i)]) -
                                  lookup_q(accepted, id_tbl[accepted][static_cast<size_t>(i)]),
                              0.0);
                if (w > 0.0) {
                    last_nz = id_tbl[accepted][static_cast<size_t>(i)];
                    cdf += w;
                    if (cdf > thresh) {
                        emitted = last_nz;
                        picked = true;
                        break;
                    }
                }
            }
            if (!picked) emitted = last_nz;
        } else {
            emitted = sample_pure_p(accepted, u_s);
        }
    }

    MuseDFlashVerifySeqOutput out{};
    out.drafted = static_cast<int32_t>(K);
    out.accepted = static_cast<int32_t>(accepted);
    out.rejected = static_cast<int32_t>(K - accepted);
    out.needs_rollback = (accepted < K) ? 1 : 0;
    out.emitted_token = emitted;
    for (size_t i = 0; i < accepted; ++i) {
        out.committed_tokens[i] = drafts[i];
    }
    out.committed_tokens[accepted] = emitted;
    return out;
}

// ============================================================================
// CUDA / SM120 52-Layer MuseEngine Implementation
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

namespace {

// Exact verified Muse Glimmer 1.5 30B NVFP4 math constants (locked by muse-spec #83).
struct MuseVerifiedMath {
    static constexpr float kAttnScale = 0.3420629036f; // 3.87f / sqrtf(128.0f)
    static constexpr float kEmbedScale = 1.0f;
    static constexpr bool kLayerNormUnitOffset = true;   // 4 per-layer norms use (1.0f + w)
    static constexpr bool kFinalNormUnitOffset = false;  // model.language_model.norm uses w (NO +1)
    static constexpr GqaQkNormKind kQkNormKind = GqaQkNormKind::RmsNorm;
    static constexpr GqaGateActivation kGateAct = GqaGateActivation::Sigmoid;
    static constexpr GqaRopeLayout kRopeLayout = GqaRopeLayout::HalfSplit;
};

// Zero-spill tiny utility kernels (STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0).
__global__ void muse_gather_tok_swa_slots_kernel(
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ swa_slot_ids,
    int32_t* __restrict__ out_tok_swa_slots,
    int32_t total_tokens) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_tokens) {
        const int32_t s = seq_ids[idx];
        out_tok_swa_slots[idx] = swa_slot_ids[s];
    }
}

__global__ void muse_gather_emit_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ emit_indices,
    const int32_t* __restrict__ cu_seqlens_q,
    __nv_bfloat16* __restrict__ dst,
    int32_t num_emit,
    int32_t hidden_vec8) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_emit || col >= hidden_vec8) return;
    const int32_t src_row = (emit_indices != nullptr)
                                ? emit_indices[row]
                                : (cu_seqlens_q[row + 1] - 1);
    const uint4* src_v = reinterpret_cast<const uint4*>(
        src + static_cast<size_t>(src_row) * static_cast<size_t>(hidden_vec8) * 8u);
    uint4* dst_v = reinterpret_cast<uint4*>(
        dst + static_cast<size_t>(row) * static_cast<size_t>(hidden_vec8) * 8u);
    dst_v[col] = src_v[col];
}

// Lightweight zero-overhead-when-off CUDA-Event stage micro-profiler
// (reuses CudaStageProfiler + CudaEvent RAII + StageTimingEntry::record()).
using MuseStageProfiler =
    CudaStageProfiler<MuseStageProfileId, &muse_stage_profile_name, 640>;
using MuseStageGuard = MuseStageProfiler::ScopedStage;

enum class MuseForwardMode : uint8_t {
    Prefill = 0,
    Decode = 1,
    Mixed = 2,
    DFlashVerify = 3,
};

static_assert(sizeof(MuseDFlashVerifySeqOutput) == 21u * sizeof(int32_t));
static_assert(kMuseDFlashMaxBlockSize == 16u && kNvfp4LmHeadMaxBatchM >= 128);

// Zero-spill device packer: constructs [anchor, drafts] + positions/seq_ids/cu_seqlens_q on GPU
// and snapshots next_draft_tokens_dev -> draft_tokens_dev so draft_block can reuse next_draft_tokens_dev.
__global__ void muse_pack_verify_kernel(
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ anchors,
    const int32_t* __restrict__ next_drafts,
    int32_t* __restrict__ drafts_snapshot,
    int32_t* __restrict__ tokens,
    int32_t* __restrict__ positions,
    int32_t* __restrict__ ids,
    int32_t* __restrict__ lens,
    int32_t* __restrict__ cu,
    int B,
    int S) {
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    if (b >= B || t >= S) return;
    const int row = b * S + t;
    const int p = starts[b];
    positions[row] = p + t;
    ids[row] = b;
    if (t == 0) {
        tokens[row] = anchors[b];
        lens[b] = p + S;
        cu[b] = row;
        if (b == B - 1) cu[B] = B * S;
    } else {
        const int j = b * (S - 1) + (t - 1);
        const int d = next_drafts[j];
        tokens[row] = d;
        drafts_snapshot[j] = d;
    }
}

// Zero-spill warp-ballot greedy verifier (grid=B, block=32; STACK:0 LOCAL:0 LDL/STL:0).
// Matches muse_dflash_verify_greedy_cpu word-for-word AND computes stop/remaining-bounded
// scatter counts for DFlash2 Draft KV commit + next anchor & prefix for chained draft_block.
__global__ void muse_dflash_verify_greedy_kernel(
    const int32_t* __restrict__ target_tokens_out,
    const int32_t* __restrict__ draft_tokens_in,
    const int32_t* __restrict__ start_pos,
    const int32_t* __restrict__ remaining,
    const int32_t* __restrict__ stop_count,
    const int32_t* __restrict__ stops,
    MuseDFlashVerifySeqOutput* __restrict__ out_verify,
    int32_t* __restrict__ next_anchor,
    int32_t* __restrict__ scatter_count,
    int32_t* __restrict__ draft_prefix,
    int S) {
    constexpr unsigned full = 0xffffffffu;
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const int K = S - 1;
    const int y = (t < S) ? target_tokens_out[b * S + t] : 0;
    const bool miss = (t < K) && (y != draft_tokens_in[b * K + t]);
    const unsigned diff = __ballot_sync(full, miss);
    const int a = __ffs(static_cast<int>(diff | (1u << K))) - 1;
    const int bonus = __shfl_sync(full, y, a);
    bool stop = false;
    if (t <= a) {
        const int n = stop_count[b];
        #pragma unroll 1
        for (int i = 0; i < n; ++i) {
            stop |= (y == stops[b * kMuseW2Stops + i]);
        }
    }
    const unsigned hits = __ballot_sync(full, stop);
    MuseDFlashVerifySeqOutput* o = out_verify + b;
    if (t < 16) {
        o->committed_tokens[t] = (t <= a) ? y : 0;
    }
    if (t == 0) {
        const int p = start_pos[b];
        const int rem = remaining[b];
        const bool is_pad = (rem <= 0);
        const int first = __ffs(static_cast<int>(hits | (1u << a)));
        const int emitted = is_pad ? 0 : min(first, rem);
        const int count = is_pad ? 0 : (1 + min(a, emitted));
        o->drafted = K;
        o->accepted = a;
        o->rejected = K - a;
        o->needs_rollback = (a < K) ? 1 : 0;
        o->emitted_token = bonus;
        next_anchor[b] = is_pad ? 0 : bonus;
        scatter_count[b] = count;
        draft_prefix[b] = is_pad ? 0 : min(p + count, static_cast<int>(kMuseMaxContextTokens) - S);
    }
}

// Zero-spill lossless stochastic Block Verification kernel (arXiv:2403.10444 Alg. 2)
// Grid: B (<= 8), Block: 256 (8 warps striding S <= 16 steps in parallel).
// Bit-for-bit identical to muse_dflash_verify_stochastic_cpu, zero local arrays
// (STACK:0 LOCAL:0 LDL/STL:0 STG.E.EF:0 TF32:0), enabling 1-graph zero-sync stochastic DFlash2!
__global__ __launch_bounds__(256, 4) void muse_dflash_verify_stochastic_kernel(
    const float* __restrict__ topk_vals,       // [B, S, k_max]
    const int32_t* __restrict__ topk_ids,      // [B, S, k_max]
    const int32_t* __restrict__ draft_tokens,  // [B, K]
    const int32_t* __restrict__ cand_ids,      // [B, K, 16]
    const float* __restrict__ draft_probs,     // [B, K, 16]
    const float* __restrict__ temperatures,    // [B]
    const int32_t* __restrict__ top_ks,        // [B]
    const float* __restrict__ target_top_ps,   // [B]
    const double* __restrict__ u_accept,       // [B, K]
    const double* __restrict__ u_sample,       // [B, S]
    const int32_t* __restrict__ start_pos,     // [B]
    const int32_t* __restrict__ remaining,     // [B]
    const int32_t* __restrict__ stop_count,    // [B]
    const int32_t* __restrict__ stops,         // [B, kMuseW2Stops]
    MuseDFlashVerifySeqOutput* __restrict__ out_verify,
    int32_t* __restrict__ next_anchor,
    int32_t* __restrict__ scatter_count,
    int32_t* __restrict__ draft_prefix,
    int S,
    int k_max) {
    __shared__ float s_p[kMuseDFlashMaxBlockSize][64];
    __shared__ int32_t s_id[kMuseDFlashMaxBlockSize][64];
    __shared__ int32_t s_ak[kMuseDFlashMaxBlockSize];
    __shared__ double s_r[kMuseDFlashMaxBlockSize + 1];

    const int b = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int K = S - 1;
    const float temp = temperatures[b];
    const int raw_tk = top_ks[b];
    const float top_p = target_top_ps[b];
    const int eff_k = (temp <= 0.0f) ? 1 : ((raw_tk > 0 && raw_tk < k_max) ? raw_tk : k_max);

    // Step 1 (第一步): 8 warps normalize all S <= 16 target top-K rows in parallel (2 steps/warp).
    for (int step = warp; step < S; step += 8) {
        const size_t off = (static_cast<size_t>(b) * static_cast<size_t>(S) +
                            static_cast<size_t>(step)) *
                           static_cast<size_t>(k_max);
        for (int i = lane; i < eff_k; i += 32) {
            s_p[step][i] = topk_vals[off + static_cast<size_t>(i)];
            s_id[step][i] = topk_ids[off + static_cast<size_t>(i)];
        }
        __syncwarp();
        if (lane == 0) {
            if (temp <= 0.0f || eff_k <= 1) {
                s_p[step][0] = 1.0f;
                s_ak[step] = 1;
            } else {
                const float inv_t = 1.0f / fmaxf(temp, 1.0e-5f);
                float max_v = s_p[step][0];
                for (int i = 1; i < eff_k; ++i) {
                    max_v = fmaxf(max_v, s_p[step][i]);
                }
                float sum_e = 0.0f;
                for (int i = 0; i < eff_k; ++i) {
                    const float e = expf((s_p[step][i] - max_v) * inv_t);
                    s_p[step][i] = e;
                    sum_e += e;
                }
                const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                for (int i = 0; i < eff_k; ++i) {
                    s_p[step][i] *= inv_e;
                }
                int active_k = eff_k;
                if (top_p > 0.0f && top_p < 1.0f) {
                    float cum = 0.0f;
                    float kept = 0.0f;
                    active_k = 0;
                    for (int i = 0; i < eff_k; ++i) {
                        const float pi = s_p[step][i];
                        if (i == 0 || cum < top_p) {
                            cum += pi;
                            kept += pi;
                            active_k = i + 1;
                        } else {
                            s_p[step][i] = 0.0f;
                        }
                    }
                    const float inv_kept = (kept > 0.0f) ? (1.0f / kept) : 0.0f;
                    for (int i = 0; i < active_k; ++i) {
                        s_p[step][i] *= inv_kept;
                    }
                }
                s_ak[step] = (active_k > 0) ? active_k : 1;
            }
        }
    }
    __syncthreads();

    // Step 2 (第二步): Thread 0 runs exact FP64 Block Verification (matches CPU oracle bit-for-bit).
    if (threadIdx.x == 0) {
        const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * static_cast<size_t>(K);
        const int32_t* c_base =
            cand_ids + static_cast<size_t>(b) * static_cast<size_t>(K) * kMuseDFlashSelectorTopK;
        const float* q_base =
            draft_probs + static_cast<size_t>(b) * static_cast<size_t>(K) * kMuseDFlashSelectorTopK;

        auto clamp_u01 = [](double u) -> double {
            if (isnan(u) || u < 0.0) return 0.0;
            if (u >= 1.0) return 0.9999999999999999;
            return u;
        };
        auto lookup_p = [&](int row, int32_t tok) -> double {
            const int ak = s_ak[row];
            for (int i = 0; i < ak; ++i) {
                if (s_id[row][i] == tok) return static_cast<double>(s_p[row][i]);
            }
            return 0.0;
        };
        auto lookup_q = [&](int row, int32_t tok) -> double {
            if (cand_ids == nullptr || draft_probs == nullptr) {
                return (tok == d_row[row]) ? 1.0 : 0.0;
            }
            const int32_t* c_row = c_base + static_cast<size_t>(row) * kMuseDFlashSelectorTopK;
            const float* q_row = q_base + static_cast<size_t>(row) * kMuseDFlashSelectorTopK;
            for (int c = 0; c < static_cast<int>(kMuseDFlashSelectorTopK); ++c) {
                if (c_row[c] == tok) {
                    const float qv = q_row[c];
                    return (isfinite(qv) && qv > 0.0f && qv <= 1.0f) ? static_cast<double>(qv) : 0.0;
                }
            }
            return 0.0;
        };
        auto residual_mass = [&](int row, double scale) -> double {
            double R = 0.0;
            const int ak = s_ak[row];
            for (int i = 0; i < ak; ++i) {
                const double diff = scale * static_cast<double>(s_p[row][i]) -
                                    lookup_q(row, s_id[row][i]);
                if (diff > 0.0) R += diff;
            }
            return R;
        };
        auto sample_pure_p = [&](int row, double u) -> int32_t {
            const int ak = s_ak[row];
            int32_t last_nz = s_id[row][0];
            double cdf = 0.0;
            for (int i = 0; i < ak; ++i) {
                const double pi = static_cast<double>(s_p[row][i]);
                if (pi > 0.0) {
                    last_nz = s_id[row][i];
                    cdf += pi;
                    if (cdf > u) return last_nz;
                }
            }
            return last_nz;
        };

        int accepted = 0;
        int32_t emitted_tok = s_id[0][0];

        if (temp <= 0.0f || eff_k <= 1) {
            // Greedy lane inside a mixed batch: exact greedy match against top-1 target ID.
            while (accepted < K && d_row[accepted] == s_id[accepted][0]) {
                ++accepted;
            }
            emitted_tok = s_id[accepted][0];
        } else {
            s_r[0] = 1.0;
            for (int s = 1; s <= K; ++s) {
                const double ps = lookup_p(s - 1, d_row[s - 1]);
                const double qs = lookup_q(s - 1, d_row[s - 1]);
                s_r[s] = (qs > 0.0) ? fmin(s_r[s - 1] * (ps / qs), 1.0)
                                    : ((ps > 0.0) ? s_r[s - 1] : 0.0);
            }

            double reject_scale = 1.0;
            double cached_R = -1.0;
            const double* ua_row = u_accept + static_cast<size_t>(b) * static_cast<size_t>(K);
            for (int s = K; s >= 1; --s) {
                const double rs = s_r[s];
                const double coin = clamp_u01(ua_row[s - 1]);
                if (rs <= 0.0 || coin >= rs) continue;
                if (s == K) {
                    accepted = K;
                    reject_scale = rs;
                    break;
                }
                if (rs >= 1.0) {
                    accepted = s;
                    reject_scale = 1.0;
                    cached_R = -1.0;
                    break;
                }
                const double R = residual_mass(s, rs);
                const double accept_prob = (R > 0.0) ? (R / (R + 1.0 - rs)) : 0.0;
                if (coin < accept_prob) {
                    accepted = s;
                    reject_scale = rs;
                    cached_R = R;
                    break;
                }
            }

            const double u_s =
                clamp_u01(u_sample[static_cast<size_t>(b) * static_cast<size_t>(S) +
                                   static_cast<size_t>(accepted)]);
            if (accepted == K) {
                emitted_tok = sample_pure_p(accepted, u_s);
            } else {
                const double R = (cached_R >= 0.0) ? cached_R : residual_mass(accepted, reject_scale);
                if (R > 1.0e-12) {
                    const double thresh = u_s * R;
                    const int ak = s_ak[accepted];
                    int32_t last_nz = s_id[accepted][0];
                    double cdf = 0.0;
                    bool picked = false;
                    for (int i = 0; i < ak; ++i) {
                        const double w =
                            fmax(reject_scale * static_cast<double>(s_p[accepted][i]) -
                                     lookup_q(accepted, s_id[accepted][i]),
                                 0.0);
                        if (w > 0.0) {
                            last_nz = s_id[accepted][i];
                            cdf += w;
                            if (cdf > thresh) {
                                emitted_tok = last_nz;
                                picked = true;
                                break;
                            }
                        }
                    }
                    if (!picked) emitted_tok = last_nz;
                } else {
                    emitted_tok = sample_pure_p(accepted, u_s);
                }
            }
        }

        // Write MuseDFlashVerifySeqOutput + stop/remaining-bounded scatter controls.
        MuseDFlashVerifySeqOutput* o = out_verify + b;
        o->drafted = K;
        o->accepted = accepted;
        o->rejected = K - accepted;
        o->needs_rollback = (accepted < K) ? 1 : 0;
        o->emitted_token = emitted_tok;

        const int n_stops = stop_count[b];
        const int32_t* stop_row = stops + static_cast<size_t>(b) * static_cast<size_t>(kMuseW2Stops);
        int first_stop_plus_1 = accepted + 1;
        for (int t = 0; t < static_cast<int>(kMuseDFlashMaxBlockSize); ++t) {
            if (t <= accepted) {
                const int32_t tok = (t < accepted) ? d_row[t] : emitted_tok;
                o->committed_tokens[t] = tok;
                if (first_stop_plus_1 > t + 1) {
                    for (int i = 0; i < n_stops; ++i) {
                        if (tok == stop_row[i]) {
                            first_stop_plus_1 = t + 1;
                            break;
                        }
                    }
                }
            } else {
                o->committed_tokens[t] = 0;
            }
        }

        const int p = start_pos[b];
        const int rem = remaining[b];
        const bool is_pad = (rem <= 0);
        const int emitted = is_pad ? 0 : min(first_stop_plus_1, rem);
        const int count = is_pad ? 0 : (1 + min(accepted, emitted));
        next_anchor[b] = is_pad ? 0 : emitted_tok;
        scatter_count[b] = count;
        draft_prefix[b] = is_pad ? 0 : min(p + count, static_cast<int>(kMuseMaxContextTokens) - S);
    }
}

// Zero-spill single-CTA in-place draft slot compactor (grid=1, block=256).
// Permutes resident next_draft_tokens (and optionally next_cand_ids + next_draft_probs)
// from old lane indices packed in src_lanes_packed (4 bits per dst lane in [0..7])
// into [0..new_batch-1] to reuse the draft when a bucket shrinks.
__global__ __launch_bounds__(256) void muse_compact_dflash_drafts_kernel(
    int32_t* __restrict__ draft_tokens,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ draft_probs,
    uint32_t src_lanes_packed,
    int32_t new_batch,
    int32_t K,
    int32_t copy_stoch) {
    __shared__ int32_t s_tok[kMuseDFlashMaxVerifyBatch * kMuseDFlashMaxDraftLen];
    __shared__ int32_t s_cid[kMuseDFlashMaxVerifyBatch * kMuseDFlashMaxDraftLen * kMuseDFlashSelectorTopK];
    __shared__ float s_prob[kMuseDFlashMaxVerifyBatch * kMuseDFlashMaxDraftLen * kMuseDFlashSelectorTopK];

    const int tid = threadIdx.x;
    const int n_tok = new_batch * K;
    for (int i = tid; i < n_tok; i += 256) {
        const int dst_b = i / K;
        const int k = i - dst_b * K;
        const int src_b = static_cast<int>((src_lanes_packed >> (dst_b * 4)) & 0xFu);
        s_tok[i] = (src_b < static_cast<int>(kMuseDFlashMaxVerifyBatch))
                       ? draft_tokens[src_b * K + k]
                       : 0;
    }
    const int n_cand = copy_stoch ? (n_tok * static_cast<int>(kMuseDFlashSelectorTopK)) : 0;
    for (int i = tid; i < n_cand; i += 256) {
        const int tok_idx = i >> 4;
        const int c = i & 15;
        const int dst_b = tok_idx / K;
        const int k = tok_idx - dst_b * K;
        const int src_b = static_cast<int>((src_lanes_packed >> (dst_b * 4)) & 0xFu);
        if (src_b < static_cast<int>(kMuseDFlashMaxVerifyBatch)) {
            const int src_off = (src_b * K + k) * static_cast<int>(kMuseDFlashSelectorTopK) + c;
            s_cid[i] = cand_ids[src_off];
            s_prob[i] = draft_probs[src_off];
        } else {
            s_cid[i] = 0;
            s_prob[i] = 0.0f;
        }
    }
    __syncthreads();
    for (int i = tid; i < n_tok; i += 256) {
        draft_tokens[i] = s_tok[i];
    }
    for (int i = tid; i < n_cand; i += 256) {
        cand_ids[i] = s_cid[i];
        draft_probs[i] = s_prob[i];
    }
}

} // namespace

struct MuseEngine::Impl {
    MuseEngineConfig cfg;
    MuseEngineMemoryPlan plan;
    ColdStartProfile cold_start;
    // 0 = cold, 1 = warmed, 2 = capture attempted/disabled (verify_graphs hits take priority).
    // mode: 0 = GPU greedy graph, 1 = CPU greedy graph, 2 = CPU topk graph, 3 = GPU stochastic graph.
    uint8_t w2_status[4][kMuseDFlashMaxVerifyBatch + 1]{};

    // Device weights, temporary scratch pool, persistent KV pools, and fixed-address Graph I/O storage.
    // Declared BEFORE handles/streams/graphs so reverse-order C++ destruction destroys graphs,
    // profiler events, cuBLAS handles, and streams BEFORE releasing device memory.
    std::unique_ptr<MuseWeights> weights;
    std::unique_ptr<Arena> arena;

    // Persistent KV pools (2 contiguous RAII device buffers total).
    CudaDeviceBuffer<std::byte> swa_kv_pool;
    CudaDeviceBuffer<std::byte> global_kv_pool;

    // Pre-allocated iota [0..max_batch_size-1] for Global Paged page_table indexing.
    CudaDeviceBuffer<int32_t> iota_seq_ids_dev;

    // Owning RAII storage behind decode_io (decode_io holds non-owning pointer views).
    struct DecodeIoStorage {
        CudaDeviceBuffer<int32_t> input_slab;
        CudaDeviceBuffer<int32_t> out_token_ids;
        CudaDeviceBuffer<float> out_topk_vals;
        CudaDeviceBuffer<int32_t> out_topk_ids;
    } decode_io_storage;
    MuseDecodeGraphIO decode_io{};

    // Owning RAII storage behind verify_io (verify_io holds non-owning pointer views).
    struct VerifyIoStorage {
        CudaDeviceBuffer<int32_t> input_slab;
        CudaDeviceBuffer<MuseDFlashVerifySeqOutput> out_verify_dev;
        CudaDeviceBuffer<int32_t> scatter_count_dev;
        CudaDeviceBuffer<int32_t> next_anchor_tokens_dev;
        CudaDeviceBuffer<int32_t> draft_prefix_dev;
        CudaDeviceBuffer<int32_t> draft_tokens_dev;
        CudaDeviceBuffer<int32_t> next_draft_tokens_dev;
        CudaDeviceBuffer<int32_t> next_cand_ids_dev;
        CudaDeviceBuffer<float> next_draft_probs_dev;
        CudaDeviceBuffer<std::byte> stoch_slab;
        CudaDeviceBuffer<int32_t> token_ids;
        CudaDeviceBuffer<int32_t> positions;
        CudaDeviceBuffer<int32_t> seq_ids;
        CudaDeviceBuffer<int32_t> seq_lens;
        CudaDeviceBuffer<int32_t> cu_seqlens_q;
        CudaDeviceBuffer<int32_t> target_tokens_out;
        CudaDeviceBuffer<float> target_topk_vals_out;
        CudaDeviceBuffer<int32_t> target_topk_ids_out;
        CudaDeviceBuffer<nv_bfloat16> captured_hidden;
    } verify_io_storage;
    MuseDFlashVerifyIO verify_io{};

    std::unique_ptr<MuseDFlash2Model> dflash;

    // Streams, events, and cuBLAS handles (destroyed after graphs, before device buffers).
    CudaStream stream;
    CudaStream transfer_stream;
    CudaEvent transfer_sync_event;
    CublasHandle blas;

    struct Aux {
        CudaStream stream;
        CublasHandle blas;
        CudaEvent l49_done_evt;
        CudaEvent precompute_done_evt;
        CudaEvent fork_event;
        CudaEvent join_event;

        void init() {
            stream = CudaStream::create(cudaStreamNonBlocking);
            blas = CublasHandle::create();
            blas.bind(stream.get());
            l49_done_evt = CudaEvent::create(cudaEventDisableTiming);
            precompute_done_evt = CudaEvent::create(cudaEventDisableTiming);
            fork_event = CudaEvent::create(cudaEventDisableTiming);
            join_event = CudaEvent::create(cudaEventDisableTiming);
        }
    } aux;

    MuseStageProfiler profiler;

    // Lazy per-bucket CUDA Graph exec caches (destroyed FIRST).
    CudaGraphCache<uint64_t> decode_graphs;
    CudaGraphCache<uint64_t> verify_graphs;

    void sync_streams_noexcept() noexcept {
        if (stream) (void)cudaStreamSynchronize(stream.get());
        if (transfer_stream) (void)cudaStreamSynchronize(transfer_stream.get());
        if (aux.stream) (void)cudaStreamSynchronize(aux.stream.get());
    }

    explicit Impl(MuseEngineConfig c) : cfg(std::move(c)) {
        try {
            initialize();
        } catch (...) {
            sync_streams_noexcept();
            throw;
        }
    }

    ~Impl() noexcept { sync_streams_noexcept(); }

    void initialize() {
        StartupTimer total_timer;
        cfg.w4a4_min_m = muse_resolve_w4a4_min_m(cfg.w4a4_min_m);
        plan = plan_muse_engine_memory(cfg);

        stream = CudaStream::create(cudaStreamNonBlocking);
        transfer_stream = CudaStream::create(cudaStreamNonBlocking);
        transfer_sync_event = CudaEvent::create(cudaEventDisableTiming);
        blas = CublasHandle::create();
        blas.bind(stream.get());

        // 1. Load 52-layer Muse Glimmer NVFP4 weights via fast_loader (<2-3s warm).
        MuseLoadOptions lo{};
        lo.swizzle_mode = cfg.use_w4a4_mlp ? MuseScaleSwizzleMode::AllLinear
                                           : MuseScaleSwizzleMode::None;
        weights = std::make_unique<MuseWeights>(cfg.model_dir, lo);
        cold_start = weights->cold_start_profile();

        // 2. Allocate persistent KV pools + temporary scratch pool + fixed Graph I/O buffers (ZERO runtime cudaMalloc!).
        StartupTimer pool_timer;
        allocate_runtime_storage();

        // 3. Optional DFlash2-16 assistant model (<0.5s warm).
        if (cfg.dflash_enabled()) {
            aux.init();
            dflash = std::make_unique<MuseDFlash2Model>(
                cfg.dflash_model_dir,
                plan.max_swa_slots,
                kMuseDFlashMaxVerifyBatch,
                stream.get());
            cold_start.loaded_weight_bytes += dflash->load_profile().loaded_weight_bytes;
        }
        cold_start.pool_alloc_ms += pool_timer.elapsed_ms();

        // 4. Lightweight cublasLt NVFP4 W4A4 heuristic pre-warm (avoids autotune during Graph capture).
        StartupTimer warm_timer;
        if (cfg.use_w4a4_mlp) {
            for (int wm : {16, 32, 48, 64, 128}) {
                (void)warmup_nvfp4_w4a4_lt(wm, static_cast<int>(kMuseGateUpDim),
                                           static_cast<int>(kMuseHiddenSize),
                                           kNvfp4LtDefaultWorkspaceBytes, stream.get());
                (void)warmup_nvfp4_w4a4_lt(wm, static_cast<int>(kMuseHiddenSize),
                                           static_cast<int>(kMuseIntermediateSize),
                                           kNvfp4LtDefaultWorkspaceBytes, stream.get());
            }
        }
        stream.synchronize();
        cold_start.warmup_ms = warm_timer.elapsed_ms();
        cold_start.total_ms = total_timer.elapsed_ms();

        if (cfg.enable_stage_profile) {
            profiler.set_enabled(true);
        }
    }

    void allocate_runtime_storage() {
        arena = std::make_unique<Arena>(plan.scratch_arena_bytes);
        swa_kv_pool.allocate(plan.swa_ring_pool_bytes);
        Q4_CHECK(cudaMemsetAsync(swa_kv_pool.get(), 0, swa_kv_pool.bytes(), stream.get()));
        global_kv_pool.allocate(plan.global_kv_pool_bytes);
        Q4_CHECK(cudaMemsetAsync(global_kv_pool.get(), 0, global_kv_pool.bytes(), stream.get()));

        // Iota sequence IDs [0..max_batch_size-1].
        const size_t max_b = std::max<size_t>(cfg.max_batch_size, 32u);
        std::vector<int32_t> host_iota(max_b);
        for (size_t i = 0; i < max_b; ++i) host_iota[i] = static_cast<int32_t>(i);
        iota_seq_ids_dev.allocate(max_b);
        Q4_CHECK(cudaMemcpyAsync(iota_seq_ids_dev.get(), host_iota.data(),
                                 iota_seq_ids_dev.bytes(), cudaMemcpyHostToDevice, stream.get()));

        allocate_fixed_io_slabs(max_b, std::min(plan.max_kv_pages, kMuseMaxPagesPerSeq));
    }

    void allocate_fixed_io_slabs(size_t max_b, size_t max_p) {
        decode_io.max_batch = max_b;
        decode_io.max_pages = max_p;
        decode_io_storage.input_slab.allocate((5u + max_p) * max_b);
        decode_io.input_slab = decode_io_storage.input_slab.get();
        decode_io.token_ids = decode_io.input_slab;
        decode_io.positions = decode_io.token_ids + max_b;
        decode_io.seq_ids = decode_io.positions + max_b;
        decode_io.swa_slot_ids = decode_io.seq_ids + max_b;
        decode_io.seq_lens = decode_io.swa_slot_ids + max_b;
        decode_io.block_table = decode_io.seq_lens + max_b;
        decode_io_storage.out_token_ids.allocate(max_b);
        decode_io.out_token_ids = decode_io_storage.out_token_ids.get();
        decode_io_storage.out_topk_vals.allocate(max_b * 64u);
        decode_io.out_topk_vals = decode_io_storage.out_topk_vals.get();
        decode_io_storage.out_topk_ids.allocate(max_b * 64u);
        decode_io.out_topk_ids = decode_io_storage.out_topk_ids.get();

        Q4_CHECK(cudaMemsetAsync(decode_io.input_slab, 0,
                                 decode_io_storage.input_slab.bytes(), stream.get()));
        // Seed seq_ids=[0..max_b-1] and seq_lens=1 so initial graph capture has valid non-zero lengths.
        std::vector<int32_t> ones(max_b, 1);
        std::vector<int32_t> iota(max_b);
        for (size_t i = 0; i < max_b; ++i) iota[i] = static_cast<int32_t>(i);
        Q4_CHECK(cudaMemcpyAsync(decode_io.seq_ids, iota.data(),
                                 max_b * sizeof(int32_t), cudaMemcpyHostToDevice, stream.get()));
        Q4_CHECK(cudaMemcpyAsync(decode_io.seq_lens, ones.data(),
                                 max_b * sizeof(int32_t), cudaMemcpyHostToDevice, stream.get()));

        if (cfg.dflash_enabled()) {
            const size_t vb = kMuseDFlashMaxVerifyBatch;
            const size_t blk = std::clamp<size_t>(cfg.dflash_block_size, 2u, kMuseDFlashMaxBlockSize);
            const size_t vtoks = vb * blk;
            const size_t g = vb * (blk - 1u);
            auto& vs = verify_io_storage;
            auto& v = verify_io;
            v.max_batch = vb;
            v.block_size = blk;
            v.max_pages = max_p;
            const size_t slab_words = (static_cast<size_t>(kMuseW2Columns) + max_p) * vb;
            vs.input_slab.allocate(slab_words);
            v.input_slab = vs.input_slab.get();
            v.start_pos_dev = v.input_slab;
            v.swa_slot_ids = v.input_slab + vb;
            v.anchor_dev = v.input_slab + 2u * vb;
            v.valid_start_dev = v.input_slab + 3u * vb;
            v.remaining_dev = v.input_slab + 4u * vb;
            v.stop_count_dev = v.input_slab + 5u * vb;
            v.stops_dev = v.input_slab + 6u * vb;
            v.block_table = v.input_slab + static_cast<size_t>(kMuseW2Columns) * vb;
            Q4_CHECK(cudaMemsetAsync(v.input_slab, 0, vs.input_slab.bytes(), stream.get()));

            vs.out_verify_dev.allocate(vb);
            v.out_verify_dev = vs.out_verify_dev.get();
            vs.scatter_count_dev.allocate(vb);
            v.scatter_count_dev = vs.scatter_count_dev.get();
            vs.next_anchor_tokens_dev.allocate(vb);
            v.next_anchor_tokens_dev = vs.next_anchor_tokens_dev.get();
            vs.draft_prefix_dev.allocate(vb);
            v.draft_prefix_dev = vs.draft_prefix_dev.get();
            vs.draft_tokens_dev.allocate(g);
            v.draft_tokens_dev = vs.draft_tokens_dev.get();
            vs.next_draft_tokens_dev.allocate(g);
            v.next_draft_tokens_dev = vs.next_draft_tokens_dev.get();
            vs.next_cand_ids_dev.allocate(g * kMuseDFlashSelectorTopK);
            v.next_cand_ids_dev = vs.next_cand_ids_dev.get();
            vs.next_draft_probs_dev.allocate(g * kMuseDFlashSelectorTopK);
            v.next_draft_probs_dev = vs.next_draft_probs_dev.get();

            const auto sl = muse_dflash_stoch_slab_layout(vb, blk);
            v.stoch_slab_bytes = sl.total_bytes;
            vs.stoch_slab.allocate(sl.total_bytes);
            v.stoch_slab = vs.stoch_slab.get();
            Q4_CHECK(cudaMemsetAsync(v.stoch_slab, 0, vs.stoch_slab.bytes(), stream.get()));
            auto* sb = vs.stoch_slab.get();
            v.u_accept_dev = reinterpret_cast<double*>(sb + sl.off_u_accept);
            v.u_sample_dev = reinterpret_cast<double*>(sb + sl.off_u_sample);
            v.selector_uniforms_dev = reinterpret_cast<double*>(sb + sl.off_selector_uniforms);
            v.seed_selector_uniforms_dev = reinterpret_cast<double*>(sb + sl.off_seed_selector_uniforms);
            v.temperatures_dev = reinterpret_cast<float*>(sb + sl.off_temperatures);
            v.top_ks_dev = reinterpret_cast<int32_t*>(sb + sl.off_top_ks);
            v.target_top_ps_dev = reinterpret_cast<float*>(sb + sl.off_target_top_ps);
            v.top_ps_dev = reinterpret_cast<float*>(sb + sl.off_top_ps);

            vs.token_ids.allocate(vtoks);
            v.token_ids = vs.token_ids.get();
            vs.positions.allocate(vtoks);
            v.positions = vs.positions.get();
            vs.seq_ids.allocate(vtoks);
            v.seq_ids = vs.seq_ids.get();
            vs.seq_lens.allocate(vb);
            v.seq_lens = vs.seq_lens.get();
            vs.cu_seqlens_q.allocate(vb + 1u);
            v.cu_seqlens_q = vs.cu_seqlens_q.get();
            vs.target_tokens_out.allocate(vtoks);
            v.target_tokens_out = vs.target_tokens_out.get();
            vs.target_topk_vals_out.allocate(vtoks * 64u);
            v.target_topk_vals_out = vs.target_topk_vals_out.get();
            vs.target_topk_ids_out.allocate(vtoks * 64u);
            v.target_topk_ids_out = vs.target_topk_ids_out.get();
            vs.captured_hidden.allocate(vtoks * kMuseDFlashTargetAuxDim);
            v.captured_hidden = vs.captured_hidden.get();

            Q4_CHECK(cudaMemsetAsync(v.token_ids, 0, vs.token_ids.bytes(), stream.get()));
            Q4_CHECK(cudaMemsetAsync(v.positions, 0, vs.positions.bytes(), stream.get()));
            Q4_CHECK(cudaMemsetAsync(v.draft_tokens_dev, 0, vs.draft_tokens_dev.bytes(), stream.get()));
            Q4_CHECK(cudaMemsetAsync(v.next_draft_tokens_dev, 0,
                                     vs.next_draft_tokens_dev.bytes(), stream.get()));
        }
    }

    void run_52_layers(const MuseForwardInputs& in,
                       MuseForwardMode mode,
                       int32_t tokens_per_seq_for_verify,
                       nv_bfloat16* logits_out,
                       int32_t* token_ids_out,
                       float* topk_vals_out,
                       int32_t* topk_ids_out,
                       int top_k,
                       cudaStream_t s,
                       const int32_t* precompute_starts = nullptr,
                       int32_t prefill_max_kv_len_hint = 0) {
        const int M = in.total_tokens;
        const int B = in.num_seqs;
        const int H = static_cast<int>(kMuseHiddenSize);
        const int I = static_cast<int>(kMuseIntermediateSize);
        const int Q_dim = static_cast<int>(kMuseQDim);
        const int QKVG_dim = static_cast<int>(kMuseQkvGateDim);
        const int GU_dim = static_cast<int>(kMuseGateUpDim);

        auto scope = arena->scope();

        // Core activation buffers valid across the 52-layer loop.
        __nv_bfloat16* x_hidden = arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * H);
        __nv_bfloat16* norm_buf = arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * H);
        __nv_bfloat16* proj_out_buf = arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * H);

        // Per-token SWA slot IDs (for Local SWA qkv_prep).
        // For pure AR decode (M == B, seq_ids[i] == i), in.swa_slot_ids is already per-token!
        const int32_t* tok_swa_slots = in.swa_slot_ids;
        if (mode != MuseForwardMode::Decode) {
            int32_t* tmp_slots = arena->alloc<int32_t>(static_cast<size_t>(M));
            const int threads = 256;
            const int blocks = (M + threads - 1) / threads;
            muse_gather_tok_swa_slots_kernel<<<blocks, threads, 0, s>>>(
                in.seq_ids, in.swa_slot_ids, tmp_slots, M);
            Q4_CHECK_CUDA_LAUNCH();
            tok_swa_slots = tmp_slots;
        }

        // Step 0: W4A16 NVFP4 embed_tokens gather -> weightless embed_norm (eps=1e-5)
        // -> layer 0 input_layernorm (1+w, eps=1e-5).
        {
            MuseStageGuard g(profiler, MuseStageProfileId::Embed, s);
            const Nvfp4WeightView emb_v = to_nvfp4_view(weights->embed_tokens());
            // Gather raw BF16 embeddings into proj_out_buf, then apply exact weightless RMSNorm -> x_hidden.
            nvfp4_embed_tokens_gather(
                in.token_ids, emb_v, proj_out_buf, M, MuseVerifiedMath::kEmbedScale, s, /*pdl_trigger=*/true);

            GqaRmsNormParams emb_norm{};
            emb_norm.x = proj_out_buf;
            emb_norm.weight = nullptr; // Weightless MuseGlimmerTextNormedEmbedding (verified #83!)
            emb_norm.out = x_hidden;
            emb_norm.num_tokens = M;
            emb_norm.hidden_size = H;
            emb_norm.eps = kMuseRmsNormEps;
            emb_norm.add_unit_offset = false;
            emb_norm.pdl_wait = true;
            emb_norm.pdl_trigger = true;
            launch_gqa_rmsnorm(emb_norm, s);
        }

        {
            MuseStageGuard g(profiler, MuseStageProfileId::Norm, s);
            GqaRmsNormParams in0_norm{};
            in0_norm.x = x_hidden;
            in0_norm.weight = reinterpret_cast<const __nv_bfloat16*>(weights->layer(0).input_layernorm);
            in0_norm.out = norm_buf;
            in0_norm.num_tokens = M;
            in0_norm.hidden_size = H;
            in0_norm.eps = kMuseRmsNormEps;
            in0_norm.add_unit_offset = MuseVerifiedMath::kLayerNormUnitOffset; // (1.0f + w)
            in0_norm.pdl_wait = true;
            in0_norm.pdl_trigger = true;
            launch_gqa_rmsnorm(in0_norm, s);
        }

        const bool use_nvfp4_global_kv = (cfg.global_kv_dtype == MuseGlobalKvDtype::Nvfp4);
        const GqaKvMode global_kv_mode =
            use_nvfp4_global_kv ? GqaKvMode::GlobalPagedNvfp4 : GqaKvMode::GlobalPagedBf16;

        // 52-layer Dense forward loop (39 Local SWA-2048 RoPE + 13 Global NoPE).
        for (size_t layer_idx = 0; layer_idx < kMuseNumLayers; ++layer_idx) {
            const MuseLayerWeights& L = weights->layer(layer_idx);
            const bool is_local = L.is_local_layer;

            // ---- Attention Block (scoped in temporary pool so MLP reuses the exact same scratch memory!) ----
            {
                auto attn_scope = arena->scope();
                __nv_bfloat16* qkvg_buf = arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * QKVG_dim);
                __nv_bfloat16* q_buf = arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Q_dim);
                __nv_bfloat16* attn_out_buf = arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Q_dim);
                void* attn_gemm_ws = arena->alloc_bytes(kMuseW4A16WorkspaceBytes);

                // GEMM 1: Fused QKV + Gate [M, 6656] -> [M, 8704] (W4A16 + 64 MiB B8tile/Split-K ws!).
                {
                    MuseStageGuard g(profiler, MuseStageProfileId::QKVGate, s);
                    const Nvfp4WeightView qkvg_w = to_nvfp4_view(L.qkv_gate);
                    nvfp4_gemm_w4a16(norm_buf, qkvg_w, qkvg_buf, M,
                                     attn_gemm_ws, kMuseW4A16WorkspaceBytes, s,
                                     /*pdl_wait=*/true, /*pdl_trigger=*/true);
                }

                // QKV Prep (QK-Norm + RoPE/NoPE + KV Write) + Attention + Fused Sigmoid Gate.
                {
                    MuseStageGuard g(profiler,
                                     is_local ? MuseStageProfileId::AttnLocal
                                              : MuseStageProfileId::AttnGlobal,
                                     s);

                    GqaQkvPrepParams prep{};
                    prep.qkv_in = qkvg_buf;
                    prep.q_out = q_buf;
                    prep.q_norm_weight = nullptr; // Weightless QK-RMSNorm (verified #83!)
                    prep.k_norm_weight = nullptr;
                    prep.positions = in.positions;
                    prep.slot_ids = is_local ? tok_swa_slots : in.seq_ids;
                    prep.num_tokens = M;
                    prep.qkv_row_stride = QKVG_dim;
                    prep.num_q_heads = static_cast<int32_t>(kMuseNumQHeads);
                    prep.num_kv_heads = static_cast<int32_t>(kMuseNumKvHeads);
                    prep.head_dim = static_cast<int32_t>(kMuseHeadDim);
                    prep.qk_norm_kind = MuseVerifiedMath::kQkNormKind;
                    prep.qk_norm_eps = kMuseRmsNormEps;
                    prep.qk_norm_unit_offset = false;
                    prep.q_post_norm_scale = 1.0f;
                    prep.k_post_norm_scale = 1.0f;
                    prep.apply_rope = is_local; // RoPE on 39 local SWA layers, NoPE on 13 global layers
                    prep.rope_theta = kMuseRopeTheta;
                    prep.rope_layout = MuseVerifiedMath::kRopeLayout;
                    prep.kv_mode = is_local ? GqaKvMode::LocalSwaBf16 : global_kv_mode;
                    if (is_local) {
                        prep.swa_kv = SwaRingKvView::make_combined(
                            swa_kv_pool.get(),
                            static_cast<int32_t>(kMuseNumLocalLayers),
                            static_cast<int32_t>(L.local_layer_idx),
                            static_cast<int32_t>(kMuseSwaRingCapacity),
                            static_cast<int32_t>(kMuseNumKvHeads),
                            static_cast<int32_t>(kMuseHeadDim));
                    } else if (!use_nvfp4_global_kv) {
                        prep.paged_bf16_kv = PagedBf16KvView::make_combined(
                            global_kv_pool.get(),
                            in.block_table,
                            in.max_pages,
                            static_cast<int32_t>(kMuseNumGlobalLayers),
                            static_cast<int32_t>(L.global_layer_idx),
                            static_cast<int32_t>(kMusePageTokens),
                            static_cast<int32_t>(kMuseNumKvHeads),
                            static_cast<int32_t>(kMuseHeadDim));
                    } else {
                        prep.paged_nvfp4_kv = PagedNvfp4KvView::make_default(
                            reinterpret_cast<uint8_t*>(global_kv_pool.get()),
                            in.block_table,
                            in.max_pages,
                            static_cast<int32_t>(kMuseNumGlobalLayers),
                            static_cast<int32_t>(L.global_layer_idx),
                            static_cast<int32_t>(kMusePageTokens),
                            static_cast<int32_t>(kMuseNumKvHeads));
                    }
                    prep.pdl_wait = true;
                    prep.pdl_trigger = true;
                    launch_gqa_qkv_prep(prep, s);

                    const __nv_bfloat16* gate_ptr = qkvg_buf + (kMuseQDim + 2u * kMuseKvDim);

                    if (mode == MuseForwardMode::Prefill) {
                        GqaPrefillParams pf{};
                        pf.q = q_buf;
                        pf.gate = gate_ptr;
                        pf.out = attn_out_buf;
                        pf.cu_q_seqlens = in.cu_seqlens_q;
                        pf.seq_slot_ids = is_local ? in.swa_slot_ids : iota_seq_ids_dev.get();
                        pf.seq_kv_lens = in.seq_lens;
                        pf.num_seqs = B;
                        pf.max_q_len = M;
                        pf.grid_max_q_len = in.max_prefill_q_len;
                        pf.gate_row_stride = QKVG_dim;
                        pf.num_q_heads = static_cast<int32_t>(kMuseNumQHeads);
                        pf.num_kv_heads = static_cast<int32_t>(kMuseNumKvHeads);
                        pf.head_dim = static_cast<int32_t>(kMuseHeadDim);
                        pf.attn_scale = MuseVerifiedMath::kAttnScale;
                        pf.sliding_window = is_local ? static_cast<int32_t>(kMuseSlidingWindow) : 0;
                        pf.gate_act = MuseVerifiedMath::kGateAct;
                        pf.kv_mode = prep.kv_mode;
                        pf.swa_kv = prep.swa_kv;
                        pf.paged_bf16_kv = prep.paged_bf16_kv;
                        pf.paged_nvfp4_kv = prep.paged_nvfp4_kv;
                        pf.workspace = attn_gemm_ws;
                        pf.workspace_bytes = kMuseW4A16WorkspaceBytes;
                        pf.max_kv_len_hint = in.max_kv_len;
                        pf.pdl_wait = true;
                        pf.pdl_trigger = true;
                        launch_gqa_prefill(pf, s);
                    } else if (mode == MuseForwardMode::Decode || mode == MuseForwardMode::DFlashVerify) {
                        const int32_t tps = (mode == MuseForwardMode::DFlashVerify)
                                                ? tokens_per_seq_for_verify
                                                : 1;
                        const int max_sk = 64;
                        const size_t sk_ws_bytes = gqa_decode_workspace_bytes(
                            M, static_cast<int>(kMuseNumQHeads), static_cast<int>(kMuseHeadDim), max_sk);
                        void* sk_ws = (sk_ws_bytes > 0) ? arena->alloc_bytes(sk_ws_bytes) : nullptr;

                        GqaDecodeParams dec{};
                        dec.q = q_buf;
                        dec.gate = gate_ptr;
                        dec.out = attn_out_buf;
                        dec.slot_ids = is_local ? in.swa_slot_ids : iota_seq_ids_dev.get();
                        dec.kv_lens = in.seq_lens;
                        dec.workspace = sk_ws;
                        dec.workspace_bytes = sk_ws_bytes;
                        dec.batch_size = B;
                        dec.tokens_per_seq = tps;
                        dec.max_kv_len_hint = in.max_kv_len;
                        dec.max_split_k = max_sk;
                        dec.gate_row_stride = QKVG_dim;
                        dec.num_q_heads = static_cast<int32_t>(kMuseNumQHeads);
                        dec.num_kv_heads = static_cast<int32_t>(kMuseNumKvHeads);
                        dec.head_dim = static_cast<int32_t>(kMuseHeadDim);
                        dec.attn_scale = MuseVerifiedMath::kAttnScale;
                        dec.sliding_window = is_local ? static_cast<int32_t>(kMuseSlidingWindow) : 0;
                        dec.gate_act = MuseVerifiedMath::kGateAct;
                        dec.kv_mode = prep.kv_mode;
                        dec.swa_kv = prep.swa_kv;
                        dec.paged_bf16_kv = prep.paged_bf16_kv;
                        dec.paged_nvfp4_kv = prep.paged_nvfp4_kv;
                        dec.pdl_wait = true;
                        dec.pdl_trigger = true;
                        launch_gqa_decode(dec, s);
                    } else {
                        // Unified Mixed Prefill + Decode:
                        // Decode lanes occupy [0, B_d) (tokens [0, B_d)), Prefill occupies [B_d, B) (tokens [B_d, M)).
                        const int B_d = in.num_decode_seqs;
                        const int B_p = in.num_prefill_seqs;
                        const int M_p = M - B_d;

                        // Decode attention over [0, B_d).
                        const int max_sk = 64;
                        const size_t sk_ws_bytes = gqa_decode_workspace_bytes(
                            B_d, static_cast<int>(kMuseNumQHeads), static_cast<int>(kMuseHeadDim), max_sk);
                        void* sk_ws = (sk_ws_bytes > 0) ? arena->alloc_bytes(sk_ws_bytes) : nullptr;
                        GqaDecodeParams dec{};
                        dec.q = q_buf;
                        dec.gate = gate_ptr;
                        dec.out = attn_out_buf;
                        dec.slot_ids = is_local ? in.swa_slot_ids : iota_seq_ids_dev.get();
                        dec.kv_lens = in.seq_lens;
                        dec.workspace = sk_ws;
                        dec.workspace_bytes = sk_ws_bytes;
                        dec.batch_size = B_d;
                        dec.tokens_per_seq = 1;
                        dec.max_kv_len_hint = in.max_kv_len;
                        dec.max_split_k = max_sk;
                        dec.gate_row_stride = QKVG_dim;
                        dec.num_q_heads = static_cast<int32_t>(kMuseNumQHeads);
                        dec.num_kv_heads = static_cast<int32_t>(kMuseNumKvHeads);
                        dec.head_dim = static_cast<int32_t>(kMuseHeadDim);
                        dec.attn_scale = MuseVerifiedMath::kAttnScale;
                        dec.sliding_window = is_local ? static_cast<int32_t>(kMuseSlidingWindow) : 0;
                        dec.gate_act = MuseVerifiedMath::kGateAct;
                        dec.kv_mode = prep.kv_mode;
                        dec.swa_kv = prep.swa_kv;
                        dec.paged_bf16_kv = prep.paged_bf16_kv;
                        dec.paged_nvfp4_kv = prep.paged_nvfp4_kv;
                        dec.pdl_wait = true;
                        // Decode (sk_ws, rows [0, B_d)) and prefill (attn_gemm_ws, rows [B_d, M))
                        // use disjoint buffers and read-only KV caches, so prefill can start
                        // launching as soon as decode triggers completion.
                        dec.pdl_trigger = true;
                        launch_gqa_decode(dec, s);

                        // Prefill attention over [B_d, B) (offset block_table by B_d * max_pages!).
                        GqaPrefillParams pf{};
                        pf.q = q_buf + static_cast<size_t>(B_d) * Q_dim;
                        pf.gate = gate_ptr + static_cast<size_t>(B_d) * QKVG_dim;
                        pf.out = attn_out_buf + static_cast<size_t>(B_d) * Q_dim;
                        pf.cu_q_seqlens = in.prefill_cu_seqlens_q;
                        pf.seq_slot_ids = is_local ? (in.swa_slot_ids + B_d) : iota_seq_ids_dev.get();
                        pf.seq_kv_lens = in.seq_lens + B_d;
                        pf.num_seqs = B_p;
                        pf.max_q_len = M_p;
                        pf.grid_max_q_len = in.max_prefill_q_len;
                        pf.gate_row_stride = QKVG_dim;
                        pf.num_q_heads = static_cast<int32_t>(kMuseNumQHeads);
                        pf.num_kv_heads = static_cast<int32_t>(kMuseNumKvHeads);
                        pf.head_dim = static_cast<int32_t>(kMuseHeadDim);
                        pf.attn_scale = MuseVerifiedMath::kAttnScale;
                        pf.sliding_window = is_local ? static_cast<int32_t>(kMuseSlidingWindow) : 0;
                        pf.gate_act = MuseVerifiedMath::kGateAct;
                        pf.kv_mode = prep.kv_mode;
                        pf.swa_kv = prep.swa_kv;
                        if (!is_local) {
                            if (!use_nvfp4_global_kv) {
                                pf.paged_bf16_kv = prep.paged_bf16_kv;
                                pf.paged_bf16_kv.page_table =
                                    in.block_table + static_cast<size_t>(B_d) * in.max_pages;
                            } else {
                                pf.paged_nvfp4_kv = prep.paged_nvfp4_kv;
                                pf.paged_nvfp4_kv.page_table =
                                    in.block_table + static_cast<size_t>(B_d) * in.max_pages;
                            }
                        }
                        pf.workspace = attn_gemm_ws;
                        pf.workspace_bytes = kMuseW4A16WorkspaceBytes;
                        pf.max_kv_len_hint =
                            (prefill_max_kv_len_hint > 0) ? prefill_max_kv_len_hint : in.max_kv_len;
                        pf.pdl_wait = true;
                        pf.pdl_trigger = true;
                        launch_gqa_prefill(pf, s);
                    }
                }

                // GEMM 2: O-Proj [M, 4096] -> [M, 6656] (W4A16 + 64 MiB B8tile/Split-K ws!).
                {
                    MuseStageGuard g(profiler, MuseStageProfileId::OProj, s);
                    const Nvfp4WeightView o_w = to_nvfp4_view(L.o_proj);
                    nvfp4_gemm_w4a16(attn_out_buf, o_w, proj_out_buf, M,
                                     attn_gemm_ws, kMuseW4A16WorkspaceBytes, s,
                                     /*pdl_wait=*/true, /*pdl_trigger=*/true);
                }
            } // attn_scope closes -> qkvg_buf, q_buf, attn_out_buf, sk_ws reclaimed!

            // ---- Fused PostAttnNorm + Residual + PreFFNorm + MLP Block ----
            // When the static-scale W4A4 MLP path is active, fuse the pre-MLP norm directly into
            // NVFP4 activations and scale factors (row-major up to mxf4_smallm_max_m, 128x4
            // swizzled above it) to avoid writing a BF16 norm buffer and launching a separate
            // quantization kernel.
            {
                auto mlp_scope = arena->scope();
                const Nvfp4WeightView gu_w = to_nvfp4_view(L.gate_up);
                const Nvfp4WeightView dn_w = to_nvfp4_view(L.down_proj);

                const bool run_w4a4 =
                    cfg.use_w4a4_mlp &&
                    static_cast<size_t>(M) >= cfg.w4a4_min_m &&
                    gu_w.scale_swizzled != nullptr &&
                    dn_w.scale_swizzled != nullptr;
                const bool use_norm_nvfp4_fusion = run_w4a4 && (gu_w.input_scale > 0.0f);

                GqaFusedNormResidualParams fn{};
                fn.x_inout = x_hidden;
                fn.y_in = proj_out_buf;
                fn.w_post = reinterpret_cast<const __nv_bfloat16*>(L.post_attention_layernorm);
                fn.w_pre = reinterpret_cast<const __nv_bfloat16*>(L.pre_feedforward_layernorm);
                fn.norm_out = use_norm_nvfp4_fusion ? nullptr : norm_buf;
                fn.num_tokens = M;
                fn.hidden_size = H;
                fn.post_eps = kMusePostNormEps;
                fn.pre_eps = kMuseRmsNormEps;
                fn.post_unit_offset = MuseVerifiedMath::kLayerNormUnitOffset;
                fn.pre_unit_offset = MuseVerifiedMath::kLayerNormUnitOffset;
                fn.pdl_wait = true;
                fn.pdl_trigger = true;

                if (use_norm_nvfp4_fusion) {
                    const bool use_swizzled_sf = (M > 32);
                    const size_t a_fp4_bytes = round_up(static_cast<size_t>(M) * (H / 2u), 256u);
                    const size_t a_sf_bytes = round_up(
                        use_swizzled_sf ? nvfp4_swizzled_sf_size(static_cast<size_t>(M), static_cast<size_t>(H))
                                        : (static_cast<size_t>(M) * (H / 16u)),
                        256u);
                    uint8_t* a_fp4 = static_cast<uint8_t*>(arena->alloc_bytes(a_fp4_bytes));
                    uint8_t* a_sf = static_cast<uint8_t*>(arena->alloc_bytes(a_sf_bytes));
                    const size_t mlp_ws_bytes = nvfp4_mlp_w4a4_workspace_bytes(
                        static_cast<size_t>(M), static_cast<size_t>(H),
                        static_cast<size_t>(I), kNvfp4LtDefaultWorkspaceBytes);
                    void* mlp_ws = arena->alloc_bytes(mlp_ws_bytes);

                    {
                        MuseStageGuard g(profiler, MuseStageProfileId::Norm, s);
                        launch_gqa_fused_norm_residual_to_nvfp4(
                            fn, a_fp4, a_sf, /*out_row_s2=*/nullptr,
                            gu_w.input_scale, /*a_gscale_dev=*/nullptr,
                            Nvfp4ActScaleMode::StaticPerTensor, use_swizzled_sf, s);
                    }
                    const Nvfp4ActScaleMode dn_mode =
                        (dn_w.input_scale > 0.0f) ? Nvfp4ActScaleMode::StaticPerTensor
                                                  : Nvfp4ActScaleMode::DynamicPerToken;
                    {
                        MuseStageGuard g(profiler, MuseStageProfileId::GateUpSwiGLU, s);
                        nvfp4_mlp_w4a4_fused_prequant(
                            a_fp4, a_sf, use_swizzled_sf,
                            /*a_global_scale_dev=*/nullptr, gu_w.input_scale,
                            Nvfp4ActScaleMode::StaticPerTensor, dn_mode,
                            gu_w, dn_w, proj_out_buf, M,
                            mlp_ws, mlp_ws_bytes, s,
                            /*bf16_round_before_swiglu=*/true,
                            /*pdl_wait=*/true,
                            /*pdl_trigger=*/true);
                    }
                } else {
                    {
                        MuseStageGuard g(profiler, MuseStageProfileId::Norm, s);
                        launch_gqa_fused_norm_residual(fn, s);
                    }
                    if (run_w4a4) {
                        const Nvfp4ActScaleMode dn_mode =
                            (dn_w.input_scale > 0.0f) ? Nvfp4ActScaleMode::StaticPerTensor
                                                      : Nvfp4ActScaleMode::DynamicPerToken;
                        const size_t mlp_ws_bytes = nvfp4_mlp_w4a4_workspace_bytes(
                            static_cast<size_t>(M), static_cast<size_t>(H),
                            static_cast<size_t>(I), kNvfp4LtDefaultWorkspaceBytes);
                        void* mlp_ws = arena->alloc_bytes(mlp_ws_bytes);
                        {
                            MuseStageGuard g(profiler, MuseStageProfileId::GateUpSwiGLU, s);
                            nvfp4_mlp_w4a4_fused(
                                norm_buf, gu_w, dn_w, proj_out_buf, M,
                                Nvfp4ActScaleMode::DynamicPerToken, dn_mode,
                                mlp_ws, mlp_ws_bytes, s,
                                /*bf16_round_before_swiglu=*/true,
                                /*pdl_wait=*/true,
                                /*pdl_trigger=*/true);
                        }
                    } else {
                        __nv_bfloat16* gate_up_buf =
                            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * GU_dim);
                        __nv_bfloat16* mlp_mid_buf =
                            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * I);
                        void* mlp_gemm_ws = arena->alloc_bytes(kMuseW4A16WorkspaceBytes);
                        {
                            MuseStageGuard g(profiler, MuseStageProfileId::GateUpSwiGLU, s);
                            nvfp4_gemm_w4a16(norm_buf, gu_w, gate_up_buf, M,
                                             mlp_gemm_ws, kMuseW4A16WorkspaceBytes, s,
                                             /*pdl_wait=*/true, /*pdl_trigger=*/true);
                            fused_swiglu_bf16(gate_up_buf, mlp_mid_buf, M, I, s,
                                              /*pdl_wait=*/true, /*pdl_trigger=*/true);
                        }
                        {
                            MuseStageGuard g(profiler, MuseStageProfileId::Down, s);
                            nvfp4_gemm_w4a16(mlp_mid_buf, dn_w, proj_out_buf, M,
                                             mlp_gemm_ws, kMuseW4A16WorkspaceBytes, s,
                                             /*pdl_wait=*/true, /*pdl_trigger=*/true);
                        }
                    }
                }
            } // mlp_scope closes -> norm-nvfp4 & mlp scratch reclaimed!

            // Fused PostFFNorm (1+w, eps=1e-8) + Residual + NextInputNorm (1+w, eps=1e-5)
            // OR on layer 51: Fused PostFFNorm (1+w, eps=1e-8) + Residual + FinalNorm (w ONLY, eps=1e-5)!
            {
                MuseStageGuard g(profiler, MuseStageProfileId::Norm, s);
                const bool is_last = (layer_idx + 1u == kMuseNumLayers);
                GqaFusedNormResidualParams fn{};
                fn.x_inout = x_hidden;
                fn.y_in = proj_out_buf;
                fn.w_post = reinterpret_cast<const __nv_bfloat16*>(L.post_feedforward_layernorm);
                fn.w_pre = is_last
                               ? reinterpret_cast<const __nv_bfloat16*>(weights->final_norm())
                               : reinterpret_cast<const __nv_bfloat16*>(
                                     weights->layer(layer_idx + 1u).input_layernorm);
                fn.norm_out = norm_buf;
                fn.num_tokens = M;
                fn.hidden_size = H;
                fn.post_eps = kMusePostNormEps;
                fn.pre_eps = kMuseRmsNormEps;
                fn.post_unit_offset = MuseVerifiedMath::kLayerNormUnitOffset; // (1.0f + w)
                fn.pre_unit_offset = is_last ? MuseVerifiedMath::kFinalNormUnitOffset // w ONLY (verified #83!)
                                             : MuseVerifiedMath::kLayerNormUnitOffset; // (1.0f + w)
                fn.pdl_wait = true;
                fn.pdl_trigger = true;
                launch_gqa_fused_norm_residual(fn, s);
            }

            // Target-layer hidden state capture at layers {1, 13, 25, 37, 49} for DFlash2-16!
            if (in.dflash_target_hidden_out != nullptr) {
                const int cap_slot = muse_dflash_target_slot(layer_idx);
                if (cap_slot >= 0) {
                    launch_muse_dflash2_capture_layer(
                        x_hidden,
                        static_cast<__nv_bfloat16*>(in.dflash_target_hidden_out),
                        M,
                        cap_slot,
                        s);
                    if (layer_idx == 49u && mode == MuseForwardMode::DFlashVerify &&
                        precompute_starts != nullptr && dflash != nullptr) {
                        aux.l49_done_evt.record(s);
                        Q4_CHECK(cudaStreamWaitEvent(aux.stream.get(), aux.l49_done_evt.get(), 0));
                        dflash->precompute_context_kv_ragged(
                            static_cast<const nv_bfloat16*>(in.dflash_target_hidden_out),
                            M, B, in.cu_seqlens_q, in.seq_ids, precompute_starts,
                            aux.blas.get(), aux.stream.get());
                        aux.precompute_done_evt.record(aux.stream.get());
                    }
                }
            }
        } // end 52-layer loop

        // Final step: Selective row gather + Fused W4A16 LM Head (+ multiplier + softcap=20.0).
        const int num_emit = (in.num_emit_seqs >= 0)
                                 ? in.num_emit_seqs
                                 : ((mode == MuseForwardMode::DFlashVerify) ? M : B);
        if (num_emit <= 0) {
            return;
        }

        const __nv_bfloat16* lm_in = norm_buf;
        if (mode == MuseForwardMode::Prefill || mode == MuseForwardMode::Mixed) {
            if (in.emit_token_indices != nullptr || num_emit != M) {
                __nv_bfloat16* emit_buf =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(num_emit) * H);
                const int hidden_vec8 = H / 8;
                const dim3 block(256, 1, 1);
                const dim3 grid((hidden_vec8 + 255) / 256, static_cast<unsigned>(num_emit), 1);
                muse_gather_emit_rows_bf16_kernel<<<grid, block, 0, s>>>(
                    norm_buf, in.emit_token_indices, in.cu_seqlens_q, emit_buf, num_emit, hidden_vec8);
                Q4_CHECK_CUDA_LAUNCH();
                lm_in = emit_buf;
            }
        }

        const Nvfp4WeightView lm_w = to_nvfp4_view(weights->lm_head());
        const Nvfp4LmHeadEpilogue epilogue{kMuseOutputMultiplier, kMuseFinalLogitSoftcap};

        {
            MuseStageGuard g(profiler, MuseStageProfileId::LmHead, s);
            if (topk_vals_out != nullptr && topk_ids_out != nullptr) {
                const int eff_k = std::clamp(top_k, 1, kNvfp4LmHeadMaxTopK);
                const size_t ws_bytes = nvfp4_lm_head_workspace_bytes(
                    static_cast<size_t>(num_emit), kMuseVocabSize, static_cast<size_t>(eff_k));
                void* lm_ws = arena->alloc_bytes(ws_bytes);
                nvfp4_lm_head_topk(lm_in, lm_w, topk_vals_out, topk_ids_out,
                                   num_emit, eff_k, epilogue, lm_ws, ws_bytes, s, /*pdl_wait=*/true);
            } else if (logits_out == nullptr && token_ids_out != nullptr) {
                // Fused greedy argmax fast path: ZERO [M, 202048] logits DRAM!
                const size_t ws_bytes = nvfp4_lm_head_workspace_bytes(
                    static_cast<size_t>(num_emit), kMuseVocabSize, 1u);
                void* lm_ws = arena->alloc_bytes(ws_bytes);
                nvfp4_lm_head_greedy_argmax(lm_in, lm_w, token_ids_out,
                                            num_emit, epilogue, lm_ws, ws_bytes, s, /*pdl_wait=*/true);
            } else if (logits_out != nullptr) {
                nvfp4_lm_head_logits(lm_in, lm_w, nullptr, logits_out,
                                     num_emit, epilogue, nullptr, 0, s, /*pdl_wait=*/true);
                if (token_ids_out != nullptr) {
                    const SamplingConfig scfg{
                        in.sampling.greedy ? 0.0f : in.sampling.temperature,
                        in.sampling.top_k,
                        in.sampling.top_p,
                        in.sampling.min_p,
                        in.sampling.repetition_penalty,
                        in.sampling.frequency_penalty,
                        in.sampling.presence_penalty};
                    const auto sws_layout =
                        plan_sampler_workspace(static_cast<int>(kMuseVocabSize), kSamplerBlocksPerRow);
                    void* sws = arena->alloc_bytes(sws_layout.total_bytes);
                    for (int r = 0; r < num_emit; ++r) {
                        launch_sample_bf16(
                            logits_out + static_cast<size_t>(r) * kMuseVocabSize,
                            token_ids_out + r,
                            scfg,
                            (r == 0) ? in.prompt_ids_i32 : nullptr,
                            (r == 0) ? in.prompt_len : 0,
                            (r == 0) ? in.output_ids_i32 : nullptr,
                            (r == 0) ? in.output_len : 0,
                            in.sampling.uniform_u,
                            static_cast<int>(kMuseVocabSize),
                            sws,
                            sws_layout.total_bytes,
                            s);
                    }
                }
            }
        }
    }

    static uint64_t decode_graph_key(size_t bucket, bool topk_mode) noexcept {
        return (static_cast<uint64_t>(bucket) << 1u) | (topk_mode ? 1ULL : 0ULL);
    }

    static uint64_t verify_graph_key(int32_t b, int32_t blk, bool stoch, int top_k) noexcept {
        return (static_cast<uint64_t>(b) << 24u) |
               (static_cast<uint64_t>(blk) << 16u) |
               (static_cast<uint64_t>(top_k & 0xFF) << 1u) |
               (stoch ? 1ULL : 0ULL);
    }

    MuseForwardInputs make_decode_graph_inputs(size_t bucket) const noexcept {
        MuseForwardInputs in{};
        in.token_ids = decode_io.token_ids;
        in.positions = decode_io.positions;
        in.seq_ids = decode_io.seq_ids;
        in.swa_slot_ids = decode_io.swa_slot_ids;
        in.seq_lens = decode_io.seq_lens;
        in.block_table = decode_io.block_table;
        in.num_seqs = static_cast<int>(bucket);
        in.total_tokens = static_cast<int>(bucket);
        in.max_pages = static_cast<int>(decode_io.max_pages);
        in.max_kv_len = 0; // Wave-aligned fixed split_k inside CUDA Graph
        in.num_emit_seqs = static_cast<int>(bucket);
        return in;
    }
};

// ============================================================================
// MuseEngine Public Methods
// ============================================================================
MuseEngine::MuseEngine(MuseEngineConfig cfg)
    : impl_(std::make_unique<Impl>(std::move(cfg))) {}

MuseEngine::~MuseEngine() = default;

void MuseEngine::reconfigure_runtime(MuseEngineConfig next) {
    auto& e = *impl_;
    if (next.model_dir != e.cfg.model_dir || next.dflash_model_dir != e.cfg.dflash_model_dir ||
        next.use_w4a4_mlp != e.cfg.use_w4a4_mlp) {
        throw std::invalid_argument("Muse runtime update cannot change loaded weights");
    }
    const auto plan = plan_muse_engine_memory(next);
    if (!plan.fits_vram) throw std::invalid_argument("Muse runtime exceeds device capacity");

    e.stream.synchronize();
    e.transfer_stream.synchronize();
    if (e.aux.stream) e.aux.stream.synchronize();

    // Captured graphs refer to the old arena, page tables and KV addresses.
    e.decode_graphs.clear();
    e.verify_graphs.clear();
    for (auto& row : e.w2_status) std::fill_n(row, kMuseDFlashMaxVerifyBatch + 1, 0);
    e.decode_io = {};
    e.verify_io = {};
    e.decode_io_storage = {};
    e.verify_io_storage = {};
    e.arena.reset();
    e.swa_kv_pool.reset();
    e.global_kv_pool.reset();
    e.iota_seq_ids_dev.reset();
    if (e.dflash) e.dflash->resize_kv_slots(0, e.stream.get());

    e.cfg = std::move(next);
    e.plan = plan;
    e.allocate_runtime_storage();
    if (e.dflash) e.dflash->resize_kv_slots(e.plan.max_swa_slots, e.stream.get());
    e.stream.synchronize();
}

const MuseEngineConfig& MuseEngine::config() const noexcept { return impl_->cfg; }
const MuseEngineMemoryPlan& MuseEngine::memory_plan() const noexcept { return impl_->plan; }
const ColdStartProfile& MuseEngine::cold_start_profile() const noexcept { return impl_->cold_start; }
cudaStream_t MuseEngine::primary_stream() const noexcept { return impl_->stream.get(); }

bool MuseEngine::has_dflash2() const noexcept {
    return impl_->dflash != nullptr;
}

size_t MuseEngine::dflash_block_size() const noexcept {
    return impl_->cfg.dflash_block_size;
}

const MuseDecodeGraphIO& MuseEngine::decode_graph_io() const noexcept { return impl_->decode_io; }
const MuseDFlashVerifyIO& MuseEngine::dflash_verify_io() const noexcept { return impl_->verify_io; }

void MuseEngine::forward_prefill(const MuseForwardInputs& in,
                                 nv_bfloat16* logits_out,
                                 int32_t* token_ids_out,
                                 cudaStream_t stream) {
    std::string err;
    if (!validate_muse_forward_inputs(in, &err)) {
        throw std::invalid_argument("MuseEngine::forward_prefill: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_52_layers(in, MuseForwardMode::Prefill, 1,
                         logits_out, token_ids_out, nullptr, nullptr, 0, s);
    impl_->profiler.flush_step(s);
}

void MuseEngine::forward_prefill_topk(const MuseForwardInputs& in,
                                      float* topk_vals_out,
                                      int32_t* topk_ids_out,
                                      int top_k,
                                      cudaStream_t stream) {
    std::string err;
    if (!validate_muse_forward_inputs(in, &err)) {
        throw std::invalid_argument("MuseEngine::forward_prefill_topk: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_52_layers(in, MuseForwardMode::Prefill, 1,
                         nullptr, nullptr, topk_vals_out, topk_ids_out, top_k, s);
    impl_->profiler.flush_step(s);
}

void MuseEngine::forward_mixed(const MuseForwardInputs& in,
                               nv_bfloat16* logits_out,
                               int32_t* token_ids_out,
                               cudaStream_t stream) {
    const int32_t prefill_max_kv_len_hint = detail::take_muse_mixed_prefill_max_kv_len_hint();
    std::string err;
    if (!validate_muse_forward_inputs(in, &err)) {
        throw std::invalid_argument("MuseEngine::forward_mixed: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_52_layers(in, MuseForwardMode::Mixed, 1,
                         logits_out, token_ids_out, nullptr, nullptr, 0, s,
                         nullptr, prefill_max_kv_len_hint);
    impl_->profiler.flush_step(s);
}

void MuseEngine::forward_mixed_topk(const MuseForwardInputs& in,
                                    float* topk_vals_out,
                                    int32_t* topk_ids_out,
                                    int top_k,
                                    cudaStream_t stream) {
    const int32_t prefill_max_kv_len_hint = detail::take_muse_mixed_prefill_max_kv_len_hint();
    std::string err;
    if (!validate_muse_forward_inputs(in, &err)) {
        throw std::invalid_argument("MuseEngine::forward_mixed_topk: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_52_layers(in, MuseForwardMode::Mixed, 1,
                         nullptr, nullptr, topk_vals_out, topk_ids_out, top_k, s,
                         nullptr, prefill_max_kv_len_hint);
    impl_->profiler.flush_step(s);
}

void MuseEngine::forward_decode(const MuseForwardInputs& in,
                                nv_bfloat16* logits_out,
                                int32_t* token_ids_out,
                                cudaStream_t stream) {
    std::string err;
    if (!validate_muse_forward_inputs(in, &err)) {
        throw std::invalid_argument("MuseEngine::forward_decode: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_52_layers(in, MuseForwardMode::Decode, 1,
                         logits_out, token_ids_out, nullptr, nullptr, 0, s);
    impl_->profiler.flush_step(s);
}

void MuseEngine::forward_decode_topk(const MuseForwardInputs& in,
                                     float* topk_vals_out,
                                     int32_t* topk_ids_out,
                                     int top_k,
                                     cudaStream_t stream) {
    std::string err;
    if (!validate_muse_forward_inputs(in, &err)) {
        throw std::invalid_argument("MuseEngine::forward_decode_topk: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_52_layers(in, MuseForwardMode::Decode, 1,
                         nullptr, nullptr, topk_vals_out, topk_ids_out, top_k, s);
    impl_->profiler.flush_step(s);
}

bool MuseEngine::has_decode_graph(size_t bucket, bool topk_mode) const noexcept {
    const uint64_t key = Impl::decode_graph_key(bucket, topk_mode);
    return impl_->decode_graphs.contains(key);
}

bool MuseEngine::capture_decode_graph(size_t bucket, bool topk_mode, int top_k) {
    if (!impl_->cfg.enable_cuda_graphs || bucket == 0 || bucket > impl_->decode_io.max_batch) {
        return false;
    }
    const uint64_t key = Impl::decode_graph_key(bucket, topk_mode);
    if (impl_->decode_graphs.contains(key)) {
        return true;
    }

    struct ProfilerPauseGuard {
        MuseStageProfiler& prof;
        bool prev_enabled;
        explicit ProfilerPauseGuard(MuseStageProfiler& p)
            : prof(p), prev_enabled(p.enabled()) {
            if (prev_enabled) prof.set_enabled(false);
        }
        ~ProfilerPauseGuard() noexcept {
            if (prev_enabled) {
                try {
                    prof.set_enabled(true);
                } catch (...) {
                }
            }
        }
    } prof_guard(impl_->profiler);

    const MuseForwardInputs in = impl_->make_decode_graph_inputs(bucket);
    cudaStream_t s = impl_->stream.get();

    // 1 eager warmup run to ensure cublasLt caches & lazy driver state are warm before capture.
    impl_->run_52_layers(in, MuseForwardMode::Decode, 1,
                         nullptr,
                         topk_mode ? nullptr : impl_->decode_io.out_token_ids,
                         topk_mode ? impl_->decode_io.out_topk_vals : nullptr,
                         topk_mode ? impl_->decode_io.out_topk_ids : nullptr,
                         top_k, s);
    impl_->stream.synchronize();

    try {
        impl_->decode_graphs.capture(
            key,
            s,
            [&]() {
                impl_->run_52_layers(in, MuseForwardMode::Decode, 1,
                                     nullptr,
                                     topk_mode ? nullptr : impl_->decode_io.out_token_ids,
                                     topk_mode ? impl_->decode_io.out_topk_vals : nullptr,
                                     topk_mode ? impl_->decode_io.out_topk_ids : nullptr,
                                     top_k, s);
            },
            cudaStreamCaptureModeRelaxed);
    } catch (...) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

void MuseEngine::launch_decode_graph(size_t bucket, bool topk_mode, cudaStream_t stream) {
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    // When stage micro-profiling is active, execute eagerly so per-stage CUDA events record!
    if (impl_->profiler.enabled()) {
        const MuseForwardInputs in = impl_->make_decode_graph_inputs(bucket);
        impl_->run_52_layers(in, MuseForwardMode::Decode, 1,
                             nullptr,
                             topk_mode ? nullptr : impl_->decode_io.out_token_ids,
                             topk_mode ? impl_->decode_io.out_topk_vals : nullptr,
                             topk_mode ? impl_->decode_io.out_topk_ids : nullptr,
                             64, s);
        impl_->profiler.flush_step(s);
        return;
    }
    const uint64_t key = Impl::decode_graph_key(bucket, topk_mode);
    if (!impl_->decode_graphs.launch(key, s)) {
        throw std::runtime_error("MuseEngine::launch_decode_graph: bucket not captured");
    }
}

void MuseEngine::dflash_reset_slot(int32_t swa_slot, cudaStream_t stream) {
    if (!impl_->dflash || swa_slot < 0) return;
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->dflash->reset_kv_slot(swa_slot, s);
}

void MuseEngine::dflash_commit_context(int32_t swa_slot,
                                       const nv_bfloat16* target_hidden_5l,
                                       int32_t num_tokens,
                                       int32_t start_pos,
                                       cudaStream_t stream) {
    if (!impl_->dflash || num_tokens <= 0 || target_hidden_5l == nullptr) return;
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    // Prefill context KV commit is separate from steady-state DFlashDraft drafting.
    MuseStageGuard g(impl_->profiler, MuseStageProfileId::Verify, s);
    impl_->dflash->commit_context_kv(
        target_hidden_5l, num_tokens, swa_slot, start_pos, impl_->blas.get(), s);
}

void MuseEngine::dflash_draft_step(const int32_t* swa_slots_dev,
                                   const int32_t* anchor_tokens_dev,
                                   const int32_t* anchor_positions_dev,
                                   int32_t batch_size,
                                   int32_t* draft_tokens_out_dev,
                                   int32_t* cand_ids_out_dev,
                                   float* draft_probs_out_dev,
                                   cudaStream_t stream,
                                   const int32_t* valid_starts_dev,
                                   const float* temperatures_dev,
                                   const float* top_ps_dev,
                                   const double* selector_uniforms_dev) {
    if (!impl_->dflash || batch_size <= 0) return;
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    MuseStageGuard g(impl_->profiler, MuseStageProfileId::DFlashDraft, s);

    MuseDFlash2DraftParams p{};
    p.target_embed_tokens = to_nvfp4_view(impl_->weights->embed_tokens());
    p.target_lm_head = to_nvfp4_view(impl_->weights->lm_head());
    p.embed_scale = 1.0f; // RAW un-normed embed_tokens for DFlash2-16 (verified #90!)
    p.lm_head_epilogue = Nvfp4LmHeadEpilogue{1.0f, 0.0f}; // RAW unscaled lm_head (verified #90!)
    p.anchor_token_ids = anchor_tokens_dev;
    p.kv_slots = swa_slots_dev;
    p.prefix_lens = anchor_positions_dev;
    p.kv_valid_starts = valid_starts_dev;
    p.batch_size = batch_size;
    p.block_size = static_cast<int>(impl_->cfg.dflash_block_size);
    p.greedy = (draft_probs_out_dev == nullptr && temperatures_dev == nullptr);
    p.temperatures = temperatures_dev;
    p.top_ps = top_ps_dev;
    p.selector_uniforms = selector_uniforms_dev;
    p.out_draft_tokens = draft_tokens_out_dev;
    p.out_cand_ids = cand_ids_out_dev;
    p.out_draft_probs = draft_probs_out_dev;
    if (s == impl_->stream.get() && impl_->aux.stream) {
        p.aux_stream = impl_->aux.stream.get();
        p.aux_blas = impl_->aux.blas.get();
        p.fork_event = impl_->aux.fork_event.get();
        p.join_event = impl_->aux.join_event.get();
    }
    impl_->dflash->draft_block(p, impl_->blas.get(), s);
}

void MuseEngine::scatter_dflash_verified(int32_t batch_size) {
    auto& e = *impl_;
    auto& v = e.verify_io;
    if (!e.dflash || batch_size < 1 || static_cast<size_t>(batch_size) > v.max_batch) {
        throw std::invalid_argument("MuseEngine::scatter_dflash_verified: invalid batch size");
    }
    e.dflash->scatter_precomputed_kv_ragged_device(
        batch_size * static_cast<int>(v.block_size),
        batch_size,
        v.cu_seqlens_q,
        v.seq_ids,
        v.scatter_count_dev,
        v.swa_slot_ids,
        v.start_pos_dev,
        e.stream.get());
}

void MuseEngine::compact_dflash_draft_slots(uint32_t src_lanes_packed,
                                            int32_t new_batch,
                                            bool copy_stochastic,
                                            cudaStream_t stream) {
    auto& e = *impl_;
    auto& v = e.verify_io;
    if (!e.dflash || new_batch < 1 || static_cast<size_t>(new_batch) > v.max_batch ||
        v.block_size < 2u || v.block_size > kMuseDFlashMaxBlockSize) {
        throw std::invalid_argument("MuseEngine::compact_dflash_draft_slots: invalid args");
    }
    cudaStream_t s = (stream != nullptr) ? stream : e.stream.get();
    const int32_t K = static_cast<int32_t>(v.block_size - 1u);
    muse_compact_dflash_drafts_kernel<<<1, 256, 0, s>>>(
        v.next_draft_tokens_dev,
        v.next_cand_ids_dev,
        v.next_draft_probs_dev,
        src_lanes_packed,
        new_batch,
        K,
        copy_stochastic ? 1 : 0);
    Q4_CHECK_CUDA_LAUNCH();
}

void MuseEngine::forward_dflash_verify_and_draft(int32_t B,
                                                 bool cpu_verify,
                                                 bool topk,
                                                 bool seed) {
    auto& e = *impl_;
    auto& v = e.verify_io;
    const int S = static_cast<int>(v.block_size);
    if (!e.dflash || B < 1 || static_cast<size_t>(B) > v.max_batch || S < 2 || S > 16 ||
        v.block_size != e.cfg.dflash_block_size) {
        throw std::invalid_argument("MuseEngine::forward_dflash_verify_and_draft: invalid args");
    }
    const int M = B * S;
    const cudaStream_t s = e.stream.get();

    // Bootstrap (when no resident proposal exists) or CPU-verify draft step.
    // Note: in combined GPU stochastic mode (!cpu_verify && topk), bootstrap uses
    // seed_selector_uniforms_dev while the chained next draft inside the graph uses
    // selector_uniforms_dev (statistically independent!).
    if (seed || cpu_verify) {
        dflash_draft_step(v.swa_slot_ids,
                          v.anchor_dev,
                          v.start_pos_dev,
                          B,
                          v.next_draft_tokens_dev,
                          topk ? v.next_cand_ids_dev : nullptr,
                          topk ? v.next_draft_probs_dev : nullptr,
                          s,
                          v.valid_start_dev,
                          topk ? v.temperatures_dev : nullptr,
                          topk ? v.top_ps_dev : nullptr,
                          topk ? (cpu_verify ? v.selector_uniforms_dev : v.seed_selector_uniforms_dev)
                               : nullptr);
    }

    MuseForwardInputs in{};
    in.token_ids = v.token_ids;
    in.positions = v.positions;
    in.seq_ids = v.seq_ids;
    in.swa_slot_ids = v.swa_slot_ids;
    in.cu_seqlens_q = v.cu_seqlens_q;
    in.seq_lens = v.seq_lens;
    in.block_table = v.block_table;
    in.num_seqs = B;
    in.total_tokens = M;
    in.num_emit_seqs = M;
    in.max_pages = static_cast<int>(v.max_pages);
    in.max_kv_len = 0;
    in.dflash_target_hidden_out = v.captured_hidden;

    auto enqueue = [&]() {
        {
            MuseStageGuard g(e.profiler, MuseStageProfileId::Verify, s);
            muse_pack_verify_kernel<<<B, 32, 0, s>>>(
                v.start_pos_dev, v.anchor_dev, v.next_draft_tokens_dev, v.draft_tokens_dev,
                v.token_ids, v.positions, v.seq_ids, v.seq_lens, v.cu_seqlens_q, B, S);
            Q4_CHECK_CUDA_LAUNCH();
        }
        e.run_52_layers(in, MuseForwardMode::DFlashVerify, S, nullptr,
                        topk ? nullptr : v.target_tokens_out,
                        topk ? v.target_topk_vals_out : nullptr,
                        topk ? v.target_topk_ids_out : nullptr,
                        64, s, v.start_pos_dev);
        {
            MuseStageGuard g(e.profiler, MuseStageProfileId::Verify, s);
            if (!cpu_verify) {
                if (!topk) {
                    muse_dflash_verify_greedy_kernel<<<B, 32, 0, s>>>(
                        v.target_tokens_out, v.draft_tokens_dev, v.start_pos_dev, v.remaining_dev,
                        v.stop_count_dev, v.stops_dev, v.out_verify_dev,
                        v.next_anchor_tokens_dev, v.scatter_count_dev, v.draft_prefix_dev, S);
                    Q4_CHECK_CUDA_LAUNCH();
                } else {
                    muse_dflash_verify_stochastic_kernel<<<B, 256, 0, s>>>(
                        v.target_topk_vals_out, v.target_topk_ids_out, v.draft_tokens_dev,
                        v.next_cand_ids_dev, v.next_draft_probs_dev, v.temperatures_dev,
                        v.top_ks_dev, v.target_top_ps_dev, v.u_accept_dev, v.u_sample_dev,
                        v.start_pos_dev, v.remaining_dev, v.stop_count_dev, v.stops_dev,
                        v.out_verify_dev, v.next_anchor_tokens_dev,
                        v.scatter_count_dev, v.draft_prefix_dev, S, 64);
                    Q4_CHECK_CUDA_LAUNCH();
                }
            }
            Q4_CHECK(cudaStreamWaitEvent(s, e.aux.precompute_done_evt.get(), 0));
            if (!cpu_verify) {
                scatter_dflash_verified(B);
            }
        }
        if (cpu_verify) return;
        dflash_draft_step(v.swa_slot_ids, v.next_anchor_tokens_dev, v.draft_prefix_dev,
                          B, v.next_draft_tokens_dev,
                          topk ? v.next_cand_ids_dev : nullptr,
                          topk ? v.next_draft_probs_dev : nullptr,
                          s, v.valid_start_dev,
                          topk ? v.temperatures_dev : nullptr,
                          topk ? v.top_ps_dev : nullptr,
                          topk ? v.selector_uniforms_dev : nullptr);
    };

    if (!e.cfg.enable_cuda_graphs || e.profiler.enabled()) {
        enqueue();
        e.profiler.flush_step(s);
        return;
    }

    const int mode = cpu_verify ? (topk ? 2 : 1) : (topk ? 3 : 0);
    const uint64_t key = (static_cast<uint64_t>(mode + 1) << 56u) |
                         Impl::verify_graph_key(B, S, topk, 64);
    if (e.verify_graphs.launch(key, s)) {
        return;
    }
    auto& status = e.w2_status[mode][B];
    if (status != 1u) {
        enqueue(); // Live round + warmup (result D2H sync completes warmup cleanly!)
        if (status == 0u) status = 1u;
        return;
    }
    status = 2u;
    const CudaGraphExec* cached = nullptr;
    try {
        cached = &e.verify_graphs.capture(
            key, s, enqueue, cudaStreamCaptureModeRelaxed);
    } catch (const std::runtime_error& ex) {
        const cudaError_t err = cudaGetLastError();
        const std::string_view msg(ex.what());
        const bool unsupported_begin =
            (err == cudaErrorStreamCaptureUnsupported) ||
            (msg.find("cudaStreamBeginCapture") != std::string_view::npos &&
             msg.find(cudaGetErrorString(cudaErrorStreamCaptureUnsupported)) !=
                 std::string_view::npos);
        const bool unsupported_inst =
            (err == cudaErrorNotSupported) ||
            (msg.find("cudaGraphInstantiate") != std::string_view::npos &&
             msg.find(cudaGetErrorString(cudaErrorNotSupported)) != std::string_view::npos);
        if (unsupported_begin || unsupported_inst) {
            enqueue();
            return;
        }
        throw;
    }
    cached->launch(s);
}

void MuseEngine::copy_kv_page_async(PageId dst_page,
                                    PageId src_page,
                                    size_t valid_tokens,
                                    cudaStream_t stream) {
    (void)valid_tokens;
    if (dst_page == src_page || dst_page < 0 || src_page < 0) return;
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    const size_t page_bytes = impl_->plan.kv_page_bytes;
    auto* base = impl_->global_kv_pool.get();
    Q4_CHECK(cudaMemcpyAsync(
        base + static_cast<size_t>(dst_page) * page_bytes,
        base + static_cast<size_t>(src_page) * page_bytes,
        page_bytes,
        cudaMemcpyDeviceToDevice,
        s));
}

void MuseEngine::copy_swa_slot_async(int32_t dst_slot,
                                     int32_t src_slot,
                                     cudaStream_t stream) {
    if (dst_slot == src_slot || dst_slot < 0 || src_slot < 0) return;
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    auto* base = impl_->swa_kv_pool.get();
    Q4_CHECK(cudaMemcpyAsync(
        base + static_cast<size_t>(dst_slot) * kMuseSwaSlotBytes,
        base + static_cast<size_t>(src_slot) * kMuseSwaSlotBytes,
        kMuseSwaSlotBytes,
        cudaMemcpyDeviceToDevice,
        s));
    if (impl_->dflash) {
        impl_->dflash->copy_kv_slot(src_slot, dst_slot, s);
    }
}

size_t MuseEngine::serialized_kv_page_bytes(size_t valid_tokens) const noexcept {
    return muse_serialized_kv_page_bytes(impl_->cfg.global_kv_dtype, valid_tokens);
}

size_t MuseEngine::serialized_swa_slot_bytes(size_t committed_pos) const noexcept {
    return muse_serialized_swa_slot_bytes(committed_pos);
}

bool MuseEngine::export_kv_page_to_host(PageId page,
                                        size_t valid_tokens,
                                        void* host_dst,
                                        size_t dst_bytes) {
    if (!impl_->global_kv_pool || !impl_->transfer_stream || !impl_->transfer_sync_event) {
        return false;
    }
    if (page < 0 || static_cast<size_t>(page) >= impl_->plan.max_kv_pages ||
        valid_tokens > kMusePageTokens) {
        return false;
    }
    if (valid_tokens == 0u) {
        return true;
    }
    const size_t need = serialized_kv_page_bytes(valid_tokens);
    if (host_dst == nullptr || dst_bytes < need) {
        return false;
    }
    if (cudaEventRecord(impl_->transfer_sync_event.get(), impl_->stream.get()) != cudaSuccess) {
        return false;
    }
    if (cudaStreamWaitEvent(impl_->transfer_stream.get(), impl_->transfer_sync_event.get(), 0) !=
        cudaSuccess) {
        return false;
    }

    const auto* dev_page =
        impl_->global_kv_pool.get() + static_cast<size_t>(page) * impl_->plan.kv_page_bytes;
    cudaError_t st = cudaSuccess;
    if (valid_tokens == kMusePageTokens) {
        st = cudaMemcpyAsync(host_dst, dev_page, need, cudaMemcpyDeviceToHost,
                             impl_->transfer_stream.get());
    } else if (impl_->cfg.global_kv_dtype == MuseGlobalKvDtype::Nvfp4) {
        // Layout: [max_pages, 13_global_layers, 256_tokens, 2_kv_heads, 144B]
        constexpr size_t kTokBytes = kMuseNumKvHeads * (2u * kMuseGlobalKvNvfp4HeadBytes);
        constexpr size_t kDevPitch = kMusePageTokens * kTokBytes;
        const size_t width = valid_tokens * kTokBytes;
        st = cudaMemcpy2DAsync(host_dst, width, dev_page, kDevPitch, width,
                               kMuseNumGlobalLayers, cudaMemcpyDeviceToHost,
                               impl_->transfer_stream.get());
    } else {
        // Layout: [max_pages, 13_global_layers, 2(K/V), 256_tokens, 2_kv_heads, 128_dim] BF16
        constexpr size_t kTokBytes = kMuseNumKvHeads * kMuseHeadDim * 2u;
        constexpr size_t kDevPitch = kMusePageTokens * kTokBytes;
        const size_t width = valid_tokens * kTokBytes;
        st = cudaMemcpy2DAsync(host_dst, width, dev_page, kDevPitch, width,
                               kMuseNumGlobalLayers * 2u, cudaMemcpyDeviceToHost,
                               impl_->transfer_stream.get());
    }
    if (st != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(impl_->transfer_stream.get()) == cudaSuccess;
}

bool MuseEngine::import_kv_page_from_host(PageId page,
                                          size_t valid_tokens,
                                          const void* host_src,
                                          size_t src_bytes) {
    if (!impl_->global_kv_pool || !impl_->transfer_stream) {
        return false;
    }
    if (page < 0 || static_cast<size_t>(page) >= impl_->plan.max_kv_pages ||
        valid_tokens > kMusePageTokens) {
        return false;
    }
    if (valid_tokens == 0u) {
        return true;
    }
    const size_t need = serialized_kv_page_bytes(valid_tokens);
    if (host_src == nullptr || src_bytes < need) {
        return false;
    }

    auto* dev_page =
        impl_->global_kv_pool.get() + static_cast<size_t>(page) * impl_->plan.kv_page_bytes;
    cudaError_t st = cudaSuccess;
    if (valid_tokens == kMusePageTokens) {
        st = cudaMemcpyAsync(dev_page, host_src, need, cudaMemcpyHostToDevice,
                             impl_->transfer_stream.get());
    } else if (impl_->cfg.global_kv_dtype == MuseGlobalKvDtype::Nvfp4) {
        // Layout: [max_pages, 13_global_layers, 256_tokens, 2_kv_heads, 144B]
        constexpr size_t kTokBytes = kMuseNumKvHeads * (2u * kMuseGlobalKvNvfp4HeadBytes);
        constexpr size_t kDevPitch = kMusePageTokens * kTokBytes;
        const size_t width = valid_tokens * kTokBytes;
        st = cudaMemcpy2DAsync(dev_page, kDevPitch, host_src, width, width,
                               kMuseNumGlobalLayers, cudaMemcpyHostToDevice,
                               impl_->transfer_stream.get());
    } else {
        // Layout: [max_pages, 13_global_layers, 2(K/V), 256_tokens, 2_kv_heads, 128_dim] BF16
        constexpr size_t kTokBytes = kMuseNumKvHeads * kMuseHeadDim * 2u;
        constexpr size_t kDevPitch = kMusePageTokens * kTokBytes;
        const size_t width = valid_tokens * kTokBytes;
        st = cudaMemcpy2DAsync(dev_page, kDevPitch, host_src, width, width,
                               kMuseNumGlobalLayers * 2u, cudaMemcpyHostToDevice,
                               impl_->transfer_stream.get());
    }
    if (st != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(impl_->transfer_stream.get()) == cudaSuccess;
}

bool MuseEngine::export_swa_slot_to_host(int32_t swa_slot,
                                         size_t committed_pos,
                                         void* host_dst,
                                         size_t dst_bytes) {
    if (!impl_->swa_kv_pool || !impl_->transfer_stream || !impl_->transfer_sync_event) {
        return false;
    }
    if (swa_slot < 0 || static_cast<size_t>(swa_slot) >= impl_->plan.max_swa_slots) {
        return false;
    }
    const size_t win = std::min<size_t>(committed_pos, kMuseSlidingWindow);
    if (win == 0u) {
        return true;
    }
    const size_t need = serialized_swa_slot_bytes(committed_pos);
    if (host_dst == nullptr || dst_bytes < need) {
        return false;
    }
    if (cudaEventRecord(impl_->transfer_sync_event.get(), impl_->stream.get()) != cudaSuccess) {
        return false;
    }
    if (cudaStreamWaitEvent(impl_->transfer_stream.get(), impl_->transfer_sync_event.get(), 0) !=
        cudaSuccess) {
        return false;
    }

    // SwaRingKvView::make_combined layout:
    //   [max_swa_slots, 39_local_layers, 2(K/V), 4096_ring, 2_kv_heads, 128_dim] BF16
    // Ring index formula: pos % kMuseSwaRingCapacity (4096).
    constexpr size_t kHalfLayers = kMuseNumLocalLayers * 2u;
    constexpr size_t kTokBytes = kMuseNumKvHeads * kMuseHeadDim * 2u;
    constexpr size_t kDevPitch = kMuseSwaRingCapacity * kTokBytes;
    const size_t host_pitch = win * kTokBytes;

    const size_t start_pos = committed_pos - win;
    const size_t ring_start = start_pos % kMuseSwaRingCapacity;
    const size_t first_len = std::min<size_t>(win, kMuseSwaRingCapacity - ring_start);
    const size_t second_len = win - first_len;

    const auto* dev_slot =
        impl_->swa_kv_pool.get() + static_cast<size_t>(swa_slot) * kMuseSwaSlotBytes;
    auto* host_out = static_cast<std::byte*>(host_dst);

    if (cudaMemcpy2DAsync(host_out, host_pitch,
                          dev_slot + ring_start * kTokBytes, kDevPitch,
                          first_len * kTokBytes, kHalfLayers,
                          cudaMemcpyDeviceToHost, impl_->transfer_stream.get()) != cudaSuccess) {
        return false;
    }
    if (second_len > 0u) {
        if (cudaMemcpy2DAsync(host_out + first_len * kTokBytes, host_pitch,
                              dev_slot, kDevPitch,
                              second_len * kTokBytes, kHalfLayers,
                              cudaMemcpyDeviceToHost, impl_->transfer_stream.get()) != cudaSuccess) {
            return false;
        }
    }
    return cudaStreamSynchronize(impl_->transfer_stream.get()) == cudaSuccess;
}

bool MuseEngine::import_swa_slot_from_host(int32_t swa_slot,
                                           size_t committed_pos,
                                           const void* host_src,
                                           size_t src_bytes) {
    if (!impl_->swa_kv_pool || !impl_->transfer_stream) {
        return false;
    }
    if (swa_slot < 0 || static_cast<size_t>(swa_slot) >= impl_->plan.max_swa_slots) {
        return false;
    }
    const size_t win = std::min<size_t>(committed_pos, kMuseSlidingWindow);
    if (win == 0u) {
        return true;
    }
    const size_t need = serialized_swa_slot_bytes(committed_pos);
    if (host_src == nullptr || src_bytes < need) {
        return false;
    }

    // SwaRingKvView::make_combined layout:
    //   [max_swa_slots, 39_local_layers, 2(K/V), 4096_ring, 2_kv_heads, 128_dim] BF16
    // Ring index formula: pos % kMuseSwaRingCapacity (4096).
    constexpr size_t kHalfLayers = kMuseNumLocalLayers * 2u;
    constexpr size_t kTokBytes = kMuseNumKvHeads * kMuseHeadDim * 2u;
    constexpr size_t kDevPitch = kMuseSwaRingCapacity * kTokBytes;
    const size_t host_pitch = win * kTokBytes;

    const size_t start_pos = committed_pos - win;
    const size_t ring_start = start_pos % kMuseSwaRingCapacity;
    const size_t first_len = std::min<size_t>(win, kMuseSwaRingCapacity - ring_start);
    const size_t second_len = win - first_len;

    auto* dev_slot =
        impl_->swa_kv_pool.get() + static_cast<size_t>(swa_slot) * kMuseSwaSlotBytes;
    const auto* host_in = static_cast<const std::byte*>(host_src);

    if (cudaMemcpy2DAsync(dev_slot + ring_start * kTokBytes, kDevPitch,
                          host_in, host_pitch,
                          first_len * kTokBytes, kHalfLayers,
                          cudaMemcpyHostToDevice, impl_->transfer_stream.get()) != cudaSuccess) {
        return false;
    }
    if (second_len > 0u) {
        if (cudaMemcpy2DAsync(dev_slot, kDevPitch,
                              host_in + first_len * kTokBytes, host_pitch,
                              second_len * kTokBytes, kHalfLayers,
                              cudaMemcpyHostToDevice, impl_->transfer_stream.get()) != cudaSuccess) {
            return false;
        }
    }
    return cudaStreamSynchronize(impl_->transfer_stream.get()) == cudaSuccess;
}

void MuseEngine::set_stage_profile_enabled(bool enabled) {
    impl_->profiler.set_enabled(enabled);
}

void MuseEngine::reset_stage_profile() {
    impl_->profiler.reset();
}

MuseStageProfileReport MuseEngine::stage_profile_report() const {
    return impl_->profiler.report();
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
