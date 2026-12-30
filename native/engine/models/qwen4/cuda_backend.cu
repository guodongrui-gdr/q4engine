#include "engine/models/qwen4/cuda_backend.hpp"
#include "engine/models/qwen4/cuda_backend_internal.hpp"
#include "engine/core/cuda_device.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cuda_runtime.h>
#include "engine/ops/gemm.hpp"
#include "engine/ops/sampler.hpp"
#endif

namespace q4::engine {

namespace {

inline void set_err(std::string* error, std::string msg) {
    if (error != nullptr) {
        *error = std::move(msg);
    }
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

std::unique_ptr<IEngineBackend> create_q4_engine_backend_impl(const BackendConfig& cfg,
                                                              std::string* error) {
    if (!cuda_backend_device_available(error)) {
        return nullptr;
    }
    try {
        return std::make_unique<Q4EngineBackend>(cfg);
    } catch (const std::exception& e) {
        set_err(error, std::string("Q4EngineBackend initialization failed: ") + e.what());
        return nullptr;
    } catch (...) {
        set_err(error, "Q4EngineBackend initialization failed with unknown exception");
        return nullptr;
    }
}

#ifdef Q4_ENGINE_LINK_CUDA
struct Q4CudaBackendAutoRegistrar {
    Q4CudaBackendAutoRegistrar() noexcept {
        register_q4_cuda_backend();
    }
};
const Q4CudaBackendAutoRegistrar kQ4CudaBackendAutoRegistrar{};
#endif // Q4_ENGINE_LINK_CUDA

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace

EngineConfig to_engine_config(const BackendConfig& cfg) {
    EngineConfig ec{};
    ec.model_dir = cfg.model_dir;
    ec.index_path = cfg.index_path;
    ec.max_batch_size = cfg.max_batch_size;
    ec.max_batched_tokens = cfg.max_batched_tokens;
    ec.max_kv_pages = cfg.max_kv_pages;
    ec.max_resident_states = cfg.max_resident_states;
    ec.gpu_memory_utilization = cfg.gpu_memory_utilization;
    ec.max_kv_pages_explicit = cfg.max_kv_pages_explicit;
    ec.force_ple_on_cpu = cfg.force_ple_on_cpu;
    ec.scratch_bytes =
        (cfg.scratch_arena_bytes == kDefaultScratchArenaBytes) ? 0 : cfg.scratch_arena_bytes;
    ec.enable_cuda_graphs = cfg.enable_cuda_graphs;
    ec.cache_prompt_hidden = cfg.mtp_depth == 0 && detail::env_flag_default_on("Q4_CACHE_PROMPT_HIDDEN");
    ec.dflash_sync_greedy = cfg.dflash_enabled();
    ec.mtp_sync_greedy = cfg.mtp_depth > 0;
    ec.intermediate_decode_graphs = (parse_ar_vis_tier_mode(std::getenv("Q4_AR_VIS_TIER")) >= 2);
    if (cfg.max_batch_size >= 64u && cfg.max_resident_states >= 64u &&
        std::find(ec.cuda_graph_buckets.begin(), ec.cuda_graph_buckets.end(), size_t{64}) ==
            ec.cuda_graph_buckets.end()) {
        ec.cuda_graph_buckets.push_back(64u);
    }
    ec.speculation_enabled = cfg.speculation_enabled;
    ec.mtp_depth = cfg.mtp_depth;
    ec.enable_compact_ar_graphs = cfg.enable_cuda_graphs && cfg.mtp_depth == 0;
    // Explicit tuning can introduce other shape-dependent dispatch boundaries.
    for (const char* name : {"Q4_HC_DOWN_MAX_M", "Q4_HC_UP_MAX_M", "Q4_PDL_MAX_M",
                             "Q4_HC_PDL_PAIR_MAX_M", "Q4_GDN_FUSED_DECODE",
                             "Q4_MOE_DEDUP_MAX_M", "Q4_MOE_DEDUP_DOWN",
                             "Q4_LM_ARGMAX_MAX_M"}) {
        if (const char* value = std::getenv(name); value && *value) {
            ec.enable_compact_ar_graphs = false;
            break;
        }
    }
    ec.dflash_model_dir = cfg.dflash_model_dir;
    ec.dflash_block_size = cfg.dflash_block_size;
    ec.config_hash = cfg.config_hash;
    ec.enable_dual_stream = true;
    ec.enable_prefix_cache = true;
    ec.enable_resident_tail = true;
    ec.enable_checkpoints = true;
    if (cfg.gpu_memory_utilization != 0.0) {
        size_t total_b = kSm120VramBytes;
        size_t free_b = kSm120VramBytes;
        if (!cfg.dry_run && !is_cuda_visible_devices_empty()) {
            const DeviceProfile prof = get_device_profile();
            if (prof.valid && prof.total_vram_bytes > 0) {
                total_b = prof.total_vram_bytes;
                free_b = prof.total_vram_bytes;
            }
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
            size_t mem_free = 0;
            size_t mem_total = 0;
            const cudaError_t merr = cudaMemGetInfo(&mem_free, &mem_total);
            if (merr != cudaSuccess) {
                throw std::runtime_error(std::string("cudaMemGetInfo failed: ") +
                                         cudaGetErrorString(merr));
            }
            free_b = mem_free;
            if (!prof.valid || prof.total_vram_bytes == 0) {
                total_b = mem_total;
            }
#endif
        }
        const KvAutoSizeResult auto_res = resolve_auto_kv_pages(
            ec, total_b, free_b, cfg.gpu_memory_utilization, cfg.max_kv_pages_explicit);
        if (!auto_res.ok) {
            throw std::runtime_error(auto_res.error);
        }
        ec.max_kv_pages = auto_res.resolved_max_kv_pages;
        ec.ple_table_on_gpu = auto_res.ple_table_on_gpu;
        const double total_gib = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
        const double free_gib = static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
        const double kv_gib = static_cast<double>(auto_res.kv_cache_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double cap_mtok =
            static_cast<double>(auto_res.resolved_max_kv_pages * SessionGeometry::kPageTokens) / 1e6;
        std::fprintf(stderr,
                     "q4_serve auto KV cache: gpu_mem_util=%.2f total=%.2fGiB free=%.2fGiB "
                     "-> max_kv_pages=%zu (~%.2fM tok, %.2fGiB KV, ple_gpu=%d%s)\n",
                     cfg.gpu_memory_utilization,
                     total_gib,
                     free_gib,
                     auto_res.resolved_max_kv_pages,
                     cap_mtok,
                     kv_gib,
                     auto_res.ple_table_on_gpu ? 1 : 0,
                     auto_res.capped_by_explicit ? ", capped_by_explicit" : "");
    } else if (!cfg.dry_run && !cfg.force_ple_on_cpu) {
        EngineConfig probe = ec;
        probe.ple_table_on_gpu = true;
        const EngineMemoryPlan plan = plan_engine_memory(probe);
        if (plan.fits_vram && plan.headroom_bytes >= (int64_t{2} << 30)) {
            ec.ple_table_on_gpu = true;
        }
    }
    return ec;
}

static BudgetSnapshot backend_budget_from_engine_config(const EngineConfig& ec) {
    const EngineMemoryPlan plan = plan_engine_memory(ec);
    BudgetSnapshot snap{};
    snap.weights = plan.weights_budget;
    snap.weights.scratch_arena_bytes = plan.scratch_arena_bytes;
    snap.max_kv_pages = plan.max_kv_pages;
    snap.max_resident_states = plan.max_resident_states;
    snap.kv_cache_bytes = plan.kv_cache_total_bytes;
    snap.resident_state_bytes = plan.resident_states_total_bytes;
    snap.cuda_graph_overhead_bytes = plan.cuda_graphs_total_bytes + plan.rope_table_bytes;
    snap.kv_cache_bytes += plan.mtp_kv_cache_bytes + plan.dflash_kv_cache_bytes;
    snap.resident_state_bytes += plan.mtp_snapshot_states_bytes + plan.dflash_snapshot_states_bytes;
    snap.cuda_graph_overhead_bytes += plan.mtp_weights_bytes + plan.mtp_draft_lm_head_bytes +
                                      plan.dflash_weights_bytes + plan.dflash_workspace_bytes;
    snap.draft_bytes = plan.mtp_total_vram_bytes + plan.dflash_total_vram_bytes;
    snap.gdn_recurrent_state_bytes = plan.gdn_recurrent_state_bytes;
    return snap;
}

BudgetSnapshot backend_budget_from_engine(const BackendConfig& cfg) {
    return backend_budget_from_engine_config(to_engine_config(cfg));
}

AdmissionPlanResult plan_pending_admissions(
    std::span<const AdmissionCandidate> candidates,
    std::span<const uint64_t> active_prefill_fingerprints,
    size_t avail_slots,
    size_t active_count,
    const SessionCapacitySnapshot& cap,
    const AdmissionPlanConfig& cfg) {
    AdmissionPlanResult res{};
    if (candidates.empty() || avail_slots == 0) {
        return res;
    }

    std::vector<size_t> order(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        order[i] = i;
    }

    std::stable_sort(order.begin(), order.end(), [&](size_t ia, size_t ib) {
        const AdmissionCandidate& a = candidates[ia];
        const AdmissionCandidate& b = candidates[ib];
        const bool a_aged = (cfg.max_wait_ticks > 0 && a.wait_ticks >= cfg.max_wait_ticks);
        const bool b_aged = (cfg.max_wait_ticks > 0 && b.wait_ticks >= cfg.max_wait_ticks);
        if (a_aged != b_aged) return a_aged;
        if (a_aged && a.wait_ticks != b.wait_ticks) return a.wait_ticks > b.wait_ticks;

        if (cfg.enable_lpm) {
            const bool a_hit = (a.matched_tokens > 0);
            const bool b_hit = (b.matched_tokens > 0);
            if (a_hit != b_hit) return a_hit;
            if (a_hit && a.matched_tokens != b.matched_tokens) {
                return a.matched_tokens > b.matched_tokens;
            }
            if (a_hit && a.recompute_tokens != b.recompute_tokens) {
                return a.recompute_tokens < b.recompute_tokens;
            }
        }
        if (cfg.short_prefill_first && a.recompute_tokens != b.recompute_tokens) {
            return a.recompute_tokens < b.recompute_tokens;
        }
        return a.index < b.index;
    });

    std::unordered_set<uint64_t> in_flight_fps;
    in_flight_fps.reserve(active_prefill_fingerprints.size() + avail_slots + 1u);
    for (uint64_t fp : active_prefill_fingerprints) {
        in_flight_fps.insert(fp);
    }

    size_t projected_active_pages = cap.active_or_pinned_pages;
    size_t avail_pages = cap.free_pages + cap.reclaimable_idle_pages;
    size_t avail_states = cap.free_state_slots + cap.reclaimable_idle_state_slots;
    const size_t watermark_pages =
        (cfg.kv_admission_watermark > 0.0)
            ? static_cast<size_t>(static_cast<double>(cap.max_pages) * cfg.kv_admission_watermark)
            : cap.max_pages;

    res.admit_indices.reserve(std::min(avail_slots, candidates.size()));
    for (size_t ord_idx : order) {
        if (res.admit_indices.size() >= avail_slots) {
            break;
        }
        const AdmissionCandidate& c = candidates[ord_idx];
        const bool is_first_when_idle = (active_count == 0 && res.admit_indices.empty());

        const bool large_uncached =
            cfg.prefix_coalesce_min_tokens > 0 && c.has_large_prefix &&
            c.recompute_tokens >= cfg.prefix_coalesce_min_tokens;

        if (large_uncached && !is_first_when_idle &&
            in_flight_fps.contains(c.prefix_fingerprint)) {
            ++res.deferred_prefix_coalesce;
            continue;
        }

        if (cfg.kv_admission_watermark > 0.0 && !is_first_when_idle) {
            if (avail_states < c.needed_states) {
                ++res.deferred_kv_watermark;
                continue;
            }
            if (c.needed_pages > 2u) {
                if (projected_active_pages + c.needed_pages > watermark_pages ||
                    c.needed_pages > avail_pages) {
                    ++res.deferred_kv_watermark;
                    continue;
                }
            } else if (c.needed_pages > avail_pages) {
                ++res.deferred_kv_watermark;
                continue;
            }
        }

        res.admit_indices.push_back(c.index);
        projected_active_pages += c.needed_pages;
        avail_pages = (avail_pages > c.needed_pages) ? (avail_pages - c.needed_pages) : 0u;
        avail_states = avail_states > c.needed_states ? avail_states - c.needed_states : 0u;
        if (large_uncached) {
            in_flight_fps.insert(c.prefix_fingerprint);
        }
    }

    // Liveness guarantee: never leave the engine completely idle while requests wait.
    if (active_count == 0 && res.admit_indices.empty() && !order.empty()) {
        res.admit_indices.push_back(candidates[order[0]].index);
    }
    return res;
}

void pack_batched_prefill_inputs(std::span<const BatchedPrefillSeqDesc> seqs,
                                 size_t max_pages_cap,
                                 BatchedPrefillPack& out) {
    out.clear();
    if (seqs.empty()) {
        return;
    }
    if (max_pages_cap == 0) {
        throw std::invalid_argument("pack_batched_prefill_inputs: max_pages_cap must be >= 1");
    }

    const size_t num_seqs = seqs.size();
    size_t total_tokens = 0;
    size_t total_chunks = 0;
    size_t max_pages_used = 1;
    bool any_gt_64 = false;

    for (const auto& s : seqs) {
        if (s.num_tokens == 0) {
            throw std::invalid_argument("pack_batched_prefill_inputs: seq num_tokens must be >= 1");
        }
        if (s.start_pos > s.prompt_ids.size() ||
            s.num_tokens > s.prompt_ids.size() - s.start_pos) {
            throw std::invalid_argument("pack_batched_prefill_inputs: chunk out of prompt bounds");
        }
        total_tokens += s.num_tokens;
        total_chunks += (s.num_tokens + 63u) / 64u;
        if (s.num_tokens > 64u) {
            any_gt_64 = true;
        }
        const size_t copy_pages = std::min(s.pages.size(), max_pages_cap);
        max_pages_used = std::max(max_pages_used, copy_pages);
    }

    out.token_ids.resize(total_tokens);
    out.positions.resize(total_tokens);
    out.positions_i32.resize(total_tokens);
    out.seq_ids.resize(total_tokens);
    out.visible_blocks.resize(total_tokens);
    out.state_indices.resize(num_seqs);
    out.cu_seqlens_q.resize(num_seqs + 1u);
    out.chunk_offsets.resize(num_seqs + 1u);
    out.seq_lens.resize(num_seqs);
    out.block_table.assign(num_seqs * max_pages_used, 0);
    out.has_initial_states.resize(num_seqs);

    out.cu_seqlens_q[0] = 0;
    out.chunk_offsets[0] = 0;

    size_t tok_off = 0;
    size_t chunk_off = 0;
    int32_t max_vis = 1;
    for (size_t s_idx = 0; s_idx < num_seqs; ++s_idx) {
        const auto& s = seqs[s_idx];
        const size_t n = s.num_tokens;
        for (size_t i = 0; i < n; ++i) {
            const size_t pos = s.start_pos + i;
            const size_t dst = tok_off + i;
            out.token_ids[dst] = static_cast<int64_t>(s.prompt_ids[pos]);
            out.positions[dst] = static_cast<int64_t>(pos);
            out.positions_i32[dst] = static_cast<int32_t>(pos);
            out.seq_ids[dst] = static_cast<int32_t>(s_idx);
            const int32_t vis = static_cast<int32_t>((pos + 1u) / 4u);
            out.visible_blocks[dst] = vis;
            max_vis = std::max(max_vis, vis);
        }

        out.state_indices[s_idx] = static_cast<int32_t>(s.state_slot);
        out.seq_lens[s_idx] = static_cast<int32_t>(s.start_pos + n);
        out.has_initial_states[s_idx] = s.has_initial_state ? 1u : 0u;

        const size_t copy_pages = std::min(s.pages.size(), max_pages_cap);
        if (copy_pages > 0) {
            std::copy_n(s.pages.data(), copy_pages,
                        out.block_table.data() + s_idx * max_pages_used);
        }

        tok_off += n;
        chunk_off += (n + 63u) / 64u;
        out.cu_seqlens_q[s_idx + 1u] = static_cast<int32_t>(tok_off);
        out.chunk_offsets[s_idx + 1u] = static_cast<int32_t>(chunk_off);
    }

    out.num_seqs = static_cast<int32_t>(num_seqs);
    out.total_tokens = static_cast<int32_t>(total_tokens);
    out.total_chunks = static_cast<int32_t>(total_chunks);
    out.max_pages_used = static_cast<int32_t>(max_pages_used);
    out.max_visible_blocks = max_vis;
    out.use_chunked_cp = (total_chunks > 0) && (any_gt_64 || total_tokens > 64u);
}

void pack_mixed_batch_inputs(std::span<const MixedDecodeSeqDesc> decode_seqs,
                             std::span<const MixedPrefillSeqDesc> prefill_seqs,
                             size_t max_pages_cap,
                             MixedBatchPack& out,
                             size_t max_batch_cap,
                             size_t max_tokens_cap) {
    out.clear();
    if (decode_seqs.empty() && prefill_seqs.empty()) {
        return;
    }
    if (decode_seqs.empty() || prefill_seqs.empty()) {
        throw std::invalid_argument(
            "pack_mixed_batch_inputs: both decode_seqs and prefill_seqs must be non-empty");
    }
    if (max_pages_cap == 0) {
        throw std::invalid_argument("pack_mixed_batch_inputs: max_pages_cap must be >= 1");
    }

    constexpr size_t kMaxInt32 = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    const size_t B_d = decode_seqs.size();
    const size_t B_p = prefill_seqs.size();
    if (B_d > kMaxInt32 || B_p > kMaxInt32 - B_d) {
        throw std::invalid_argument("pack_mixed_batch_inputs: num_seqs overflow");
    }
    const size_t B = B_d + B_p;
    if (max_batch_cap > 0 && B > max_batch_cap) {
        throw std::invalid_argument("pack_mixed_batch_inputs: B_d + B_p exceeds max_batch_cap");
    }

    size_t max_pages_used = 1u;
    for (const auto& d : decode_seqs) {
        if (d.state_slot == kInvalidStateSlot) {
            throw std::invalid_argument("pack_mixed_batch_inputs: invalid decode state_slot");
        }
        if (d.pos >= kMaxInt32) {
            throw std::invalid_argument("pack_mixed_batch_inputs: decode pos overflows int32");
        }
        max_pages_used = std::max(max_pages_used, std::min(d.pages.size(), max_pages_cap));
    }

    size_t M_p = 0;
    size_t prefill_total_chunks = 0;
    size_t max_pf_len = 0;
    bool any_pf_gt_64 = false;
    size_t num_emit = B_d;
    for (const auto& p : prefill_seqs) {
        if (p.num_tokens == 0) {
            throw std::invalid_argument("pack_mixed_batch_inputs: prefill num_tokens must be >= 1");
        }
        if (p.state_slot == kInvalidStateSlot) {
            throw std::invalid_argument("pack_mixed_batch_inputs: invalid prefill state_slot");
        }
        if (p.start_pos > p.prompt_ids.size() ||
            p.num_tokens > p.prompt_ids.size() - p.start_pos) {
            throw std::invalid_argument("pack_mixed_batch_inputs: prefill chunk out of prompt bounds");
        }
        if (p.start_pos > kMaxInt32 || p.num_tokens > kMaxInt32 - p.start_pos) {
            throw std::invalid_argument("pack_mixed_batch_inputs: prefill seq_len overflows int32");
        }
        if (p.num_tokens > kMaxInt32 - M_p) {
            throw std::invalid_argument("pack_mixed_batch_inputs: prefill_tokens overflow");
        }
        M_p += p.num_tokens;
        prefill_total_chunks += (p.num_tokens + 63u) / 64u;
        max_pf_len = std::max(max_pf_len, p.num_tokens);
        if (p.num_tokens > 64u) {
            any_pf_gt_64 = true;
        }
        if (p.is_last_chunk) {
            ++num_emit;
        }
        max_pages_used = std::max(max_pages_used, std::min(p.pages.size(), max_pages_cap));
    }

    if (M_p > kMaxInt32 - B_d) {
        throw std::invalid_argument("pack_mixed_batch_inputs: total_tokens overflow");
    }
    const size_t M = B_d + M_p;
    if (max_tokens_cap > 0 && M > max_tokens_cap) {
        throw std::invalid_argument("pack_mixed_batch_inputs: B_d + M_p exceeds max_tokens_cap");
    }

    out.token_ids.resize(M);
    out.positions.resize(M);
    out.positions_i32.resize(M);
    out.seq_ids.resize(M);
    out.visible_blocks.resize(M);
    out.state_indices.resize(B);
    out.cu_seqlens_q.resize(B + 1u);
    out.seq_lens.resize(B);
    out.block_table.assign(B * max_pages_used, 0);
    out.has_initial_states.resize(B);

    out.prefill_cu_seqlens_q.resize(B_p + 1u);
    out.prefill_seq_ids.resize(M_p);
    out.prefill_chunk_offsets.resize(B_p + 1u);
    out.emit_token_indices.reserve(num_emit);
    out.emit_to_decode_idx.reserve(num_emit);
    out.emit_to_prefill_idx.reserve(num_emit);

    out.cu_seqlens_q[0] = 0;
    int32_t max_vis_dec = 1;
    for (size_t d_idx = 0; d_idx < B_d; ++d_idx) {
        const auto& d = decode_seqs[d_idx];
        out.token_ids[d_idx] = static_cast<int64_t>(d.token_id);
        out.positions[d_idx] = static_cast<int64_t>(d.pos);
        out.positions_i32[d_idx] = static_cast<int32_t>(d.pos);
        out.seq_ids[d_idx] = static_cast<int32_t>(d_idx);
        const int32_t vis = static_cast<int32_t>((d.pos + 1u) / 4u);
        out.visible_blocks[d_idx] = vis;
        max_vis_dec = std::max(max_vis_dec, vis);

        out.state_indices[d_idx] = static_cast<int32_t>(d.state_slot);
        out.seq_lens[d_idx] = static_cast<int32_t>(d.pos + 1u);
        out.has_initial_states[d_idx] = 1u;
        out.cu_seqlens_q[d_idx + 1u] = static_cast<int32_t>(d_idx + 1u);

        const size_t copy_pages = std::min(d.pages.size(), max_pages_cap);
        if (copy_pages > 0) {
            std::copy_n(d.pages.data(), copy_pages,
                        out.block_table.data() + d_idx * max_pages_used);
        }

        out.emit_token_indices.push_back(static_cast<int32_t>(d_idx));
        out.emit_to_decode_idx.push_back(static_cast<int32_t>(d_idx));
        out.emit_to_prefill_idx.push_back(-1);
    }

    out.prefill_cu_seqlens_q[0] = 0;
    out.prefill_chunk_offsets[0] = 0;
    size_t tok_off = B_d;
    size_t pf_tok_off = 0;
    size_t chunk_off = 0;
    int32_t max_vis_pf = 1;
    for (size_t p_idx = 0; p_idx < B_p; ++p_idx) {
        const auto& p = prefill_seqs[p_idx];
        const size_t s_idx = B_d + p_idx;
        const size_t n = p.num_tokens;
        for (size_t i = 0; i < n; ++i) {
            const size_t pos = p.start_pos + i;
            const size_t dst = tok_off + i;
            out.token_ids[dst] = static_cast<int64_t>(p.prompt_ids[pos]);
            out.positions[dst] = static_cast<int64_t>(pos);
            out.positions_i32[dst] = static_cast<int32_t>(pos);
            out.seq_ids[dst] = static_cast<int32_t>(s_idx);
            out.prefill_seq_ids[pf_tok_off + i] = static_cast<int32_t>(p_idx);
            const int32_t vis = static_cast<int32_t>((pos + 1u) / 4u);
            out.visible_blocks[dst] = vis;
            max_vis_pf = std::max(max_vis_pf, vis);
        }

        out.state_indices[s_idx] = static_cast<int32_t>(p.state_slot);
        out.seq_lens[s_idx] = static_cast<int32_t>(p.start_pos + n);
        out.has_initial_states[s_idx] = p.has_initial_state ? 1u : 0u;

        const size_t copy_pages = std::min(p.pages.size(), max_pages_cap);
        if (copy_pages > 0) {
            std::copy_n(p.pages.data(), copy_pages,
                        out.block_table.data() + s_idx * max_pages_used);
        }

        tok_off += n;
        pf_tok_off += n;
        chunk_off += (n + 63u) / 64u;
        out.cu_seqlens_q[s_idx + 1u] = static_cast<int32_t>(tok_off);
        out.prefill_cu_seqlens_q[p_idx + 1u] = static_cast<int32_t>(pf_tok_off);
        out.prefill_chunk_offsets[p_idx + 1u] = static_cast<int32_t>(chunk_off);

        if (p.is_last_chunk) {
            out.emit_token_indices.push_back(static_cast<int32_t>(tok_off - 1u));
            out.emit_to_decode_idx.push_back(-1);
            out.emit_to_prefill_idx.push_back(static_cast<int32_t>(p_idx));
        }
    }

    out.num_decode_seqs = static_cast<int32_t>(B_d);
    out.num_prefill_seqs = static_cast<int32_t>(B_p);
    out.num_seqs = static_cast<int32_t>(B);
    out.prefill_tokens = static_cast<int32_t>(M_p);
    out.total_tokens = static_cast<int32_t>(M);
    out.max_prefill_seq_len = static_cast<int32_t>(max_pf_len);
    out.prefill_total_chunks = static_cast<int32_t>(prefill_total_chunks);
    out.max_pages_used = static_cast<int32_t>(max_pages_used);
    out.max_visible_blocks_decode = max_vis_dec;
    out.max_visible_blocks_prefill = max_vis_pf;
    out.num_emit_seqs = static_cast<int32_t>(out.emit_token_indices.size());
    out.use_chunked_cp_prefill =
        (prefill_total_chunks > 0) && (any_pf_gt_64 || M_p > 64u);
}

void pack_mixed_mtp_batch_inputs(std::span<const MtpVerifyLaneDesc> decode_lanes,
                                 size_t draft_len,
                                 std::span<const MixedPrefillSeqDesc> prefill_seqs,
                                 size_t max_pages_cap,
                                 MixedMtpBatchPack& out,
                                 size_t max_batch_cap,
                                 size_t max_tokens_cap) {
    out.clear();
    if (decode_lanes.empty() && prefill_seqs.empty()) {
        return;
    }
    if (decode_lanes.empty() || prefill_seqs.empty()) {
        throw std::invalid_argument(
            "pack_mixed_mtp_batch_inputs: both decode_lanes and prefill_seqs must be non-empty");
    }
    if (draft_len == 0 || draft_len > kMaxMtpDepth) {
        throw std::invalid_argument(
            "pack_mixed_mtp_batch_inputs: draft_len must be in [1, kMaxMtpDepth]");
    }
    if (max_pages_cap == 0) {
        throw std::invalid_argument("pack_mixed_mtp_batch_inputs: max_pages_cap must be >= 1");
    }

    constexpr size_t kMaxInt32 = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    const size_t B_d = decode_lanes.size();
    const size_t B_p = prefill_seqs.size();
    if (B_d > kMtpMaxBatchSize || B_p > kMaxInt32 - B_d) {
        throw std::invalid_argument("pack_mixed_mtp_batch_inputs: num_seqs overflow");
    }
    const size_t B = B_d + B_p;
    if (max_batch_cap > 0 && B > max_batch_cap) {
        throw std::invalid_argument(
            "pack_mixed_mtp_batch_inputs: B_d + B_p exceeds max_batch_cap");
    }

    const size_t steps_d = draft_len + 1u;
    const size_t M_d = B_d * steps_d;
    size_t max_pages_used = 1u;
    for (const auto& l : decode_lanes) {
        if (l.state_slot == kInvalidStateSlot) {
            throw std::invalid_argument("pack_mixed_mtp_batch_inputs: invalid decode state_slot");
        }
        if (l.drafts.size() < draft_len) {
            throw std::invalid_argument(
                "pack_mixed_mtp_batch_inputs: decode lane has fewer drafts than draft_len");
        }
        if (l.start_pos > kMaxInt32 - steps_d) {
            throw std::invalid_argument("pack_mixed_mtp_batch_inputs: decode pos overflows int32");
        }
        max_pages_used = std::max(max_pages_used, std::min(l.pages.size(), max_pages_cap));
    }

    size_t M_p = 0;
    size_t prefill_total_chunks = 0;
    size_t max_pf_len = 0;
    bool any_pf_gt_64 = false;
    size_t num_pf_emit = 0;
    for (const auto& p : prefill_seqs) {
        if (p.num_tokens == 0) {
            throw std::invalid_argument(
                "pack_mixed_mtp_batch_inputs: prefill num_tokens must be >= 1");
        }
        if (p.state_slot == kInvalidStateSlot) {
            throw std::invalid_argument("pack_mixed_mtp_batch_inputs: invalid prefill state_slot");
        }
        if (p.start_pos > p.prompt_ids.size() ||
            p.num_tokens > p.prompt_ids.size() - p.start_pos) {
            throw std::invalid_argument(
                "pack_mixed_mtp_batch_inputs: prefill chunk out of prompt bounds");
        }
        if (p.start_pos > kMaxInt32 || p.num_tokens > kMaxInt32 - p.start_pos) {
            throw std::invalid_argument(
                "pack_mixed_mtp_batch_inputs: prefill seq_len overflows int32");
        }
        if (p.num_tokens > kMaxInt32 - M_p) {
            throw std::invalid_argument("pack_mixed_mtp_batch_inputs: prefill_tokens overflow");
        }
        M_p += p.num_tokens;
        prefill_total_chunks += (p.num_tokens + 63u) / 64u;
        max_pf_len = std::max(max_pf_len, p.num_tokens);
        if (p.num_tokens > 64u) {
            any_pf_gt_64 = true;
        }
        if (p.is_last_chunk) {
            ++num_pf_emit;
        }
        max_pages_used = std::max(max_pages_used, std::min(p.pages.size(), max_pages_cap));
    }

    if (M_p > kMaxInt32 - M_d) {
        throw std::invalid_argument("pack_mixed_mtp_batch_inputs: total_tokens overflow");
    }
    const size_t M = M_d + M_p;
    if (max_tokens_cap > 0 && M > max_tokens_cap) {
        throw std::invalid_argument(
            "pack_mixed_mtp_batch_inputs: M_d + M_p exceeds max_tokens_cap");
    }

    out.token_ids.assign(M, 0);
    out.positions.assign(M, 0);
    out.positions_i32.assign(M, 0);
    out.seq_ids.assign(M, 0);
    out.visible_blocks.assign(M, 0);
    out.state_indices.assign(B, 0);
    out.cu_seqlens_q.resize(B + 1u);
    out.seq_lens.assign(B, 0);
    out.block_table.assign(B * max_pages_used, 0);
    out.has_initial_states.assign(B, 0u);
    out.draft_tokens.assign(B_d * draft_len, 0);

    out.prefill_cu_seqlens_q.resize(B_p + 1u);
    out.prefill_seq_ids.resize(M_p);
    out.prefill_chunk_offsets.resize(B_p + 1u);
    out.emit_token_indices.reserve(M_d + num_pf_emit);
    out.prefill_emit_to_lane.reserve(num_pf_emit);

    out.cu_seqlens_q[0] = 0;
    int32_t max_vis_dec = 1;
    for (size_t b = 0; b < B_d; ++b) {
        const auto& l = decode_lanes[b];
        out.state_indices[b] = static_cast<int32_t>(l.state_slot);
        out.seq_lens[b] = static_cast<int32_t>(l.start_pos + steps_d);
        out.has_initial_states[b] = 1u;
        out.cu_seqlens_q[b + 1u] = static_cast<int32_t>((b + 1u) * steps_d);

        const size_t copy_pages = std::min(l.pages.size(), max_pages_cap);
        if (copy_pages > 0) {
            std::copy_n(l.pages.data(), copy_pages, out.block_table.data() + b * max_pages_used);
        }
        for (size_t d = 0; d < draft_len; ++d) {
            out.draft_tokens[b * draft_len + d] = l.drafts[d];
        }
        for (size_t t = 0; t < steps_d; ++t) {
            const size_t idx = t * B_d + b;
            const size_t pos = l.start_pos + t;
            const int32_t vis = static_cast<int32_t>((pos + 1u) / 4u);
            out.token_ids[idx] =
                (t == 0) ? static_cast<int64_t>(l.pending_tok)
                         : static_cast<int64_t>(l.drafts[t - 1u]);
            out.positions[idx] = static_cast<int64_t>(pos);
            out.positions_i32[idx] = static_cast<int32_t>(pos);
            out.seq_ids[idx] = static_cast<int32_t>(b);
            out.visible_blocks[idx] = vis;
            max_vis_dec = std::max(max_vis_dec, vis);
        }
    }
    for (size_t idx = 0; idx < M_d; ++idx) {
        out.emit_token_indices.push_back(static_cast<int32_t>(idx));
    }

    out.prefill_cu_seqlens_q[0] = 0;
    out.prefill_chunk_offsets[0] = 0;
    size_t tok_off = M_d;
    size_t pf_tok_off = 0;
    size_t chunk_off = 0;
    int32_t max_vis_pf = 1;
    for (size_t p_idx = 0; p_idx < B_p; ++p_idx) {
        const auto& p = prefill_seqs[p_idx];
        const size_t s_idx = B_d + p_idx;
        const size_t n = p.num_tokens;
        for (size_t i = 0; i < n; ++i) {
            const size_t pos = p.start_pos + i;
            const size_t dst = tok_off + i;
            out.token_ids[dst] = static_cast<int64_t>(p.prompt_ids[pos]);
            out.positions[dst] = static_cast<int64_t>(pos);
            out.positions_i32[dst] = static_cast<int32_t>(pos);
            out.seq_ids[dst] = static_cast<int32_t>(s_idx);
            out.prefill_seq_ids[pf_tok_off + i] = static_cast<int32_t>(p_idx);
            const int32_t vis = static_cast<int32_t>((pos + 1u) / 4u);
            out.visible_blocks[dst] = vis;
            max_vis_pf = std::max(max_vis_pf, vis);
        }

        out.state_indices[s_idx] = static_cast<int32_t>(p.state_slot);
        out.seq_lens[s_idx] = static_cast<int32_t>(p.start_pos + n);
        out.has_initial_states[s_idx] = p.has_initial_state ? 1u : 0u;

        const size_t copy_pages = std::min(p.pages.size(), max_pages_cap);
        if (copy_pages > 0) {
            std::copy_n(p.pages.data(), copy_pages,
                        out.block_table.data() + s_idx * max_pages_used);
        }

        tok_off += n;
        pf_tok_off += n;
        chunk_off += (n + 63u) / 64u;
        out.cu_seqlens_q[s_idx + 1u] = static_cast<int32_t>(tok_off);
        out.prefill_cu_seqlens_q[p_idx + 1u] = static_cast<int32_t>(pf_tok_off);
        out.prefill_chunk_offsets[p_idx + 1u] = static_cast<int32_t>(chunk_off);

        if (p.is_last_chunk) {
            out.emit_token_indices.push_back(static_cast<int32_t>(tok_off - 1u));
            out.prefill_emit_to_lane.push_back(static_cast<int32_t>(p_idx));
        }
    }

    out.num_decode_seqs = static_cast<int32_t>(B_d);
    out.num_prefill_seqs = static_cast<int32_t>(B_p);
    out.num_seqs = static_cast<int32_t>(B);
    out.draft_len = static_cast<int32_t>(draft_len);
    out.decode_steps = static_cast<int32_t>(steps_d);
    out.decode_tokens = static_cast<int32_t>(M_d);
    out.prefill_tokens = static_cast<int32_t>(M_p);
    out.total_tokens = static_cast<int32_t>(M);
    out.max_prefill_seq_len = static_cast<int32_t>(max_pf_len);
    out.prefill_total_chunks = static_cast<int32_t>(prefill_total_chunks);
    out.max_pages_used = static_cast<int32_t>(max_pages_used);
    out.max_visible_blocks_decode = max_vis_dec;
    out.max_visible_blocks_prefill = max_vis_pf;
    out.num_emit_seqs = static_cast<int32_t>(out.emit_token_indices.size());
    out.num_prefill_emit = static_cast<int32_t>(out.prefill_emit_to_lane.size());
    out.use_chunked_cp_prefill =
        (prefill_total_chunks > 0) && (any_pf_gt_64 || M_p > 64u);
}

MtpBatchSelection select_mtp_verify_batch(
    std::span<const MtpBatchLaneCandidate> candidates,
    size_t mtp_depth,
    size_t max_mtp_batch,
    size_t max_tokens_cap) {
    MtpBatchSelection sel{};
    if (candidates.empty()) {
        return sel;
    }
    const size_t cap_depth = std::min<size_t>(mtp_depth, kMaxMtpDepth);
    if (cap_depth == 0 || max_mtp_batch == 0 || max_tokens_cap < 2u) {
        sel.fallback_indices.reserve(candidates.size());
        for (size_t i = 0; i < candidates.size(); ++i) {
            sel.fallback_indices.push_back(i);
        }
        return sel;
    }

    std::vector<size_t> lane_k(candidates.size(), 0);
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto& c = candidates[i];
        if (c.use_greedy && !c.penalties_active && c.has_mtp_drafts && c.num_drafts > 0 &&
            c.remaining_tokens > 1u && c.has_pending_tok) {
            lane_k[i] = std::min<size_t>({
                cap_depth,
                static_cast<size_t>(c.num_drafts),
                c.remaining_tokens - 1u,
                kMaxMtpDepth});
        }
    }

    // Choose K in [1..cap_depth] maximizing admitted tokens/step = admitted * (K + 1).
    // Ties prefer larger K for maximum speculative acceleration.
    size_t best_k = 0;
    size_t best_score = 0;
    for (size_t k = cap_depth; k >= 1u; --k) {
        const size_t k_cap = std::min(max_mtp_batch, max_tokens_cap / (k + 1u));
        if (k_cap == 0) continue;
        size_t count = 0;
        for (size_t lk : lane_k) {
            if (lk >= k) ++count;
        }
        const size_t admitted = std::min(count, k_cap);
        const size_t score = admitted * (k + 1u);
        if (admitted > 0 && score > best_score) {
            best_score = score;
            best_k = k;
        }
    }

    if (best_k == 0) {
        sel.fallback_indices.reserve(candidates.size());
        for (size_t i = 0; i < candidates.size(); ++i) {
            sel.fallback_indices.push_back(i);
        }
        return sel;
    }

    const size_t k_cap = std::min(max_mtp_batch, max_tokens_cap / (best_k + 1u));
    sel.draft_len = static_cast<int>(best_k);
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (lane_k[i] >= best_k && sel.verify_indices.size() < k_cap) {
            sel.verify_indices.push_back(i);
        } else {
            sel.fallback_indices.push_back(i);
        }
    }
    return sel;
}

MtpVerifyPartitionedSelection select_mtp_verify_lanes(
    std::span<const MtpBatchLaneCandidate> candidates,
    size_t mtp_depth,
    size_t max_mtp_batch,
    size_t max_tokens_cap) {
    MtpVerifyPartitionedSelection out{};
    if (candidates.empty()) {
        return out;
    }
    const size_t cap_depth = std::min<size_t>(mtp_depth, kMaxMtpDepth);
    if (cap_depth == 0 || max_mtp_batch == 0 || max_tokens_cap < 2u) {
        out.fallback_indices.reserve(candidates.size());
        for (size_t i = 0; i < candidates.size(); ++i) {
            out.fallback_indices.push_back(i);
        }
        return out;
    }

    auto pick_group = [&](bool want_greedy, std::vector<size_t>& chosen_indices, int& out_k) {
        std::vector<size_t> lane_k(candidates.size(), 0);
        for (size_t i = 0; i < candidates.size(); ++i) {
            const auto& c = candidates[i];
            if (c.use_greedy == want_greedy && !c.penalties_active &&
                c.has_mtp_drafts && c.num_drafts > 0 &&
                c.remaining_tokens > 1u && c.has_pending_tok) {
                lane_k[i] = std::min<size_t>({
                    cap_depth,
                    static_cast<size_t>(c.num_drafts),
                    c.remaining_tokens - 1u,
                    kMaxMtpDepth});
            }
        }
        size_t best_k = 0;
        size_t best_score = 0;
        for (size_t k = cap_depth; k >= 1u; --k) {
            const size_t k_cap = std::min(max_mtp_batch, max_tokens_cap / (k + 1u));
            if (k_cap == 0) continue;
            size_t count = 0;
            for (size_t lk : lane_k) {
                if (lk >= k) ++count;
            }
            const size_t admitted = std::min(count, k_cap);
            const size_t score = admitted * (k + 1u);
            if (admitted > 0 && score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        if (best_k == 0) {
            out_k = 0;
            return;
        }
        const size_t k_cap = std::min(max_mtp_batch, max_tokens_cap / (best_k + 1u));
        out_k = static_cast<int>(best_k);
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (lane_k[i] >= best_k && chosen_indices.size() < k_cap) {
                chosen_indices.push_back(i);
            }
        }
    };

    pick_group(/*want_greedy=*/true, out.greedy_verify_indices, out.greedy_draft_len);
    pick_group(/*want_greedy=*/false, out.stochastic_verify_indices, out.stochastic_draft_len);

    std::vector<uint8_t> selected(candidates.size(), 0u);
    for (size_t idx : out.greedy_verify_indices) selected[idx] = 1u;
    for (size_t idx : out.stochastic_verify_indices) selected[idx] = 1u;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (!selected[i]) {
            out.fallback_indices.push_back(i);
        }
    }
    return out;
}

void pack_mtp_verify_step_major(std::span<const MtpVerifyLaneDesc> lanes,
                                size_t draft_len,
                                size_t max_pages_cap,
                                MtpVerifyPack& out,
                                size_t target_batch_size,
                                StateSlotId pad_state_slot,
                                PageId pad_page_id) {
    out.clear();
    if (lanes.empty()) {
        return;
    }
    const size_t B_live = lanes.size();
    const size_t B = (target_batch_size > 0) ? target_batch_size : B_live;
    if (B < B_live) {
        throw std::invalid_argument("pack_mtp_verify_step_major: target_batch_size < lanes.size()");
    }
    if (B > kMtpMaxBatchSize) {
        throw std::invalid_argument("pack_mtp_verify_step_major: batch exceeds kMtpMaxBatchSize");
    }
    if (draft_len == 0 || draft_len > kMaxMtpDepth) {
        throw std::invalid_argument("pack_mtp_verify_step_major: draft_len must be in [1, 5]");
    }
    if (max_pages_cap == 0) {
        throw std::invalid_argument("pack_mtp_verify_step_major: max_pages_cap must be >= 1");
    }
    if (B > B_live && (pad_state_slot == kInvalidStateSlot || pad_page_id == kInvalidPage)) {
        throw std::invalid_argument(
            "pack_mtp_verify_step_major: valid pad_state_slot and pad_page_id required when padding");
    }

    const size_t steps = draft_len + 1u;
    const size_t total = B * steps;

    size_t max_pages_used = 1u;
    for (const auto& l : lanes) {
        if (l.drafts.size() < draft_len) {
            throw std::invalid_argument("pack_mtp_verify_step_major: lane has fewer drafts than draft_len");
        }
        max_pages_used = std::max(max_pages_used, std::min(l.pages.size(), max_pages_cap));
    }

    out.token_ids.assign(total, 0);
    out.positions.assign(total, 0);
    out.positions_i32.assign(total, 0);
    out.seq_ids.assign(total, 0);
    out.visible_blocks.assign(total, 0);
    out.state_indices.assign(B, 0);
    out.cu_seqlens_q.resize(B + 1u);
    out.seq_lens.assign(B, static_cast<int32_t>(steps));
    out.block_table.assign(B * max_pages_used, 0);
    out.has_initial_states.assign(B, 0u);
    out.draft_tokens.assign(B * draft_len, 0);
    out.ple_priors.assign(B, q4::PleTable::initial);
    out.next_ple_priors.assign(B, q4::PleTable::initial);

    int32_t max_vis = 1;
    for (size_t b = 0; b < B; ++b) {
        out.cu_seqlens_q[b] = static_cast<int32_t>(b);
        if (b < B_live) {
            const auto& l = lanes[b];
            out.state_indices[b] = static_cast<int32_t>(l.state_slot);
            out.seq_lens[b] = static_cast<int32_t>(l.start_pos + steps);
            out.has_initial_states[b] = 1u;
            out.ple_priors[b] = l.ple_prior;
            out.next_ple_priors[b] = l.ple_prior;

            const size_t copy_pages = std::min(l.pages.size(), max_pages_cap);
            if (copy_pages > 0) {
                std::copy_n(l.pages.data(), copy_pages, out.block_table.data() + b * max_pages_used);
            }

            for (size_t d = 0; d < draft_len; ++d) {
                out.draft_tokens[b * draft_len + d] = l.drafts[d];
            }

            for (size_t t = 0; t < steps; ++t) {
                const size_t idx = t * B + b;
                const size_t pos = l.start_pos + t;
                const int32_t vis = static_cast<int32_t>((pos + 1u) / 4u);
                out.token_ids[idx] =
                    (t == 0) ? static_cast<int64_t>(l.pending_tok)
                             : static_cast<int64_t>(l.drafts[t - 1u]);
                out.positions[idx] = static_cast<int64_t>(pos);
                out.positions_i32[idx] = static_cast<int32_t>(pos);
                out.seq_ids[idx] = static_cast<int32_t>(b);
                out.visible_blocks[idx] = vis;
                max_vis = std::max(max_vis, vis);
            }
        } else {
            // Isolated padded lane for CUDA Graph bucket replay (never read or committed).
            out.state_indices[b] = static_cast<int32_t>(pad_state_slot);
            out.seq_lens[b] = static_cast<int32_t>(steps);
            out.has_initial_states[b] = 0u;
            out.block_table[b * max_pages_used] = static_cast<int32_t>(pad_page_id);
            for (size_t t = 0; t < steps; ++t) {
                const size_t idx = t * B + b;
                const int32_t vis = static_cast<int32_t>((t + 1u) / 4u);
                out.token_ids[idx] = 0;
                out.positions[idx] = static_cast<int64_t>(t);
                out.positions_i32[idx] = static_cast<int32_t>(t);
                out.seq_ids[idx] = static_cast<int32_t>(b);
                out.visible_blocks[idx] = vis;
                max_vis = std::max(max_vis, vis);
            }
        }
    }
    out.cu_seqlens_q[B] = static_cast<int32_t>(B);

    out.batch_size = static_cast<int32_t>(B);
    out.active_batch_size = static_cast<int32_t>(B_live);
    out.draft_len = static_cast<int32_t>(draft_len);
    out.steps = static_cast<int32_t>(steps);
    out.total_tokens = static_cast<int32_t>(total);
    out.max_pages_used = static_cast<int32_t>(max_pages_used);
    out.max_visible_blocks = max_vis;
}

void pack_mtp_sync_from_verify(std::span<const MtpSyncLaneInput> lanes,
                               size_t verify_batch_size,
                               size_t mtp_depth,
                               size_t max_pages_cap,
                               MtpSyncPack& out) {
    out.clear();
    if (lanes.empty() || mtp_depth == 0) {
        return;
    }
    if (verify_batch_size == 0 || verify_batch_size > kMtpMaxBatchSize) {
        throw std::invalid_argument("pack_mtp_sync_from_verify: invalid verify_batch_size");
    }
    if (max_pages_cap == 0) {
        throw std::invalid_argument("pack_mtp_sync_from_verify: max_pages_cap must be >= 1");
    }

    const size_t cap_depth = std::min<size_t>(mtp_depth, kMaxMtpDepth);
    size_t num_seqs = 0;
    size_t total_tokens = 0;
    size_t max_pages_used = 1u;
    int max_draft_steps = 0;

    for (const auto& l : lanes) {
        if (l.finished || l.remaining_after_commit <= 1u) {
            continue;
        }
        if (l.orig_lane >= verify_batch_size) {
            throw std::out_of_range("pack_mtp_sync_from_verify: orig_lane out of range");
        }
        if (l.accepted < 0 || static_cast<size_t>(l.accepted) > cap_depth ||
            l.drafts.size() < static_cast<size_t>(l.accepted)) {
            throw std::invalid_argument("pack_mtp_sync_from_verify: invalid accepted count");
        }
        const size_t n_commit = static_cast<size_t>(l.accepted) + 1u;
        if (l.next_decode_pos < n_commit) {
            throw std::invalid_argument("pack_mtp_sync_from_verify: next_decode_pos < n_commit");
        }
        ++num_seqs;
        total_tokens += n_commit;
        max_pages_used = std::max(max_pages_used, std::min(l.pages.size(), max_pages_cap));
        const int nk = static_cast<int>(std::min<size_t>(cap_depth, l.remaining_after_commit - 1u));
        max_draft_steps = std::max(max_draft_steps, nk);
    }

    if (num_seqs == 0) {
        return;
    }

    out.draft_token_ids.reserve(total_tokens);
    out.positions.reserve(total_tokens);
    out.positions_i32.reserve(total_tokens);
    out.seq_ids.reserve(total_tokens);
    out.visible_blocks.reserve(total_tokens);
    out.src_row_indices.reserve(total_tokens);
    out.state_indices.reserve(num_seqs);
    out.cu_seqlens_q.reserve(num_seqs + 1u);
    out.seq_lens.reserve(num_seqs);
    out.block_table.assign(num_seqs * max_pages_used, 0);
    out.orig_lanes.reserve(num_seqs);
    out.lane_next_k.reserve(num_seqs);

    out.cu_seqlens_q.push_back(0);
    int32_t max_vis = 1;
    size_t sync_idx = 0;

    for (const auto& l : lanes) {
        if (l.finished || l.remaining_after_commit <= 1u) {
            continue;
        }
        const size_t n_commit = static_cast<size_t>(l.accepted) + 1u;
        const size_t start_pos = l.next_decode_pos - n_commit;
        const int nk = static_cast<int>(std::min<size_t>(cap_depth, l.remaining_after_commit - 1u));

        for (size_t i = 0; i < n_commit; ++i) {
            const size_t pos = start_pos + i;
            const int32_t vis = static_cast<int32_t>((pos + 1u) / 4u);
            const int64_t shifted_tok =
                (i + 1u < n_commit) ? static_cast<int64_t>(l.drafts[i])
                                    : static_cast<int64_t>(l.emitted_token);
            out.draft_token_ids.push_back(shifted_tok);
            out.positions.push_back(static_cast<int64_t>(pos));
            out.positions_i32.push_back(static_cast<int32_t>(pos));
            out.seq_ids.push_back(static_cast<int32_t>(sync_idx));
            out.visible_blocks.push_back(vis);
            out.src_row_indices.push_back(
                static_cast<int32_t>(i * verify_batch_size + l.orig_lane));
            max_vis = std::max(max_vis, vis);
        }

        out.state_indices.push_back(static_cast<int32_t>(l.state_slot));
        out.seq_lens.push_back(static_cast<int32_t>(l.next_decode_pos));
        out.orig_lanes.push_back(l.orig_lane);
        out.lane_next_k.push_back(nk);
        const size_t copy_pages = std::min(l.pages.size(), max_pages_cap);
        if (copy_pages > 0) {
            std::copy_n(l.pages.data(), copy_pages,
                        out.block_table.data() + sync_idx * max_pages_used);
        }
        ++sync_idx;
        out.cu_seqlens_q.push_back(static_cast<int32_t>(out.draft_token_ids.size()));
    }

    out.num_seqs = static_cast<int32_t>(num_seqs);
    out.total_tokens = static_cast<int32_t>(total_tokens);
    out.max_pages_used = static_cast<int32_t>(max_pages_used);
    out.max_visible_blocks = max_vis;
    out.draft_steps = static_cast<int32_t>(max_draft_steps);
}

bool cuda_backend_device_available(std::string* error) noexcept {
    try {
        DeviceProfile profile{};
        std::string warning;
        const bool ok = probe_blackwell_device(error, &profile, &warning);
        if (ok && !warning.empty()) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "Q4EngineBackend warning: %s\n", warning.c_str());
            }
        }
        return ok;
    } catch (...) {
        set_err(error, "unexpected error checking CUDA device availability");
        return false;
    }
}

bool q4_cuda_backend_registered() noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    return registered_cuda_backend_factory() == &create_q4_engine_backend_impl;
#else
    return registered_cuda_backend_factory() != nullptr;
#endif
}

void register_q4_cuda_backend() noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    register_cuda_backend_factory(&create_q4_engine_backend_impl);
    ModelBackendDescriptor desc{};
    desc.arch = ModelArchitecture::Qwen4Moe;
    desc.name = "qwen4_moe";
    desc.create_cuda = [](const BackendConfig& cfg,
                          const ModelSpec&,
                          std::string* error) -> std::unique_ptr<IEngineBackend> {
        return create_q4_engine_backend_impl(cfg, error);
    };
    ModelBackendRegistry::instance().register_backend(std::move(desc));
#else
    // Intentionally leave unregistered in CPU-only builds so create_engine_backend()
    // reports the standard CPU-only diagnostic error cleanly.
#endif
}

bool set_backend_stage_profile_enabled(IEngineBackend& backend, bool enabled) {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    if (auto* q4b = dynamic_cast<Q4EngineBackend*>(&backend)) {
        q4b->set_stage_profile_enabled(enabled);
        return true;
    }
#else
    (void)backend;
    (void)enabled;
#endif
    return false;
}

void reset_backend_stage_profile(IEngineBackend& backend) {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    if (auto* q4b = dynamic_cast<Q4EngineBackend*>(&backend)) {
        q4b->reset_stage_profile();
    }
#else
    (void)backend;
#endif
}

StageProfileReport get_backend_stage_profile(const IEngineBackend& backend) {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    if (const auto* q4b = dynamic_cast<const Q4EngineBackend*>(&backend)) {
        return q4b->stage_profile_report();
    }
#else
    (void)backend;
#endif
    return StageProfileReport{};
}

uint64_t get_backend_extra_graph_bucket_hits(const IEngineBackend& backend, size_t bucket) {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    if (const auto* q4b = dynamic_cast<const Q4EngineBackend*>(&backend)) {
        return q4b->extra_graph_bucket_hits(bucket);
    }
#else
    (void)backend;
    (void)bucket;
#endif
    return 0u;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

#ifdef Q4_ENGINE_LINK_CUDA
std::unique_ptr<IEngineBackend> create_cuda_engine_backend(const BackendConfig& cfg,
                                                           std::string* error) {
    return create_q4_engine_backend_impl(cfg, error);
}
#endif

Qwen4KvCodec::Qwen4KvCodec(Q4Engine& engine, std::string model_id, uint64_t config_hash)
    : engine_(engine) {
    identity_.arch_name = "qwen4_moe";
    identity_.model_id = std::move(model_id);
    identity_.kv_dtype = "nvfp4_qsa_fp32_gdn";
    identity_.config_hash = config_hash;
    identity_.page_tokens = static_cast<uint32_t>(SessionGeometry::kPageTokens);
    identity_.kv_page_bytes = static_cast<uint32_t>(
        engine_.serialized_kv_page_bytes(SessionGeometry::kPageTokens));
    identity_.state_bytes = static_cast<uint32_t>(
        engine_.serialized_state_slot_bytes());
    identity_.extra_flags = engine_.mtp_enabled() ? 1u : 0u;
    identity_.prefill_tokens_per_sec = 32000.0;
}

size_t Qwen4KvCodec::serialized_kv_page_bytes(size_t valid_tokens) const noexcept {
    return engine_.serialized_kv_page_bytes(valid_tokens);
}

size_t Qwen4KvCodec::serialized_state_bytes(size_t committed_pos) const noexcept {
    (void)committed_pos;
    return engine_.serialized_state_slot_bytes();
}

bool Qwen4KvCodec::export_kv_page(int32_t page_id,
                                  size_t valid_tokens,
                                  void* host_dst,
                                  size_t host_dst_bytes) {
    return engine_.export_kv_page_to_host(
        static_cast<PageId>(page_id), valid_tokens, host_dst, host_dst_bytes);
}

bool Qwen4KvCodec::import_kv_page(int32_t page_id,
                                  size_t valid_tokens,
                                  const void* host_src,
                                  size_t host_src_bytes) {
    return engine_.import_kv_page_from_host(
        static_cast<PageId>(page_id), valid_tokens, host_src, host_src_bytes);
}

bool Qwen4KvCodec::export_state_slot(int32_t state_slot_id,
                                     size_t committed_pos,
                                     void* host_dst,
                                     size_t host_dst_bytes) {
    (void)committed_pos;
    return engine_.export_state_slot_to_host(
        static_cast<StateSlotId>(state_slot_id), host_dst, host_dst_bytes);
}

bool Qwen4KvCodec::import_state_slot(int32_t state_slot_id,
                                     size_t committed_pos,
                                     const void* host_src,
                                     size_t host_src_bytes) {
    (void)committed_pos;
    return engine_.import_state_slot_from_host(
        static_cast<StateSlotId>(state_slot_id), host_src, host_src_bytes);
}

Q4EngineBackend::Q4EngineBackend(BackendConfig cfg)
    : cfg_(std::move(cfg)),
      engine_cfg_(to_engine_config(cfg_)),
      budget_(backend_budget_from_engine_config(engine_cfg_)),
      ar_vis_tier_mode_(parse_ar_vis_tier_mode(std::getenv("Q4_AR_VIS_TIER"))),
      dflash_tree_mode_(parse_dflash_tree_mode(std::getenv("Q4_DFLASH_TREE"))) {
    cfg_.max_kv_pages = engine_cfg_.max_kv_pages;
    if (cfg_.mtp_depth > kMaxMtpDepth) {
        throw std::invalid_argument("mtp_depth must be in [0, 5]");
    }
    if (cfg_.dflash_enabled() && cfg_.mtp_depth > 0) {
        throw std::invalid_argument("dflash_model_dir and mtp_depth > 0 are mutually exclusive");
    }
    if (cfg_.dflash_enabled() && (cfg_.dflash_block_size < 2u || cfg_.dflash_block_size > 8u)) {
        throw std::invalid_argument("dflash_block_size must be in [2, 8]");
    }
    std::string dev_err;
    if (!cuda_backend_device_available(&dev_err)) {
        throw std::runtime_error(dev_err);
    }
    cfg_.dry_run = false;
    start_runtime(nullptr);
}

void Q4EngineBackend::start_runtime(std::shared_ptr<Q4Engine::ResidentWeights> resident) {
    engine_.reset(new Q4Engine(engine_cfg_, std::move(resident)));
    stage_profile_enabled_.store(engine_->stage_profile_enabled(), std::memory_order_release);
    try {
        allocate_step_buffers();
        allocate_pad_session_locked();
        if (cfg_.kv_tier.enabled()) {
            auto codec = std::make_shared<Qwen4KvCodec>(
                *engine_, cfg_.model_id, engine_->sessions().config().config_hash);
            kv_tier_ = std::make_unique<kv_tier::TieredKvCoordinator>(
                cfg_.kv_tier, std::move(codec));
        }
        metrics_ = BackendMetrics{};
        metrics_.budget = budget_;
        start_worker(/*prewarm=*/true);
    } catch (...) {
        release_runtime();
        throw;
    }
}

Q4EngineBackend::~Q4EngineBackend() {
    stop_worker();
    release_runtime();
}

void Q4EngineBackend::stop_worker() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    idle_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void Q4EngineBackend::release_runtime() {
    if (kv_tier_ != nullptr) {
        kv_tier_->flush_pending_writes();
        kv_tier_.reset();
    }
    destroy_pad_session_locked();
    // Finish all engine streams before releasing pinned host and device buffers.
    engine_.reset();
    free_step_buffers();
    clear_runtime_metadata();
}

void Q4EngineBackend::clear_runtime_metadata() {
    last_session_id_ = kInvalidSession;
    kv_tier_exported_full_pages_.clear();
    extra_graph_bucket_hits_.clear();
    ple_histories_.clear();
    dflash_slot_kv_meta_.clear();
    std::fill(prompt_hidden_tags_.begin(), prompt_hidden_tags_.end(), PromptHiddenTag{});
    session_parent_sid_.clear();
    session_prompt_snap_sid_.clear();
    captured_buckets_.clear();
    bucket_capture_failed_.clear();
    captured_logits_buckets_.clear();
    logits_bucket_capture_failed_.clear();
    captured_topk_buckets_.clear();
    topk_bucket_capture_failed_.clear();
    bucket_staged_lanes_.clear();
    mtp_batch_verify_staged_lanes_.clear();
    mtp_batch_verify_captured_topk_k_.clear();
    mtp_b1_verify_bt_key_ = BlockTableLaneKey{};
    mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
    dflash_b1_verify_bt_key_ = BlockTableLaneKey{};
    dflash_batch_verify_bt_keys_.fill(BlockTableLaneKey{});
}

EngineConfig Q4EngineBackend::prepare_reconfiguration(const BackendConfig& next) const {
    if (!engine_) throw std::runtime_error("Qwen4 backend is unavailable");
    if (next.model_dir != cfg_.model_dir || next.index_path != cfg_.index_path ||
        next.model_id != cfg_.model_id || next.architecture != cfg_.architecture ||
        next.kv_cache_dtype != cfg_.kv_cache_dtype || next.config_hash != cfg_.config_hash ||
        next.max_batched_tokens != cfg_.max_batched_tokens ||
        next.force_ple_on_cpu != cfg_.force_ple_on_cpu || next.mtp_depth != cfg_.mtp_depth ||
        next.dflash_model_dir != cfg_.dflash_model_dir || next.dry_run) {
        throw std::invalid_argument("Qwen4 model and weight layout changes require a restart");
    }
    if ((next.dflash_enabled() &&
         (next.dflash_block_size < 2u || next.dflash_block_size > 8u)) ||
        (!next.dflash_enabled() && next.dflash_block_size != cfg_.dflash_block_size)) {
        throw std::invalid_argument("Invalid Qwen4 dflash_block_size");
    }
    if (next.max_batch_size < 1 || next.max_batch_size > 64 ||
        next.max_batch_size > next.max_resident_states || next.max_kv_pages < 2 ||
        next.max_kv_pages > 65536 || next.max_resident_states < 2 ||
        next.max_resident_states > 1024 || next.max_prefill_chunk < 1 ||
        next.max_prefill_chunk > next.max_batched_tokens || next.gpu_memory_utilization != 0.0) {
        throw std::invalid_argument("Invalid Qwen4 batch size, KV capacity or prefill chunk");
    }
    auto candidate = to_engine_config(next);
    // PLE placement was resolved at cold start and is part of the resident weights.
    candidate.ple_table_on_gpu = engine_cfg_.ple_table_on_gpu;
    candidate.enable_stage_profile = stage_profile_enabled();
    const auto plan = plan_engine_memory(candidate);
    if (!plan.fits_vram) {
        throw std::invalid_argument("Qwen4 runtime exceeds the VRAM budget");
    }
    const size_t current_bytes = engine_->memory_plan().total_vram_bytes;
    if (plan.total_vram_bytes > current_bytes) {
        size_t free_bytes = 0, total_bytes = 0;
        Q4_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (plan.total_vram_bytes - current_bytes > free_bytes) {
            throw std::invalid_argument("Qwen4 runtime exceeds available GPU memory");
        }
    }
    return candidate;
}

std::optional<BudgetSnapshot> Q4EngineBackend::resident_budget(const BackendConfig& next) const {
    return backend_budget_from_engine_config(prepare_reconfiguration(next));
}

void Q4EngineBackend::reconfigure(const BackendConfig& next) {
    auto candidate = prepare_reconfiguration(next);
    const bool rebuild = next.max_kv_pages != cfg_.max_kv_pages ||
                         next.max_batch_size != cfg_.max_batch_size ||
                         next.max_resident_states != cfg_.max_resident_states ||
                         next.scratch_arena_bytes != cfg_.scratch_arena_bytes ||
                         next.dflash_block_size != cfg_.dflash_block_size ||
                         next.enable_cuda_graphs != cfg_.enable_cuda_graphs ||
                         ((cfg_.dflash_enabled() || cfg_.mtp_depth) &&
                          next.speculation_enabled != cfg_.speculation_enabled);
    {
        std::unique_lock lock(mu_);
        if (stop_ || !engine_ || !incoming_queue_.empty() || reset_waiters_ || pause_waiters_ ||
            inflight_enqueues_.load() != 0) {
            throw std::runtime_error("Qwen4 requires an idle backend for reconfiguration");
        }
        idle_cv_.wait(lock, [&] { return !worker_busy_ || stop_; });
        if (stop_ || active_count_ != 0) {
            throw std::runtime_error("Qwen4 worker is unavailable or still processing requests");
        }
    }
    auto previous = cfg_;
    auto previous_engine = engine_cfg_;
    previous_engine.enable_stage_profile = candidate.enable_stage_profile;
    auto resident = engine_->resident_;
    const bool prewarm_on_drain = !rebuild && next.prewarm_small_graphs && !previous.prewarm_small_graphs;
    auto resume = [&](bool allow_prewarm) {
        if (rebuild) {
            budget_ = backend_budget_from_engine_config(engine_cfg_);
            start_runtime(resident);
        } else {
            start_worker(/*prewarm=*/allow_prewarm && prewarm_on_drain);
        }
        std::unique_lock lock(mu_);
        idle_cv_.wait(lock, [&] { return !worker_busy_ || stop_; });
        if (stop_) throw std::runtime_error("Qwen4 worker startup failed");
        lock.unlock();
        // Capture can fall back to eager execution, but pending CUDA errors must abort reload.
        engine_->synchronize();
    };

    stop_worker();
    if (rebuild) release_runtime();
    try {
        cfg_ = next;
        engine_cfg_ = std::move(candidate);
        resume(/*allow_prewarm=*/true);
    } catch (...) {
        stop_worker();
        if (rebuild) release_runtime();
        cfg_ = std::move(previous);
        engine_cfg_ = std::move(previous_engine);
        // A failed cudaMalloc can leave a pending error on this host thread.
        (void)cudaGetLastError();
        try {
            resume(/*allow_prewarm=*/false);
        } catch (...) {
            stop_worker();
            if (rebuild) release_runtime();
            throw std::runtime_error("Qwen4 reload and rollback both failed");
        }
        throw;
    }
}

void Q4EngineBackend::allocate_step_buffers() {
    const size_t max_toks = std::max<size_t>(
        1u, std::min<size_t>(kCudaBackendMaxPrefillChunk,
                             engine_cfg_.max_batched_tokens > 0
                                 ? engine_cfg_.max_batched_tokens
                                 : kCudaBackendMaxPrefillChunk));
    const size_t max_batch = std::max<size_t>(1u, engine_cfg_.max_batch_size);
    const size_t alloc_batch = std::max<size_t>(2u, max_batch);
    const size_t max_pages = SessionGeometry::kMaxPagesPerSequence;
    step_buf_.max_tokens = max_toks;
    step_buf_.max_batch = max_batch;
    step_buf_.max_pages = max_pages;

    step_buf_.token_ids.allocate(max_toks);
    step_buf_.positions.allocate(max_toks);
    step_buf_.positions_i32.allocate(max_toks);
    step_buf_.seq_ids.allocate(max_toks);
    step_buf_.state_indices.allocate(alloc_batch);
    step_buf_.cu_seqlens_q.allocate(alloc_batch + 1u);
    step_buf_.chunk_offsets.allocate(alloc_batch + 1u);
    step_buf_.prefill_cu_seqlens_q.allocate(alloc_batch + 1u);
    step_buf_.prefill_seq_ids.allocate(max_toks);
    step_buf_.emit_token_indices.allocate(max_toks);
    step_buf_.seq_lens.allocate(alloc_batch);
    step_buf_.visible_blocks.allocate(max_toks);
    step_buf_.block_table.allocate(alloc_batch * max_pages);
    step_buf_.has_initial_states.allocate(alloc_batch);
    step_buf_.out_token_ids.allocate(alloc_batch);
    const size_t slots = engine_cfg_.max_resident_states;
    if (engine_cfg_.cache_prompt_hidden) {
        prompt_hidden_tags_.assign(slots, {});
        step_buf_.prompt_hidden.allocate(slots * kHidden);
    }
#ifdef Q4_ENGINE_HAS_MTP_WIRE
    step_buf_.mtp_draft_token_ids.allocate(max_toks);
    step_buf_.mtp_draft_out.allocate(alloc_batch * kMaxMtpDepth);
    step_buf_.mtp_verify_drafts.allocate(kMtpMaxBatchSize * kMaxMtpDepth);
    step_buf_.mtp_sync_src_rows.allocate(kMtpMaxBatchSize * (kMaxMtpDepth + 1u));
#endif

    size_t max_host_batch = alloc_batch;
    for (size_t b : engine_cfg_.cuda_graph_buckets) {
        max_host_batch = std::max(max_host_batch, b);
    }
    const size_t max_host_toks = std::max(max_toks, max_host_batch);
    host_buf_.max_tokens = max_host_toks;
    host_buf_.max_batch = max_host_batch;
    host_buf_.max_pages = max_pages;
    host_buf_.token_ids.allocate(max_host_toks, cudaHostAllocDefault);
    host_buf_.positions.allocate(max_host_toks, cudaHostAllocDefault);
    host_buf_.positions_i32.allocate(max_host_toks, cudaHostAllocDefault);
    host_buf_.seq_ids.allocate(max_host_toks, cudaHostAllocDefault);
    host_buf_.state_indices.allocate(max_host_batch, cudaHostAllocDefault);
    host_buf_.cu_seqlens_q.allocate(max_host_batch + 1u, cudaHostAllocDefault);
    host_buf_.chunk_offsets.allocate(max_host_batch + 1u, cudaHostAllocDefault);
    host_buf_.prefill_cu_seqlens_q.allocate(max_host_batch + 1u, cudaHostAllocDefault);
    host_buf_.prefill_seq_ids.allocate(max_host_toks, cudaHostAllocDefault);
    host_buf_.emit_token_indices.allocate(max_host_toks, cudaHostAllocDefault);
    host_buf_.seq_lens.allocate(max_host_batch, cudaHostAllocDefault);
    host_buf_.visible_blocks.allocate(max_host_toks, cudaHostAllocDefault);
    host_buf_.block_table.allocate(max_host_batch * max_pages, cudaHostAllocDefault);
    host_buf_.has_initial_states.allocate(max_host_batch, cudaHostAllocDefault);
    host_buf_.out_token_ids.allocate(max_host_batch, cudaHostAllocDefault);
#ifdef Q4_ENGINE_HAS_MTP_WIRE
    host_buf_.mtp_draft_token_ids.allocate(max_host_toks, cudaHostAllocDefault);
    host_buf_.mtp_draft_out.allocate(max_host_batch * kMaxMtpDepth, cudaHostAllocDefault);
    host_buf_.mtp_verify_drafts.allocate(kMtpMaxBatchSize * kMaxMtpDepth, cudaHostAllocDefault);
    host_buf_.mtp_sync_src_rows.allocate(kMtpMaxBatchSize * (kMaxMtpDepth + 1u),
                                         cudaHostAllocDefault);
#endif
    mtp_draft_done_evt_ = CudaEvent::create(cudaEventDisableTiming);
    const size_t mtp_drafts_cap =
        static_cast<size_t>(kMtpMaxBatchSize) * static_cast<size_t>(kMaxMtpDepth);
    const size_t slab_bytes =
        compute_mixed_h2d_slab_bytes(max_host_toks, max_host_batch, max_pages, mtp_drafts_cap);
    host_buf_.mixed_h2d_slab_bytes = slab_bytes;
    step_buf_.mixed_h2d_slab_bytes = slab_bytes;
    host_buf_.mixed_h2d_slab_host.allocate(slab_bytes, cudaHostAllocDefault);
    step_buf_.mixed_h2d_slab_dev.allocate(slab_bytes);
}

void Q4EngineBackend::ensure_penalty_buffers(size_t prompt_need, size_t output_need) {
    if (prompt_need > step_buf_.prompt_ids_cap) {
        step_buf_.prompt_ids_i32.reset();
        step_buf_.prompt_ids_cap = 0;
        const size_t new_cap = std::max(prompt_need, size_t{256});
        step_buf_.prompt_ids_i32.allocate(new_cap);
        step_buf_.prompt_ids_cap = new_cap;
    }
    if (output_need > step_buf_.output_ids_cap) {
        step_buf_.output_ids_i32.reset();
        step_buf_.output_ids_cap = 0;
        const size_t new_cap = std::max(output_need, size_t{256});
        step_buf_.output_ids_i32.allocate(new_cap);
        step_buf_.output_ids_cap = new_cap;
    }
}

void Q4EngineBackend::free_step_buffers() noexcept {
    prompt_hidden_tags_.clear();
    step_buf_ = DeviceStepBuffers{};
    host_buf_ = PinnedHostBuffers{};
    mtp_draft_done_evt_.reset();
}

void Q4EngineBackend::allocate_pad_session_locked() {
    if (engine_ == nullptr) return;
    SessionPool& pool = engine_->sessions();
    const SessionId sid = pool.create_session(cfg_.config_hash);
    if (sid == kInvalidSession) {
        throw std::runtime_error("Q4EngineBackend: failed to create permanent pad session");
    }
    pool.set_active(sid, true);
    pool.set_pinned(sid, true);
    try {
        std::string pool_err;
        auto wp = pool.prepare_write(sid, 1, &pool_err);
        if (!wp.has_value() || wp->target_state_slot == kInvalidStateSlot ||
            wp->target_pages.empty()) {
            throw std::runtime_error(
                "Q4EngineBackend: failed to allocate pad session slot/page: " + pool_err);
        }
        engine_->execute_write_plan(*wp);
        pad_session_id_ = sid;
        pad_state_slot_ = wp->target_state_slot;
        pad_page_id_ = wp->target_pages[0];
    } catch (...) {
        try {
            pool.destroy_session(sid);
        } catch (...) {
        }
        throw;
    }
}

void Q4EngineBackend::destroy_pad_session_locked() noexcept {
    if (engine_ != nullptr && pad_session_id_ != kInvalidSession) {
        try {
            engine_->sessions().destroy_session(pad_session_id_);
        } catch (...) {
        }
    }
    pad_session_id_ = kInvalidSession;
    pad_state_slot_ = kInvalidStateSlot;
    pad_page_id_ = kInvalidPage;
}

void Q4EngineBackend::stage_step_metadata(const std::vector<int64_t>& host_tokens,
                                          const std::vector<int64_t>& host_positions,
                                          const std::vector<int32_t>& host_positions_i32,
                                          const std::vector<int32_t>& host_seq_ids,
                                          StateSlotId state_slot,
                                          int32_t seq_len,
                                          const std::vector<int32_t>& host_visible_blocks,
                                          const std::vector<PageId>& pages,
                                          bool has_initial_state,
                                          bool use_graph_bucket_1) {
    const size_t n = host_tokens.size();
    cudaStream_t s = engine_->primary_stream();
    const int32_t state_i32 = static_cast<int32_t>(state_slot);
    const int32_t cu[2] = {0, static_cast<int32_t>(n)};
    const uint8_t has_init = has_initial_state ? 1u : 0u;
    const size_t copy_pages = std::min(pages.size(), step_buf_.max_pages);

    if (use_graph_bucket_1) {
        const auto* gb = engine_->bucket_buffers(1);
        if (gb == nullptr) {
            throw std::runtime_error("Q4EngineBackend: missing CUDA Graph bucket 1 buffers");
        }
        host_buf_.token_ids.get()[0] = host_tokens[0];
        host_buf_.positions.get()[0] = host_positions[0];
        host_buf_.positions_i32.get()[0] = host_positions_i32[0];
        host_buf_.seq_ids.get()[0] = host_seq_ids[0];
        host_buf_.state_indices.get()[0] = state_i32;
        host_buf_.cu_seqlens_q.get()[0] = cu[0];
        host_buf_.cu_seqlens_q.get()[1] = cu[1];
        host_buf_.seq_lens.get()[0] = seq_len;
        host_buf_.visible_blocks.get()[0] = host_visible_blocks[0];
        host_buf_.has_initial_states.get()[0] = has_init;
        Q4_CHECK(cudaMemcpyAsync(gb->token_ids, host_buf_.token_ids.get(), sizeof(int64_t),
                                 cudaMemcpyHostToDevice, s));
        Q4_CHECK(cudaMemcpyAsync(gb->positions, host_buf_.positions.get(), sizeof(int64_t),
                                 cudaMemcpyHostToDevice, s));
        Q4_CHECK(cudaMemcpyAsync(gb->positions_i32, host_buf_.positions_i32.get(), sizeof(int32_t),
                                 cudaMemcpyHostToDevice, s));
        Q4_CHECK(cudaMemcpyAsync(gb->seq_ids, host_buf_.seq_ids.get(), sizeof(int32_t),
                                 cudaMemcpyHostToDevice, s));
        Q4_CHECK(cudaMemcpyAsync(gb->state_indices, host_buf_.state_indices.get(), sizeof(int32_t),
                                 cudaMemcpyHostToDevice, s));
        Q4_CHECK(cudaMemcpyAsync(gb->cu_seqlens_q, host_buf_.cu_seqlens_q.get(), 2u * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, s));
        Q4_CHECK(cudaMemcpyAsync(gb->seq_lens, host_buf_.seq_lens.get(), sizeof(int32_t),
                                 cudaMemcpyHostToDevice, s));
        Q4_CHECK(cudaMemcpyAsync(gb->visible_blocks, host_buf_.visible_blocks.get(), sizeof(int32_t),
                                 cudaMemcpyHostToDevice, s));
        if (copy_pages > 0) {
            std::copy_n(pages.data(), copy_pages, host_buf_.block_table.get());
            Q4_CHECK(cudaMemcpyAsync(gb->block_table, host_buf_.block_table.get(),
                                     copy_pages * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
        } else {
            host_buf_.block_table.get()[0] = 0;
            Q4_CHECK(cudaMemsetAsync(gb->block_table, 0, sizeof(int32_t), s));
        }
        Q4_CHECK(cudaMemcpyAsync(gb->has_initial_states, host_buf_.has_initial_states.get(),
                                 sizeof(uint8_t), cudaMemcpyHostToDevice, s));
        return;
    }

    std::copy_n(host_tokens.data(), n, host_buf_.token_ids.get());
    std::copy_n(host_positions.data(), n, host_buf_.positions.get());
    std::copy_n(host_positions_i32.data(), n, host_buf_.positions_i32.get());
    std::copy_n(host_seq_ids.data(), n, host_buf_.seq_ids.get());
    host_buf_.state_indices.get()[0] = state_i32;
    host_buf_.cu_seqlens_q.get()[0] = cu[0];
    host_buf_.cu_seqlens_q.get()[1] = cu[1];
    const int32_t total_chunks = static_cast<int32_t>((n + 63u) / 64u);
    host_buf_.chunk_offsets.get()[0] = 0;
    host_buf_.chunk_offsets.get()[1] = total_chunks;
    host_buf_.seq_lens.get()[0] = seq_len;
    std::copy_n(host_visible_blocks.data(), n, host_buf_.visible_blocks.get());
    host_buf_.has_initial_states.get()[0] = has_init;

    Q4_CHECK(cudaMemcpyAsync(step_buf_.token_ids.get(), host_buf_.token_ids.get(), n * sizeof(int64_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(), host_buf_.positions.get(), n * sizeof(int64_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.positions_i32.get(), host_buf_.positions_i32.get(), n * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(), host_buf_.seq_ids.get(), n * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.state_indices.get(), host_buf_.state_indices.get(), sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(), host_buf_.cu_seqlens_q.get(), 2u * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.chunk_offsets.get(), host_buf_.chunk_offsets.get(), 2u * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(), host_buf_.seq_lens.get(), sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.visible_blocks.get(), host_buf_.visible_blocks.get(),
                             n * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    if (copy_pages > 0) {
        std::copy_n(pages.data(), copy_pages, host_buf_.block_table.get());
        Q4_CHECK(cudaMemcpyAsync(step_buf_.block_table.get(), host_buf_.block_table.get(),
                                 copy_pages * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, s));
    } else {
        Q4_CHECK(cudaMemsetAsync(step_buf_.block_table.get(), 0, sizeof(int32_t), s));
    }
    Q4_CHECK(cudaMemcpyAsync(step_buf_.has_initial_states.get(), host_buf_.has_initial_states.get(),
                             sizeof(uint8_t), cudaMemcpyHostToDevice, s));
}

int32_t Q4EngineBackend::read_first_output_token(bool from_graph_bucket_1) {
    cudaStream_t s = engine_->primary_stream();
    const int32_t* dev_ptr = step_buf_.out_token_ids.get();
    if (from_graph_bucket_1) {
        const auto* gb = engine_->bucket_buffers(1);
        if (gb == nullptr) {
            throw std::runtime_error("Q4EngineBackend: missing CUDA Graph bucket 1 buffers");
        }
        dev_ptr = gb->out_token_ids;
    }
    Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), dev_ptr, sizeof(int32_t),
                             cudaMemcpyDeviceToHost, s));
    if (__builtin_expect(engine_->stage_profile_enabled(), 0)) {
        const auto t_sync0 = std::chrono::steady_clock::now();
        Q4_CHECK(cudaStreamSynchronize(s));
        const double sync_us = std::chrono::duration<double, std::micro>(
                                   std::chrono::steady_clock::now() - t_sync0)
                                   .count();
        engine_->record_host_sync_us(sync_us);
    } else {
        Q4_CHECK(cudaStreamSynchronize(s));
    }
    return host_buf_.out_token_ids.get()[0];
}


// 同一批的所有输出模式与可见性分档共享同一个输入输出连续缓冲区。
// 写入占位空行前先作废已暂存的表（录制失败时也要作废），并保持填充数据有效直到录制消费完成。
template <typename Capture>
void Q4EngineBackend::capture_padded_decode_locked(
    size_t b_pad, const Q4Engine::GraphBucketBuffers* gb, Capture capture) {
    bucket_staged_lanes_.erase(b_pad);
    const size_t max_pages = SessionGeometry::kMaxPagesPerSequence;
    std::vector<int64_t> pad_tok(b_pad, 0);
    std::vector<int64_t> pad_pos(b_pad, 0);
    std::vector<int32_t> pad_pos_i32(b_pad, 0);
    std::vector<int32_t> pad_seq_ids(b_pad);
    std::vector<int32_t> pad_state(b_pad, static_cast<int32_t>(pad_state_slot_));
    std::vector<int32_t> pad_cu(b_pad + 1u);
    std::vector<int32_t> pad_seq_lens(b_pad, 1);
    std::vector<int32_t> pad_vis(b_pad, 0);
    std::vector<int32_t> pad_bt(b_pad * max_pages, 0);
    std::vector<uint8_t> pad_has_init(b_pad, 0);
    std::vector<q4::PleTable::History> pad_priors(b_pad, q4::PleTable::initial);
    std::vector<q4::PleTable::History> pad_next_priors(b_pad);
    for (size_t i = 0; i < b_pad; ++i) {
        pad_seq_ids[i] = static_cast<int32_t>(i);
        pad_cu[i] = static_cast<int32_t>(i);
        pad_bt[i * max_pages] = static_cast<int32_t>(pad_page_id_);
    }
    pad_cu[b_pad] = static_cast<int32_t>(b_pad);

    cudaStream_t s = engine_->primary_stream();
    Q4_CHECK(cudaMemcpyAsync(gb->token_ids, pad_tok.data(), b_pad * sizeof(int64_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(gb->positions, pad_pos.data(), b_pad * sizeof(int64_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(gb->positions_i32, pad_pos_i32.data(), b_pad * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(gb->seq_ids, pad_seq_ids.data(), b_pad * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(gb->state_indices, pad_state.data(), b_pad * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(gb->cu_seqlens_q, pad_cu.data(), (b_pad + 1u) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(gb->seq_lens, pad_seq_lens.data(), b_pad * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(gb->visible_blocks, pad_vis.data(), b_pad * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(gb->block_table, pad_bt.data(), pad_bt.size() * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(gb->has_initial_states, pad_has_init.data(),
                             b_pad * sizeof(uint8_t), cudaMemcpyHostToDevice, s));
    engine_->stage_ple_async(pad_tok, {}, pad_priors, pad_next_priors);
    capture();
}

bool Q4EngineBackend::ensure_decode_graph_bucket_locked(size_t b_pad, DecodeVisibility visibility) {
    if (!cfg_.enable_cuda_graphs || b_pad == 0) {
        return false;
    }
    const size_t cache_key = visibility.key(b_pad);
    if (captured_buckets_.count(cache_key) > 0 && engine_->has_captured_graph(b_pad, visibility)) {
        return true;
    }
    if (bucket_capture_failed_.count(cache_key) > 0) {
        return false;
    }
    const auto* gb = engine_->bucket_buffers(b_pad);
    if (gb == nullptr) {
        return false;
    }
    if (engine_->has_captured_graph(b_pad, visibility)) {
        captured_buckets_.insert(cache_key);
        bucket_staged_lanes_.erase(b_pad);
        return true;
    }

    try {
        capture_padded_decode_locked(b_pad, gb, [&] {
            engine_->capture_decode_graph(b_pad, /*greedy=*/true, visibility);
        });
        captured_buckets_.insert(cache_key);
        return true;
    } catch (...) {
        bucket_capture_failed_.insert(cache_key);
        return false;
    }
}

bool Q4EngineBackend::ensure_decode_logits_graph_bucket_locked(size_t b_pad, DecodeVisibility visibility) {
    if (!cfg_.enable_cuda_graphs || b_pad == 0) {
        return false;
    }
    const size_t cache_key = visibility.key(b_pad);
    if (captured_logits_buckets_.count(cache_key) > 0 &&
        engine_->has_captured_logits_graph(b_pad, visibility)) {
        return true;
    }
    if (logits_bucket_capture_failed_.count(cache_key) > 0) {
        return false;
    }
    const auto* gb = engine_->bucket_buffers(b_pad);
    if (gb == nullptr) {
        return false;
    }
    if (engine_->has_captured_logits_graph(b_pad, visibility)) {
        captured_logits_buckets_.insert(cache_key);
        bucket_staged_lanes_.erase(b_pad);
        return true;
    }

    try {
        capture_padded_decode_locked(b_pad, gb, [&] {
            engine_->capture_decode_logits_graph(b_pad, visibility);
        });
        captured_logits_buckets_.insert(cache_key);
        return true;
    } catch (...) {
        logits_bucket_capture_failed_.insert(cache_key);
        return false;
    }
}

bool Q4EngineBackend::ensure_decode_topk_graph_bucket_locked(size_t b_pad,
                                                             int required_top_k,
                                                             DecodeVisibility visibility) {
    if (!cfg_.enable_cuda_graphs || b_pad == 0 || b_pad > 32u ||
        required_top_k < 1 || required_top_k > 64) {
        return false;
    }
    const size_t cache_key = visibility.key(b_pad);
    const int cur_k = engine_->captured_decode_topk_k(b_pad, visibility);
    if (captured_topk_buckets_.count(cache_key) > 0 &&
        engine_->has_captured_topk_graph(b_pad, visibility) &&
        cur_k >= required_top_k) {
        return true;
    }
    if (topk_bucket_capture_failed_.count(cache_key) > 0) {
        return false;
    }
    const auto* gb = engine_->bucket_buffers(b_pad);
    if (gb == nullptr) {
        return false;
    }
    if (engine_->has_captured_topk_graph(b_pad, visibility) && cur_k >= required_top_k) {
        captured_topk_buckets_.insert(cache_key);
        bucket_staged_lanes_.erase(b_pad);
        return true;
    }
    // 首次录制时直接使用实际需要的 top_k（例如 20 时第二步归约显著更快）；
    // 如果后续请求需要更大的 top_k（<= 64），再一次性升级为 64。
    const int capture_k = (cur_k > 0) ? 64 : required_top_k;

    try {
        capture_padded_decode_locked(b_pad, gb, [&] {
            engine_->capture_decode_topk_graph(b_pad, capture_k, visibility);
        });
        captured_topk_buckets_.insert(cache_key);
        return true;
    } catch (...) {
        topk_bucket_capture_failed_.insert(cache_key);
        return false;
    }
}

void Q4EngineBackend::record_graph_bucket_locked(size_t bucket) {
    if (bucket == 0) {
        ++metrics_.eager_fallback_hits;
        return;
    }
    for (size_t i = 0; i < kDefaultCudaGraphBuckets.size(); ++i) {
        if (kDefaultCudaGraphBuckets[i] == bucket) {
            ++metrics_.cuda_graph_bucket_hits[i];
            return;
        }
    }
    ++extra_graph_bucket_hits_[bucket];
}

void Q4EngineBackend::set_stage_profile_enabled(bool enabled) {
    std::unique_lock<std::mutex> lock(mu_);
    if (engine_ == nullptr) return;
    ++pause_waiters_;
    struct PauseWaiterGuard {
        size_t& waiters;
        std::condition_variable& cv;
        ~PauseWaiterGuard() {
            if (waiters > 0) --waiters;
            cv.notify_all();
        }
    } guard{pause_waiters_, cv_};
    cv_.notify_all();
    idle_cv_.wait(lock, [&]() { return !worker_busy_ || worker_paused_ || stop_; });
    if (stop_) return;
    engine_->synchronize();
    engine_->set_stage_profile_enabled(enabled);
    stage_profile_enabled_.store(engine_->stage_profile_enabled(), std::memory_order_release);
}

bool Q4EngineBackend::stage_profile_enabled() const noexcept {
    return stage_profile_enabled_.load(std::memory_order_acquire);
}

void Q4EngineBackend::reset_stage_profile() {
    std::unique_lock<std::mutex> lock(mu_);
    if (engine_ == nullptr) return;
    ++pause_waiters_;
    struct PauseWaiterGuard {
        size_t& waiters;
        std::condition_variable& cv;
        ~PauseWaiterGuard() {
            if (waiters > 0) --waiters;
            cv.notify_all();
        }
    } guard{pause_waiters_, cv_};
    cv_.notify_all();
    idle_cv_.wait(lock, [&]() { return !worker_busy_ || worker_paused_ || stop_; });
    if (stop_) return;
    engine_->synchronize();
    engine_->reset_stage_profile();
}

StageProfileReport Q4EngineBackend::stage_profile_report() const {
    std::unique_lock<std::mutex> lock(mu_);
    if (engine_ == nullptr) return StageProfileReport{};
    ++pause_waiters_;
    struct PauseWaiterGuard {
        size_t& waiters;
        std::condition_variable& cv;
        ~PauseWaiterGuard() {
            if (waiters > 0) --waiters;
            cv.notify_all();
        }
    } guard{pause_waiters_, cv_};
    cv_.notify_all();
    idle_cv_.wait(lock, [&]() { return !worker_busy_ || worker_paused_ || stop_; });
    if (stop_) return StageProfileReport{};
    engine_->synchronize();
    return engine_->stage_profile_report();
}

std::optional<GenericStageProfileReport> Q4EngineBackend::generic_stage_profile_report() const {
    const StageProfileReport rep = stage_profile_report();
    constexpr uint64_t kSubStageMask =
        (uint64_t{1} << static_cast<size_t>(StageProfileId::GdnConv)) |
        (uint64_t{1} << static_cast<size_t>(StageProfileId::GdnRecurrent)) |
        (uint64_t{1} << static_cast<size_t>(StageProfileId::QsaPrepare)) |
        (uint64_t{1} << static_cast<size_t>(StageProfileId::QsaIndex)) |
        (uint64_t{1} << static_cast<size_t>(StageProfileId::QsaAttn)) |
        (uint64_t{1} << static_cast<size_t>(StageProfileId::QsaOProj));
    return GenericStageProfileReport::from_basic(
        rep,
        StageProfileTextOptions{"Stage Profile", /*tabular=*/true, kSubStageMask},
        StageProfileJsonOptions{
            /*stages_as_object=*/false,
            /*include_per_step_us=*/true,
            /*skip_zero_calls=*/true});
}

uint64_t Q4EngineBackend::extra_graph_bucket_hits(size_t bucket) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = extra_graph_bucket_hits_.find(bucket);
    return it != extra_graph_bucket_hits_.end() ? it->second : 0u;
}

BackendMetrics Q4EngineBackend::metrics() const {
    std::lock_guard<std::mutex> lock(mu_);
    BackendMetrics out = metrics_;
    if (engine_ != nullptr) {
        out.session_stats = engine_->sessions().stats();
        out.session_capacity = engine_->sessions().capacity_snapshot();
    }
    if (kv_tier_ != nullptr) {
        out.kv_tier_stats = kv_tier_->stats();
    }
    out.budget = budget_;
    return out;
}

void Q4EngineBackend::reset_session_cache() {
    std::unique_lock<std::mutex> lock(mu_);
    if (engine_ == nullptr) return;
    ++reset_waiters_;
    struct ResetWaiterGuard {
        size_t& waiters;
        std::condition_variable& cv;
        ~ResetWaiterGuard() {
            if (waiters > 0) --waiters;
            cv.notify_all();
        }
    } guard{reset_waiters_, cv_};
    cv_.notify_all();
    idle_cv_.wait(lock, [&]() { return (!worker_busy_ && active_count_ == 0) || stop_; });
    if (stop_) return;

    engine_->synchronize();
    if (kv_tier_ != nullptr) {
        kv_tier_->flush_pending_writes();
        kv_tier_->clear();
    }
    SessionPool& pool = engine_->sessions();
    std::vector<SessionId> to_destroy;
    to_destroy.reserve(ple_histories_.size() + 2);
    for (const auto& kv : ple_histories_) {
        to_destroy.push_back(kv.first);
    }
    if (last_session_id_ != kInvalidSession) {
        to_destroy.push_back(last_session_id_);
        last_session_id_ = kInvalidSession;
    }
    for (SessionId cached_sid : to_destroy) {
        pool.destroy_session(cached_sid);
    }
    destroy_pad_session_locked();
    clear_runtime_metadata();
    engine_->destroy_cuda_graphs();
    allocate_pad_session_locked();
    metrics_ = BackendMetrics{};
    metrics_.budget = budget_;
    // Requests submitted while the worker drains a reset belong to the next epoch.
    metrics_.requests_active = metrics_.requests_total = incoming_queue_.size();
}

void Q4EngineBackend::configure_tool_spec(ToolMarkers markers,
                                          std::vector<PreTokenizedToolSpec> specs) {
    std::lock_guard<std::mutex> lock(mu_);
    tool_markers_ = std::move(markers);
    tool_specs_ = std::move(specs);
    ++tool_spec_version_;
}

void Q4EngineBackend::clear_tool_spec() {
    std::lock_guard<std::mutex> lock(mu_);
    tool_markers_ = ToolMarkers{};
    tool_specs_.clear();
    ++tool_spec_version_;
}


GenerationSummary Q4EngineBackend::generate(const GenerationRequest& req,
                                            const TokenCallback& on_token) {
    const auto t0 = std::chrono::steady_clock::now();
    if (req.prompt_ids.empty()) {
        throw std::invalid_argument("GenerationRequest::prompt_ids must not be empty");
    }
    if (req.mtp_depth > kMaxMtpDepth) {
        throw std::invalid_argument("GenerationRequest::mtp_depth must be in [0, 5]");
    }
    if (req.prompt_ids.size() > cfg_.max_seq_len ||
        req.max_tokens > cfg_.max_seq_len - req.prompt_ids.size()) {
        throw std::invalid_argument("prompt_ids + max_tokens exceeds max_seq_len");
    }

    if (req.is_cancelled && req.is_cancelled()) {
        GenerationSummary out{};
        out.request_id = req.request_id;
        out.prompt_tokens = req.prompt_ids.size();
        out.finish_reason = "cancelled";
        return out;
    }

    struct InflightEnqueueGuard {
        std::atomic<size_t>* counter = nullptr;
        std::condition_variable* cv = nullptr;
        ~InflightEnqueueGuard() {
            if (counter != nullptr) {
                counter->fetch_sub(1u, std::memory_order_acq_rel);
                if (cv != nullptr) {
                    cv->notify_one();
                }
            }
        }
    };
    inflight_enqueues_.fetch_add(1u, std::memory_order_acq_rel);
    InflightEnqueueGuard enqueue_guard{&inflight_enqueues_, &cv_};

    auto rs = std::make_shared<RequestState>();
    rs->req = req;
    rs->req.is_cancelled = {}; // The probe belongs exclusively to the caller thread.
    rs->has_callback = on_token || req.is_cancelled;
    rs->cfg_hash = req.config_hash != 0 ? req.config_hash : cfg_.config_hash;
    rs->t0 = t0;
    rs->penalties_active = has_sampling_penalties(req);
    rs->base_sampling = make_qwen4_sampling_options(req);
    rs->use_greedy = rs->base_sampling.greedy;
    rs->rng = RequestRng(req.seed);

    {
        std::lock_guard<std::mutex> lock(mu_);
        if (engine_ == nullptr || stop_) {
            throw std::runtime_error("Q4EngineBackend is not initialized");
        }
        rs->request_id = req.request_id != 0 ? req.request_id : next_req_id_++;
        rs->summary.request_id = rs->request_id;
        rs->summary.prompt_tokens = req.prompt_ids.size();
        incoming_queue_.push_back(rs);
        ++metrics_.requests_total;
        ++metrics_.requests_active;
        inflight_enqueues_.fetch_sub(1u, std::memory_order_acq_rel);
        enqueue_guard.counter = nullptr;
    }
    cv_.notify_one();

    return rs->wait(req.is_cancelled, on_token, [this] {
        {
            std::lock_guard<std::mutex> lock(mu_);
            delivery_ready_ = true;
        }
        cv_.notify_one();
    });
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
