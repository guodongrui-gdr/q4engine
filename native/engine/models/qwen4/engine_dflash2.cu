#include "engine/models/qwen4/engine_internal.cuh"
#include "engine/models/qwen4/dflash2_verify_topk_kernel.cuh"

#include <array>
#include <bit>
#include <chrono>
#include <memory>
#include <mutex>
#include <unordered_map>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

namespace q4::engine {

namespace {

// Pre-allocated 4-slot pinned host ring for async DFlash2 fallback KV metadata
// uploads (16 slot IDs + 16 positions per slot) so cudaMemcpyAsync never syncs
// on pageable host vectors.
struct PinnedFallbackKvStaging {
    static constexpr size_t kSlots = 4;
    static constexpr size_t kMaxBatch = 16;
    struct Slot {
        int32_t* host_buf = nullptr; // [2 * kMaxBatch]: [0..15] slots, [16..31] positions
        cudaEvent_t done_evt = nullptr;
        bool in_flight = false;
    };
    std::array<Slot, kSlots> slots{};
    size_t cursor = 0;

    void preallocate() {
        for (auto& slot : slots) {
            if (slot.host_buf == nullptr) {
                Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&slot.host_buf),
                                       2u * kMaxBatch * sizeof(int32_t),
                                       cudaHostAllocDefault));
                std::memset(slot.host_buf, 0, 2u * kMaxBatch * sizeof(int32_t));
            }
            if (slot.done_evt == nullptr) {
                Q4_CHECK(cudaEventCreateWithFlags(&slot.done_evt, cudaEventDisableTiming));
            }
            slot.in_flight = false;
        }
        cursor = 0;
    }

    int32_t* acquire(bool in_graph_capture, cudaEvent_t*& out_evt, bool*& out_in_flight) {
        Slot& slot = slots[cursor];
        cursor = (cursor + 1u) % kSlots;
        if (!in_graph_capture && slot.in_flight && slot.done_evt != nullptr) {
            Q4_CHECK(cudaEventSynchronize(slot.done_evt));
            slot.in_flight = false;
        }
        if (slot.host_buf == nullptr) {
            Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&slot.host_buf),
                                   2u * kMaxBatch * sizeof(int32_t),
                                   cudaHostAllocDefault));
        }
        if (!in_graph_capture && slot.done_evt == nullptr) {
            Q4_CHECK(cudaEventCreateWithFlags(&slot.done_evt, cudaEventDisableTiming));
        }
        out_evt = &slot.done_evt;
        out_in_flight = &slot.in_flight;
        return slot.host_buf;
    }

    void release() noexcept {
        for (auto& slot : slots) {
            if (slot.done_evt != nullptr) {
                cudaEventDestroy(slot.done_evt);
                slot.done_evt = nullptr;
            }
            if (slot.host_buf != nullptr) {
                cudaFreeHost(slot.host_buf);
                slot.host_buf = nullptr;
            }
            slot.in_flight = false;
        }
        cursor = 0;
    }

    ~PinnedFallbackKvStaging() { release(); }
};

std::mutex& fallback_kv_staging_mutex() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const Q4Engine*, std::unique_ptr<PinnedFallbackKvStaging>>&
fallback_kv_staging_registry() {
    static std::unordered_map<const Q4Engine*, std::unique_ptr<PinnedFallbackKvStaging>> reg;
    return reg;
}

PinnedFallbackKvStaging& fallback_kv_staging_for(const Q4Engine* engine) {
    std::lock_guard<std::mutex> lock(fallback_kv_staging_mutex());
    auto& entry = fallback_kv_staging_registry()[engine];
    if (!entry) {
        entry = std::make_unique<PinnedFallbackKvStaging>();
    }
    return *entry;
}

void preallocate_fallback_kv_staging(const Q4Engine* engine) {
    fallback_kv_staging_for(engine).preallocate();
}

void release_fallback_kv_staging(const Q4Engine* engine) noexcept {
    try {
        std::lock_guard<std::mutex> lock(fallback_kv_staging_mutex());
        fallback_kv_staging_registry().erase(engine);
    } catch (...) {
    }
}

// The previous draft can come from any lane, even if verification shrinks B.
// Keep all confidence lanes ahead of the active outputs in a single D2H copy.
// CPU fallback owns the host results and copies just the confidence prefix.
constexpr size_t dflash_verify_snapshot_bytes(size_t results) noexcept {
    return kEngineDFlash2MaxVerifyBatch * sizeof(float) +
           results * sizeof(DFlash2VerifyDeviceOutput);
}
static_assert(dflash_verify_snapshot_bytes(0) % alignof(DFlash2VerifyDeviceOutput) == 0);

// Scatters batch-indexed DFlash2 sparse draft distributions [B, K, 16] into per-slot
// persistent tables [max_slots, 7, 16] indexed by kv_slots[b]. CUDA-Graph safe, 0 stack/local.
__global__ void dflash_scatter_slot_draft_dist_kernel(
    const int32_t* __restrict__ src_cand_ids,
    const float* __restrict__ src_draft_probs,
    const int32_t* __restrict__ kv_slots,
    int32_t* __restrict__ slot_cand_ids,
    float* __restrict__ slot_draft_probs,
    int batch_size,
    int draft_len,
    int max_slots) {
    const int b = static_cast<int>(blockIdx.x);
    const int idx = static_cast<int>(threadIdx.x);
    const int count = draft_len * static_cast<int>(kEngineDFlash2SelectorTopK);
    if (b >= batch_size || idx >= count) return;
    const int32_t slot = eng_ld_ca_s32(kv_slots + b);
    if (slot < 0 || slot >= max_slots) return;
    const size_t src_off = static_cast<size_t>(b) * static_cast<size_t>(count) + static_cast<size_t>(idx);
    const size_t slot_stride = kEngineDFlash2MaxDraftLen * kEngineDFlash2SelectorTopK;
    const size_t dst_off = static_cast<size_t>(slot) * slot_stride + static_cast<size_t>(idx);
    slot_cand_ids[dst_off] = eng_ld_ca_s32(src_cand_ids + src_off);
    slot_draft_probs[dst_off] = src_draft_probs[src_off];
}

// 按 state_indices[b] 将每个槽位常驻的 DFlash2 稀疏草稿分布 [max_slots, 7, 16]
// 收集到按批次索引的临时缓冲区 [B, K, 16] 中供校验使用。超出范围的槽位
// （例如 CUDA 固化执行图录制时的占位空槽）会安全清零。兼容 CUDA 固化执行图，无栈帧、无本地内存。
__global__ void dflash_gather_slot_draft_dist_kernel(
    const int32_t* __restrict__ slot_cand_ids,
    const float* __restrict__ slot_draft_probs,
    const int32_t* __restrict__ state_indices,
    int32_t* __restrict__ dst_cand_ids,
    float* __restrict__ dst_draft_probs,
    int batch_size,
    int draft_len,
    int max_slots) {
    const int b = static_cast<int>(blockIdx.x);
    const int idx = static_cast<int>(threadIdx.x);
    const int count = draft_len * static_cast<int>(kEngineDFlash2SelectorTopK);
    if (b >= batch_size || idx >= count) return;
    const int32_t slot = eng_ld_ca_s32(state_indices + b);
    const size_t dst_off = static_cast<size_t>(b) * static_cast<size_t>(count) + static_cast<size_t>(idx);
    if (slot >= 0 && slot < max_slots) {
        const size_t slot_stride = kEngineDFlash2MaxDraftLen * kEngineDFlash2SelectorTopK;
        const size_t src_off = static_cast<size_t>(slot) * slot_stride + static_cast<size_t>(idx);
        dst_cand_ids[dst_off] = eng_ld_ca_s32(slot_cand_ids + src_off);
        dst_draft_probs[dst_off] = slot_draft_probs[src_off];
    } else {
        dst_cand_ids[dst_off] = 0;
        dst_draft_probs[dst_off] = 0.0f;
    }
}

// 单次启动的单并发 DFlash2 校验准备核函数：从锁页主机到设备连续缓冲区与设备端 draft_tokens 读取参数
// （当 DoGpuPle == true 时额外执行 GPU PLE 哈希与 256 位读取）。
// Grid: 1, Block: 256。无本地内存、无栈帧，兼容 CUDA 固化执行图，不对可变缓冲区使用 __ldg。
template <bool DoGpuPle>
__global__ __launch_bounds__(256, 4) void dflash_prepare_b1_verify_kernel(
    const Q4Engine::DFlash2B1VerifyMetaSlab* __restrict__ meta,
    const int32_t* __restrict__ src_draft_tokens,
    int64_t* __restrict__ dst_token_ids,
    int64_t* __restrict__ dst_positions,
    int32_t* __restrict__ dst_positions_i32,
    int32_t* __restrict__ dst_seq_ids,
    int32_t* __restrict__ dst_state_indices,
    int32_t* __restrict__ dst_cu,
    int32_t* __restrict__ dst_seq_lens,
    int32_t* __restrict__ dst_visible_blocks,
    uint8_t* __restrict__ dst_has_initial_states,
    int32_t* __restrict__ dst_draft_tokens,
    int32_t* __restrict__ dst_kv_slot,
    int32_t* __restrict__ dst_kv_valid_start,
    int32_t* __restrict__ dst_verify_start_pos,
    float* __restrict__ dst_temp,
    float* __restrict__ dst_top_p,
    double* __restrict__ dst_next_sel_uniforms,
    int32_t* __restrict__ dst_tree_draft_kv_slot,
    int32_t* __restrict__ dst_tree_winning_slot,
    double* __restrict__ dst_next_sel_uniforms_b,
    const Q4Engine::GpuPleHashConstants* __restrict__ ple_consts,
    const uint8_t* __restrict__ ple_table_gpu,
    uint8_t* __restrict__ ple_device_raw) {
    __shared__ int64_t s_tokens[kEngineDFlash2MaxBlockSize];
    __shared__ int64_t s_prior[2];
    __shared__ uint64_t s_row_ids[kEngineDFlash2MaxBlockSize * kPleHeads];

    const int tid = static_cast<int>(threadIdx.x);
    const int M = eng_ld_ca_s32(&meta->total_tokens);
    const int K = eng_ld_ca_s32(&meta->draft_len);
    const int next_u_cnt_raw = eng_ld_ca_s32(&meta->next_sel_u_count);
    const int next_u_cnt = (next_u_cnt_raw > 0) ? next_u_cnt_raw : K;
    const uint8_t use_inline = eng_ld_ca_u8(&meta->use_inline_drafts);

    if (tid < M) {
        int64_t tok = 0;
        if (tid == 0) {
            tok = eng_ld_ca_s64(&meta->anchor_tok);
        } else {
            const int32_t dtok = use_inline
                                     ? eng_ld_ca_s32(&meta->inline_draft_tokens[tid - 1])
                                     : eng_ld_ca_s32(src_draft_tokens + (tid - 1));
            tok = static_cast<int64_t>(dtok);
            dst_draft_tokens[tid - 1] = dtok;
        }
        s_tokens[tid] = tok;
        dst_token_ids[tid] = tok;
        dst_positions[tid] = eng_ld_ca_s64(&meta->positions[tid]);
        dst_positions_i32[tid] = eng_ld_ca_s32(&meta->positions_i32[tid]);
        dst_seq_ids[tid] = 0;
        dst_visible_blocks[tid] = eng_ld_ca_s32(&meta->visible_blocks[tid]);
    }
    if (tid < next_u_cnt && dst_next_sel_uniforms != nullptr) {
        dst_next_sel_uniforms[tid] = meta->next_selector_uniforms[tid];
    }
    if (tid < 3 && dst_next_sel_uniforms_b != nullptr) {
        dst_next_sel_uniforms_b[tid] = meta->next_selector_uniforms_b[tid];
    }
    if (tid == 0) {
        s_prior[0] = eng_ld_ca_s64(&meta->ple_prior[0]);
        s_prior[1] = eng_ld_ca_s64(&meta->ple_prior[1]);
        const int32_t slot = eng_ld_ca_s32(&meta->state_index);
        dst_state_indices[0] = slot;
        dst_cu[0] = 0;
        dst_cu[1] = M;
        dst_seq_lens[0] = eng_ld_ca_s32(&meta->seq_len);
        dst_has_initial_states[0] = eng_ld_ca_u8(&meta->has_initial_state);
        if (dst_kv_slot != nullptr) dst_kv_slot[0] = slot;
        if (dst_tree_draft_kv_slot != nullptr) dst_tree_draft_kv_slot[0] = slot;
        if (dst_tree_winning_slot != nullptr) dst_tree_winning_slot[0] = slot;
        if (dst_kv_valid_start != nullptr) {
            dst_kv_valid_start[0] = eng_ld_ca_s32(&meta->kv_valid_start);
        }
        if (dst_verify_start_pos != nullptr) {
            dst_verify_start_pos[0] = eng_ld_ca_s32(&meta->start_pos);
        }
        if (dst_temp != nullptr) {
            dst_temp[0] = meta->temperature;
        }
        if (dst_top_p != nullptr) {
            dst_top_p[0] = meta->top_p;
        }
    }
    if constexpr (!DoGpuPle) {
        return;
    }
    __syncthreads();

    const int total_rows = M * static_cast<int>(kPleHeads);
    if (tid < total_rows) {
        const int t = tid >> 4;
        const int h = tid & 15;
        const int64_t x = s_tokens[t];
        const int64_t prev1 = (t == 0) ? s_prior[1] : s_tokens[t - 1];
        const int64_t prev0 = (t == 0) ? s_prior[0] : ((t == 1) ? s_prior[1] : s_tokens[t - 2]);
        const uint64_t a = eng_ld_ca_u64(&ple_consts->multipliers[0]);
        const uint64_t b = eng_ld_ca_u64(&ple_consts->multipliers[1]);
        const uint64_t pair = static_cast<uint64_t>(x) * a ^ static_cast<uint64_t>(prev1) * b;
        int64_t key = 0;
        if (h < static_cast<int>(kPleHeads / 2u)) {
            key = static_cast<int64_t>(pair);
        } else {
            const uint64_t c = eng_ld_ca_u64(&ple_consts->multipliers[2]);
            const int64_t older = (prev1 == q4::PleTable::eos) ? q4::PleTable::eos : prev0;
            key = static_cast<int64_t>(pair ^ static_cast<uint64_t>(older) * c);
        }
        const uint64_t d = eng_ld_ca_u64(&ple_consts->d[h]);
        const uint64_t m_lo = eng_ld_ca_u64(&ple_consts->m_lo[h]);
        const uint64_t neg_bias = eng_ld_ca_u64(&ple_consts->neg_bias[h]);
        const int32_t shift = eng_ld_ca_s32(&ple_consts->shift[h]);
        const int64_t off = eng_ld_ca_s64(&ple_consts->offsets[h]);
        s_row_ids[tid] = static_cast<uint64_t>(off + eng_ple_fast_rem_nonneg(key, d, m_lo, neg_bias, shift));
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

// Single-launch B=2..8 DFlash2 verify setup from pinned-H2D DFlash2BatchVerifyMetaSlab +
// device-resident dflash_draft_tokens_dev_ (+ optional GPU PLE hash & 256-bit gather when DoGpuPle).
// Grid: 1, Block: 256. Zero stack/local, CUDA-Graph-safe, no __ldg on mutable buffers.
template <bool DoGpuPle>
__global__ __launch_bounds__(256, 4) void dflash_prepare_batch_verify_kernel(
    const Q4Engine::DFlash2BatchVerifyMetaSlab* __restrict__ meta,
    const int32_t* __restrict__ src_draft_tokens,
    int64_t* __restrict__ dst_token_ids,
    int64_t* __restrict__ dst_positions,
    int32_t* __restrict__ dst_positions_i32,
    int32_t* __restrict__ dst_seq_ids,
    int32_t* __restrict__ dst_state_indices,
    int32_t* __restrict__ dst_cu,
    int32_t* __restrict__ dst_seq_lens,
    int32_t* __restrict__ dst_visible_blocks,
    uint8_t* __restrict__ dst_has_initial_states,
    int32_t* __restrict__ dst_draft_tokens,
    int32_t* __restrict__ dst_kv_slots,
    int32_t* __restrict__ dst_kv_valid_starts,
    int32_t* __restrict__ dst_verify_start_pos,
    float* __restrict__ dst_temps,
    float* __restrict__ dst_top_ps,
    float* __restrict__ dst_samp_temps,
    int32_t* __restrict__ dst_samp_top_ks,
    float* __restrict__ dst_samp_top_ps,
    double* __restrict__ dst_samp_u_accept,
    double* __restrict__ dst_samp_u_sample,
    double* __restrict__ dst_next_sel_uniforms,
    const Q4Engine::GpuPleHashConstants* __restrict__ ple_consts,
    const uint8_t* __restrict__ ple_table_gpu,
    uint8_t* __restrict__ ple_device_raw) {
    __shared__ int64_t s_tokens[kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxBlockSize];
    __shared__ int64_t s_prior[kEngineDFlash2MaxVerifyBatch][2];
    __shared__ uint64_t s_row_ids[kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxBlockSize * kPleHeads];

    const int tid = static_cast<int>(threadIdx.x);
    const int B = eng_ld_ca_s32(&meta->batch_size);
    const int blk = eng_ld_ca_s32(&meta->block_size);
    const int K = eng_ld_ca_s32(&meta->draft_len);
    const int M = B * blk;
    const int src_stride = eng_ld_ca_s32(&meta->src_draft_stride);
    const int is_stoch = eng_ld_ca_s32(&meta->is_stochastic);

    if (tid < M && B > 0) {
        const int t = tid / B;
        const int b = tid - t * B;
        const uint8_t active = eng_ld_ca_u8(&meta->is_active[b]);
        int64_t tok = 0;
        if (active != 0u) {
            if (t == 0) {
                tok = eng_ld_ca_s64(&meta->anchor_tok[b]);
            } else {
                const int32_t src_lane = eng_ld_ca_s32(&meta->src_draft_lane[b]);
                const int32_t dtok =
                    (src_lane >= 0 && src_draft_tokens != nullptr && src_stride > 0)
                        ? eng_ld_ca_s32(src_draft_tokens +
                                        static_cast<size_t>(src_lane) * static_cast<size_t>(src_stride) +
                                        static_cast<size_t>(t - 1))
                        : eng_ld_ca_s32(&meta->inline_draft_tokens[b * K + (t - 1)]);
                tok = static_cast<int64_t>(dtok);
                dst_draft_tokens[b * K + (t - 1)] = dtok;
            }
            const int64_t pos = static_cast<int64_t>(eng_ld_ca_s32(&meta->start_pos[b]) + t);
            dst_positions[tid] = pos;
            dst_positions_i32[tid] = static_cast<int32_t>(pos);
            dst_visible_blocks[tid] = static_cast<int32_t>((pos + 1ll) >> 2);
        } else {
            if (t > 0) {
                dst_draft_tokens[b * K + (t - 1)] = 0;
            }
            dst_positions[tid] = static_cast<int64_t>(t);
            dst_positions_i32[tid] = t;
            dst_visible_blocks[tid] = 0;
        }
        s_tokens[tid] = tok;
        dst_token_ids[tid] = tok;
        dst_seq_ids[tid] = b;
    }

    if (tid < B) {
        s_prior[tid][0] = eng_ld_ca_s64(&meta->ple_prior[tid][0]);
        s_prior[tid][1] = eng_ld_ca_s64(&meta->ple_prior[tid][1]);
        dst_state_indices[tid] = eng_ld_ca_s32(&meta->state_index[tid]);
        dst_cu[tid] = tid;
        dst_seq_lens[tid] = eng_ld_ca_s32(&meta->seq_len[tid]);
        dst_has_initial_states[tid] = eng_ld_ca_u8(&meta->has_initial_state[tid]);
        if (dst_kv_slots != nullptr) {
            dst_kv_slots[tid] = eng_ld_ca_s32(&meta->kv_slot[tid]);
        }
        if (dst_kv_valid_starts != nullptr) {
            dst_kv_valid_starts[tid] = eng_ld_ca_s32(&meta->kv_valid_start[tid]);
        }
        if (dst_verify_start_pos != nullptr) {
            dst_verify_start_pos[tid] = eng_ld_ca_s32(&meta->start_pos[tid]);
        }
        const float temp = meta->temperature[tid];
        const float top_p = meta->top_p[tid];
        if (dst_temps != nullptr) dst_temps[tid] = temp;
        if (dst_top_ps != nullptr) dst_top_ps[tid] = top_p;
        if (is_stoch != 0) {
            if (dst_samp_temps != nullptr) dst_samp_temps[tid] = temp;
            if (dst_samp_top_ks != nullptr) dst_samp_top_ks[tid] = eng_ld_ca_s32(&meta->top_k[tid]);
            if (dst_samp_top_ps != nullptr) dst_samp_top_ps[tid] = top_p;
        }
    }
    if (tid == 0) {
        dst_cu[B] = B;
    }
    if (is_stoch != 0) {
        const int bk = B * K;
        if (tid < bk) {
            if (dst_samp_u_accept != nullptr) {
                dst_samp_u_accept[tid] = meta->u_accept[tid];
            }
            if (dst_next_sel_uniforms != nullptr) {
                dst_next_sel_uniforms[tid] = meta->next_selector_uniforms[tid];
            }
        }
        if (tid < M && dst_samp_u_sample != nullptr) {
            dst_samp_u_sample[tid] = meta->u_sample[tid];
        }
    }

    if constexpr (!DoGpuPle) {
        return;
    }
    __syncthreads();

    if (B <= 0) return;
    const uint64_t a = eng_ld_ca_u64(&ple_consts->multipliers[0]);
    const uint64_t bm = eng_ld_ca_u64(&ple_consts->multipliers[1]);
    const uint64_t cm = eng_ld_ca_u64(&ple_consts->multipliers[2]);
    const int total_rows = M * static_cast<int>(kPleHeads);
    for (int row_idx = tid; row_idx < total_rows; row_idx += 256) {
        const int tok_row = row_idx >> 4;
        const int h = row_idx & 15;
        const int t = tok_row / B;
        const int b = tok_row - t * B;
        const int64_t x = s_tokens[tok_row];
        const int64_t prev1 = (t == 0) ? s_prior[b][1] : s_tokens[(t - 1) * B + b];
        const int64_t prev0 =
            (t == 0) ? s_prior[b][0] : ((t == 1) ? s_prior[b][1] : s_tokens[(t - 2) * B + b]);
        const uint64_t pair = static_cast<uint64_t>(x) * a ^ static_cast<uint64_t>(prev1) * bm;
        int64_t key = 0;
        if (h < static_cast<int>(kPleHeads / 2u)) {
            key = static_cast<int64_t>(pair);
        } else {
            const int64_t older = (prev1 == q4::PleTable::eos) ? q4::PleTable::eos : prev0;
            key = static_cast<int64_t>(pair ^ static_cast<uint64_t>(older) * cm);
        }
        const uint64_t d = eng_ld_ca_u64(&ple_consts->d[h]);
        const uint64_t m_lo = eng_ld_ca_u64(&ple_consts->m_lo[h]);
        const uint64_t neg_bias = eng_ld_ca_u64(&ple_consts->neg_bias[h]);
        const int32_t shift = eng_ld_ca_s32(&ple_consts->shift[h]);
        const int64_t off = eng_ld_ca_s64(&ple_consts->offsets[h]);
        s_row_ids[row_idx] =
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

// Lossless greedy DFlash2 verification for B in [1..4], draft_len K in [1..7].
// target_tokens: step-major [K + 1, target_stride], draft_tokens: seq-major [B, K].
// Writes DFlash2VerifyDeviceOutput[B] plus per-lane device scalars for CUDA Graph chaining
// (commit_count, accepted, next_anchor, next_prefix_len) for BOTH B=1 and B=2..4.
__global__ void dflash_verify_greedy_kernel(
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ target_tokens,
    int batch_size,
    int draft_len,
    int target_stride,
    const int32_t* __restrict__ start_pos_dev,
    DFlash2VerifyDeviceOutput* __restrict__ out_results,
    int32_t* __restrict__ out_commit_count_dev,
    int32_t* __restrict__ out_accepted_dev,
    int32_t* __restrict__ out_next_anchor_dev,
    int32_t* __restrict__ out_next_prefix_len_dev) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size || threadIdx.x != 0) return;

    const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * static_cast<size_t>(draft_len);
    int acc = 0;
    while (acc < draft_len) {
        const int32_t t_tok = eng_ld_ca_s32(target_tokens +
                                            static_cast<size_t>(acc) * static_cast<size_t>(target_stride) +
                                            static_cast<size_t>(b));
        const int32_t d_tok = eng_ld_ca_s32(d_row + acc);
        if (t_tok != d_tok) break;
        ++acc;
    }
    const int32_t emitted = eng_ld_ca_s32(target_tokens +
                                          static_cast<size_t>(acc) * static_cast<size_t>(target_stride) +
                                          static_cast<size_t>(b));
    DFlash2VerifyDeviceOutput res{};
    res.drafted = draft_len;
    res.accepted = acc;
    res.rejected = draft_len - acc;
    res.needs_rollback = (acc < draft_len) ? 1 : 0;
    res.emitted_token = emitted;
    for (int i = 0; i < static_cast<int>(kEngineDFlash2MaxBlockSize); ++i) {
        if (i < acc) {
            res.committed_tokens[i] = eng_ld_ca_s32(d_row + i);
        } else if (i == acc) {
            res.committed_tokens[i] = emitted;
        } else {
            res.committed_tokens[i] = 0;
        }
    }
    out_results[b] = res;
    if (out_commit_count_dev != nullptr) out_commit_count_dev[b] = acc + 1;
    if (out_accepted_dev != nullptr) out_accepted_dev[b] = acc;
    if (out_next_anchor_dev != nullptr) out_next_anchor_dev[b] = emitted;
    if (out_next_prefix_len_dev != nullptr && start_pos_dev != nullptr) {
        out_next_prefix_len_dev[b] = eng_ld_ca_s32(start_pos_dev + b) + acc + 1;
    }
}

// One warp, one thread per live request. Padded graph lanes must never
// shorten a real request. The first matching stop becomes the bonus so that
// neither the committed prefix nor the pending token goes beyond it.
__global__ void dflash_verify_sync_greedy_kernel(
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ target_tokens,
    const Q4Engine::DFlash2BatchVerifyMetaSlab* __restrict__ meta,
    int batch_size, int draft_len,
    DFlash2VerifyDeviceOutput* __restrict__ out_results,
    int32_t* __restrict__ out_commit_count_dev,
    int32_t* __restrict__ out_accepted_dev,
    int32_t* __restrict__ out_next_anchor_dev,
    int32_t* __restrict__ out_next_prefix_len_dev) {
    const int b = static_cast<int>(threadIdx.x);
    if (b >= batch_size) return;
    const bool active = eng_ld_ca_u8(&meta->is_active[b]) != 0u;
    const bool ragged = draft_len < 0;
    const int K = ragged ? eng_ld_ca_s32(&meta->lane_block_size[b]) - 1 : draft_len;
    const int stride = ragged ? 1 : batch_size;
    const int row = ragged ? eng_ld_ca_s32(&meta->cu_seqlens_q[b]) : b;
    const int32_t* d = draft_tokens + b * (ragged ? static_cast<int>(kEngineDFlash2MaxDraftLen) : K);
    const int32_t* t = target_tokens + row;
    int acc = 0;
    if (active) {
        const auto& limits = meta->greedy_limits;
        const int cap = min(K, eng_ld_ca_s32(&limits.max_accepted[b]));
        const int nstop = eng_ld_ca_s32(&limits.stop_count[b]);
        while (acc < cap) {
            const int token = eng_ld_ca_s32(t + acc * stride);
            if (token != eng_ld_ca_s32(d + acc)) break;
            bool stop = false;
            for (int i = 0; i < nstop; ++i) {
                stop |= token == eng_ld_ca_s32(&limits.stop_ids[b][i]);
            }
            if (stop) break;
            ++acc;
        }
    }
    const unsigned mask = (1u << batch_size) - 1u;
    const int common = __reduce_min_sync(
        mask, active ? acc : static_cast<int>(kEngineDFlash2MaxBlockSize));
    if (!active) {
        // 填充的占位空槽共享同一个占位状态；负接受数会同时跳过该槽位的快照回滚和 GDN 重算。
        out_results[b] = DFlash2VerifyDeviceOutput{};
        out_results[b].accepted = -1;
        out_commit_count_dev[b] = 0;
        out_accepted_dev[b] = -1;
        out_next_anchor_dev[b] = 0;
        out_next_prefix_len_dev[b] = 0;
        return;
    }
    acc = common;
    const int emitted = eng_ld_ca_s32(t + acc * stride);
    auto& res = out_results[b];
    res.drafted = K;
    res.accepted = acc;
    res.rejected = K - acc;
    res.needs_rollback = acc < K;
    res.emitted_token = emitted;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kEngineDFlash2MaxBlockSize); ++i) {
        res.committed_tokens[i] = i < acc ? eng_ld_ca_s32(d + i) : (i == acc ? emitted : 0);
    }
    out_commit_count_dev[b] = acc + 1;
    out_accepted_dev[b] = acc;
    out_next_anchor_dev[b] = emitted;
    out_next_prefix_len_dev[b] = eng_ld_ca_s32(&meta->start_pos[b]) + acc + 1;
}

// Single-launch per-lane ragged DFlash2 verify setup from pinned-H2D DFlash2BatchVerifyMetaSlab +
// device-resident dflash_draft_tokens_dev_ (+ optional GPU PLE hash & 256-bit gather).
// Flat seq-major layout: lane b owns rows [cu_seqlens_q[b], cu_seqlens_q[b+1]) with len_b in [1..8].
// Draft tokens are unpacked with fixed stride kEngineDFlash2MaxDraftLen (7) per lane.
// Grid: 1, Block: 256. Zero stack/local, CUDA-Graph-safe, no __ldg on mutable buffers.
template <bool DoGpuPle>
__global__ __launch_bounds__(256, 4) void dflash_prepare_ragged_verify_kernel(
    const Q4Engine::DFlash2BatchVerifyMetaSlab* __restrict__ meta,
    const int32_t* __restrict__ src_draft_tokens,
    int64_t* __restrict__ dst_token_ids,
    int64_t* __restrict__ dst_positions,
    int32_t* __restrict__ dst_positions_i32,
    int32_t* __restrict__ dst_seq_ids,
    int32_t* __restrict__ dst_state_indices,
    int32_t* __restrict__ dst_cu,
    int32_t* __restrict__ dst_seq_lens,
    int32_t* __restrict__ dst_visible_blocks,
    uint8_t* __restrict__ dst_has_initial_states,
    int32_t* __restrict__ dst_draft_tokens,
    int32_t* __restrict__ dst_kv_slots,
    int32_t* __restrict__ dst_kv_valid_starts,
    int32_t* __restrict__ dst_verify_start_pos,
    float* __restrict__ dst_temps,
    float* __restrict__ dst_top_ps,
    float* __restrict__ dst_samp_temps,
    int32_t* __restrict__ dst_samp_top_ks,
    float* __restrict__ dst_samp_top_ps,
    double* __restrict__ dst_samp_u_accept,
    double* __restrict__ dst_samp_u_sample,
    double* __restrict__ dst_next_sel_uniforms,
    const Q4Engine::GpuPleHashConstants* __restrict__ ple_consts,
    const uint8_t* __restrict__ ple_table_gpu,
    uint8_t* __restrict__ ple_device_raw) {
    __shared__ int64_t s_tokens[kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxBlockSize];
    __shared__ int64_t s_prior[kEngineDFlash2MaxVerifyBatch][2];
    __shared__ int32_t s_cu[kEngineDFlash2MaxVerifyBatch + 1u];
    __shared__ uint64_t s_row_ids[kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxBlockSize * kPleHeads];

    const int tid = static_cast<int>(threadIdx.x);
    const int B = eng_ld_ca_s32(&meta->batch_size);
    const int M = eng_ld_ca_s32(&meta->total_tokens);
    const int src_stride = eng_ld_ca_s32(&meta->src_draft_stride);
    const int is_stoch = eng_ld_ca_s32(&meta->is_stochastic);

    if (tid <= B && B > 0) {
        const int32_t cv = eng_ld_ca_s32(&meta->cu_seqlens_q[tid]);
        s_cu[tid] = cv;
        dst_cu[tid] = cv;
    }
    if (tid < B) {
        s_prior[tid][0] = eng_ld_ca_s64(&meta->ple_prior[tid][0]);
        s_prior[tid][1] = eng_ld_ca_s64(&meta->ple_prior[tid][1]);
        dst_state_indices[tid] = eng_ld_ca_s32(&meta->state_index[tid]);
        dst_seq_lens[tid] = eng_ld_ca_s32(&meta->seq_len[tid]);
        dst_has_initial_states[tid] = eng_ld_ca_u8(&meta->has_initial_state[tid]);
        if (dst_kv_slots != nullptr) {
            dst_kv_slots[tid] = eng_ld_ca_s32(&meta->kv_slot[tid]);
        }
        if (dst_kv_valid_starts != nullptr) {
            dst_kv_valid_starts[tid] = eng_ld_ca_s32(&meta->kv_valid_start[tid]);
        }
        if (dst_verify_start_pos != nullptr) {
            dst_verify_start_pos[tid] = eng_ld_ca_s32(&meta->start_pos[tid]);
        }
        const float temp = meta->temperature[tid];
        const float top_p = meta->top_p[tid];
        if (dst_temps != nullptr) dst_temps[tid] = temp;
        if (dst_top_ps != nullptr) dst_top_ps[tid] = top_p;
        if (is_stoch != 0) {
            if (dst_samp_temps != nullptr) dst_samp_temps[tid] = temp;
            if (dst_samp_top_ks != nullptr) dst_samp_top_ks[tid] = eng_ld_ca_s32(&meta->top_k[tid]);
            if (dst_samp_top_ps != nullptr) dst_samp_top_ps[tid] = top_p;
        }
    }
    if (is_stoch != 0) {
        const int bk = B * static_cast<int>(kEngineDFlash2MaxDraftLen);
        const int bm = B * static_cast<int>(kEngineDFlash2MaxBlockSize);
        if (tid < bk && dst_samp_u_accept != nullptr) {
            dst_samp_u_accept[tid] = meta->u_accept[tid];
        }
        if (tid < bm && dst_samp_u_sample != nullptr) {
            dst_samp_u_sample[tid] = meta->u_sample[tid];
        }
        const int next_k = eng_ld_ca_s32(&meta->draft_len);
        const int b_nk = B * next_k;
        if (next_k > 0 && tid < b_nk && dst_next_sel_uniforms != nullptr) {
            dst_next_sel_uniforms[tid] = meta->next_selector_uniforms[tid];
        }
    }
    __syncthreads();

    if (tid < M && B > 0) {
        int b = 0;
        for (int i = 0; i < B; ++i) {
            if (tid >= s_cu[i] && tid < s_cu[i + 1]) {
                b = i;
                break;
            }
        }
        const int t = tid - s_cu[b];
        const uint8_t active = eng_ld_ca_u8(&meta->is_active[b]);
        int64_t tok = 0;
        if (active != 0u) {
            if (t == 0) {
                tok = eng_ld_ca_s64(&meta->anchor_tok[b]);
            } else {
                const int32_t src_lane = eng_ld_ca_s32(&meta->src_draft_lane[b]);
                const int d_off = b * static_cast<int>(kEngineDFlash2MaxDraftLen) + (t - 1);
                const int32_t dtok =
                    (src_lane >= 0 && src_draft_tokens != nullptr && src_stride > 0)
                        ? eng_ld_ca_s32(src_draft_tokens +
                                        static_cast<size_t>(src_lane) * static_cast<size_t>(src_stride) +
                                        static_cast<size_t>(t - 1))
                        : eng_ld_ca_s32(&meta->inline_draft_tokens[d_off]);
                tok = static_cast<int64_t>(dtok);
                dst_draft_tokens[d_off] = dtok;
            }
            const int64_t pos = static_cast<int64_t>(eng_ld_ca_s32(&meta->start_pos[b]) + t);
            dst_positions[tid] = pos;
            dst_positions_i32[tid] = static_cast<int32_t>(pos);
            dst_visible_blocks[tid] = static_cast<int32_t>((pos + 1ll) >> 2);
        } else {
            if (t > 0) {
                dst_draft_tokens[b * static_cast<int>(kEngineDFlash2MaxDraftLen) + (t - 1)] = 0;
            }
            dst_positions[tid] = static_cast<int64_t>(t);
            dst_positions_i32[tid] = t;
            dst_visible_blocks[tid] = 0;
        }
        s_tokens[tid] = tok;
        dst_token_ids[tid] = tok;
        dst_seq_ids[tid] = b;
    }

    if constexpr (!DoGpuPle) {
        return;
    }
    __syncthreads();

    if (B <= 0 || M <= 0) return;
    const uint64_t a = eng_ld_ca_u64(&ple_consts->multipliers[0]);
    const uint64_t bm_mul = eng_ld_ca_u64(&ple_consts->multipliers[1]);
    const uint64_t cm_mul = eng_ld_ca_u64(&ple_consts->multipliers[2]);
    const int total_rows = M * static_cast<int>(kPleHeads);
    for (int row_idx = tid; row_idx < total_rows; row_idx += 256) {
        const int tok_row = row_idx >> 4;
        const int h = row_idx & 15;
        int b = 0;
        for (int i = 0; i < B; ++i) {
            if (tok_row >= s_cu[i] && tok_row < s_cu[i + 1]) {
                b = i;
                break;
            }
        }
        const int t = tok_row - s_cu[b];
        const int64_t x = s_tokens[tok_row];
        const int64_t prev1 = (t == 0) ? s_prior[b][1] : s_tokens[tok_row - 1];
        const int64_t prev0 =
            (t == 0) ? s_prior[b][0] : ((t == 1) ? s_prior[b][1] : s_tokens[tok_row - 2]);
        const uint64_t pair = static_cast<uint64_t>(x) * a ^ static_cast<uint64_t>(prev1) * bm_mul;
        int64_t key = 0;
        if (h < static_cast<int>(kPleHeads / 2u)) {
            key = static_cast<int64_t>(pair);
        } else {
            const int64_t older = (prev1 == q4::PleTable::eos) ? q4::PleTable::eos : prev0;
            key = static_cast<int64_t>(pair ^ static_cast<uint64_t>(older) * cm_mul);
        }
        const uint64_t d = eng_ld_ca_u64(&ple_consts->d[h]);
        const uint64_t m_lo = eng_ld_ca_u64(&ple_consts->m_lo[h]);
        const uint64_t neg_bias = eng_ld_ca_u64(&ple_consts->neg_bias[h]);
        const int32_t shift = eng_ld_ca_s32(&ple_consts->shift[h]);
        const int64_t off = eng_ld_ca_s64(&ple_consts->offsets[h]);
        s_row_ids[row_idx] =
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

// 无损贪心逐通道不规则 DFlash2 校验（平坦按序列排布 target_tokens[M]，
// 固定步长 draft_tokens[B, 7]，cu_seqlens_q[B+1]）。无缝支持 K_b == 0（单步普通逐词生成）。
__global__ void dflash_verify_greedy_ragged_kernel(
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ target_tokens,
    const int32_t* __restrict__ cu_seqlens_q,
    int batch_size,
    const int32_t* __restrict__ start_pos_dev,
    DFlash2VerifyDeviceOutput* __restrict__ out_results,
    int32_t* __restrict__ out_commit_count_dev,
    int32_t* __restrict__ out_accepted_dev,
    int32_t* __restrict__ out_next_anchor_dev,
    int32_t* __restrict__ out_next_prefix_len_dev) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size || threadIdx.x != 0) return;

    const int row_start = eng_ld_ca_s32(cu_seqlens_q + b);
    const int len_b = eng_ld_ca_s32(cu_seqlens_q + b + 1) - row_start;
    if (len_b <= 0 || len_b > static_cast<int>(kEngineDFlash2MaxBlockSize)) {
        DFlash2VerifyDeviceOutput zero_res{};
        out_results[b] = zero_res;
        if (out_commit_count_dev != nullptr) out_commit_count_dev[b] = 0;
        if (out_accepted_dev != nullptr) out_accepted_dev[b] = 0;
        if (out_next_anchor_dev != nullptr) out_next_anchor_dev[b] = 0;
        if (out_next_prefix_len_dev != nullptr && start_pos_dev != nullptr) {
            out_next_prefix_len_dev[b] = eng_ld_ca_s32(start_pos_dev + b);
        }
        return;
    }
    const int K_b = len_b - 1;
    const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * kEngineDFlash2MaxDraftLen;
    int acc = 0;
    while (acc < K_b) {
        const int32_t t_tok = eng_ld_ca_s32(target_tokens + static_cast<size_t>(row_start + acc));
        const int32_t d_tok = eng_ld_ca_s32(d_row + acc);
        if (t_tok != d_tok) break;
        ++acc;
    }
    const int32_t emitted = eng_ld_ca_s32(target_tokens + static_cast<size_t>(row_start + acc));
    DFlash2VerifyDeviceOutput res{};
    res.drafted = K_b;
    res.accepted = acc;
    res.rejected = K_b - acc;
    res.needs_rollback = (K_b > 0 && acc < K_b) ? 1 : 0;
    res.emitted_token = emitted;
    for (int i = 0; i < static_cast<int>(kEngineDFlash2MaxBlockSize); ++i) {
        if (i < acc) {
            res.committed_tokens[i] = eng_ld_ca_s32(d_row + i);
        } else if (i == acc) {
            res.committed_tokens[i] = emitted;
        } else {
            res.committed_tokens[i] = 0;
        }
    }
    out_results[b] = res;
    if (out_commit_count_dev != nullptr) out_commit_count_dev[b] = acc + 1;
    if (out_accepted_dev != nullptr) out_accepted_dev[b] = acc;
    if (out_next_anchor_dev != nullptr) out_next_anchor_dev[b] = emitted;
    if (out_next_prefix_len_dev != nullptr && start_pos_dev != nullptr) {
        out_next_prefix_len_dev[b] = eng_ld_ca_s32(start_pos_dev + b) + acc + 1;
    }
}

// 基于融合目标 BF16 输出词表头 Top-K（平坦按序列排布 [M, k_max]）的精确无损随机
// 逐通道不规则 DFlash2 块校验（arXiv:2403.10444 算法 2）。
// 无缝支持 K_b == 0（单步普通逐词生成采样 / 贪心）。
// Grid: (batch_size), Block: 256 (8 warps = kEngineDFlash2MaxBlockSize).
__global__ __launch_bounds__(256, 4) void dflash_verify_stochastic_ragged_from_topk_kernel(
    const float* __restrict__ topk_vals,       // flat seq-major [M, k_max]
    const int32_t* __restrict__ topk_ids,      // flat seq-major [M, k_max]
    const int32_t* __restrict__ draft_tokens,  // [B, 7] fixed stride kEngineDFlash2MaxDraftLen
    const int32_t* __restrict__ cand_ids,      // optional [B, 7, 16]
    const float* __restrict__ draft_probs,     // optional [B, 7, 16]
    const int32_t* __restrict__ cu_seqlens_q,  // [B + 1]
    const float* __restrict__ temperatures,    // [B]
    const int32_t* __restrict__ top_ks,        // [B]
    const float* __restrict__ top_ps,          // [B]
    const double* __restrict__ u_accept,       // [B, 7] fixed stride kEngineDFlash2MaxDraftLen
    const double* __restrict__ u_sample,       // [B, 8] fixed stride kEngineDFlash2MaxBlockSize
    int batch_size,
    int k_max,
    const int32_t* __restrict__ start_pos_dev,
    DFlash2VerifyDeviceOutput* __restrict__ out_results,
    int32_t* __restrict__ out_commit_count_dev,
    int32_t* __restrict__ out_accepted_dev,
    int32_t* __restrict__ out_next_anchor_dev,
    int32_t* __restrict__ out_next_prefix_len_dev) {
    __shared__ int32_t s_active_k[kEngineDFlash2MaxBlockSize];
    __shared__ double s_r[kEngineDFlash2MaxBlockSize];
    __shared__ double s_p[kEngineDFlash2MaxBlockSize][64];
    __shared__ int32_t s_id[kEngineDFlash2MaxBlockSize][64];

    const int b = static_cast<int>(blockIdx.x);
    const int step = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (b >= batch_size) return;

    const int row_start = eng_ld_ca_s32(cu_seqlens_q + b);
    const int len_b = eng_ld_ca_s32(cu_seqlens_q + b + 1) - row_start;
    if (len_b <= 0 || len_b > static_cast<int>(kEngineDFlash2MaxBlockSize)) {
        if (step == 0 && lane == 0) {
            DFlash2VerifyDeviceOutput zero_res{};
            out_results[b] = zero_res;
            if (out_commit_count_dev != nullptr) out_commit_count_dev[b] = 0;
            if (out_accepted_dev != nullptr) out_accepted_dev[b] = 0;
            if (out_next_anchor_dev != nullptr) out_next_anchor_dev[b] = 0;
            if (out_next_prefix_len_dev != nullptr && start_pos_dev != nullptr) {
                out_next_prefix_len_dev[b] = eng_ld_ca_s32(start_pos_dev + b);
            }
        }
        return;
    }
    const int K_b = len_b - 1;
    const float temp = temperatures[b];
    const int req_k = top_ks[b];
    const float top_p = top_ps[b];
    const int eff_k = (temp <= 0.0f)
                          ? 1
                          : ((req_k > 0 && req_k < k_max) ? req_k : k_max);

    if (step < len_b) {
        const size_t row_off = static_cast<size_t>(row_start + step) * static_cast<size_t>(k_max);
        dflash_target_topk_row(topk_vals + row_off, topk_ids + row_off, eff_k, temp, top_p,
                              s_p[step], s_id[step], s_active_k[step]);
    }
    __syncthreads();

    if (step == 0 && lane == 0) {
        const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * kEngineDFlash2MaxDraftLen;
        auto clamp_u01 = [](double u) -> double {
            if (isnan(u) || u < 0.0) return 0.0;
            if (u >= 1.0) return 0.9999999999999999;
            return u;
        };
        auto lookup_p = [&](int row, int32_t tok_id) -> double {
            const int ak = s_active_k[row];
            for (int i = 0; i < ak; ++i) {
                if (s_id[row][i] == tok_id) return static_cast<double>(s_p[row][i]);
            }
            return 0.0;
        };
        auto lookup_q = [&](int row, int32_t tok_id) -> double {
            if (cand_ids == nullptr || draft_probs == nullptr) {
                return (tok_id == eng_ld_ca_s32(d_row + row)) ? 1.0 : 0.0;
            }
            const size_t d_idx =
                static_cast<size_t>(b) * kEngineDFlash2MaxDraftLen + static_cast<size_t>(row);
            const int32_t* c_row = cand_ids + d_idx * kEngineDFlash2SelectorTopK;
            const float* q_row = draft_probs + d_idx * kEngineDFlash2SelectorTopK;
            for (int c = 0; c < static_cast<int>(kEngineDFlash2SelectorTopK); ++c) {
                if (eng_ld_ca_s32(c_row + c) == tok_id) {
                    const float qv = q_row[c];
                    return (isfinite(qv) && qv > 0.0f && qv <= 1.0f) ? static_cast<double>(qv) : 0.0;
                }
            }
            return 0.0;
        };
        auto residual_mass_sparse = [&](int row, double scale) -> double {
            double R = 0.0;
            const int ak = s_active_k[row];
            for (int i = 0; i < ak; ++i) {
                const double diff = scale * static_cast<double>(s_p[row][i]) - lookup_q(row, s_id[row][i]);
                if (diff > 0.0) R += diff;
            }
            return R;
        };

        s_r[0] = 1.0;
        for (int s = 1; s <= K_b; ++s) {
            const int32_t dtok = eng_ld_ca_s32(d_row + (s - 1));
            const double ps = lookup_p(s - 1, dtok);
            const double qs = lookup_q(s - 1, dtok);
            s_r[s] = (qs > 0.0) ? fmin(s_r[s - 1] * (ps / qs), 1.0) : 0.0;
        }

        int k = 0;
        double residual_scale = 1.0;
        double cached_R = -1.0;
        for (int s = K_b; s >= 1; --s) {
            const double rs = s_r[s];
            const double coin = clamp_u01(
                u_accept[static_cast<size_t>(b) * kEngineDFlash2MaxDraftLen + static_cast<size_t>(s - 1)]);
            if (rs <= 0.0 || coin >= rs) continue;
            if (s == K_b) {
                k = K_b;
                residual_scale = rs;
                break;
            }
            if (rs >= 1.0) {
                k = s;
                residual_scale = 1.0;
                cached_R = -1.0;
                break;
            }
            const double R = residual_mass_sparse(s, rs);
            const double accept_prob = (R > 0.0) ? (R / (R + 1.0 - rs)) : 0.0;
            if (coin < accept_prob) {
                k = s;
                residual_scale = rs;
                cached_R = R;
                break;
            }
        }

        const double u_fin = clamp_u01(
            u_sample[static_cast<size_t>(b) * kEngineDFlash2MaxBlockSize + static_cast<size_t>(k)]);
        const int ak = s_active_k[k];
        int32_t emitted = s_id[k][0];
        auto sample_pure_p = [&]() -> int32_t {
            int32_t last_nz = s_id[k][0];
            double cdf = 0.0;
            for (int i = 0; i < ak; ++i) {
                const double pi = static_cast<double>(s_p[k][i]);
                if (pi > 0.0) {
                    last_nz = s_id[k][i];
                    cdf += pi;
                    if (cdf > u_fin) return last_nz;
                }
            }
            return last_nz;
        };

        if (k == K_b || temp <= 0.0f || eff_k <= 1) {
            emitted = sample_pure_p();
        } else {
            const double Z = (cached_R >= 0.0) ? cached_R : residual_mass_sparse(k, residual_scale);
            if (Z > 0.0) {
                const double thresh = u_fin * Z;
                int32_t last_nz = s_id[k][0];
                double cdf = 0.0;
                bool picked = false;
                for (int i = 0; i < ak; ++i) {
                    const double wi =
                        fmax(residual_scale * static_cast<double>(s_p[k][i]) - lookup_q(k, s_id[k][i]), 0.0);
                    if (wi > 0.0) {
                        last_nz = s_id[k][i];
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
                emitted = sample_pure_p();
            }
        }

        DFlash2VerifyDeviceOutput* dst = &out_results[b];
        dst->drafted = K_b;
        dst->accepted = k;
        dst->rejected = K_b - k;
        dst->needs_rollback = (K_b > 0 && k < K_b) ? 1 : 0;
        dst->emitted_token = emitted;
        #pragma unroll
        for (int i = 0; i < static_cast<int>(kEngineDFlash2MaxBlockSize); ++i) {
            if (i < k) {
                dst->committed_tokens[i] = eng_ld_ca_s32(d_row + i);
            } else if (i == k) {
                dst->committed_tokens[i] = emitted;
            } else {
                dst->committed_tokens[i] = 0;
            }
        }
        if (out_commit_count_dev != nullptr) out_commit_count_dev[b] = k + 1;
        if (out_accepted_dev != nullptr) out_accepted_dev[b] = k;
        if (out_next_anchor_dev != nullptr) out_next_anchor_dev[b] = emitted;
        if (out_next_prefix_len_dev != nullptr && start_pos_dev != nullptr) {
            out_next_prefix_len_dev[b] = eng_ld_ca_s32(start_pos_dev + b) + k + 1;
        }
    }
}

// ============================================================================
// B=1 2-Branch DFlash2 Tree (2 x blk<=4 = M<=8) CUDA-Graph-safe kernels
// ============================================================================

// Scatters B=1 2-branch sparse draft distributions (cand_ids, q_A, q_B) [K, 16]
// into per-slot persistent tables indexed by *slot_dev. CUDA-Graph safe, 0 stack/local.
__global__ void dflash_scatter_tree_slot_draft_dist_kernel(
    const int32_t* __restrict__ src_cand_ids,
    const float* __restrict__ src_draft_probs_a,
    const float* __restrict__ src_draft_probs_b,
    const int32_t* __restrict__ slot_dev,
    int32_t* __restrict__ slot_cand_ids,
    float* __restrict__ slot_draft_probs_a,
    float* __restrict__ slot_draft_probs_b,
    int draft_len,
    int max_slots,
    int draft_len_b = -1) {
    const int idx = static_cast<int>(threadIdx.x);
    const int count_a = draft_len * static_cast<int>(kEngineDFlash2SelectorTopK);
    const int eff_b = (draft_len_b >= 0) ? draft_len_b : draft_len;
    const int count_b = eff_b * static_cast<int>(kEngineDFlash2SelectorTopK);
    if (idx >= count_a && idx >= count_b) return;
    const int32_t slot = eng_ld_ca_s32(slot_dev);
    if (slot < 0 || slot >= max_slots) return;
    const size_t slot_stride = kEngineDFlash2MaxDraftLen * kEngineDFlash2SelectorTopK;
    const size_t dst_off = static_cast<size_t>(slot) * slot_stride + static_cast<size_t>(idx);
    if (idx < count_a) {
        slot_cand_ids[dst_off] = eng_ld_ca_s32(src_cand_ids + idx);
        slot_draft_probs_a[dst_off] = src_draft_probs_a[idx];
    }
    if (idx < count_b) {
        slot_draft_probs_b[dst_off] = src_draft_probs_b[idx];
    }
}

// Gathers B=1 2-branch sparse draft distributions (cand_ids, q_A, q_B) [K, 16]
// from per-slot persistent tables indexed by *slot_dev. Out-of-range slots zero-fill.
__global__ void dflash_gather_tree_slot_draft_dist_kernel(
    const int32_t* __restrict__ slot_cand_ids,
    const float* __restrict__ slot_draft_probs_a,
    const float* __restrict__ slot_draft_probs_b,
    const int32_t* __restrict__ slot_dev,
    int32_t* __restrict__ dst_cand_ids,
    float* __restrict__ dst_draft_probs_a,
    float* __restrict__ dst_draft_probs_b,
    int draft_len,
    int max_slots) {
    const int idx = static_cast<int>(threadIdx.x);
    const int count = draft_len * static_cast<int>(kEngineDFlash2SelectorTopK);
    if (idx >= count) return;
    const int32_t slot = eng_ld_ca_s32(slot_dev);
    if (slot >= 0 && slot < max_slots) {
        const size_t slot_stride = kEngineDFlash2MaxDraftLen * kEngineDFlash2SelectorTopK;
        const size_t src_off = static_cast<size_t>(slot) * slot_stride + static_cast<size_t>(idx);
        dst_cand_ids[idx] = eng_ld_ca_s32(slot_cand_ids + src_off);
        dst_draft_probs_a[idx] = slot_draft_probs_a[src_off];
        dst_draft_probs_b[idx] = slot_draft_probs_b[src_off];
    } else {
        dst_cand_ids[idx] = 0;
        dst_draft_probs_a[idx] = 0.0f;
        dst_draft_probs_b[idx] = 0.0f;
    }
}

// 单次启动的单并发双分支树校验准备核函数：从锁页主机到设备连续缓冲区与设备端草稿读取参数
// （支持可选的零拷贝异地 GDN SSM 别名以及 GPU PLE 按步优先 [blk, 2] 读取）。
// Grid: 1, Block: 256。无栈帧、无本地内存，兼容 CUDA 固化执行图。
template <bool DoGpuPle>
__global__ __launch_bounds__(256, 4) void dflash_prepare_tree_b1_verify_kernel(
    const Q4Engine::DFlash2TreeB1VerifyMetaSlab* __restrict__ meta,
    const int32_t* __restrict__ src_drafts_a,
    const int32_t* __restrict__ src_drafts_b,
    int64_t* __restrict__ dst_token_ids,
    int64_t* __restrict__ dst_positions,
    int32_t* __restrict__ dst_positions_i32,
    int32_t* __restrict__ dst_seq_ids,
    int32_t* __restrict__ dst_state_indices,
    int32_t* __restrict__ dst_cu,
    int32_t* __restrict__ dst_seq_lens,
    int32_t* __restrict__ dst_visible_blocks,
    uint8_t* __restrict__ dst_has_initial_states,
    int32_t* __restrict__ dst_drafts_a,
    int32_t* __restrict__ dst_drafts_b,
    DeviceStateCopyOp* __restrict__ dst_state_copy_op,
    int32_t* __restrict__ dst_draft_kv_slot,
    int32_t* __restrict__ dst_kv_valid_start,
    int32_t* __restrict__ dst_verify_start_pos,
    float* __restrict__ dst_temp,
    float* __restrict__ dst_top_p,
    double* __restrict__ dst_next_sel_u_a,
    double* __restrict__ dst_next_sel_u_b,
    int32_t* __restrict__ gdn_ssm_slot_map,
    int32_t* __restrict__ out_saved_phys_scratch,
    int32_t slot_map_size,
    const Q4Engine::GpuPleHashConstants* __restrict__ ple_consts,
    const uint8_t* __restrict__ ple_table_gpu,
    uint8_t* __restrict__ ple_device_raw) {
    __shared__ int64_t s_tokens[8]; // step-major [blk <= 4, 2]
    __shared__ int64_t s_prior[2];
    __shared__ uint64_t s_row_ids[8 * kPleHeads];

    const int tid = static_cast<int>(threadIdx.x);
    const int blk = eng_ld_ca_s32(&meta->block_size);
    const int K = eng_ld_ca_s32(&meta->draft_len);
    const int M = blk * 2;
    const uint8_t use_inline = eng_ld_ca_u8(&meta->use_inline_drafts);

    if (tid < M) {
        const int t = tid >> 1;
        const int br = tid & 1;
        int64_t tok = 0;
        if (t == 0) {
            tok = eng_ld_ca_s64(&meta->anchor_tok);
        } else {
            const int d = t - 1;
            const int32_t dtok = (br == 0)
                ? (use_inline ? eng_ld_ca_s32(&meta->inline_drafts_a[d]) : eng_ld_ca_s32(src_drafts_a + d))
                : (use_inline ? eng_ld_ca_s32(&meta->inline_drafts_b[d]) : eng_ld_ca_s32(src_drafts_b + d));
            tok = static_cast<int64_t>(dtok);
            if (br == 0) dst_drafts_a[d] = dtok;
            else dst_drafts_b[d] = dtok;
        }
        s_tokens[tid] = tok;
        dst_token_ids[tid] = tok;
        dst_positions[tid] = eng_ld_ca_s64(&meta->positions[t]);
        dst_positions_i32[tid] = eng_ld_ca_s32(&meta->positions_i32[t]);
        dst_seq_ids[tid] = br;
        dst_visible_blocks[tid] = eng_ld_ca_s32(&meta->visible_blocks[t]);
    }
    const int ua_cnt_raw = eng_ld_ca_s32(&meta->next_sel_u_a_count);
    const int ua_cnt = (ua_cnt_raw > 0) ? ua_cnt_raw : K;
    if (tid < ua_cnt && dst_next_sel_u_a != nullptr) {
        dst_next_sel_u_a[tid] = meta->next_selector_uniforms_a[tid];
    }
    if (tid < K && dst_next_sel_u_b != nullptr) {
        dst_next_sel_u_b[tid] = meta->next_selector_uniforms_b[tid];
    }
    if (tid == 0) {
        s_prior[0] = eng_ld_ca_s64(&meta->ple_prior[0]);
        s_prior[1] = eng_ld_ca_s64(&meta->ple_prior[1]);
        const int32_t s_main = eng_ld_ca_s32(&meta->slot_main);
        const int32_t s_scratch = eng_ld_ca_s32(&meta->slot_scratch);
        const int32_t seq_len = eng_ld_ca_s32(&meta->seq_len);
        const int32_t start_pos = eng_ld_ca_s32(&meta->start_pos);
        const int32_t kv_vs = eng_ld_ca_s32(&meta->kv_valid_start);
        const uint8_t hi = eng_ld_ca_u8(&meta->has_initial_state);

        dst_state_indices[0] = s_main;
        dst_state_indices[1] = s_scratch;
        dst_cu[0] = 0;
        dst_cu[1] = 1;
        dst_cu[2] = 2;
        dst_seq_lens[0] = seq_len;
        dst_seq_lens[1] = seq_len;
        dst_has_initial_states[0] = hi;
        dst_has_initial_states[1] = hi;

        if (dst_state_copy_op != nullptr) {
            dst_state_copy_op->src_slot = s_main;
            dst_state_copy_op->dst_slot = s_scratch;
        }
        if (dst_draft_kv_slot != nullptr) dst_draft_kv_slot[0] = s_main;
        if (dst_kv_valid_start != nullptr) dst_kv_valid_start[0] = kv_vs;
        if (dst_verify_start_pos != nullptr) {
            dst_verify_start_pos[0] = start_pos;
            dst_verify_start_pos[1] = start_pos;
        }
        if (dst_temp != nullptr) dst_temp[0] = meta->temperature;
        if (dst_top_p != nullptr) dst_top_p[0] = meta->top_p;

        // Zero-copy OOP GDN SSM alias: both branches read the exact same physical root SSM slot
        // read-only during out-of-place verify! Restored preserving bijection immediately after verify.
        if (gdn_ssm_slot_map != nullptr && out_saved_phys_scratch != nullptr &&
            s_main >= 0 && s_scratch >= 0 &&
            s_main < slot_map_size && s_scratch < slot_map_size &&
            s_main != s_scratch) {
            const int32_t phys_main = eng_ld_ca_s32(gdn_ssm_slot_map + s_main);
            const int32_t phys_scratch = eng_ld_ca_s32(gdn_ssm_slot_map + s_scratch);
            out_saved_phys_scratch[0] = phys_scratch;
            gdn_ssm_slot_map[s_scratch] = phys_main;
        }
    }
    if constexpr (!DoGpuPle) {
        return;
    }
    __syncthreads();

    const int total_rows = M * static_cast<int>(kPleHeads);
    if (tid < total_rows) {
        const int tok_idx = tid >> 4; // 0..M-1 (step-major t*2 + br)
        const int h = tid & 15;
        const int t = tok_idx >> 1;
        const int br = tok_idx & 1;
        const int64_t x = s_tokens[tok_idx];
        const int64_t prev1 = (t == 0) ? s_prior[1] : s_tokens[(t - 1) * 2 + br];
        const int64_t prev0 =
            (t == 0) ? s_prior[0] : ((t == 1) ? s_prior[1] : s_tokens[(t - 2) * 2 + br]);
        const uint64_t a = eng_ld_ca_u64(&ple_consts->multipliers[0]);
        const uint64_t b = eng_ld_ca_u64(&ple_consts->multipliers[1]);
        const uint64_t pair = static_cast<uint64_t>(x) * a ^ static_cast<uint64_t>(prev1) * b;
        int64_t key = 0;
        if (h < static_cast<int>(kPleHeads / 2u)) {
            key = static_cast<int64_t>(pair);
        } else {
            const uint64_t c = eng_ld_ca_u64(&ple_consts->multipliers[2]);
            const int64_t older = (prev1 == q4::PleTable::eos) ? q4::PleTable::eos : prev0;
            key = static_cast<int64_t>(pair ^ static_cast<uint64_t>(older) * c);
        }
        const uint64_t d = eng_ld_ca_u64(&ple_consts->d[h]);
        const uint64_t m_lo = eng_ld_ca_u64(&ple_consts->m_lo[h]);
        const uint64_t neg_bias = eng_ld_ca_u64(&ple_consts->neg_bias[h]);
        const int32_t shift = eng_ld_ca_s32(&ple_consts->shift[h]);
        const int64_t off = eng_ld_ca_s64(&ple_consts->offsets[h]);
        s_row_ids[tid] = static_cast<uint64_t>(off + eng_ple_fast_rem_nonneg(key, d, m_lo, neg_bias, shift));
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

// Helper: publishes winning-branch tree verify metadata for zero-sync rollback,
// precomputed KV scatter, next draft, and restores OOP GDN SSM slot-map bijection.
__device__ __forceinline__ void dflash_tree_publish_verify_outputs(
    int32_t win,
    int32_t draft_len,
    int32_t acc,
    int32_t emitted,
    const int32_t* win_drafts,
    const int32_t* state_indices,
    const int32_t* start_pos_dev,
    DFlash2TreeVerifyDeviceOutput* out_tree_result,
    DFlash2VerifyDeviceOutput* out_verify_results_b2,
    int32_t* out_commit_count_dev,
    int32_t* out_accepted_dev,
    int32_t* out_kv_slots_dev,
    int32_t* out_next_anchor_dev,
    int32_t* out_next_prefix_len_dev,
    int32_t* out_winning_slot_dev,
    int32_t* gdn_ssm_slot_map,
    const int32_t* saved_phys_scratch_dev,
    int32_t slot_map_size) {
    const int32_t s_main = eng_ld_ca_s32(state_indices + 0);
    const int32_t s_scratch = eng_ld_ca_s32(state_indices + 1);
    const int32_t lose = 1 - win;

    DFlash2TreeVerifyDeviceOutput tres{};
    tres.winning_branch = win;
    tres.drafted = draft_len;
    tres.accepted = acc;
    tres.rejected = draft_len - acc;
    tres.needs_rollback = (acc < draft_len) ? 1 : 0;
    tres.emitted_token = emitted;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kEngineDFlash2MaxBlockSize); ++i) {
        if (i < acc) {
            tres.committed_tokens[i] = eng_ld_ca_s32(win_drafts + i);
        } else if (i == acc) {
            tres.committed_tokens[i] = emitted;
        } else {
            tres.committed_tokens[i] = 0;
        }
    }
    out_tree_result[0] = tres;

    // Populate B=2 DFlash2VerifyDeviceOutput: winning lane rolls back normally; losing lane
    // carries accepted = -1 so GDN/conv/PLE/QSA rollback kernels skip it completely.
    DFlash2VerifyDeviceOutput w_res{};
    w_res.drafted = draft_len;
    w_res.accepted = acc;
    w_res.rejected = draft_len - acc;
    w_res.needs_rollback = (acc < draft_len) ? 1 : 0;
    w_res.emitted_token = emitted;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kEngineDFlash2MaxBlockSize); ++i) {
        w_res.committed_tokens[i] = tres.committed_tokens[i];
    }
    DFlash2VerifyDeviceOutput l_res{};
    l_res.drafted = draft_len;
    l_res.accepted = -1;
    l_res.rejected = 0;
    l_res.needs_rollback = 0;
    l_res.emitted_token = 0;

    out_verify_results_b2[win] = w_res;
    out_verify_results_b2[lose] = l_res;

    out_commit_count_dev[win] = acc + 1;
    out_commit_count_dev[lose] = 0;
    out_accepted_dev[win] = acc;
    out_accepted_dev[lose] = -1;
    // Scatter winning branch's accepted Draft KV rows into s_main (pipelined next draft reads
    // s_main; if win == 1, host queues 10 MiB D2D copy s_main -> s_scratch right after!).
    out_kv_slots_dev[win] = s_main;
    out_kv_slots_dev[lose] = -1;
    out_next_anchor_dev[0] = emitted;
    if (start_pos_dev != nullptr) {
        out_next_prefix_len_dev[0] = eng_ld_ca_s32(start_pos_dev + 0) + acc + 1;
    }
    if (out_winning_slot_dev != nullptr) {
        out_winning_slot_dev[0] = (win == 0) ? s_main : s_scratch;
    }

    // Restore OOP GDN SSM slot-map bijection before rollback:
    // - win == 0: map[s_scratch] = saved_phys_scratch (map[s_main] stays phys_main).
    // - win == 1: map[s_main] = saved_phys_scratch, map[s_scratch] = phys_main (so s_scratch
    //             owns the untouched root SSM state for swap/recompute rollback!).
    if (gdn_ssm_slot_map != nullptr && saved_phys_scratch_dev != nullptr &&
        s_main >= 0 && s_scratch >= 0 &&
        s_main < slot_map_size && s_scratch < slot_map_size &&
        s_main != s_scratch) {
        const int32_t saved_scratch = eng_ld_ca_s32(saved_phys_scratch_dev);
        const int32_t phys_main = eng_ld_ca_s32(gdn_ssm_slot_map + s_main);
        if (win == 0) {
            gdn_ssm_slot_map[s_scratch] = saved_scratch;
        } else {
            gdn_ssm_slot_map[s_main] = saved_scratch;
            gdn_ssm_slot_map[s_scratch] = phys_main;
        }
    }
}

// Lossless greedy B=1 2-Branch DFlash2 Tree verifier (target_tokens: step-major [blk, 2]).
__global__ void dflash_verify_tree_2branch_greedy_kernel(
    const int32_t* __restrict__ drafts_a,
    const int32_t* __restrict__ drafts_b,
    const int32_t* __restrict__ target_tokens, // step-major [K + 1, 2]
    int draft_len,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ start_pos_dev,
    DFlash2TreeVerifyDeviceOutput* __restrict__ out_tree_result,
    DFlash2VerifyDeviceOutput* __restrict__ out_verify_results_b2,
    int32_t* __restrict__ out_commit_count_dev,
    int32_t* __restrict__ out_accepted_dev,
    int32_t* __restrict__ out_kv_slots_dev,
    int32_t* __restrict__ out_next_anchor_dev,
    int32_t* __restrict__ out_next_prefix_len_dev,
    int32_t* __restrict__ out_winning_slot_dev,
    int32_t* __restrict__ gdn_ssm_slot_map,
    const int32_t* __restrict__ saved_phys_scratch_dev,
    int32_t slot_map_size) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    const auto [win, acc, emitted] = match_dflash_greedy_tree(
        drafts_a, drafts_b, draft_len, target_tokens, target_tokens + 1, 2);

    dflash_tree_publish_verify_outputs(
        win, draft_len, acc, emitted,
        (win == 0) ? drafts_a : drafts_b,
        state_indices, start_pos_dev,
        out_tree_result, out_verify_results_b2,
        out_commit_count_dev, out_accepted_dev, out_kv_slots_dev,
        out_next_anchor_dev, out_next_prefix_len_dev, out_winning_slot_dev,
        gdn_ssm_slot_map, saved_phys_scratch_dev, slot_map_size);
}

// Exact lossless stochastic B=1 2-Branch DFlash2 Tree verifier from BF16 LM-head Top-K (k_max<=64):
//   - Step 0: SpecInfer 2-branch rejection sampling on root p_0 against sparse 16-cand (q_A[0], q_B[0])
//   - Steps 1..K-1 along winning branch: Block Verification (arXiv:2403.10444 Alg. 2)
// Matches dflash2_verify_tree_2branch_stochastic_cpu bit-for-bit.
// Grid: 1, Block: (draft_len + 1) * 2 * 32 (up to 256 threads = 8 warps). STACK:0 LOCAL:0.
__global__ __launch_bounds__(256, 4) void dflash_verify_tree_2branch_stochastic_from_topk_kernel(
    const float* __restrict__ topk_vals,      // step-major [blk, 2, k_max]
    const int32_t* __restrict__ topk_ids,     // step-major [blk, 2, k_max]
    const int32_t* __restrict__ drafts_a,     // [K]
    const int32_t* __restrict__ drafts_b,     // [K]
    const int32_t* __restrict__ cand_ids,     // optional [K, 16] (null => one-hot)
    const float* __restrict__ draft_probs_a,  // optional [K, 16]
    const float* __restrict__ draft_probs_b,  // optional [K, 16]
    const float* __restrict__ temperatures,   // [1]
    const int32_t* __restrict__ top_ks,       // [1]
    const float* __restrict__ top_ps,         // [1]
    const double* __restrict__ u_accept_a,    // [K]
    const double* __restrict__ u_accept_b,    // [K]
    const double* __restrict__ u_sample,      // [K + 1]
    int draft_len,
    int k_max,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ start_pos_dev,
    DFlash2TreeVerifyDeviceOutput* __restrict__ out_tree_result,
    DFlash2VerifyDeviceOutput* __restrict__ out_verify_results_b2,
    int32_t* __restrict__ out_commit_count_dev,
    int32_t* __restrict__ out_accepted_dev,
    int32_t* __restrict__ out_kv_slots_dev,
    int32_t* __restrict__ out_next_anchor_dev,
    int32_t* __restrict__ out_next_prefix_len_dev,
    int32_t* __restrict__ out_winning_slot_dev,
    int32_t* __restrict__ gdn_ssm_slot_map,
    const int32_t* __restrict__ saved_phys_scratch_dev,
    int32_t slot_map_size) {
    __shared__ int32_t s_active_k[2][4];
    __shared__ double s_p[2][4][64];
    __shared__ int32_t s_id[2][4][64];
    __shared__ double s_p1_res[64];
    __shared__ double s_r_suf[4];

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int step = warp_id >> 1;
    const int br = warp_id & 1;
    if (blockIdx.x != 0 || step > draft_len) return;

    const float temp = temperatures[0];
    const int req_k = top_ks[0];
    const float top_p = top_ps[0];
    const int eff_k = (temp <= 0.0f)
                          ? 1
                          : ((req_k > 0 && req_k < k_max) ? req_k : k_max);

    const size_t row_off = (static_cast<size_t>(step) * 2u + static_cast<size_t>(br)) *
                           static_cast<size_t>(k_max);
    dflash_target_topk_row(topk_vals + row_off, topk_ids + row_off, eff_k, temp, top_p,
                          s_p[br][step], s_id[br][step], s_active_k[br][step]);
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        const bool has_q = (cand_ids != nullptr && draft_probs_a != nullptr && draft_probs_b != nullptr);
        auto clamp_u01 = [](double u) -> double {
            if (isnan(u) || u < 0.0) return 0.0;
            if (u >= 1.0) return 0.9999999999999999;
            return u;
        };
        auto lookup_p = [&](int b_idx, int row, int32_t tok_id) -> double {
            const int ak = s_active_k[b_idx][row];
            #pragma unroll 1
            for (int i = 0; i < ak; ++i) {
                if (s_id[b_idx][row][i] == tok_id) return static_cast<double>(s_p[b_idx][row][i]);
            }
            return 0.0;
        };
        auto lookup_q = [&](int b_idx, int row, int32_t tok_id) -> double {
            if (!has_q) {
                const int32_t dt = eng_ld_ca_s32(((b_idx == 0) ? drafts_a : drafts_b) + row);
                return (tok_id == dt) ? 1.0 : 0.0;
            }
            const int32_t* c_row = cand_ids + static_cast<size_t>(row) * kEngineDFlash2SelectorTopK;
            const float* q_row = ((b_idx == 0) ? draft_probs_a : draft_probs_b) +
                                 static_cast<size_t>(row) * kEngineDFlash2SelectorTopK;
            #pragma unroll 1
            for (int c = 0; c < static_cast<int>(kEngineDFlash2SelectorTopK); ++c) {
                if (eng_ld_ca_s32(c_row + c) == tok_id) {
                    const float qv = q_row[c];
                    return (isfinite(qv) && qv > 0.0f && qv <= 1.0f) ? static_cast<double>(qv) : 0.0;
                }
            }
            return 0.0;
        };
        auto residual_mass = [&](int b_idx, int row, double scale) -> double {
            double R = 0.0;
            const int ak = s_active_k[b_idx][row];
            #pragma unroll 1
            for (int i = 0; i < ak; ++i) {
                const double diff = scale * static_cast<double>(s_p[b_idx][row][i]) -
                                    lookup_q(b_idx, row, s_id[b_idx][row][i]);
                if (diff > 0.0) R += diff;
            }
            return R;
        };
        auto sample_pure_p = [&](int b_idx, int row, double u) -> int32_t {
            const int ak = s_active_k[b_idx][row];
            int32_t last_nz = s_id[b_idx][row][0];
            double cdf = 0.0;
            #pragma unroll 1
            for (int i = 0; i < ak; ++i) {
                const double pi = static_cast<double>(s_p[b_idx][row][i]);
                if (pi > 0.0) {
                    last_nz = s_id[b_idx][row][i];
                    cdf += pi;
                    if (cdf > u) return last_nz;
                }
            }
            return last_nz;
        };

        int32_t win = 0;
        int32_t acc = 0;
        int32_t emitted = s_id[0][0][0];
        bool step0_accepted = false;

        // Step 0: SpecInfer 2-branch test over shared root p_0 = s_p[0][0].
        const int ak0 = s_active_k[0][0];
        const int32_t a0 = eng_ld_ca_s32(drafts_a + 0);
        const int32_t b0 = eng_ld_ca_s32(drafts_b + 0);
        const double p_a0 = lookup_p(0, 0, a0);
        const double q_a0 = lookup_q(0, 0, a0);
        const double z1 = residual_mass(0, 0, 1.0);
        const double alpha_a = (p_a0 > 0.0) ? ((q_a0 <= 0.0) ? 1.0 : fmin(1.0, p_a0 / q_a0)) : 0.0;
        const double ua0 = clamp_u01(u_accept_a[0]);

        if (p_a0 > 0.0 && (ua0 < alpha_a || z1 <= 1.0e-12)) {
            win = 0;
            step0_accepted = true;
        } else {
            double p1_b0 = 0.0;
            if (z1 > 1.0e-12) {
                const double inv_z1 = 1.0 / z1;
                #pragma unroll 1
                for (int i = 0; i < ak0; ++i) {
                    const double w = fmax(static_cast<double>(s_p[0][0][i]) -
                                          lookup_q(0, 0, s_id[0][0][i]), 0.0) * inv_z1;
                    s_p1_res[i] = w;
                    if (s_id[0][0][i] == b0) p1_b0 = w;
                }
            } else {
                #pragma unroll 1
                for (int i = 0; i < ak0; ++i) {
                    s_p1_res[i] = static_cast<double>(s_p[0][0][i]);
                    if (s_id[0][0][i] == b0) p1_b0 = s_p1_res[i];
                }
            }
            const double q_b0 = lookup_q(1, 0, b0);
            double z2 = 0.0;
            #pragma unroll 1
            for (int i = 0; i < ak0; ++i) {
                const double diff = s_p1_res[i] - lookup_q(1, 0, s_id[0][0][i]);
                if (diff > 0.0) z2 += diff;
            }
            const double alpha_b =
                (p1_b0 > 0.0) ? ((q_b0 <= 0.0) ? 1.0 : fmin(1.0, p1_b0 / q_b0)) : 0.0;
            const double ub0 = clamp_u01(u_accept_b[0]);

            if (p1_b0 > 0.0 && (ub0 < alpha_b || z2 <= 1.0e-12)) {
                win = 1;
                step0_accepted = true;
            } else {
                const double u0 = clamp_u01(u_sample[0]);
                if (z2 > 1.0e-12) {
                    const double thresh = u0 * z2;
                    int32_t last_nz = s_id[0][0][0];
                    double cdf = 0.0;
                    bool picked = false;
                    #pragma unroll 1
                    for (int i = 0; i < ak0; ++i) {
                        const double wi = fmax(s_p1_res[i] - lookup_q(1, 0, s_id[0][0][i]), 0.0);
                        if (wi > 0.0) {
                            last_nz = s_id[0][0][i];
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
                    int32_t last_nz = s_id[0][0][0];
                    double cdf = 0.0;
                    bool picked = false;
                    #pragma unroll 1
                    for (int i = 0; i < ak0; ++i) {
                        if (s_p1_res[i] > 0.0) {
                            last_nz = s_id[0][0][i];
                            cdf += s_p1_res[i];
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
        const int32_t* win_d = (win == 0) ? drafts_a : drafts_b;
        const double* win_ua = (win == 0) ? u_accept_a : u_accept_b;
        if (step0_accepted) {
            const int suf_k = draft_len - 1;
            s_r_suf[0] = 1.0;
            #pragma unroll 1
            for (int s = 1; s <= suf_k; ++s) {
                const int32_t dtok = eng_ld_ca_s32(win_d + s);
                const double ps = lookup_p(win, s, dtok);
                const double qs = lookup_q(win, s, dtok);
                s_r_suf[s] = (qs > 0.0) ? fmin(s_r_suf[s - 1] * (ps / qs), 1.0) : 0.0;
            }
            int k_suf = 0;
            double residual_scale = 1.0;
            double cached_R = -1.0;
            #pragma unroll 1
            for (int s = suf_k; s >= 1; --s) {
                const double rs = s_r_suf[s];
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
                const double R = residual_mass(win, 1 + s, rs);
                const double accept_prob = (R > 0.0) ? (R / (R + 1.0 - rs)) : 0.0;
                if (coin < accept_prob) {
                    k_suf = s;
                    residual_scale = rs;
                    cached_R = R;
                    break;
                }
            }
            acc = 1 + k_suf;
            const double u_fin = clamp_u01(u_sample[acc]);
            if (acc == draft_len || temp <= 0.0f || eff_k <= 1) {
                emitted = sample_pure_p(win, acc, u_fin);
            } else {
                const double Z = (cached_R >= 0.0) ? cached_R : residual_mass(win, acc, residual_scale);
                if (Z > 0.0) {
                    const double thresh = u_fin * Z;
                    const int ak = s_active_k[win][acc];
                    int32_t last_nz = s_id[win][acc][0];
                    double cdf = 0.0;
                    bool picked = false;
                    #pragma unroll 1
                    for (int i = 0; i < ak; ++i) {
                        const double wi = fmax(
                            residual_scale * static_cast<double>(s_p[win][acc][i]) -
                            lookup_q(win, acc, s_id[win][acc][i]), 0.0);
                        if (wi > 0.0) {
                            last_nz = s_id[win][acc][i];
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
                    emitted = sample_pure_p(win, acc, u_fin);
                }
            }
        }

        dflash_tree_publish_verify_outputs(
            win, draft_len, acc, emitted, win_d,
            state_indices, start_pos_dev,
            out_tree_result, out_verify_results_b2,
            out_commit_count_dev, out_accepted_dev, out_kv_slots_dev,
            out_next_anchor_dev, out_next_prefix_len_dev, out_winning_slot_dev,
            gdn_ssm_slot_map, saved_phys_scratch_dev, slot_map_size);
    }
}

} // namespace

// ============================================================================
// DFlash2 runtime lifecycle, context commit, B=1 CUDA Graph verify+draft,
// and B>1 batched verify implementation
// ============================================================================

bool Q4Engine::dflash_runtime_ready() const noexcept {
#ifdef Q4_ENGINE_HAS_DFLASH2
    return dflash_enabled() && (dflash_model_ != nullptr);
#else
    return false;
#endif
}

bool Q4Engine::dflash_tree_b1_supported() const noexcept {
#ifdef Q4_ENGINE_HAS_DFLASH2
    return dflash_runtime_ready() &&
           dflash_max_batch_size() >= 2u &&
           dflash_block_size() >= 4u &&
           dflash_tree_verify_result_dev_ != nullptr;
#else
    return false;
#endif
}

void Q4Engine::dflash_copy_kv_slot(int src_slot, int dst_slot) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!dflash_runtime_ready() || src_slot == dst_slot) return;
    dflash_model_->copy_kv_slot(src_slot, dst_slot, primary_stream_);
#else
    (void)src_slot;
    (void)dst_slot;
#endif
}

#ifdef Q4_ENGINE_HAS_DFLASH2
void Q4Engine::stage_dflash_page_row(size_t lane, std::span<const PageId> pages,
                                     bool dirty, DFlashPageRow owner) {
    constexpr size_t stride = SessionGeometry::kMaxPagesPerSequence;
    auto& state = dflash_page_rows_[lane];
    const auto action = detail::dflash_page_action(state, owner, pages.size(), dirty);
    if (action == detail::DFlashPageAction::Reuse) return;
    int32_t* dst = dflash_io_block_table_ + lane * stride;
    if (action == detail::DFlashPageAction::Clear) {
        // The KV writer consults the block table even with zero visible blocks.
        Q4_CHECK(cudaMemsetAsync(dst, 0xFF, stride * sizeof(int32_t), primary_stream_));
        state = DFlashPageRow::Empty;
        return;
    }
    const size_t count = std::min(pages.size(), stride);
    int32_t* host = owner == DFlashPageRow::Single ? dflash_b1_bt_host_
                                                  : dflash_batch_bt_host_ + lane * stride;
    std::copy_n(pages.data(), count, host);
    Q4_CHECK(cudaMemcpyAsync(dst, host, count * sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    state = owner;
}
#endif

bool Q4Engine::dflash_can_use_batch_graph(size_t batch_size,
                                          int block_size,
                                          bool is_stochastic,
                                          int max_top_k) const noexcept {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!dflash_runtime_ready() || batch_size < 2u || batch_size > kEngineDFlash2MaxVerifyBatch) {
        return false;
    }
    // Preserve the original graph pool capacity requirement for both modes.
    if (std::bit_ceil(batch_size) > dflash_max_batch_size()) return false;
    const size_t ar_bucket = is_stochastic ? batch_size
        : select_decode_graph_bucket(batch_size, cfg_.cuda_graph_buckets);
    const auto plan = dflash_batch_graph_plan(batch_size, block_size, is_stochastic,
                                             cfg_.enable_cuda_graphs, ar_bucket);
    if (plan.slot < 0) return false;
    if (is_stochastic && (max_top_k < 1 || max_top_k > 64 ||
                          static_cast<int>(plan.width) * block_size > kLmHeadMaxBatchM)) {
        return false;
    }
    return true;
#else
    (void)batch_size;
    (void)block_size;
    (void)is_stochastic;
    (void)max_top_k;
    return false;
#endif
}

void Q4Engine::allocate_dflash_pools() {
    if (!cfg_.dflash_enabled()) return;
#ifndef Q4_ENGINE_HAS_DFLASH2
    throw std::runtime_error(
        "Q4Engine: dflash_model_dir specified, but engine was built without Q4_ENGINE_HAS_DFLASH2");
#else
    const size_t df_max_b = dflash_max_batch_size();
    const size_t df_max_m = df_max_b * kEngineDFlash2MaxBlockSize;
    const size_t df_max_drafts = df_max_b * kEngineDFlash2MaxDraftLen;

    if (dflash_model_) {
        dflash_model_->allocate_runtime(cfg_.max_resident_states, df_max_b, primary_stream_);
    } else {
        dflash_model_ = std::make_unique<DFlash2Model>(
            cfg_.dflash_model_dir, cfg_.max_resident_states, df_max_b, primary_stream_);
        // Quantize the draft head once. Verification always uses the main BF16 head.
        dflash_model_->init_draft_lm_head_w8a16(weights_.lm_head(), primary_stream_);
    }

    Q4_CHECK(cudaMalloc(&dflash_prefill_aux_buf_,
                        kEngineDFlash2SlidingWindow * kEngineDFlash2TargetAuxDim * sizeof(q4::BF16)));
    // Sized to 64 rows (matching the fused HC epilogue cap) so mixed batches with
    // M <= 64 and B_d <= 16 can fuse aux capture directly without out-of-bounds writes.
    Q4_CHECK(cudaMalloc(&dflash_decode_fallback_aux_buf_,
                        64u * kEngineDFlash2TargetAuxDim * sizeof(q4::BF16)));
    preallocate_fallback_kv_staging(this);
    Q4_CHECK(cudaMalloc(&dflash_verify_aux_buf_,
                        df_max_m * kEngineDFlash2TargetAuxDim * sizeof(q4::BF16)));
    Q4_CHECK(cudaMalloc(&dflash_lane_aux_tmp_,
                        kEngineDFlash2MaxBlockSize * kEngineDFlash2TargetAuxDim * sizeof(q4::BF16)));
    Q4_CHECK(cudaMalloc(&dflash_gdn_conv_qkv_all_,
                        kGdnLayers * df_max_m * kGdnQkvRows * sizeof(q4::BF16)));
    Q4_CHECK(cudaMalloc(&dflash_gdn_ba_all_,
                        kGdnLayers * df_max_m * kGdnBaRows * sizeof(q4::BF16)));
    Q4_CHECK(cudaMalloc(&gdn_a_log_ptrs_dev_, kGdnLayers * sizeof(const q4::BF16*)));
    Q4_CHECK(cudaMalloc(&gdn_dt_bias_ptrs_dev_, kGdnLayers * sizeof(const q4::BF16*)));
    {
        std::array<const q4::BF16*, kGdnLayers> h_a_log{};
        std::array<const q4::BF16*, kGdnLayers> h_dt_bias{};
        for (size_t i = 0; i < kLayers; ++i) {
            const LayerWeights& lw = weights_.layer(i);
            if (!lw.is_qsa) {
                const size_t gslot = gdn_layer_to_slot(i);
                h_a_log[gslot] = lw.gdn.a_log;
                h_dt_bias[gslot] = lw.gdn.dt_bias;
            }
        }
        Q4_CHECK(cudaMemcpyAsync(gdn_a_log_ptrs_dev_, h_a_log.data(),
                                 kGdnLayers * sizeof(const q4::BF16*),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(gdn_dt_bias_ptrs_dev_, h_dt_bias.data(),
                                 kGdnLayers * sizeof(const q4::BF16*),
                                 cudaMemcpyHostToDevice, primary_stream_));
    }
    Q4_CHECK(cudaMalloc(&dflash_verify_out_tokens_, df_max_m * sizeof(int32_t)));

    // Only the confidence pointers own these allocations. The result views
    // remain stable for the lifetime of the captured graphs.
    const size_t snapshot_bytes = dflash_verify_snapshot_bytes(df_max_b);
    Q4_CHECK(cudaMalloc(&dflash_expected_accept_dev_, snapshot_bytes));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_prev_expected_accept_host_),
                           snapshot_bytes, cudaHostAllocDefault));
    dflash_verify_result_dev_ = reinterpret_cast<DFlash2VerifyDeviceOutput*>(
        dflash_expected_accept_dev_ + kEngineDFlash2MaxVerifyBatch);
    dflash_verify_result_host_ = reinterpret_cast<DFlash2VerifyDeviceOutput*>(
        dflash_prev_expected_accept_host_ + kEngineDFlash2MaxVerifyBatch);
    init_pinned_graph_metadata(dflash_prev_expected_accept_host_, kEngineDFlash2MaxVerifyBatch);
    init_pinned_graph_metadata(dflash_verify_result_host_, df_max_b);
    Q4_CHECK(cudaMemsetAsync(dflash_expected_accept_dev_, 0, snapshot_bytes, primary_stream_));

    Q4_CHECK(cudaMalloc(&dflash_draft_tokens_dev_, df_max_drafts * sizeof(int32_t)));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_draft_tokens_host_),
                           df_max_drafts * sizeof(int32_t), cudaHostAllocDefault));
    std::memset(dflash_draft_tokens_host_, 0, df_max_drafts * sizeof(int32_t));
    Q4_CHECK(cudaMemsetAsync(dflash_draft_tokens_dev_, 0,
                             df_max_drafts * sizeof(int32_t), primary_stream_));

    Q4_CHECK(cudaMalloc(&dflash_cand_ids_dev_,
                        df_max_drafts * kEngineDFlash2SelectorTopK * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_draft_probs_dev_,
                        df_max_drafts * kEngineDFlash2SelectorTopK * sizeof(float)));
    Q4_CHECK(cudaMemsetAsync(dflash_cand_ids_dev_, 0,
                             df_max_drafts * kEngineDFlash2SelectorTopK * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_draft_probs_dev_, 0,
                             df_max_drafts * kEngineDFlash2SelectorTopK * sizeof(float), primary_stream_));

    const size_t slot_dist_elems =
        std::max<size_t>(1u, cfg_.max_resident_states) * kEngineDFlash2MaxDraftLen * kEngineDFlash2SelectorTopK;
    Q4_CHECK(cudaMalloc(&dflash_slot_cand_ids_dev_, slot_dist_elems * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_slot_draft_probs_dev_, slot_dist_elems * sizeof(float)));
    Q4_CHECK(cudaMemsetAsync(dflash_slot_cand_ids_dev_, 0,
                             slot_dist_elems * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_slot_draft_probs_dev_, 0,
                             slot_dist_elems * sizeof(float), primary_stream_));

    Q4_CHECK(cudaMalloc(&dflash_commit_count_dev_, df_max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_accepted_dev_, df_max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_next_anchor_dev_, df_max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_next_prefix_len_dev_, df_max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_kv_slots_dev_, df_max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_kv_valid_starts_dev_, df_max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_verify_start_pos_dev_, df_max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_fallback_slots_dev_, 16u * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_fallback_pos_dev_, 16u * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_temps_dev_, df_max_b * sizeof(float)));
    Q4_CHECK(cudaMalloc(&dflash_top_ps_dev_, df_max_b * sizeof(float)));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_expected_accept_host_),
                           df_max_b * sizeof(float), cudaHostAllocDefault));
    std::memset(dflash_expected_accept_host_, 0, df_max_b * sizeof(float));
    Q4_CHECK(cudaMalloc(&dflash_sel_uniforms_dev_, df_max_drafts * sizeof(double)));

    Q4_CHECK(cudaMemsetAsync(dflash_commit_count_dev_, 0, df_max_b * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_accepted_dev_, 0, df_max_b * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_next_anchor_dev_, 0, df_max_b * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_next_prefix_len_dev_, 0, df_max_b * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_kv_slots_dev_, 0, df_max_b * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_kv_valid_starts_dev_, 0, df_max_b * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_verify_start_pos_dev_, 0, df_max_b * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_fallback_slots_dev_, 0, 16u * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_fallback_pos_dev_, 0, 16u * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_temps_dev_, 0, df_max_b * sizeof(float), primary_stream_));
    std::vector<float> ones_p(df_max_b, 1.0f);
    Q4_CHECK(cudaMemcpyAsync(dflash_top_ps_dev_, ones_p.data(), df_max_b * sizeof(float),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_sel_uniforms_dev_, 0, df_max_drafts * sizeof(double), primary_stream_));

    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_b1_meta_host_),
                           sizeof(DFlash2B1VerifyMetaSlab), cudaHostAllocDefault));
    Q4_CHECK(cudaMalloc(&dflash_b1_meta_dev_, sizeof(DFlash2B1VerifyMetaSlab)));
    init_pinned_graph_metadata(dflash_b1_meta_host_);
    Q4_CHECK(cudaMemsetAsync(dflash_b1_meta_dev_, 0, sizeof(DFlash2B1VerifyMetaSlab), primary_stream_));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_b1_bt_host_),
                           SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t),
                           cudaHostAllocDefault));
    std::memset(dflash_b1_bt_host_, 0, SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t));

    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_batch_meta_host_),
                           sizeof(DFlash2BatchVerifyMetaSlab), cudaHostAllocDefault));
    Q4_CHECK(cudaMalloc(&dflash_batch_meta_dev_, sizeof(DFlash2BatchVerifyMetaSlab)));
    init_pinned_graph_metadata(dflash_batch_meta_host_);
    Q4_CHECK(cudaMemsetAsync(dflash_batch_meta_dev_, 0, sizeof(DFlash2BatchVerifyMetaSlab), primary_stream_));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_batch_bt_host_),
                           df_max_b * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t),
                           cudaHostAllocDefault));
    std::memset(dflash_batch_bt_host_, 0xFF,
                df_max_b * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t));

    Q4_CHECK(cudaMalloc(&dflash_io_token_ids_, df_max_m * sizeof(int64_t)));
    Q4_CHECK(cudaMalloc(&dflash_io_positions_, df_max_m * sizeof(int64_t)));
    Q4_CHECK(cudaMalloc(&dflash_io_positions_i32_, df_max_m * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_io_seq_ids_, df_max_m * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_io_state_indices_, df_max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_io_cu_seqlens_q_, (df_max_b + 1u) * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_io_seq_lens_, df_max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_io_visible_blocks_, df_max_m * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_io_block_table_,
                        df_max_b * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_io_has_initial_states_, df_max_b * sizeof(uint8_t)));
    Q4_CHECK(cudaMalloc(&dflash_io_draft_tokens_, df_max_drafts * sizeof(int32_t)));

    Q4_CHECK(cudaMemsetAsync(dflash_io_token_ids_, 0, df_max_m * sizeof(int64_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_io_positions_, 0, df_max_m * sizeof(int64_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_io_positions_i32_, 0, df_max_m * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_io_seq_ids_, 0, df_max_m * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_io_state_indices_, 0, df_max_b * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_io_cu_seqlens_q_, 0, (df_max_b + 1u) * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_io_seq_lens_, 0, df_max_b * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_io_visible_blocks_, 0, df_max_m * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_io_block_table_, 0xFF,
                             df_max_b * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t),
                             primary_stream_));
    dflash_page_rows_.fill(DFlashPageRow::Empty);
    Q4_CHECK(cudaMemsetAsync(dflash_io_has_initial_states_, 1, df_max_b * sizeof(uint8_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_io_draft_tokens_, 0, df_max_drafts * sizeof(int32_t), primary_stream_));

    // B=1 2-Branch DFlash2 Tree (2 x blk<=4 = M<=8) lightweight buffers (< 50 KiB total).
    Q4_CHECK(cudaMalloc(&dflash_tree_draft_tokens_b_dev_, kEngineDFlash2MaxDraftLen * sizeof(int32_t)));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_tree_draft_tokens_b_host_),
                           kEngineDFlash2MaxDraftLen * sizeof(int32_t), cudaHostAllocDefault));
    std::memset(dflash_tree_draft_tokens_b_host_, 0, kEngineDFlash2MaxDraftLen * sizeof(int32_t));
    Q4_CHECK(cudaMemsetAsync(dflash_tree_draft_tokens_b_dev_, 0,
                             kEngineDFlash2MaxDraftLen * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMalloc(&dflash_tree_draft_probs_b_dev_,
                        kEngineDFlash2MaxDraftLen * kEngineDFlash2SelectorTopK * sizeof(float)));
    Q4_CHECK(cudaMemsetAsync(dflash_tree_draft_probs_b_dev_, 0,
                             kEngineDFlash2MaxDraftLen * kEngineDFlash2SelectorTopK * sizeof(float),
                             primary_stream_));
    Q4_CHECK(cudaMalloc(&dflash_tree_slot_draft_probs_b_dev_, slot_dist_elems * sizeof(float)));
    Q4_CHECK(cudaMemsetAsync(dflash_tree_slot_draft_probs_b_dev_, 0,
                             slot_dist_elems * sizeof(float), primary_stream_));
    Q4_CHECK(cudaMalloc(&dflash_tree_sel_uniforms_b_dev_, kEngineDFlash2MaxDraftLen * sizeof(double)));
    Q4_CHECK(cudaMemsetAsync(dflash_tree_sel_uniforms_b_dev_, 0,
                             kEngineDFlash2MaxDraftLen * sizeof(double), primary_stream_));
    Q4_CHECK(cudaMalloc(&dflash_tree_verify_result_dev_, sizeof(DFlash2TreeVerifyDeviceOutput)));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_tree_verify_result_host_),
                           sizeof(DFlash2TreeVerifyDeviceOutput), cudaHostAllocDefault));
    init_pinned_graph_metadata(dflash_tree_verify_result_host_);
    Q4_CHECK(cudaMemsetAsync(dflash_tree_verify_result_dev_, 0,
                             sizeof(DFlash2TreeVerifyDeviceOutput), primary_stream_));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_tree_meta_host_),
                           sizeof(DFlash2TreeB1VerifyMetaSlab), cudaHostAllocDefault));
    Q4_CHECK(cudaMalloc(&dflash_tree_meta_dev_, sizeof(DFlash2TreeB1VerifyMetaSlab)));
    init_pinned_graph_metadata(dflash_tree_meta_host_);
    Q4_CHECK(cudaMemsetAsync(dflash_tree_meta_dev_, 0, sizeof(DFlash2TreeB1VerifyMetaSlab), primary_stream_));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_tree_bt_host_),
                           2u * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t),
                           cudaHostAllocDefault));
    std::memset(dflash_tree_bt_host_, 0xFF, 2u * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t));
    Q4_CHECK(cudaMalloc(&dflash_tree_state_copy_op_dev_, sizeof(DeviceStateCopyOp)));
    Q4_CHECK(cudaMalloc(&dflash_tree_saved_phys_scratch_dev_, sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_tree_winning_slot_dev_, sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&dflash_tree_draft_kv_slot_dev_, sizeof(int32_t)));
    Q4_CHECK(cudaMemsetAsync(dflash_tree_state_copy_op_dev_, 0xFF, sizeof(DeviceStateCopyOp), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_tree_saved_phys_scratch_dev_, 0, sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_tree_winning_slot_dev_, 0, sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_tree_draft_kv_slot_dev_, 0, sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMalloc(&dflash_router3_metrics_dev_, 3u * sizeof(float)));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dflash_router3_metrics_host_),
                           3u * sizeof(float), cudaHostAllocDefault));
    std::memset(dflash_router3_metrics_host_, 0, 3u * sizeof(float));
    Q4_CHECK(cudaMemsetAsync(dflash_router3_metrics_dev_, 0, 3u * sizeof(float), primary_stream_));

    // Ensure shared QSA verify-step metadata arrays used by run_forward_impl(verify_snap)
    // are allocated even when cfg_.mtp_depth == 0 (freed automatically by free_mtp_pools()).
    if (mtp_verify_cu_ == nullptr) {
        Q4_CHECK(cudaMalloc(&mtp_verify_cu_, 2u * sizeof(int32_t)));
        const int32_t cu_init[2] = {0, 1};
        Q4_CHECK(cudaMemcpyAsync(mtp_verify_cu_, cu_init, sizeof(cu_init),
                                 cudaMemcpyHostToDevice, primary_stream_));
    }
    if (mtp_verify_zero_i32_ == nullptr) {
        Q4_CHECK(cudaMalloc(&mtp_verify_zero_i32_, sizeof(int32_t)));
        Q4_CHECK(cudaMemsetAsync(mtp_verify_zero_i32_, 0, sizeof(int32_t), primary_stream_));
    }
    if (mtp_verify_seq_lens_ == nullptr) {
        Q4_CHECK(cudaMalloc(&mtp_verify_seq_lens_, df_max_m * sizeof(int32_t)));
        Q4_CHECK(cudaMemsetAsync(mtp_verify_seq_lens_, 0, df_max_m * sizeof(int32_t), primary_stream_));
    }
    if (mtp_verify_pos_2d_ == nullptr) {
        Q4_CHECK(cudaMalloc(&mtp_verify_pos_2d_, 3u * df_max_b * sizeof(int64_t)));
        Q4_CHECK(cudaMemsetAsync(mtp_verify_pos_2d_, 0, 3u * df_max_b * sizeof(int64_t), primary_stream_));
    }
    if (mtp_step_seq_ids_ == nullptr) {
        Q4_CHECK(cudaMalloc(&mtp_step_seq_ids_, df_max_b * sizeof(int32_t)));
        std::vector<int32_t> sids(df_max_b);
        for (size_t i = 0; i < df_max_b; ++i) sids[i] = static_cast<int32_t>(i);
        Q4_CHECK(cudaMemcpyAsync(mtp_step_seq_ids_, sids.data(),
                                 df_max_b * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    }
    if (mtp_step_cu_seqlens_q_ == nullptr) {
        Q4_CHECK(cudaMalloc(&mtp_step_cu_seqlens_q_, (df_max_b + 1u) * sizeof(int32_t)));
        std::vector<int32_t> cu(df_max_b + 1u);
        for (size_t i = 0; i <= df_max_b; ++i) cu[i] = static_cast<int32_t>(i);
        Q4_CHECK(cudaMemcpyAsync(mtp_step_cu_seqlens_q_, cu.data(),
                                 (df_max_b + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    }
#endif
}

void Q4Engine::free_dflash_pools() noexcept {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (dflash_model_) dflash_model_->release_runtime();
    dflash_page_rows_.fill(DFlashPageRow::Unknown);
#endif
    if (dflash_prefill_aux_buf_) cudaFree(dflash_prefill_aux_buf_);
    if (dflash_decode_fallback_aux_buf_) cudaFree(dflash_decode_fallback_aux_buf_);
    if (dflash_verify_aux_buf_) cudaFree(dflash_verify_aux_buf_);
    if (dflash_lane_aux_tmp_) cudaFree(dflash_lane_aux_tmp_);
    if (dflash_gdn_conv_qkv_all_) cudaFree(dflash_gdn_conv_qkv_all_);
    if (dflash_gdn_ba_all_) cudaFree(dflash_gdn_ba_all_);
    if (gdn_a_log_ptrs_dev_) cudaFree(gdn_a_log_ptrs_dev_);
    if (gdn_dt_bias_ptrs_dev_) cudaFree(gdn_dt_bias_ptrs_dev_);
    if (dflash_verify_out_tokens_) cudaFree(dflash_verify_out_tokens_);
    if (dflash_draft_tokens_dev_) cudaFree(dflash_draft_tokens_dev_);
    if (dflash_draft_tokens_host_) cudaFreeHost(dflash_draft_tokens_host_);
    if (dflash_cand_ids_dev_) cudaFree(dflash_cand_ids_dev_);
    if (dflash_draft_probs_dev_) cudaFree(dflash_draft_probs_dev_);
    if (dflash_slot_cand_ids_dev_) cudaFree(dflash_slot_cand_ids_dev_);
    if (dflash_slot_draft_probs_dev_) cudaFree(dflash_slot_draft_probs_dev_);
    if (dflash_commit_count_dev_) cudaFree(dflash_commit_count_dev_);
    if (dflash_accepted_dev_) cudaFree(dflash_accepted_dev_);
    if (dflash_next_anchor_dev_) cudaFree(dflash_next_anchor_dev_);
    if (dflash_next_prefix_len_dev_) cudaFree(dflash_next_prefix_len_dev_);
    if (dflash_kv_slots_dev_) cudaFree(dflash_kv_slots_dev_);
    if (dflash_kv_valid_starts_dev_) cudaFree(dflash_kv_valid_starts_dev_);
    if (dflash_verify_start_pos_dev_) cudaFree(dflash_verify_start_pos_dev_);
    if (dflash_fallback_slots_dev_) cudaFree(dflash_fallback_slots_dev_);
    if (dflash_fallback_pos_dev_) cudaFree(dflash_fallback_pos_dev_);
    release_fallback_kv_staging(this);
    if (dflash_temps_dev_) cudaFree(dflash_temps_dev_);
    if (dflash_top_ps_dev_) cudaFree(dflash_top_ps_dev_);
    if (dflash_expected_accept_dev_) cudaFree(dflash_expected_accept_dev_);
    if (dflash_expected_accept_host_) cudaFreeHost(dflash_expected_accept_host_);
    if (dflash_prev_expected_accept_host_) cudaFreeHost(dflash_prev_expected_accept_host_);
    if (dflash_sel_uniforms_dev_) cudaFree(dflash_sel_uniforms_dev_);
    if (dflash_b1_meta_host_) cudaFreeHost(dflash_b1_meta_host_);
    if (dflash_b1_meta_dev_) cudaFree(dflash_b1_meta_dev_);
    if (dflash_b1_bt_host_) cudaFreeHost(dflash_b1_bt_host_);
    if (dflash_batch_meta_host_) cudaFreeHost(dflash_batch_meta_host_);
    if (dflash_batch_meta_dev_) cudaFree(dflash_batch_meta_dev_);
    if (dflash_batch_bt_host_) cudaFreeHost(dflash_batch_bt_host_);
    if (dflash_io_token_ids_) cudaFree(dflash_io_token_ids_);
    if (dflash_io_positions_) cudaFree(dflash_io_positions_);
    if (dflash_io_positions_i32_) cudaFree(dflash_io_positions_i32_);
    if (dflash_io_seq_ids_) cudaFree(dflash_io_seq_ids_);
    if (dflash_io_state_indices_) cudaFree(dflash_io_state_indices_);
    if (dflash_io_cu_seqlens_q_) cudaFree(dflash_io_cu_seqlens_q_);
    if (dflash_io_seq_lens_) cudaFree(dflash_io_seq_lens_);
    if (dflash_io_visible_blocks_) cudaFree(dflash_io_visible_blocks_);
    if (dflash_io_block_table_) cudaFree(dflash_io_block_table_);
    if (dflash_io_has_initial_states_) cudaFree(dflash_io_has_initial_states_);
    if (dflash_io_draft_tokens_) cudaFree(dflash_io_draft_tokens_);
    if (dflash_tree_draft_tokens_b_dev_) cudaFree(dflash_tree_draft_tokens_b_dev_);
    if (dflash_tree_draft_tokens_b_host_) cudaFreeHost(dflash_tree_draft_tokens_b_host_);
    if (dflash_tree_draft_probs_b_dev_) cudaFree(dflash_tree_draft_probs_b_dev_);
    if (dflash_tree_slot_draft_probs_b_dev_) cudaFree(dflash_tree_slot_draft_probs_b_dev_);
    if (dflash_tree_sel_uniforms_b_dev_) cudaFree(dflash_tree_sel_uniforms_b_dev_);
    if (dflash_tree_verify_result_dev_) cudaFree(dflash_tree_verify_result_dev_);
    if (dflash_tree_verify_result_host_) cudaFreeHost(dflash_tree_verify_result_host_);
    if (dflash_tree_meta_host_) cudaFreeHost(dflash_tree_meta_host_);
    if (dflash_tree_meta_dev_) cudaFree(dflash_tree_meta_dev_);
    if (dflash_tree_bt_host_) cudaFreeHost(dflash_tree_bt_host_);
    if (dflash_tree_state_copy_op_dev_) cudaFree(dflash_tree_state_copy_op_dev_);
    if (dflash_tree_saved_phys_scratch_dev_) cudaFree(dflash_tree_saved_phys_scratch_dev_);
    if (dflash_tree_winning_slot_dev_) cudaFree(dflash_tree_winning_slot_dev_);
    if (dflash_tree_draft_kv_slot_dev_) cudaFree(dflash_tree_draft_kv_slot_dev_);
    if (dflash_router3_metrics_dev_) cudaFree(dflash_router3_metrics_dev_);
    if (dflash_router3_metrics_host_) cudaFreeHost(dflash_router3_metrics_host_);

    dflash_prefill_aux_buf_ = nullptr;
    dflash_decode_fallback_aux_buf_ = nullptr;
    dflash_verify_aux_buf_ = nullptr;
    dflash_lane_aux_tmp_ = nullptr;
    dflash_gdn_conv_qkv_all_ = nullptr;
    dflash_gdn_ba_all_ = nullptr;
    gdn_a_log_ptrs_dev_ = nullptr;
    gdn_dt_bias_ptrs_dev_ = nullptr;
    dflash_verify_out_tokens_ = nullptr;
    dflash_verify_result_dev_ = nullptr;
    dflash_verify_result_host_ = nullptr;
    dflash_draft_tokens_dev_ = nullptr;
    dflash_draft_tokens_host_ = nullptr;
    dflash_cand_ids_dev_ = nullptr;
    dflash_draft_probs_dev_ = nullptr;
    dflash_slot_cand_ids_dev_ = nullptr;
    dflash_slot_draft_probs_dev_ = nullptr;
    dflash_commit_count_dev_ = nullptr;
    dflash_accepted_dev_ = nullptr;
    dflash_next_anchor_dev_ = nullptr;
    dflash_next_prefix_len_dev_ = nullptr;
    dflash_kv_slots_dev_ = nullptr;
    dflash_kv_valid_starts_dev_ = nullptr;
    dflash_verify_start_pos_dev_ = nullptr;
    dflash_fallback_slots_dev_ = nullptr;
    dflash_fallback_pos_dev_ = nullptr;
    dflash_temps_dev_ = nullptr;
    dflash_top_ps_dev_ = nullptr;
    dflash_expected_accept_dev_ = nullptr;
    dflash_expected_accept_host_ = nullptr;
    dflash_prev_expected_accept_host_ = nullptr;
    dflash_sel_uniforms_dev_ = nullptr;
    dflash_b1_meta_host_ = nullptr;
    dflash_b1_meta_dev_ = nullptr;
    dflash_b1_bt_host_ = nullptr;
    dflash_batch_meta_host_ = nullptr;
    dflash_batch_meta_dev_ = nullptr;
    dflash_batch_bt_host_ = nullptr;
    dflash_io_token_ids_ = nullptr;
    dflash_io_positions_ = nullptr;
    dflash_io_positions_i32_ = nullptr;
    dflash_io_seq_ids_ = nullptr;
    dflash_io_state_indices_ = nullptr;
    dflash_io_cu_seqlens_q_ = nullptr;
    dflash_io_seq_lens_ = nullptr;
    dflash_io_visible_blocks_ = nullptr;
    dflash_io_block_table_ = nullptr;
    dflash_io_has_initial_states_ = nullptr;
    dflash_io_draft_tokens_ = nullptr;
    dflash_tree_draft_tokens_b_dev_ = nullptr;
    dflash_tree_draft_tokens_b_host_ = nullptr;
    dflash_tree_draft_probs_b_dev_ = nullptr;
    dflash_tree_slot_draft_probs_b_dev_ = nullptr;
    dflash_tree_sel_uniforms_b_dev_ = nullptr;
    dflash_tree_verify_result_dev_ = nullptr;
    dflash_tree_verify_result_host_ = nullptr;
    dflash_tree_meta_host_ = nullptr;
    dflash_tree_meta_dev_ = nullptr;
    dflash_tree_bt_host_ = nullptr;
    dflash_tree_state_copy_op_dev_ = nullptr;
    dflash_tree_saved_phys_scratch_dev_ = nullptr;
    dflash_tree_winning_slot_dev_ = nullptr;
    dflash_tree_draft_kv_slot_dev_ = nullptr;
    dflash_router3_metrics_dev_ = nullptr;
    dflash_router3_metrics_host_ = nullptr;
}

// Capture and eager execution (including ragged graph warm-up) must commit
// exactly the same prefix. A negative draft_len denotes ragged layout.
void Q4Engine::launch_dflash_batch_greedy(int batch_size, int draft_len) {
    if (cfg_.dflash_sync_greedy && cfg_.enable_cuda_graphs && batch_size >= 2) {
        dflash_verify_sync_greedy_kernel<<<1, 32, 0, primary_stream_>>>(
            dflash_io_draft_tokens_, dflash_verify_out_tokens_, dflash_batch_meta_dev_,
            batch_size, draft_len, dflash_verify_result_dev_, dflash_commit_count_dev_,
            dflash_accepted_dev_, dflash_next_anchor_dev_, dflash_next_prefix_len_dev_);
        Q4_CHECK_CUDA_LAUNCH();
    } else if (draft_len < 0) {
        dflash_verify_greedy_ragged_kernel<<<batch_size, 32, 0, primary_stream_>>>(
            dflash_io_draft_tokens_, dflash_verify_out_tokens_, dflash_io_cu_seqlens_q_,
            batch_size, dflash_verify_start_pos_dev_,
            dflash_verify_result_dev_, dflash_commit_count_dev_,
            dflash_accepted_dev_, dflash_next_anchor_dev_, dflash_next_prefix_len_dev_);
        Q4_CHECK_CUDA_LAUNCH();
    } else {
        dflash_verify_greedy_kernel<<<batch_size, 32, 0, primary_stream_>>>(
            dflash_io_draft_tokens_, dflash_verify_out_tokens_,
            batch_size, draft_len, batch_size, dflash_verify_start_pos_dev_,
            dflash_verify_result_dev_, dflash_commit_count_dev_,
            dflash_accepted_dev_, dflash_next_anchor_dev_, dflash_next_prefix_len_dev_);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void Q4Engine::launch_dflash_verify_rollback_impl(const int32_t* state_indices_dev,
                                                  const int32_t* active_batch_size_dev,
                                                  int max_batch_size,
                                                  int draft_len,
                                                  int snap_base,
                                                  int snap_stride,
                                                  int gdn_verify_mode,
                                                  int gdn_steps,
                                                  const int32_t* ragged_cu_seqlens_q,
                                                  int ragged_total_tokens,
                                                  cudaStream_t stream) {
    cudaStream_t exec_stream = (stream != nullptr) ? stream : primary_stream_.handle;
    const StateCopyPoolTable ptrs = state_copy_pool_table(/*include_mtp_raw_tail=*/false);
    const StateCopyLayout layout{};
    const bool is_ragged = (ragged_cu_seqlens_q != nullptr);
    const int eff_draft_len = is_ragged ? -1 : draft_len;
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
    if (gdn_ssm_slot_map_dev_ != nullptr) {
        const bool have_gdn_rollback_bufs =
            (is_ragged ? (ragged_total_tokens > 0) : (gdn_steps >= 2)) &&
            (gdn_a_log_ptrs_dev_ != nullptr) &&
            (gdn_dt_bias_ptrs_dev_ != nullptr) &&
            (dflash_gdn_conv_qkv_all_ != nullptr) &&
            (dflash_gdn_ba_all_ != nullptr) &&
            (dflash_accepted_dev_ != nullptr);
        if (gdn_verify_mode >= 2 && have_gdn_rollback_bufs) {
            const int midpoint_step =
                (!is_ragged && gdn_verify_mode == 3 && gdn_steps >= 3) ? ((gdn_steps - 1) / 2) : -1;
            const int eff_mode = is_ragged ? 2 : gdn_verify_mode;
            const int ssm_snap_stride = static_cast<int>(
                dflash_gdn_ssm_snapshot_stride_for_mode(
                    static_cast<size_t>(std::max(1, snap_stride)), eff_mode));
            launch_dflash2_verify_swap_gdn_ssm_slots_oop(
                gdn_ssm_slot_map_dev_,
                dflash_verify_result_dev_,
                state_indices_dev,
                active_batch_size_dev,
                max_batch_size,
                eff_draft_len,
                snap_base,
                ssm_snap_stride,
                midpoint_step,
                static_cast<int32_t>(gdn_ssm_slot_map_size_),
                exec_stream);
            if (is_ragged) {
                launch_gdn_ssm_rollback_recompute_ksteps_ragged_all_layers(
                    gdn_ssm_ptrs_dev_,
                    gdn_a_log_ptrs_dev_,
                    gdn_dt_bias_ptrs_dev_,
                    dflash_gdn_conv_qkv_all_,
                    dflash_gdn_ba_all_,
                    state_indices_dev,
                    gdn_ssm_slot_map_dev_,
                    dflash_accepted_dev_,
                    ragged_cu_seqlens_q,
                    max_batch_size,
                    ragged_total_tokens,
                    snap_base,
                    ssm_snap_stride,
                    midpoint_step,
                    static_cast<int64_t>(32u * 128u * 128u),
                    kEngineGdnScale,
                    /*use_qk_l2norm=*/true,
                    exec_stream);
            } else {
                launch_gdn_ssm_rollback_recompute_ksteps_all_layers(
                    gdn_ssm_ptrs_dev_,
                    gdn_a_log_ptrs_dev_,
                    gdn_dt_bias_ptrs_dev_,
                    dflash_gdn_conv_qkv_all_,
                    dflash_gdn_ba_all_,
                    state_indices_dev,
                    gdn_ssm_slot_map_dev_,
                    dflash_accepted_dev_,
                    active_batch_size_dev,
                    max_batch_size,
                    gdn_steps,
                    snap_base,
                    ssm_snap_stride,
                    midpoint_step,
                    static_cast<int64_t>(32u * 128u * 128u),
                    kEngineGdnScale,
                    /*use_qk_l2norm=*/true,
                    exec_stream);
            }
            launch_fused_dflash2_verify_rollback(
                ptrs, layout, dflash_verify_result_dev_, state_indices_dev,
                active_batch_size_dev, max_batch_size, eff_draft_len, snap_base, snap_stride,
                exec_stream, /*skip_gdn_ssm=*/true);
            return;
        }
        const bool do_stride2 = !is_ragged && (gdn_verify_mode == 1) && have_gdn_rollback_bufs;
        launch_dflash2_verify_swap_gdn_ssm_slots(
            gdn_ssm_slot_map_dev_,
            dflash_verify_result_dev_,
            state_indices_dev,
            active_batch_size_dev,
            max_batch_size,
            eff_draft_len,
            snap_base,
            snap_stride,
            static_cast<int32_t>(gdn_ssm_slot_map_size_),
            exec_stream,
            /*stride2_only=*/do_stride2);
        if (do_stride2) {
            launch_gdn_ssm_rollback_recompute_1step_all_layers(
                gdn_ssm_ptrs_dev_,
                gdn_a_log_ptrs_dev_,
                gdn_dt_bias_ptrs_dev_,
                dflash_gdn_conv_qkv_all_,
                dflash_gdn_ba_all_,
                state_indices_dev,
                gdn_ssm_slot_map_dev_,
                dflash_accepted_dev_,
                max_batch_size,
                gdn_steps,
                snap_base,
                snap_stride,
                static_cast<int64_t>(32u * 128u * 128u),
                kEngineGdnScale,
                /*use_qk_l2norm=*/true,
                exec_stream);
        }
        launch_fused_dflash2_verify_rollback(
            ptrs, layout, dflash_verify_result_dev_, state_indices_dev,
            active_batch_size_dev, max_batch_size, eff_draft_len, snap_base, snap_stride,
            exec_stream, /*skip_gdn_ssm=*/true);
        return;
    }
#endif
    (void)gdn_verify_mode;
    (void)gdn_steps;
    (void)ragged_total_tokens;
    launch_fused_dflash2_verify_rollback(
        ptrs, layout, dflash_verify_result_dev_, state_indices_dev,
        active_batch_size_dev, max_batch_size, eff_draft_len, snap_base, snap_stride,
        exec_stream, /*skip_gdn_ssm=*/false);
}

namespace {

inline int dflash_blk_tier_for(int blk) noexcept {
    if (blk == 4) return 0;
    if (blk == 8) return 1;
    return -1;
}

} // namespace

void Q4Engine::dflash_wait_rollback_if_needed() {
    if (dflash_rollback_in_flight_) {
        Q4_CHECK(cudaStreamWaitEvent(primary_stream_, dflash_rollback_join_evt_.handle, 0));
        dflash_rollback_in_flight_ = false;
    }
}

void Q4Engine::dflash_wait_precommit_if_needed() {
    if (dflash_precommit_in_flight_) {
        Q4_CHECK(cudaStreamWaitEvent(primary_stream_, dflash_precommit_join_evt_.handle, 0));
        dflash_precommit_in_flight_ = false;
    }
    dflash_wait_rollback_if_needed();
}

void Q4Engine::dflash_commit_prefill_kv(int kv_slot, int start_pos, int num_tokens) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!dflash_runtime_ready() || num_tokens <= 0) return;
    if (num_tokens > static_cast<int>(kEngineDFlash2SlidingWindow)) {
        throw std::invalid_argument("dflash_commit_prefill_kv: num_tokens exceeds 2048 window");
    }
    dflash_wait_precommit_if_needed();
    dflash_model_->commit_context_kv(
        dflash_prefill_aux_buf_, num_tokens, kv_slot, start_pos,
        primary_blas_.handle, primary_stream_);
#else
    (void)kv_slot;
    (void)start_pos;
    (void)num_tokens;
#endif
}

void Q4Engine::dflash_commit_prefill_kv_slice(int aux_row_offset, int kv_slot, int start_pos, int num_tokens) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!dflash_runtime_ready() || num_tokens <= 0) return;
    if (aux_row_offset < 0 ||
        aux_row_offset + num_tokens > static_cast<int>(kEngineDFlash2SlidingWindow)) {
        throw std::invalid_argument("dflash_commit_prefill_kv_slice: slice exceeds 2048 buffer");
    }
    dflash_wait_precommit_if_needed();
    dflash_model_->commit_context_kv(
        dflash_prefill_aux_buf_ + static_cast<size_t>(aux_row_offset) * kEngineDFlash2TargetAuxDim,
        num_tokens, kv_slot, start_pos,
        primary_blas_.handle, primary_stream_);
#else
    (void)aux_row_offset;
    (void)kv_slot;
    (void)start_pos;
    (void)num_tokens;
#endif
}

void Q4Engine::dflash_commit_decode_fallback_kv(std::span<const int32_t> kv_slots,
                                                std::span<const int32_t> start_pos) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!dflash_runtime_ready() || kv_slots.empty()) return;
    const size_t B = std::min<size_t>({kv_slots.size(), start_pos.size(), size_t{16}});
    if (B == 0 || dflash_decode_fallback_aux_buf_ == nullptr) return;
    // Wait on primary_stream_ for any prior async precommit before overwriting
    // dflash_fallback_slots_dev_ / dflash_fallback_pos_dev_ or precomputed_kv_staging_.
    dflash_wait_precommit_if_needed();
    cudaEvent_t* done_evt = nullptr;
    bool* in_flight = nullptr;
    int32_t* pinned_buf =
        fallback_kv_staging_for(this).acquire(in_graph_capture_, done_evt, in_flight);
    int32_t* pinned_slots = pinned_buf;
    int32_t* pinned_pos = pinned_buf + PinnedFallbackKvStaging::kMaxBatch;
    std::memcpy(pinned_slots, kv_slots.data(), B * sizeof(int32_t));
    std::memcpy(pinned_pos, start_pos.data(), B * sizeof(int32_t));
    Q4_CHECK(cudaMemcpyAsync(dflash_fallback_slots_dev_, pinned_slots,
                             B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_fallback_pos_dev_, pinned_pos,
                             B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    if (!in_graph_capture_ && done_evt != nullptr && *done_evt != nullptr) {
        Q4_CHECK(cudaEventRecord(*done_evt, primary_stream_));
        *in_flight = true;
    }
    const size_t max_precommit_tokens = dflash_max_batch_size() * kEngineDFlash2MaxBlockSize;
    if (!in_graph_capture_ && dflash_async_fallback_commit_enabled_ &&
        B <= max_precommit_tokens) {
        dflash_precommit_fork_evt_.record(primary_stream_);
        Q4_CHECK(cudaStreamWaitEvent(dflash_precommit_stream_,
                                     dflash_precommit_fork_evt_.handle, 0));
        dflash_model_->precompute_context_kv(
            dflash_decode_fallback_aux_buf_,
            static_cast<int>(B),
            /*block_size=*/1,
            dflash_fallback_pos_dev_,
            dflash_precommit_blas_.handle,
            dflash_precommit_stream_);
        dflash_model_->scatter_precomputed_kv_device(
            static_cast<int>(B),
            /*block_size=*/1,
            /*num_tokens_dev=*/nullptr,
            dflash_fallback_slots_dev_,
            dflash_fallback_pos_dev_,
            dflash_precommit_stream_);
        dflash_precommit_join_evt_.record(dflash_precommit_stream_);
        dflash_precommit_in_flight_ = true;
    } else {
        dflash_model_->commit_context_kv_batch_device(
            dflash_decode_fallback_aux_buf_,
            static_cast<int>(B),
            /*max_steps=*/1,
            /*num_tokens_dev=*/nullptr,
            dflash_fallback_slots_dev_,
            dflash_fallback_pos_dev_,
            primary_blas_.handle,
            primary_stream_);
    }
#else
    (void)kv_slots;
    (void)start_pos;
#endif
}
namespace {

inline int dflash_batch_blk_idx(int blk) noexcept {
    if (blk == 2) return 0;
    if (blk == 4) return 1;
    if (blk == 8) return 2;
    return -1;
}

} // namespace

void Q4Engine::dflash_draft_initial(int kv_slot,
                                    int prefix_len,
                                    int kv_valid_start,
                                    int32_t anchor_token,
                                    int block_size,
                                    bool greedy,
                                    float temperature,
                                    const double* host_uniforms,
                                    int32_t* host_out_drafts,
                                    float top_p,
                                    float* host_out_expected_accept) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!dflash_runtime_ready()) {
        throw std::runtime_error("dflash_draft_initial: DFlash2 not initialized");
    }
    if (dflash_precommit_in_flight_) {
        Q4_CHECK(cudaStreamWaitEvent(primary_stream_, dflash_precommit_join_evt_.handle, 0));
        dflash_precommit_in_flight_ = false;
    }
    const int blk = std::clamp(block_size, 2, static_cast<int>(kEngineDFlash2MaxBlockSize));
    const int K = blk - 1;
    Q4_CHECK(cudaMemcpyAsync(dflash_kv_slots_dev_, &kv_slot, sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_next_prefix_len_dev_, &prefix_len, sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_kv_valid_starts_dev_, &kv_valid_start, sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_next_anchor_dev_, &anchor_token, sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    if (!greedy) {
        Q4_CHECK(cudaMemcpyAsync(dflash_temps_dev_, &temperature, sizeof(float),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_top_ps_dev_, &top_p, sizeof(float),
                                 cudaMemcpyHostToDevice, primary_stream_));
        if (host_uniforms != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(dflash_sel_uniforms_dev_, host_uniforms,
                                     static_cast<size_t>(K) * sizeof(double),
                                     cudaMemcpyHostToDevice, primary_stream_));
        }
    }

    bool used_b1_draft_graph = false;
    if (!enable_stage_profile_ && cfg_.enable_cuda_graphs && dflash_precommit_enabled_) {
        const int btier = dflash_blk_tier_for(blk);
        const int mode_idx = greedy ? 0 : 1;
        const DFlashGraphSlot& cdslot = (btier >= 0)
                                            ? dflash_commit_draft_b1_graphs_[btier][mode_idx]
                                            : dflash_commit_draft_b1_custom_[mode_idx];
        if (cdslot.exec != nullptr && cdslot.block_size == blk) {
            Q4_CHECK(cudaGraphLaunch(cdslot.exec, primary_stream_));
            used_b1_draft_graph = true;
        }
    }
    if (!used_b1_draft_graph) {
        DFlash2DraftParams dp{};
        dp.target_embed_tokens = weights_.embed_tokens();
        dp.target_lm_head = weights_.lm_head();
        dp.anchor_token_ids = dflash_next_anchor_dev_;
        dp.kv_slots = dflash_kv_slots_dev_;
        dp.prefix_lens = dflash_next_prefix_len_dev_;
        dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
        dp.batch_size = 1;
        dp.block_size = blk;
        dp.greedy = greedy;
        dp.temperatures = greedy ? nullptr : dflash_temps_dev_;
        dp.top_ps = greedy ? nullptr : dflash_top_ps_dev_;
        dp.selector_uniforms = greedy ? nullptr : dflash_sel_uniforms_dev_;
        dp.out_draft_tokens = dflash_draft_tokens_dev_;
        dp.out_cand_ids = greedy ? nullptr : dflash_cand_ids_dev_;
        dp.out_draft_probs = greedy ? nullptr : dflash_draft_probs_dev_;
        dp.out_expected_accept = dflash_expected_accept_dev_;
        dp.num_sms = q4_get_device_sm_count();
        if (cfg_.enable_dual_stream) {
            dp.aux_stream = aux_stream_.handle;
            dp.aux_blas = aux_blas_.handle;
            dp.fork_event = dflash_aux_fork_evt_.handle;
            dp.join_event = dflash_aux_join_evt_.handle;
        }

        dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
        if (!greedy) {
            dflash_scatter_slot_draft_dist_kernel<<<1, 128, 0, primary_stream_>>>(
                dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                1, K, static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK(cudaGetLastError());
        }
    }
    if (host_out_drafts != nullptr || host_out_expected_accept != nullptr) {
        if (host_out_drafts != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(dflash_draft_tokens_host_, dflash_draft_tokens_dev_,
                                     static_cast<size_t>(K) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
        }
        if (host_out_expected_accept != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(dflash_expected_accept_host_, dflash_expected_accept_dev_,
                                     sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
        }
        Q4_CHECK(cudaStreamSynchronize(primary_stream_));
        if (host_out_drafts != nullptr) {
            std::copy_n(dflash_draft_tokens_host_, static_cast<size_t>(K), host_out_drafts);
        }
        if (host_out_expected_accept != nullptr) {
            *host_out_expected_accept = dflash_expected_accept_host_[0];
        }
    }
#else
    (void)kv_slot;
    (void)prefix_len;
    (void)kv_valid_start;
    (void)anchor_token;
    (void)block_size;
    (void)greedy;
    (void)temperature;
    (void)host_uniforms;
    (void)host_out_drafts;
    (void)top_p;
    (void)host_out_expected_accept;
#endif
}

void Q4Engine::dflash_draft_batch(std::span<const int32_t> kv_slots,
                                  std::span<const int32_t> prefix_lens,
                                  std::span<const int32_t> kv_valid_starts,
                                  std::span<const int32_t> anchor_tokens,
                                  int block_size,
                                  bool greedy,
                                  const float* host_temperatures,
                                  const double* host_uniforms,
                                  int32_t* host_out_drafts,
                                  const float* host_top_ps,
                                  float* host_out_expected_accept) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!dflash_runtime_ready()) {
        throw std::runtime_error("dflash_draft_batch: DFlash2 not initialized");
    }
    dflash_wait_precommit_if_needed();
    const size_t B = kv_slots.size();
    if (B == 0 || B > dflash_max_batch_size() ||
        prefix_lens.size() != B || kv_valid_starts.size() != B || anchor_tokens.size() != B) {
        throw std::invalid_argument("dflash_draft_batch: invalid batch sizes");
    }
    const int blk = std::clamp(block_size, 2, static_cast<int>(kEngineDFlash2MaxBlockSize));
    const int K = blk - 1;
    Q4_CHECK(cudaMemcpyAsync(dflash_kv_slots_dev_, kv_slots.data(),
                             B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_next_prefix_len_dev_, prefix_lens.data(),
                             B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_kv_valid_starts_dev_, kv_valid_starts.data(),
                             B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_next_anchor_dev_, anchor_tokens.data(),
                             B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    if (!greedy) {
        Q4_CHECK(cudaMemcpyAsync(dflash_temps_dev_, host_temperatures,
                                 B * sizeof(float), cudaMemcpyHostToDevice, primary_stream_));
        if (host_top_ps != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(dflash_top_ps_dev_, host_top_ps,
                                     B * sizeof(float), cudaMemcpyHostToDevice, primary_stream_));
        } else {
            std::vector<float> ones_p(B, 1.0f);
            Q4_CHECK(cudaMemcpyAsync(dflash_top_ps_dev_, ones_p.data(),
                                     B * sizeof(float), cudaMemcpyHostToDevice, primary_stream_));
        }
        Q4_CHECK(cudaMemcpyAsync(dflash_sel_uniforms_dev_, host_uniforms,
                                 B * static_cast<size_t>(K) * sizeof(double),
                                 cudaMemcpyHostToDevice, primary_stream_));
    }
    DFlash2DraftParams dp{};
    dp.target_embed_tokens = weights_.embed_tokens();
    dp.target_lm_head = weights_.lm_head();
    dp.anchor_token_ids = dflash_next_anchor_dev_;
    dp.kv_slots = dflash_kv_slots_dev_;
    dp.prefix_lens = dflash_next_prefix_len_dev_;
    dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
    dp.batch_size = static_cast<int>(B);
    dp.block_size = blk;
    dp.greedy = greedy;
    dp.temperatures = greedy ? nullptr : dflash_temps_dev_;
    dp.top_ps = greedy ? nullptr : dflash_top_ps_dev_;
    dp.selector_uniforms = greedy ? nullptr : dflash_sel_uniforms_dev_;
    dp.out_draft_tokens = dflash_draft_tokens_dev_;
    dp.out_cand_ids = greedy ? nullptr : dflash_cand_ids_dev_;
    dp.out_draft_probs = greedy ? nullptr : dflash_draft_probs_dev_;
    dp.out_expected_accept = dflash_expected_accept_dev_;
    dp.num_sms = q4_get_device_sm_count();
    if (cfg_.enable_dual_stream) {
        dp.aux_stream = aux_stream_.handle;
        dp.aux_blas = aux_blas_.handle;
        dp.fork_event = dflash_aux_fork_evt_.handle;
        dp.join_event = dflash_aux_join_evt_.handle;
    }

    bool used_b1_draft_graph = false;
    if (B == 1u && !enable_stage_profile_ && cfg_.enable_cuda_graphs &&
        dflash_precommit_enabled_) {
        const int btier = dflash_blk_tier_for(blk);
        const int mode_idx = greedy ? 0 : 1;
        const DFlashGraphSlot& cdslot = (btier >= 0)
                                            ? dflash_commit_draft_b1_graphs_[btier][mode_idx]
                                            : dflash_commit_draft_b1_custom_[mode_idx];
        if (cdslot.exec != nullptr && cdslot.block_size == blk) {
            Q4_CHECK(cudaGraphLaunch(cdslot.exec, primary_stream_));
            used_b1_draft_graph = true;
        }
    }
    if (!used_b1_draft_graph) {
        dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
        if (!greedy) {
            dflash_scatter_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                static_cast<int>(B), K, static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK(cudaGetLastError());
        }
    }
    if (host_out_drafts != nullptr) {
        Q4_CHECK(cudaMemcpyAsync(dflash_draft_tokens_host_, dflash_draft_tokens_dev_,
                                 B * static_cast<size_t>(K) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, primary_stream_));
    }
    if (host_out_expected_accept != nullptr) {
        Q4_CHECK(cudaMemcpyAsync(dflash_expected_accept_host_, dflash_expected_accept_dev_,
                                 B * sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
    }
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    if (host_out_drafts != nullptr) {
        std::copy_n(dflash_draft_tokens_host_, B * static_cast<size_t>(K), host_out_drafts);
    }
    if (host_out_expected_accept != nullptr) {
        std::copy_n(dflash_expected_accept_host_, B, host_out_expected_accept);
    }
#else
    (void)kv_slots;
    (void)prefix_lens;
    (void)kv_valid_starts;
    (void)anchor_tokens;
    (void)block_size;
    (void)greedy;
    (void)host_temperatures;
    (void)host_uniforms;
    (void)host_out_drafts;
    (void)host_top_ps;
    (void)host_out_expected_accept;
#endif
}

int Q4Engine::dflash_draft_batch_async(std::span<const int32_t> kv_slots,
                                       std::span<const int32_t> prefix_lens,
                                       std::span<const int32_t> kv_valid_starts,
                                       std::span<const int32_t> anchor_tokens,
                                       int block_size,
                                       bool greedy,
                                       const float* host_temperatures,
                                       const double* host_uniforms,
                                       const float* host_top_ps) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!dflash_runtime_ready()) {
        throw std::runtime_error("dflash_draft_batch_async: DFlash2 not initialized");
    }
    dflash_wait_precommit_if_needed();
    const size_t B = kv_slots.size();
    if (B == 0 || B > dflash_max_batch_size() ||
        prefix_lens.size() != B || kv_valid_starts.size() != B || anchor_tokens.size() != B) {
        throw std::invalid_argument("dflash_draft_batch_async: invalid batch sizes");
    }
    const int blk = std::clamp(block_size, 2, static_cast<int>(kEngineDFlash2MaxBlockSize));
    const int K = blk - 1;
    Q4_CHECK(cudaMemcpyAsync(dflash_kv_slots_dev_, kv_slots.data(),
                             B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_next_prefix_len_dev_, prefix_lens.data(),
                             B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_kv_valid_starts_dev_, kv_valid_starts.data(),
                             B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_next_anchor_dev_, anchor_tokens.data(),
                             B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    if (!greedy) {
        Q4_CHECK(cudaMemcpyAsync(dflash_temps_dev_, host_temperatures,
                                 B * sizeof(float), cudaMemcpyHostToDevice, primary_stream_));
        if (host_top_ps != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(dflash_top_ps_dev_, host_top_ps,
                                     B * sizeof(float), cudaMemcpyHostToDevice, primary_stream_));
        } else {
            std::array<float, kEngineDFlash2MaxVerifyBatch> ones_p{};
            ones_p.fill(1.0f);
            Q4_CHECK(cudaMemcpyAsync(dflash_top_ps_dev_, ones_p.data(),
                                     B * sizeof(float), cudaMemcpyHostToDevice, primary_stream_));
        }
        Q4_CHECK(cudaMemcpyAsync(dflash_sel_uniforms_dev_, host_uniforms,
                                 B * static_cast<size_t>(K) * sizeof(double),
                                 cudaMemcpyHostToDevice, primary_stream_));
    }

    const int mode_idx = greedy ? 0 : 1;
    bool launched_graph = false;
    if (!enable_stage_profile_ && cfg_.enable_cuda_graphs) {
        if (B == 1u && dflash_precommit_enabled_) {
            const int btier = dflash_blk_tier_for(blk);
            const DFlashGraphSlot& cdslot = (btier >= 0)
                                                ? dflash_commit_draft_b1_graphs_[btier][mode_idx]
                                                : dflash_commit_draft_b1_custom_[mode_idx];
            if (cdslot.exec != nullptr && cdslot.block_size == blk) {
                Q4_CHECK(cudaGraphLaunch(cdslot.exec, primary_stream_));
                launched_graph = true;
            }
        } else if (B >= 2u && B <= kEngineDFlash2MaxVerifyBatch &&
                   (blk == 2 || blk == 4 || blk == 8) &&
                   static_cast<int>(B) * blk <= 32) {
            const uint64_t dkey =
                (static_cast<uint64_t>(B) << 16) | (static_cast<uint64_t>(blk) << 4) |
                static_cast<uint64_t>(mode_idx);
            const int b_idx = dflash_batch_bucket_idx(B, blk, !greedy);
            const int blk_idx = dflash_batch_blk_idx(blk);
            DFlashGraphSlot* cdslot_ptr =
                (b_idx >= 0 && blk_idx >= 0)
                    ? &dflash_commit_draft_batch_graphs_[b_idx][blk_idx][mode_idx]
                    : &dflash_draft_ragged_graphs_[dkey];
            DFlashGraphSlot& cdslot = *cdslot_ptr;
            if ((cdslot.exec == nullptr || cdslot.block_size != blk) && !cdslot.failed) {
                if (cdslot.exec) { cudaGraphExecDestroy(cdslot.exec); cdslot.exec = nullptr; }
                if (cdslot.graph) { cudaGraphDestroy(cdslot.graph); cdslot.graph = nullptr; }
                cdslot.block_size = 0;
                Q4_CHECK(cudaStreamSynchronize(primary_stream_));
                Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
                {
                    DFlash2DraftParams dp{};
                    dp.target_embed_tokens = weights_.embed_tokens();
                    dp.target_lm_head = weights_.lm_head();
                    dp.anchor_token_ids = dflash_next_anchor_dev_;
                    dp.kv_slots = dflash_kv_slots_dev_;
                    dp.prefix_lens = dflash_next_prefix_len_dev_;
                    dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
                    dp.batch_size = static_cast<int>(B);
                    dp.block_size = blk;
                    dp.greedy = greedy;
                    dp.temperatures = greedy ? nullptr : dflash_temps_dev_;
                    dp.top_ps = greedy ? nullptr : dflash_top_ps_dev_;
                    dp.selector_uniforms = greedy ? nullptr : dflash_sel_uniforms_dev_;
                    dp.out_draft_tokens = dflash_draft_tokens_dev_;
                    dp.out_cand_ids = greedy ? nullptr : dflash_cand_ids_dev_;
                    dp.out_draft_probs = greedy ? nullptr : dflash_draft_probs_dev_;
                    dp.out_expected_accept = dflash_expected_accept_dev_;
                    dp.num_sms = q4_get_device_sm_count();
                    if (cfg_.enable_dual_stream) {
                        dp.aux_stream = aux_stream_.handle;
                        dp.aux_blas = aux_blas_.handle;
                        dp.fork_event = dflash_aux_fork_evt_.handle;
                        dp.join_event = dflash_aux_join_evt_.handle;
                    }
                    dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
                    if (!greedy) {
                        dflash_scatter_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                            dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                            dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                            static_cast<int>(B), K, static_cast<int>(cfg_.max_resident_states));
                        Q4_CHECK_CUDA_LAUNCH();
                    }
                    const cudaError_t cap_end = cudaStreamEndCapture(primary_stream_, &cdslot.graph);
                    if (cap_end == cudaSuccess && cdslot.graph != nullptr) {
                        const cudaError_t inst = cudaGraphInstantiate(&cdslot.exec, cdslot.graph, 0);
                        cudaGraphDestroy(cdslot.graph);
                        cdslot.graph = nullptr;
                        if (inst == cudaSuccess) {
                            cdslot.block_size = blk;
                        } else {
                            cdslot.failed = true;
                        }
                    } else {
                        cdslot.failed = true;
                    }
                }
            }
            if (cdslot.exec != nullptr && cdslot.block_size == blk) {
                Q4_CHECK(cudaGraphLaunch(cdslot.exec, primary_stream_));
                launched_graph = true;
            }
        }
    }

    if (!launched_graph) {
        const size_t t_dfd =
            __builtin_expect(enable_stage_profile_, 0) ? stage_prof_record_event(primary_stream_) : 0u;
        DFlash2DraftParams dp{};
        dp.target_embed_tokens = weights_.embed_tokens();
        dp.target_lm_head = weights_.lm_head();
        dp.anchor_token_ids = dflash_next_anchor_dev_;
        dp.kv_slots = dflash_kv_slots_dev_;
        dp.prefix_lens = dflash_next_prefix_len_dev_;
        dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
        dp.batch_size = static_cast<int>(B);
        dp.block_size = blk;
        dp.greedy = greedy;
        dp.temperatures = greedy ? nullptr : dflash_temps_dev_;
        dp.top_ps = greedy ? nullptr : dflash_top_ps_dev_;
        dp.selector_uniforms = greedy ? nullptr : dflash_sel_uniforms_dev_;
        dp.out_draft_tokens = dflash_draft_tokens_dev_;
        dp.out_cand_ids = greedy ? nullptr : dflash_cand_ids_dev_;
        dp.out_draft_probs = greedy ? nullptr : dflash_draft_probs_dev_;
        dp.out_expected_accept = dflash_expected_accept_dev_;
        dp.num_sms = q4_get_device_sm_count();
        if (cfg_.enable_dual_stream) {
            dp.aux_stream = aux_stream_.handle;
            dp.aux_blas = aux_blas_.handle;
            dp.fork_event = dflash_aux_fork_evt_.handle;
            dp.join_event = dflash_aux_join_evt_.handle;
        }
        dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
        if (!greedy) {
            dflash_scatter_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                static_cast<int>(B), K, static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK(cudaGetLastError());
        }
        if (__builtin_expect(enable_stage_profile_, 0)) {
            stage_prof_add_span(StageProfileId::DFlashDraft, t_dfd,
                                stage_prof_record_event(primary_stream_));
        }
    }
    return static_cast<int>(B);
#else
    (void)kv_slots;
    (void)prefix_lens;
    (void)kv_valid_starts;
    (void)anchor_tokens;
    (void)block_size;
    (void)greedy;
    (void)host_temperatures;
    (void)host_uniforms;
    (void)host_top_ps;
    return 0;
#endif
}

void Q4Engine::dflash_sync_pending_draft(int32_t* host_out_drafts, int draft_len,
                                          std::span<float> host_out_expected_accept) {
    dflash_wait_precommit_if_needed();
    if (host_out_drafts != nullptr && draft_len > 0 &&
        dflash_draft_tokens_dev_ != nullptr && dflash_draft_tokens_host_ != nullptr) {
        const int max_elems =
            static_cast<int>(std::max<size_t>(1u, dflash_max_batch_size()) * kEngineDFlash2MaxDraftLen);
        const int clamped = std::min(draft_len, max_elems);
        Q4_CHECK(cudaMemcpyAsync(dflash_draft_tokens_host_, dflash_draft_tokens_dev_,
                                 static_cast<size_t>(clamped) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, primary_stream_));
        const size_t lanes = std::min(host_out_expected_accept.size(), dflash_max_batch_size());
        if (lanes > 0) {
            Q4_CHECK(cudaMemcpyAsync(dflash_expected_accept_host_, dflash_expected_accept_dev_,
                                     lanes * sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
        }
        Q4_CHECK(cudaStreamSynchronize(primary_stream_));
        std::copy_n(dflash_draft_tokens_host_, static_cast<size_t>(clamped), host_out_drafts);
        if (lanes > 0) {
            std::copy_n(dflash_expected_accept_host_, lanes, host_out_expected_accept.begin());
        }
    } else {
        Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    }
}

void Q4Engine::dflash_sync_pending_tree_draft(int32_t* host_out_drafts_a,
                                              int32_t* host_out_drafts_b,
                                              int draft_len,
                                              float* host_out_expected_accept) {
    dflash_wait_precommit_if_needed();
    const int clamped = (draft_len > 0)
                            ? std::min(draft_len, static_cast<int>(kEngineDFlash2MaxDraftLen))
                            : 0;
    if (clamped > 0 && host_out_drafts_a != nullptr &&
        dflash_draft_tokens_dev_ != nullptr && dflash_draft_tokens_host_ != nullptr) {
        Q4_CHECK(cudaMemcpyAsync(dflash_draft_tokens_host_, dflash_draft_tokens_dev_,
                                 static_cast<size_t>(clamped) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, primary_stream_));
    }
    if (clamped > 0 && host_out_drafts_b != nullptr &&
        dflash_tree_draft_tokens_b_dev_ != nullptr && dflash_tree_draft_tokens_b_host_ != nullptr) {
        Q4_CHECK(cudaMemcpyAsync(dflash_tree_draft_tokens_b_host_, dflash_tree_draft_tokens_b_dev_,
                                 static_cast<size_t>(clamped) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, primary_stream_));
    }
    const bool copy_confidence = clamped > 0 && host_out_expected_accept != nullptr &&
                                 dflash_expected_accept_host_ != nullptr && dflash_expected_accept_dev_ != nullptr;
    if (copy_confidence) {
        Q4_CHECK(cudaMemcpyAsync(dflash_expected_accept_host_, dflash_expected_accept_dev_,
                                 sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
    }
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    if (clamped <= 0) return;
    if (copy_confidence) *host_out_expected_accept = dflash_expected_accept_host_[0];
    if (host_out_drafts_a != nullptr && dflash_draft_tokens_host_ != nullptr) {
        std::copy_n(dflash_draft_tokens_host_, static_cast<size_t>(clamped), host_out_drafts_a);
    }
    if (host_out_drafts_b != nullptr && dflash_tree_draft_tokens_b_host_ != nullptr) {
        std::copy_n(dflash_tree_draft_tokens_b_host_, static_cast<size_t>(clamped), host_out_drafts_b);
    }
}

void Q4Engine::dflash_draft_initial_tree_b1(int kv_slot,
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
                                            float top_p,
                                            float* host_out_expected_accept,
                                            std::array<float, 3>* host_out_router_metrics) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!dflash_tree_b1_supported()) {
        throw std::runtime_error("dflash_draft_initial_tree_b1: DFlash2 tree not supported");
    }
    // 普通逐词生成回退后的探测会读取在预提交流上写入的最后一个 KV 行；
    // 草稿读取环形缓冲区前先等待预提交完成。
    dflash_wait_precommit_if_needed();
    const int blk = std::clamp(block_size, 2, 4);
    const int K = blk - 1;
    Q4_CHECK(cudaMemcpyAsync(dflash_tree_draft_kv_slot_dev_, &kv_slot, sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_tree_winning_slot_dev_, &kv_slot, sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_next_prefix_len_dev_, &prefix_len, sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_kv_valid_starts_dev_, &kv_valid_start, sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_next_anchor_dev_, &anchor_token, sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    if (!greedy) {
        Q4_CHECK(cudaMemcpyAsync(dflash_temps_dev_, &temperature, sizeof(float),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_top_ps_dev_, &top_p, sizeof(float),
                                 cudaMemcpyHostToDevice, primary_stream_));
        if (host_uniforms_a != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(dflash_sel_uniforms_dev_, host_uniforms_a,
                                     static_cast<size_t>(K) * sizeof(double),
                                     cudaMemcpyHostToDevice, primary_stream_));
        }
        if (host_uniforms_b != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(dflash_tree_sel_uniforms_b_dev_, host_uniforms_b,
                                     static_cast<size_t>(K) * sizeof(double),
                                     cudaMemcpyHostToDevice, primary_stream_));
        }
    }

    const int mode_idx = greedy ? 0 : 1;
    const DFlashGraphSlot& dslot = dflash_tree_draft_b1_graphs_[mode_idx];
    if (!enable_stage_profile_ && cfg_.enable_cuda_graphs && dflash_precommit_enabled_ &&
        blk == 4 && dslot.exec != nullptr && dslot.block_size == 4) {
        Q4_CHECK(cudaGraphLaunch(dslot.exec, primary_stream_));
    } else {
        DFlash2DraftParams dp{};
        dp.target_embed_tokens = weights_.embed_tokens();
        dp.target_lm_head = weights_.lm_head();
        dp.anchor_token_ids = dflash_next_anchor_dev_;
        dp.kv_slots = dflash_tree_draft_kv_slot_dev_;
        dp.prefix_lens = dflash_next_prefix_len_dev_;
        dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
        dp.batch_size = 1;
        dp.block_size = blk;
        dp.greedy = greedy;
        dp.temperatures = greedy ? nullptr : dflash_temps_dev_;
        dp.top_ps = greedy ? nullptr : dflash_top_ps_dev_;
        dp.selector_uniforms = greedy ? nullptr : dflash_sel_uniforms_dev_;
        dp.selector_uniforms_b = greedy ? nullptr : dflash_tree_sel_uniforms_b_dev_;
        dp.out_draft_tokens = dflash_draft_tokens_dev_;
        dp.out_draft_tokens_b = dflash_tree_draft_tokens_b_dev_;
        dp.out_cand_ids = greedy ? nullptr : dflash_cand_ids_dev_;
        dp.out_draft_probs = greedy ? nullptr : dflash_draft_probs_dev_;
        dp.out_draft_probs_b = greedy ? nullptr : dflash_tree_draft_probs_b_dev_;
        dp.out_expected_accept = dflash_expected_accept_dev_;
        dp.out_router_metrics = dflash_router3_metrics_dev_;
        dp.num_sms = q4_get_device_sm_count();
        if (cfg_.enable_dual_stream) {
            dp.aux_stream = aux_stream_.handle;
            dp.aux_blas = aux_blas_.handle;
            dp.fork_event = dflash_aux_fork_evt_.handle;
            dp.join_event = dflash_aux_join_evt_.handle;
        }
        dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
        if (!greedy) {
            dflash_scatter_tree_slot_draft_dist_kernel<<<1, 64, 0, primary_stream_>>>(
                dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_tree_draft_probs_b_dev_,
                dflash_tree_winning_slot_dev_,
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                dflash_tree_slot_draft_probs_b_dev_,
                K, static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK(cudaGetLastError());
        }
        if (dflash_router3_metrics_host_ != nullptr && dflash_router3_metrics_dev_ != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(dflash_router3_metrics_host_, dflash_router3_metrics_dev_,
                                     3u * sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
        }
    }
    dflash_router3_draft_done_evt_.record(primary_stream_);

    if (host_out_drafts_a != nullptr || host_out_drafts_b != nullptr ||
        host_out_expected_accept != nullptr || host_out_router_metrics != nullptr) {
        if (host_out_drafts_a != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(dflash_draft_tokens_host_, dflash_draft_tokens_dev_,
                                     static_cast<size_t>(K) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
        }
        if (host_out_drafts_b != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(dflash_tree_draft_tokens_b_host_, dflash_tree_draft_tokens_b_dev_,
                                     static_cast<size_t>(K) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
        }
        if (host_out_expected_accept != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(dflash_expected_accept_host_, dflash_expected_accept_dev_,
                                     sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
        }
        Q4_CHECK(cudaStreamSynchronize(primary_stream_));
        if (host_out_drafts_a != nullptr) {
            std::copy_n(dflash_draft_tokens_host_, static_cast<size_t>(K), host_out_drafts_a);
        }
        if (host_out_drafts_b != nullptr) {
            std::copy_n(dflash_tree_draft_tokens_b_host_, static_cast<size_t>(K), host_out_drafts_b);
        }
        if (host_out_expected_accept != nullptr) {
            *host_out_expected_accept = dflash_expected_accept_host_[0];
        }
        if (host_out_router_metrics != nullptr && dflash_router3_metrics_host_ != nullptr) {
            (*host_out_router_metrics)[0] = dflash_router3_metrics_host_[0];
            (*host_out_router_metrics)[1] = dflash_router3_metrics_host_[1];
            (*host_out_router_metrics)[2] = dflash_router3_metrics_host_[2];
        }
    }
#else
    (void)kv_slot; (void)prefix_len; (void)kv_valid_start; (void)anchor_token;
    (void)block_size; (void)greedy; (void)temperature; (void)host_uniforms_a;
    (void)host_uniforms_b; (void)host_out_drafts_a; (void)host_out_drafts_b;
    (void)top_p; (void)host_out_expected_accept; (void)host_out_router_metrics;
#endif
}

namespace {

inline int dflash_vis_tier_for(int max_vis) noexcept {
    if (max_vis <= 512) return 0;
    if (max_vis <= 4096) return 1;
    return 2;
}

inline int dflash_vis_cap_for_tier(int vis_tier) noexcept {
    if (vis_tier <= 0) return 512;
    if (vis_tier == 1) return 4096;
    return static_cast<int>(kMaxLength / 4u);
}

inline int dflash_capture_topk_bucket(int top_k) noexcept {
    if (top_k <= 20) return 20;
    if (top_k <= 32) return 32;
    return 64;
}

struct ScopedDFlashGdnModeGuard {
    int& mode_ref;
    int prev;
    ScopedDFlashGdnModeGuard(int& m, int next_mode) noexcept : mode_ref(m), prev(m) {
        mode_ref = next_mode;
    }
    ~ScopedDFlashGdnModeGuard() noexcept { mode_ref = prev; }
};

struct ScopedDFlashPrecommitGuard {
    bool& active_ref;
    int& b_ref;
    int& blk_ref;
    bool prev_active;
    int prev_b;
    int prev_blk;
    ScopedDFlashPrecommitGuard(bool& active, int& b_out, int& blk_out,
                               bool enable, int b, int blk) noexcept
        : active_ref(active), b_ref(b_out), blk_ref(blk_out),
          prev_active(active), prev_b(b_out), prev_blk(blk_out) {
        active_ref = enable;
        b_ref = enable ? b : 0;
        blk_ref = enable ? blk : 0;
    }
    ~ScopedDFlashPrecommitGuard() noexcept {
        active_ref = prev_active;
        b_ref = prev_b;
        blk_ref = prev_blk;
    }
};

struct ScopedDFlashRaggedGuard {
    bool& verify_flag_ref;
    bool& precommit_flag_ref;
    int& precommit_m_ref;
    bool prev_verify;
    bool prev_precommit;
    int prev_m;
    ScopedDFlashRaggedGuard(bool& vflag, bool& pflag, int& pm,
                            bool enable, int total_m) noexcept
        : verify_flag_ref(vflag), precommit_flag_ref(pflag), precommit_m_ref(pm),
          prev_verify(vflag), prev_precommit(pflag), prev_m(pm) {
        verify_flag_ref = enable;
        precommit_flag_ref = enable;
        precommit_m_ref = enable ? total_m : 0;
    }
    ~ScopedDFlashRaggedGuard() noexcept {
        verify_flag_ref = prev_verify;
        precommit_flag_ref = prev_precommit;
        precommit_m_ref = prev_m;
    }
};

inline uint64_t dflash_ragged_graph_key(size_t batch_size,
                                        int total_tokens,
                                        int vis_tier,
                                        bool is_stochastic,
                                        int top_k_bucket) noexcept {
    const uint64_t b = static_cast<uint64_t>(batch_size & 0xFFu);
    const uint64_t m = static_cast<uint64_t>(total_tokens & 0xFFFF);
    const uint64_t vt = static_cast<uint64_t>(vis_tier & 0xFu);
    const uint64_t st = is_stochastic ? 1ull : 0ull;
    const uint64_t tk = static_cast<uint64_t>(top_k_bucket & 0xFF);
    return (b << 40) | (m << 24) | (vt << 16) | (st << 12) | tk;
}

} // namespace

void Q4Engine::prewarm_dflash_b1_graphs() {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!cfg_.enable_cuda_graphs || !dflash_runtime_ready()) return;
    const int cfg_blk = static_cast<int>(dflash_block_size());
    if (cfg_blk >= 2 && cfg_blk <= static_cast<int>(kEngineDFlash2MaxBlockSize)) {
        (void)ensure_dflash_b1_graphs_captured(cfg_blk, /*is_stochastic=*/false, 0, /*vis_tier=*/0);
        (void)ensure_dflash_b1_graphs_captured(cfg_blk, /*is_stochastic=*/true, 20, /*vis_tier=*/0);
    }
    if (cfg_blk != 4) {
        (void)ensure_dflash_b1_graphs_captured(4, /*is_stochastic=*/false, 0, /*vis_tier=*/0);
        (void)ensure_dflash_b1_graphs_captured(4, /*is_stochastic=*/true, 20, /*vis_tier=*/0);
    }
    if (dflash_tree_b1_supported()) {
        if (dflash_tree_mode_ != 0) {
            (void)ensure_dflash_tree_b1_graphs_captured(4, /*is_stochastic=*/false, 0, /*vis_tier=*/0);
            (void)ensure_dflash_tree_b1_graphs_captured(4, /*is_stochastic=*/true, 20, /*vis_tier=*/0);
        }
    }
#endif
}

bool Q4Engine::dflash_b1_graphs_ready(int block_size, bool is_stochastic, int top_k, int vis_tier) const noexcept {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!cfg_.enable_cuda_graphs || !dflash_runtime_ready()) return false;
    if (block_size < 2 || block_size > static_cast<int>(kEngineDFlash2MaxBlockSize)) return false;
    const int vtier = std::clamp(vis_tier, 0, static_cast<int>(kDFlashVisTiers) - 1);
    const int btier = dflash_blk_tier_for(block_size);
    const int mode_idx = is_stochastic ? 1 : 0;
    const DFlashGraphSlot& vslot = (btier >= 0)
                                       ? dflash_verify_b1_graphs_[btier][vtier][mode_idx]
                                       : dflash_verify_b1_custom_[mode_idx];
    const DFlashGraphSlot& cdslot = (btier >= 0)
                                        ? dflash_commit_draft_b1_graphs_[btier][mode_idx]
                                        : dflash_commit_draft_b1_custom_[mode_idx];
    if (vslot.failed || vslot.exec == nullptr || vslot.block_size != block_size) return false;
    if (is_stochastic && (top_k < 1 || top_k > 64 || vslot.topk_k < top_k)) return false;
    if (cdslot.failed || cdslot.exec == nullptr || cdslot.block_size != block_size) return false;
    return true;
#else
    (void)block_size;
    (void)is_stochastic;
    (void)top_k;
    (void)vis_tier;
    return false;
#endif
}

bool Q4Engine::dflash_tree_b1_graphs_ready(int block_size,
                                           bool is_stochastic,
                                           int top_k,
                                           int vis_tier) const noexcept {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!cfg_.enable_cuda_graphs || !dflash_tree_b1_supported() || block_size != 4) return false;
    const int vtier = std::clamp(vis_tier, 0, static_cast<int>(kDFlashVisTiers) - 1);
    const int mode_idx = is_stochastic ? 1 : 0;
    const DFlashGraphSlot& vslot = dflash_tree_verify_b1_graphs_[vtier][mode_idx];
    const DFlashGraphSlot& dslot = dflash_tree_draft_b1_graphs_[mode_idx];
    if (vslot.failed || vslot.exec == nullptr || vslot.block_size != 4) return false;
    if (is_stochastic && (top_k < 1 || top_k > 64 || vslot.topk_k < top_k)) return false;
    if (dslot.failed || dslot.exec == nullptr || dslot.block_size != 4) return false;
    return true;
#else
    (void)block_size;
    (void)is_stochastic;
    (void)top_k;
    (void)vis_tier;
    return false;
#endif
}

bool Q4Engine::dflash_router3_b1_graphs_ready(bool is_stochastic,
                                              int top_k,
                                              int vis_tier) const noexcept {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!cfg_.enable_cuda_graphs || !dflash_tree_b1_supported()) {
        return false;
    }
    return dflash_b1_graphs_ready(4, is_stochastic, top_k, vis_tier) &&
           dflash_tree_b1_graphs_ready(4, is_stochastic, top_k, vis_tier);
#else
    (void)is_stochastic;
    (void)top_k;
    (void)vis_tier;
    return false;
#endif
}

std::array<float, 3> Q4Engine::dflash_sync_router3_metrics() {
#ifdef Q4_ENGINE_HAS_DFLASH2
    // Poll the blk=4 draft graph to avoid a blocking event sleep and wakeup.
    bool done = false;
    for (int spin = 0; spin < 250000; ++spin) {
        const cudaError_t q = cudaEventQuery(dflash_router3_draft_done_evt_.handle);
        if (q == cudaSuccess) {
            done = true;
            break;
        }
        if (q != cudaErrorNotReady) {
            Q4_CHECK(q);
            done = true;
            break;
        }
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
    if (!done) {
        Q4_CHECK(cudaEventSynchronize(dflash_router3_draft_done_evt_.handle));
    }
    if (dflash_router3_metrics_host_ != nullptr) {
        return {dflash_router3_metrics_host_[0],
                dflash_router3_metrics_host_[1],
                dflash_router3_metrics_host_[2]};
    }
#endif
    return {0.0f, 0.0f, 0.0f};
}

bool Q4Engine::ensure_dflash_b1_graphs_captured(int block_size, bool is_stochastic, int top_k, int vis_tier) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!cfg_.enable_cuda_graphs || !dflash_runtime_ready()) return false;
    if (block_size < 2 || block_size > static_cast<int>(kEngineDFlash2MaxBlockSize)) return false;
    bool did_capture = false;
    const int K = block_size - 1;
    const int snap_base = static_cast<int>(dflash_snap_base());
    const int snap_stride = static_cast<int>(spec_snapshot_stride());
    const int32_t dummy_slot = static_cast<int32_t>(mtp_b1_dummy_slot());
    const int vtier = std::clamp(vis_tier, 0, static_cast<int>(kDFlashVisTiers) - 1);
    const int cap_max_vis = dflash_vis_cap_for_tier(vtier);
    const int btier = dflash_blk_tier_for(block_size);
    const int mode_idx = is_stochastic ? 1 : 0;
    const bool use_gpu_ple = weights_.ple_table_on_gpu() && (ple_hash_consts_dev_ != nullptr);
    const int gdn_mode =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
        (gdn_ssm_slot_map_dev_ != nullptr)
            ? ((dflash_configured_gdn_mode_ >= 2 || block_size >= 4) ? dflash_configured_gdn_mode_ : 0)
            : 0;
#else
        0;
#endif

    DFlashGraphSlot& vslot = (btier >= 0)
                                 ? dflash_verify_b1_graphs_[btier][vtier][mode_idx]
                                 : dflash_verify_b1_custom_[mode_idx];
    DFlashGraphSlot& cdslot = (btier >= 0)
                                  ? dflash_commit_draft_b1_graphs_[btier][mode_idx]
                                  : dflash_commit_draft_b1_custom_[mode_idx];

    auto init_dummy_verify_io = [&]() {
        did_capture = true;
        DFlash2B1VerifyMetaSlab dm{};
        dm.anchor_tok = 0;
        dm.state_index = dummy_slot;
        dm.start_pos = 0;
        dm.kv_valid_start = 0;
        dm.seq_len = block_size;
        dm.total_tokens = block_size;
        dm.draft_len = K;
        dm.temperature = is_stochastic ? 1.0f : 0.0f;
        dm.top_p = 1.0f;
        dm.has_initial_state = 1u;
        dm.use_inline_drafts = 1u;
        for (int t = 0; t < block_size; ++t) {
            dm.positions[t] = static_cast<int64_t>(t);
            dm.positions_i32[t] = t;
            dm.visible_blocks[t] = 0;
        }
        std::memcpy(dflash_b1_meta_host_, &dm, sizeof(DFlash2B1VerifyMetaSlab));
        Q4_CHECK(cudaMemcpyAsync(dflash_b1_meta_dev_, dflash_b1_meta_host_,
                                 sizeof(DFlash2B1VerifyMetaSlab),
                                 cudaMemcpyHostToDevice, primary_stream_));
        // 将 0 号通道页表清为 -1，确保占位录制绝不会引用任何活跃的 QSA 页。
        Q4_CHECK(cudaMemsetAsync(dflash_io_block_table_, 0xFF,
                                 SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t),
                                 primary_stream_));
        dflash_page_rows_[0] = DFlashPageRow::Empty;
        const int32_t zero_i32 = 0;
        const int32_t one_i32 = 1;
        const float one_f = 1.0f;
        Q4_CHECK(cudaMemcpyAsync(dflash_kv_slots_dev_, &zero_i32, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_kv_valid_starts_dev_, &zero_i32, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_verify_start_pos_dev_, &zero_i32, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_commit_count_dev_, &one_i32, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_accepted_dev_, &zero_i32, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_next_prefix_len_dev_, &one_i32, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_next_anchor_dev_, &zero_i32, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_top_ps_dev_, &one_f, sizeof(float),
                                 cudaMemcpyHostToDevice, primary_stream_));
        if (!use_gpu_ple) {
            dflash_prepare_b1_verify_kernel<false><<<1, 256, 0, primary_stream_>>>(
                dflash_b1_meta_dev_, dflash_draft_tokens_dev_,
                dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
                dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
                dflash_sel_uniforms_dev_, dflash_tree_draft_kv_slot_dev_,
                dflash_tree_winning_slot_dev_, dflash_tree_sel_uniforms_b_dev_,
                nullptr, nullptr, nullptr);
            Q4_CHECK_CUDA_LAUNCH();
        }
    };

    // 1. Capture B=1 Verify Graph (greedy or stochastic topk, tiered by blk x vis_tier).
    const bool want_capture_verify = !vslot.failed && (
        vslot.exec == nullptr ||
        vslot.block_size != block_size ||
        (is_stochastic && vslot.topk_k < top_k));
    if (want_capture_verify && (!is_stochastic || (top_k >= 1 && top_k <= 64))) {
        if (vslot.exec) { cudaGraphExecDestroy(vslot.exec); vslot.exec = nullptr; }
        if (vslot.graph) { cudaGraphDestroy(vslot.graph); vslot.graph = nullptr; }
        vslot.topk_vals = nullptr;
        vslot.topk_ids = nullptr;
        vslot.topk_k = 0;
        vslot.block_size = 0;

        init_dummy_verify_io();
        dflash_wait_precommit_if_needed();
        Q4_CHECK(cudaStreamSynchronize(primary_stream_));

        auto cap_scope = arena_.scope();
        const int cap_k = is_stochastic ? dflash_capture_topk_bucket(top_k) : 0;
        float* cap_topk_vals = is_stochastic
            ? arena_.alloc<float>(static_cast<size_t>(block_size) * static_cast<size_t>(cap_k))
            : nullptr;
        int32_t* cap_topk_ids = is_stochastic
            ? arena_.alloc<int32_t>(static_cast<size_t>(block_size) * static_cast<size_t>(cap_k))
            : nullptr;

        Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
        {
            if (use_gpu_ple) {
                dflash_prepare_b1_verify_kernel<true><<<1, 256, 0, primary_stream_>>>(
                    dflash_b1_meta_dev_, dflash_draft_tokens_dev_,
                    dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                    dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                    dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                    dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
                    dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
                    dflash_sel_uniforms_dev_, dflash_tree_draft_kv_slot_dev_,
                    dflash_tree_winning_slot_dev_, dflash_tree_sel_uniforms_b_dev_,
                    ple_hash_consts_dev_, weights_.ple_table_gpu(), weights_.ple_staging().device_raw());
                Q4_CHECK_CUDA_LAUNCH();
            }

            EngineForwardInputs cap_in{};
            cap_in.token_ids = dflash_io_token_ids_;
            cap_in.positions = dflash_io_positions_;
            cap_in.positions_i32 = dflash_io_positions_i32_;
            cap_in.seq_ids = dflash_io_seq_ids_;
            cap_in.state_indices = dflash_io_state_indices_;
            cap_in.cu_seqlens_q = dflash_io_cu_seqlens_q_;
            cap_in.seq_lens = dflash_io_seq_lens_;
            cap_in.visible_blocks = dflash_io_visible_blocks_;
            cap_in.block_table = dflash_io_block_table_;
            cap_in.has_initial_states = dflash_io_has_initial_states_;
            cap_in.num_seqs = 1;
            cap_in.total_tokens = block_size;
            cap_in.max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
            cap_in.max_visible_blocks = cap_max_vis;
            cap_in.sampling.greedy = !is_stochastic;

            EngineForwardOutputs cap_out{};
            cap_out.out_token_ids = is_stochastic ? nullptr : dflash_verify_out_tokens_;
            cap_out.out_topk_vals = cap_topk_vals;
            cap_out.out_topk_ids = cap_topk_ids;
            cap_out.topk_k = cap_k;
            cap_out.out_dflash_aux = dflash_verify_aux_buf_;
            cap_out.dflash_aux_row_offset = 0;
            cap_out.all_token_outputs = true;

            const bool use_precommit = dflash_precommit_enabled_;
            {
                ScopedDFlashGdnModeGuard gdn_guard(dflash_gdn_verify_mode_, gdn_mode);
                ScopedDFlashPrecommitGuard pc_guard(
                    dflash_precommit_active_, dflash_precommit_batch_size_, dflash_precommit_block_size_,
                    use_precommit, 1, block_size);
                run_forward_impl(cap_in, cap_out, /*is_decode=*/true,
                                 /*in_graph_capture=*/true, snap_base);
            }

            if (!is_stochastic) {
                dflash_verify_greedy_kernel<<<1, 32, 0, primary_stream_>>>(
                    dflash_io_draft_tokens_, dflash_verify_out_tokens_,
                    1, K, 1, dflash_verify_start_pos_dev_,
                    dflash_verify_result_dev_, dflash_commit_count_dev_,
                    dflash_accepted_dev_, dflash_next_anchor_dev_, dflash_next_prefix_len_dev_);
                Q4_CHECK_CUDA_LAUNCH();
            } else {
                dflash_gather_slot_draft_dist_kernel<<<1, 128, 0, primary_stream_>>>(
                    dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                    dflash_io_state_indices_,
                    dflash_cand_ids_dev_, dflash_draft_probs_dev_,
                    1, K, static_cast<int>(cfg_.max_resident_states));
                Q4_CHECK_CUDA_LAUNCH();
                dflash_verify_stochastic_from_topk_kernel<false><<<1, block_size * 32, 0, primary_stream_>>>(
                    cap_topk_vals, cap_topk_ids, dflash_io_draft_tokens_,
                    dflash_cand_ids_dev_, dflash_draft_probs_dev_, nullptr, 0,
                    samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                    samp_u_accept_dev_, samp_u_sample_dev_,
                    1, K, cap_k, 1, dflash_verify_start_pos_dev_,
                    dflash_verify_result_dev_, dflash_commit_count_dev_,
                    dflash_accepted_dev_, dflash_next_anchor_dev_, dflash_next_prefix_len_dev_);
                Q4_CHECK_CUDA_LAUNCH();
            }
            const bool overlap_rollback = dflash_overlap_rollback_enabled_for_batch(1);
            if (!overlap_rollback) {
                launch_dflash_verify_rollback_impl(
                    dflash_io_state_indices_, nullptr, 1, K, snap_base, snap_stride,
                    gdn_mode, block_size);
            }
            if (use_precommit && dflash_precommit_in_flight_) {
                Q4_CHECK(cudaStreamWaitEvent(primary_stream_, dflash_precommit_join_evt_.handle, 0));
                dflash_precommit_in_flight_ = false;
                dflash_model_->scatter_precomputed_kv_device(
                    1, block_size, dflash_commit_count_dev_, dflash_kv_slots_dev_,
                    dflash_verify_start_pos_dev_, primary_stream_);
            }
            Q4_CHECK(cudaMemcpyAsync(dflash_prev_expected_accept_host_, dflash_expected_accept_dev_,
                                     dflash_verify_snapshot_bytes(1u),
                                     cudaMemcpyDeviceToHost, primary_stream_));

            const cudaError_t cap_end = cudaStreamEndCapture(primary_stream_, &vslot.graph);
            if (cap_end == cudaSuccess && vslot.graph != nullptr) {
                const cudaError_t inst = cudaGraphInstantiate(&vslot.exec, vslot.graph, 0);
                cudaGraphDestroy(vslot.graph);
                vslot.graph = nullptr;
                if (inst == cudaSuccess) {
                    vslot.topk_vals = cap_topk_vals;
                    vslot.topk_ids = cap_topk_ids;
                    vslot.topk_k = cap_k;
                    vslot.block_size = block_size;
                    vslot.deferred_rollback = overlap_rollback;
                } else {
                    vslot.failed = true;
                }
            } else {
                vslot.failed = true;
            }
        }
    }

    // 2. Capture B=1 Commit + Next-Draft Graph (greedy or stochastic, keyed by blk).
    if (!cdslot.failed && (cdslot.exec == nullptr || cdslot.block_size != block_size)) {
        if (cdslot.exec) { cudaGraphExecDestroy(cdslot.exec); cdslot.exec = nullptr; }
        if (cdslot.graph) { cudaGraphDestroy(cdslot.graph); cdslot.graph = nullptr; }
        cdslot.block_size = 0;

        init_dummy_verify_io();
        dflash_wait_precommit_if_needed();
        Q4_CHECK(cudaStreamSynchronize(primary_stream_));
        Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
        {
            if (!dflash_precommit_enabled_) {
                dflash_model_->commit_context_kv_device(
                    dflash_verify_aux_buf_, block_size,
                    dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                    primary_blas_.handle, primary_stream_);
            }
            DFlash2DraftParams dp{};
            dp.target_embed_tokens = weights_.embed_tokens();
            dp.target_lm_head = weights_.lm_head();
            dp.anchor_token_ids = dflash_next_anchor_dev_;
            dp.kv_slots = dflash_kv_slots_dev_;
            dp.prefix_lens = dflash_next_prefix_len_dev_;
            dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
            dp.batch_size = 1;
            dp.block_size = block_size;
            dp.greedy = !is_stochastic;
            dp.temperatures = is_stochastic ? dflash_temps_dev_ : nullptr;
            dp.top_ps = is_stochastic ? dflash_top_ps_dev_ : nullptr;
            dp.selector_uniforms = is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
            dp.out_draft_tokens = dflash_draft_tokens_dev_;
            dp.out_cand_ids = is_stochastic ? dflash_cand_ids_dev_ : nullptr;
            dp.out_draft_probs = is_stochastic ? dflash_draft_probs_dev_ : nullptr;
            dp.out_expected_accept = dflash_expected_accept_dev_;
            dp.num_sms = q4_get_device_sm_count();
            if (cfg_.enable_dual_stream) {
                dp.aux_stream = aux_stream_.handle;
                dp.aux_blas = aux_blas_.handle;
                dp.fork_event = dflash_aux_fork_evt_.handle;
                dp.join_event = dflash_aux_join_evt_.handle;
            }
            dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
            if (is_stochastic) {
                dflash_scatter_slot_draft_dist_kernel<<<1, 128, 0, primary_stream_>>>(
                    dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                    dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                    1, K, static_cast<int>(cfg_.max_resident_states));
                Q4_CHECK_CUDA_LAUNCH();
            }
            const cudaError_t cap_end = cudaStreamEndCapture(primary_stream_, &cdslot.graph);
            if (cap_end == cudaSuccess && cdslot.graph != nullptr) {
                const cudaError_t inst = cudaGraphInstantiate(&cdslot.exec, cdslot.graph, 0);
                cudaGraphDestroy(cdslot.graph);
                cdslot.graph = nullptr;
                if (inst == cudaSuccess) {
                    cdslot.block_size = block_size;
                } else {
                    cdslot.failed = true;
                }
            } else {
                cdslot.failed = true;
            }
        }
    }
    return did_capture;
#else
    (void)block_size;
    (void)is_stochastic;
    (void)top_k;
    (void)vis_tier;
    return false;
#endif
}

bool Q4Engine::ensure_dflash_batch_graphs_captured(size_t bucket_b,
                                                   int block_size,
                                                   bool is_stochastic,
                                                   int top_k,
                                                   int vis_tier) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!cfg_.enable_cuda_graphs || !dflash_runtime_ready()) return false;
    const int batch_idx = dflash_batch_bucket_idx(bucket_b, block_size, is_stochastic);
    const int blk_idx = dflash_batch_blk_idx(block_size);
    if (batch_idx < 0 || blk_idx < 0 || bucket_b > dflash_max_batch_size()) {
        return false;
    }
    if (bucket_b > 2u && block_size == 8) {
        return false;
    }
    if (is_stochastic &&
        (top_k < 1 || top_k > 64 || static_cast<int>(bucket_b) * block_size > kLmHeadMaxBatchM)) {
        return false;
    }
    const int vtier = std::clamp(vis_tier, 0, static_cast<int>(kDFlashVisTiers) - 1);
    const int cap_max_vis = dflash_vis_cap_for_tier(vtier);
    const int mode_idx = is_stochastic ? 1 : 0;
    const int B = static_cast<int>(bucket_b);
    const int K = block_size - 1;
    const int M = B * block_size;
    const int snap_base = static_cast<int>(dflash_snap_base());
    const int snap_stride = static_cast<int>(spec_snapshot_stride());
    const int32_t dummy_slot = static_cast<int32_t>(mtp_b1_dummy_slot());
    const bool use_gpu_ple = weights_.ple_table_on_gpu() && (ple_hash_consts_dev_ != nullptr);
    const int gdn_mode =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
        (gdn_ssm_slot_map_dev_ != nullptr)
            ? ((dflash_configured_gdn_mode_ >= 2 || block_size >= 4) ? dflash_configured_gdn_mode_ : 0)
            : 0;
#else
        0;
#endif

    DFlashGraphSlot& vslot =
        dflash_verify_batch_graphs_[batch_idx][blk_idx][vtier][mode_idx];
    DFlashGraphSlot& cdslot =
        dflash_commit_draft_batch_graphs_[batch_idx][blk_idx][mode_idx];
    const bool want_capture = !vslot.failed && (
        vslot.exec == nullptr ||
        vslot.block_size != block_size ||
        (is_stochastic && vslot.topk_k < top_k));
    const bool want_draft_capture = !cdslot.failed && (
        cdslot.exec == nullptr || cdslot.block_size != block_size);
    if (!want_capture && !want_draft_capture) {
        return false;
    }

    DFlash2BatchVerifyMetaSlab dm{};
    dm.batch_size = B;
    dm.active_batch_size = 0;
    dm.block_size = block_size;
    dm.draft_len = K;
    dm.src_draft_stride = 0;
    dm.is_stochastic = is_stochastic ? 1 : 0;
    for (int b = 0; b < B; ++b) {
        dm.anchor_tok[b] = 0;
        dm.ple_prior[b][0] = q4::PleTable::initial[0];
        dm.ple_prior[b][1] = q4::PleTable::initial[1];
        dm.state_index[b] = dummy_slot;
        dm.kv_slot[b] = -1;
        dm.start_pos[b] = 0;
        dm.kv_valid_start[b] = 64;
        dm.seq_len[b] = block_size;
        dm.src_draft_lane[b] = -1;
        dm.temperature[b] = is_stochastic ? 1.0f : 0.0f;
        dm.top_k[b] = is_stochastic ? top_k : 1;
        dm.top_p[b] = 1.0f;
        dm.has_initial_state[b] = 1u;
        dm.is_active[b] = 0u;
    }
    for (int i = 0; i < B * K; ++i) {
        dm.u_accept[i] = 0.5;
        dm.next_selector_uniforms[i] = 0.5;
    }
    for (int i = 0; i < M; ++i) {
        dm.u_sample[i] = 0.5;
    }
    std::memcpy(dflash_batch_meta_host_, &dm, sizeof(DFlash2BatchVerifyMetaSlab));
    Q4_CHECK(cudaMemcpyAsync(dflash_batch_meta_dev_, dflash_batch_meta_host_,
                             sizeof(DFlash2BatchVerifyMetaSlab),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemsetAsync(dflash_io_block_table_, 0xFF,
                             bucket_b * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t),
                             primary_stream_));
    for (size_t b = 0; b < bucket_b; ++b) {
        dflash_page_rows_[b] = DFlashPageRow::Empty;
    }
    if (!use_gpu_ple) {
        dflash_prepare_batch_verify_kernel<false><<<1, 256, 0, primary_stream_>>>(
            dflash_batch_meta_dev_, dflash_draft_tokens_dev_,
            dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
            dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
            dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
            dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
            dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
            samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
            samp_u_accept_dev_, samp_u_sample_dev_, dflash_sel_uniforms_dev_,
            nullptr, nullptr, nullptr);
        Q4_CHECK_CUDA_LAUNCH();
    }
    Q4_CHECK(cudaMemsetAsync(dflash_next_anchor_dev_, 0, bucket_b * sizeof(int32_t), primary_stream_));
    std::array<int32_t, kEngineDFlash2MaxVerifyBatch> safe_plen{};
    safe_plen.fill(1);
    Q4_CHECK(cudaMemcpyAsync(dflash_next_prefix_len_dev_, safe_plen.data(),
                             bucket_b * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    dflash_wait_precommit_if_needed();
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));

    if (want_capture) {
    if (vslot.exec) { cudaGraphExecDestroy(vslot.exec); vslot.exec = nullptr; }
    if (vslot.graph) { cudaGraphDestroy(vslot.graph); vslot.graph = nullptr; }
    vslot.topk_vals = nullptr;
    vslot.topk_ids = nullptr;
    vslot.topk_k = 0;
    vslot.block_size = 0;

    auto cap_scope = arena_.scope();
    const int cap_k = is_stochastic ? dflash_capture_topk_bucket(top_k) : 0;
    float* cap_topk_vals = is_stochastic
        ? arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(cap_k))
        : nullptr;
    int32_t* cap_topk_ids = is_stochastic
        ? arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(cap_k))
        : nullptr;

    Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
    {
        if (use_gpu_ple) {
            dflash_prepare_batch_verify_kernel<true><<<1, 256, 0, primary_stream_>>>(
                dflash_batch_meta_dev_, dflash_draft_tokens_dev_,
                dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
                dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_, dflash_sel_uniforms_dev_,
                ple_hash_consts_dev_, weights_.ple_table_gpu(), weights_.ple_staging().device_raw());
            Q4_CHECK_CUDA_LAUNCH();
        }

        EngineForwardInputs cap_in{};
        cap_in.token_ids = dflash_io_token_ids_;
        cap_in.positions = dflash_io_positions_;
        cap_in.positions_i32 = dflash_io_positions_i32_;
        cap_in.seq_ids = dflash_io_seq_ids_;
        cap_in.state_indices = dflash_io_state_indices_;
        cap_in.cu_seqlens_q = dflash_io_cu_seqlens_q_;
        cap_in.seq_lens = dflash_io_seq_lens_;
        cap_in.visible_blocks = dflash_io_visible_blocks_;
        cap_in.block_table = dflash_io_block_table_;
        cap_in.has_initial_states = dflash_io_has_initial_states_;
        cap_in.num_seqs = B;
        cap_in.total_tokens = M;
        cap_in.max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
        cap_in.max_visible_blocks = cap_max_vis;
        cap_in.sampling.greedy = !is_stochastic;

        EngineForwardOutputs cap_out{};
        cap_out.out_token_ids = is_stochastic ? nullptr : dflash_verify_out_tokens_;
        cap_out.out_topk_vals = cap_topk_vals;
        cap_out.out_topk_ids = cap_topk_ids;
        cap_out.topk_k = cap_k;
        cap_out.out_dflash_aux = dflash_verify_aux_buf_;
        cap_out.dflash_aux_row_offset = 0;
        cap_out.all_token_outputs = true;

        const bool use_precommit = dflash_precommit_enabled_;
        {
            ScopedDFlashGdnModeGuard gdn_guard(dflash_gdn_verify_mode_, gdn_mode);
            ScopedDFlashPrecommitGuard pc_guard(
                dflash_precommit_active_, dflash_precommit_batch_size_, dflash_precommit_block_size_,
                use_precommit, B, block_size);
            run_forward_impl(cap_in, cap_out, /*is_decode=*/true,
                             /*in_graph_capture=*/true, snap_base);
        }

        if (!is_stochastic) {
            launch_dflash_batch_greedy(B, K);
        } else {
            dflash_verify_stochastic_from_topk_kernel<true><<<B, block_size * 32, 0, primary_stream_>>>(
                cap_topk_vals, cap_topk_ids, dflash_io_draft_tokens_,
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                dflash_io_state_indices_, static_cast<int>(cfg_.max_resident_states),
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_,
                B, K, cap_k, B, dflash_verify_start_pos_dev_,
                dflash_verify_result_dev_, dflash_commit_count_dev_,
                dflash_accepted_dev_, dflash_next_anchor_dev_, dflash_next_prefix_len_dev_);
            Q4_CHECK_CUDA_LAUNCH();
        }

        const bool overlap_rollback = dflash_overlap_rollback_enabled_for_batch(B);
        if (!overlap_rollback) {
            launch_dflash_verify_rollback_impl(
                dflash_io_state_indices_, nullptr, B, K, snap_base, snap_stride,
                gdn_mode, block_size);
        }
        if (use_precommit && dflash_precommit_in_flight_) {
            Q4_CHECK(cudaStreamWaitEvent(primary_stream_, dflash_precommit_join_evt_.handle, 0));
            dflash_precommit_in_flight_ = false;
            dflash_model_->scatter_precomputed_kv_device(
                B, block_size, dflash_commit_count_dev_, dflash_kv_slots_dev_,
                dflash_verify_start_pos_dev_, primary_stream_);
        } else {
            dflash_model_->commit_context_kv_batch_device(
                dflash_verify_aux_buf_, B, block_size,
                dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                primary_blas_.handle, primary_stream_);
        }
        Q4_CHECK(cudaMemcpyAsync(dflash_prev_expected_accept_host_, dflash_expected_accept_dev_,
                                 dflash_verify_snapshot_bytes(bucket_b),
                                 cudaMemcpyDeviceToHost, primary_stream_));

        const cudaError_t cap_end = cudaStreamEndCapture(primary_stream_, &vslot.graph);
        if (cap_end == cudaSuccess && vslot.graph != nullptr) {
            const cudaError_t inst = cudaGraphInstantiate(&vslot.exec, vslot.graph, 0);
            cudaGraphDestroy(vslot.graph);
            vslot.graph = nullptr;
            if (inst == cudaSuccess) {
                vslot.topk_vals = cap_topk_vals;
                vslot.topk_ids = cap_topk_ids;
                vslot.topk_k = cap_k;
                vslot.block_size = block_size;
                vslot.deferred_rollback = overlap_rollback;
            } else {
                vslot.failed = true;
            }
        } else {
            vslot.failed = true;
        }
    }
    }

    // 2. Capture the next-draft graph at the same width as verification.
    if (want_draft_capture) {
        if (cdslot.exec) { cudaGraphExecDestroy(cdslot.exec); cdslot.exec = nullptr; }
        if (cdslot.graph) { cudaGraphDestroy(cdslot.graph); cdslot.graph = nullptr; }
        cdslot.block_size = 0;

        Q4_CHECK(cudaStreamSynchronize(primary_stream_));
        Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
        {
            DFlash2DraftParams dp{};
            dp.target_embed_tokens = weights_.embed_tokens();
            dp.target_lm_head = weights_.lm_head();
            dp.anchor_token_ids = dflash_next_anchor_dev_;
            dp.kv_slots = dflash_kv_slots_dev_;
            dp.prefix_lens = dflash_next_prefix_len_dev_;
            dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
            dp.batch_size = B;
            dp.block_size = block_size;
            dp.greedy = !is_stochastic;
            dp.temperatures = is_stochastic ? dflash_temps_dev_ : nullptr;
            dp.top_ps = is_stochastic ? dflash_top_ps_dev_ : nullptr;
            dp.selector_uniforms = is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
            dp.out_draft_tokens = dflash_draft_tokens_dev_;
            dp.out_cand_ids = is_stochastic ? dflash_cand_ids_dev_ : nullptr;
            dp.out_draft_probs = is_stochastic ? dflash_draft_probs_dev_ : nullptr;
            dp.out_expected_accept = dflash_expected_accept_dev_;
            dp.num_sms = q4_get_device_sm_count();
            if (cfg_.enable_dual_stream) {
                dp.aux_stream = aux_stream_.handle;
                dp.aux_blas = aux_blas_.handle;
                dp.fork_event = dflash_aux_fork_evt_.handle;
                dp.join_event = dflash_aux_join_evt_.handle;
            }
            dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
            if (is_stochastic) {
                dflash_scatter_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                    dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                    dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                    B, K, static_cast<int>(cfg_.max_resident_states));
                Q4_CHECK_CUDA_LAUNCH();
            }
            const cudaError_t cap_end = cudaStreamEndCapture(primary_stream_, &cdslot.graph);
            if (cap_end == cudaSuccess && cdslot.graph != nullptr) {
                const cudaError_t inst = cudaGraphInstantiate(&cdslot.exec, cdslot.graph, 0);
                cudaGraphDestroy(cdslot.graph);
                cdslot.graph = nullptr;
                if (inst == cudaSuccess) {
                    cdslot.block_size = block_size;
                } else {
                    cdslot.failed = true;
                }
            } else {
                cdslot.failed = true;
            }
        }
    }
    return true;
#else
    (void)bucket_b;
    (void)block_size;
    (void)is_stochastic;
    (void)top_k;
    (void)vis_tier;
    return false;
#endif
}

namespace {

// Exact lossless host-side full-vocab Block Verification (arXiv:2403.10444 Alg. 2, @spec #52)
// fallback for requests or batches outside the fused top-k limits.
DFlash2VerifyDeviceOutput dflash_verify_full_vocab_lossless_cpu(
    const uint16_t* logits_bf16, // step-major [steps, batch_stride, kVocab]
    int lane,
    int batch_stride,
    int draft_len,
    const int32_t* drafts,       // [draft_len]
    const int32_t* cand_ids,     // optional [draft_len, 16]
    const float* draft_probs,    // optional [draft_len, 16]
    float temperature,
    int32_t top_k,
    float top_p,
    const double* u_accept,      // [draft_len]
    const double* u_sample) {    // [draft_len + 1]
    const size_t V = kVocab;
    const int steps = draft_len + 1;
    const SamplingConfig cfg{temperature, top_k, top_p};
    std::vector<std::vector<double>> row_probs;
    row_probs.reserve(static_cast<size_t>(steps));
    for (int step = 0; step < steps; ++step) {
        const uint16_t* row =
            logits_bf16 + (static_cast<size_t>(step) * static_cast<size_t>(batch_stride) +
                           static_cast<size_t>(lane)) * V;
        row_probs.emplace_back(probabilities_bf16_cpu({row, V}, cfg));
    }

    auto clamp_u01 = [](double u) -> double {
        if (std::isnan(u) || u < 0.0) return 0.0;
        if (u >= 1.0) return std::nextafter(1.0, 0.0);
        return u;
    };
    auto lookup_q = [&](int row, int32_t tok_id) -> double {
        if (cand_ids == nullptr || draft_probs == nullptr) {
            return (tok_id == drafts[row]) ? 1.0 : 0.0;
        }
        const int32_t* c_row = cand_ids + static_cast<size_t>(row) * kEngineDFlash2SelectorTopK;
        const float* q_row = draft_probs + static_cast<size_t>(row) * kEngineDFlash2SelectorTopK;
        for (size_t c = 0; c < kEngineDFlash2SelectorTopK; ++c) {
            if (c_row[c] == tok_id) {
                const float qv = q_row[c];
                return (std::isfinite(qv) && qv > 0.0f && qv <= 1.0f) ? static_cast<double>(qv) : 0.0;
            }
        }
        return 0.0;
    };
    auto residual_mass_full = [&](int row, double scale) -> double {
        const auto& p = row_probs[static_cast<size_t>(row)];
        double R = 0.0;
        for (size_t v = 0; v < V; ++v) {
            if (p[v] > 0.0f) {
                const double diff = scale * static_cast<double>(p[v]) - lookup_q(row, static_cast<int32_t>(v));
                if (diff > 0.0) R += diff;
            }
        }
        return R;
    };

    // Step A: Forward clamped prefix ratio r[0..draft_len].
    std::array<double, kEngineDFlash2MaxBlockSize> r{};
    r[0] = 1.0;
    for (int s = 1; s <= draft_len; ++s) {
        const int32_t dtok = drafts[s - 1];
        const double ps = (dtok >= 0 && static_cast<size_t>(dtok) < V)
                              ? static_cast<double>(row_probs[static_cast<size_t>(s - 1)][static_cast<size_t>(dtok)])
                              : 0.0;
        const double qs = lookup_q(s - 1, dtok);
        r[static_cast<size_t>(s)] = (qs > 0.0) ? std::fmin(r[static_cast<size_t>(s - 1)] * (ps / qs), 1.0) : 0.0;
    }

    // Step B & C: Backward scan s = draft_len down to 1.
    int accepted = 0;
    double residual_scale = 1.0;
    double cached_R = -1.0;
    for (int s = draft_len; s >= 1; --s) {
        const double rs = r[static_cast<size_t>(s)];
        const double coin = clamp_u01(u_accept[s - 1]);
        if (rs <= 0.0 || coin >= rs) continue;
        if (s == draft_len) {
            accepted = draft_len;
            residual_scale = rs;
            break;
        }
        if (rs >= 1.0) {
            accepted = s;
            residual_scale = 1.0;
            cached_R = -1.0;
            break;
        }
        const double R = residual_mass_full(s, rs);
        const double accept_prob = (R > 0.0) ? (R / (R + 1.0 - rs)) : 0.0;
        if (coin < accept_prob) {
            accepted = s;
            residual_scale = rs;
            cached_R = R;
            break;
        }
    }

    // Step D: Sample bonus / correction token at row `accepted`.
    const double u_fin = clamp_u01(u_sample[accepted]);
    const auto& pk = row_probs[static_cast<size_t>(accepted)];
    auto sample_pure_p = [&]() { return draw_from_probs_cpu(pk, u_fin); };

    int32_t emitted = 0;
    if (accepted == draft_len) {
        emitted = sample_pure_p();
    } else {
        const double Z = (cached_R >= 0.0) ? cached_R : residual_mass_full(accepted, residual_scale);
        if (Z > 0.0) {
            const double thresh = u_fin * Z;
            int32_t last_nz = 0;
            double cdf = 0.0;
            bool picked = false;
            for (size_t v = 0; v < V; ++v) {
                if (pk[v] > 0.0f) {
                    const double wi = std::fmax(
                        residual_scale * static_cast<double>(pk[v]) - lookup_q(accepted, static_cast<int32_t>(v)),
                        0.0);
                    if (wi > 0.0) {
                        last_nz = static_cast<int32_t>(v);
                        cdf += wi;
                        if (cdf > thresh) {
                            emitted = last_nz;
                            picked = true;
                            break;
                        }
                    }
                }
            }
            if (!picked) emitted = last_nz;
        } else {
            emitted = sample_pure_p();
        }
    }

    DFlash2VerifyDeviceOutput out{};
    out.drafted = draft_len;
    out.accepted = accepted;
    out.rejected = draft_len - accepted;
    out.needs_rollback = (accepted < draft_len) ? 1 : 0;
    out.emitted_token = emitted;
    for (int i = 0; i < static_cast<int>(kEngineDFlash2MaxBlockSize); ++i) {
        if (i < accepted) out.committed_tokens[i] = drafts[i];
        else if (i == accepted) out.committed_tokens[i] = emitted;
        else out.committed_tokens[i] = 0;
    }
    return out;
}

} // namespace

Q4Engine::DFlash2VerifyStepResult Q4Engine::forward_decode_dflash_verify_b1(
    const DFlash2B1VerifyInputs& in) {
#ifndef Q4_ENGINE_HAS_DFLASH2
    (void)in;
    throw std::runtime_error("Q4Engine::forward_decode_dflash_verify_b1: built without DFlash2");
#else
    if (!dflash_runtime_ready()) {
        throw std::runtime_error("Q4Engine::forward_decode_dflash_verify_b1: DFlash2 not enabled");
    }
    dflash_wait_precommit_if_needed();
    const int blk = std::clamp(in.block_size, 2, static_cast<int>(kEngineDFlash2MaxBlockSize));
    const int K = blk - 1;
    const int snap_base = static_cast<int>(dflash_snap_base());
    const int snap_stride = static_cast<int>(spec_snapshot_stride());
    const bool use_fused_topk =
        in.is_stochastic && (in.temperature <= 0.0f || (in.top_k >= 1 && in.top_k <= 64));
    const int req_k = in.is_stochastic ? ((in.temperature <= 0.0f) ? 1 : in.top_k) : 0;
    const int max_vis_step = static_cast<int>((in.start_pos + static_cast<size_t>(blk)) / 4u);
    const int vis_tier = dflash_vis_tier_for(max_vis_step);
    const int btier = dflash_blk_tier_for(blk);
    const int mode_idx = in.is_stochastic ? 1 : 0;

    if (in.is_stochastic && (in.host_u_accept == nullptr || in.host_u_sample == nullptr)) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_dflash_verify_b1: stochastic verify requires u_accept & u_sample");
    }

    bool did_capture = false;
    if (!in.is_stochastic || use_fused_topk) {
        did_capture = ensure_dflash_b1_graphs_captured(blk, in.is_stochastic, req_k, vis_tier);
        if (in.use_router3_next_draft && blk == 4) {
            (void)ensure_dflash_tree_b1_graphs_captured(4, in.is_stochastic, req_k, vis_tier);
        }
    }

    const bool use_gpu_ple = weights_.ple_table_on_gpu() && (ple_hash_consts_dev_ != nullptr);
    const int gdn_mode =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
        (gdn_ssm_slot_map_dev_ != nullptr)
            ? ((dflash_configured_gdn_mode_ >= 2 || blk >= 4) ? dflash_configured_gdn_mode_ : 0)
            : 0;
#else
        0;
#endif

    DFlash2B1VerifyMetaSlab& h = *dflash_b1_meta_host_;
    h.anchor_tok = in.anchor_tok;
    h.ple_prior[0] = in.ple_prior[0];
    h.ple_prior[1] = in.ple_prior[1];
    for (int t = 0; t < blk; ++t) {
        const size_t pos = in.start_pos + static_cast<size_t>(t);
        h.positions[t] = static_cast<int64_t>(pos);
        h.positions_i32[t] = static_cast<int32_t>(pos);
        h.visible_blocks[t] = static_cast<int32_t>((pos + 1u) / 4u);
    }
    if (in.host_inline_draft_tokens != nullptr) {
        h.use_inline_drafts = 1u;
        for (int d = 0; d < K; ++d) h.inline_draft_tokens[d] = in.host_inline_draft_tokens[d];
    } else {
        h.use_inline_drafts = 0u;
    }
    h.state_index = static_cast<int32_t>(in.state_slot);
    h.start_pos = static_cast<int32_t>(in.start_pos);
    h.kv_valid_start = static_cast<int32_t>(in.kv_valid_start);
    h.seq_len = static_cast<int32_t>(in.start_pos + static_cast<size_t>(blk));
    h.total_tokens = blk;
    h.draft_len = K;
    h.temperature = in.is_stochastic ? in.temperature : 0.0f;
    h.top_p = in.is_stochastic ? in.top_p : 1.0f;
    h.has_initial_state = 1u;
    h.next_sel_u_count = K;
    for (int d = 0; d < K; ++d) {
        h.next_selector_uniforms[d] =
            (in.is_stochastic && in.host_next_selector_uniforms != nullptr)
                ? in.host_next_selector_uniforms[d]
                : 0.5;
    }
    for (int d = 0; d < 3; ++d) {
        h.next_selector_uniforms_b[d] =
            (in.is_stochastic && in.host_next_selector_uniforms_b != nullptr)
                ? in.host_next_selector_uniforms_b[d]
                : 0.5;
    }

    if (!use_gpu_ple) {
        std::array<int64_t, kEngineDFlash2MaxBlockSize> host_toks{};
        host_toks[0] = in.anchor_tok;
        if (in.host_inline_draft_tokens != nullptr) {
            for (int d = 0; d < K; ++d) {
                host_toks[static_cast<size_t>(1 + d)] = static_cast<int64_t>(in.host_inline_draft_tokens[d]);
            }
        } else {
            Q4_CHECK(cudaMemcpyAsync(dflash_draft_tokens_host_, dflash_draft_tokens_dev_,
                                     static_cast<size_t>(K) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            for (int d = 0; d < K; ++d) {
                host_toks[static_cast<size_t>(1 + d)] = static_cast<int64_t>(dflash_draft_tokens_host_[d]);
            }
        }
        q4::PleTable::History ignored_next{};
        stage_ple_async(std::span<const int64_t>(host_toks.data(), static_cast<size_t>(blk)),
                        in.ple_prior, ignored_next);
    }

    Q4_CHECK(cudaMemcpyAsync(dflash_b1_meta_dev_, dflash_b1_meta_host_,
                             sizeof(DFlash2B1VerifyMetaSlab),
                             cudaMemcpyHostToDevice, primary_stream_));
    stage_dflash_page_row(0, in.pages, in.block_table_dirty || did_capture, DFlashPageRow::Single);
    if (in.is_stochastic) {
        bool needs_radix = false;
        const float t_arr[1] = {in.temperature};
        const int32_t k_arr[1] = {in.top_k};
        const float p_arr[1] = {in.top_p};
        stage_stochastic_sampling_params(1, K, t_arr, k_arr, p_arr,
                                         in.host_u_accept, in.host_u_sample, needs_radix);
    }

    const DFlashGraphSlot& vslot = (btier >= 0)
                                       ? dflash_verify_b1_graphs_[btier][vis_tier][mode_idx]
                                       : dflash_verify_b1_custom_[mode_idx];
    const DFlashGraphSlot& cdslot = (btier >= 0)
                                        ? dflash_commit_draft_b1_graphs_[btier][mode_idx]
                                        : dflash_commit_draft_b1_custom_[mode_idx];
    const bool graph_ok = !enable_stage_profile_ &&
                          (vslot.exec != nullptr && vslot.block_size == blk) &&
                          (!in.is_stochastic || (use_fused_topk && vslot.topk_k >= req_k));

    // When using GPU PLE + captured verify graph, dflash_prepare_b1_verify_kernel<true>
    // is ALREADY folded inside the verify graph (zero external prepare launch!).
    if (!graph_ok || !use_gpu_ple) {
        if (use_gpu_ple) {
            dflash_prepare_b1_verify_kernel<true><<<1, 256, 0, primary_stream_>>>(
                dflash_b1_meta_dev_, dflash_draft_tokens_dev_,
                dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
                dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
                dflash_sel_uniforms_dev_, dflash_tree_draft_kv_slot_dev_,
                dflash_tree_winning_slot_dev_, dflash_tree_sel_uniforms_b_dev_,
                ple_hash_consts_dev_, weights_.ple_table_gpu(), weights_.ple_staging().device_raw());
            Q4_CHECK_CUDA_LAUNCH();
        } else {
            dflash_prepare_b1_verify_kernel<false><<<1, 256, 0, primary_stream_>>>(
                dflash_b1_meta_dev_, dflash_draft_tokens_dev_,
                dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
                dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
                dflash_sel_uniforms_dev_, dflash_tree_draft_kv_slot_dev_,
                dflash_tree_winning_slot_dev_, dflash_tree_sel_uniforms_b_dev_,
                nullptr, nullptr, nullptr);
            Q4_CHECK_CUDA_LAUNCH();
        }
        Q4_CHECK(cudaGetLastError());
    }

    bool next_draft_launched = false;

    if (graph_ok) {
        if (!in.is_stochastic) {
            Q4_CHECK(cudaGraphLaunch(vslot.exec, primary_stream_));
        } else {
            auto replay_scope = arena_.scope();
            float* topk_vals = arena_.alloc<float>(
                static_cast<size_t>(blk) * static_cast<size_t>(vslot.topk_k));
            int32_t* topk_ids = arena_.alloc<int32_t>(
                static_cast<size_t>(blk) * static_cast<size_t>(vslot.topk_k));
            if (topk_vals != vslot.topk_vals || topk_ids != vslot.topk_ids) {
                throw std::logic_error(
                    "Q4Engine::forward_decode_dflash_verify_b1: arena topk address drift");
            }
            Q4_CHECK(cudaGraphLaunch(vslot.exec, primary_stream_));
        }
        dflash_verify_done_evt_.record(primary_stream_);

        if (vslot.deferred_rollback) {
            dflash_rollback_fork_evt_.record(primary_stream_);
            Q4_CHECK(cudaStreamWaitEvent(
                dflash_precommit_stream_, dflash_rollback_fork_evt_.handle, 0));
            launch_dflash_verify_rollback_impl(
                dflash_io_state_indices_, nullptr, 1, K, snap_base, snap_stride,
                gdn_mode, blk, nullptr, 0, dflash_precommit_stream_);
            dflash_rollback_join_evt_.record(dflash_precommit_stream_);
            dflash_rollback_in_flight_ = true;
        }

        if (in.launch_next_draft) {
            if (in.use_router3_next_draft && blk == 4 && dflash_tree_b1_supported()) {
                const bool use_precommit = dflash_precommit_enabled_;
                const DFlashGraphSlot& dslot = dflash_tree_draft_b1_graphs_[mode_idx];
                if (use_precommit && dslot.exec != nullptr && dslot.block_size == 4) {
                    Q4_CHECK(cudaGraphLaunch(dslot.exec, primary_stream_));
                } else {
                    if (!use_precommit) {
                        dflash_model_->commit_context_kv_device(
                            dflash_verify_aux_buf_, blk,
                            dflash_commit_count_dev_, dflash_kv_slots_dev_,
                            dflash_verify_start_pos_dev_,
                            primary_blas_.handle, primary_stream_);
                    }
                    DFlash2DraftParams dp{};
                    dp.target_embed_tokens = weights_.embed_tokens();
                    dp.target_lm_head = weights_.lm_head();
                    dp.anchor_token_ids = dflash_next_anchor_dev_;
                    dp.kv_slots = dflash_tree_draft_kv_slot_dev_;
                    dp.prefix_lens = dflash_next_prefix_len_dev_;
                    dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
                    dp.batch_size = 1;
                    dp.block_size = 4;
                    dp.greedy = !in.is_stochastic;
                    dp.temperatures = in.is_stochastic ? dflash_temps_dev_ : nullptr;
                    dp.top_ps = in.is_stochastic ? dflash_top_ps_dev_ : nullptr;
                    dp.selector_uniforms = in.is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
                    dp.selector_uniforms_b =
                        in.is_stochastic ? dflash_tree_sel_uniforms_b_dev_ : nullptr;
                    dp.out_draft_tokens = dflash_draft_tokens_dev_;
                    dp.out_draft_tokens_b = dflash_tree_draft_tokens_b_dev_;
                    dp.out_cand_ids = in.is_stochastic ? dflash_cand_ids_dev_ : nullptr;
                    dp.out_draft_probs = in.is_stochastic ? dflash_draft_probs_dev_ : nullptr;
                    dp.out_draft_probs_b = in.is_stochastic ? dflash_tree_draft_probs_b_dev_ : nullptr;
                    dp.out_expected_accept = dflash_expected_accept_dev_;
                    dp.out_router_metrics = dflash_router3_metrics_dev_;
                    dp.num_sms = q4_get_device_sm_count();
                    if (cfg_.enable_dual_stream) {
                        dp.aux_stream = aux_stream_.handle;
                        dp.aux_blas = aux_blas_.handle;
                        dp.fork_event = dflash_aux_fork_evt_.handle;
                        dp.join_event = dflash_aux_join_evt_.handle;
                    }
                    dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
                    if (in.is_stochastic) {
                        dflash_scatter_tree_slot_draft_dist_kernel<<<1, 64, 0, primary_stream_>>>(
                            dflash_cand_ids_dev_, dflash_draft_probs_dev_,
                            dflash_tree_draft_probs_b_dev_, dflash_tree_winning_slot_dev_,
                            dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                            dflash_tree_slot_draft_probs_b_dev_,
                            3, static_cast<int>(cfg_.max_resident_states));
                        Q4_CHECK(cudaGetLastError());
                    }
                    Q4_CHECK(cudaMemcpyAsync(dflash_router3_metrics_host_, dflash_router3_metrics_dev_,
                                             3u * sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
                    Q4_CHECK(cudaMemcpyAsync(dflash_draft_tokens_host_, dflash_draft_tokens_dev_,
                                             3u * sizeof(int32_t), cudaMemcpyDeviceToHost, primary_stream_));
                    Q4_CHECK(cudaMemcpyAsync(dflash_tree_draft_tokens_b_host_,
                                             dflash_tree_draft_tokens_b_dev_,
                                             3u * sizeof(int32_t), cudaMemcpyDeviceToHost, primary_stream_));
                    Q4_CHECK(cudaMemcpyAsync(dflash_expected_accept_host_, dflash_expected_accept_dev_,
                                             sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
                }
                dflash_router3_draft_done_evt_.record(primary_stream_);
                next_draft_launched = true;
            } else if (cdslot.exec != nullptr && cdslot.block_size == blk) {
                Q4_CHECK(cudaGraphLaunch(cdslot.exec, primary_stream_));
                next_draft_launched = true;
            } else {
                if (!dflash_precommit_enabled_) {
                    dflash_model_->commit_context_kv_device(
                        dflash_verify_aux_buf_, blk,
                        dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                        primary_blas_.handle, primary_stream_);
                }
                DFlash2DraftParams dp{};
                dp.target_embed_tokens = weights_.embed_tokens();
                dp.target_lm_head = weights_.lm_head();
                dp.anchor_token_ids = dflash_next_anchor_dev_;
                dp.kv_slots = dflash_kv_slots_dev_;
                dp.prefix_lens = dflash_next_prefix_len_dev_;
                dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
                dp.batch_size = 1;
                dp.block_size = blk;
                dp.greedy = !in.is_stochastic;
                dp.temperatures = in.is_stochastic ? dflash_temps_dev_ : nullptr;
                dp.top_ps = in.is_stochastic ? dflash_top_ps_dev_ : nullptr;
                dp.selector_uniforms = in.is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
                dp.out_draft_tokens = dflash_draft_tokens_dev_;
                dp.out_cand_ids = in.is_stochastic ? dflash_cand_ids_dev_ : nullptr;
                dp.out_draft_probs = in.is_stochastic ? dflash_draft_probs_dev_ : nullptr;
                dp.out_expected_accept = dflash_expected_accept_dev_;
                dp.num_sms = q4_get_device_sm_count();
                if (cfg_.enable_dual_stream) {
                    dp.aux_stream = aux_stream_.handle;
                    dp.aux_blas = aux_blas_.handle;
                    dp.fork_event = dflash_aux_fork_evt_.handle;
                    dp.join_event = dflash_aux_join_evt_.handle;
                }
                dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
                if (in.is_stochastic) {
                    dflash_scatter_slot_draft_dist_kernel<<<1, 128, 0, primary_stream_>>>(
                        dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                        dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                        1, K, static_cast<int>(cfg_.max_resident_states));
                    Q4_CHECK(cudaGetLastError());
                }
                next_draft_launched = true;
            }
            // Join rollback after cdslot.
            dflash_wait_rollback_if_needed();
        } else if (!dflash_precommit_enabled_) {
            dflash_model_->commit_context_kv_device(
                dflash_verify_aux_buf_, blk,
                dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                primary_blas_.handle, primary_stream_);
        }

        Q4_CHECK(cudaEventSynchronize(dflash_verify_done_evt_.handle));
    } else {
        auto eager_scope = arena_.scope();
        EngineForwardInputs fwd{};
        fwd.token_ids = dflash_io_token_ids_;
        fwd.positions = dflash_io_positions_;
        fwd.positions_i32 = dflash_io_positions_i32_;
        fwd.seq_ids = dflash_io_seq_ids_;
        fwd.state_indices = dflash_io_state_indices_;
        fwd.cu_seqlens_q = dflash_io_cu_seqlens_q_;
        fwd.seq_lens = dflash_io_seq_lens_;
        fwd.visible_blocks = dflash_io_visible_blocks_;
        fwd.block_table = dflash_io_block_table_;
        fwd.has_initial_states = dflash_io_has_initial_states_;
        fwd.num_seqs = 1;
        fwd.total_tokens = blk;
        fwd.max_pages = static_cast<int>(std::max<size_t>(in.pages.size(), 1u));
        fwd.max_visible_blocks = std::max(1, max_vis_step);
        fwd.sampling.greedy = !in.is_stochastic;

        float* eager_topk_vals =
            use_fused_topk ? arena_.alloc<float>(static_cast<size_t>(blk) * static_cast<size_t>(req_k)) : nullptr;
        int32_t* eager_topk_ids =
            use_fused_topk ? arena_.alloc<int32_t>(static_cast<size_t>(blk) * static_cast<size_t>(req_k)) : nullptr;
        q4::BF16* eager_logits =
            (in.is_stochastic && !use_fused_topk)
                ? arena_.alloc<q4::BF16>(static_cast<size_t>(blk) * kVocab)
                : nullptr;

        EngineForwardOutputs fout{};
        fout.out_token_ids = in.is_stochastic ? nullptr : dflash_verify_out_tokens_;
        fout.out_logits = eager_logits;
        fout.out_topk_vals = eager_topk_vals;
        fout.out_topk_ids = eager_topk_ids;
        fout.topk_k = use_fused_topk ? req_k : 0;
        fout.out_dflash_aux = dflash_verify_aux_buf_;
        fout.dflash_aux_row_offset = 0;
        fout.all_token_outputs = true;

        const bool use_precommit = dflash_precommit_enabled_;
        {
            ScopedDFlashGdnModeGuard gdn_guard(dflash_gdn_verify_mode_, gdn_mode);
            ScopedDFlashPrecommitGuard pc_guard(
                dflash_precommit_active_, dflash_precommit_batch_size_, dflash_precommit_block_size_,
                use_precommit, 1, blk);
            run_forward_impl(fwd, fout, /*is_decode=*/true, /*in_graph_capture=*/false, snap_base);
        }

        const bool prof = enable_stage_profile_;
        const size_t t_vr = __builtin_expect(prof, 0) ? stage_prof_record_event(primary_stream_) : 0u;
        if (!in.is_stochastic) {
            dflash_verify_greedy_kernel<<<1, 32, 0, primary_stream_>>>(
                dflash_io_draft_tokens_, dflash_verify_out_tokens_,
                1, K, 1, dflash_verify_start_pos_dev_,
                dflash_verify_result_dev_, dflash_commit_count_dev_,
                dflash_accepted_dev_, dflash_next_anchor_dev_, dflash_next_prefix_len_dev_);
            Q4_CHECK(cudaGetLastError());
        } else if (use_fused_topk) {
            dflash_gather_slot_draft_dist_kernel<<<1, 128, 0, primary_stream_>>>(
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                dflash_io_state_indices_,
                dflash_cand_ids_dev_, dflash_draft_probs_dev_,
                1, K, static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK(cudaGetLastError());
            dflash_verify_stochastic_from_topk_kernel<false><<<1, blk * 32, 0, primary_stream_>>>(
                eager_topk_vals, eager_topk_ids, dflash_io_draft_tokens_,
                dflash_cand_ids_dev_, dflash_draft_probs_dev_, nullptr, 0,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_,
                1, K, req_k, 1, dflash_verify_start_pos_dev_,
                dflash_verify_result_dev_, dflash_commit_count_dev_,
                dflash_accepted_dev_, dflash_next_anchor_dev_, dflash_next_prefix_len_dev_);
            Q4_CHECK(cudaGetLastError());
        } else {
            dflash_gather_slot_draft_dist_kernel<<<1, 128, 0, primary_stream_>>>(
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                dflash_io_state_indices_,
                dflash_cand_ids_dev_, dflash_draft_probs_dev_,
                1, K, static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK(cudaGetLastError());
            std::vector<uint16_t> h_logits(static_cast<size_t>(blk) * kVocab);
            std::vector<int32_t> h_drafts(static_cast<size_t>(K));
            std::vector<int32_t> h_cands(static_cast<size_t>(K) * kEngineDFlash2SelectorTopK);
            std::vector<float> h_q(static_cast<size_t>(K) * kEngineDFlash2SelectorTopK);
            Q4_CHECK(cudaMemcpyAsync(h_logits.data(), eager_logits,
                                     h_logits.size() * sizeof(uint16_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(h_drafts.data(), dflash_io_draft_tokens_,
                                     h_drafts.size() * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(h_cands.data(), dflash_cand_ids_dev_,
                                     h_cands.size() * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(h_q.data(), dflash_draft_probs_dev_,
                                     h_q.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));

            const DFlash2VerifyDeviceOutput dev_out = dflash_verify_full_vocab_lossless_cpu(
                h_logits.data(), 0, 1, K, h_drafts.data(), h_cands.data(), h_q.data(),
                in.temperature, in.top_k, in.top_p, in.host_u_accept, in.host_u_sample);
            dflash_verify_result_host_[0] = dev_out;
            const int32_t commit_cnt = dev_out.accepted + 1;
            const int32_t acc_cnt = dev_out.accepted;
            const int32_t next_anc = dev_out.emitted_token;
            const int32_t next_p = static_cast<int32_t>(in.start_pos) + commit_cnt;
            Q4_CHECK(cudaMemcpyAsync(dflash_verify_result_dev_, dflash_verify_result_host_,
                                     sizeof(DFlash2VerifyDeviceOutput),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_commit_count_dev_, &commit_cnt, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_accepted_dev_, &acc_cnt, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_next_anchor_dev_, &next_anc, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_next_prefix_len_dev_, &next_p, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
        }

        const bool eager_overlap = dflash_overlap_rollback_enabled_for_batch(1) && !prof;
        if (!eager_overlap) {
            launch_dflash_verify_rollback_impl(
                dflash_io_state_indices_, nullptr, 1, K, snap_base, snap_stride,
                gdn_mode, blk);
            if (__builtin_expect(prof, 0)) {
                stage_prof_add_span(StageProfileId::VerifyRollback, t_vr,
                                    stage_prof_record_event(primary_stream_));
            }
        }
        Q4_CHECK(cudaMemcpyAsync(dflash_prev_expected_accept_host_, dflash_expected_accept_dev_,
                                 dflash_verify_snapshot_bytes((!in.is_stochastic || use_fused_topk) ? 1u : 0u),
                                 cudaMemcpyDeviceToHost, primary_stream_));
        dflash_verify_done_evt_.record(primary_stream_);

        const size_t t_dfc = __builtin_expect(prof, 0) ? stage_prof_record_event(primary_stream_) : 0u;
        const bool precommit_done = (use_precommit && dflash_precommit_in_flight_);
        if (precommit_done) {
            Q4_CHECK(cudaStreamWaitEvent(primary_stream_, dflash_precommit_join_evt_.handle, 0));
            dflash_precommit_in_flight_ = false;
        }
        if (eager_overlap) {
            dflash_rollback_fork_evt_.record(primary_stream_);
            Q4_CHECK(cudaStreamWaitEvent(
                dflash_precommit_stream_, dflash_rollback_fork_evt_.handle, 0));
            launch_dflash_verify_rollback_impl(
                dflash_io_state_indices_, nullptr, 1, K, snap_base, snap_stride,
                gdn_mode, blk, nullptr, 0, dflash_precommit_stream_);
            dflash_rollback_join_evt_.record(dflash_precommit_stream_);
            dflash_rollback_in_flight_ = true;
        }
        if (precommit_done) {
            dflash_model_->scatter_precomputed_kv_device(
                1, blk, dflash_commit_count_dev_, dflash_kv_slots_dev_,
                dflash_verify_start_pos_dev_, primary_stream_);
        } else {
            dflash_model_->commit_context_kv_device(
                dflash_verify_aux_buf_, blk,
                dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                primary_blas_.handle, primary_stream_);
        }
        if (__builtin_expect(prof, 0)) {
            stage_prof_add_span(StageProfileId::DFlashCommit, t_dfc,
                                stage_prof_record_event(primary_stream_));
        }
        if (in.launch_next_draft) {
            const size_t t_dfd = __builtin_expect(prof, 0) ? stage_prof_record_event(primary_stream_) : 0u;
            if (in.use_router3_next_draft && blk == 4 && dflash_tree_b1_supported()) {
                // Note: KV was already committed right above; run blk=4 2-branch tree + metrics draft.
                DFlash2DraftParams dp{};
                dp.target_embed_tokens = weights_.embed_tokens();
                dp.target_lm_head = weights_.lm_head();
                dp.anchor_token_ids = dflash_next_anchor_dev_;
                dp.kv_slots = dflash_tree_draft_kv_slot_dev_;
                dp.prefix_lens = dflash_next_prefix_len_dev_;
                dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
                dp.batch_size = 1;
                dp.block_size = 4;
                dp.greedy = !in.is_stochastic;
                dp.temperatures = in.is_stochastic ? dflash_temps_dev_ : nullptr;
                dp.top_ps = in.is_stochastic ? dflash_top_ps_dev_ : nullptr;
                dp.selector_uniforms = in.is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
                dp.selector_uniforms_b = in.is_stochastic ? dflash_tree_sel_uniforms_b_dev_ : nullptr;
                dp.out_draft_tokens = dflash_draft_tokens_dev_;
                dp.out_draft_tokens_b = dflash_tree_draft_tokens_b_dev_;
                dp.out_cand_ids = in.is_stochastic ? dflash_cand_ids_dev_ : nullptr;
                dp.out_draft_probs = in.is_stochastic ? dflash_draft_probs_dev_ : nullptr;
                dp.out_draft_probs_b = in.is_stochastic ? dflash_tree_draft_probs_b_dev_ : nullptr;
                dp.out_expected_accept = dflash_expected_accept_dev_;
                dp.out_router_metrics = dflash_router3_metrics_dev_;
                dp.num_sms = q4_get_device_sm_count();
                if (cfg_.enable_dual_stream) {
                    dp.aux_stream = aux_stream_.handle;
                    dp.aux_blas = aux_blas_.handle;
                    dp.fork_event = dflash_aux_fork_evt_.handle;
                    dp.join_event = dflash_aux_join_evt_.handle;
                }
                dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
                if (in.is_stochastic) {
                    dflash_scatter_tree_slot_draft_dist_kernel<<<1, 64, 0, primary_stream_>>>(
                        dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_tree_draft_probs_b_dev_,
                        dflash_tree_winning_slot_dev_,
                        dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                        dflash_tree_slot_draft_probs_b_dev_,
                        3, static_cast<int>(cfg_.max_resident_states));
                    Q4_CHECK(cudaGetLastError());
                }
                if (__builtin_expect(prof, 0)) {
                    stage_prof_add_span(StageProfileId::DFlashDraft, t_dfd,
                                        stage_prof_record_event(primary_stream_));
                }
                Q4_CHECK(cudaMemcpyAsync(dflash_router3_metrics_host_, dflash_router3_metrics_dev_,
                                         3u * sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
                Q4_CHECK(cudaMemcpyAsync(dflash_draft_tokens_host_, dflash_draft_tokens_dev_,
                                         3u * sizeof(int32_t), cudaMemcpyDeviceToHost, primary_stream_));
                Q4_CHECK(cudaMemcpyAsync(dflash_tree_draft_tokens_b_host_, dflash_tree_draft_tokens_b_dev_,
                                         3u * sizeof(int32_t), cudaMemcpyDeviceToHost, primary_stream_));
                Q4_CHECK(cudaMemcpyAsync(dflash_expected_accept_host_, dflash_expected_accept_dev_,
                                         sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
                dflash_router3_draft_done_evt_.record(primary_stream_);
                next_draft_launched = true;
            } else {
            DFlash2DraftParams dp{};
            dp.target_embed_tokens = weights_.embed_tokens();
            dp.target_lm_head = weights_.lm_head();
            dp.anchor_token_ids = dflash_next_anchor_dev_;
            dp.kv_slots = dflash_kv_slots_dev_;
            dp.prefix_lens = dflash_next_prefix_len_dev_;
            dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
            dp.batch_size = 1;
            dp.block_size = blk;
            dp.greedy = !in.is_stochastic;
            dp.temperatures = in.is_stochastic ? dflash_temps_dev_ : nullptr;
            dp.top_ps = in.is_stochastic ? dflash_top_ps_dev_ : nullptr;
            dp.selector_uniforms = in.is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
            dp.out_draft_tokens = dflash_draft_tokens_dev_;
            dp.out_cand_ids = in.is_stochastic ? dflash_cand_ids_dev_ : nullptr;
            dp.out_draft_probs = in.is_stochastic ? dflash_draft_probs_dev_ : nullptr;
            dp.out_expected_accept = dflash_expected_accept_dev_;
            dp.num_sms = q4_get_device_sm_count();
            if (cfg_.enable_dual_stream) {
                dp.aux_stream = aux_stream_.handle;
                dp.aux_blas = aux_blas_.handle;
                dp.fork_event = dflash_aux_fork_evt_.handle;
                dp.join_event = dflash_aux_join_evt_.handle;
            }
            dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
            if (in.is_stochastic) {
                dflash_scatter_slot_draft_dist_kernel<<<1, 128, 0, primary_stream_>>>(
                    dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                    dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                    1, K, static_cast<int>(cfg_.max_resident_states));
                Q4_CHECK(cudaGetLastError());
            }
            if (__builtin_expect(prof, 0)) {
                stage_prof_add_span(StageProfileId::DFlashDraft, t_dfd,
                                    stage_prof_record_event(primary_stream_));
            }
            next_draft_launched = true;
            }
            dflash_wait_rollback_if_needed();
        }
        if (__builtin_expect(prof, 0)) {
            const auto t0_sync = std::chrono::steady_clock::now();
            stage_prof_flush_events(/*count_step=*/true);
            const auto t1_sync = std::chrono::steady_clock::now();
            record_host_sync_us(
                std::chrono::duration<double, std::micro>(t1_sync - t0_sync).count());
        } else {
            Q4_CHECK(cudaEventSynchronize(dflash_verify_done_evt_.handle));
        }
    }

    // Another request may have overwritten device lane 0 after this draft was flushed.
    const float prev_expected_accept = in.host_inline_draft_tokens != nullptr
        ? in.host_inline_expected_accept
        : (dflash_prev_expected_accept_host_ != nullptr ? dflash_prev_expected_accept_host_[0] : 0.0f);
    const DFlash2VerifyDeviceOutput dev_out = dflash_verify_result_host_[0];
    if (dev_out.accepted < 0 || dev_out.accepted > K) {
        throw std::runtime_error("Q4Engine::forward_decode_dflash_verify_b1: invalid accepted count");
    }
    DFlash2VerifyStepResult res{};
    res.drafted = dev_out.drafted;
    res.accepted = dev_out.accepted;
    res.rejected = dev_out.rejected;
    res.emitted_token = dev_out.emitted_token;
    for (size_t i = 0; i < kEngineDFlash2MaxBlockSize; ++i) {
        res.committed_tokens[i] = dev_out.committed_tokens[i];
    }
    res.next_draft_launched = next_draft_launched;
    res.expected_accept = prev_expected_accept;
    return res;
#endif
}

#ifdef Q4_ENGINE_HAS_DFLASH2
static void pack_dflash_greedy_limits(Q4Engine::DFlash2BatchVerifyMetaSlab& h,
                                      const Q4Engine::DFlash2BatchVerifyInputs& in) {
    if (!in.greedy_limits) {
        throw std::invalid_argument("DFlash2 synchronized greedy verification requires limits");
    }
    for (size_t b = 0; b < in.lanes.size(); ++b) {
        const auto& limits = *in.greedy_limits;
        if (limits.max_accepted[b] < 0 || limits.stop_count[b] < 0 ||
            static_cast<size_t>(limits.stop_count[b]) > Q4Engine::kDFlashMaxSyncStops) {
            throw std::invalid_argument("DFlash2 synchronized greedy verification has invalid limits");
        }
    }
    h.greedy_limits = *in.greedy_limits;
}
#endif

Q4Engine::DFlash2VerifyBatchResult Q4Engine::forward_decode_dflash_verify_batch(
    const DFlash2BatchVerifyInputs& in) {
#ifndef Q4_ENGINE_HAS_DFLASH2
    (void)in;
    throw std::runtime_error("Q4Engine::forward_decode_dflash_verify_batch: built without DFlash2");
#else
    if (!dflash_runtime_ready()) {
        throw std::runtime_error("Q4Engine::forward_decode_dflash_verify_batch: DFlash2 not enabled");
    }
    dflash_wait_precommit_if_needed();
    const size_t B_active = in.lanes.size();
    if (B_active == 0 || B_active > dflash_max_batch_size()) {
        throw std::invalid_argument("Q4Engine::forward_decode_dflash_verify_batch: invalid batch size");
    }
    const int blk = std::clamp(in.block_size, 2, static_cast<int>(kEngineDFlash2MaxBlockSize));
    const int K = blk - 1;
    const int snap_base = static_cast<int>(dflash_snap_base());
    const int snap_stride = static_cast<int>(spec_snapshot_stride());
    const int32_t dummy_slot = static_cast<int32_t>(mtp_b1_dummy_slot());

    bool all_fused_topk = in.is_stochastic;
    bool any_device_draft = false;
    int max_req_k = 1;
    size_t max_pages = 1u;
    int32_t max_vis = 1;
    for (size_t b = 0; b < B_active; ++b) {
        const auto& l = in.lanes[b];
        if (l.device_draft_lane >= 0) {
            any_device_draft = true;
            if (in.device_draft_stride < K) {
                throw std::invalid_argument(
                    "Q4Engine::forward_decode_dflash_verify_batch: insufficient device_draft_stride");
            }
        } else if (l.drafts.size() < static_cast<size_t>(K)) {
            throw std::invalid_argument("Q4Engine::forward_decode_dflash_verify_batch: insufficient drafts");
        }
        max_pages = std::max(max_pages, l.pages.size());
        if (in.is_stochastic) {
            if (l.temperature > 0.0f && (l.top_k <= 0 || l.top_k > 64)) {
                all_fused_topk = false;
            } else if (l.temperature > 0.0f) {
                max_req_k = std::max(max_req_k, l.top_k);
            }
        }
        const int32_t v = static_cast<int32_t>((l.start_pos + static_cast<size_t>(blk)) / 4u);
        max_vis = std::max(max_vis, v);
    }
    if (in.is_stochastic && (in.host_u_accept == nullptr || in.host_u_sample == nullptr)) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_dflash_verify_batch: stochastic verify requires u_accept & u_sample");
    }
    max_pages = std::min(max_pages, SessionGeometry::kMaxPagesPerSequence);

    const bool try_batch_graph = !enable_stage_profile_ && dflash_can_use_batch_graph(
        B_active, blk, in.is_stochastic, in.is_stochastic ? (all_fused_topk ? max_req_k : 0) : 0);
    const size_t B = try_batch_graph ? dflash_batch_graph_width(B_active, in.is_stochastic) : B_active;
    const int M = static_cast<int>(B) * blk;
    const int vis_tier = dflash_vis_tier_for(max_vis);
    const int mode_idx = in.is_stochastic ? 1 : 0;

    bool did_capture = false;
    if (try_batch_graph) {
        did_capture = ensure_dflash_batch_graphs_captured(B, blk, in.is_stochastic, max_req_k, vis_tier);
    }
    const DFlashGraphSlot* batch_vslot = nullptr;
    const DFlashGraphSlot* batch_cdslot = nullptr;
    if (try_batch_graph) {
        const int bidx = dflash_batch_bucket_idx(B, blk, in.is_stochastic);
        const int blk_idx = dflash_batch_blk_idx(blk);
        if (bidx >= 0 && blk_idx >= 0) {
            const auto& s = dflash_verify_batch_graphs_[bidx][blk_idx][vis_tier][mode_idx];
            if (s.exec != nullptr && s.block_size == blk &&
                (!in.is_stochastic || s.topk_k >= max_req_k)) {
                batch_vslot = &s;
            }
            const auto& cd = dflash_commit_draft_batch_graphs_[bidx][blk_idx][mode_idx];
            if (cd.exec != nullptr && cd.block_size == blk) {
                batch_cdslot = &cd;
            }
        }
    }
    const bool use_gpu_ple = weights_.ple_table_on_gpu() && (ple_hash_consts_dev_ != nullptr);
    const size_t bt_stride = (batch_vslot != nullptr) ? SessionGeometry::kMaxPagesPerSequence : max_pages;
    const int gdn_mode =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
        (gdn_ssm_slot_map_dev_ != nullptr)
            ? ((dflash_configured_gdn_mode_ >= 2 || blk >= 4) ? dflash_configured_gdn_mode_ : 0)
            : 0;
#else
        0;
#endif

    // Pack single pinned DFlash2BatchVerifyMetaSlab (~2.1 KiB) with zero heap allocations!
    DFlash2BatchVerifyMetaSlab& h = *dflash_batch_meta_host_;
    h.batch_size = static_cast<int32_t>(B);
    h.active_batch_size = static_cast<int32_t>(B_active);
    h.block_size = blk;
    h.draft_len = K;
    h.src_draft_stride = any_device_draft ? in.device_draft_stride : 0;
    h.is_stochastic = in.is_stochastic ? 1 : 0;

    for (size_t b = 0; b < B; ++b) {
        if (b < B_active) {
            const auto& l = in.lanes[b];
            h.anchor_tok[b] = l.anchor_tok;
            h.ple_prior[b][0] = l.ple_prior[0];
            h.ple_prior[b][1] = l.ple_prior[1];
            h.state_index[b] = static_cast<int32_t>(l.state_slot);
            h.kv_slot[b] = static_cast<int32_t>(l.state_slot);
            h.start_pos[b] = static_cast<int32_t>(l.start_pos);
            h.kv_valid_start[b] = static_cast<int32_t>(l.kv_valid_start);
            h.seq_len[b] = static_cast<int32_t>(l.start_pos + static_cast<size_t>(blk));
            h.src_draft_lane[b] = l.device_draft_lane;
            h.temperature[b] = in.is_stochastic ? l.temperature : 0.0f;
            h.top_k[b] = in.is_stochastic ? l.top_k : 1;
            h.top_p[b] = in.is_stochastic ? l.top_p : 1.0f;
            h.has_initial_state[b] = 1u;
            h.is_active[b] = 1u;
            if (l.device_draft_lane < 0) {
                for (int d = 0; d < K; ++d) {
                    h.inline_draft_tokens[b * static_cast<size_t>(K) + static_cast<size_t>(d)] =
                        l.drafts[static_cast<size_t>(d)];
                }
            }
            if (in.is_stochastic) {
                for (int d = 0; d < K; ++d) {
                    const size_t d_idx = b * static_cast<size_t>(K) + static_cast<size_t>(d);
                    h.u_accept[d_idx] = in.host_u_accept[d_idx];
                    h.next_selector_uniforms[d_idx] =
                        (in.host_next_selector_uniforms != nullptr)
                            ? in.host_next_selector_uniforms[d_idx]
                            : 0.5;
                }
                for (int t = 0; t < blk; ++t) {
                    const size_t t_idx = b * static_cast<size_t>(blk) + static_cast<size_t>(t);
                    h.u_sample[t_idx] = in.host_u_sample[t_idx];
                }
            }
        } else {
            // 填充的占位空通道：block_table=-1 且 visible_blocks=0 跳过全部 QSA KV 操作；
            // kv_slot=-1 跳过草稿 KV 提交；kv_valid_start=64 确保草稿中 num_ctx==0。
            h.anchor_tok[b] = 0;
            h.ple_prior[b][0] = q4::PleTable::initial[0];
            h.ple_prior[b][1] = q4::PleTable::initial[1];
            h.state_index[b] = dummy_slot;
            h.kv_slot[b] = -1;
            h.start_pos[b] = 0;
            h.kv_valid_start[b] = 64;
            h.seq_len[b] = blk;
            h.src_draft_lane[b] = -1;
            h.temperature[b] = 0.0f;
            h.top_k[b] = 1;
            h.top_p[b] = 1.0f;
            h.has_initial_state[b] = 1u;
            h.is_active[b] = 0u;
            for (int d = 0; d < K; ++d) {
                const size_t d_idx = b * static_cast<size_t>(K) + static_cast<size_t>(d);
                h.inline_draft_tokens[d_idx] = 0;
                h.u_accept[d_idx] = 0.5;
                h.next_selector_uniforms[d_idx] = 0.5;
            }
            for (int t = 0; t < blk; ++t) {
                h.u_sample[b * static_cast<size_t>(blk) + static_cast<size_t>(t)] = 0.5;
            }
        }
    }

    if (!in.is_stochastic && cfg_.dflash_sync_greedy && cfg_.enable_cuda_graphs && B_active >= 2u) {
        pack_dflash_greedy_limits(h, in);
    }

    // Use CPU PLE when the table is not GPU-resident.
    if (!use_gpu_ple) {
        if (any_device_draft) {
            Q4_CHECK(cudaMemcpyAsync(
                dflash_draft_tokens_host_, dflash_draft_tokens_dev_,
                dflash_max_batch_size() * kEngineDFlash2MaxDraftLen * sizeof(int32_t),
                cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
        }
        std::array<int64_t, kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxBlockSize> host_toks{};
        std::array<q4::PleTable::History, kEngineDFlash2MaxVerifyBatch> ple_priors{};
        for (size_t b = 0; b < B; ++b) {
            ple_priors[b] = {h.ple_prior[b][0], h.ple_prior[b][1]};
            if (b < B_active) {
                const auto& l = in.lanes[b];
                host_toks[b] = l.anchor_tok;
                for (int d = 0; d < K; ++d) {
                    const int32_t dtok =
                        (l.device_draft_lane >= 0)
                            ? dflash_draft_tokens_host_[static_cast<size_t>(l.device_draft_lane) *
                                                            static_cast<size_t>(in.device_draft_stride) +
                                                        static_cast<size_t>(d)]
                            : l.drafts[static_cast<size_t>(d)];
                    host_toks[static_cast<size_t>(d + 1) * B + b] = static_cast<int64_t>(dtok);
                }
            }
        }
        stage_ple_step_major_async(
            std::span<const int64_t>(host_toks.data(), static_cast<size_t>(M)),
            B, static_cast<size_t>(blk),
            std::span<const q4::PleTable::History>(ple_priors.data(), B),
            {});
    }

    // 1. 单次锁页主机到设备连续缓冲区传输（约 2.1 KiB）。
    Q4_CHECK(cudaMemcpyAsync(dflash_batch_meta_dev_, dflash_batch_meta_host_,
                             sizeof(DFlash2BatchVerifyMetaSlab),
                             cudaMemcpyHostToDevice, primary_stream_));

    // 2. Dirty-only block_table H2D transfers (0 transfers in steady state on graphed path!).
    if (batch_vslot != nullptr) {
        for (size_t b = 0; b < B_active; ++b) {
            const auto& l = in.lanes[b];
            stage_dflash_page_row(b, l.pages, l.block_table_dirty || did_capture, DFlashPageRow::Batch);
        }
        for (size_t b = B_active; b < B; ++b) {
            stage_dflash_page_row(b, {}, false, DFlashPageRow::Batch);
        }
    } else {
        // Eager fallback: pack compact [B, max_pages] into pinned host buffer & transfer once.
        std::fill_n(dflash_batch_bt_host_, B * bt_stride, -1);
        for (size_t b = 0; b < B_active; ++b) {
            const size_t cp = std::min(in.lanes[b].pages.size(), bt_stride);
            if (cp > 0) {
                std::copy_n(in.lanes[b].pages.data(), cp, dflash_batch_bt_host_ + b * bt_stride);
            }
        }
        Q4_CHECK(cudaMemcpyAsync(dflash_io_block_table_, dflash_batch_bt_host_,
                                 B * bt_stride * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        dflash_page_rows_.fill(DFlashPageRow::Unknown);
    }

    // When using GPU PLE + captured verify graph, dflash_prepare_batch_verify_kernel<true>
    // is ALREADY folded inside batch_vslot (zero external prepare launch!).
    if (batch_vslot == nullptr || !use_gpu_ple) {
        if (use_gpu_ple) {
            dflash_prepare_batch_verify_kernel<true><<<1, 256, 0, primary_stream_>>>(
                dflash_batch_meta_dev_, dflash_draft_tokens_dev_,
                dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
                dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_, dflash_sel_uniforms_dev_,
                ple_hash_consts_dev_, weights_.ple_table_gpu(), weights_.ple_staging().device_raw());
            Q4_CHECK_CUDA_LAUNCH();
        } else {
            dflash_prepare_batch_verify_kernel<false><<<1, 256, 0, primary_stream_>>>(
                dflash_batch_meta_dev_, dflash_draft_tokens_dev_,
                dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
                dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_, dflash_sel_uniforms_dev_,
                nullptr, nullptr, nullptr);
            Q4_CHECK_CUDA_LAUNCH();
        }
        Q4_CHECK(cudaGetLastError());
    }

    bool next_draft_launched = false;
    if (batch_vslot != nullptr) {
        auto replay_scope = arena_.scope();
        if (in.is_stochastic) {
            float* topk_vals = arena_.alloc<float>(
                static_cast<size_t>(M) * static_cast<size_t>(batch_vslot->topk_k));
            int32_t* topk_ids = arena_.alloc<int32_t>(
                static_cast<size_t>(M) * static_cast<size_t>(batch_vslot->topk_k));
            if (topk_vals != batch_vslot->topk_vals || topk_ids != batch_vslot->topk_ids) {
                throw std::logic_error(
                    "Q4Engine::forward_decode_dflash_verify_batch: arena topk address drift");
            }
        }
        Q4_CHECK(cudaGraphLaunch(batch_vslot->exec, primary_stream_));
        dflash_verify_done_evt_.record(primary_stream_);
        if (batch_vslot->deferred_rollback) {
            dflash_rollback_fork_evt_.record(primary_stream_);
            Q4_CHECK(cudaStreamWaitEvent(
                dflash_precommit_stream_, dflash_rollback_fork_evt_.handle, 0));
            launch_dflash_verify_rollback_impl(
                dflash_io_state_indices_, nullptr, static_cast<int>(B), K, snap_base, snap_stride,
                gdn_mode, blk, nullptr, 0, dflash_precommit_stream_);
            dflash_rollback_join_evt_.record(dflash_precommit_stream_);
            dflash_rollback_in_flight_ = true;
        }
        if (in.launch_next_draft) {
            if (batch_cdslot != nullptr) {
                Q4_CHECK(cudaGraphLaunch(batch_cdslot->exec, primary_stream_));
                next_draft_launched = true;
            } else {
                DFlash2DraftParams dp{};
                dp.target_embed_tokens = weights_.embed_tokens();
                dp.target_lm_head = weights_.lm_head();
                dp.anchor_token_ids = dflash_next_anchor_dev_;
                dp.kv_slots = dflash_kv_slots_dev_;
                dp.prefix_lens = dflash_next_prefix_len_dev_;
                dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
                dp.batch_size = static_cast<int>(B);
                dp.block_size = blk;
                dp.greedy = !in.is_stochastic;
                dp.temperatures = in.is_stochastic ? dflash_temps_dev_ : nullptr;
                dp.top_ps = in.is_stochastic ? dflash_top_ps_dev_ : nullptr;
                dp.selector_uniforms = in.is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
                dp.out_draft_tokens = dflash_draft_tokens_dev_;
                dp.out_cand_ids = in.is_stochastic ? dflash_cand_ids_dev_ : nullptr;
                dp.out_draft_probs = in.is_stochastic ? dflash_draft_probs_dev_ : nullptr;
                dp.out_expected_accept = dflash_expected_accept_dev_;
                dp.num_sms = q4_get_device_sm_count();
                if (cfg_.enable_dual_stream) {
                    dp.aux_stream = aux_stream_.handle;
                    dp.aux_blas = aux_blas_.handle;
                    dp.fork_event = dflash_aux_fork_evt_.handle;
                    dp.join_event = dflash_aux_join_evt_.handle;
                }
                dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
                if (in.is_stochastic) {
                    dflash_scatter_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                        dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                        dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                        static_cast<int>(B), K, static_cast<int>(cfg_.max_resident_states));
                    Q4_CHECK(cudaGetLastError());
                }
                next_draft_launched = true;
            }
            dflash_wait_rollback_if_needed();
        }
        Q4_CHECK(cudaEventSynchronize(dflash_verify_done_evt_.handle));
    } else {
        auto batch_scope = arena_.scope();
        const bool prof = enable_stage_profile_;
        const bool use_fused_topk = all_fused_topk && (M <= kLmHeadMaxBatchM);
        float* topk_vals = use_fused_topk
            ? arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(max_req_k))
            : nullptr;
        int32_t* topk_ids = use_fused_topk
            ? arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(max_req_k))
            : nullptr;
        q4::BF16* logits = (in.is_stochastic && !use_fused_topk)
            ? arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kVocab)
            : nullptr;

        EngineForwardInputs fwd{};
        fwd.token_ids = dflash_io_token_ids_;
        fwd.positions = dflash_io_positions_;
        fwd.positions_i32 = dflash_io_positions_i32_;
        fwd.seq_ids = dflash_io_seq_ids_;
        fwd.state_indices = dflash_io_state_indices_;
        fwd.cu_seqlens_q = dflash_io_cu_seqlens_q_;
        fwd.seq_lens = dflash_io_seq_lens_;
        fwd.visible_blocks = dflash_io_visible_blocks_;
        fwd.block_table = dflash_io_block_table_;
        fwd.has_initial_states = dflash_io_has_initial_states_;
        fwd.num_seqs = static_cast<int>(B);
        fwd.total_tokens = M;
        fwd.max_pages = static_cast<int>(bt_stride);
        fwd.max_visible_blocks = max_vis;
        fwd.sampling.greedy = !in.is_stochastic;

        EngineForwardOutputs fout{};
        fout.out_token_ids = in.is_stochastic ? nullptr : dflash_verify_out_tokens_;
        fout.out_logits = logits;
        fout.out_topk_vals = topk_vals;
        fout.out_topk_ids = topk_ids;
        fout.topk_k = use_fused_topk ? max_req_k : 0;
        fout.out_dflash_aux = dflash_verify_aux_buf_;
        fout.dflash_aux_row_offset = 0;
        fout.all_token_outputs = true;

        const bool use_precommit = dflash_precommit_enabled_;
        {
            ScopedDFlashGdnModeGuard gdn_guard(dflash_gdn_verify_mode_, gdn_mode);
            ScopedDFlashPrecommitGuard pc_guard(
                dflash_precommit_active_, dflash_precommit_batch_size_, dflash_precommit_block_size_,
                use_precommit, static_cast<int>(B), blk);
            run_forward_impl(fwd, fout, /*is_decode=*/true, /*in_graph_capture=*/false, snap_base);
        }

        const size_t t_vr = __builtin_expect(prof, 0) ? stage_prof_record_event(primary_stream_) : 0u;
        if (!in.is_stochastic) {
            launch_dflash_batch_greedy(static_cast<int>(B), K);
            Q4_CHECK(cudaGetLastError());
        } else if (use_fused_topk) {
            dflash_verify_stochastic_from_topk_kernel<true><<<static_cast<int>(B), blk * 32, 0, primary_stream_>>>(
                topk_vals, topk_ids, dflash_io_draft_tokens_,
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                dflash_io_state_indices_, static_cast<int>(cfg_.max_resident_states),
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_,
                static_cast<int>(B), K, max_req_k, static_cast<int>(B), dflash_verify_start_pos_dev_,
                dflash_verify_result_dev_, dflash_commit_count_dev_,
                dflash_accepted_dev_, dflash_next_anchor_dev_, dflash_next_prefix_len_dev_);
            Q4_CHECK(cudaGetLastError());
        } else {
            dflash_gather_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                dflash_io_state_indices_,
                dflash_cand_ids_dev_, dflash_draft_probs_dev_,
                static_cast<int>(B), K, static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK(cudaGetLastError());
            std::vector<uint16_t> h_logits(static_cast<size_t>(M) * kVocab);
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen> h_drafts_cpu{};
            std::vector<int32_t> h_cands(B * static_cast<size_t>(K) * kEngineDFlash2SelectorTopK);
            std::vector<float> h_q(B * static_cast<size_t>(K) * kEngineDFlash2SelectorTopK);
            Q4_CHECK(cudaMemcpyAsync(h_logits.data(), logits,
                                     h_logits.size() * sizeof(uint16_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(h_drafts_cpu.data(), dflash_io_draft_tokens_,
                                     B * static_cast<size_t>(K) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(h_cands.data(), dflash_cand_ids_dev_,
                                     h_cands.size() * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(h_q.data(), dflash_draft_probs_dev_,
                                     h_q.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> h_acc{};
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> h_cc{};
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> h_next_anc{};
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> h_next_pl{};
            for (size_t b = 0; b < B; ++b) {
                dflash_verify_result_host_[b] = dflash_verify_full_vocab_lossless_cpu(
                    h_logits.data(), static_cast<int>(b), static_cast<int>(B), K,
                    h_drafts_cpu.data() + b * static_cast<size_t>(K),
                    h_cands.data() + b * static_cast<size_t>(K) * kEngineDFlash2SelectorTopK,
                    h_q.data() + b * static_cast<size_t>(K) * kEngineDFlash2SelectorTopK,
                    h.temperature[b], h.top_k[b], h.top_p[b],
                    h.u_accept + b * static_cast<size_t>(K),
                    h.u_sample + b * static_cast<size_t>(blk));
                h_acc[b] = dflash_verify_result_host_[b].accepted;
                h_cc[b] = h_acc[b] + 1;
                h_next_anc[b] = dflash_verify_result_host_[b].emitted_token;
                h_next_pl[b] = h.start_pos[b] + h_cc[b];
            }
            Q4_CHECK(cudaMemcpyAsync(dflash_verify_result_dev_, dflash_verify_result_host_,
                                     B * sizeof(DFlash2VerifyDeviceOutput),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_accepted_dev_, h_acc.data(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_commit_count_dev_, h_cc.data(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_next_anchor_dev_, h_next_anc.data(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_next_prefix_len_dev_, h_next_pl.data(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
        }

        const bool eager_overlap = dflash_overlap_rollback_enabled_for_batch(static_cast<int>(B)) && !prof;
        if (!eager_overlap) {
            launch_dflash_verify_rollback_impl(
                dflash_io_state_indices_, nullptr, static_cast<int>(B), K, snap_base, snap_stride,
                gdn_mode, blk);
            if (__builtin_expect(prof, 0)) {
                stage_prof_add_span(StageProfileId::VerifyRollback, t_vr,
                                    stage_prof_record_event(primary_stream_));
            }
        }
        const size_t t_dfc = __builtin_expect(prof, 0) ? stage_prof_record_event(primary_stream_) : 0u;
        const bool precommit_done = (use_precommit && dflash_precommit_in_flight_);
        if (precommit_done) {
            Q4_CHECK(cudaStreamWaitEvent(primary_stream_, dflash_precommit_join_evt_.handle, 0));
            dflash_precommit_in_flight_ = false;
        }
        if (eager_overlap) {
            Q4_CHECK(cudaMemcpyAsync(dflash_prev_expected_accept_host_, dflash_expected_accept_dev_,
                                     dflash_verify_snapshot_bytes((!in.is_stochastic || use_fused_topk) ? B : 0u),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            dflash_verify_done_evt_.record(primary_stream_);
            dflash_rollback_fork_evt_.record(primary_stream_);
            Q4_CHECK(cudaStreamWaitEvent(
                dflash_precommit_stream_, dflash_rollback_fork_evt_.handle, 0));
            launch_dflash_verify_rollback_impl(
                dflash_io_state_indices_, nullptr, static_cast<int>(B), K, snap_base, snap_stride,
                gdn_mode, blk, nullptr, 0, dflash_precommit_stream_);
            dflash_rollback_join_evt_.record(dflash_precommit_stream_);
            dflash_rollback_in_flight_ = true;
        }
        if (precommit_done) {
            dflash_model_->scatter_precomputed_kv_device(
                static_cast<int>(B), blk, dflash_commit_count_dev_, dflash_kv_slots_dev_,
                dflash_verify_start_pos_dev_, primary_stream_);
        } else {
            dflash_model_->commit_context_kv_batch_device(
                dflash_verify_aux_buf_, static_cast<int>(B), blk,
                dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                primary_blas_.handle, primary_stream_);
        }
        if (__builtin_expect(prof, 0)) {
            stage_prof_add_span(StageProfileId::DFlashCommit, t_dfc,
                                stage_prof_record_event(primary_stream_));
        }
        if (!eager_overlap) {
            Q4_CHECK(cudaMemcpyAsync(dflash_prev_expected_accept_host_, dflash_expected_accept_dev_,
                                     dflash_verify_snapshot_bytes((!in.is_stochastic || use_fused_topk) ? B : 0u),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            dflash_verify_done_evt_.record(primary_stream_);
        }
        if (in.launch_next_draft) {
            const size_t t_dfd = __builtin_expect(prof, 0) ? stage_prof_record_event(primary_stream_) : 0u;
            DFlash2DraftParams dp{};
            dp.target_embed_tokens = weights_.embed_tokens();
            dp.target_lm_head = weights_.lm_head();
            dp.anchor_token_ids = dflash_next_anchor_dev_;
            dp.kv_slots = dflash_kv_slots_dev_;
            dp.prefix_lens = dflash_next_prefix_len_dev_;
            dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
            dp.batch_size = static_cast<int>(B);
            dp.block_size = blk;
            dp.greedy = !in.is_stochastic;
            dp.temperatures = in.is_stochastic ? dflash_temps_dev_ : nullptr;
            dp.top_ps = in.is_stochastic ? dflash_top_ps_dev_ : nullptr;
            dp.selector_uniforms = in.is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
            dp.out_draft_tokens = dflash_draft_tokens_dev_;
            dp.out_cand_ids = in.is_stochastic ? dflash_cand_ids_dev_ : nullptr;
            dp.out_draft_probs = in.is_stochastic ? dflash_draft_probs_dev_ : nullptr;
            dp.out_expected_accept = dflash_expected_accept_dev_;
            dp.num_sms = q4_get_device_sm_count();
            if (cfg_.enable_dual_stream) {
                dp.aux_stream = aux_stream_.handle;
                dp.aux_blas = aux_blas_.handle;
                dp.fork_event = dflash_aux_fork_evt_.handle;
                dp.join_event = dflash_aux_join_evt_.handle;
            }
            dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
            if (in.is_stochastic) {
                dflash_scatter_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                    dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                    dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                    static_cast<int>(B), K, static_cast<int>(cfg_.max_resident_states));
                Q4_CHECK(cudaGetLastError());
            }
            if (__builtin_expect(prof, 0)) {
                stage_prof_add_span(StageProfileId::DFlashDraft, t_dfd,
                                    stage_prof_record_event(primary_stream_));
            }
            next_draft_launched = true;
            dflash_wait_rollback_if_needed();
        }
        if (__builtin_expect(prof, 0)) {
            const auto t0_sync = std::chrono::steady_clock::now();
            stage_prof_flush_events(/*count_step=*/true);
            const auto t1_sync = std::chrono::steady_clock::now();
            record_host_sync_us(
                std::chrono::duration<double, std::micro>(t1_sync - t0_sync).count());
        } else {
            Q4_CHECK(cudaEventSynchronize(dflash_verify_done_evt_.handle));
        }
    }

    DFlash2VerifyBatchResult out{};
    out.batch_size = static_cast<int>(B_active);
    out.bucket_batch_size = static_cast<int>(B);
    const size_t df_max_b = dflash_max_batch_size();
    for (size_t b = 0; b < B_active; ++b) {
        const auto& dvo = dflash_verify_result_host_[b];
        if (dvo.accepted < 0 || dvo.accepted > K) {
            throw std::runtime_error(
                "Q4Engine::forward_decode_dflash_verify_batch: invalid accepted count");
        }
        auto& lr = out.lanes[b];
        lr.drafted = dvo.drafted;
        lr.accepted = dvo.accepted;
        lr.rejected = dvo.rejected;
        lr.emitted_token = dvo.emitted_token;
        for (size_t i = 0; i < kEngineDFlash2MaxBlockSize; ++i) {
            lr.committed_tokens[i] = dvo.committed_tokens[i];
        }
        lr.next_draft_launched = next_draft_launched;
        const int32_t src_lane = in.lanes[b].device_draft_lane;
        lr.expected_accept =
            (src_lane >= 0 && static_cast<size_t>(src_lane) < df_max_b &&
             dflash_prev_expected_accept_host_ != nullptr)
                ? dflash_prev_expected_accept_host_[src_lane]
                : in.lanes[b].host_inline_expected_accept;
    }
    return out;
#endif
}

bool Q4Engine::ensure_dflash_ragged_graph_captured(size_t batch_size,
                                                   int total_tokens,
                                                   bool is_stochastic,
                                                   int top_k,
                                                   int vis_tier) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!cfg_.enable_cuda_graphs || enable_stage_profile_ || !dflash_runtime_ready()) {
        return false;
    }
    if (batch_size < 2u || batch_size > kEngineDFlash2MaxVerifyBatch ||
        batch_size > dflash_max_batch_size()) {
        return false;
    }
    if (total_tokens < static_cast<int>(batch_size) ||
        total_tokens > static_cast<int>(batch_size * kEngineDFlash2MaxBlockSize)) {
        return false;
    }
    if (is_stochastic) {
        if (top_k < 1 || top_k > 64 || total_tokens > kLmHeadMaxBatchM) return false;
    }
    const int vtier = std::clamp(vis_tier, 0, static_cast<int>(kDFlashVisTiers) - 1);
    const int cap_k = is_stochastic ? dflash_capture_topk_bucket(top_k) : 0;
    const uint64_t key =
        dflash_ragged_graph_key(batch_size, total_tokens, vtier, is_stochastic, cap_k);
    auto it = dflash_verify_ragged_graphs_.find(key);
    if (it != dflash_verify_ragged_graphs_.end()) {
        return (!it->second.failed && it->second.exec != nullptr);
    }
    if (dflash_verify_ragged_graphs_.size() >= kDFlashRaggedGraphCacheMaxEntries) {
        return false;
    }

    DFlashGraphSlot& vslot = dflash_verify_ragged_graphs_[key];
    const int B = static_cast<int>(batch_size);
    const int M = total_tokens;
    const int snap_base = static_cast<int>(dflash_snap_base());
    const int snap_stride = static_cast<int>(spec_snapshot_stride());
    const int dummy_state = static_cast<int>(cfg_.max_resident_states);
    const size_t bt_stride = SessionGeometry::kMaxPagesPerSequence;
    const bool use_gpu_ple = weights_.ple_table_on_gpu() && (ple_hash_consts_dev_ != nullptr);
    const bool use_precommit = dflash_precommit_enabled_;
    const int gdn_mode =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
        (gdn_ssm_slot_map_dev_ != nullptr) ? 2 : 0;
#else
        0;
#endif
    const int max_vis_cap = static_cast<int>(std::min<size_t>(
        static_cast<size_t>(dflash_vis_cap_for_tier(vtier)),
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));

    // 录制前先写入合法的占位不规则连续缓冲区数据（满足 sum(len_b) == M 且 len_b 在 [1..8] 内）。
    DFlash2BatchVerifyMetaSlab& h = *dflash_batch_meta_host_;
    clear_graph_metadata(&h);
    h.batch_size = B;
    h.active_batch_size = B;
    h.block_size = 0;
    h.draft_len = 0;
    h.src_draft_stride = 0;
    h.is_stochastic = is_stochastic ? 1 : 0;
    h.total_tokens = M;
    const int q_len = M / B;
    const int r_len = M % B;
    int running_cu = 0;
    for (int b = 0; b < B; ++b) {
        const int len_b = q_len + ((b < r_len) ? 1 : 0);
        h.cu_seqlens_q[b] = running_cu;
        h.lane_block_size[b] = len_b;
        running_cu += len_b;
        h.ple_prior[b][0] = q4::PleTable::eos;
        h.ple_prior[b][1] = q4::PleTable::eos;
        h.state_index[b] = dummy_state;
        h.start_pos[b] = 0;
        h.kv_slot[b] = 0;
        h.kv_valid_start[b] = 0;
        h.seq_len[b] = len_b;
        h.src_draft_lane[b] = -1;
        h.temperature[b] = is_stochastic ? 1.0f : 0.0f;
        h.top_k[b] = is_stochastic ? cap_k : 0;
        h.top_p[b] = 1.0f;
        h.has_initial_state[b] = 1u;
        h.is_active[b] = 0u;
    }
    h.cu_seqlens_q[B] = running_cu;
    for (size_t i = 0; i < kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen; ++i) {
        h.u_accept[i] = 0.5;
    }
    for (size_t i = 0; i < kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxBlockSize; ++i) {
        h.u_sample[i] = 0.5;
    }
    Q4_CHECK(cudaMemcpyAsync(dflash_batch_meta_dev_, &h, sizeof(DFlash2BatchVerifyMetaSlab),
                             cudaMemcpyHostToDevice, primary_stream_));
    for (size_t b = 0; b < batch_size; ++b) {
        int32_t* bt_row = dflash_batch_bt_host_ + b * bt_stride;
        bt_row[0] = 0;
        Q4_CHECK(cudaMemcpyAsync(dflash_io_block_table_ + b * bt_stride, bt_row,
                                 sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
        dflash_page_rows_[b] = DFlashPageRow::Unknown;
    }
    if (!use_gpu_ple) {
        dflash_prepare_ragged_verify_kernel<false><<<1, 256, 0, primary_stream_>>>(
            dflash_batch_meta_dev_, dflash_draft_tokens_dev_,
            dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
            dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
            dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
            dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
            dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
            samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
            samp_u_accept_dev_, samp_u_sample_dev_, dflash_sel_uniforms_dev_,
            nullptr, nullptr, nullptr);
        Q4_CHECK_CUDA_LAUNCH();
    }
    dflash_wait_precommit_if_needed();
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));

    auto cap_scope = arena_.scope();
    float* cap_topk_vals = is_stochastic
        ? arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(cap_k))
        : nullptr;
    int32_t* cap_topk_ids = is_stochastic
        ? arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(cap_k))
        : nullptr;

    Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
    {
        if (use_gpu_ple) {
            dflash_prepare_ragged_verify_kernel<true><<<1, 256, 0, primary_stream_>>>(
                dflash_batch_meta_dev_, dflash_draft_tokens_dev_,
                dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
                dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_, dflash_sel_uniforms_dev_,
                ple_hash_consts_dev_, weights_.ple_table_gpu(), weights_.ple_staging().device_raw());
            Q4_CHECK_CUDA_LAUNCH();
        }

        EngineForwardInputs cap_in{};
        cap_in.token_ids = dflash_io_token_ids_;
        cap_in.positions = dflash_io_positions_;
        cap_in.positions_i32 = dflash_io_positions_i32_;
        cap_in.seq_ids = dflash_io_seq_ids_;
        cap_in.state_indices = dflash_io_state_indices_;
        cap_in.cu_seqlens_q = dflash_io_cu_seqlens_q_;
        cap_in.seq_lens = dflash_io_seq_lens_;
        cap_in.visible_blocks = dflash_io_visible_blocks_;
        cap_in.block_table = dflash_io_block_table_;
        cap_in.has_initial_states = dflash_io_has_initial_states_;
        cap_in.num_seqs = B;
        cap_in.total_tokens = M;
        cap_in.max_pages = static_cast<int>(bt_stride);
        cap_in.max_visible_blocks = max_vis_cap;
        cap_in.sampling.greedy = !is_stochastic;

        EngineForwardOutputs cap_out{};
        cap_out.out_token_ids = is_stochastic ? nullptr : dflash_verify_out_tokens_;
        cap_out.out_topk_vals = cap_topk_vals;
        cap_out.out_topk_ids = cap_topk_ids;
        cap_out.topk_k = cap_k;
        cap_out.out_dflash_aux = dflash_verify_aux_buf_;
        cap_out.dflash_aux_row_offset = 0;
        cap_out.all_token_outputs = true;

        {
            ScopedDFlashGdnModeGuard gdn_guard(dflash_gdn_verify_mode_, gdn_mode);
            ScopedDFlashPrecommitGuard pc_guard(
                dflash_precommit_active_, dflash_precommit_batch_size_, dflash_precommit_block_size_,
                use_precommit, B, 0);
            ScopedDFlashRaggedGuard rag_guard(
                dflash_verify_is_ragged_, dflash_precommit_is_ragged_, dflash_precommit_total_tokens_,
                /*enable=*/true, M);
            run_forward_impl(cap_in, cap_out, /*is_decode=*/true, /*in_graph_capture=*/true, snap_base);
        }

        if (!is_stochastic) {
            launch_dflash_batch_greedy(B, /*draft_len=*/-1);
        } else {
            dflash_gather_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                dflash_io_state_indices_,
                dflash_cand_ids_dev_, dflash_draft_probs_dev_,
                B, static_cast<int>(kEngineDFlash2MaxDraftLen),
                static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK_CUDA_LAUNCH();
            dflash_verify_stochastic_ragged_from_topk_kernel<<<B, 256, 0, primary_stream_>>>(
                cap_topk_vals, cap_topk_ids, dflash_io_draft_tokens_,
                dflash_cand_ids_dev_, dflash_draft_probs_dev_,
                dflash_io_cu_seqlens_q_,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_,
                B, cap_k, dflash_verify_start_pos_dev_,
                dflash_verify_result_dev_, dflash_commit_count_dev_,
                dflash_accepted_dev_, dflash_next_anchor_dev_, dflash_next_prefix_len_dev_);
            Q4_CHECK_CUDA_LAUNCH();
        }

        launch_dflash_verify_rollback_impl(
            dflash_io_state_indices_, nullptr, B, /*draft_len=*/-1, snap_base, snap_stride,
            gdn_mode, /*gdn_steps=*/0, dflash_io_cu_seqlens_q_, M);

        if (use_precommit && dflash_precommit_in_flight_) {
            Q4_CHECK(cudaStreamWaitEvent(primary_stream_, dflash_precommit_join_evt_.handle, 0));
            dflash_precommit_in_flight_ = false;
            dflash_model_->scatter_precomputed_kv_ragged_device(
                M, B, dflash_io_cu_seqlens_q_, dflash_io_seq_ids_,
                dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                primary_stream_);
        } else {
            dflash_model_->commit_context_kv_ragged_device(
                dflash_verify_aux_buf_, M, B, dflash_io_cu_seqlens_q_, dflash_io_seq_ids_,
                dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                primary_blas_.handle, primary_stream_);
        }

        Q4_CHECK(cudaMemcpyAsync(dflash_prev_expected_accept_host_, dflash_expected_accept_dev_,
                                 dflash_verify_snapshot_bytes(batch_size),
                                 cudaMemcpyDeviceToHost, primary_stream_));

        const cudaError_t cap_end = cudaStreamEndCapture(primary_stream_, &vslot.graph);
        if (cap_end == cudaSuccess && vslot.graph != nullptr) {
            const cudaError_t inst = cudaGraphInstantiate(&vslot.exec, vslot.graph, 0);
            if (inst == cudaSuccess) {
                vslot.topk_vals = cap_topk_vals;
                vslot.topk_ids = cap_topk_ids;
                vslot.topk_k = cap_k;
                vslot.block_size = M;
                return true;
            }
            cudaGraphDestroy(vslot.graph);
            vslot.graph = nullptr;
        }
        vslot.failed = true;
    }
    return false;
#else
    (void)batch_size;
    (void)total_tokens;
    (void)is_stochastic;
    (void)top_k;
    (void)vis_tier;
    return false;
#endif
}

Q4Engine::DFlash2VerifyBatchResult Q4Engine::forward_decode_dflash_verify_ragged(
    const DFlash2BatchVerifyInputs& in) {
#ifndef Q4_ENGINE_HAS_DFLASH2
    (void)in;
    throw std::runtime_error(
        "Q4Engine::forward_decode_dflash_verify_ragged: built without DFlash2");
#else
    if (!dflash_runtime_ready()) {
        throw std::runtime_error(
            "Q4Engine::forward_decode_dflash_verify_ragged: DFlash2 not enabled");
    }
    const size_t B = in.lanes.size();
    if (B == 0 || B > kEngineDFlash2MaxVerifyBatch || B > dflash_max_batch_size()) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_dflash_verify_ragged: batch size out of range");
    }
    if (B == 1u) {
        return forward_decode_dflash_verify_batch(in);
    }

    dflash_wait_precommit_if_needed();

    std::array<int, kEngineDFlash2MaxVerifyBatch> lane_blk{};
    std::array<int32_t, kEngineDFlash2MaxVerifyBatch + 1u> host_cu{};
    int M = 0;
    int max_vis = 1;
    bool all_fused_topk = in.is_stochastic;
    int max_req_k = 1;
    int max_blk = 1;
    for (size_t b = 0; b < B; ++b) {
        const auto& ln = in.lanes[b];
        const int raw_blk = (ln.block_size > 0) ? ln.block_size : in.block_size;
        const int blk_b = std::clamp(raw_blk, 1, static_cast<int>(kEngineDFlash2MaxBlockSize));
        lane_blk[b] = blk_b;
        host_cu[b] = M;
        M += blk_b;
        if (blk_b > max_blk) max_blk = blk_b;
        const int lv = static_cast<int>((ln.start_pos + static_cast<size_t>(blk_b)) / 4u);
        if (lv > max_vis) max_vis = lv;
        if (in.is_stochastic && ln.temperature > 0.0f) {
            if (ln.top_k < 1 || ln.top_k > 64) {
                all_fused_topk = false;
            } else if (ln.top_k > max_req_k) {
                max_req_k = ln.top_k;
            }
        }
    }
    host_cu[B] = M;

    const int snap_base = static_cast<int>(dflash_snap_base());
    const int snap_stride = static_cast<int>(spec_snapshot_stride());
    const size_t bt_stride = SessionGeometry::kMaxPagesPerSequence;
    const bool use_gpu_ple = weights_.ple_table_on_gpu() && (ple_hash_consts_dev_ != nullptr);
    const int vis_tier = dflash_vis_tier_for(max_vis);
    const int gdn_mode =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
        (gdn_ssm_slot_map_dev_ != nullptr) ? 2 : 0;
#else
        0;
#endif

    // Try cached (B, M, vis_tier, mode, topk_bucket) ragged CUDA Graph (JIT-captured after min_hits
    // to avoid capture stalls for transient probing and transition shapes).
    static const uint32_t kRaggedGraphMinHits = []() -> uint32_t {
        const char* v = std::getenv("Q4_DFLASH_RAGGED_GRAPH_MIN_HITS");
        if (v && v[0]) {
            const int n = std::atoi(v);
            return (n <= 0) ? 0u : static_cast<uint32_t>(n);
        }
        return 8u;
    }();
    DFlashGraphSlot* rag_vslot = nullptr;
    if (!enable_stage_profile_ && cfg_.enable_cuda_graphs && kRaggedGraphMinHits > 0u &&
        (!in.is_stochastic || (all_fused_topk && M <= kLmHeadMaxBatchM))) {
        const int req_k_for_graph = in.is_stochastic ? max_req_k : 0;
        const int cap_k = in.is_stochastic ? dflash_capture_topk_bucket(req_k_for_graph) : 0;
        const uint64_t key =
            dflash_ragged_graph_key(B, M, vis_tier, in.is_stochastic, cap_k);
        auto it = dflash_verify_ragged_graphs_.find(key);
        if (it != dflash_verify_ragged_graphs_.end()) {
            if (!it->second.failed && it->second.exec != nullptr) {
                rag_vslot = &it->second;
            }
        } else {
            const uint32_t hits = ++dflash_ragged_shape_hits_[key];
            if (hits >= kRaggedGraphMinHits &&
                ensure_dflash_ragged_graph_captured(B, M, in.is_stochastic, req_k_for_graph, vis_tier)) {
                auto it2 = dflash_verify_ragged_graphs_.find(key);
                if (it2 != dflash_verify_ragged_graphs_.end() &&
                    !it2->second.failed && it2->second.exec != nullptr) {
                    rag_vslot = &it2->second;
                }
            }
        }
    }

    const int next_draft_blk =
        (in.launch_next_draft && in.block_size >= 2 &&
         static_cast<int>(B) * std::min(in.block_size, static_cast<int>(kEngineDFlash2MaxBlockSize)) <= 32)
            ? std::min(in.block_size, static_cast<int>(kEngineDFlash2MaxBlockSize))
            : 0;
    const int next_draft_k = (next_draft_blk >= 2) ? (next_draft_blk - 1) : 0;

    DFlash2BatchVerifyMetaSlab& h = *dflash_batch_meta_host_;
    h.batch_size = static_cast<int32_t>(B);
    h.active_batch_size = static_cast<int32_t>(B);
    h.block_size = (next_draft_blk >= 2) ? next_draft_blk : max_blk;
    h.draft_len = next_draft_k;
    h.src_draft_stride = in.device_draft_stride;
    h.is_stochastic = in.is_stochastic ? 1 : 0;
    h.total_tokens = M;
    for (size_t b = 0; b <= B; ++b) {
        h.cu_seqlens_q[b] = host_cu[b];
    }

    bool any_device_draft_lane = false;
    for (size_t b = 0; b < B; ++b) {
        const auto& ln = in.lanes[b];
        const int blk_b = lane_blk[b];
        const int K_b = blk_b - 1;
        h.lane_block_size[b] = blk_b;
        h.anchor_tok[b] = ln.anchor_tok;
        h.ple_prior[b][0] = ln.ple_prior[0];
        h.ple_prior[b][1] = ln.ple_prior[1];
        h.state_index[b] = static_cast<int32_t>(ln.state_slot);
        h.start_pos[b] = static_cast<int32_t>(ln.start_pos);
        h.kv_slot[b] = static_cast<int32_t>(ln.state_slot);
        h.kv_valid_start[b] = static_cast<int32_t>(ln.kv_valid_start);
        h.seq_len[b] = static_cast<int32_t>(ln.start_pos + static_cast<size_t>(blk_b));
        h.temperature[b] = in.is_stochastic ? ln.temperature : 0.0f;
        h.top_k[b] = in.is_stochastic ? ln.top_k : 0;
        h.top_p[b] = in.is_stochastic ? ln.top_p : 1.0f;
        h.has_initial_state[b] = 1u;
        h.is_active[b] = 1u;

        if (K_b > 0 && ln.device_draft_lane >= 0 && in.device_draft_stride >= K_b) {
            h.src_draft_lane[b] = ln.device_draft_lane;
            any_device_draft_lane = true;
        } else {
            h.src_draft_lane[b] = -1;
            int32_t* dst_inline = h.inline_draft_tokens + b * kEngineDFlash2MaxDraftLen;
            for (int d = 0; d < K_b; ++d) {
                dst_inline[d] =
                    (static_cast<size_t>(d) < ln.drafts.size()) ? ln.drafts[static_cast<size_t>(d)] : 0;
            }
            for (int d = K_b; d < static_cast<int>(kEngineDFlash2MaxDraftLen); ++d) {
                dst_inline[d] = 0;
            }
        }
    }
    if (in.is_stochastic) {
        const size_t bk = B * kEngineDFlash2MaxDraftLen;
        const size_t bm = B * kEngineDFlash2MaxBlockSize;
        h.u_accept[0] = 0.0; // Activate the stochastic union member before copy_n/fill_n.
        if (in.host_u_accept != nullptr) {
            std::copy_n(in.host_u_accept, bk, h.u_accept);
        } else {
            std::fill_n(h.u_accept, bk, 0.5);
        }
        if (in.host_u_sample != nullptr) {
            std::copy_n(in.host_u_sample, bm, h.u_sample);
        } else {
            std::fill_n(h.u_sample, bm, 0.5);
        }
        if (next_draft_k > 0) {
            const size_t b_nk = B * static_cast<size_t>(next_draft_k);
            if (in.host_next_selector_uniforms != nullptr) {
                std::copy_n(in.host_next_selector_uniforms, b_nk, h.next_selector_uniforms);
            } else {
                std::fill_n(h.next_selector_uniforms, b_nk, 0.5);
            }
        }
    } else if (cfg_.dflash_sync_greedy && cfg_.enable_cuda_graphs) {
        pack_dflash_greedy_limits(h, in);
    }

    if (!use_gpu_ple) {
        if (any_device_draft_lane) {
            // A preceding uniform graph can leave the latest drafts only on device.
            Q4_CHECK(cudaMemcpyAsync(dflash_draft_tokens_host_, dflash_draft_tokens_dev_,
                                     dflash_max_batch_size() * kEngineDFlash2MaxDraftLen *
                                         sizeof(int32_t), cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
        }
        std::vector<int64_t> host_toks(static_cast<size_t>(M), 0);
        std::vector<int32_t> cu_vec(host_cu.begin(), host_cu.begin() + static_cast<ptrdiff_t>(B + 1u));
        std::vector<q4::PleTable::History> priors(B);
        std::vector<q4::PleTable::History> next_priors(B);
        for (size_t b = 0; b < B; ++b) {
            const auto& ln = in.lanes[b];
            const int row0 = host_cu[b];
            const int K_b = lane_blk[b] - 1;
            priors[b] = ln.ple_prior;
            host_toks[static_cast<size_t>(row0)] = ln.anchor_tok;
            for (int d = 0; d < K_b; ++d) {
                const int32_t dtok =
                    (h.src_draft_lane[b] >= 0)
                        ? dflash_draft_tokens_host_[static_cast<size_t>(h.src_draft_lane[b]) *
                                                        static_cast<size_t>(in.device_draft_stride) +
                                                    static_cast<size_t>(d)]
                        : h.inline_draft_tokens[b * kEngineDFlash2MaxDraftLen + static_cast<size_t>(d)];
                host_toks[static_cast<size_t>(row0 + 1 + d)] = static_cast<int64_t>(dtok);
            }
        }
        stage_ple_async(host_toks, cu_vec, priors, next_priors);
    }

    Q4_CHECK(cudaMemcpyAsync(dflash_batch_meta_dev_, &h, sizeof(DFlash2BatchVerifyMetaSlab),
                             cudaMemcpyHostToDevice, primary_stream_));

    // Dirty-only block_table H2D per lane.
    for (size_t b = 0; b < B; ++b) {
        const auto& ln = in.lanes[b];
        stage_dflash_page_row(b, ln.pages, ln.block_table_dirty, DFlashPageRow::Batch);
    }

    if (rag_vslot == nullptr || !use_gpu_ple) {
        if (use_gpu_ple) {
            dflash_prepare_ragged_verify_kernel<true><<<1, 256, 0, primary_stream_>>>(
                dflash_batch_meta_dev_, dflash_draft_tokens_dev_,
                dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
                dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_, dflash_sel_uniforms_dev_,
                ple_hash_consts_dev_, weights_.ple_table_gpu(), weights_.ple_staging().device_raw());
            Q4_CHECK_CUDA_LAUNCH();
        } else {
            dflash_prepare_ragged_verify_kernel<false><<<1, 256, 0, primary_stream_>>>(
                dflash_batch_meta_dev_, dflash_draft_tokens_dev_,
                dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                dflash_io_draft_tokens_, dflash_kv_slots_dev_, dflash_kv_valid_starts_dev_,
                dflash_verify_start_pos_dev_, dflash_temps_dev_, dflash_top_ps_dev_,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_, dflash_sel_uniforms_dev_,
                nullptr, nullptr, nullptr);
            Q4_CHECK_CUDA_LAUNCH();
        }
        Q4_CHECK(cudaGetLastError());
    }

    // Helper launching pipelined GPU next-step draft (with cached CUDA Graph!) right after
    // verify_done_evt_ BEFORE host sync so CPU commit overlaps 100% with GPU drafting!
    auto launch_pipelined_ragged_next_draft = [&]() -> bool {
        if (next_draft_blk < 2) return false;
        const int mode_idx = in.is_stochastic ? 1 : 0;
        if (!enable_stage_profile_ && cfg_.enable_cuda_graphs &&
            (next_draft_blk == 2 || next_draft_blk == 4 || next_draft_blk == 8)) {
            const uint64_t dkey =
                (static_cast<uint64_t>(B) << 16) | (static_cast<uint64_t>(next_draft_blk) << 4) |
                static_cast<uint64_t>(mode_idx);
            const int b_idx = dflash_batch_bucket_idx(B, next_draft_blk, in.is_stochastic);
            const int blk_idx = dflash_batch_blk_idx(next_draft_blk);
            DFlashGraphSlot& cdslot =
                (b_idx >= 0 && blk_idx >= 0)
                    ? dflash_commit_draft_batch_graphs_[b_idx][blk_idx][mode_idx]
                    : dflash_draft_ragged_graphs_[dkey];
            if ((cdslot.exec == nullptr || cdslot.block_size != next_draft_blk) && !cdslot.failed) {
                if (cdslot.exec) { cudaGraphExecDestroy(cdslot.exec); cdslot.exec = nullptr; }
                if (cdslot.graph) { cudaGraphDestroy(cdslot.graph); cdslot.graph = nullptr; }
                cdslot.block_size = 0;
                Q4_CHECK(cudaStreamSynchronize(primary_stream_));
                Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
                {
                    DFlash2DraftParams dp{};
                    dp.target_embed_tokens = weights_.embed_tokens();
                    dp.target_lm_head = weights_.lm_head();
                    dp.anchor_token_ids = dflash_next_anchor_dev_;
                    dp.kv_slots = dflash_kv_slots_dev_;
                    dp.prefix_lens = dflash_next_prefix_len_dev_;
                    dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
                    dp.batch_size = static_cast<int>(B);
                    dp.block_size = next_draft_blk;
                    dp.greedy = !in.is_stochastic;
                    dp.temperatures = in.is_stochastic ? dflash_temps_dev_ : nullptr;
                    dp.top_ps = in.is_stochastic ? dflash_top_ps_dev_ : nullptr;
                    dp.selector_uniforms = in.is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
                    dp.out_draft_tokens = dflash_draft_tokens_dev_;
                    dp.out_cand_ids = in.is_stochastic ? dflash_cand_ids_dev_ : nullptr;
                    dp.out_draft_probs = in.is_stochastic ? dflash_draft_probs_dev_ : nullptr;
                    dp.out_expected_accept = dflash_expected_accept_dev_;
                    dp.num_sms = q4_get_device_sm_count();
                    if (cfg_.enable_dual_stream) {
                        dp.aux_stream = aux_stream_.handle;
                        dp.aux_blas = aux_blas_.handle;
                        dp.fork_event = dflash_aux_fork_evt_.handle;
                        dp.join_event = dflash_aux_join_evt_.handle;
                    }
                    dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
                    if (in.is_stochastic) {
                        dflash_scatter_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                            dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                            dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                            static_cast<int>(B), next_draft_k,
                            static_cast<int>(cfg_.max_resident_states));
                        Q4_CHECK_CUDA_LAUNCH();
                    }
                    const cudaError_t cap_end = cudaStreamEndCapture(primary_stream_, &cdslot.graph);
                    if (cap_end == cudaSuccess && cdslot.graph != nullptr) {
                        const cudaError_t inst = cudaGraphInstantiate(&cdslot.exec, cdslot.graph, 0);
                        cudaGraphDestroy(cdslot.graph);
                        cdslot.graph = nullptr;
                        if (inst == cudaSuccess) {
                            cdslot.block_size = next_draft_blk;
                        } else {
                            cdslot.failed = true;
                        }
                    } else {
                        cdslot.failed = true;
                    }
                }
            }
            if (cdslot.exec != nullptr && cdslot.block_size == next_draft_blk) {
                Q4_CHECK(cudaGraphLaunch(cdslot.exec, primary_stream_));
                return true;
            }
        }
        const size_t t_dfd =
            __builtin_expect(enable_stage_profile_, 0) ? stage_prof_record_event(primary_stream_) : 0u;
        DFlash2DraftParams dp{};
        dp.target_embed_tokens = weights_.embed_tokens();
        dp.target_lm_head = weights_.lm_head();
        dp.anchor_token_ids = dflash_next_anchor_dev_;
        dp.kv_slots = dflash_kv_slots_dev_;
        dp.prefix_lens = dflash_next_prefix_len_dev_;
        dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
        dp.batch_size = static_cast<int>(B);
        dp.block_size = next_draft_blk;
        dp.greedy = !in.is_stochastic;
        dp.temperatures = in.is_stochastic ? dflash_temps_dev_ : nullptr;
        dp.top_ps = in.is_stochastic ? dflash_top_ps_dev_ : nullptr;
        dp.selector_uniforms = in.is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
        dp.out_draft_tokens = dflash_draft_tokens_dev_;
        dp.out_cand_ids = in.is_stochastic ? dflash_cand_ids_dev_ : nullptr;
        dp.out_draft_probs = in.is_stochastic ? dflash_draft_probs_dev_ : nullptr;
        dp.out_expected_accept = dflash_expected_accept_dev_;
        dp.num_sms = q4_get_device_sm_count();
        if (cfg_.enable_dual_stream) {
            dp.aux_stream = aux_stream_.handle;
            dp.aux_blas = aux_blas_.handle;
            dp.fork_event = dflash_aux_fork_evt_.handle;
            dp.join_event = dflash_aux_join_evt_.handle;
        }
        dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
        if (in.is_stochastic) {
            dflash_scatter_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_kv_slots_dev_,
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                static_cast<int>(B), next_draft_k, static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK(cudaGetLastError());
        }
        if (__builtin_expect(enable_stage_profile_, 0)) {
            stage_prof_add_span(StageProfileId::DFlashDraft, t_dfd,
                                stage_prof_record_event(primary_stream_));
        }
        return true;
    };

    bool next_draft_launched = false;
    if (rag_vslot != nullptr) {
        auto replay_scope = arena_.scope();
        if (in.is_stochastic) {
            float* topk_vals = arena_.alloc<float>(
                static_cast<size_t>(M) * static_cast<size_t>(rag_vslot->topk_k));
            int32_t* topk_ids = arena_.alloc<int32_t>(
                static_cast<size_t>(M) * static_cast<size_t>(rag_vslot->topk_k));
            if (topk_vals != rag_vslot->topk_vals || topk_ids != rag_vslot->topk_ids) {
                throw std::logic_error(
                    "Q4Engine::forward_decode_dflash_verify_ragged: arena topk address drift");
            }
        }
        Q4_CHECK(cudaGraphLaunch(rag_vslot->exec, primary_stream_));
        dflash_verify_done_evt_.record(primary_stream_);
        next_draft_launched = launch_pipelined_ragged_next_draft();
        Q4_CHECK(cudaEventSynchronize(dflash_verify_done_evt_.handle));
    } else {
        auto batch_scope = arena_.scope();
        const bool prof = enable_stage_profile_;
        const bool use_fused_topk = all_fused_topk && (M <= kLmHeadMaxBatchM);
        float* topk_vals = use_fused_topk
            ? arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(max_req_k))
            : nullptr;
        int32_t* topk_ids = use_fused_topk
            ? arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(max_req_k))
            : nullptr;
        q4::BF16* logits = (in.is_stochastic && !use_fused_topk)
            ? arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kVocab)
            : nullptr;

        EngineForwardInputs fwd{};
        fwd.token_ids = dflash_io_token_ids_;
        fwd.positions = dflash_io_positions_;
        fwd.positions_i32 = dflash_io_positions_i32_;
        fwd.seq_ids = dflash_io_seq_ids_;
        fwd.state_indices = dflash_io_state_indices_;
        fwd.cu_seqlens_q = dflash_io_cu_seqlens_q_;
        fwd.seq_lens = dflash_io_seq_lens_;
        fwd.visible_blocks = dflash_io_visible_blocks_;
        fwd.block_table = dflash_io_block_table_;
        fwd.has_initial_states = dflash_io_has_initial_states_;
        fwd.num_seqs = static_cast<int>(B);
        fwd.total_tokens = M;
        fwd.max_pages = static_cast<int>(bt_stride);
        fwd.max_visible_blocks = max_vis;
        fwd.sampling.greedy = !in.is_stochastic;

        EngineForwardOutputs fout{};
        fout.out_token_ids = in.is_stochastic ? nullptr : dflash_verify_out_tokens_;
        fout.out_logits = logits;
        fout.out_topk_vals = topk_vals;
        fout.out_topk_ids = topk_ids;
        fout.topk_k = use_fused_topk ? max_req_k : 0;
        fout.out_dflash_aux = dflash_verify_aux_buf_;
        fout.dflash_aux_row_offset = 0;
        fout.all_token_outputs = true;

        const bool use_precommit = dflash_precommit_enabled_;
        {
            ScopedDFlashGdnModeGuard gdn_guard(dflash_gdn_verify_mode_, gdn_mode);
            ScopedDFlashPrecommitGuard pc_guard(
                dflash_precommit_active_, dflash_precommit_batch_size_, dflash_precommit_block_size_,
                use_precommit, static_cast<int>(B), 0);
            ScopedDFlashRaggedGuard rag_guard(
                dflash_verify_is_ragged_, dflash_precommit_is_ragged_, dflash_precommit_total_tokens_,
                /*enable=*/true, M);
            run_forward_impl(fwd, fout, /*is_decode=*/true, /*in_graph_capture=*/false, snap_base);
        }

        const size_t t_vr = __builtin_expect(prof, 0) ? stage_prof_record_event(primary_stream_) : 0u;
        if (!in.is_stochastic) {
            launch_dflash_batch_greedy(static_cast<int>(B), /*draft_len=*/-1);
            Q4_CHECK(cudaGetLastError());
        } else if (use_fused_topk) {
            dflash_gather_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                dflash_io_state_indices_,
                dflash_cand_ids_dev_, dflash_draft_probs_dev_,
                static_cast<int>(B), static_cast<int>(kEngineDFlash2MaxDraftLen),
                static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK(cudaGetLastError());
            dflash_verify_stochastic_ragged_from_topk_kernel<<<static_cast<int>(B), 256, 0, primary_stream_>>>(
                topk_vals, topk_ids, dflash_io_draft_tokens_,
                dflash_cand_ids_dev_, dflash_draft_probs_dev_,
                dflash_io_cu_seqlens_q_,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_,
                static_cast<int>(B), max_req_k, dflash_verify_start_pos_dev_,
                dflash_verify_result_dev_, dflash_commit_count_dev_,
                dflash_accepted_dev_, dflash_next_anchor_dev_, dflash_next_prefix_len_dev_);
            Q4_CHECK(cudaGetLastError());
        } else {
            dflash_gather_slot_draft_dist_kernel<<<static_cast<unsigned>(B), 128, 0, primary_stream_>>>(
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                dflash_io_state_indices_,
                dflash_cand_ids_dev_, dflash_draft_probs_dev_,
                static_cast<int>(B), static_cast<int>(kEngineDFlash2MaxDraftLen),
                static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK(cudaGetLastError());
            std::vector<uint16_t> h_logits(static_cast<size_t>(M) * kVocab);
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen> h_drafts_cpu{};
            std::vector<int32_t> h_cands(B * kEngineDFlash2MaxDraftLen * kEngineDFlash2SelectorTopK);
            std::vector<float> h_q(B * kEngineDFlash2MaxDraftLen * kEngineDFlash2SelectorTopK);
            Q4_CHECK(cudaMemcpyAsync(h_logits.data(), logits,
                                     h_logits.size() * sizeof(uint16_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(h_drafts_cpu.data(), dflash_io_draft_tokens_,
                                     B * kEngineDFlash2MaxDraftLen * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(h_cands.data(), dflash_cand_ids_dev_,
                                     h_cands.size() * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(h_q.data(), dflash_draft_probs_dev_,
                                     h_q.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> h_acc{};
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> h_cc{};
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> h_next_anc{};
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> h_next_pl{};
            for (size_t b = 0; b < B; ++b) {
                const int K_b = lane_blk[b] - 1;
                dflash_verify_result_host_[b] = dflash_verify_full_vocab_lossless_cpu(
                    h_logits.data() + static_cast<size_t>(host_cu[b]) * kVocab,
                    /*lane=*/0, /*batch_stride=*/1, K_b,
                    h_drafts_cpu.data() + b * kEngineDFlash2MaxDraftLen,
                    h_cands.data() + b * kEngineDFlash2MaxDraftLen * kEngineDFlash2SelectorTopK,
                    h_q.data() + b * kEngineDFlash2MaxDraftLen * kEngineDFlash2SelectorTopK,
                    h.temperature[b], h.top_k[b], h.top_p[b],
                    h.u_accept + b * kEngineDFlash2MaxDraftLen,
                    h.u_sample + b * kEngineDFlash2MaxBlockSize);
                h_acc[b] = dflash_verify_result_host_[b].accepted;
                h_cc[b] = h_acc[b] + 1;
                h_next_anc[b] = dflash_verify_result_host_[b].emitted_token;
                h_next_pl[b] = h.start_pos[b] + h_cc[b];
            }
            Q4_CHECK(cudaMemcpyAsync(dflash_verify_result_dev_, dflash_verify_result_host_,
                                     B * sizeof(DFlash2VerifyDeviceOutput),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_accepted_dev_, h_acc.data(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_commit_count_dev_, h_cc.data(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_next_anchor_dev_, h_next_anc.data(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_next_prefix_len_dev_, h_next_pl.data(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
        }

        launch_dflash_verify_rollback_impl(
            dflash_io_state_indices_, nullptr, static_cast<int>(B), /*draft_len=*/-1,
            snap_base, snap_stride, gdn_mode, /*gdn_steps=*/0,
            dflash_io_cu_seqlens_q_, M);
        if (__builtin_expect(prof, 0)) {
            stage_prof_add_span(StageProfileId::VerifyRollback, t_vr,
                                stage_prof_record_event(primary_stream_));
        }

        const size_t t_dfc = __builtin_expect(prof, 0) ? stage_prof_record_event(primary_stream_) : 0u;
        if (use_precommit && dflash_precommit_in_flight_) {
            Q4_CHECK(cudaStreamWaitEvent(primary_stream_, dflash_precommit_join_evt_.handle, 0));
            dflash_precommit_in_flight_ = false;
            dflash_model_->scatter_precomputed_kv_ragged_device(
                M, static_cast<int>(B), dflash_io_cu_seqlens_q_, dflash_io_seq_ids_,
                dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                primary_stream_);
        } else {
            dflash_model_->commit_context_kv_ragged_device(
                dflash_verify_aux_buf_, M, static_cast<int>(B),
                dflash_io_cu_seqlens_q_, dflash_io_seq_ids_,
                dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                primary_blas_.handle, primary_stream_);
        }
        if (__builtin_expect(prof, 0)) {
            stage_prof_add_span(StageProfileId::DFlashCommit, t_dfc,
                                stage_prof_record_event(primary_stream_));
        }

        Q4_CHECK(cudaMemcpyAsync(dflash_prev_expected_accept_host_, dflash_expected_accept_dev_,
                                 dflash_verify_snapshot_bytes((!in.is_stochastic || use_fused_topk) ? B : 0u),
                                 cudaMemcpyDeviceToHost, primary_stream_));
        dflash_verify_done_evt_.record(primary_stream_);
        next_draft_launched = launch_pipelined_ragged_next_draft();
        if (__builtin_expect(prof, 0)) {
            const auto t0_sync = std::chrono::steady_clock::now();
            stage_prof_flush_events(/*count_step=*/true);
            const auto t1_sync = std::chrono::steady_clock::now();
            record_host_sync_us(
                std::chrono::duration<double, std::micro>(t1_sync - t0_sync).count());
        } else {
            Q4_CHECK(cudaEventSynchronize(dflash_verify_done_evt_.handle));
        }
    }

    DFlash2VerifyBatchResult out{};
    out.batch_size = static_cast<int>(B);
    out.bucket_batch_size = static_cast<int>(B);
    const size_t df_max_b = dflash_max_batch_size();
    for (size_t b = 0; b < B; ++b) {
        const int K_b = lane_blk[b] - 1;
        const auto& dvo = dflash_verify_result_host_[b];
        if (dvo.accepted < 0 || dvo.accepted > K_b) {
            throw std::runtime_error(
                "Q4Engine::forward_decode_dflash_verify_ragged: invalid accepted count");
        }
        auto& lr = out.lanes[b];
        lr.drafted = dvo.drafted;
        lr.accepted = dvo.accepted;
        lr.rejected = dvo.rejected;
        lr.emitted_token = dvo.emitted_token;
        for (size_t i = 0; i < kEngineDFlash2MaxBlockSize; ++i) {
            lr.committed_tokens[i] = dvo.committed_tokens[i];
        }
        lr.next_draft_launched = next_draft_launched;
        const int32_t src_lane = in.lanes[b].device_draft_lane;
        lr.expected_accept =
            (src_lane >= 0 && static_cast<size_t>(src_lane) < df_max_b &&
             dflash_prev_expected_accept_host_ != nullptr)
                ? dflash_prev_expected_accept_host_[src_lane]
                : in.lanes[b].host_inline_expected_accept;
    }
    return out;
#endif
}

bool Q4Engine::ensure_dflash_tree_b1_graphs_captured(int block_size,
                                                     bool is_stochastic,
                                                     int top_k,
                                                     int vis_tier) {
#ifdef Q4_ENGINE_HAS_DFLASH2
    if (!cfg_.enable_cuda_graphs || !dflash_tree_b1_supported() || block_size != 4) return false;
    const int K = block_size - 1; // 3
    const int M = 2 * block_size; // 8
    const int snap_base = static_cast<int>(dflash_snap_base());
    const int snap_stride = static_cast<int>(spec_snapshot_stride());
    const int ssm_map_lim = (gdn_ssm_slot_map_dev_ != nullptr)
                                ? static_cast<int>(gdn_ssm_slot_map_size_)
                                : static_cast<int>(snap_base + dflash_allocated_snapshot_slot_count() - 1u);
    const int32_t dummy0 = static_cast<int32_t>(mtp_b1_dummy_slot());
    int32_t dummy1 = -1;
    if (snap_stride > K && (snap_base + K) < ssm_map_lim) {
        dummy1 = snap_base + K;
    } else if (dflash_max_batch_size() >= 3u && (snap_base + 2 * snap_stride) < ssm_map_lim) {
        dummy1 = snap_base + 2 * snap_stride;
    }
    if (dummy1 < 0 || dummy1 == dummy0) {
        return false; // 需要 2 个互不重叠的占位空槽，才能无竞争地录制 B=2 树状固化执行图。
    }

    const int vtier = std::clamp(vis_tier, 0, static_cast<int>(kDFlashVisTiers) - 1);
    const int cap_max_vis = dflash_vis_cap_for_tier(vtier);
    const int mode_idx = is_stochastic ? 1 : 0;
    const bool use_gpu_ple = weights_.ple_table_on_gpu() && (ple_hash_consts_dev_ != nullptr);
    const int gdn_mode =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
        (gdn_ssm_slot_map_dev_ != nullptr) ? dflash_configured_gdn_mode_ : 0;
#else
        0;
#endif
    const bool use_oop_alias = (gdn_mode >= 2) && (gdn_ssm_slot_map_dev_ != nullptr);
    const bool use_precommit = dflash_precommit_enabled_;

    DFlashGraphSlot& vslot = dflash_tree_verify_b1_graphs_[vtier][mode_idx];
    DFlashGraphSlot& dslot = dflash_tree_draft_b1_graphs_[mode_idx];
    bool did_capture = false;

    auto init_dummy_tree_io = [&]() {
        did_capture = true;
        DFlash2TreeB1VerifyMetaSlab dm{};
        dm.anchor_tok = 0;
        dm.slot_main = dummy0;
        dm.slot_scratch = dummy1;
        dm.start_pos = 0;
        dm.kv_valid_start = 64; // >= prefix_len，确保占位草稿注意力零上下文 KV 读取
        dm.seq_len = block_size;
        dm.block_size = block_size;
        dm.draft_len = K;
        dm.temperature = is_stochastic ? 1.0f : 0.0f;
        dm.top_p = 1.0f;
        dm.has_initial_state = 1u;
        dm.use_inline_drafts = 1u;
        for (int t = 0; t < block_size; ++t) {
            dm.positions[t] = static_cast<int64_t>(t);
            dm.positions_i32[t] = t;
            dm.visible_blocks[t] = 0;
        }
        std::memcpy(dflash_tree_meta_host_, &dm, sizeof(DFlash2TreeB1VerifyMetaSlab));
        Q4_CHECK(cudaMemcpyAsync(dflash_tree_meta_dev_, dflash_tree_meta_host_,
                                 sizeof(DFlash2TreeB1VerifyMetaSlab),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemsetAsync(dflash_io_block_table_, 0xFF,
                                 2u * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t),
                                 primary_stream_));
        dflash_page_rows_[0] = dflash_page_rows_[1] = DFlashPageRow::Empty;
        const int32_t zero_i32 = 0;
        const int32_t one_i32 = 1;
        const int32_t neg1_i32 = -1;
        const float one_f = 1.0f;
        const int32_t kv_s[2] = {-1, -1};
        const int32_t sp_s[2] = {0, 0};
        const int32_t cc_s[2] = {1, 0};
        const int32_t ac_s[2] = {0, -1};
        Q4_CHECK(cudaMemcpyAsync(dflash_kv_slots_dev_, kv_s, sizeof(kv_s),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_verify_start_pos_dev_, sp_s, sizeof(sp_s),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_commit_count_dev_, cc_s, sizeof(cc_s),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_accepted_dev_, ac_s, sizeof(ac_s),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_tree_draft_kv_slot_dev_, &zero_i32, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_tree_winning_slot_dev_, &neg1_i32, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_kv_valid_starts_dev_, &dm.kv_valid_start, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_next_prefix_len_dev_, &one_i32, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_next_anchor_dev_, &zero_i32, sizeof(int32_t),
                                 cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_top_ps_dev_, &one_f, sizeof(float),
                                 cudaMemcpyHostToDevice, primary_stream_));
    };

    // 1. Capture B=1 2-Branch Tree Verify Graph (2 x blk=4 = M=8).
    const bool want_capture_verify = !vslot.failed && (
        vslot.exec == nullptr ||
        vslot.block_size != block_size ||
        (is_stochastic && vslot.topk_k < top_k));
    if (want_capture_verify && (!is_stochastic || (top_k >= 1 && top_k <= 64))) {
        if (vslot.exec) { cudaGraphExecDestroy(vslot.exec); vslot.exec = nullptr; }
        if (vslot.graph) { cudaGraphDestroy(vslot.graph); vslot.graph = nullptr; }
        vslot.topk_vals = nullptr;
        vslot.topk_ids = nullptr;
        vslot.topk_k = 0;
        vslot.block_size = 0;

        init_dummy_tree_io();
        Q4_CHECK(cudaStreamSynchronize(primary_stream_));

        auto cap_scope = arena_.scope();
        const int cap_k = is_stochastic ? dflash_capture_topk_bucket(top_k) : 0;
        float* cap_topk_vals = is_stochastic
            ? arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(cap_k))
            : nullptr;
        int32_t* cap_topk_ids = is_stochastic
            ? arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(cap_k))
            : nullptr;

        Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
        {
            if (use_gpu_ple) {
                dflash_prepare_tree_b1_verify_kernel<true><<<1, 256, 0, primary_stream_>>>(
                    dflash_tree_meta_dev_, dflash_draft_tokens_dev_, dflash_tree_draft_tokens_b_dev_,
                    dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                    dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                    dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                    dflash_io_draft_tokens_, dflash_io_draft_tokens_ + static_cast<size_t>(K),
                    dflash_tree_state_copy_op_dev_, dflash_tree_draft_kv_slot_dev_,
                    dflash_kv_valid_starts_dev_, dflash_verify_start_pos_dev_,
                    dflash_temps_dev_, dflash_top_ps_dev_,
                    dflash_sel_uniforms_dev_, dflash_tree_sel_uniforms_b_dev_,
                    use_oop_alias ? gdn_ssm_slot_map_dev_ : nullptr,
                    dflash_tree_saved_phys_scratch_dev_,
                    static_cast<int32_t>(gdn_ssm_slot_map_size_),
                    ple_hash_consts_dev_, weights_.ple_table_gpu(), weights_.ple_staging().device_raw());
                Q4_CHECK_CUDA_LAUNCH();
            } else {
                dflash_prepare_tree_b1_verify_kernel<false><<<1, 256, 0, primary_stream_>>>(
                    dflash_tree_meta_dev_, dflash_draft_tokens_dev_, dflash_tree_draft_tokens_b_dev_,
                    dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                    dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                    dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                    dflash_io_draft_tokens_, dflash_io_draft_tokens_ + static_cast<size_t>(K),
                    dflash_tree_state_copy_op_dev_, dflash_tree_draft_kv_slot_dev_,
                    dflash_kv_valid_starts_dev_, dflash_verify_start_pos_dev_,
                    dflash_temps_dev_, dflash_top_ps_dev_,
                    dflash_sel_uniforms_dev_, dflash_tree_sel_uniforms_b_dev_,
                    use_oop_alias ? gdn_ssm_slot_map_dev_ : nullptr,
                    dflash_tree_saved_phys_scratch_dev_,
                    static_cast<int32_t>(gdn_ssm_slot_map_size_),
                    nullptr, nullptr, nullptr);
                Q4_CHECK_CUDA_LAUNCH();
            }

            // Copy root non-SSM state (GDN conv + PLE + QSA raw tail, ~1.45 MiB) slot_main -> slot_scratch.
            // When gdn_mode >= 2 (OOP alias), ZERO 61.4 MiB GDN SSM copy is needed!
            launch_fused_state_copy(
                state_copy_pool_table(/*include_mtp_raw_tail=*/false),
                StateCopyLayout{},
                dflash_tree_state_copy_op_dev_,
                /*num_ops=*/1,
                /*inline_src_slot=*/-1,
                /*inline_dst_slot=*/-1,
                static_cast<int32_t>(cfg_.max_resident_states),
                primary_stream_,
                /*skip_gdn_ssm=*/use_oop_alias);

            EngineForwardInputs cap_in{};
            cap_in.token_ids = dflash_io_token_ids_;
            cap_in.positions = dflash_io_positions_;
            cap_in.positions_i32 = dflash_io_positions_i32_;
            cap_in.seq_ids = dflash_io_seq_ids_;
            cap_in.state_indices = dflash_io_state_indices_;
            cap_in.cu_seqlens_q = dflash_io_cu_seqlens_q_;
            cap_in.seq_lens = dflash_io_seq_lens_;
            cap_in.visible_blocks = dflash_io_visible_blocks_;
            cap_in.block_table = dflash_io_block_table_;
            cap_in.has_initial_states = dflash_io_has_initial_states_;
            cap_in.num_seqs = 2;
            cap_in.tree_verify = true;
            cap_in.total_tokens = M;
            cap_in.max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
            cap_in.max_visible_blocks = cap_max_vis;
            cap_in.sampling.greedy = !is_stochastic;

            EngineForwardOutputs cap_out{};
            cap_out.out_token_ids = is_stochastic ? nullptr : dflash_verify_out_tokens_;
            cap_out.out_topk_vals = cap_topk_vals;
            cap_out.out_topk_ids = cap_topk_ids;
            cap_out.topk_k = cap_k;
            cap_out.out_dflash_aux = dflash_verify_aux_buf_;
            cap_out.dflash_aux_row_offset = 0;
            cap_out.all_token_outputs = true;

            {
                ScopedDFlashGdnModeGuard gdn_guard(dflash_gdn_verify_mode_, gdn_mode);
                ScopedDFlashPrecommitGuard pc_guard(
                    dflash_precommit_active_, dflash_precommit_batch_size_, dflash_precommit_block_size_,
                    use_precommit, 2, block_size);
                run_forward_impl(cap_in, cap_out, /*is_decode=*/true,
                                 /*in_graph_capture=*/true, snap_base);
            }

            if (!is_stochastic) {
                dflash_verify_tree_2branch_greedy_kernel<<<1, 32, 0, primary_stream_>>>(
                    dflash_io_draft_tokens_,
                    dflash_io_draft_tokens_ + static_cast<size_t>(K),
                    dflash_verify_out_tokens_,
                    K,
                    dflash_io_state_indices_,
                    dflash_verify_start_pos_dev_,
                    dflash_tree_verify_result_dev_,
                    dflash_verify_result_dev_,
                    dflash_commit_count_dev_,
                    dflash_accepted_dev_,
                    dflash_kv_slots_dev_,
                    dflash_next_anchor_dev_,
                    dflash_next_prefix_len_dev_,
                    dflash_tree_winning_slot_dev_,
                    use_oop_alias ? gdn_ssm_slot_map_dev_ : nullptr,
                    dflash_tree_saved_phys_scratch_dev_,
                    static_cast<int32_t>(gdn_ssm_slot_map_size_));
                Q4_CHECK_CUDA_LAUNCH();
            } else {
                dflash_gather_tree_slot_draft_dist_kernel<<<1, 64, 0, primary_stream_>>>(
                    dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                    dflash_tree_slot_draft_probs_b_dev_,
                    dflash_io_state_indices_,
                    dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_tree_draft_probs_b_dev_,
                    K, static_cast<int>(cfg_.max_resident_states));
                Q4_CHECK_CUDA_LAUNCH();
                dflash_verify_tree_2branch_stochastic_from_topk_kernel<<<1, M * 32, 0, primary_stream_>>>(
                    cap_topk_vals, cap_topk_ids,
                    dflash_io_draft_tokens_,
                    dflash_io_draft_tokens_ + static_cast<size_t>(K),
                    dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_tree_draft_probs_b_dev_,
                    samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                    samp_u_accept_dev_, samp_u_accept_dev_ + static_cast<size_t>(K),
                    samp_u_sample_dev_,
                    K, cap_k,
                    dflash_io_state_indices_,
                    dflash_verify_start_pos_dev_,
                    dflash_tree_verify_result_dev_,
                    dflash_verify_result_dev_,
                    dflash_commit_count_dev_,
                    dflash_accepted_dev_,
                    dflash_kv_slots_dev_,
                    dflash_next_anchor_dev_,
                    dflash_next_prefix_len_dev_,
                    dflash_tree_winning_slot_dev_,
                    use_oop_alias ? gdn_ssm_slot_map_dev_ : nullptr,
                    dflash_tree_saved_phys_scratch_dev_,
                    static_cast<int32_t>(gdn_ssm_slot_map_size_));
                Q4_CHECK_CUDA_LAUNCH();
            }

            const bool overlap_rollback = dflash_overlap_rollback_enabled_for_batch(1);
            if (!overlap_rollback) {
                launch_dflash_verify_rollback_impl(
                    dflash_io_state_indices_, nullptr, 2, K, snap_base, snap_stride,
                    gdn_mode, block_size);
            }
            if (use_precommit && dflash_precommit_in_flight_) {
                Q4_CHECK(cudaStreamWaitEvent(primary_stream_, dflash_precommit_join_evt_.handle, 0));
                dflash_precommit_in_flight_ = false;
                dflash_model_->scatter_precomputed_kv_device(
                    2, block_size, dflash_commit_count_dev_, dflash_kv_slots_dev_,
                    dflash_verify_start_pos_dev_, primary_stream_);
            }
            Q4_CHECK(cudaMemcpyAsync(dflash_tree_verify_result_host_, dflash_tree_verify_result_dev_,
                                     sizeof(DFlash2TreeVerifyDeviceOutput),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_prev_expected_accept_host_, dflash_expected_accept_dev_,
                                     sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));

            const cudaError_t cap_end = cudaStreamEndCapture(primary_stream_, &vslot.graph);
            if (cap_end == cudaSuccess && vslot.graph != nullptr) {
                const cudaError_t inst = cudaGraphInstantiate(&vslot.exec, vslot.graph, 0);
                cudaGraphDestroy(vslot.graph);
                vslot.graph = nullptr;
                if (inst == cudaSuccess) {
                    vslot.topk_vals = cap_topk_vals;
                    vslot.topk_ids = cap_topk_ids;
                    vslot.topk_k = cap_k;
                    vslot.block_size = block_size;
                    vslot.deferred_rollback = overlap_rollback;
                } else {
                    vslot.failed = true;
                }
            } else {
                vslot.failed = true;
            }
        }
    }

    // 2. Capture B=1 2-Branch Tree Next-Draft Graph (B=1, blk=4 -> 2 branches).
    if (!dslot.failed && (dslot.exec == nullptr || dslot.block_size != block_size)) {
        if (dslot.exec) { cudaGraphExecDestroy(dslot.exec); dslot.exec = nullptr; }
        if (dslot.graph) { cudaGraphDestroy(dslot.graph); dslot.graph = nullptr; }
        dslot.block_size = 0;

        init_dummy_tree_io();
        Q4_CHECK(cudaStreamSynchronize(primary_stream_));
        Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
        {
            if (!use_precommit) {
                dflash_model_->commit_context_kv_batch_device(
                    dflash_verify_aux_buf_, 2, block_size,
                    dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                    primary_blas_.handle, primary_stream_);
            }
            DFlash2DraftParams dp{};
            dp.target_embed_tokens = weights_.embed_tokens();
            dp.target_lm_head = weights_.lm_head();
            dp.anchor_token_ids = dflash_next_anchor_dev_;
            dp.kv_slots = dflash_tree_draft_kv_slot_dev_;
            dp.prefix_lens = dflash_next_prefix_len_dev_;
            dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
            dp.batch_size = 1;
            dp.block_size = block_size;
            dp.greedy = !is_stochastic;
            dp.temperatures = is_stochastic ? dflash_temps_dev_ : nullptr;
            dp.top_ps = is_stochastic ? dflash_top_ps_dev_ : nullptr;
            dp.selector_uniforms = is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
            dp.selector_uniforms_b = is_stochastic ? dflash_tree_sel_uniforms_b_dev_ : nullptr;
            dp.out_draft_tokens = dflash_draft_tokens_dev_;
            dp.out_draft_tokens_b = dflash_tree_draft_tokens_b_dev_;
            dp.out_cand_ids = is_stochastic ? dflash_cand_ids_dev_ : nullptr;
            dp.out_draft_probs = is_stochastic ? dflash_draft_probs_dev_ : nullptr;
            dp.out_draft_probs_b = is_stochastic ? dflash_tree_draft_probs_b_dev_ : nullptr;
            dp.out_expected_accept = dflash_expected_accept_dev_;
            dp.out_router_metrics = dflash_router3_metrics_dev_;
            dp.num_sms = q4_get_device_sm_count();
            if (cfg_.enable_dual_stream) {
                dp.aux_stream = aux_stream_.handle;
                dp.aux_blas = aux_blas_.handle;
                dp.fork_event = dflash_aux_fork_evt_.handle;
                dp.join_event = dflash_aux_join_evt_.handle;
            }
            dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
            if (is_stochastic) {
                dflash_scatter_tree_slot_draft_dist_kernel<<<1, 64, 0, primary_stream_>>>(
                    dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_tree_draft_probs_b_dev_,
                    dflash_tree_winning_slot_dev_,
                    dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                    dflash_tree_slot_draft_probs_b_dev_,
                    K, static_cast<int>(cfg_.max_resident_states));
                Q4_CHECK_CUDA_LAUNCH();
            }
            if (dflash_router3_metrics_host_ != nullptr && dflash_router3_metrics_dev_ != nullptr) {
                Q4_CHECK(cudaMemcpyAsync(dflash_router3_metrics_host_, dflash_router3_metrics_dev_,
                                         3u * sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
            }

            const cudaError_t cap_end = cudaStreamEndCapture(primary_stream_, &dslot.graph);
            if (cap_end == cudaSuccess && dslot.graph != nullptr) {
                const cudaError_t inst = cudaGraphInstantiate(&dslot.exec, dslot.graph, 0);
                cudaGraphDestroy(dslot.graph);
                dslot.graph = nullptr;
                if (inst == cudaSuccess) {
                    dslot.block_size = block_size;
                } else {
                    dslot.failed = true;
                }
            } else {
                dslot.failed = true;
            }
        }
    }
    return did_capture;
#else
    (void)block_size; (void)is_stochastic; (void)top_k; (void)vis_tier;
    return false;
#endif
}

Q4Engine::DFlash2TreeVerifyStepResult Q4Engine::forward_decode_dflash_verify_tree_b1(
    const DFlash2TreeB1VerifyInputs& in) {
#ifndef Q4_ENGINE_HAS_DFLASH2
    (void)in;
    throw std::runtime_error("Q4Engine::forward_decode_dflash_verify_tree_b1: built without DFlash2");
#else
    if (!dflash_tree_b1_supported()) {
        throw std::runtime_error(
            "Q4Engine::forward_decode_dflash_verify_tree_b1: DFlash2 2-branch tree not supported");
    }
    dflash_wait_precommit_if_needed();
    const int blk = std::clamp(in.block_size, 2, 4);
    const int K = blk - 1;
    const int M = 2 * blk;
    if (in.slot_main == kInvalidStateSlot || in.slot_scratch == kInvalidStateSlot ||
        in.slot_main == in.slot_scratch) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_dflash_verify_tree_b1: distinct valid slot_main and slot_scratch required");
    }
    // Both branches write the complete verification block, including tokens
    // later rejected. Never let a short table inherit a page from a prior tree.
    const size_t width = static_cast<size_t>(blk);
    if (in.start_pos > SessionGeometry::kMaxContextTokens - width ||
        (in.start_pos + width - 1) / SessionGeometry::kPageTokens >=
            std::min(in.pages_a.size(), in.pages_b.size())) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_dflash_verify_tree_b1: block exceeds context or branch page table");
    }
    const int req_k = in.is_stochastic ? ((in.temperature <= 0.0f) ? 1 : in.top_k) : 0;
    if (in.is_stochastic) {
        if (in.host_u_accept_a == nullptr || in.host_u_accept_b == nullptr || in.host_u_sample == nullptr) {
            throw std::invalid_argument(
                "Q4Engine::forward_decode_dflash_verify_tree_b1: stochastic verify requires u_accept_{a,b} & u_sample");
        }
        if (in.temperature > 0.0f && (req_k < 1 || req_k > 64)) {
            throw std::invalid_argument(
                "Q4Engine::forward_decode_dflash_verify_tree_b1: stochastic top_k must be in [1, 64]");
        }
    }

    const int snap_base = static_cast<int>(dflash_snap_base());
    const int snap_stride = static_cast<int>(spec_snapshot_stride());
    const int max_vis_step = static_cast<int>((in.start_pos + static_cast<size_t>(blk)) / 4u);
    const int vis_tier = dflash_vis_tier_for(max_vis_step);
    const int mode_idx = in.is_stochastic ? 1 : 0;

    if (blk == 4) {
        (void)ensure_dflash_tree_b1_graphs_captured(blk, in.is_stochastic, req_k, vis_tier);
    }

    const bool use_gpu_ple = weights_.ple_table_on_gpu() && (ple_hash_consts_dev_ != nullptr);
    const int gdn_mode =
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
        (gdn_ssm_slot_map_dev_ != nullptr && blk >= 4) ? dflash_configured_gdn_mode_ : 0;
#else
        0;
#endif
    const bool use_oop_alias = (gdn_mode >= 2) && (gdn_ssm_slot_map_dev_ != nullptr);
    const bool use_precommit = dflash_precommit_enabled_;

    // 填充锁页元数据连续缓冲区（1 次主机到设备 memcpy）。
    DFlash2TreeB1VerifyMetaSlab& h = *dflash_tree_meta_host_;
    h.anchor_tok = in.anchor_tok;
    h.ple_prior[0] = in.ple_prior[0];
    h.ple_prior[1] = in.ple_prior[1];
    for (int t = 0; t < blk; ++t) {
        const size_t pos = in.start_pos + static_cast<size_t>(t);
        h.positions[t] = static_cast<int64_t>(pos);
        h.positions_i32[t] = static_cast<int32_t>(pos);
        h.visible_blocks[t] = static_cast<int32_t>((pos + 1u) / 4u);
    }
    const bool has_inline = (in.host_inline_drafts_a != nullptr && in.host_inline_drafts_b != nullptr);
    h.use_inline_drafts = has_inline ? 1u : 0u;
    if (has_inline) {
        for (int d = 0; d < K; ++d) {
            h.inline_drafts_a[d] = in.host_inline_drafts_a[d];
            h.inline_drafts_b[d] = in.host_inline_drafts_b[d];
        }
    }
    h.slot_main = static_cast<int32_t>(in.slot_main);
    h.slot_scratch = static_cast<int32_t>(in.slot_scratch);
    h.start_pos = static_cast<int32_t>(in.start_pos);
    h.kv_valid_start = static_cast<int32_t>(in.kv_valid_start);
    h.seq_len = static_cast<int32_t>(in.start_pos + static_cast<size_t>(blk));
    h.block_size = blk;
    h.draft_len = K;
    h.temperature = in.is_stochastic ? in.temperature : 0.0f;
    h.top_p = in.is_stochastic ? in.top_p : 1.0f;
    h.has_initial_state = 1u;
    h.next_sel_u_a_count = K;
    for (int d = 0; d < K; ++d) {
        h.next_selector_uniforms_a[d] =
            (in.is_stochastic && in.host_next_selector_uniforms_a != nullptr)
                ? in.host_next_selector_uniforms_a[d]
                : 0.5;
    }
    for (int d = 0; d < K; ++d) {
        h.next_selector_uniforms_b[d] =
            (in.is_stochastic && in.host_next_selector_uniforms_b != nullptr)
                ? in.host_next_selector_uniforms_b[d]
                : 0.5;
    }

    if (!use_gpu_ple) {
        std::array<int64_t, 8> host_toks{};
        host_toks[0] = in.anchor_tok;
        host_toks[1] = in.anchor_tok;
        if (has_inline) {
            for (int d = 0; d < K; ++d) {
                host_toks[static_cast<size_t>((1 + d) * 2 + 0)] = static_cast<int64_t>(in.host_inline_drafts_a[d]);
                host_toks[static_cast<size_t>((1 + d) * 2 + 1)] = static_cast<int64_t>(in.host_inline_drafts_b[d]);
            }
        } else {
            Q4_CHECK(cudaMemcpyAsync(dflash_draft_tokens_host_, dflash_draft_tokens_dev_,
                                     static_cast<size_t>(K) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(dflash_tree_draft_tokens_b_host_, dflash_tree_draft_tokens_b_dev_,
                                     static_cast<size_t>(K) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            for (int d = 0; d < K; ++d) {
                host_toks[static_cast<size_t>((1 + d) * 2 + 0)] = static_cast<int64_t>(dflash_draft_tokens_host_[d]);
                host_toks[static_cast<size_t>((1 + d) * 2 + 1)] = static_cast<int64_t>(dflash_tree_draft_tokens_b_host_[d]);
            }
        }
        const std::array<q4::PleTable::History, 2> priors = {in.ple_prior, in.ple_prior};
        stage_ple_step_major_async(
            std::span<const int64_t>(host_toks.data(), static_cast<size_t>(M)),
            2u, static_cast<size_t>(blk), priors, {});
    }

    Q4_CHECK(cudaMemcpyAsync(dflash_tree_meta_dev_, dflash_tree_meta_host_,
                             sizeof(DFlash2TreeB1VerifyMetaSlab),
                             cudaMemcpyHostToDevice, primary_stream_));

    // 准备双通道页表 [2, kMaxPagesPerSequence]（即时执行时为 [2, max_pages]）。
    const DFlashGraphSlot& vslot = dflash_tree_verify_b1_graphs_[vis_tier][mode_idx];
    const DFlashGraphSlot& dslot = dflash_tree_draft_b1_graphs_[mode_idx];
    const bool graph_ok = !enable_stage_profile_ &&
                          (blk == 4) &&
                          (vslot.exec != nullptr && vslot.block_size == blk) &&
                          (!in.is_stochastic || vslot.topk_k >= req_k);

    const size_t count = 1 + (in.start_pos + width - 1) / SessionGeometry::kPageTokens;
    const size_t bt_stride = graph_ok ? SessionGeometry::kMaxPagesPerSequence : count;
    // Tree verification uses two independent page tables and may use a compact stride.
    dflash_page_rows_[0] = dflash_page_rows_[1] = DFlashPageRow::Unknown;
    std::copy_n(in.pages_a.data(), count, dflash_tree_bt_host_);
    std::copy_n(in.pages_b.data(), count, dflash_tree_bt_host_ + bt_stride);
    Q4_CHECK(cudaMemcpyAsync(dflash_io_block_table_, dflash_tree_bt_host_,
                             count * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(dflash_io_block_table_ + bt_stride, dflash_tree_bt_host_ + bt_stride,
                             count * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));

    if (in.is_stochastic) {
        samp_temps_host_[0] = in.temperature;
        samp_top_ks_host_[0] = in.top_k;
        samp_top_ps_host_[0] = in.top_p;
        std::copy_n(in.host_u_accept_a, static_cast<size_t>(K), samp_u_accept_host_);
        std::copy_n(in.host_u_accept_b, static_cast<size_t>(K),
                    samp_u_accept_host_ + static_cast<size_t>(K));
        std::copy_n(in.host_u_sample, static_cast<size_t>(blk), samp_u_sample_host_);
        Q4_CHECK(cudaMemcpyAsync(samp_param_slab_dev_, samp_param_slab_host_,
                                 samp_param_slab_bytes_,
                                 cudaMemcpyHostToDevice, primary_stream_));
    }

    bool next_draft_launched = false;

    if (graph_ok) {
        if (!in.is_stochastic) {
            Q4_CHECK(cudaGraphLaunch(vslot.exec, primary_stream_));
        } else {
            auto replay_scope = arena_.scope();
            float* topk_vals = arena_.alloc<float>(
                static_cast<size_t>(M) * static_cast<size_t>(vslot.topk_k));
            int32_t* topk_ids = arena_.alloc<int32_t>(
                static_cast<size_t>(M) * static_cast<size_t>(vslot.topk_k));
            if (topk_vals != vslot.topk_vals || topk_ids != vslot.topk_ids) {
                throw std::logic_error(
                    "Q4Engine::forward_decode_dflash_verify_tree_b1: arena topk address drift");
            }
            Q4_CHECK(cudaGraphLaunch(vslot.exec, primary_stream_));
        }
        dflash_verify_done_evt_.record(primary_stream_);

        if (vslot.deferred_rollback) {
            dflash_rollback_fork_evt_.record(primary_stream_);
            Q4_CHECK(cudaStreamWaitEvent(
                dflash_precommit_stream_, dflash_rollback_fork_evt_.handle, 0));
            launch_dflash_verify_rollback_impl(
                dflash_io_state_indices_, nullptr, 2, K, snap_base, snap_stride,
                gdn_mode, blk, nullptr, 0, dflash_precommit_stream_);
            dflash_rollback_join_evt_.record(dflash_precommit_stream_);
            dflash_rollback_in_flight_ = true;
        }

        if (in.launch_next_draft) {
            if (dslot.exec != nullptr && dslot.block_size == blk) {
                Q4_CHECK(cudaGraphLaunch(dslot.exec, primary_stream_));
                dflash_router3_draft_done_evt_.record(primary_stream_);
                next_draft_launched = true;
            } else {
                if (!use_precommit) {
                    dflash_model_->commit_context_kv_batch_device(
                        dflash_verify_aux_buf_, 2, blk,
                        dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                        primary_blas_.handle, primary_stream_);
                }
                DFlash2DraftParams dp{};
                dp.target_embed_tokens = weights_.embed_tokens();
                dp.target_lm_head = weights_.lm_head();
                dp.anchor_token_ids = dflash_next_anchor_dev_;
                dp.kv_slots = dflash_tree_draft_kv_slot_dev_;
                dp.prefix_lens = dflash_next_prefix_len_dev_;
                dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
                dp.batch_size = 1;
                dp.block_size = blk;
                dp.greedy = !in.is_stochastic;
                dp.temperatures = in.is_stochastic ? dflash_temps_dev_ : nullptr;
                dp.top_ps = in.is_stochastic ? dflash_top_ps_dev_ : nullptr;
                dp.selector_uniforms = in.is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
                dp.selector_uniforms_b = in.is_stochastic ? dflash_tree_sel_uniforms_b_dev_ : nullptr;
                dp.out_draft_tokens = dflash_draft_tokens_dev_;
                dp.out_draft_tokens_b = dflash_tree_draft_tokens_b_dev_;
                dp.out_cand_ids = in.is_stochastic ? dflash_cand_ids_dev_ : nullptr;
                dp.out_draft_probs = in.is_stochastic ? dflash_draft_probs_dev_ : nullptr;
                dp.out_draft_probs_b = in.is_stochastic ? dflash_tree_draft_probs_b_dev_ : nullptr;
                dp.out_expected_accept = dflash_expected_accept_dev_;
                dp.out_router_metrics = dflash_router3_metrics_dev_;
                dp.num_sms = q4_get_device_sm_count();
                if (cfg_.enable_dual_stream) {
                    dp.aux_stream = aux_stream_.handle;
                    dp.aux_blas = aux_blas_.handle;
                    dp.fork_event = dflash_aux_fork_evt_.handle;
                    dp.join_event = dflash_aux_join_evt_.handle;
                }
                dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
                if (in.is_stochastic) {
                    dflash_scatter_tree_slot_draft_dist_kernel<<<1, 64, 0, primary_stream_>>>(
                        dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_tree_draft_probs_b_dev_,
                        dflash_tree_winning_slot_dev_,
                        dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                        dflash_tree_slot_draft_probs_b_dev_,
                        K, static_cast<int>(cfg_.max_resident_states));
                    Q4_CHECK(cudaGetLastError());
                }
                if (dflash_router3_metrics_host_ != nullptr && dflash_router3_metrics_dev_ != nullptr) {
                    Q4_CHECK(cudaMemcpyAsync(dflash_router3_metrics_host_, dflash_router3_metrics_dev_,
                                             3u * sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
                }
                dflash_router3_draft_done_evt_.record(primary_stream_);
                next_draft_launched = true;
            }
            dflash_wait_rollback_if_needed();
        } else if (!use_precommit) {
            dflash_model_->commit_context_kv_batch_device(
                dflash_verify_aux_buf_, 2, blk,
                dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                primary_blas_.handle, primary_stream_);
        }

        Q4_CHECK(cudaEventSynchronize(dflash_verify_done_evt_.handle));
    } else {
        auto eager_scope = arena_.scope();
        if (use_gpu_ple) {
            dflash_prepare_tree_b1_verify_kernel<true><<<1, 256, 0, primary_stream_>>>(
                dflash_tree_meta_dev_, dflash_draft_tokens_dev_, dflash_tree_draft_tokens_b_dev_,
                dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                dflash_io_draft_tokens_, dflash_io_draft_tokens_ + static_cast<size_t>(K),
                dflash_tree_state_copy_op_dev_, dflash_tree_draft_kv_slot_dev_,
                dflash_kv_valid_starts_dev_, dflash_verify_start_pos_dev_,
                dflash_temps_dev_, dflash_top_ps_dev_,
                dflash_sel_uniforms_dev_, dflash_tree_sel_uniforms_b_dev_,
                use_oop_alias ? gdn_ssm_slot_map_dev_ : nullptr,
                dflash_tree_saved_phys_scratch_dev_,
                static_cast<int32_t>(gdn_ssm_slot_map_size_),
                ple_hash_consts_dev_, weights_.ple_table_gpu(), weights_.ple_staging().device_raw());
            Q4_CHECK_CUDA_LAUNCH();
        } else {
            dflash_prepare_tree_b1_verify_kernel<false><<<1, 256, 0, primary_stream_>>>(
                dflash_tree_meta_dev_, dflash_draft_tokens_dev_, dflash_tree_draft_tokens_b_dev_,
                dflash_io_token_ids_, dflash_io_positions_, dflash_io_positions_i32_,
                dflash_io_seq_ids_, dflash_io_state_indices_, dflash_io_cu_seqlens_q_,
                dflash_io_seq_lens_, dflash_io_visible_blocks_, dflash_io_has_initial_states_,
                dflash_io_draft_tokens_, dflash_io_draft_tokens_ + static_cast<size_t>(K),
                dflash_tree_state_copy_op_dev_, dflash_tree_draft_kv_slot_dev_,
                dflash_kv_valid_starts_dev_, dflash_verify_start_pos_dev_,
                dflash_temps_dev_, dflash_top_ps_dev_,
                dflash_sel_uniforms_dev_, dflash_tree_sel_uniforms_b_dev_,
                use_oop_alias ? gdn_ssm_slot_map_dev_ : nullptr,
                dflash_tree_saved_phys_scratch_dev_,
                static_cast<int32_t>(gdn_ssm_slot_map_size_),
                nullptr, nullptr, nullptr);
            Q4_CHECK_CUDA_LAUNCH();
        }
        Q4_CHECK(cudaGetLastError());

        launch_fused_state_copy(
            state_copy_pool_table(/*include_mtp_raw_tail=*/false),
            StateCopyLayout{},
            dflash_tree_state_copy_op_dev_,
            /*num_ops=*/1,
            /*inline_src_slot=*/-1,
            /*inline_dst_slot=*/-1,
            static_cast<int32_t>(cfg_.max_resident_states),
            primary_stream_,
            /*skip_gdn_ssm=*/use_oop_alias);

        EngineForwardInputs fwd{};
        fwd.token_ids = dflash_io_token_ids_;
        fwd.positions = dflash_io_positions_;
        fwd.positions_i32 = dflash_io_positions_i32_;
        fwd.seq_ids = dflash_io_seq_ids_;
        fwd.state_indices = dflash_io_state_indices_;
        fwd.cu_seqlens_q = dflash_io_cu_seqlens_q_;
        fwd.seq_lens = dflash_io_seq_lens_;
        fwd.visible_blocks = dflash_io_visible_blocks_;
        fwd.block_table = dflash_io_block_table_;
        fwd.has_initial_states = dflash_io_has_initial_states_;
        fwd.num_seqs = 2;
        fwd.tree_verify = true;
        fwd.total_tokens = M;
        fwd.max_pages = static_cast<int>(bt_stride);
        fwd.max_visible_blocks = std::max(1, max_vis_step);
        fwd.sampling.greedy = !in.is_stochastic;

        float* eager_topk_vals =
            in.is_stochastic ? arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(req_k)) : nullptr;
        int32_t* eager_topk_ids =
            in.is_stochastic ? arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(req_k)) : nullptr;

        EngineForwardOutputs fout{};
        fout.out_token_ids = in.is_stochastic ? nullptr : dflash_verify_out_tokens_;
        fout.out_topk_vals = eager_topk_vals;
        fout.out_topk_ids = eager_topk_ids;
        fout.topk_k = in.is_stochastic ? req_k : 0;
        fout.out_dflash_aux = dflash_verify_aux_buf_;
        fout.dflash_aux_row_offset = 0;
        fout.all_token_outputs = true;

        {
            ScopedDFlashGdnModeGuard gdn_guard(dflash_gdn_verify_mode_, gdn_mode);
            ScopedDFlashPrecommitGuard pc_guard(
                dflash_precommit_active_, dflash_precommit_batch_size_, dflash_precommit_block_size_,
                use_precommit, 2, blk);
            run_forward_impl(fwd, fout, /*is_decode=*/true, /*in_graph_capture=*/false, snap_base);
        }

        if (!in.is_stochastic) {
            dflash_verify_tree_2branch_greedy_kernel<<<1, 32, 0, primary_stream_>>>(
                dflash_io_draft_tokens_,
                dflash_io_draft_tokens_ + static_cast<size_t>(K),
                dflash_verify_out_tokens_,
                K,
                dflash_io_state_indices_,
                dflash_verify_start_pos_dev_,
                dflash_tree_verify_result_dev_,
                dflash_verify_result_dev_,
                dflash_commit_count_dev_,
                dflash_accepted_dev_,
                dflash_kv_slots_dev_,
                dflash_next_anchor_dev_,
                dflash_next_prefix_len_dev_,
                dflash_tree_winning_slot_dev_,
                use_oop_alias ? gdn_ssm_slot_map_dev_ : nullptr,
                dflash_tree_saved_phys_scratch_dev_,
                static_cast<int32_t>(gdn_ssm_slot_map_size_));
            Q4_CHECK(cudaGetLastError());
        } else {
            dflash_gather_tree_slot_draft_dist_kernel<<<1, 64, 0, primary_stream_>>>(
                dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                dflash_tree_slot_draft_probs_b_dev_,
                dflash_io_state_indices_,
                dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_tree_draft_probs_b_dev_,
                K, static_cast<int>(cfg_.max_resident_states));
            Q4_CHECK(cudaGetLastError());
            dflash_verify_tree_2branch_stochastic_from_topk_kernel<<<1, M * 32, 0, primary_stream_>>>(
                eager_topk_vals, eager_topk_ids,
                dflash_io_draft_tokens_,
                dflash_io_draft_tokens_ + static_cast<size_t>(K),
                dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_tree_draft_probs_b_dev_,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_accept_dev_ + static_cast<size_t>(K),
                samp_u_sample_dev_,
                K, req_k,
                dflash_io_state_indices_,
                dflash_verify_start_pos_dev_,
                dflash_tree_verify_result_dev_,
                dflash_verify_result_dev_,
                dflash_commit_count_dev_,
                dflash_accepted_dev_,
                dflash_kv_slots_dev_,
                dflash_next_anchor_dev_,
                dflash_next_prefix_len_dev_,
                dflash_tree_winning_slot_dev_,
                use_oop_alias ? gdn_ssm_slot_map_dev_ : nullptr,
                dflash_tree_saved_phys_scratch_dev_,
                static_cast<int32_t>(gdn_ssm_slot_map_size_));
            Q4_CHECK(cudaGetLastError());
        }

        const bool eager_overlap = dflash_overlap_rollback_enabled_for_batch(1) && !enable_stage_profile_;
        if (!eager_overlap) {
            launch_dflash_verify_rollback_impl(
                dflash_io_state_indices_, nullptr, 2, K, snap_base, snap_stride,
                gdn_mode, blk);
        }
        Q4_CHECK(cudaMemcpyAsync(dflash_tree_verify_result_host_, dflash_tree_verify_result_dev_,
                                 sizeof(DFlash2TreeVerifyDeviceOutput),
                                 cudaMemcpyDeviceToHost, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dflash_prev_expected_accept_host_, dflash_expected_accept_dev_,
                                 sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
        dflash_verify_done_evt_.record(primary_stream_);

        const bool precommit_done = (use_precommit && dflash_precommit_in_flight_);
        if (precommit_done) {
            Q4_CHECK(cudaStreamWaitEvent(primary_stream_, dflash_precommit_join_evt_.handle, 0));
            dflash_precommit_in_flight_ = false;
        }
        if (eager_overlap) {
            dflash_rollback_fork_evt_.record(primary_stream_);
            Q4_CHECK(cudaStreamWaitEvent(
                dflash_precommit_stream_, dflash_rollback_fork_evt_.handle, 0));
            launch_dflash_verify_rollback_impl(
                dflash_io_state_indices_, nullptr, 2, K, snap_base, snap_stride,
                gdn_mode, blk, nullptr, 0, dflash_precommit_stream_);
            dflash_rollback_join_evt_.record(dflash_precommit_stream_);
            dflash_rollback_in_flight_ = true;
        }
        if (precommit_done) {
            dflash_model_->scatter_precomputed_kv_device(
                2, blk, dflash_commit_count_dev_, dflash_kv_slots_dev_,
                dflash_verify_start_pos_dev_, primary_stream_);
        } else {
            dflash_model_->commit_context_kv_batch_device(
                dflash_verify_aux_buf_, 2, blk,
                dflash_commit_count_dev_, dflash_kv_slots_dev_, dflash_verify_start_pos_dev_,
                primary_blas_.handle, primary_stream_);
        }
        if (in.launch_next_draft) {
            DFlash2DraftParams dp{};
            dp.target_embed_tokens = weights_.embed_tokens();
            dp.target_lm_head = weights_.lm_head();
            dp.anchor_token_ids = dflash_next_anchor_dev_;
            dp.kv_slots = dflash_tree_draft_kv_slot_dev_;
            dp.prefix_lens = dflash_next_prefix_len_dev_;
            dp.kv_valid_starts = dflash_kv_valid_starts_dev_;
            dp.batch_size = 1;
            dp.block_size = blk;
            dp.greedy = !in.is_stochastic;
            dp.temperatures = in.is_stochastic ? dflash_temps_dev_ : nullptr;
            dp.top_ps = in.is_stochastic ? dflash_top_ps_dev_ : nullptr;
            dp.selector_uniforms = in.is_stochastic ? dflash_sel_uniforms_dev_ : nullptr;
            dp.selector_uniforms_b = in.is_stochastic ? dflash_tree_sel_uniforms_b_dev_ : nullptr;
            dp.out_draft_tokens = dflash_draft_tokens_dev_;
            dp.out_draft_tokens_b = dflash_tree_draft_tokens_b_dev_;
            dp.out_cand_ids = in.is_stochastic ? dflash_cand_ids_dev_ : nullptr;
            dp.out_draft_probs = in.is_stochastic ? dflash_draft_probs_dev_ : nullptr;
            dp.out_draft_probs_b = in.is_stochastic ? dflash_tree_draft_probs_b_dev_ : nullptr;
            dp.out_expected_accept = dflash_expected_accept_dev_;
            dp.out_router_metrics = dflash_router3_metrics_dev_;
            dp.num_sms = q4_get_device_sm_count();
            if (cfg_.enable_dual_stream) {
                dp.aux_stream = aux_stream_.handle;
                dp.aux_blas = aux_blas_.handle;
                dp.fork_event = dflash_aux_fork_evt_.handle;
                dp.join_event = dflash_aux_join_evt_.handle;
            }
            dflash_model_->draft_block(dp, primary_blas_.handle, primary_stream_);
            if (in.is_stochastic) {
                dflash_scatter_tree_slot_draft_dist_kernel<<<1, 64, 0, primary_stream_>>>(
                    dflash_cand_ids_dev_, dflash_draft_probs_dev_, dflash_tree_draft_probs_b_dev_,
                    dflash_tree_winning_slot_dev_,
                    dflash_slot_cand_ids_dev_, dflash_slot_draft_probs_dev_,
                    dflash_tree_slot_draft_probs_b_dev_,
                    K, static_cast<int>(cfg_.max_resident_states));
                Q4_CHECK(cudaGetLastError());
            }
            if (dflash_router3_metrics_host_ != nullptr && dflash_router3_metrics_dev_ != nullptr) {
                Q4_CHECK(cudaMemcpyAsync(dflash_router3_metrics_host_, dflash_router3_metrics_dev_,
                                         3u * sizeof(float), cudaMemcpyDeviceToHost, primary_stream_));
            }
            dflash_router3_draft_done_evt_.record(primary_stream_);
            next_draft_launched = true;
            dflash_wait_rollback_if_needed();
        }
        if (__builtin_expect(enable_stage_profile_, 0)) {
            const auto t0_sync = std::chrono::steady_clock::now();
            stage_prof_flush_events(/*count_step=*/true);
            const auto t1_sync = std::chrono::steady_clock::now();
            record_host_sync_us(
                std::chrono::duration<double, std::micro>(t1_sync - t0_sync).count());
        } else {
            Q4_CHECK(cudaEventSynchronize(dflash_verify_done_evt_.handle));
        }
    }

    // Another request may have overwritten device lane 0 after this draft was flushed.
    const float prev_expected_accept = has_inline
        ? in.host_inline_expected_accept
        : (dflash_prev_expected_accept_host_ != nullptr ? dflash_prev_expected_accept_host_[0] : 0.0f);
    const DFlash2TreeVerifyDeviceOutput dev_out = *dflash_tree_verify_result_host_;
    if (dev_out.accepted < 0 || dev_out.accepted > K ||
        (dev_out.winning_branch != 0 && dev_out.winning_branch != 1)) {
        throw std::runtime_error(
            "Q4Engine::forward_decode_dflash_verify_tree_b1: invalid tree verify output");
    }
    DFlash2TreeVerifyStepResult res{};
    res.winning_branch = dev_out.winning_branch;
    res.drafted = dev_out.drafted;
    res.accepted = dev_out.accepted;
    res.rejected = dev_out.rejected;
    res.emitted_token = dev_out.emitted_token;
    for (size_t i = 0; i < kEngineDFlash2MaxBlockSize; ++i) {
        res.committed_tokens[i] = dev_out.committed_tokens[i];
    }
    res.next_draft_launched = next_draft_launched;
    res.expected_accept = prev_expected_accept;
    return res;
#endif
}

} // namespace q4::engine

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
