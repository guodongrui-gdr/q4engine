#include "engine/models/qwen4/engine_internal.cuh"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

namespace q4::engine {

namespace {

__global__ void mtp_gather_multi_hidden_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ src_row_indices,
    __nv_bfloat16* __restrict__ dst,
    int num_rows,
    int hc_dim) {
    const int out_row = static_cast<int>(blockIdx.x);
    if (out_row >= num_rows) return;
    const int src_row = eng_ld_ca_s32(src_row_indices + out_row);
    if ((hc_dim & 15) == 0) {
        const int vec_w = hc_dim >> 4; // 512 x 32B (16 BF16) for hc_dim=8192
        const eng_u32x8* __restrict__ sp = reinterpret_cast<const eng_u32x8*>(
            src + static_cast<size_t>(src_row) * hc_dim);
        eng_u32x8* __restrict__ dp = reinterpret_cast<eng_u32x8*>(
            dst + static_cast<size_t>(out_row) * hc_dim);
        for (int i = static_cast<int>(threadIdx.x); i < vec_w; i += blockDim.x) {
            eng_st_wb_v8(dp + i, eng_ld_en_v8(sp + i));
        }
    } else {
        const int vec_w = hc_dim >> 3;
        const uint4* __restrict__ sp = reinterpret_cast<const uint4*>(
            src + static_cast<size_t>(src_row) * hc_dim);
        uint4* __restrict__ dp = reinterpret_cast<uint4*>(
            dst + static_cast<size_t>(out_row) * hc_dim);
        for (int i = static_cast<int>(threadIdx.x); i < vec_w; i += blockDim.x) {
            dp[i] = eng_ld_ca_uint4(sp + i);
        }
    }
}

// Extract the last rows and compact the top-k indices for the first draft step.
// 网格: (3, num_seqs)，块大小 256 线程，使用 256 位宽一致性读写。
//   blockIdx.x == 0: tid [0..127] -> sample [2048 BF16], tid [128..191] -> topk [512 i32]
//   blockIdx.x == 1: tid [0..255] -> multi[0..4095 BF16]
//   blockIdx.x == 2: tid [0..255] -> multi[4096..8191 BF16]
__global__ void mtp_extract_step0_last_rows_v8_kernel(
    const __nv_bfloat16* __restrict__ src_sample,
    const __nv_bfloat16* __restrict__ src_multi,
    const int32_t* __restrict__ src_topk,
    const int32_t* __restrict__ cu_seqlens_q,
    __nv_bfloat16* __restrict__ dst_sample,
    __nv_bfloat16* __restrict__ dst_multi,
    int32_t* __restrict__ dst_topk,
    int num_seqs) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= num_seqs) return;
    const int sub = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int last_row = eng_ld_ca_s32(cu_seqlens_q + b + 1) - 1;

    if (sub == 0) {
        if (tid < 128) {
            const eng_u32x8* sp = reinterpret_cast<const eng_u32x8*>(
                src_sample + static_cast<size_t>(last_row) * kHidden);
            eng_u32x8* dp = reinterpret_cast<eng_u32x8*>(
                dst_sample + static_cast<size_t>(b) * kHidden);
            eng_st_wb_v8(dp + tid, eng_ld_en_v8(sp + tid));
        } else if (tid < 192) {
            const int k_idx = tid - 128;
            const eng_u32x8* sp = reinterpret_cast<const eng_u32x8*>(
                src_topk + static_cast<size_t>(last_row) * kMtpQsaTopKWidth);
            eng_u32x8* dp = reinterpret_cast<eng_u32x8*>(
                dst_topk + static_cast<size_t>(b) * kMtpQsaTopKWidth);
            eng_st_wb_v8(dp + k_idx, eng_ld_en_v8(sp + k_idx));
        }
    } else {
        const int v_idx = ((sub - 1) << 8) + tid; // 0..255 or 256..511
        const eng_u32x8* sp = reinterpret_cast<const eng_u32x8*>(
            src_multi + static_cast<size_t>(last_row) * kHcDim);
        eng_u32x8* dp = reinterpret_cast<eng_u32x8*>(
            dst_multi + static_cast<size_t>(b) * kHcDim);
        eng_st_wb_v8(dp + v_idx, eng_ld_en_v8(sp + v_idx));
    }
}

// One warp per sequence scatters the first draft column, backs up the QSA tail
// and initializes the metadata for step 1.
__global__ void mtp_prep_step1_fused_kernel(
    const __nv_bfloat16* __restrict__ raw_tail_k,
    const int64_t* __restrict__ raw_tail_pos,
    const int32_t* __restrict__ state_indices,
    __nv_bfloat16* __restrict__ raw_tail_k_bak,
    int64_t* __restrict__ raw_tail_pos_bak,
    const int64_t* __restrict__ src_positions,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ src_seq_lens,
    const int32_t* __restrict__ draft0_tokens,
    int32_t* __restrict__ draft_out,
    int64_t* __restrict__ dst_positions,
    int32_t* __restrict__ dst_positions_i32,
    int32_t* __restrict__ dst_seq_lens,
    int32_t* __restrict__ dst_visible_blocks,
    int64_t* __restrict__ dst_token_ids_i64,
    int num_seqs,
    int total_tokens,
    int draft_steps,
    bool is_2d_mrope) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= num_seqs) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = eng_ld_ca_s32(state_indices + b);

    // 1. 备份投机层尾部原始环（1024 字节，由单线程束一次 256 位宽突发读写完成）。
    eng_u32x8* dst_k = reinterpret_cast<eng_u32x8*>(
        raw_tail_k_bak + static_cast<size_t>(b) * kEngineRawTailRingSlots * 128u);
    if (slot >= 0) {
        const eng_u32x8* src_k = reinterpret_cast<const eng_u32x8*>(
            raw_tail_k + static_cast<size_t>(slot) * kEngineRawTailRingSlots * 128u);
        eng_st_wb_v8(dst_k + tid, eng_ld_en_v8(src_k + tid));
    } else {
        eng_u32x8 zero{};
        #pragma unroll
        for (int i = 0; i < 8; ++i) zero.x[i] = 0u;
        eng_st_wb_v8(dst_k + tid, zero);
    }
    if (is_2d_mrope && raw_tail_pos != nullptr && raw_tail_pos_bak != nullptr && tid < 12) {
        raw_tail_pos_bak[static_cast<size_t>(b) * 12u + tid] =
            (slot >= 0) ? eng_ld_ca_s64(raw_tail_pos + static_cast<size_t>(slot) * 12u + tid) : 0LL;
    }

    // 2. Scatter col 0 of draft_out + initialize step-1 metadata.
    if (tid == 0) {
        const int32_t tok0 = eng_ld_ca_s32(draft0_tokens + b);
        if (draft_out != nullptr) {
            draft_out[static_cast<size_t>(b) * draft_steps] = tok0;
        }
        const int last_row =
            (cu_seqlens_q != nullptr) ? (eng_ld_ca_s32(cu_seqlens_q + b + 1) - 1) : b;
        const int64_t pos_t = eng_ld_ca_s64(src_positions + last_row) + 1;
        dst_positions[b] = pos_t;
        if (is_2d_mrope) {
            dst_positions[num_seqs + b] =
                eng_ld_ca_s64(src_positions + total_tokens + last_row) + 1;
            dst_positions[2 * num_seqs + b] =
                eng_ld_ca_s64(src_positions + 2 * total_tokens + last_row) + 1;
        }
        dst_positions_i32[b] = static_cast<int32_t>(pos_t);
        const int32_t next_len = eng_ld_ca_s32(src_seq_lens + b) + 1;
        dst_seq_lens[b] = next_len;
        dst_visible_blocks[b] = next_len / 4;
        dst_token_ids_i64[b] = static_cast<int64_t>(tok0);
    }
}

// Fused intermediate tail step: scatter draft col `col` + advance step metadata for `col + 1`.
__global__ void mtp_scatter_and_advance_meta_kernel(
    const int32_t* __restrict__ prev_draft_tokens,
    int32_t* __restrict__ draft_out,
    int64_t* __restrict__ positions,
    int32_t* __restrict__ positions_i32,
    int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ visible_blocks,
    int64_t* __restrict__ token_ids_i64,
    int num_seqs,
    int draft_steps,
    int col,
    bool is_2d_mrope) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= num_seqs) return;
    const int32_t tok = eng_ld_ca_s32(prev_draft_tokens + b);
    draft_out[static_cast<size_t>(b) * draft_steps + col] = tok;
    const int64_t pos_t = eng_ld_ca_s64(positions + b) + 1;
    positions[b] = pos_t;
    if (is_2d_mrope) {
        positions[num_seqs + b] = eng_ld_ca_s64(positions + num_seqs + b) + 1;
        positions[2 * num_seqs + b] = eng_ld_ca_s64(positions + 2 * num_seqs + b) + 1;
    }
    positions_i32[b] = static_cast<int32_t>(pos_t);
    const int32_t next_len = eng_ld_ca_s32(seq_lens + b) + 1;
    seq_lens[b] = next_len;
    visible_blocks[b] = next_len / 4;
    token_ids_i64[b] = static_cast<int64_t>(tok);
}

// 合并的收尾步骤：写入最后一列草稿并恢复投机层原始尾部环。
// 网格: B，块大小 32（每条请求 1 个线程束，256 位宽读写）。
__global__ void mtp_finish_tail_fused_kernel(
    const int32_t* __restrict__ last_draft_tokens,
    int32_t* __restrict__ draft_out,
    const __nv_bfloat16* __restrict__ raw_tail_k_bak,
    const int64_t* __restrict__ raw_tail_pos_bak,
    const int32_t* __restrict__ state_indices,
    __nv_bfloat16* __restrict__ raw_tail_k,
    int64_t* __restrict__ raw_tail_pos,
    int num_seqs,
    int draft_steps,
    int last_col,
    bool is_2d_mrope) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= num_seqs) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = eng_ld_ca_s32(state_indices + b);
    if (slot >= 0) {
        const eng_u32x8* src_k = reinterpret_cast<const eng_u32x8*>(
            raw_tail_k_bak + static_cast<size_t>(b) * kEngineRawTailRingSlots * 128u);
        eng_u32x8* dst_k = reinterpret_cast<eng_u32x8*>(
            raw_tail_k + static_cast<size_t>(slot) * kEngineRawTailRingSlots * 128u);
        eng_st_wb_v8(dst_k + tid, eng_ld_en_v8(src_k + tid));
        if (is_2d_mrope && raw_tail_pos != nullptr && raw_tail_pos_bak != nullptr && tid < 12) {
            raw_tail_pos[static_cast<size_t>(slot) * 12u + tid] =
                eng_ld_ca_s64(raw_tail_pos_bak + static_cast<size_t>(b) * 12u + tid);
        }
    }
    if (tid == 0) {
        draft_out[static_cast<size_t>(b) * draft_steps + last_col] =
            eng_ld_ca_s32(last_draft_tokens + b);
    }
}

// Stage all B=1 full draft CUDA Graph inputs in one kernel.
__global__ void mtp_stage_full_graph_inputs_kernel(
    const int64_t* __restrict__ src_token_ids,
    const int64_t* __restrict__ src_positions,
    const int32_t* __restrict__ src_positions_i32,
    const int32_t* __restrict__ src_seq_ids,
    const int32_t* __restrict__ src_state_indices,
    const int32_t* __restrict__ src_cu,
    const int32_t* __restrict__ src_seq_lens,
    const int32_t* __restrict__ src_visible_blocks,
    const int32_t* __restrict__ src_block_table,
    int64_t* __restrict__ dst_token_ids,
    int64_t* __restrict__ dst_positions,
    int32_t* __restrict__ dst_positions_i32,
    int32_t* __restrict__ dst_seq_ids,
    int32_t* __restrict__ dst_state_indices,
    int32_t* __restrict__ dst_cu,
    int32_t* __restrict__ dst_seq_lens,
    int32_t* __restrict__ dst_visible_blocks,
    int32_t* __restrict__ dst_block_table,
    int total_tokens,
    int max_pages,
    bool copy_cu) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < total_tokens) {
        dst_token_ids[tid] = eng_ld_ca_s64(src_token_ids + tid);
        dst_positions[tid] = eng_ld_ca_s64(src_positions + tid);
        dst_positions_i32[tid] = eng_ld_ca_s32(src_positions_i32 + tid);
        dst_seq_ids[tid] = (src_seq_ids != nullptr) ? eng_ld_ca_s32(src_seq_ids + tid) : 0;
        dst_visible_blocks[tid] = eng_ld_ca_s32(src_visible_blocks + tid);
    }
    if (tid == 0) {
        dst_state_indices[0] = eng_ld_ca_s32(src_state_indices);
        dst_seq_lens[0] = eng_ld_ca_s32(src_seq_lens);
    }
    if (copy_cu && tid < 2) {
        dst_cu[tid] = eng_ld_ca_s32(src_cu + tid);
    }
    for (int i = tid; i < max_pages; i += static_cast<int>(blockDim.x)) {
        dst_block_table[i] = eng_ld_ca_s32(src_block_table + i);
    }
}

// Stage the B=1 draft-tail graph inputs and copy the last position in one kernel.
__global__ void mtp_stage_tail_graph_inputs_kernel(
    const int32_t* __restrict__ src_state_indices,
    const int64_t* __restrict__ src_positions,
    const int32_t* __restrict__ src_cu,
    const int32_t* __restrict__ src_seq_lens,
    const int32_t* __restrict__ src_block_table,
    int32_t* __restrict__ dst_state_indices,
    int64_t* __restrict__ dst_init_pos,
    int32_t* __restrict__ dst_init_seq_len,
    int32_t* __restrict__ dst_block_table,
    int max_pages) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        dst_state_indices[0] = eng_ld_ca_s32(src_state_indices);
        const int last_row = (src_cu != nullptr) ? (eng_ld_ca_s32(src_cu + 1) - 1) : 0;
        dst_init_pos[0] = eng_ld_ca_s64(src_positions + last_row);
        dst_init_seq_len[0] = eng_ld_ca_s32(src_seq_lens);
    }
    for (int i = tid; i < max_pages; i += static_cast<int>(blockDim.x)) {
        dst_block_table[i] = eng_ld_ca_s32(src_block_table + i);
    }
}

// Stage and pad draft-tail graph inputs for B in [2, 16] using B_pad blocks of 256 threads.
__global__ void mtp_stage_batch_tail_graph_inputs_kernel(
    const int32_t* __restrict__ src_state_indices,
    const int64_t* __restrict__ src_positions,
    const int32_t* __restrict__ src_cu,
    const int32_t* __restrict__ src_seq_lens,
    const int32_t* __restrict__ src_block_table,
    int32_t* __restrict__ step_token_ids_i32,
    int32_t* __restrict__ dst_state_indices,
    int64_t* __restrict__ dst_init_pos,
    int32_t* __restrict__ dst_init_seq_len,
    int32_t* __restrict__ dst_block_table,
    int active_b,
    int pad_b,
    int in_max_pages,
    int graph_max_pages,
    int32_t pad_state_slot,
    int32_t pad_page_id) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= pad_b) return;
    const int tid = static_cast<int>(threadIdx.x);
    if (b < active_b) {
        if (tid == 0) {
            dst_state_indices[b] = eng_ld_ca_s32(src_state_indices + b);
            const int last_row = (src_cu != nullptr) ? (eng_ld_ca_s32(src_cu + b + 1) - 1) : b;
            dst_init_pos[b] = eng_ld_ca_s64(src_positions + last_row);
            dst_init_seq_len[b] = eng_ld_ca_s32(src_seq_lens + b);
        }
        const int32_t* sp = src_block_table + static_cast<size_t>(b) * in_max_pages;
        int32_t* dp = dst_block_table + static_cast<size_t>(b) * graph_max_pages;
        for (int i = tid; i < in_max_pages; i += static_cast<int>(blockDim.x)) {
            dp[i] = eng_ld_ca_s32(sp + i);
        }
    } else if (tid == 0) {
        step_token_ids_i32[b] = 0;
        dst_state_indices[b] = pad_state_slot;
        dst_init_pos[b] = 0;
        dst_init_seq_len[b] = 1;
        dst_block_table[static_cast<size_t>(b) * graph_max_pages] = pad_page_id;
    }
}

// 单次启动的校验图输入暂存核函数（替代 MTP 校验 CUDA Graph 重放前的 11 次 D2D cudaMemcpyAsync/cudaMemsetAsync）。
// 网格: batch_size，块大小 256。可变缓冲不用非一致性只读纹理缓存，零本地显存/栈帧，不使用会立即淘汰缓存的写回指令。
__global__ void mtp_stage_verify_graph_inputs_kernel(
    const int64_t* __restrict__ src_token_ids,
    const int64_t* __restrict__ src_positions,
    const int32_t* __restrict__ src_positions_i32,
    const int32_t* __restrict__ src_seq_ids,
    const int32_t* __restrict__ src_state_indices,
    const int32_t* __restrict__ src_cu,
    const int32_t* __restrict__ src_seq_lens,
    const int32_t* __restrict__ src_visible_blocks,
    const int32_t* __restrict__ src_block_table,
    const uint8_t* __restrict__ src_has_initial_states,
    const int32_t* __restrict__ src_draft_tokens,
    int64_t* __restrict__ dst_token_ids,
    int64_t* __restrict__ dst_positions,
    int32_t* __restrict__ dst_positions_i32,
    int32_t* __restrict__ dst_seq_ids,
    int32_t* __restrict__ dst_state_indices,
    int32_t* __restrict__ dst_cu,
    int32_t* __restrict__ dst_seq_lens,
    int32_t* __restrict__ dst_visible_blocks,
    int32_t* __restrict__ dst_block_table,
    uint8_t* __restrict__ dst_has_initial_states,
    int32_t* __restrict__ dst_draft_tokens,
    int batch_size,
    int total_tokens,
    int draft_len,
    int src_max_pages,
    int dst_max_pages) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size) return;
    const int tid = static_cast<int>(threadIdx.x);

    if (b == 0) {
        for (int i = tid; i < total_tokens; i += static_cast<int>(blockDim.x)) {
            if (src_token_ids != dst_token_ids) {
                dst_token_ids[i] = eng_ld_ca_s64(src_token_ids + i);
            }
            if (src_positions != dst_positions) {
                dst_positions[i] = eng_ld_ca_s64(src_positions + i);
            }
            if (src_positions_i32 != dst_positions_i32) {
                dst_positions_i32[i] = eng_ld_ca_s32(src_positions_i32 + i);
            }
            if (src_seq_ids != dst_seq_ids) {
                dst_seq_ids[i] = (src_seq_ids != nullptr) ? eng_ld_ca_s32(src_seq_ids + i) : 0;
            }
            if (src_visible_blocks != dst_visible_blocks) {
                dst_visible_blocks[i] = eng_ld_ca_s32(src_visible_blocks + i);
            }
        }
        if (src_cu != nullptr && src_cu != dst_cu) {
            for (int i = tid; i <= batch_size; i += static_cast<int>(blockDim.x)) {
                dst_cu[i] = eng_ld_ca_s32(src_cu + i);
            }
        }
        const int total_drafts = batch_size * draft_len;
        if (src_draft_tokens != nullptr && src_draft_tokens != dst_draft_tokens) {
            for (int i = tid; i < total_drafts; i += static_cast<int>(blockDim.x)) {
                dst_draft_tokens[i] = eng_ld_ca_s32(src_draft_tokens + i);
            }
        }
    }

    if (tid == 0) {
        if (src_state_indices != dst_state_indices) {
            dst_state_indices[b] = eng_ld_ca_s32(src_state_indices + b);
        }
        if (src_seq_lens != dst_seq_lens) {
            dst_seq_lens[b] = eng_ld_ca_s32(src_seq_lens + b);
        }
        if (src_has_initial_states != dst_has_initial_states) {
            dst_has_initial_states[b] =
                (src_has_initial_states != nullptr) ? eng_ld_ca_u8(src_has_initial_states + b) : 1u;
        }
    }

    if (src_block_table != dst_block_table || src_max_pages != dst_max_pages) {
        const int32_t* sp = src_block_table + static_cast<size_t>(b) * src_max_pages;
        int32_t* dp = dst_block_table + static_cast<size_t>(b) * dst_max_pages;
        for (int i = tid; i < src_max_pages; i += static_cast<int>(blockDim.x)) {
            dp[i] = eng_ld_ca_s32(sp + i);
        }
    }
}

// Single-warp staging kernel for B=1 pipelined MTP draft (reads 1 contiguous ~96B H2D buffer).
__global__ void mtp_stage_b1_draft_meta_kernel(
    const Q4Engine::MtpB1DraftMetaSlab* __restrict__ meta,
    int64_t* __restrict__ dst_token_ids,
    int64_t* __restrict__ dst_positions,
    int32_t* __restrict__ dst_positions_i32,
    int32_t* __restrict__ dst_seq_ids,
    int32_t* __restrict__ dst_state_indices,
    int32_t* __restrict__ dst_cu,
    int32_t* __restrict__ dst_seq_lens,
    int32_t* __restrict__ dst_visible_blocks) {
    const int tid = static_cast<int>(threadIdx.x);
    const int total_tokens = eng_ld_ca_s32(&meta->total_tokens);
    if (tid < total_tokens) {
        dst_token_ids[tid] = eng_ld_ca_s64(&meta->draft_token_ids[tid]);
        dst_positions[tid] = eng_ld_ca_s64(&meta->positions[tid]);
        dst_positions_i32[tid] = eng_ld_ca_s32(&meta->positions_i32[tid]);
        dst_seq_ids[tid] = 0;
        dst_visible_blocks[tid] = eng_ld_ca_s32(&meta->visible_blocks[tid]);
    }
    if (tid == 0) {
        dst_state_indices[0] = eng_ld_ca_s32(&meta->state_index);
        dst_seq_lens[0] = eng_ld_ca_s32(&meta->seq_len);
        dst_cu[0] = eng_ld_ca_s32(&meta->cu_seqlens_q[0]);
        dst_cu[1] = eng_ld_ca_s32(&meta->cu_seqlens_q[1]);
    }
}

// Vectorized [T, kHidden] BF16 token embedding lookup for lightweight mtp_sync_only.
// 2048 BF16 = 4096 B = 256 uint4s -> 1 uint4 load/store per thread.
__global__ void mtp_sync_embed_lookup_kernel(
    const int64_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ out,
    int hidden_size) {
    const int t = static_cast<int>(blockIdx.x);
    const int64_t tok = eng_ld_ca_s64(token_ids + t);
    const uint4* src = reinterpret_cast<const uint4*>(
        embed_table + static_cast<size_t>(tok) * static_cast<size_t>(hidden_size));
    uint4* dst = reinterpret_cast<uint4*>(
        out + static_cast<size_t>(t) * static_cast<size_t>(hidden_size));
    const int vecs = hidden_size >> 3;
    for (int i = static_cast<int>(threadIdx.x); i < vecs; i += static_cast<int>(blockDim.x)) {
        dst[i] = eng_ld_ca_uint4(src + i);
    }
}

// 从 meta->inline_draft_tokens（N-gram 提议）或 GPU 端的 src_draft_tokens（由 mtp_draft_full_graph 写入）
// 读取草稿词元 [0..K-1]，填充 mtp_verify_graph_buf_*，计算与 PleTable::ids 逐位一致的 PLE n-gram 行号
// （使用快速取模，避免 64 位整数除法），并通过 256 位宽读写直接将 FP8 行聚合进 weights_.ple_staging().device_raw()。
// 网格: 1，块大小 256。零本地显存/栈帧，不使用会立即淘汰缓存的写回指令，可变缓冲不用非一致性只读纹理缓存。
__global__ __launch_bounds__(256, 4) void mtp_prepare_b1_verify_from_draft_and_ple_kernel(
    const Q4Engine::MtpB1VerifyMetaSlab* __restrict__ meta,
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
    const Q4Engine::GpuPleHashConstants* __restrict__ ple_consts,
    const uint8_t* __restrict__ ple_table_gpu,
    uint8_t* __restrict__ ple_device_raw) {
    __shared__ int64_t s_tokens[kMtpMaxDraftSteps + 1u];
    __shared__ int64_t s_prior[2];
    __shared__ uint64_t s_row_ids[(kMtpMaxDraftSteps + 1u) * kPleHeads];

    const int tid = static_cast<int>(threadIdx.x);
    const int M = eng_ld_ca_s32(&meta->total_tokens);
    const int K = eng_ld_ca_s32(&meta->draft_len);
    const uint8_t use_inline = eng_ld_ca_u8(&meta->use_inline_drafts);

    if (tid < M) {
        int64_t tok = 0;
        if (tid == 0) {
            tok = eng_ld_ca_s64(&meta->pending_tok);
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
    if (tid == 0) {
        s_prior[0] = eng_ld_ca_s64(&meta->ple_prior[0]);
        s_prior[1] = eng_ld_ca_s64(&meta->ple_prior[1]);
        dst_state_indices[0] = eng_ld_ca_s32(&meta->state_index);
        dst_cu[0] = 0;
        dst_cu[1] = M;
        dst_seq_lens[0] = eng_ld_ca_s32(&meta->seq_len);
        dst_has_initial_states[0] = eng_ld_ca_u8(&meta->has_initial_state);
    }
    (void)K;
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

    // 128 bytes per row = 4 x 32-byte (256-bit) vectors.
    const int total_vecs32 = total_rows * 4;
    for (int idx = tid; idx < total_vecs32; idx += 256) {
        const int row = idx >> 2;
        const int vec = idx & 3;
        const uint64_t src_off = s_row_ids[row] * 128ull + static_cast<uint64_t>(vec) * 32ull;
        const eng_u32x8 v = eng_ld_en_v8(ple_table_gpu + src_off);
        eng_st_wb_v8(ple_device_raw + static_cast<size_t>(idx) * 32u, v);
    }
}

__global__ void mtp_init_verify_seq_lens_kernel(
    const int32_t* __restrict__ final_seq_lens,
    int32_t* __restrict__ out_seq_lens,
    int batch_size,
    int num_steps) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = batch_size * num_steps;
    if (idx < total) {
        const int t = idx / batch_size;
        const int b = idx % batch_size;
        out_seq_lens[idx] = eng_ld_ca_s32(final_seq_lens + b) - (num_steps - 1 - t);
    }
}

__global__ void mtp_init_tree_b2_slots_kernel(
    int32_t* __restrict__ out_slots,
    int32_t* __restrict__ out_cu1,
    int32_t* __restrict__ out_sids1,
    int32_t slot_main,
    int32_t slot_scratch) {
    if (threadIdx.x == 0) {
        out_slots[0] = slot_main;
        out_slots[1] = slot_scratch;
        out_cu1[0] = 0;
        out_cu1[1] = 1;
        out_sids1[0] = 0;
    }
}

__global__ void mtp_scatter_tree_step0_top2_kernel(
    const int32_t* __restrict__ step0_top2_ids,
    int32_t* __restrict__ draft_tokens_a,
    int32_t* __restrict__ draft_tokens_b) {
    if (threadIdx.x == 0) {
        const int32_t a0 = eng_ld_ca_s32(step0_top2_ids + 0);
        const int32_t b0_raw = eng_ld_ca_s32(step0_top2_ids + 1);
        draft_tokens_a[0] = a0;
        draft_tokens_b[0] = (b0_raw >= 0) ? b0_raw : a0;
    }
}

// Copies ONLY the 1 MTP QSA layer's KV pages (main + index, ~1.28 MB/page) touched by Step 0
// from block_table_a[lp] -> block_table_b[lp] whenever block_table_b[lp] != block_table_a[lp].
// Runs on GPU right after Step 0 (zero host sync, handles page-boundary-crossing Step 0).
__global__ __launch_bounds__(256, 2) void mtp_copy_tree_step0_kv_pages_kernel(
    uint8_t* __restrict__ mtp_kv_main_cache,
    uint8_t* __restrict__ mtp_kv_index_cache,
    const int64_t* __restrict__ step0_positions,
    const int32_t* __restrict__ block_table_a,
    const int32_t* __restrict__ block_table_b,
    int total_tokens,
    int max_pages,
    int num_kv_pages) {
    if (total_tokens <= 0 || max_pages <= 0 || num_kv_pages <= 0) return;
    const int64_t p_start = eng_ld_ca_s64(step0_positions + 0);
    int64_t p_end = eng_ld_ca_s64(step0_positions + (total_tokens - 1));
    if (p_end < p_start) p_end = p_start;
    constexpr uint32_t kPageToks = static_cast<uint32_t>(SessionGeometry::kPageTokens);
    int start_page = (p_start <= 0) ? 0 : static_cast<int>(static_cast<uint32_t>(p_start) / kPageToks);
    int end_page = (p_end <= 0) ? 0 : static_cast<int>(static_cast<uint32_t>(p_end) / kPageToks);
    if (end_page >= max_pages) end_page = max_pages - 1;
    if (start_page > end_page) return;

    constexpr int kMainVecs32 = static_cast<int>(kEngineMainKvPagePerLayerBytes / 32u);
    constexpr int kIdxVecs32 = static_cast<int>(kEngineIndexKvPagePerLayerBytes / 32u);
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);

    #pragma unroll 1
    for (int lp = start_page; lp <= end_page; ++lp) {
        const int32_t src_p = eng_ld_ca_s32(block_table_a + lp);
        const int32_t dst_p = eng_ld_ca_s32(block_table_b + lp);
        if (src_p == dst_p || src_p < 0 || dst_p < 0 ||
            src_p >= num_kv_pages || dst_p >= num_kv_pages) {
            continue;
        }
        if (mtp_kv_main_cache != nullptr) {
            const uint8_t* src_m =
                mtp_kv_main_cache + static_cast<size_t>(src_p) * kEngineMainKvPagePerLayerBytes;
            uint8_t* dst_m =
                mtp_kv_main_cache + static_cast<size_t>(dst_p) * kEngineMainKvPagePerLayerBytes;
            #pragma unroll 1
            for (int i = tid; i < kMainVecs32; i += stride) {
                uint4 a, b;
                detail::state_copy_ld_na_ef_v8(src_m + (static_cast<size_t>(i) << 5), a, b);
                detail::state_copy_st_wb_v8(dst_m + (static_cast<size_t>(i) << 5), a, b);
            }
        }
        if (mtp_kv_index_cache != nullptr) {
            const uint8_t* src_idx =
                mtp_kv_index_cache + static_cast<size_t>(src_p) * kEngineIndexKvPagePerLayerBytes;
            uint8_t* dst_idx =
                mtp_kv_index_cache + static_cast<size_t>(dst_p) * kEngineIndexKvPagePerLayerBytes;
            #pragma unroll 1
            for (int i = tid; i < kIdxVecs32; i += stride) {
                uint4 a, b;
                detail::state_copy_ld_na_ef_v8(src_idx + (static_cast<size_t>(i) << 5), a, b);
                detail::state_copy_st_wb_v8(dst_idx + (static_cast<size_t>(i) << 5), a, b);
            }
        }
    }
}

// Prepares B=2 branch drafting for steps 1..K-1 after Step-0 Top-2 selection:
// - duplicates tree_hid[0] -> tree_hid[1] and tree_topk[0] -> tree_topk[1]
// - backs up mtp_qsa_raw_tail[slot_main] -> bak[0] and copies it -> slot_scratch
// - packs block_table_a and block_table_b into contiguous [2, max_pages]
// - initializes B=2 step-1 metadata (pos, pos_i32, seq_lens, vis, seq_ids, cu, tok_i64)
__global__ void mtp_prep_tree_b2_step1_kernel(
    q4::BF16* __restrict__ tree_hid,
    int32_t* __restrict__ tree_topk,
    q4::BF16* __restrict__ mtp_raw_k,
    int64_t* __restrict__ mtp_raw_pos,
    q4::BF16* __restrict__ mtp_raw_k_bak,
    int64_t* __restrict__ mtp_raw_pos_bak,
    const int64_t* __restrict__ step0_positions,
    const int32_t* __restrict__ step0_cu,
    const int32_t* __restrict__ step0_seq_lens,
    const int32_t* __restrict__ block_table_a,
    const int32_t* __restrict__ block_table_b,
    const int32_t* __restrict__ draft_tokens_a,
    const int32_t* __restrict__ draft_tokens_b,
    int32_t* __restrict__ dst_bt,
    int64_t* __restrict__ dst_positions,
    int32_t* __restrict__ dst_positions_i32,
    int32_t* __restrict__ dst_seq_lens,
    int32_t* __restrict__ dst_visible_blocks,
    int32_t* __restrict__ dst_seq_ids,
    int32_t* __restrict__ dst_cu,
    int64_t* __restrict__ dst_tok_i64,
    int32_t slot_main,
    int32_t slot_scratch,
    int max_pages,
    int total_tokens,
    bool is_2d_mrope) {
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int kHidVecs = static_cast<int>(kHcDim) / 16; // 512 x 32B vecs
    for (int i = tid; i < kHidVecs; i += static_cast<int>(blockDim.x)) {
        const eng_u32x8 v = eng_ld_en_v8(tree_hid + static_cast<size_t>(i) * 16u);
        eng_st_wb_v8(tree_hid + kHcDim + static_cast<size_t>(i) * 16u, v);
    }
    for (int i = tid; i < kMtpQsaTopKWidth; i += static_cast<int>(blockDim.x)) {
        tree_topk[kMtpQsaTopKWidth + i] = eng_ld_ca_s32(tree_topk + i);
    }
    for (int i = tid; i < max_pages; i += static_cast<int>(blockDim.x)) {
        dst_bt[i] = eng_ld_ca_s32(block_table_a + i);
        dst_bt[max_pages + i] = eng_ld_ca_s32(block_table_b + i);
    }
    constexpr int kRawKVecs = static_cast<int>(kEngineRawTailRingSlots * 128u) / 16; // 32 x 32B vecs
    if (tid < kRawKVecs) {
        const size_t main_off =
            static_cast<size_t>(slot_main) * kEngineRawTailRingSlots * 128u +
            static_cast<size_t>(tid) * 16u;
        const size_t scr_off =
            static_cast<size_t>(slot_scratch) * kEngineRawTailRingSlots * 128u +
            static_cast<size_t>(tid) * 16u;
        const eng_u32x8 v = eng_ld_en_v8(mtp_raw_k + main_off);
        eng_st_wb_v8(mtp_raw_k_bak + static_cast<size_t>(tid) * 16u, v);
        eng_st_wb_v8(mtp_raw_k + scr_off, v);
    }
    if (is_2d_mrope && mtp_raw_pos != nullptr && tid < static_cast<int>(kEngineRawTailRingSlots * 3u)) {
        const size_t main_p =
            static_cast<size_t>(slot_main) * kEngineRawTailRingSlots * 3u + static_cast<size_t>(tid);
        const size_t scr_p =
            static_cast<size_t>(slot_scratch) * kEngineRawTailRingSlots * 3u + static_cast<size_t>(tid);
        const int64_t pv = eng_ld_ca_s64(mtp_raw_pos + main_p);
        mtp_raw_pos_bak[tid] = pv;
        mtp_raw_pos[scr_p] = pv;
    }
    if (tid == 0) {
        const int last_tok = (step0_cu != nullptr) ? (eng_ld_ca_s32(step0_cu + 1) - 1) : (total_tokens - 1);
        const int64_t next_p = eng_ld_ca_s64(step0_positions + last_tok) + 1;
        const int32_t next_sl = eng_ld_ca_s32(step0_seq_lens + 0) + 1;
        const int32_t next_vis = static_cast<int32_t>((next_p + 1) / 4);
        if (is_2d_mrope) {
            const int64_t p1 = eng_ld_ca_s64(step0_positions + total_tokens + last_tok) + 1;
            const int64_t p2 = eng_ld_ca_s64(step0_positions + 2 * total_tokens + last_tok) + 1;
            dst_positions[0] = next_p;
            dst_positions[1] = next_p;
            dst_positions[2] = p1;
            dst_positions[3] = p1;
            dst_positions[4] = p2;
            dst_positions[5] = p2;
        } else {
            dst_positions[0] = next_p;
            dst_positions[1] = next_p;
        }
        dst_positions_i32[0] = static_cast<int32_t>(next_p);
        dst_positions_i32[1] = static_cast<int32_t>(next_p);
        dst_seq_lens[0] = next_sl;
        dst_seq_lens[1] = next_sl;
        dst_visible_blocks[0] = next_vis;
        dst_visible_blocks[1] = next_vis;
        dst_seq_ids[0] = 0;
        dst_seq_ids[1] = 1;
        dst_cu[0] = 0;
        dst_cu[1] = 1;
        dst_cu[2] = 2;
        dst_tok_i64[0] = static_cast<int64_t>(eng_ld_ca_s32(draft_tokens_a + 0));
        dst_tok_i64[1] = static_cast<int64_t>(eng_ld_ca_s32(draft_tokens_b + 0));
    }
}

__global__ void mtp_tree_b2_step_advance_kernel(
    const int32_t* __restrict__ step_tok_i32,
    int32_t* __restrict__ draft_tokens_a,
    int32_t* __restrict__ draft_tokens_b,
    int64_t* __restrict__ positions,
    int32_t* __restrict__ positions_i32,
    int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ visible_blocks,
    int64_t* __restrict__ tok_i64,
    const q4::BF16* __restrict__ mtp_raw_k_bak,
    const int64_t* __restrict__ mtp_raw_pos_bak,
    q4::BF16* __restrict__ mtp_raw_k,
    int64_t* __restrict__ mtp_raw_pos,
    int32_t slot_main,
    int step_idx,
    int draft_steps,
    bool is_2d_mrope) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const int32_t ta = eng_ld_ca_s32(step_tok_i32 + 0);
        const int32_t tb = eng_ld_ca_s32(step_tok_i32 + 1);
        draft_tokens_a[step_idx] = ta;
        draft_tokens_b[step_idx] = tb;
        if (step_idx + 1 < draft_steps) {
            const int64_t next_p = eng_ld_ca_s64(positions + 0) + 1;
            const int32_t next_sl = eng_ld_ca_s32(seq_lens + 0) + 1;
            const int32_t next_vis = static_cast<int32_t>((next_p + 1) / 4);
            if (is_2d_mrope) {
                const int64_t p1 = eng_ld_ca_s64(positions + 2) + 1;
                const int64_t p2 = eng_ld_ca_s64(positions + 4) + 1;
                positions[0] = next_p;
                positions[1] = next_p;
                positions[2] = p1;
                positions[3] = p1;
                positions[4] = p2;
                positions[5] = p2;
            } else {
                positions[0] = next_p;
                positions[1] = next_p;
            }
            positions_i32[0] = static_cast<int32_t>(next_p);
            positions_i32[1] = static_cast<int32_t>(next_p);
            seq_lens[0] = next_sl;
            seq_lens[1] = next_sl;
            visible_blocks[0] = next_vis;
            visible_blocks[1] = next_vis;
            tok_i64[0] = static_cast<int64_t>(ta);
            tok_i64[1] = static_cast<int64_t>(tb);
        }
    }
    if (step_idx + 1 >= draft_steps) {
        constexpr int kRawKVecs = static_cast<int>(kEngineRawTailRingSlots * 128u) / 16;
        if (tid < kRawKVecs) {
            const size_t main_off =
                static_cast<size_t>(slot_main) * kEngineRawTailRingSlots * 128u +
                static_cast<size_t>(tid) * 16u;
            const eng_u32x8 v = eng_ld_en_v8(mtp_raw_k_bak + static_cast<size_t>(tid) * 16u);
            eng_st_wb_v8(mtp_raw_k + main_off, v);
        }
        if (is_2d_mrope && mtp_raw_pos != nullptr &&
            tid < static_cast<int>(kEngineRawTailRingSlots * 3u)) {
            const size_t main_p =
                static_cast<size_t>(slot_main) * kEngineRawTailRingSlots * 3u +
                static_cast<size_t>(tid);
            mtp_raw_pos[main_p] = eng_ld_ca_s64(mtp_raw_pos_bak + tid);
        }
    }
}

// Translates a 2-branch tree verify result into a 2-lane MtpVerifyDeviceOutput array so
// launch_mtp_verify_rollback_impl rolls back ONLY the winning branch (and skips losing/full-accept).
__global__ void mtp_tree_result_to_verify_rollback_kernel(
    const MtpTree2BranchVerifyDeviceOutput* __restrict__ tree_res,
    MtpVerifyDeviceOutput* __restrict__ out_verify2,
    int32_t draft_len) {
    if (threadIdx.x != 0) return;
    const int32_t win = eng_ld_ca_s32(&tree_res->winning_branch);
    const int32_t acc = eng_ld_ca_s32(&tree_res->accepted_len);
    for (int b = 0; b < 2; ++b) {
        out_verify2[b].drafted = draft_len;
        out_verify2[b].accepted = (b == win) ? acc : draft_len;
        out_verify2[b].rejected = draft_len - out_verify2[b].accepted;
        out_verify2[b].needs_rollback = (out_verify2[b].accepted < draft_len) ? 1 : 0;
    }
}

// 批量 B=2..16 融合 GPU 草稿转校验与 PLE n-gram 聚合核函数。
// 网格: B_cap（每路请求 1 个线程块），块大小 256。直接从 GPU 读取草稿词元 src_draft_tokens
// （由 mtp_sync_and_draft_batch_async 写入）或内联元数据，填充按步排布的 [K+1, B_cap] 校验图缓冲区，
// 并通过 256 位宽读写将 FP8 PLE 行直接聚合进 weights_.ple_staging().device_raw()。
__global__ __launch_bounds__(256, 4) void mtp_prepare_batch_verify_from_draft_and_ple_kernel(
    const Q4Engine::MtpBatchVerifyLaneMeta* __restrict__ lanes,
    const int32_t* __restrict__ src_draft_tokens,
    int batch_size,
    int draft_len,
    int src_draft_stride,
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
    const Q4Engine::GpuPleHashConstants* __restrict__ ple_consts,
    const uint8_t* __restrict__ ple_table_gpu,
    uint8_t* __restrict__ ple_device_raw) {
    __shared__ int64_t s_tokens[kMtpMaxDraftSteps + 1u];
    __shared__ int64_t s_prior[2];
    __shared__ uint64_t s_row_ids[(kMtpMaxDraftSteps + 1u) * kPleHeads];

    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int steps = draft_len + 1;
    const Q4Engine::MtpBatchVerifyLaneMeta* lane = lanes + b;
    const int32_t src_lane = eng_ld_ca_s32(&lane->draft_src_lane);
    const int64_t start_pos = eng_ld_ca_s64(&lane->start_pos);

    if (tid < steps) {
        int64_t tok = 0;
        if (tid == 0) {
            tok = eng_ld_ca_s64(&lane->pending_tok);
        } else {
            const int32_t dtok = (src_lane >= 0 && src_draft_tokens != nullptr)
                ? eng_ld_ca_s32(src_draft_tokens +
                                static_cast<size_t>(src_lane) * static_cast<size_t>(src_draft_stride) +
                                static_cast<size_t>(tid - 1))
                : eng_ld_ca_s32(&lane->inline_draft_tokens[tid - 1]);
            tok = static_cast<int64_t>(dtok);
            dst_draft_tokens[static_cast<size_t>(b) * static_cast<size_t>(draft_len) +
                             static_cast<size_t>(tid - 1)] = dtok;
        }
        s_tokens[tid] = tok;
        const size_t step_major =
            static_cast<size_t>(tid) * static_cast<size_t>(batch_size) + static_cast<size_t>(b);
        const int64_t pos = start_pos + static_cast<int64_t>(tid);
        dst_token_ids[step_major] = tok;
        dst_positions[step_major] = pos;
        dst_positions_i32[step_major] = static_cast<int32_t>(pos);
        dst_seq_ids[step_major] = b;
        dst_visible_blocks[step_major] = static_cast<int32_t>((pos + 1) / 4);
    }
    if (tid == 0) {
        s_prior[0] = eng_ld_ca_s64(&lane->ple_prior[0]);
        s_prior[1] = eng_ld_ca_s64(&lane->ple_prior[1]);
        dst_state_indices[b] = eng_ld_ca_s32(&lane->state_index);
        dst_seq_lens[b] = static_cast<int32_t>(start_pos + static_cast<int64_t>(steps));
        dst_has_initial_states[b] = eng_ld_ca_u8(&lane->has_initial_state);
        dst_cu[b] = b;
        if (b == 0) {
            dst_cu[batch_size] = batch_size;
        }
    }
    __syncthreads();

    const int total_rows = steps * static_cast<int>(kPleHeads);
    if (tid < total_rows) {
        const int t = tid >> 4;
        const int h = tid & 15;
        const int64_t x = s_tokens[t];
        const int64_t prev1 = (t == 0) ? s_prior[1] : s_tokens[t - 1];
        const int64_t prev0 = (t == 0) ? s_prior[0] : ((t == 1) ? s_prior[1] : s_tokens[t - 2]);
        const uint64_t a = eng_ld_ca_u64(&ple_consts->multipliers[0]);
        const uint64_t b_mul = eng_ld_ca_u64(&ple_consts->multipliers[1]);
        const uint64_t pair = static_cast<uint64_t>(x) * a ^ static_cast<uint64_t>(prev1) * b_mul;
        int64_t key = 0;
        if (h < static_cast<int>(kPleHeads / 2u)) {
            key = static_cast<int64_t>(pair);
        } else {
            const uint64_t c_mul = eng_ld_ca_u64(&ple_consts->multipliers[2]);
            const int64_t older = (prev1 == q4::PleTable::eos) ? q4::PleTable::eos : prev0;
            key = static_cast<int64_t>(pair ^ static_cast<uint64_t>(older) * c_mul);
        }
        const uint64_t d = eng_ld_ca_u64(&ple_consts->d[h]);
        const uint64_t m_lo = eng_ld_ca_u64(&ple_consts->m_lo[h]);
        const uint64_t neg_bias = eng_ld_ca_u64(&ple_consts->neg_bias[h]);
        const int32_t shift = eng_ld_ca_s32(&ple_consts->shift[h]);
        const int64_t off = eng_ld_ca_s64(&ple_consts->offsets[h]);
        s_row_ids[tid] =
            static_cast<uint64_t>(off + eng_ple_fast_rem_nonneg(key, d, m_lo, neg_bias, shift));
    }
    __syncthreads();

    // Write step-major [steps, batch_size, kPleHeads, 128B] into ple_device_raw.
    const int total_vecs32 = total_rows * 4;
    for (int idx = tid; idx < total_vecs32; idx += 256) {
        const int local_row = idx >> 2;
        const int vec = idx & 3;
        const int t = local_row >> 4;
        const int h = local_row & 15;
        const size_t dst_row =
            (static_cast<size_t>(t) * static_cast<size_t>(batch_size) + static_cast<size_t>(b)) *
                kPleHeads +
            static_cast<size_t>(h);
        const uint64_t src_off = s_row_ids[local_row] * 128ull + static_cast<uint64_t>(vec) * 32ull;
        const eng_u32x8 v = eng_ld_en_v8(ple_table_gpu + src_off);
        eng_st_wb_v8(ple_device_raw + (dst_row * 4u + static_cast<size_t>(vec)) * 32u, v);
    }
}

} // namespace

void Q4Engine::allocate_mtp_pools() {
    if (cfg_.mtp_depth == 0) return;
    const size_t max_b = std::max<size_t>(2u, cfg_.max_batch_size);
    const size_t kVerifyK = mtp_clamped_depth(cfg_.mtp_depth);
    const size_t kVerifyM = kVerifyK + 1u;
    const size_t kB1MaxVerifyK = kMtpMaxDraftSteps;
    const size_t kB1MaxVerifyM = kB1MaxVerifyK + 1u;
    const size_t max_m = std::max<size_t>({size_t{1}, cfg_.max_batched_tokens, kB1MaxVerifyM});

    // Quantize the draft-only symmetric INT4 W4A16 lm_head copy once at startup.
    // Original BF16 weights_.lm_head() is read-only and ALWAYS used by the target model.
    if (!resident_->mtp_head) {
        resident_->mtp_head.allocate(kMtpDraftLmHeadInt4Bytes / sizeof(uint32_t));
        resident_->mtp_scales.allocate(kMtpDraftLmHeadScalesBytes / sizeof(float));
        quantize_lm_head_int4(
            weights_.lm_head(), resident_->mtp_head.get(), resident_->mtp_scales.get(),
            static_cast<int>(kVocab), static_cast<int>(kHidden), primary_stream_);
    }
    mtp_draft_lm_head_int4_ = resident_->mtp_head.get();
    mtp_draft_lm_head_scales_ = resident_->mtp_scales.get();

    const size_t main_kv_bytes = cfg_.max_kv_pages * kEngineMainKvPagePerLayerBytes;
    const size_t idx_kv_bytes = cfg_.max_kv_pages * kEngineIndexKvPagePerLayerBytes;
    const size_t raw_tail_k_bytes =
        cfg_.max_resident_states * kEngineRawTailRingSlots * 128u * sizeof(q4::BF16);
    const size_t raw_tail_pos_bytes =
        cfg_.max_resident_states * kEngineRawTailRingSlots * 3u * sizeof(int64_t);

    if (main_kv_bytes > 0) Q4_CHECK(cudaMalloc(&mtp_kv_main_cache_, main_kv_bytes));
    if (idx_kv_bytes > 0) Q4_CHECK(cudaMalloc(&mtp_kv_index_cache_, idx_kv_bytes));
    if (raw_tail_k_bytes > 0) {
        Q4_CHECK(cudaMalloc(&mtp_qsa_raw_tail_k_, raw_tail_k_bytes));
        Q4_CHECK(cudaMemsetAsync(mtp_qsa_raw_tail_k_, 0, raw_tail_k_bytes, primary_stream_));
        Q4_CHECK(cudaMalloc(&mtp_raw_tail_k_bak_, raw_tail_k_bytes));
        Q4_CHECK(cudaMemsetAsync(mtp_raw_tail_k_bak_, 0, raw_tail_k_bytes, primary_stream_));
    }
    if (raw_tail_pos_bytes > 0) {
        Q4_CHECK(cudaMalloc(&mtp_qsa_raw_tail_pos_, raw_tail_pos_bytes));
        Q4_CHECK(cudaMemsetAsync(mtp_qsa_raw_tail_pos_, 0, raw_tail_pos_bytes, primary_stream_));
        Q4_CHECK(cudaMalloc(&mtp_raw_tail_pos_bak_, raw_tail_pos_bytes));
        Q4_CHECK(cudaMemsetAsync(mtp_raw_tail_pos_bak_, 0, raw_tail_pos_bytes, primary_stream_));
    }

    Q4_CHECK(cudaMalloc(&mtp_shared_topk_indices_, max_m * kMtpQsaTopKWidth * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&mtp_compact_topk_indices_, max_b * kMtpQsaTopKWidth * sizeof(int32_t)));
    Q4_CHECK(cudaMemsetAsync(mtp_compact_topk_indices_, 0,
                             max_b * kMtpQsaTopKWidth * sizeof(int32_t), primary_stream_));
    Q4_CHECK(cudaMalloc(&mtp_last_multi_hidden_buf_, max_m * kHcDim * sizeof(q4::BF16)));
    Q4_CHECK(cudaMalloc(&mtp_step_hidden_a_, max_b * kHcDim * sizeof(q4::BF16)));
    Q4_CHECK(cudaMemsetAsync(mtp_step_hidden_a_, 0,
                             max_b * kHcDim * sizeof(q4::BF16), primary_stream_));
    Q4_CHECK(cudaMalloc(&mtp_step_hidden_b_, max_b * kHcDim * sizeof(q4::BF16)));
    Q4_CHECK(cudaMalloc(&mtp_step_sample_hidden_, max_b * kHidden * sizeof(q4::BF16)));

    Q4_CHECK(cudaMalloc(&mtp_step_positions_, max_b * 3u * sizeof(int64_t)));
    Q4_CHECK(cudaMalloc(&mtp_step_positions_i32_, max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&mtp_step_seq_ids_, max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&mtp_step_cu_seqlens_q_, (max_b + 1u) * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&mtp_step_seq_lens_, max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&mtp_step_visible_blocks_, max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&mtp_step_last_row_indices_, max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&mtp_step_token_ids_i64_, max_b * sizeof(int64_t)));
    Q4_CHECK(cudaMalloc(&mtp_step_token_ids_i32_, max_b * sizeof(int32_t)));
    Q4_CHECK(cudaMemsetAsync(mtp_step_token_ids_i32_, 0,
                             max_b * sizeof(int32_t), primary_stream_));

    const size_t max_verify_b = mtp_max_verify_batch(max_b);
    const size_t max_verify_m = std::max<size_t>(max_verify_b * kVerifyM, kB1MaxVerifyM);
    Q4_CHECK(cudaMalloc(&mtp_verify_cu_, 2u * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&mtp_verify_zero_i32_, sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&mtp_verify_seq_lens_, max_verify_m * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&mtp_verify_pos_2d_, 3u * max_verify_b * sizeof(int64_t)));
    Q4_CHECK(cudaMalloc(&mtp_verify_out_tokens_, max_verify_m * sizeof(int32_t)));
    Q4_CHECK(cudaMalloc(&mtp_verify_result_dev_, max_verify_b * sizeof(MtpVerifyDeviceOutput)));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&mtp_verify_result_host_),
                           max_verify_b * sizeof(MtpVerifyDeviceOutput), cudaHostAllocDefault));
    Q4_CHECK(cudaMalloc(&mtp_verify_active_b_dev_, sizeof(int32_t)));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&mtp_verify_active_b_host_),
                           sizeof(int32_t), cudaHostAllocDefault));
    *mtp_verify_active_b_host_ = 0;
    Q4_CHECK(cudaMemsetAsync(mtp_verify_active_b_dev_, 0, sizeof(int32_t), primary_stream_));
    mtp_verify_active_b_cached_ = 0;
    Q4_CHECK(cudaMalloc(&mtp_sync_multi_hidden_, max_verify_m * kHcDim * sizeof(q4::BF16)));
    mtp_sync_multi_hidden_cap_rows_ = max_verify_m;

    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&mtp_b1_verify_meta_host_),
                           sizeof(MtpB1VerifyMetaSlab), cudaHostAllocDefault));
    Q4_CHECK(cudaMalloc(&mtp_b1_verify_meta_dev_, sizeof(MtpB1VerifyMetaSlab)));
    init_pinned_graph_metadata(mtp_b1_verify_meta_host_);
    Q4_CHECK(cudaMemsetAsync(mtp_b1_verify_meta_dev_, 0, sizeof(MtpB1VerifyMetaSlab), primary_stream_));

    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&mtp_b1_draft_meta_host_),
                           sizeof(MtpB1DraftMetaSlab), cudaHostAllocDefault));
    Q4_CHECK(cudaMalloc(&mtp_b1_draft_meta_dev_, sizeof(MtpB1DraftMetaSlab)));
    init_pinned_graph_metadata(mtp_b1_draft_meta_host_);
    Q4_CHECK(cudaMemsetAsync(mtp_b1_draft_meta_dev_, 0, sizeof(MtpB1DraftMetaSlab), primary_stream_));

    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&mtp_b1_draft_bt_host_),
                           SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t),
                           cudaHostAllocDefault));
    std::memset(mtp_b1_draft_bt_host_, 0, SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&mtp_b1_verify_bt_host_),
                           SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t),
                           cudaHostAllocDefault));
    std::memset(mtp_b1_verify_bt_host_, 0, SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t));

    Q4_CHECK(cudaMalloc(&mtp_tree_verify_result_dev_, sizeof(MtpTree2BranchVerifyDeviceOutput)));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&mtp_tree_verify_result_host_),
                           sizeof(MtpTree2BranchVerifyDeviceOutput), cudaHostAllocDefault));
    *mtp_tree_verify_result_host_ = MtpTree2BranchVerifyDeviceOutput{};
    Q4_CHECK(cudaMemsetAsync(mtp_tree_verify_result_dev_, 0,
                             sizeof(MtpTree2BranchVerifyDeviceOutput), primary_stream_));

    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&mtp_batch_verify_meta_host_),
                           kMtpMaxBatchSize * sizeof(MtpBatchVerifyLaneMeta), cudaHostAllocDefault));
    Q4_CHECK(cudaMalloc(&mtp_batch_verify_meta_dev_,
                        kMtpMaxBatchSize * sizeof(MtpBatchVerifyLaneMeta)));
    std::fill_n(mtp_batch_verify_meta_host_, kMtpMaxBatchSize, MtpBatchVerifyLaneMeta{});
    Q4_CHECK(cudaMemsetAsync(mtp_batch_verify_meta_dev_, 0,
                             kMtpMaxBatchSize * sizeof(MtpBatchVerifyLaneMeta), primary_stream_));
    Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&mtp_batch_verify_bt_host_),
                           kMtpMaxBatchSize * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t),
                           cudaHostAllocDefault));
    std::memset(mtp_batch_verify_bt_host_, 0,
                kMtpMaxBatchSize * SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t));

    std::vector<int32_t> iota(max_b + 1u);
    for (size_t i = 0; i <= max_b; ++i) {
        iota[i] = static_cast<int32_t>(i);
    }
    Q4_CHECK(cudaMemcpyAsync(mtp_step_seq_ids_, iota.data(), max_b * sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(mtp_step_cu_seqlens_q_, iota.data(), (max_b + 1u) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    const int32_t vcu[2] = {0, 1};
    Q4_CHECK(cudaMemcpyAsync(mtp_verify_cu_, vcu, sizeof(vcu),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemsetAsync(mtp_verify_zero_i32_, 0, sizeof(int32_t), primary_stream_));

    if (cfg_.enable_cuda_graphs) {
        constexpr size_t kMaxPages = SessionGeometry::kMaxPagesPerSequence;
        const int32_t snap_dummy_slot = static_cast<int32_t>(
            mtp_verify_dummy_slot(cfg_.max_resident_states, cfg_.max_batch_size, kVerifyK));
        const int32_t b1_dummy_slot = static_cast<int32_t>(mtp_b1_dummy_slot());

        // Size B=1 verify & draft_full buffers to kB1MaxVerifyK/M (= 5/6) so adaptive depth
        // K in [1..configured_k] AND N-gram suffix speculation up to K=5 never overflow.
        Q4_CHECK(cudaMalloc(&mtp_verify_graph_buf_.token_ids, kB1MaxVerifyM * sizeof(int64_t)));
        Q4_CHECK(cudaMalloc(&mtp_verify_graph_buf_.positions, kB1MaxVerifyM * sizeof(int64_t)));
        Q4_CHECK(cudaMalloc(&mtp_verify_graph_buf_.positions_i32, kB1MaxVerifyM * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_verify_graph_buf_.seq_ids, kB1MaxVerifyM * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_verify_graph_buf_.state_indices, sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_verify_graph_buf_.cu_seqlens_q, 2u * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_verify_graph_buf_.seq_lens, sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_verify_graph_buf_.visible_blocks, kB1MaxVerifyM * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_verify_graph_buf_.block_table, kMaxPages * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_verify_graph_buf_.has_initial_states, sizeof(uint8_t)));
        Q4_CHECK(cudaMalloc(&mtp_verify_graph_buf_.draft_tokens, kB1MaxVerifyK * sizeof(int32_t)));

        std::vector<int64_t> v_pos64(kB1MaxVerifyM);
        std::vector<int32_t> v_pos32(kB1MaxVerifyM);
        for (size_t t = 0; t < kB1MaxVerifyM; ++t) {
            v_pos64[t] = static_cast<int64_t>(t);
            v_pos32[t] = static_cast<int32_t>(t);
        }
        const int32_t v_cu2[2] = {0, static_cast<int32_t>(kVerifyM)};
        const int32_t v_seq_len = static_cast<int32_t>(kVerifyM);
        Q4_CHECK(cudaMemsetAsync(mtp_verify_graph_buf_.token_ids, 0,
                                 kB1MaxVerifyM * sizeof(int64_t), primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(mtp_verify_graph_buf_.positions, v_pos64.data(),
                                 kB1MaxVerifyM * sizeof(int64_t), cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(mtp_verify_graph_buf_.positions_i32, v_pos32.data(),
                                 kB1MaxVerifyM * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_verify_graph_buf_.seq_ids, 0,
                                 kB1MaxVerifyM * sizeof(int32_t), primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(mtp_verify_graph_buf_.state_indices, &b1_dummy_slot,
                                 sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(mtp_verify_graph_buf_.cu_seqlens_q, v_cu2,
                                 sizeof(v_cu2), cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(mtp_verify_graph_buf_.seq_lens, &v_seq_len,
                                 sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_verify_graph_buf_.visible_blocks, 0,
                                 kB1MaxVerifyM * sizeof(int32_t), primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_verify_graph_buf_.block_table, 0,
                                 kMaxPages * sizeof(int32_t), primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_verify_graph_buf_.has_initial_states, 0,
                                 sizeof(uint8_t), primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_verify_graph_buf_.draft_tokens, 0,
                                 kB1MaxVerifyK * sizeof(int32_t), primary_stream_));

        Q4_CHECK(cudaMalloc(&mtp_draft_tail_out_, kVerifyK * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_tail_block_table_, kMaxPages * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_tail_state_idx_, sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_tail_init_pos_, sizeof(int64_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_tail_init_seq_len_, sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_tail_cu_, 2u * sizeof(int32_t)));

        const int32_t one_i32 = 1;
        Q4_CHECK(cudaMemsetAsync(mtp_draft_tail_out_, 0,
                                 kVerifyK * sizeof(int32_t), primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_draft_tail_block_table_, 0,
                                 kMaxPages * sizeof(int32_t), primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_draft_tail_state_idx_, 0,
                                 sizeof(int32_t), primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_draft_tail_init_pos_, 0,
                                 sizeof(int64_t), primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(mtp_draft_tail_init_seq_len_, &one_i32,
                                 sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(mtp_draft_tail_cu_, vcu,
                                 sizeof(vcu), cudaMemcpyHostToDevice, primary_stream_));

        Q4_CHECK(cudaMalloc(&mtp_draft_full_buf_.draft_token_ids, kB1MaxVerifyM * sizeof(int64_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_full_buf_.positions, kB1MaxVerifyM * sizeof(int64_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_full_buf_.positions_i32, kB1MaxVerifyM * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_full_buf_.seq_ids, kB1MaxVerifyM * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_full_buf_.state_indices, sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_full_buf_.cu_seqlens_q, 2u * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_full_buf_.seq_lens, sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_full_buf_.visible_blocks, kB1MaxVerifyM * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_full_buf_.block_table, kMaxPages * sizeof(int32_t)));
        Q4_CHECK(cudaMalloc(&mtp_draft_full_buf_.draft_out, kB1MaxVerifyK * sizeof(int32_t)));

        Q4_CHECK(cudaMemsetAsync(mtp_draft_full_buf_.draft_token_ids, 0,
                                 kB1MaxVerifyM * sizeof(int64_t), primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(mtp_draft_full_buf_.positions, v_pos64.data(),
                                 kB1MaxVerifyM * sizeof(int64_t), cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(mtp_draft_full_buf_.positions_i32, v_pos32.data(),
                                 kB1MaxVerifyM * sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_draft_full_buf_.seq_ids, 0,
                                 kB1MaxVerifyM * sizeof(int32_t), primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_draft_full_buf_.state_indices, 0,
                                 sizeof(int32_t), primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(mtp_draft_full_buf_.cu_seqlens_q, vcu,
                                 sizeof(vcu), cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(mtp_draft_full_buf_.seq_lens, &one_i32,
                                 sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_draft_full_buf_.visible_blocks, 0,
                                 kB1MaxVerifyM * sizeof(int32_t), primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_draft_full_buf_.block_table, 0,
                                 kMaxPages * sizeof(int32_t), primary_stream_));
        Q4_CHECK(cudaMemsetAsync(mtp_draft_full_buf_.draft_out, 0,
                                 kB1MaxVerifyK * sizeof(int32_t), primary_stream_));

        // Batched MTP verify & draft-tail CUDA Graph fixed I/O buffers for B in {2, 4, 8, 16}.
        const size_t max_verify_b_buckets = mtp_max_verify_batch(cfg_.max_batch_size);
        for (size_t bi = 0; bi < kMtpGraphBuckets.size(); ++bi) {
            const size_t bb = kMtpGraphBuckets[bi];
            if (bb > max_verify_b_buckets) continue;
            const size_t bm = bb * kVerifyM;
            auto& vb = mtp_verify_batch_graph_buf_[bi];
            vb.bucket_size = bb;
            Q4_CHECK(cudaMalloc(&vb.token_ids, bm * sizeof(int64_t)));
            Q4_CHECK(cudaMalloc(&vb.positions, bm * sizeof(int64_t)));
            Q4_CHECK(cudaMalloc(&vb.positions_i32, bm * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&vb.seq_ids, bm * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&vb.state_indices, bb * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&vb.cu_seqlens_q, (bb + 1u) * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&vb.seq_lens, bb * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&vb.visible_blocks, bm * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&vb.block_table, bb * kMaxPages * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&vb.has_initial_states, bb * sizeof(uint8_t)));
            Q4_CHECK(cudaMalloc(&vb.draft_tokens, bb * kVerifyK * sizeof(int32_t)));

            std::vector<int64_t> b_pos64(bm);
            std::vector<int32_t> b_pos32(bm);
            std::vector<int32_t> b_seq_ids(bm);
            std::vector<int32_t> b_vis(bm);
            std::vector<int32_t> b_states(bb, snap_dummy_slot);
            std::vector<int32_t> b_cu(bb + 1u);
            std::vector<int32_t> b_sl(bb, static_cast<int32_t>(kVerifyM));
            for (size_t b = 0; b < bb; ++b) {
                b_cu[b] = static_cast<int32_t>(b);
                for (size_t t = 0; t < kVerifyM; ++t) {
                    const size_t idx = t * bb + b;
                    b_pos64[idx] = static_cast<int64_t>(t);
                    b_pos32[idx] = static_cast<int32_t>(t);
                    b_seq_ids[idx] = static_cast<int32_t>(b);
                    b_vis[idx] = static_cast<int32_t>((t + 1u) / 4u);
                }
            }
            b_cu[bb] = static_cast<int32_t>(bb);
            Q4_CHECK(cudaMemsetAsync(vb.token_ids, 0, bm * sizeof(int64_t), primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(vb.positions, b_pos64.data(), bm * sizeof(int64_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(vb.positions_i32, b_pos32.data(), bm * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(vb.seq_ids, b_seq_ids.data(), bm * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(vb.state_indices, b_states.data(), bb * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(vb.cu_seqlens_q, b_cu.data(), (bb + 1u) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(vb.seq_lens, b_sl.data(), bb * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(vb.visible_blocks, b_vis.data(), bm * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemsetAsync(vb.block_table, 0, bb * kMaxPages * sizeof(int32_t),
                                     primary_stream_));
            Q4_CHECK(cudaMemsetAsync(vb.has_initial_states, 0, bb * sizeof(uint8_t),
                                     primary_stream_));
            Q4_CHECK(cudaMemsetAsync(vb.draft_tokens, 0, bb * kVerifyK * sizeof(int32_t),
                                     primary_stream_));

            auto& tb = mtp_draft_tail_batch_buf_[bi];
            tb.bucket_size = bb;
            Q4_CHECK(cudaMalloc(&tb.block_table, bb * kMaxPages * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&tb.state_indices, bb * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&tb.init_pos, bb * sizeof(int64_t)));
            Q4_CHECK(cudaMalloc(&tb.init_seq_len, bb * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&tb.cu_seqlens_q, (bb + 1u) * sizeof(int32_t)));
            Q4_CHECK(cudaMalloc(&tb.draft_out, bb * kVerifyK * sizeof(int32_t)));

            std::vector<int32_t> t_sl(bb, 1);
            std::vector<int32_t> t_states(bb, 0);
            Q4_CHECK(cudaMemsetAsync(tb.block_table, 0, bb * kMaxPages * sizeof(int32_t),
                                     primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(tb.state_indices, t_states.data(), bb * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemsetAsync(tb.init_pos, 0, bb * sizeof(int64_t), primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(tb.init_seq_len, t_sl.data(), bb * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(tb.cu_seqlens_q, b_cu.data(), (bb + 1u) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemsetAsync(tb.draft_out, 0, bb * kVerifyK * sizeof(int32_t),
                                     primary_stream_));
        }
    }
}

void Q4Engine::free_mtp_pools() noexcept {
    auto freep = [](auto*& p) {
        if (p != nullptr) {
            cudaFree(p);
            p = nullptr;
        }
    };
    for (auto& tb : mtp_draft_tail_batch_buf_) {
        freep(tb.block_table);
        freep(tb.state_indices);
        freep(tb.init_pos);
        freep(tb.init_seq_len);
        freep(tb.cu_seqlens_q);
        freep(tb.draft_out);
        tb.bucket_size = 0;
    }
    for (auto& vb : mtp_verify_batch_graph_buf_) {
        freep(vb.token_ids);
        freep(vb.positions);
        freep(vb.positions_i32);
        freep(vb.seq_ids);
        freep(vb.state_indices);
        freep(vb.cu_seqlens_q);
        freep(vb.seq_lens);
        freep(vb.visible_blocks);
        freep(vb.block_table);
        freep(vb.has_initial_states);
        freep(vb.draft_tokens);
        vb.bucket_size = 0;
    }
    freep(mtp_draft_full_buf_.draft_token_ids);
    freep(mtp_draft_full_buf_.positions);
    freep(mtp_draft_full_buf_.positions_i32);
    freep(mtp_draft_full_buf_.seq_ids);
    freep(mtp_draft_full_buf_.state_indices);
    freep(mtp_draft_full_buf_.cu_seqlens_q);
    freep(mtp_draft_full_buf_.seq_lens);
    freep(mtp_draft_full_buf_.visible_blocks);
    freep(mtp_draft_full_buf_.block_table);
    freep(mtp_draft_full_buf_.draft_out);
    freep(mtp_draft_tail_out_);
    freep(mtp_draft_tail_block_table_);
    freep(mtp_draft_tail_state_idx_);
    freep(mtp_draft_tail_init_pos_);
    freep(mtp_draft_tail_init_seq_len_);
    freep(mtp_draft_tail_cu_);
    freep(mtp_verify_graph_buf_.token_ids);
    freep(mtp_verify_graph_buf_.positions);
    freep(mtp_verify_graph_buf_.positions_i32);
    freep(mtp_verify_graph_buf_.seq_ids);
    freep(mtp_verify_graph_buf_.state_indices);
    freep(mtp_verify_graph_buf_.cu_seqlens_q);
    freep(mtp_verify_graph_buf_.seq_lens);
    freep(mtp_verify_graph_buf_.visible_blocks);
    freep(mtp_verify_graph_buf_.block_table);
    freep(mtp_verify_graph_buf_.has_initial_states);
    freep(mtp_verify_graph_buf_.draft_tokens);
    freep(mtp_kv_main_cache_);
    freep(mtp_kv_index_cache_);
    freep(mtp_qsa_raw_tail_k_);
    freep(mtp_qsa_raw_tail_pos_);
    freep(mtp_raw_tail_k_bak_);
    freep(mtp_raw_tail_pos_bak_);
    freep(mtp_shared_topk_indices_);
    freep(mtp_compact_topk_indices_);
    freep(mtp_last_multi_hidden_buf_);
    freep(mtp_step_hidden_a_);
    freep(mtp_step_hidden_b_);
    freep(mtp_step_sample_hidden_);
    freep(mtp_step_positions_);
    freep(mtp_step_positions_i32_);
    freep(mtp_step_seq_ids_);
    freep(mtp_step_cu_seqlens_q_);
    freep(mtp_step_seq_lens_);
    freep(mtp_step_visible_blocks_);
    freep(mtp_step_last_row_indices_);
    freep(mtp_step_token_ids_i64_);
    freep(mtp_step_token_ids_i32_);
    freep(mtp_verify_cu_);
    freep(mtp_verify_zero_i32_);
    freep(mtp_verify_seq_lens_);
    freep(mtp_verify_pos_2d_);
    freep(mtp_verify_out_tokens_);
    freep(mtp_verify_result_dev_);
    if (mtp_verify_result_host_ != nullptr) {
        cudaFreeHost(mtp_verify_result_host_);
        mtp_verify_result_host_ = nullptr;
    }
    freep(mtp_verify_active_b_dev_);
    if (mtp_verify_active_b_host_ != nullptr) {
        cudaFreeHost(mtp_verify_active_b_host_);
        mtp_verify_active_b_host_ = nullptr;
    }
    mtp_verify_active_b_cached_ = -1;
    freep(mtp_sync_multi_hidden_);
    mtp_sync_multi_hidden_cap_rows_ = 0;
    freep(mtp_b1_verify_meta_dev_);
    if (mtp_b1_verify_meta_host_ != nullptr) {
        cudaFreeHost(mtp_b1_verify_meta_host_);
        mtp_b1_verify_meta_host_ = nullptr;
    }
    freep(mtp_b1_draft_meta_dev_);
    if (mtp_b1_draft_meta_host_ != nullptr) {
        cudaFreeHost(mtp_b1_draft_meta_host_);
        mtp_b1_draft_meta_host_ = nullptr;
    }
    if (mtp_b1_draft_bt_host_ != nullptr) {
        cudaFreeHost(mtp_b1_draft_bt_host_);
        mtp_b1_draft_bt_host_ = nullptr;
    }
    if (mtp_b1_verify_bt_host_ != nullptr) {
        cudaFreeHost(mtp_b1_verify_bt_host_);
        mtp_b1_verify_bt_host_ = nullptr;
    }
    freep(mtp_tree_verify_result_dev_);
    if (mtp_tree_verify_result_host_ != nullptr) {
        cudaFreeHost(mtp_tree_verify_result_host_);
        mtp_tree_verify_result_host_ = nullptr;
    }
    freep(mtp_batch_verify_meta_dev_);
    if (mtp_batch_verify_meta_host_ != nullptr) {
        cudaFreeHost(mtp_batch_verify_meta_host_);
        mtp_batch_verify_meta_host_ = nullptr;
    }
    if (mtp_batch_verify_bt_host_ != nullptr) {
        cudaFreeHost(mtp_batch_verify_bt_host_);
        mtp_batch_verify_bt_host_ = nullptr;
    }
}

void Q4Engine::run_mtp_sync_only_impl(
    const int64_t* draft_token_ids,
    const q4::BF16* multi_hidden_in,
    const int64_t* positions,
    const int32_t* /*positions_i32*/,
    const int32_t* seq_ids,
    const int32_t* state_indices,
    const int32_t* cu_seqlens_q,
    const int32_t* seq_lens,
    const int32_t* block_table,
    int num_seqs,
    int total_tokens,
    int max_pages,
    bool is_decode_sync,
    bool is_2d_mrope) {
    const int M = total_tokens;
    const int B = num_seqs;
    if (M <= 0 || B <= 0) return;

    auto scope = arena_.scope();
    const bool dual = cfg_.enable_dual_stream;
    constexpr size_t kSyncAuxGemvWsBytes = size_t{4} << 20;
    constexpr size_t kSyncPrimGemvWsBytes = (size_t{64} << 20) - kSyncAuxGemvWsBytes;
    uint8_t* gemv_ws_all = static_cast<uint8_t*>(
        arena_.alloc_bytes(kSyncPrimGemvWsBytes + kSyncAuxGemvWsBytes, kArenaAlignment));
    void* gemv_ws = gemv_ws_all;
    void* aux_gemv_ws = gemv_ws_all + kSyncPrimGemvWsBytes;

    // 1 + 2. Embed lookup + pre-FC norms + fc_embedding + fc_hidden.
    __nv_bfloat16* looked_up = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);
    __nv_bfloat16* normed_e = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);
    __nv_bfloat16* normed_h = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcDim);
    __nv_bfloat16* prev_block_out = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);
    __nv_bfloat16* hc_hidden = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcDim);
    __nv_bfloat16* hc_next = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcDim);
    __nv_bfloat16* hc_norm = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcDim);
    __nv_bfloat16* hc_packed = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcPackedRows);
    __nv_bfloat16* hc_low_act = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcRank);
    __nv_bfloat16* hc_up_out = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcDim);
    __nv_bfloat16* block_in = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);

    mtp_sync_embed_lookup_kernel<<<M, 256, 0, primary_stream_>>>(
        draft_token_ids, weights_.embed_tokens(), looked_up, static_cast<int>(kHidden));
    Q4_CHECK(cudaGetLastError());
    launch_mtp_pre_fc_norms_split(
        looked_up, multi_hidden_in,
        mtp_weights_->pre_fc_norm_embedding(), mtp_weights_->pre_fc_norm_hidden(),
        normed_e, normed_h,
        M, static_cast<int>(kHidden), static_cast<int>(kHcStreams),
        kEngineNormEps, primary_stream_);

    if (dual) {
        moe_fork_evt_.record(primary_stream_);
        Q4_CHECK(cudaStreamWaitEvent(aux_stream_, moe_fork_evt_.handle, 0));
        gemm_bf16(aux_blas_.handle, normed_e, mtp_weights_->fc_embedding(), prev_block_out,
                  M, static_cast<int>(kHidden), static_cast<int>(kHidden),
                  aux_gemv_ws, kSyncAuxGemvWsBytes, aux_stream_, q4_get_device_sm_count());
        moe_join_evt_.record(aux_stream_);
        gemm_bf16(primary_blas_.handle, normed_h, mtp_weights_->fc_hidden(), hc_hidden,
                  M * static_cast<int>(kHcStreams),
                  static_cast<int>(kHidden), static_cast<int>(kHidden),
                  gemv_ws, kSyncPrimGemvWsBytes, primary_stream_, q4_get_device_sm_count());
        Q4_CHECK(cudaStreamWaitEvent(primary_stream_, moe_join_evt_.handle, 0));
    } else if (M <= 4) {
        gemm_bf16_pdl(primary_blas_.handle, normed_e, mtp_weights_->fc_embedding(), prev_block_out,
                      M, static_cast<int>(kHidden), static_cast<int>(kHidden),
                      gemv_ws, kSyncPrimGemvWsBytes, primary_stream_, q4_get_device_sm_count());
        gemm_bf16_pdl(primary_blas_.handle, normed_h, mtp_weights_->fc_hidden(), hc_hidden,
                      M * static_cast<int>(kHcStreams),
                      static_cast<int>(kHidden), static_cast<int>(kHidden),
                      gemv_ws, kSyncPrimGemvWsBytes, primary_stream_, q4_get_device_sm_count());
    } else {
        gemm_bf16(primary_blas_.handle, normed_e, mtp_weights_->fc_embedding(), prev_block_out,
                  M, static_cast<int>(kHidden), static_cast<int>(kHidden),
                  gemv_ws, kSyncPrimGemvWsBytes, primary_stream_, q4_get_device_sm_count());
        gemm_bf16(primary_blas_.handle, normed_h, mtp_weights_->fc_hidden(), hc_hidden,
                  M * static_cast<int>(kHcStreams),
                  static_cast<int>(kHidden), static_cast<int>(kHidden),
                  gemv_ws, kSyncPrimGemvWsBytes, primary_stream_, q4_get_device_sm_count());
    }

    // 3. attn_hyper_connection.combine_and_mix.
    const HcWeights& attn_hc = mtp_weights_->attn_hc();
    if (M <= 64) {
        launch_hc_combine_norm_down_fused(
            hc_hidden, prev_block_out, nullptr, nullptr, nullptr, attn_hc.norm,
            attn_hc.packed_down_inject,
            hc_next, hc_norm, hc_packed,
            M, static_cast<int>(kHcPackedRows),
            static_cast<int>(kHcDim), static_cast<int>(kHidden),
            static_cast<int>(kHidden), 0,
            static_cast<int>(kHcDim), static_cast<int>(kHcDim),
            static_cast<int>(kHcPackedRows),
            static_cast<int>(kHidden), static_cast<int>(kHcStreams),
            /*weight_shared=*/false, kEngineNormEps, primary_stream_);
    } else {
        launch_hc_combine_norm(
            hc_hidden, prev_block_out, nullptr, nullptr, nullptr, attn_hc.norm,
            hc_next, hc_norm,
            M, static_cast<int>(kHcDim), static_cast<int>(kHidden),
            static_cast<int>(kHidden), 0,
            static_cast<int>(kHcDim), static_cast<int>(kHcDim),
            static_cast<int>(kHidden), static_cast<int>(kHcStreams),
            /*weight_shared=*/false, kEngineNormEps, primary_stream_);
        gemm_bf16(primary_blas_.handle, hc_norm, attn_hc.packed_down_inject, hc_packed,
                  M, static_cast<int>(kHcPackedRows), static_cast<int>(kHcDim),
                  gemv_ws, kSyncPrimGemvWsBytes, primary_stream_, q4_get_device_sm_count());
    }
    if (M <= 16) {
        launch_hc_silu_up_gate_mix_fused(
            hc_packed, attn_hc.up, hc_norm, block_in, M,
            static_cast<int>(kHcPackedRows), static_cast<int>(kHcDim),
            static_cast<int>(kHidden), static_cast<int>(kHidden),
            static_cast<int>(kHcStreams), static_cast<int>(kHcRank), primary_stream_);
    } else {
        launch_hc_silu(hc_packed, hc_low_act, M,
                       static_cast<int>(kHcPackedRows), static_cast<int>(kHcRank),
                       static_cast<int>(kHcRank), static_cast<int>(kHcStreams), primary_stream_);
        gemm_bf16(primary_blas_.handle, hc_low_act, attn_hc.up, hc_up_out,
                  M, static_cast<int>(kHcDim), static_cast<int>(kHcRank),
                  gemv_ws, kSyncPrimGemvWsBytes, primary_stream_, q4_get_device_sm_count());
        launch_hc_gate_mix(hc_norm, hc_up_out, block_in, M,
                           static_cast<int>(kHcDim), static_cast<int>(kHcDim),
                           static_cast<int>(kHidden),
                           static_cast<int>(kHidden), static_cast<int>(kHcStreams),
                           primary_stream_);
    }

    // 4. QSA QKV+Index projection + KV/raw-tail update ONLY (ZERO attention, MoE, final_mixer, lm_head).
    static const int env_mtp_qsa_fuse_qkvidx = []() {
        const char* v = std::getenv("Q4_QSA_FUSE_QKVIDX");
        return (v && v[0]) ? std::atoi(v) : 1;
    }();
    const bool use_fused_mtp_qsa = (M == 1) || (env_mtp_qsa_fuse_qkvidx != 0);
    __nv_bfloat16* qsa_qkv_idx_buf =
        arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kQsaQkvIdxRows);
    __nv_bfloat16* qsa_qkv = qsa_qkv_idx_buf;
    __nv_bfloat16* qsa_idx = use_fused_mtp_qsa
        ? (qsa_qkv_idx_buf + kQsaQkvRows)
        : (qsa_qkv_idx_buf + static_cast<size_t>(M) * kQsaQkvRows);
    const int mtp_qkv_stride = use_fused_mtp_qsa
        ? static_cast<int>(kQsaQkvIdxRows)
        : static_cast<int>(kQsaQkvRows);
    const int mtp_idx_stride = use_fused_mtp_qsa
        ? static_cast<int>(kQsaQkvIdxRows)
        : static_cast<int>(kQsaIdxRows);
    __nv_bfloat16* qsa_q_out = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * 4096u);
    __nv_bfloat16* qsa_gate_out = arena_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * 4096u);
    uint8_t* qsa_iq_out = arena_.alloc<uint8_t>(static_cast<size_t>(M) * 512u);

    const QsaLayerWeights& qw = mtp_weights_->qsa();
    if (use_fused_mtp_qsa) {
        gemm_bf16(primary_blas_.handle, block_in, qw.qkv_idx_proj, qsa_qkv_idx_buf,
                  M, static_cast<int>(kQsaQkvIdxRows), static_cast<int>(kHidden),
                  gemv_ws, kSyncPrimGemvWsBytes, primary_stream_, q4_get_device_sm_count());
    } else if (dual) {
        const __nv_bfloat16* w_idx = qw.qkv_idx_proj + kQsaQkvRows * kHidden;
        moe_fork_evt_.record(primary_stream_);
        Q4_CHECK(cudaStreamWaitEvent(aux_stream_, moe_fork_evt_.handle, 0));
        gemm_bf16(aux_blas_.handle, block_in, w_idx, qsa_idx,
                  M, static_cast<int>(kQsaIdxRows), static_cast<int>(kHidden),
                  aux_gemv_ws, kSyncAuxGemvWsBytes, aux_stream_, q4_get_device_sm_count());
        moe_join_evt_.record(aux_stream_);
        gemm_bf16(primary_blas_.handle, block_in, qw.qkv_idx_proj, qsa_qkv,
                  M, static_cast<int>(kQsaQkvRows), static_cast<int>(kHidden),
                  gemv_ws, kSyncPrimGemvWsBytes, primary_stream_, q4_get_device_sm_count());
        Q4_CHECK(cudaStreamWaitEvent(primary_stream_, moe_join_evt_.handle, 0));
    } else {
        gemm_bf16(primary_blas_.handle, block_in, qw.qkv_idx_proj, qsa_qkv,
                  M, static_cast<int>(kQsaQkvRows), static_cast<int>(kHidden),
                  gemv_ws, kSyncPrimGemvWsBytes, primary_stream_, q4_get_device_sm_count());
        gemm_bf16(primary_blas_.handle, block_in, qw.qkv_idx_proj + kQsaQkvRows * kHidden, qsa_idx,
                  M, static_cast<int>(kQsaIdxRows), static_cast<int>(kHidden),
                  gemv_ws, kSyncPrimGemvWsBytes, primary_stream_, q4_get_device_sm_count());
    }

    QsaPrepareParams pp{};
    pp.qkv = qsa_qkv;
    pp.index_qk = qsa_idx;
    pp.positions = positions;
    pp.seq_ids = seq_ids;
    pp.cu_seqlens_q = cu_seqlens_q;
    pp.seq_lens = seq_lens;
    pp.block_table = block_table;
    pp.rope_table = rope_table_;
    pp.q_norm_w = qw.q_norm;
    pp.k_norm_w = qw.k_norm;
    pp.iq_norm_w = qw.indexer_q_norm;
    pp.ik_norm_w = qw.indexer_k_norm;
    pp.q_out = qsa_q_out;
    pp.gate_out = qsa_gate_out;
    pp.iq_out = qsa_iq_out;
    pp.main_kv_cache = mtp_kv_main_cache_;
    pp.index_k_cache = mtp_kv_index_cache_;
    pp.raw_tail_k = mtp_qsa_raw_tail_k_;
    pp.raw_tail_pos = is_2d_mrope ? mtp_qsa_raw_tail_pos_ : nullptr;
    pp.num_tokens = M;
    pp.num_seqs = B;
    pp.num_pages = static_cast<int>(cfg_.max_kv_pages);
    pp.max_pages = max_pages;
    pp.max_context = static_cast<int>(kMaxLength);
    pp.max_groups_per_seq = is_decode_sync ? 1 : std::max(1, (M + 3) / 4);
    pp.eps = kEngineNormEps;
    pp.is_2d_mrope = is_2d_mrope;
    pp.qkv_stride = mtp_qkv_stride;
    pp.idx_stride = mtp_idx_stride;
    pp.state_indices = state_indices;
    pp.has_initial_states = nullptr;
    qsa_prepare(pp, primary_stream_);
}

void Q4Engine::ensure_mtp_draft_full_graph_captured(int total_tokens, int draft_steps) {
    if (!mtp_enabled() || !cfg_.enable_cuda_graphs) return;
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    const int max_b1_t = static_cast<int>(
        std::min<size_t>(kMtpMaxDraftSteps + 1u, std::max<size_t>(1u, cfg_.max_batched_tokens)));
    if (configured_k < 1 || total_tokens < 1 || total_tokens > max_b1_t ||
        draft_steps < 0 || draft_steps > configured_k) {
        return;
    }
    const size_t t_slot = static_cast<size_t>(total_tokens - 1);
    const size_t k_slot = static_cast<size_t>(draft_steps);
    if (mtp_draft_full_graph_exec_[t_slot][k_slot] != nullptr ||
        mtp_draft_full_graph_capture_failed_[t_slot][k_slot] ||
        mtp_draft_full_buf_.draft_token_ids == nullptr ||
        mtp_draft_tail_cu_ == nullptr ||
        mtp_last_multi_hidden_buf_ == nullptr) {
        return;
    }

    constexpr int kThreads = 256;
    const int T = total_tokens;
    const int K = draft_steps;
    const bool is_decode_sync = (T == 1);
    const bool dual = cfg_.enable_dual_stream;
    const int graph_max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    const int graph_max_vis = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));

    Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    try {
        Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
        in_graph_capture_ = true;

        if (K == 0) {
            run_mtp_sync_only_impl(
                mtp_draft_full_buf_.draft_token_ids,
                mtp_last_multi_hidden_buf_,
                mtp_draft_full_buf_.positions,
                mtp_draft_full_buf_.positions_i32,
                mtp_draft_full_buf_.seq_ids,
                mtp_draft_full_buf_.state_indices,
                is_decode_sync ? mtp_draft_tail_cu_ : mtp_draft_full_buf_.cu_seqlens_q,
                mtp_draft_full_buf_.seq_lens,
                mtp_draft_full_buf_.block_table,
                /*num_seqs=*/1,
                /*total_tokens=*/T,
                /*max_pages=*/graph_max_pages,
                is_decode_sync,
                /*is_2d_mrope=*/false);
        } else {
            {
                auto step0_cap_scope = arena_.scope();
                MtpDraftStepParams p0{};
                p0.spec_step_idx = 0;
                p0.share_topk_index = true;
                p0.skip_topk = false;
                p0.is_decode = is_decode_sync;
                p0.greedy = true;
                p0.is_2d_mrope = false;
                p0.num_seqs = 1;
                p0.total_tokens = T;
                p0.max_pages = graph_max_pages;
                p0.num_kv_pages = static_cast<int>(cfg_.max_kv_pages);
                p0.max_visible_blocks = graph_max_vis;
                p0.num_sms = q4_get_device_sm_count();
                p0.eps = kEngineNormEps;
                p0.sm_scale = kEngineQsaScale;
                p0.input_ids = mtp_draft_full_buf_.draft_token_ids;
                p0.shared_embed_tokens = weights_.embed_tokens();
                p0.multi_hidden_in = mtp_last_multi_hidden_buf_;
                p0.shared_lm_head = weights_.lm_head();
                p0.draft_lm_head_int4 = mtp_draft_lm_head_int4_;
                p0.draft_lm_head_scales = mtp_draft_lm_head_scales_;
                p0.positions = mtp_draft_full_buf_.positions;
                p0.positions_i32 = mtp_draft_full_buf_.positions_i32;
                p0.seq_ids = mtp_draft_full_buf_.seq_ids;
                p0.state_indices = mtp_draft_full_buf_.state_indices;
                p0.cu_seqlens_q =
                    is_decode_sync ? mtp_draft_tail_cu_ : mtp_draft_full_buf_.cu_seqlens_q;
                p0.seq_lens = mtp_draft_full_buf_.seq_lens;
                p0.visible_blocks = mtp_draft_full_buf_.visible_blocks;
                p0.block_table = mtp_draft_full_buf_.block_table;
                p0.rope_table = rope_table_;
                p0.kv_main_cache = mtp_kv_main_cache_;
                p0.kv_index_cache = mtp_kv_index_cache_;
                p0.qsa_raw_tail_k = mtp_qsa_raw_tail_k_;
                p0.qsa_raw_tail_pos = mtp_qsa_raw_tail_pos_;
                p0.shared_topk_indices =
                    is_decode_sync ? mtp_compact_topk_indices_ : mtp_shared_topk_indices_;
                p0.aux_stream = dual ? aux_stream_.handle : nullptr;
                p0.aux_blas = dual ? aux_blas_.handle : nullptr;
                p0.moe_fork_event = dual ? moe_fork_evt_.handle : nullptr;
                p0.moe_join_event = dual ? moe_join_evt_.handle : nullptr;

                MtpDraftStepOutputs o0{};
                int32_t* full_d0_dst =
                    (K == 1) ? mtp_draft_full_buf_.draft_out : mtp_step_token_ids_i32_;
                if (is_decode_sync) {
                    o0.sample_hidden = mtp_step_sample_hidden_;
                    o0.next_multi_hidden = mtp_step_hidden_a_;
                    o0.out_token_ids = full_d0_dst;
                    mtp_draft_step(p0, o0, *mtp_weights_, arena_,
                                   primary_blas_.handle, primary_stream_);
                } else {
                    q4::BF16* step0_multi =
                        arena_.alloc<q4::BF16>(static_cast<size_t>(T) * kHcDim);
                    q4::BF16* step0_sample =
                        arena_.alloc<q4::BF16>(static_cast<size_t>(T) * kHidden);
                    o0.sample_hidden = step0_sample;
                    o0.next_multi_hidden = step0_multi;
                    o0.out_token_ids = nullptr;
                    mtp_draft_step(p0, o0, *mtp_weights_, arena_,
                                   primary_blas_.handle, primary_stream_);

                    mtp_extract_step0_last_rows_v8_kernel<<<dim3(3u, 1u), kThreads,
                                                            0, primary_stream_>>>(
                        step0_sample, step0_multi, mtp_shared_topk_indices_,
                        mtp_draft_full_buf_.cu_seqlens_q,
                        mtp_step_sample_hidden_, mtp_step_hidden_a_,
                        mtp_compact_topk_indices_, 1);
                    Q4_CHECK(cudaGetLastError());

                    if (mtp_draft_lm_head_int4_ != nullptr &&
                        mtp_draft_lm_head_scales_ != nullptr) {
                        const size_t lm_ws_bytes =
                            mtp_draft_lm_head_int4_workspace_bytes(1, q4_get_device_sm_count());
                        void* lm_ws = arena_.alloc_bytes(lm_ws_bytes, kArenaAlignment);
                        launch_mtp_draft_lm_head_int4_argmax(
                            mtp_step_sample_hidden_, mtp_draft_lm_head_int4_,
                            mtp_draft_lm_head_scales_, full_d0_dst,
                            lm_ws, lm_ws_bytes, 1,
                            static_cast<int>(kVocab), static_cast<int>(kHidden),
                            primary_stream_, q4_get_device_sm_count());
                    } else {
                        const size_t lm_ws_bytes =
                            kEngineLmHeadArgmaxMaxBlocks * (sizeof(float) + sizeof(int32_t)) + 512u;
                        void* lm_ws = arena_.alloc_bytes(lm_ws_bytes, kArenaAlignment);
                        launch_lm_head_greedy_argmax(
                            mtp_step_sample_hidden_, weights_.lm_head(), full_d0_dst,
                            lm_ws, lm_ws_bytes, static_cast<int>(kVocab), static_cast<int>(kHidden),
                            primary_stream_, q4_get_device_sm_count());
                    }
                }
            }

            if (K > 1) {
                auto tail_cap_scope = arena_.scope();
                mtp_prep_step1_fused_kernel<<<1, 32, 0, primary_stream_>>>(
                    mtp_qsa_raw_tail_k_, mtp_qsa_raw_tail_pos_,
                    mtp_draft_full_buf_.state_indices,
                    mtp_raw_tail_k_bak_, mtp_raw_tail_pos_bak_,
                    mtp_draft_full_buf_.positions,
                    is_decode_sync ? nullptr : mtp_draft_full_buf_.cu_seqlens_q,
                    mtp_draft_full_buf_.seq_lens,
                    mtp_step_token_ids_i32_, mtp_draft_full_buf_.draft_out,
                    mtp_step_positions_, mtp_step_positions_i32_,
                    mtp_step_seq_lens_, mtp_step_visible_blocks_, mtp_step_token_ids_i64_,
                    1, T, K, false);
                Q4_CHECK(cudaGetLastError());

                q4::BF16* cur_h = mtp_step_hidden_a_;
                q4::BF16* nxt_h = mtp_step_hidden_b_;
                for (int s = 1; s < K; ++s) {
                    MtpDraftStepParams ps{};
                    ps.spec_step_idx = s;
                    ps.share_topk_index = true;
                    ps.skip_topk = true;
                    ps.is_decode = true;
                    ps.greedy = true;
                    ps.is_2d_mrope = false;
                    ps.num_seqs = 1;
                    ps.total_tokens = 1;
                    ps.max_pages = graph_max_pages;
                    ps.num_kv_pages = static_cast<int>(cfg_.max_kv_pages);
                    ps.max_visible_blocks = graph_max_vis;
                    ps.num_sms = q4_get_device_sm_count();
                    ps.eps = kEngineNormEps;
                    ps.sm_scale = kEngineQsaScale;
                    ps.input_ids = mtp_step_token_ids_i64_;
                    ps.shared_embed_tokens = weights_.embed_tokens();
                    ps.multi_hidden_in = cur_h;
                    ps.shared_lm_head = weights_.lm_head();
                    ps.draft_lm_head_int4 = mtp_draft_lm_head_int4_;
                    ps.draft_lm_head_scales = mtp_draft_lm_head_scales_;
                    ps.positions = mtp_step_positions_;
                    ps.positions_i32 = mtp_step_positions_i32_;
                    ps.seq_ids = mtp_step_seq_ids_;
                    ps.state_indices = mtp_draft_full_buf_.state_indices;
                    ps.cu_seqlens_q = mtp_draft_tail_cu_;
                    ps.seq_lens = mtp_step_seq_lens_;
                    ps.visible_blocks = mtp_step_visible_blocks_;
                    ps.block_table = mtp_draft_full_buf_.block_table;
                    ps.rope_table = rope_table_;
                    ps.kv_main_cache = mtp_kv_main_cache_;
                    ps.kv_index_cache = mtp_kv_index_cache_;
                    ps.qsa_raw_tail_k = mtp_qsa_raw_tail_k_;
                    ps.qsa_raw_tail_pos = mtp_qsa_raw_tail_pos_;
                    ps.shared_topk_indices = mtp_compact_topk_indices_;
                    ps.aux_stream = dual ? aux_stream_.handle : nullptr;
                    ps.aux_blas = dual ? aux_blas_.handle : nullptr;
                    ps.moe_fork_event = dual ? moe_fork_evt_.handle : nullptr;
                    ps.moe_join_event = dual ? moe_join_evt_.handle : nullptr;

                    MtpDraftStepOutputs os{};
                    os.sample_hidden = mtp_step_sample_hidden_;
                    os.next_multi_hidden = nxt_h;
                    os.out_token_ids = mtp_step_token_ids_i32_;
                    mtp_draft_step(ps, os, *mtp_weights_, arena_,
                                   primary_blas_.handle, primary_stream_);

                    if (s + 1 < K) {
                        mtp_scatter_and_advance_meta_kernel<<<1, 32, 0, primary_stream_>>>(
                            mtp_step_token_ids_i32_, mtp_draft_full_buf_.draft_out,
                            mtp_step_positions_, mtp_step_positions_i32_,
                            mtp_step_seq_lens_, mtp_step_visible_blocks_,
                            mtp_step_token_ids_i64_, 1, K, s, false);
                        Q4_CHECK_CUDA_LAUNCH();
                    } else {
                        mtp_finish_tail_fused_kernel<<<1, 32, 0, primary_stream_>>>(
                            mtp_step_token_ids_i32_, mtp_draft_full_buf_.draft_out,
                            mtp_raw_tail_k_bak_, mtp_raw_tail_pos_bak_,
                            mtp_draft_full_buf_.state_indices,
                            mtp_qsa_raw_tail_k_, mtp_qsa_raw_tail_pos_,
                            1, K, s, false);
                        Q4_CHECK_CUDA_LAUNCH();
                    }
                    Q4_CHECK(cudaGetLastError());
                    std::swap(cur_h, nxt_h);
                }
            }
        }

        Q4_CHECK(cudaStreamEndCapture(primary_stream_, &mtp_draft_full_graph_[t_slot][k_slot]));
        in_graph_capture_ = false;
        const cudaError_t inst = cudaGraphInstantiate(&mtp_draft_full_graph_exec_[t_slot][k_slot],
                                                      mtp_draft_full_graph_[t_slot][k_slot],
                                                      nullptr, nullptr, 0);
        cudaGraphDestroy(mtp_draft_full_graph_[t_slot][k_slot]);
        mtp_draft_full_graph_[t_slot][k_slot] = nullptr;
        Q4_CHECK(inst);
        Q4_CHECK(cudaGraphUpload(mtp_draft_full_graph_exec_[t_slot][k_slot], primary_stream_));
    } catch (...) {
        if (in_graph_capture_) {
            in_graph_capture_ = false;
            cudaGraph_t discarded = nullptr;
            (void)cudaStreamEndCapture(primary_stream_, &discarded);
            if (discarded != nullptr) cudaGraphDestroy(discarded);
        }
        (void)cudaGetLastError();
        if (mtp_draft_full_graph_[t_slot][k_slot] != nullptr) {
            cudaGraphDestroy(mtp_draft_full_graph_[t_slot][k_slot]);
            mtp_draft_full_graph_[t_slot][k_slot] = nullptr;
        }
        if (mtp_draft_full_graph_exec_[t_slot][k_slot] != nullptr) {
            cudaGraphExecDestroy(mtp_draft_full_graph_exec_[t_slot][k_slot]);
            mtp_draft_full_graph_exec_[t_slot][k_slot] = nullptr;
        }
        mtp_draft_full_graph_capture_failed_[t_slot][k_slot] = true;
    }
}

void Q4Engine::precapture_all_mtp_draft_full_graphs() {
    if (!mtp_enabled() || !cfg_.enable_cuda_graphs) return;
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    const int max_b1_t = static_cast<int>(
        std::min<size_t>(kMtpMaxDraftSteps + 1u, std::max<size_t>(1u, cfg_.max_batched_tokens)));
    for (int t = 1; t <= max_b1_t; ++t) {
        for (int k = 0; k <= configured_k; ++k) {
            ensure_mtp_draft_full_graph_captured(t, k);
        }
    }
}

void Q4Engine::ensure_mtp_verify_b1_graph_captured(int draft_len,
                                                   bool is_stochastic,
                                                   int top_k) {
    if (!mtp_enabled() || !cfg_.enable_cuda_graphs || mtp_verify_graph_buf_.token_ids == nullptr) {
        return;
    }
    const int max_b1_k = static_cast<int>(mtp_b1_max_verify_depth());
    if (draft_len < 1 || draft_len > max_b1_k) return;
    const int M = draft_len + 1;
    if (static_cast<size_t>(M) > cfg_.max_batched_tokens) return;
    const size_t k_idx = static_cast<size_t>(draft_len - 1);
    const int snap_base = static_cast<int>(cfg_.max_resident_states);
    const int graph_max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    const int graph_max_vis = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));

    if (!is_stochastic) {
        if (mtp_verify_b1_graph_exec_[k_idx] != nullptr ||
            mtp_verify_b1_graph_capture_failed_[k_idx]) {
            return;
        }
        reset_mtp_verify_graph_buf_for_capture(
            mtp_verify_graph_buf_, 1u, static_cast<size_t>(draft_len));
        EngineForwardInputs cap_in{};
        cap_in.token_ids = mtp_verify_graph_buf_.token_ids;
        cap_in.positions = mtp_verify_graph_buf_.positions;
        cap_in.positions_i32 = mtp_verify_graph_buf_.positions_i32;
        cap_in.seq_ids = mtp_verify_graph_buf_.seq_ids;
        cap_in.state_indices = mtp_verify_graph_buf_.state_indices;
        cap_in.cu_seqlens_q = mtp_verify_graph_buf_.cu_seqlens_q;
        cap_in.seq_lens = mtp_verify_graph_buf_.seq_lens;
        cap_in.visible_blocks = mtp_verify_graph_buf_.visible_blocks;
        cap_in.block_table = mtp_verify_graph_buf_.block_table;
        cap_in.has_initial_states = mtp_verify_graph_buf_.has_initial_states;
        cap_in.num_seqs = 1;
        cap_in.total_tokens = M;
        cap_in.max_pages = graph_max_pages;
        cap_in.max_visible_blocks = graph_max_vis;
        cap_in.is_2d_mrope = false;
        cap_in.sampling.greedy = true;

        EngineForwardOutputs cap_out{};
        cap_out.out_token_ids = mtp_verify_out_tokens_;
        cap_out.out_logits = nullptr;
        cap_out.out_multi_hidden = mtp_last_multi_hidden_buf_;
        cap_out.all_token_outputs = true;

        MtpVerifyParams cap_vp{};
        cap_vp.batch_size = 1;
        cap_vp.draft_len = draft_len;
        cap_vp.vocab_size = static_cast<int>(kVocab);
        cap_vp.greedy = true;
        cap_vp.draft_tokens = mtp_verify_graph_buf_.draft_tokens;
        cap_vp.target_tokens = mtp_verify_out_tokens_;
        cap_vp.bonus_tokens = mtp_verify_out_tokens_ + draft_len;
        cap_vp.out_results = mtp_verify_result_dev_;

        Q4_CHECK(cudaStreamSynchronize(primary_stream_));
        try {
            Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
            in_graph_capture_ = true;
            mtp_init_verify_seq_lens_kernel<<<1, 32, 0, primary_stream_>>>(
                cap_in.seq_lens, mtp_verify_seq_lens_, 1, cap_in.total_tokens);
            Q4_CHECK(cudaGetLastError());
            run_forward_impl(cap_in, cap_out, /*is_decode=*/true,
                             /*in_graph_capture=*/true, snap_base);
            mtp_verify_drafts(cap_vp, primary_stream_);
            launch_mtp_verify_rollback_impl(
                mtp_verify_graph_buf_.state_indices,
                /*active_batch_size_dev=*/nullptr,
                /*max_batch_size=*/1,
                draft_len,
                snap_base,
                static_cast<int>(mtp_snapshot_stride()));
            Q4_CHECK(cudaMemcpyAsync(mtp_verify_result_host_, mtp_verify_result_dev_,
                                     sizeof(MtpVerifyDeviceOutput),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamEndCapture(primary_stream_, &mtp_verify_b1_graph_[k_idx]));
            in_graph_capture_ = false;
            const cudaError_t inst = cudaGraphInstantiate(&mtp_verify_b1_graph_exec_[k_idx],
                                                          mtp_verify_b1_graph_[k_idx],
                                                          nullptr, nullptr, 0);
            cudaGraphDestroy(mtp_verify_b1_graph_[k_idx]);
            mtp_verify_b1_graph_[k_idx] = nullptr;
            Q4_CHECK(inst);
            Q4_CHECK(cudaGraphUpload(mtp_verify_b1_graph_exec_[k_idx], primary_stream_));
        } catch (...) {
            if (in_graph_capture_) {
                in_graph_capture_ = false;
                cudaGraph_t discarded = nullptr;
                (void)cudaStreamEndCapture(primary_stream_, &discarded);
                if (discarded != nullptr) cudaGraphDestroy(discarded);
            }
            (void)cudaGetLastError();
            if (mtp_verify_b1_graph_[k_idx] != nullptr) {
                cudaGraphDestroy(mtp_verify_b1_graph_[k_idx]);
                mtp_verify_b1_graph_[k_idx] = nullptr;
            }
            if (mtp_verify_b1_graph_exec_[k_idx] != nullptr) {
                cudaGraphExecDestroy(mtp_verify_b1_graph_exec_[k_idx]);
                mtp_verify_b1_graph_exec_[k_idx] = nullptr;
            }
            mtp_verify_b1_graph_capture_failed_[k_idx] = true;
        }
        return;
    }

    if (M <= 32 && top_k >= 1 && top_k <= 64) {
        if (mtp_verify_b1_topk_graph_capture_failed_[k_idx]) return;
        if (mtp_verify_b1_topk_graph_exec_[k_idx] != nullptr &&
            top_k <= mtp_verify_b1_topk_graph_k_[k_idx]) {
            return;
        }
        const int cap_k = (mtp_verify_b1_topk_graph_exec_[k_idx] == nullptr) ? top_k : 64;
        if (mtp_verify_b1_topk_graph_exec_[k_idx] != nullptr) {
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            cudaGraphExecDestroy(mtp_verify_b1_topk_graph_exec_[k_idx]);
            mtp_verify_b1_topk_graph_exec_[k_idx] = nullptr;
        }
        if (mtp_verify_b1_topk_graph_[k_idx] != nullptr) {
            cudaGraphDestroy(mtp_verify_b1_topk_graph_[k_idx]);
            mtp_verify_b1_topk_graph_[k_idx] = nullptr;
        }
        mtp_verify_b1_topk_graph_vals_[k_idx] = nullptr;
        mtp_verify_b1_topk_graph_ids_[k_idx] = nullptr;
        mtp_verify_b1_topk_graph_k_[k_idx] = 0;

        reset_mtp_verify_graph_buf_for_capture(
            mtp_verify_graph_buf_, 1u, static_cast<size_t>(draft_len));
        auto cap_scope = arena_.scope();
        float* cap_vals = arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
        int32_t* cap_ids =
            arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));

        EngineForwardInputs cap_in{};
        cap_in.token_ids = mtp_verify_graph_buf_.token_ids;
        cap_in.positions = mtp_verify_graph_buf_.positions;
        cap_in.positions_i32 = mtp_verify_graph_buf_.positions_i32;
        cap_in.seq_ids = mtp_verify_graph_buf_.seq_ids;
        cap_in.state_indices = mtp_verify_graph_buf_.state_indices;
        cap_in.cu_seqlens_q = mtp_verify_graph_buf_.cu_seqlens_q;
        cap_in.seq_lens = mtp_verify_graph_buf_.seq_lens;
        cap_in.visible_blocks = mtp_verify_graph_buf_.visible_blocks;
        cap_in.block_table = mtp_verify_graph_buf_.block_table;
        cap_in.has_initial_states = mtp_verify_graph_buf_.has_initial_states;
        cap_in.num_seqs = 1;
        cap_in.total_tokens = M;
        cap_in.max_pages = graph_max_pages;
        cap_in.max_visible_blocks = graph_max_vis;
        cap_in.is_2d_mrope = false;
        cap_in.sampling.greedy = false;
        cap_in.sampling.temperature = 1.0f;

        EngineForwardOutputs cap_out{};
        cap_out.out_token_ids = nullptr;
        cap_out.out_logits = nullptr;
        cap_out.out_topk_vals = cap_vals;
        cap_out.out_topk_ids = cap_ids;
        cap_out.topk_k = cap_k;
        cap_out.out_multi_hidden = mtp_last_multi_hidden_buf_;
        cap_out.all_token_outputs = true;

        Q4_CHECK(cudaStreamSynchronize(primary_stream_));
        try {
            Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
            in_graph_capture_ = true;
            mtp_init_verify_seq_lens_kernel<<<1, 32, 0, primary_stream_>>>(
                cap_in.seq_lens, mtp_verify_seq_lens_, 1, cap_in.total_tokens);
            Q4_CHECK(cudaGetLastError());
            run_forward_impl(cap_in, cap_out, /*is_decode=*/true,
                             /*in_graph_capture=*/true, snap_base);
            launch_mtp_verify_stochastic_from_topk_f32(
                cap_vals, cap_ids, mtp_verify_graph_buf_.draft_tokens,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_,
                mtp_verify_result_dev_, 1, draft_len, cap_k, static_cast<int>(kVocab),
                primary_stream_, 1);
            launch_mtp_verify_rollback_impl(
                mtp_verify_graph_buf_.state_indices,
                /*active_batch_size_dev=*/nullptr,
                /*max_batch_size=*/1,
                draft_len,
                snap_base,
                static_cast<int>(mtp_snapshot_stride()));
            Q4_CHECK(cudaMemcpyAsync(mtp_verify_result_host_, mtp_verify_result_dev_,
                                     sizeof(MtpVerifyDeviceOutput),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamEndCapture(primary_stream_, &mtp_verify_b1_topk_graph_[k_idx]));
            in_graph_capture_ = false;
            const cudaError_t inst = cudaGraphInstantiate(&mtp_verify_b1_topk_graph_exec_[k_idx],
                                                          mtp_verify_b1_topk_graph_[k_idx],
                                                          nullptr, nullptr, 0);
            cudaGraphDestroy(mtp_verify_b1_topk_graph_[k_idx]);
            mtp_verify_b1_topk_graph_[k_idx] = nullptr;
            Q4_CHECK(inst);
            Q4_CHECK(cudaGraphUpload(mtp_verify_b1_topk_graph_exec_[k_idx], primary_stream_));
            mtp_verify_b1_topk_graph_vals_[k_idx] = cap_vals;
            mtp_verify_b1_topk_graph_ids_[k_idx] = cap_ids;
            mtp_verify_b1_topk_graph_k_[k_idx] = cap_k;
        } catch (...) {
            if (in_graph_capture_) {
                in_graph_capture_ = false;
                cudaGraph_t discarded = nullptr;
                (void)cudaStreamEndCapture(primary_stream_, &discarded);
                if (discarded != nullptr) cudaGraphDestroy(discarded);
            }
            (void)cudaGetLastError();
            if (mtp_verify_b1_topk_graph_[k_idx] != nullptr) {
                cudaGraphDestroy(mtp_verify_b1_topk_graph_[k_idx]);
                mtp_verify_b1_topk_graph_[k_idx] = nullptr;
            }
            if (mtp_verify_b1_topk_graph_exec_[k_idx] != nullptr) {
                cudaGraphExecDestroy(mtp_verify_b1_topk_graph_exec_[k_idx]);
                mtp_verify_b1_topk_graph_exec_[k_idx] = nullptr;
            }
            mtp_verify_b1_topk_graph_vals_[k_idx] = nullptr;
            mtp_verify_b1_topk_graph_ids_[k_idx] = nullptr;
            mtp_verify_b1_topk_graph_k_[k_idx] = 0;
            mtp_verify_b1_topk_graph_capture_failed_[k_idx] = true;
        }
        return;
    }

    if (mtp_verify_b1_logits_graph_exec_[k_idx] != nullptr ||
        mtp_verify_b1_logits_graph_capture_failed_[k_idx]) {
        return;
    }
    reset_mtp_verify_graph_buf_for_capture(
        mtp_verify_graph_buf_, 1u, static_cast<size_t>(draft_len));
    auto cap_scope = arena_.scope();
    q4::BF16* cap_logits = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kVocab);

    EngineForwardInputs cap_in{};
    cap_in.token_ids = mtp_verify_graph_buf_.token_ids;
    cap_in.positions = mtp_verify_graph_buf_.positions;
    cap_in.positions_i32 = mtp_verify_graph_buf_.positions_i32;
    cap_in.seq_ids = mtp_verify_graph_buf_.seq_ids;
    cap_in.state_indices = mtp_verify_graph_buf_.state_indices;
    cap_in.cu_seqlens_q = mtp_verify_graph_buf_.cu_seqlens_q;
    cap_in.seq_lens = mtp_verify_graph_buf_.seq_lens;
    cap_in.visible_blocks = mtp_verify_graph_buf_.visible_blocks;
    cap_in.block_table = mtp_verify_graph_buf_.block_table;
    cap_in.has_initial_states = mtp_verify_graph_buf_.has_initial_states;
    cap_in.num_seqs = 1;
    cap_in.total_tokens = M;
    cap_in.max_pages = graph_max_pages;
    cap_in.max_visible_blocks = graph_max_vis;
    cap_in.is_2d_mrope = false;
    cap_in.sampling.greedy = false;
    cap_in.sampling.temperature = 1.0f;

    EngineForwardOutputs cap_out{};
    cap_out.out_token_ids = nullptr;
    cap_out.out_logits = cap_logits;
    cap_out.out_multi_hidden = mtp_last_multi_hidden_buf_;
    cap_out.all_token_outputs = true;

    Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    try {
        Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
        in_graph_capture_ = true;
        mtp_init_verify_seq_lens_kernel<<<1, 32, 0, primary_stream_>>>(
            cap_in.seq_lens, mtp_verify_seq_lens_, 1, cap_in.total_tokens);
        Q4_CHECK(cudaGetLastError());
        run_forward_impl(cap_in, cap_out, /*is_decode=*/true,
                         /*in_graph_capture=*/true, snap_base);
        Q4_CHECK(cudaStreamEndCapture(primary_stream_, &mtp_verify_b1_logits_graph_[k_idx]));
        in_graph_capture_ = false;
        const cudaError_t inst = cudaGraphInstantiate(&mtp_verify_b1_logits_graph_exec_[k_idx],
                                                      mtp_verify_b1_logits_graph_[k_idx],
                                                      nullptr, nullptr, 0);
        cudaGraphDestroy(mtp_verify_b1_logits_graph_[k_idx]);
        mtp_verify_b1_logits_graph_[k_idx] = nullptr;
        Q4_CHECK(inst);
        Q4_CHECK(cudaGraphUpload(mtp_verify_b1_logits_graph_exec_[k_idx], primary_stream_));
        mtp_verify_b1_logits_graph_out_[k_idx] = cap_logits;
    } catch (...) {
        if (in_graph_capture_) {
            in_graph_capture_ = false;
            cudaGraph_t discarded = nullptr;
            (void)cudaStreamEndCapture(primary_stream_, &discarded);
            if (discarded != nullptr) cudaGraphDestroy(discarded);
        }
        (void)cudaGetLastError();
        if (mtp_verify_b1_logits_graph_[k_idx] != nullptr) {
            cudaGraphDestroy(mtp_verify_b1_logits_graph_[k_idx]);
            mtp_verify_b1_logits_graph_[k_idx] = nullptr;
        }
        if (mtp_verify_b1_logits_graph_exec_[k_idx] != nullptr) {
            cudaGraphExecDestroy(mtp_verify_b1_logits_graph_exec_[k_idx]);
            mtp_verify_b1_logits_graph_exec_[k_idx] = nullptr;
        }
        mtp_verify_b1_logits_graph_out_[k_idx] = nullptr;
        mtp_verify_b1_logits_graph_capture_failed_[k_idx] = true;
    }
}

void Q4Engine::precapture_b1_mtp_graphs_if_needed(bool is_stochastic, int top_k) {
    if (!mtp_enabled() || !cfg_.enable_cuda_graphs || mtp_verify_graph_buf_.token_ids == nullptr) {
        return;
    }
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    if (configured_k < 1) return;
    const int max_b1_k = static_cast<int>(mtp_b1_max_verify_depth());
    for (int k = 1; k <= max_b1_k; ++k) {
        ensure_mtp_verify_b1_graph_captured(k, is_stochastic, top_k);
    }
    precapture_all_mtp_draft_full_graphs();
}

bool Q4Engine::has_captured_mtp_draft_full_graph(int total_tokens) const noexcept {
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    return has_captured_mtp_draft_full_graph(total_tokens, configured_k);
}

bool Q4Engine::has_captured_mtp_draft_full_graph(int total_tokens,
                                                 int draft_steps) const noexcept {
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    if (total_tokens < 1 || total_tokens > static_cast<int>(kMtpMaxDraftSteps + 1u) ||
        draft_steps < 0 || draft_steps > configured_k) {
        return false;
    }
    return mtp_draft_full_graph_exec_[static_cast<size_t>(total_tokens - 1)]
                                     [static_cast<size_t>(draft_steps)] != nullptr;
}

bool Q4Engine::can_pipeline_b1_mtp_verify(int draft_len,
                                          bool is_stochastic,
                                          int top_k) const noexcept {
    if (!mtp_enabled() || !cfg_.enable_cuda_graphs || !weights_.ple_table_on_gpu() ||
        ple_hash_consts_dev_ == nullptr || mtp_b1_verify_meta_host_ == nullptr ||
        mtp_b1_verify_meta_dev_ == nullptr || mtp_draft_full_buf_.draft_out == nullptr) {
        return false;
    }
    const int max_b1_k = static_cast<int>(mtp_b1_max_verify_depth());
    if (draft_len < 1 || draft_len > max_b1_k) {
        return false;
    }
    const size_t k_idx = static_cast<size_t>(draft_len - 1);
    if (!is_stochastic) {
        return mtp_verify_b1_graph_exec_[k_idx] != nullptr;
    }
    return mtp_verify_b1_topk_graph_exec_[k_idx] != nullptr &&
           mtp_verify_b1_topk_graph_vals_[k_idx] != nullptr &&
           mtp_verify_b1_topk_graph_ids_[k_idx] != nullptr &&
           top_k >= 1 && top_k <= mtp_verify_b1_topk_graph_k_[k_idx];
}

void Q4Engine::mtp_sync_and_draft_b1_fast(const MtpB1DraftInputs& in,
                                          int32_t* pinned_draft_out_host,
                                          cudaEvent_t done_event) {
    if (!mtp_enabled()) {
        throw std::runtime_error("Q4Engine::mtp_sync_and_draft_b1_fast called with mtp_depth == 0");
    }
    const int T = static_cast<int>(in.shifted_tokens.size());
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    if (T < 1 || T > static_cast<int>(kMtpMaxDraftSteps + 1u) ||
        in.draft_steps < 0 || in.draft_steps > configured_k) {
        throw std::invalid_argument("Q4Engine::mtp_sync_and_draft_b1_fast: invalid T or draft_steps");
    }
    ensure_mtp_draft_full_graph_captured(T, in.draft_steps);
    const size_t t_slot = static_cast<size_t>(T - 1);
    const size_t k_slot = static_cast<size_t>(in.draft_steps);
    if (mtp_draft_full_graph_exec_[t_slot][k_slot] == nullptr) {
        throw std::runtime_error("Q4Engine::mtp_sync_and_draft_b1_fast: full draft graph unavailable");
    }

    MtpB1DraftMetaSlab& h = *mtp_b1_draft_meta_host_;
    for (int i = 0; i < T; ++i) {
        const size_t pos = in.start_pos + static_cast<size_t>(i);
        h.draft_token_ids[i] = in.shifted_tokens[static_cast<size_t>(i)];
        h.positions[i] = static_cast<int64_t>(pos);
        h.positions_i32[i] = static_cast<int32_t>(pos);
        h.visible_blocks[i] = static_cast<int32_t>((pos + 1u) / 4u);
    }
    h.state_index = static_cast<int32_t>(in.state_slot);
    h.cu_seqlens_q[0] = 0;
    h.cu_seqlens_q[1] = T;
    h.seq_len = static_cast<int32_t>(in.start_pos + static_cast<size_t>(T));
    h.total_tokens = T;

    Q4_CHECK(cudaMemcpyAsync(mtp_b1_draft_meta_dev_, mtp_b1_draft_meta_host_,
                             sizeof(MtpB1DraftMetaSlab), cudaMemcpyHostToDevice, primary_stream_));
    if (in.block_table_dirty) {
        const size_t copy_pages =
            std::min(in.pages.size(), SessionGeometry::kMaxPagesPerSequence);
        if (copy_pages > 0) {
            std::copy_n(in.pages.data(), copy_pages, mtp_b1_draft_bt_host_);
            Q4_CHECK(cudaMemcpyAsync(mtp_draft_full_buf_.block_table, mtp_b1_draft_bt_host_,
                                     copy_pages * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
        }
    }
    mtp_stage_b1_draft_meta_kernel<<<1, 32, 0, primary_stream_>>>(
        mtp_b1_draft_meta_dev_,
        mtp_draft_full_buf_.draft_token_ids, mtp_draft_full_buf_.positions,
        mtp_draft_full_buf_.positions_i32, mtp_draft_full_buf_.seq_ids,
        mtp_draft_full_buf_.state_indices, mtp_draft_full_buf_.cu_seqlens_q,
        mtp_draft_full_buf_.seq_lens, mtp_draft_full_buf_.visible_blocks);
    Q4_CHECK(cudaGetLastError());
    Q4_CHECK(cudaGraphLaunch(mtp_draft_full_graph_exec_[t_slot][k_slot], primary_stream_));
    if (in.draft_steps > 0 && pinned_draft_out_host != nullptr) {
        Q4_CHECK(cudaMemcpyAsync(pinned_draft_out_host, mtp_draft_full_buf_.draft_out,
                                 static_cast<size_t>(in.draft_steps) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, primary_stream_));
    }
    if (done_event != nullptr) {
        Q4_CHECK(cudaEventRecord(done_event, primary_stream_));
    }
}

void Q4Engine::mtp_sync_and_draft(const MtpSyncInputs& in, MtpDraftBatchOutputs& out) {
    if (!mtp_enabled()) {
        throw std::runtime_error("Q4Engine::mtp_sync_and_draft called with mtp_depth == 0");
    }
    if (in.num_seqs <= 0 || in.total_tokens <= 0) {
        return;
    }
    const int B = in.num_seqs;
    const int T = in.total_tokens;
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    if (in.draft_steps < 0 || in.draft_steps > static_cast<int>(kMtpMaxDraftSteps)) {
        throw std::invalid_argument("Q4Engine::mtp_sync_and_draft: draft_steps out of [0, 5]");
    }
    if (in.draft_steps > 0 && out.draft_tokens == nullptr) {
        throw std::invalid_argument("Q4Engine::mtp_sync_and_draft: null draft_tokens output");
    }
    if (B > static_cast<int>(cfg_.max_batch_size) ||
        T > static_cast<int>(cfg_.max_batched_tokens)) {
        throw std::invalid_argument("Q4Engine::mtp_sync_and_draft: batch/token count exceeds capacity");
    }

    const bool is_decode_sync = (T == B);
    const bool dual = cfg_.enable_dual_stream;
    const int graph_max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    const int graph_max_vis = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));
    const int32_t* step0_cu =
        (in.cu_seqlens_q != nullptr) ? in.cu_seqlens_q : (is_decode_sync ? mtp_step_cu_seqlens_q_ : nullptr);
    const int32_t* step0_seq_ids =
        (in.seq_ids != nullptr) ? in.seq_ids : (is_decode_sync ? mtp_step_seq_ids_ : nullptr);

    // Fast path: full Step 0 (T=c) + Steps 1..K-1 (or K=0 sync-only) captured in one CUDA Graph
    // for steady-state B=1 verify->draft (c in [1, kMtpMaxDraftSteps + 1], K in [0, configured_k]).
    const bool use_draft_full_graph =
        cfg_.enable_cuda_graphs &&
        B == 1 &&
        configured_k >= 1 &&
        in.draft_steps >= 0 &&
        in.draft_steps <= configured_k &&
        !in.is_2d_mrope &&
        T >= 1 &&
        T <= static_cast<int>(kMtpMaxDraftSteps + 1u) &&
        in.multi_hidden_in == mtp_last_multi_hidden_buf_ &&
        in.multi_hidden_in != nullptr &&
        (is_decode_sync || step0_cu != nullptr) &&
        !mtp_draft_full_graph_capture_failed_[static_cast<size_t>(T - 1)]
                                             [static_cast<size_t>(in.draft_steps)] &&
        in.max_pages > 0 &&
        in.max_pages <= graph_max_pages &&
        in.max_visible_blocks <= graph_max_vis &&
        mtp_draft_full_buf_.draft_token_ids != nullptr &&
        mtp_draft_tail_cu_ != nullptr;

    if (use_draft_full_graph) {
        constexpr int kThreads = 256;
        const size_t t_slot = static_cast<size_t>(T - 1);
        const size_t k_slot = static_cast<size_t>(in.draft_steps);
        ensure_mtp_draft_full_graph_captured(T, in.draft_steps);

        if (mtp_draft_full_graph_exec_[t_slot][k_slot] != nullptr) {
            mtp_stage_full_graph_inputs_kernel<<<1, kThreads, 0, primary_stream_>>>(
                in.draft_token_ids, in.positions, in.positions_i32, step0_seq_ids,
                in.state_indices, step0_cu, in.seq_lens, in.visible_blocks, in.block_table,
                mtp_draft_full_buf_.draft_token_ids, mtp_draft_full_buf_.positions,
                mtp_draft_full_buf_.positions_i32, mtp_draft_full_buf_.seq_ids,
                mtp_draft_full_buf_.state_indices, mtp_draft_full_buf_.cu_seqlens_q,
                mtp_draft_full_buf_.seq_lens, mtp_draft_full_buf_.visible_blocks,
                mtp_draft_full_buf_.block_table,
                T, in.max_pages, !is_decode_sync);
            Q4_CHECK(cudaGetLastError());
            Q4_CHECK(cudaGraphLaunch(mtp_draft_full_graph_exec_[t_slot][k_slot], primary_stream_));
            if (in.draft_steps > 0 && out.draft_tokens != mtp_draft_full_buf_.draft_out) {
                Q4_CHECK(cudaMemcpyAsync(out.draft_tokens, mtp_draft_full_buf_.draft_out,
                                         static_cast<size_t>(in.draft_steps) * sizeof(int32_t),
                                         cudaMemcpyDeviceToDevice, primary_stream_));
            }
            return;
        }
    }

    // Fast eager sync-only pass (e.g. non-last prefill chunk): update MTP QSA KV & raw tail ONLY.
    if (in.draft_steps == 0) {
        if (!is_decode_sync && step0_cu == nullptr) {
            throw std::invalid_argument(
                "Q4Engine::mtp_sync_and_draft: cu_seqlens_q required when total_tokens != num_seqs");
        }
        run_mtp_sync_only_impl(
            in.draft_token_ids, in.multi_hidden_in,
            in.positions, in.positions_i32, step0_seq_ids,
            in.state_indices, step0_cu, in.seq_lens, in.block_table,
            B, T, in.max_pages, is_decode_sync, in.is_2d_mrope);
        return;
    }

    const bool use_draft_tail_graph =
        cfg_.enable_cuda_graphs &&
        B == 1 &&
        configured_k >= 2 &&
        in.draft_steps == configured_k &&
        !in.is_2d_mrope &&
        !mtp_draft_tail_graph_capture_failed_ &&
        in.max_pages > 0 &&
        in.max_pages <= graph_max_pages &&
        mtp_draft_tail_out_ != nullptr;

    // Pre-compute batched draft-tail graph eligibility so Step 0 writes top-k indices
    // directly into mtp_compact_topk_indices_ when is_decode_sync is true (avoiding stale
    // top-k reads on B >= 2 graph replay when all lanes accepted 0 drafts).
    const size_t draft_tail_b_pad =
        (B >= 2) ? select_mtp_graph_bucket(static_cast<size_t>(B), mtp_max_batch_size()) : 0u;
    const int draft_tail_bi = mtp_graph_bucket_index(draft_tail_b_pad);
    const bool use_batched_draft_tail_graph =
        cfg_.enable_cuda_graphs &&
        draft_tail_bi >= 0 &&
        configured_k >= 2 &&
        in.draft_steps == configured_k &&
        !in.is_2d_mrope &&
        !mtp_draft_tail_batch_graph_capture_failed_[static_cast<size_t>(draft_tail_bi)] &&
        in.max_pages > 0 &&
        in.max_pages <= graph_max_pages &&
        in.max_visible_blocks <= graph_max_vis &&
        (static_cast<size_t>(B) == draft_tail_b_pad ||
         (in.pad_state_slot != kInvalidStateSlot && in.pad_page_id != kInvalidPage)) &&
        mtp_draft_tail_batch_buf_[static_cast<size_t>(draft_tail_bi)].draft_out != nullptr;

    // Step 0: run over all T shifted target tokens (positions & multi_hidden_in MUST stay unshifted).
    // Scoped so step-0 temporary scratch-pool allocations are popped before draft-tail graph capture/replay.
    int32_t* d0_dst = (in.draft_steps == 1) ? out.draft_tokens : mtp_step_token_ids_i32_;
    const bool use_compact_topk_step0 =
        (use_draft_tail_graph || use_batched_draft_tail_graph) && is_decode_sync;
    int32_t* shared_topk_for_steps =
        use_compact_topk_step0 ? mtp_compact_topk_indices_ : mtp_shared_topk_indices_;
    {
        auto step0_scope = arena_.scope();
        MtpDraftStepParams p0{};
        p0.spec_step_idx = 0;
        p0.share_topk_index = true;
        p0.skip_topk = false;
        p0.is_decode = is_decode_sync;
        p0.greedy = true;
        p0.is_2d_mrope = in.is_2d_mrope;
        p0.num_seqs = B;
        p0.total_tokens = T;
        p0.max_pages = in.max_pages;
        p0.num_kv_pages = static_cast<int>(cfg_.max_kv_pages);
        p0.max_visible_blocks = in.max_visible_blocks;
        p0.num_sms = q4_get_device_sm_count();
        p0.eps = kEngineNormEps;
        p0.sm_scale = kEngineQsaScale;
        p0.input_ids = in.draft_token_ids;
        p0.shared_embed_tokens = weights_.embed_tokens();
        p0.multi_hidden_in = in.multi_hidden_in;
        p0.shared_lm_head = (in.draft_steps > 0) ? weights_.lm_head() : nullptr;
        p0.draft_lm_head_int4 = (in.draft_steps > 0) ? mtp_draft_lm_head_int4_ : nullptr;
        p0.draft_lm_head_scales = (in.draft_steps > 0) ? mtp_draft_lm_head_scales_ : nullptr;
        p0.positions = in.positions;
        p0.positions_i32 = in.positions_i32;
        p0.seq_ids = step0_seq_ids;
        p0.state_indices = in.state_indices;
        p0.cu_seqlens_q = step0_cu;
        p0.seq_lens = in.seq_lens;
        p0.visible_blocks = in.visible_blocks;
        p0.block_table = in.block_table;
        p0.rope_table = rope_table_;
        p0.kv_main_cache = mtp_kv_main_cache_;
        p0.kv_index_cache = mtp_kv_index_cache_;
        p0.qsa_raw_tail_k = mtp_qsa_raw_tail_k_;
        p0.qsa_raw_tail_pos = mtp_qsa_raw_tail_pos_;
        p0.shared_topk_indices =
            use_compact_topk_step0 ? mtp_compact_topk_indices_ : mtp_shared_topk_indices_;
        p0.aux_stream = dual ? aux_stream_.handle : nullptr;
        p0.aux_blas = dual ? aux_blas_.handle : nullptr;
        p0.moe_fork_event = dual ? moe_fork_evt_.handle : nullptr;
        p0.moe_join_event = dual ? moe_join_evt_.handle : nullptr;

        MtpDraftStepOutputs o0{};
        if (in.draft_steps == 0) {
            // Sync-only pass (e.g. non-last prefill chunk): update MTP KV cache & raw tail, skip LM head.
            mtp_draft_step(p0, o0, *mtp_weights_, arena_, primary_blas_.handle, primary_stream_);
            return;
        }

        if (is_decode_sync) {
            o0.sample_hidden = mtp_step_sample_hidden_;
            o0.next_multi_hidden = mtp_step_hidden_a_;
            o0.out_token_ids = d0_dst;
            mtp_draft_step(p0, o0, *mtp_weights_, arena_, primary_blas_.handle, primary_stream_);
        } else {
            if (step0_cu == nullptr) {
                throw std::invalid_argument(
                    "Q4Engine::mtp_sync_and_draft: cu_seqlens_q required when total_tokens != num_seqs");
            }
            q4::BF16* step0_multi = arena_.alloc<q4::BF16>(static_cast<size_t>(T) * kHcDim);
            q4::BF16* step0_sample = arena_.alloc<q4::BF16>(static_cast<size_t>(T) * kHidden);
            o0.sample_hidden = step0_sample;
            o0.next_multi_hidden = step0_multi;
            o0.out_token_ids = nullptr; // Skip [T, kVocab] LM head; run only on B last rows below.
            mtp_draft_step(p0, o0, *mtp_weights_, arena_, primary_blas_.handle, primary_stream_);

            constexpr int kThreads = 256;
            mtp_extract_step0_last_rows_v8_kernel<<<dim3(3u, static_cast<unsigned>(B)), kThreads,
                                                    0, primary_stream_>>>(
                step0_sample, step0_multi, mtp_shared_topk_indices_, step0_cu,
                mtp_step_sample_hidden_, mtp_step_hidden_a_, mtp_compact_topk_indices_, B);
            Q4_CHECK(cudaGetLastError());
            shared_topk_for_steps = mtp_compact_topk_indices_;

            if (mtp_draft_lm_head_int4_ != nullptr && mtp_draft_lm_head_scales_ != nullptr &&
                B >= 1 && B <= static_cast<int>(kMtpMaxBatchSize)) {
                const size_t lm_ws_bytes =
                    mtp_draft_lm_head_int4_workspace_bytes(B, q4_get_device_sm_count());
                void* lm_ws = arena_.alloc_bytes(lm_ws_bytes, kArenaAlignment);
                launch_mtp_draft_lm_head_int4_argmax(
                    mtp_step_sample_hidden_, mtp_draft_lm_head_int4_,
                    mtp_draft_lm_head_scales_, d0_dst,
                    lm_ws, lm_ws_bytes, B,
                    static_cast<int>(kVocab), static_cast<int>(kHidden),
                    primary_stream_, q4_get_device_sm_count());
            } else if (B >= 1 && B <= static_cast<int>(kMtpMaxDraftSteps + 1u)) {
                const size_t lm_ws_bytes =
                    static_cast<size_t>(B) * kEngineLmHeadArgmaxMaxBlocks *
                        (sizeof(float) + sizeof(int32_t)) +
                    512u;
                void* lm_ws = arena_.alloc_bytes(lm_ws_bytes, kArenaAlignment);
                if (B == 1) {
                    launch_lm_head_greedy_argmax(
                        mtp_step_sample_hidden_, weights_.lm_head(), d0_dst,
                        lm_ws, lm_ws_bytes, static_cast<int>(kVocab), static_cast<int>(kHidden),
                        primary_stream_, q4_get_device_sm_count());
                } else {
                    launch_lm_head_greedy_argmax_batched(
                        mtp_step_sample_hidden_, weights_.lm_head(), d0_dst,
                        lm_ws, lm_ws_bytes, B, static_cast<int>(kVocab), static_cast<int>(kHidden),
                        primary_stream_, q4_get_device_sm_count());
                }
            } else {
                constexpr size_t kGemvWsBytes = size_t{64} << 20;
                void* gemv_ws = arena_.alloc_bytes(kGemvWsBytes, kArenaAlignment);
                q4::BF16* logits = arena_.alloc<q4::BF16>(static_cast<size_t>(B) * kVocab);
                gemm_bf16(primary_blas_.handle, mtp_step_sample_hidden_, weights_.lm_head(), logits,
                          B, static_cast<int>(kVocab), static_cast<int>(kHidden),
                          gemv_ws, kGemvWsBytes, primary_stream_, q4_get_device_sm_count());
                constexpr int kBlocksPerRow = 128;
                float* pvals = arena_.alloc<float>(static_cast<size_t>(B) * kBlocksPerRow);
                int32_t* pids = arena_.alloc<int32_t>(static_cast<size_t>(B) * kBlocksPerRow);
                launch_greedy_argmax_bf16(
                    logits, d0_dst, pvals, pids,
                    B, static_cast<int>(kVocab), kBlocksPerRow, primary_stream_);
            }
        }
    }

    if (in.draft_steps == 1) {
        return;
    }

    constexpr int kThreads = 256;

    // Fast path: CUDA Graph capture & replay for B=1, draft_steps==configured_k tail (s=1..K-1).
    if (use_draft_tail_graph) {
        if (mtp_draft_tail_graph_exec_ == nullptr) {
            const int graph_max_vis = static_cast<int>(std::min<size_t>(
                kMaxLength / 4u,
                std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            try {
                Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
                mtp_prep_step1_fused_kernel<<<1, 32, 0, primary_stream_>>>(
                    mtp_qsa_raw_tail_k_, mtp_qsa_raw_tail_pos_, mtp_draft_tail_state_idx_,
                    mtp_raw_tail_k_bak_, mtp_raw_tail_pos_bak_,
                    mtp_draft_tail_init_pos_, nullptr, mtp_draft_tail_init_seq_len_,
                    mtp_step_token_ids_i32_, mtp_draft_tail_out_,
                    mtp_step_positions_, mtp_step_positions_i32_,
                    mtp_step_seq_lens_, mtp_step_visible_blocks_, mtp_step_token_ids_i64_,
                    1, 1, configured_k, false);
                Q4_CHECK(cudaGetLastError());

                q4::BF16* cur_h = mtp_step_hidden_a_;
                q4::BF16* nxt_h = mtp_step_hidden_b_;
                for (int s = 1; s < configured_k; ++s) {
                    MtpDraftStepParams ps{};
                    ps.spec_step_idx = s;
                    ps.share_topk_index = true;
                    ps.skip_topk = true;
                    ps.is_decode = true;
                    ps.greedy = true;
                    ps.is_2d_mrope = false;
                    ps.num_seqs = 1;
                    ps.total_tokens = 1;
                    ps.max_pages = graph_max_pages;
                    ps.num_kv_pages = static_cast<int>(cfg_.max_kv_pages);
                    ps.max_visible_blocks = graph_max_vis;
                    ps.num_sms = q4_get_device_sm_count();
                    ps.eps = kEngineNormEps;
                    ps.sm_scale = kEngineQsaScale;
                    ps.input_ids = mtp_step_token_ids_i64_;
                    ps.shared_embed_tokens = weights_.embed_tokens();
                    ps.multi_hidden_in = cur_h;
                    ps.shared_lm_head = weights_.lm_head();
                    ps.draft_lm_head_int4 = mtp_draft_lm_head_int4_;
                    ps.draft_lm_head_scales = mtp_draft_lm_head_scales_;
                    ps.positions = mtp_step_positions_;
                    ps.positions_i32 = mtp_step_positions_i32_;
                    ps.seq_ids = mtp_step_seq_ids_;
                    ps.state_indices = mtp_draft_tail_state_idx_;
                    ps.cu_seqlens_q = mtp_draft_tail_cu_;
                    ps.seq_lens = mtp_step_seq_lens_;
                    ps.visible_blocks = mtp_step_visible_blocks_;
                    ps.block_table = mtp_draft_tail_block_table_;
                    ps.rope_table = rope_table_;
                    ps.kv_main_cache = mtp_kv_main_cache_;
                    ps.kv_index_cache = mtp_kv_index_cache_;
                    ps.qsa_raw_tail_k = mtp_qsa_raw_tail_k_;
                    ps.qsa_raw_tail_pos = mtp_qsa_raw_tail_pos_;
                    ps.shared_topk_indices = mtp_compact_topk_indices_;
                    ps.aux_stream = dual ? aux_stream_.handle : nullptr;
                    ps.aux_blas = dual ? aux_blas_.handle : nullptr;
                    ps.moe_fork_event = dual ? moe_fork_evt_.handle : nullptr;
                    ps.moe_join_event = dual ? moe_join_evt_.handle : nullptr;

                    MtpDraftStepOutputs os{};
                    os.sample_hidden = mtp_step_sample_hidden_;
                    os.next_multi_hidden = nxt_h;
                    os.out_token_ids = mtp_step_token_ids_i32_;
                    mtp_draft_step(ps, os, *mtp_weights_, arena_, primary_blas_.handle, primary_stream_);

                    if (s + 1 < configured_k) {
                        mtp_scatter_and_advance_meta_kernel<<<1, 32, 0, primary_stream_>>>(
                            mtp_step_token_ids_i32_, mtp_draft_tail_out_,
                            mtp_step_positions_, mtp_step_positions_i32_,
                            mtp_step_seq_lens_, mtp_step_visible_blocks_,
                            mtp_step_token_ids_i64_, 1, configured_k, s, false);
                        Q4_CHECK_CUDA_LAUNCH();
                    } else {
                        mtp_finish_tail_fused_kernel<<<1, 32, 0, primary_stream_>>>(
                            mtp_step_token_ids_i32_, mtp_draft_tail_out_,
                            mtp_raw_tail_k_bak_, mtp_raw_tail_pos_bak_, mtp_draft_tail_state_idx_,
                            mtp_qsa_raw_tail_k_, mtp_qsa_raw_tail_pos_,
                            1, configured_k, s, false);
                        Q4_CHECK_CUDA_LAUNCH();
                    }
                    Q4_CHECK(cudaGetLastError());
                    std::swap(cur_h, nxt_h);
                }

                Q4_CHECK(cudaStreamEndCapture(primary_stream_, &mtp_draft_tail_graph_));
                const cudaError_t inst = cudaGraphInstantiate(&mtp_draft_tail_graph_exec_,
                                                              mtp_draft_tail_graph_,
                                                              nullptr, nullptr, 0);
                cudaGraphDestroy(mtp_draft_tail_graph_);
                mtp_draft_tail_graph_ = nullptr;
                Q4_CHECK(inst);
            } catch (...) {
                cudaGraph_t discarded = nullptr;
                cudaStreamEndCapture(primary_stream_, &discarded);
                if (discarded != nullptr) cudaGraphDestroy(discarded);
                if (mtp_draft_tail_graph_ != nullptr) {
                    cudaGraphDestroy(mtp_draft_tail_graph_);
                    mtp_draft_tail_graph_ = nullptr;
                }
                if (mtp_draft_tail_graph_exec_ != nullptr) {
                    cudaGraphExecDestroy(mtp_draft_tail_graph_exec_);
                    mtp_draft_tail_graph_exec_ = nullptr;
                }
                mtp_draft_tail_graph_capture_failed_ = true;
            }
        }

        if (mtp_draft_tail_graph_exec_ != nullptr) {
            mtp_stage_tail_graph_inputs_kernel<<<1, kThreads, 0, primary_stream_>>>(
                in.state_indices, in.positions, is_decode_sync ? nullptr : step0_cu,
                in.seq_lens, in.block_table,
                mtp_draft_tail_state_idx_, mtp_draft_tail_init_pos_,
                mtp_draft_tail_init_seq_len_, mtp_draft_tail_block_table_,
                in.max_pages);
            Q4_CHECK(cudaGetLastError());
            Q4_CHECK(cudaGraphLaunch(mtp_draft_tail_graph_exec_, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(out.draft_tokens, mtp_draft_tail_out_,
                                     static_cast<size_t>(configured_k) * sizeof(int32_t),
                                     cudaMemcpyDeviceToDevice, primary_stream_));
            return;
        }
    }

    // Fast path: CUDA Graph capture & replay for batched B in [2, 16], draft_steps==configured_k tail (s=1..K-1).
    if (use_batched_draft_tail_graph) {
        const size_t bi = static_cast<size_t>(draft_tail_bi);
        const int B_pad = static_cast<int>(draft_tail_b_pad);
        auto& tb = mtp_draft_tail_batch_buf_[bi];
        if (mtp_draft_tail_batch_graph_exec_[bi] == nullptr) {
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            try {
                Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
                in_graph_capture_ = true;
                mtp_prep_step1_fused_kernel<<<B_pad, 32, 0, primary_stream_>>>(
                    mtp_qsa_raw_tail_k_, mtp_qsa_raw_tail_pos_, tb.state_indices,
                    mtp_raw_tail_k_bak_, mtp_raw_tail_pos_bak_,
                    tb.init_pos, nullptr, tb.init_seq_len,
                    mtp_step_token_ids_i32_, tb.draft_out,
                    mtp_step_positions_, mtp_step_positions_i32_,
                    mtp_step_seq_lens_, mtp_step_visible_blocks_, mtp_step_token_ids_i64_,
                    B_pad, B_pad, configured_k, false);
                Q4_CHECK(cudaGetLastError());

                q4::BF16* cur_h = mtp_step_hidden_a_;
                q4::BF16* nxt_h = mtp_step_hidden_b_;
                for (int s = 1; s < configured_k; ++s) {
                    MtpDraftStepParams ps{};
                    ps.spec_step_idx = s;
                    ps.share_topk_index = true;
                    ps.skip_topk = true;
                    ps.is_decode = true;
                    ps.greedy = true;
                    ps.is_2d_mrope = false;
                    ps.num_seqs = B_pad;
                    ps.total_tokens = B_pad;
                    ps.max_pages = graph_max_pages;
                    ps.num_kv_pages = static_cast<int>(cfg_.max_kv_pages);
                    ps.max_visible_blocks = graph_max_vis;
                    ps.num_sms = q4_get_device_sm_count();
                    ps.eps = kEngineNormEps;
                    ps.sm_scale = kEngineQsaScale;
                    ps.input_ids = mtp_step_token_ids_i64_;
                    ps.shared_embed_tokens = weights_.embed_tokens();
                    ps.multi_hidden_in = cur_h;
                    ps.shared_lm_head = weights_.lm_head();
                    ps.draft_lm_head_int4 = mtp_draft_lm_head_int4_;
                    ps.draft_lm_head_scales = mtp_draft_lm_head_scales_;
                    ps.positions = mtp_step_positions_;
                    ps.positions_i32 = mtp_step_positions_i32_;
                    ps.seq_ids = mtp_step_seq_ids_;
                    ps.state_indices = tb.state_indices;
                    ps.cu_seqlens_q = tb.cu_seqlens_q;
                    ps.seq_lens = mtp_step_seq_lens_;
                    ps.visible_blocks = mtp_step_visible_blocks_;
                    ps.block_table = tb.block_table;
                    ps.rope_table = rope_table_;
                    ps.kv_main_cache = mtp_kv_main_cache_;
                    ps.kv_index_cache = mtp_kv_index_cache_;
                    ps.qsa_raw_tail_k = mtp_qsa_raw_tail_k_;
                    ps.qsa_raw_tail_pos = mtp_qsa_raw_tail_pos_;
                    ps.shared_topk_indices = mtp_compact_topk_indices_;
                    ps.aux_stream = dual ? aux_stream_.handle : nullptr;
                    ps.aux_blas = dual ? aux_blas_.handle : nullptr;
                    ps.moe_fork_event = dual ? moe_fork_evt_.handle : nullptr;
                    ps.moe_join_event = dual ? moe_join_evt_.handle : nullptr;

                    MtpDraftStepOutputs os{};
                    os.sample_hidden = mtp_step_sample_hidden_;
                    os.next_multi_hidden = nxt_h;
                    os.out_token_ids = mtp_step_token_ids_i32_;
                    mtp_draft_step(ps, os, *mtp_weights_, arena_, primary_blas_.handle, primary_stream_);

                    if (s + 1 < configured_k) {
                        mtp_scatter_and_advance_meta_kernel<<<(B_pad + 31) / 32, 32, 0, primary_stream_>>>(
                            mtp_step_token_ids_i32_, tb.draft_out,
                            mtp_step_positions_, mtp_step_positions_i32_,
                            mtp_step_seq_lens_, mtp_step_visible_blocks_,
                            mtp_step_token_ids_i64_, B_pad, configured_k, s, false);
                        Q4_CHECK_CUDA_LAUNCH();
                    } else {
                        mtp_finish_tail_fused_kernel<<<B_pad, 32, 0, primary_stream_>>>(
                            mtp_step_token_ids_i32_, tb.draft_out,
                            mtp_raw_tail_k_bak_, mtp_raw_tail_pos_bak_, tb.state_indices,
                            mtp_qsa_raw_tail_k_, mtp_qsa_raw_tail_pos_,
                            B_pad, configured_k, s, false);
                        Q4_CHECK_CUDA_LAUNCH();
                    }
                    Q4_CHECK(cudaGetLastError());
                    std::swap(cur_h, nxt_h);
                }

                in_graph_capture_ = false;
                Q4_CHECK(cudaStreamEndCapture(primary_stream_, &mtp_draft_tail_batch_graph_[bi]));
                const cudaError_t inst = cudaGraphInstantiate(&mtp_draft_tail_batch_graph_exec_[bi],
                                                              mtp_draft_tail_batch_graph_[bi],
                                                              nullptr, nullptr, 0);
                cudaGraphDestroy(mtp_draft_tail_batch_graph_[bi]);
                mtp_draft_tail_batch_graph_[bi] = nullptr;
                Q4_CHECK(inst);
            } catch (...) {
                in_graph_capture_ = false;
                cudaGraph_t discarded = nullptr;
                cudaStreamEndCapture(primary_stream_, &discarded);
                if (discarded != nullptr) cudaGraphDestroy(discarded);
                if (mtp_draft_tail_batch_graph_[bi] != nullptr) {
                    cudaGraphDestroy(mtp_draft_tail_batch_graph_[bi]);
                    mtp_draft_tail_batch_graph_[bi] = nullptr;
                }
                if (mtp_draft_tail_batch_graph_exec_[bi] != nullptr) {
                    cudaGraphExecDestroy(mtp_draft_tail_batch_graph_exec_[bi]);
                    mtp_draft_tail_batch_graph_exec_[bi] = nullptr;
                }
                mtp_draft_tail_batch_graph_capture_failed_[bi] = true;
            }
        }

        if (mtp_draft_tail_batch_graph_exec_[bi] != nullptr) {
            mtp_stage_batch_tail_graph_inputs_kernel<<<B_pad, kThreads, 0, primary_stream_>>>(
                in.state_indices, in.positions, is_decode_sync ? nullptr : step0_cu,
                in.seq_lens, in.block_table,
                mtp_step_token_ids_i32_, tb.state_indices, tb.init_pos,
                tb.init_seq_len, tb.block_table,
                B, B_pad, in.max_pages, graph_max_pages,
                static_cast<int32_t>(in.pad_state_slot),
                static_cast<int32_t>(in.pad_page_id));
            Q4_CHECK(cudaGetLastError());
            Q4_CHECK(cudaGraphLaunch(mtp_draft_tail_batch_graph_exec_[bi], primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(out.draft_tokens, tb.draft_out,
                                     static_cast<size_t>(B) * static_cast<size_t>(configured_k) * sizeof(int32_t),
                                     cudaMemcpyDeviceToDevice, primary_stream_));
            return;
        }
    }

    auto tail_scope = arena_.scope();
    // Fused: scatter col 0 + backup MTP raw tail ring + initialize step-1 metadata.
    mtp_prep_step1_fused_kernel<<<B, 32, 0, primary_stream_>>>(
        mtp_qsa_raw_tail_k_, mtp_qsa_raw_tail_pos_, in.state_indices,
        mtp_raw_tail_k_bak_, mtp_raw_tail_pos_bak_,
        in.positions, is_decode_sync ? nullptr : step0_cu, in.seq_lens,
        mtp_step_token_ids_i32_, out.draft_tokens,
        mtp_step_positions_, mtp_step_positions_i32_,
        mtp_step_seq_lens_, mtp_step_visible_blocks_, mtp_step_token_ids_i64_,
        B, T, in.draft_steps, in.is_2d_mrope);
    Q4_CHECK(cudaGetLastError());

    q4::BF16* cur_hid = mtp_step_hidden_a_;
    q4::BF16* nxt_hid = mtp_step_hidden_b_;

    for (int s = 1; s < in.draft_steps; ++s) {
        MtpDraftStepParams ps{};
        ps.spec_step_idx = s;
        ps.share_topk_index = true;
        ps.skip_topk = true;
        ps.is_decode = true;
        ps.greedy = true;
        ps.is_2d_mrope = in.is_2d_mrope;
        ps.num_seqs = B;
        ps.total_tokens = B;
        ps.max_pages = in.max_pages;
        ps.num_kv_pages = static_cast<int>(cfg_.max_kv_pages);
        ps.max_visible_blocks = in.max_visible_blocks;
        ps.num_sms = q4_get_device_sm_count();
        ps.eps = kEngineNormEps;
        ps.sm_scale = kEngineQsaScale;
        ps.input_ids = mtp_step_token_ids_i64_;
        ps.shared_embed_tokens = weights_.embed_tokens();
        ps.multi_hidden_in = cur_hid;
        ps.shared_lm_head = weights_.lm_head();
        ps.draft_lm_head_int4 = mtp_draft_lm_head_int4_;
        ps.draft_lm_head_scales = mtp_draft_lm_head_scales_;
        ps.positions = mtp_step_positions_;
        ps.positions_i32 = mtp_step_positions_i32_;
        ps.seq_ids = mtp_step_seq_ids_;
        ps.state_indices = in.state_indices;
        ps.cu_seqlens_q = mtp_step_cu_seqlens_q_;
        ps.seq_lens = mtp_step_seq_lens_;
        ps.visible_blocks = mtp_step_visible_blocks_;
        ps.block_table = in.block_table;
        ps.rope_table = rope_table_;
        ps.kv_main_cache = mtp_kv_main_cache_;
        ps.kv_index_cache = mtp_kv_index_cache_;
        ps.qsa_raw_tail_k = mtp_qsa_raw_tail_k_;
        ps.qsa_raw_tail_pos = mtp_qsa_raw_tail_pos_;
        ps.shared_topk_indices = shared_topk_for_steps;
        ps.aux_stream = dual ? aux_stream_.handle : nullptr;
        ps.aux_blas = dual ? aux_blas_.handle : nullptr;
        ps.moe_fork_event = dual ? moe_fork_evt_.handle : nullptr;
        ps.moe_join_event = dual ? moe_join_evt_.handle : nullptr;

        MtpDraftStepOutputs os{};
        os.sample_hidden = mtp_step_sample_hidden_;
        os.next_multi_hidden = nxt_hid;
        os.out_token_ids = mtp_step_token_ids_i32_;
        mtp_draft_step(ps, os, *mtp_weights_, arena_, primary_blas_.handle, primary_stream_);

        if (s + 1 < in.draft_steps) {
            mtp_scatter_and_advance_meta_kernel<<<(B + 31) / 32, 32, 0, primary_stream_>>>(
                mtp_step_token_ids_i32_, out.draft_tokens,
                mtp_step_positions_, mtp_step_positions_i32_,
                mtp_step_seq_lens_, mtp_step_visible_blocks_, mtp_step_token_ids_i64_,
                B, in.draft_steps, s, in.is_2d_mrope);
            Q4_CHECK_CUDA_LAUNCH();
        } else {
            // Fused final draft col scatter + restore MTP's raw tail ring to post-step-0 state.
            mtp_finish_tail_fused_kernel<<<B, 32, 0, primary_stream_>>>(
                mtp_step_token_ids_i32_, out.draft_tokens,
                mtp_raw_tail_k_bak_, mtp_raw_tail_pos_bak_, in.state_indices,
                mtp_qsa_raw_tail_k_, mtp_qsa_raw_tail_pos_,
                B, in.draft_steps, s, in.is_2d_mrope);
            Q4_CHECK_CUDA_LAUNCH();
        }
        Q4_CHECK(cudaGetLastError());

        std::swap(cur_hid, nxt_hid);
    }
}

q4::BF16* Q4Engine::mtp_gather_multi_hidden(const int32_t* src_row_indices_dev, int num_rows) {
    if (!mtp_enabled()) {
        throw std::runtime_error("Q4Engine::mtp_gather_multi_hidden called with mtp_depth == 0");
    }
    if (num_rows < 0 || static_cast<size_t>(num_rows) > mtp_sync_multi_hidden_cap_rows_) {
        throw std::invalid_argument("Q4Engine::mtp_gather_multi_hidden: num_rows out of bounds");
    }
    if (num_rows == 0) {
        return mtp_sync_multi_hidden_;
    }
    if (src_row_indices_dev == nullptr) {
        throw std::invalid_argument("Q4Engine::mtp_gather_multi_hidden: null src_row_indices_dev");
    }
    mtp_gather_multi_hidden_rows_kernel<<<num_rows, 256, 0, primary_stream_>>>(
        mtp_last_multi_hidden_buf_, src_row_indices_dev,
        mtp_sync_multi_hidden_, num_rows, static_cast<int>(kHcDim));
    Q4_CHECK(cudaGetLastError());
    return mtp_sync_multi_hidden_;
}

void Q4Engine::reset_mtp_verify_graph_buf_for_capture(MtpVerifyGraphBuffers& vb,
                                                      size_t bucket_size,
                                                      size_t draft_len_override) {
    const size_t kConfiguredK = mtp_clamped_depth(cfg_.mtp_depth);
    const size_t kVerifyK = (draft_len_override > 0u) ? draft_len_override : kConfiguredK;
    const size_t kVerifyM = kVerifyK + 1u;
    constexpr size_t kMaxPages = SessionGeometry::kMaxPagesPerSequence;
    const size_t bm = bucket_size * kVerifyM;
    const int32_t snap_dummy_slot =
        (bucket_size == 1u)
            ? static_cast<int32_t>(mtp_b1_dummy_slot())
            : static_cast<int32_t>(
                  mtp_verify_dummy_slot(cfg_.max_resident_states, cfg_.max_batch_size, kConfiguredK));

    std::vector<int64_t> b_pos64(bm);
    std::vector<int32_t> b_pos32(bm);
    std::vector<int32_t> b_seq_ids(bm);
    std::vector<int32_t> b_vis(bm);
    std::vector<int32_t> b_states(bucket_size, snap_dummy_slot);
    std::vector<int32_t> b_cu(bucket_size + 1u);
    std::vector<int32_t> b_sl(bucket_size, static_cast<int32_t>(kVerifyM));
    if (bucket_size == 1u) {
        b_cu[0] = 0;
        b_cu[1] = static_cast<int32_t>(kVerifyM);
        for (size_t t = 0; t < kVerifyM; ++t) {
            b_pos64[t] = static_cast<int64_t>(t);
            b_pos32[t] = static_cast<int32_t>(t);
            b_seq_ids[t] = 0;
            b_vis[t] = 0;
        }
    } else {
        for (size_t b = 0; b < bucket_size; ++b) {
            b_cu[b] = static_cast<int32_t>(b);
            for (size_t t = 0; t < kVerifyM; ++t) {
                const size_t idx = t * bucket_size + b;
                b_pos64[idx] = static_cast<int64_t>(t);
                b_pos32[idx] = static_cast<int32_t>(t);
                b_seq_ids[idx] = static_cast<int32_t>(b);
                b_vis[idx] = static_cast<int32_t>((t + 1u) / 4u);
            }
        }
        b_cu[bucket_size] = static_cast<int32_t>(bucket_size);
    }

    Q4_CHECK(cudaMemsetAsync(vb.token_ids, 0, bm * sizeof(int64_t), primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(vb.positions, b_pos64.data(), bm * sizeof(int64_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(vb.positions_i32, b_pos32.data(), bm * sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(vb.seq_ids, b_seq_ids.data(), bm * sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(vb.state_indices, b_states.data(), bucket_size * sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(vb.cu_seqlens_q, b_cu.data(), (bucket_size + 1u) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(vb.seq_lens, b_sl.data(), bucket_size * sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemcpyAsync(vb.visible_blocks, b_vis.data(), bm * sizeof(int32_t),
                             cudaMemcpyHostToDevice, primary_stream_));
    Q4_CHECK(cudaMemsetAsync(vb.block_table, 0, bucket_size * kMaxPages * sizeof(int32_t),
                             primary_stream_));
    Q4_CHECK(cudaMemsetAsync(vb.has_initial_states, 0, bucket_size * sizeof(uint8_t),
                             primary_stream_));
    Q4_CHECK(cudaMemsetAsync(vb.draft_tokens, 0, bucket_size * kVerifyK * sizeof(int32_t),
                             primary_stream_));
}

void Q4Engine::launch_mtp_verify_rollback_impl(const int32_t* state_indices_dev,
                                               const int32_t* active_batch_size_dev,
                                               int max_batch_size,
                                               int draft_len,
                                               int snap_base,
                                               int snap_stride) {
#ifdef Q4_ENGINE_USE_MAPPED_GDN_VERIFY
    if (gdn_ssm_slot_map_dev_ != nullptr) {
        launch_mtp_verify_swap_gdn_ssm_slots(
            gdn_ssm_slot_map_dev_, mtp_verify_result_dev_, state_indices_dev,
            active_batch_size_dev, max_batch_size, draft_len, snap_base, snap_stride,
            static_cast<int32_t>(gdn_ssm_slot_map_size_), primary_stream_);
    }
    constexpr bool kSkipGdnSsm = true;
#else
    constexpr bool kSkipGdnSsm = false;
#endif
    launch_fused_mtp_verify_rollback(
        state_copy_pool_table(/*include_mtp_raw_tail=*/false),
        StateCopyLayout{},
        mtp_verify_result_dev_,
        state_indices_dev,
        active_batch_size_dev,
        max_batch_size,
        draft_len,
        snap_base,
        snap_stride,
        primary_stream_,
        kSkipGdnSsm);
}

Q4Engine::MtpVerifyStepResult Q4Engine::forward_decode_mtp_verify(const MtpVerifyStepInputs& in) {
    if (!mtp_enabled()) {
        throw std::runtime_error("Q4Engine::forward_decode_mtp_verify called with mtp_depth == 0");
    }
    const int K = in.draft_len;
    const int max_b1_k = static_cast<int>(mtp_b1_max_verify_depth());
    if (K < 1 || K > max_b1_k) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify: draft_len must be in [1, kMtpMaxDraftSteps]");
    }
    if (in.forward.num_seqs != 1 || in.forward.total_tokens != K + 1) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify: expects single sequence (B=1) with M=draft_len+1 tokens");
    }
    if (in.draft_tokens == nullptr) {
        throw std::invalid_argument("Q4Engine::forward_decode_mtp_verify: null draft_tokens");
    }
    const bool is_stochastic = !in.forward.sampling.greedy;
    if (is_stochastic) {
        if (in.host_temperatures == nullptr || in.host_top_ks == nullptr ||
            in.host_top_ps == nullptr || in.host_u_accept == nullptr ||
            in.host_u_sample == nullptr) {
            throw std::invalid_argument(
                "Q4Engine::forward_decode_mtp_verify: stochastic MTP verify requires per-lane sampling params and uniforms");
        }
    }

    const int M = K + 1;
    const size_t k_idx = static_cast<size_t>(K - 1);
    const int snap_base = static_cast<int>(cfg_.max_resident_states);
    const int graph_max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    const int graph_max_vis = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));

    const bool can_use_verify_graph =
        cfg_.enable_cuda_graphs &&
        !is_stochastic &&
        !in.forward.is_2d_mrope &&
        !mtp_verify_b1_graph_capture_failed_[k_idx] &&
        in.forward.max_pages > 0 &&
        in.forward.max_pages <= graph_max_pages &&
        in.forward.max_visible_blocks <= graph_max_vis &&
        mtp_verify_graph_buf_.token_ids != nullptr;

    if (can_use_verify_graph) {
        if (mtp_verify_b1_graph_exec_[k_idx] == nullptr) {
            ensure_mtp_verify_b1_graph_captured(K, /*is_stochastic=*/false, /*top_k=*/0);
            if (mtp_verify_b1_graph_exec_[k_idx] != nullptr) {
                precapture_all_mtp_draft_full_graphs();
            }
        }

        if (mtp_verify_b1_graph_exec_[k_idx] != nullptr) {
            if (in.host_verify_tokens != nullptr) {
                q4::PleTable::History dummy_next{};
                stage_ple_async(
                    std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
                    in.forward.ple_prior, dummy_next);
            }
            const EngineForwardInputs& src = in.forward;
            mtp_stage_verify_graph_inputs_kernel<<<1, 256, 0, primary_stream_>>>(
                src.token_ids, src.positions, src.positions_i32, src.seq_ids,
                src.state_indices, src.cu_seqlens_q, src.seq_lens, src.visible_blocks,
                src.block_table, src.has_initial_states, in.draft_tokens,
                mtp_verify_graph_buf_.token_ids, mtp_verify_graph_buf_.positions,
                mtp_verify_graph_buf_.positions_i32, mtp_verify_graph_buf_.seq_ids,
                mtp_verify_graph_buf_.state_indices, mtp_verify_graph_buf_.cu_seqlens_q,
                mtp_verify_graph_buf_.seq_lens, mtp_verify_graph_buf_.visible_blocks,
                mtp_verify_graph_buf_.block_table, mtp_verify_graph_buf_.has_initial_states,
                mtp_verify_graph_buf_.draft_tokens,
                1, M, K, src.max_pages, graph_max_pages);
            Q4_CHECK(cudaGetLastError());

            Q4_CHECK(cudaGraphLaunch(mtp_verify_b1_graph_exec_[k_idx], primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            const MtpVerifyDeviceOutput dev_out = mtp_verify_result_host_[0];

            if (dev_out.accepted < 0 || dev_out.accepted > K) {
                throw std::runtime_error(
                    "Q4Engine::forward_decode_mtp_verify: invalid accepted count");
            }
            if (src.ple_next_prior != nullptr && in.host_verify_tokens != nullptr) {
                const int a = dev_out.accepted;
                if (a == 0) {
                    *src.ple_next_prior = {src.ple_prior[1], in.host_verify_tokens[0]};
                } else {
                    *src.ple_next_prior = {in.host_verify_tokens[a - 1], in.host_verify_tokens[a]};
                }
            }
            MtpVerifyStepResult res{};
            res.drafted = dev_out.drafted;
            res.accepted = dev_out.accepted;
            res.rejected = dev_out.rejected;
            res.emitted_token = dev_out.emitted_token;
            for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
                res.committed_tokens[i] = dev_out.committed_tokens[i];
            }
            res.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
            return res;
        }
    }

    // Stochastic B=1 MTP verify CUDA Graph:
    // - When temperature <= 0 or 1 <= top_k <= 64 (and M <= 32): fused launch_lm_head_topk_bf16_batched
    //   into tiny [M, 64] top-K buffer (ZERO [M, 248320] logits DRAM write/read!) + lossless
    //   launch_mtp_verify_stochastic_from_topk_f32.
    // - Otherwise: full [M, kVocab] BF16 logits into arena_ + launch_mtp_verify_stochastic_bf16.
    const bool b1_use_fused_topk =
        is_stochastic && M <= 32 &&
        (in.host_temperatures[0] <= 0.0f ||
         (in.host_top_ks[0] >= 1 && in.host_top_ks[0] <= 64));

    const bool can_use_verify_topk_graph =
        cfg_.enable_cuda_graphs &&
        b1_use_fused_topk &&
        !in.forward.is_2d_mrope &&
        !mtp_verify_b1_topk_graph_capture_failed_[k_idx] &&
        in.forward.max_pages > 0 &&
        in.forward.max_pages <= graph_max_pages &&
        in.forward.max_visible_blocks <= graph_max_vis &&
        mtp_verify_graph_buf_.token_ids != nullptr;

    if (can_use_verify_topk_graph) {
        const int req_k = (in.host_temperatures[0] <= 0.0f) ? 1 : in.host_top_ks[0];
        if (mtp_verify_b1_topk_graph_exec_[k_idx] == nullptr ||
            req_k > mtp_verify_b1_topk_graph_k_[k_idx]) {
            ensure_mtp_verify_b1_graph_captured(K, /*is_stochastic=*/true, req_k);
            if (mtp_verify_b1_topk_graph_exec_[k_idx] != nullptr) {
                precapture_all_mtp_draft_full_graphs();
            }
        }

        if (mtp_verify_b1_topk_graph_exec_[k_idx] != nullptr &&
            mtp_verify_b1_topk_graph_vals_[k_idx] != nullptr &&
            mtp_verify_b1_topk_graph_ids_[k_idx] != nullptr &&
            mtp_verify_b1_topk_graph_k_[k_idx] >= req_k) {
            if (in.host_verify_tokens != nullptr) {
                q4::PleTable::History dummy_next{};
                stage_ple_async(
                    std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
                    in.forward.ple_prior, dummy_next);
            }
            const EngineForwardInputs& src = in.forward;
            mtp_stage_verify_graph_inputs_kernel<<<1, 256, 0, primary_stream_>>>(
                src.token_ids, src.positions, src.positions_i32, src.seq_ids,
                src.state_indices, src.cu_seqlens_q, src.seq_lens, src.visible_blocks,
                src.block_table, src.has_initial_states, in.draft_tokens,
                mtp_verify_graph_buf_.token_ids, mtp_verify_graph_buf_.positions,
                mtp_verify_graph_buf_.positions_i32, mtp_verify_graph_buf_.seq_ids,
                mtp_verify_graph_buf_.state_indices, mtp_verify_graph_buf_.cu_seqlens_q,
                mtp_verify_graph_buf_.seq_lens, mtp_verify_graph_buf_.visible_blocks,
                mtp_verify_graph_buf_.block_table, mtp_verify_graph_buf_.has_initial_states,
                mtp_verify_graph_buf_.draft_tokens,
                1, M, K, src.max_pages, graph_max_pages);
            Q4_CHECK(cudaGetLastError());

            const int cap_k = mtp_verify_b1_topk_graph_k_[k_idx];
            auto replay_scope = arena_.scope();
            float* topk_vals =
                arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
            int32_t* topk_ids =
                arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
            if (topk_vals != mtp_verify_b1_topk_graph_vals_[k_idx] ||
                topk_ids != mtp_verify_b1_topk_graph_ids_[k_idx]) {
                throw std::logic_error(
                    "Q4Engine::forward_decode_mtp_verify: arena topk address drift");
            }

            bool needs_radix = false;
            stage_stochastic_sampling_params(1, K, in.host_temperatures, in.host_top_ks,
                                             in.host_top_ps, in.host_u_accept, in.host_u_sample,
                                             needs_radix);
            Q4_CHECK(cudaGraphLaunch(mtp_verify_b1_topk_graph_exec_[k_idx], primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            const MtpVerifyDeviceOutput dev_out = mtp_verify_result_host_[0];

            if (dev_out.accepted < 0 || dev_out.accepted > K) {
                throw std::runtime_error(
                    "Q4Engine::forward_decode_mtp_verify: invalid accepted count");
            }
            if (src.ple_next_prior != nullptr && in.host_verify_tokens != nullptr) {
                const int a = dev_out.accepted;
                if (a == 0) {
                    *src.ple_next_prior = {src.ple_prior[1], in.host_verify_tokens[0]};
                } else {
                    *src.ple_next_prior = {in.host_verify_tokens[a - 1], in.host_verify_tokens[a]};
                }
            }
            MtpVerifyStepResult res{};
            res.drafted = dev_out.drafted;
            res.accepted = dev_out.accepted;
            res.rejected = dev_out.rejected;
            res.emitted_token = dev_out.emitted_token;
            for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
                res.committed_tokens[i] = dev_out.committed_tokens[i];
            }
            res.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
            return res;
        }
    }

    const bool can_use_verify_logits_graph =
        cfg_.enable_cuda_graphs &&
        is_stochastic &&
        !in.forward.is_2d_mrope &&
        !mtp_verify_b1_logits_graph_capture_failed_[k_idx] &&
        in.forward.max_pages > 0 &&
        in.forward.max_pages <= graph_max_pages &&
        in.forward.max_visible_blocks <= graph_max_vis &&
        mtp_verify_graph_buf_.token_ids != nullptr;

    if (can_use_verify_logits_graph) {
        if (mtp_verify_b1_logits_graph_exec_[k_idx] == nullptr) {
            ensure_mtp_verify_b1_graph_captured(K, /*is_stochastic=*/true, /*top_k=*/0);
            if (mtp_verify_b1_logits_graph_exec_[k_idx] != nullptr) {
                precapture_all_mtp_draft_full_graphs();
            }
        }

        if (mtp_verify_b1_logits_graph_exec_[k_idx] != nullptr &&
            mtp_verify_b1_logits_graph_out_[k_idx] != nullptr) {
            if (in.host_verify_tokens != nullptr) {
                q4::PleTable::History dummy_next{};
                stage_ple_async(
                    std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
                    in.forward.ple_prior, dummy_next);
            }
            const EngineForwardInputs& src = in.forward;
            mtp_stage_verify_graph_inputs_kernel<<<1, 256, 0, primary_stream_>>>(
                src.token_ids, src.positions, src.positions_i32, src.seq_ids,
                src.state_indices, src.cu_seqlens_q, src.seq_lens, src.visible_blocks,
                src.block_table, src.has_initial_states, in.draft_tokens,
                mtp_verify_graph_buf_.token_ids, mtp_verify_graph_buf_.positions,
                mtp_verify_graph_buf_.positions_i32, mtp_verify_graph_buf_.seq_ids,
                mtp_verify_graph_buf_.state_indices, mtp_verify_graph_buf_.cu_seqlens_q,
                mtp_verify_graph_buf_.seq_lens, mtp_verify_graph_buf_.visible_blocks,
                mtp_verify_graph_buf_.block_table, mtp_verify_graph_buf_.has_initial_states,
                mtp_verify_graph_buf_.draft_tokens,
                1, M, K, src.max_pages, graph_max_pages);
            Q4_CHECK(cudaGetLastError());

            auto replay_scope = arena_.scope();
            q4::BF16* logits = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kVocab);
            if (logits != mtp_verify_b1_logits_graph_out_[k_idx]) {
                throw std::logic_error(
                    "Q4Engine::forward_decode_mtp_verify: arena logits address drift");
            }

            Q4_CHECK(cudaGraphLaunch(mtp_verify_b1_logits_graph_exec_[k_idx], primary_stream_));

            bool needs_radix = false;
            stage_stochastic_sampling_params(1, K, in.host_temperatures, in.host_top_ks,
                                             in.host_top_ps, in.host_u_accept, in.host_u_sample,
                                             needs_radix);
            const size_t samp_ws_bytes =
                estimate_batched_sampler_workspace_bytes(static_cast<size_t>(M), kVocab, needs_radix);
            void* samp_ws = arena_.alloc_bytes(samp_ws_bytes, kArenaAlignment);

            launch_mtp_verify_stochastic_bf16(
                logits, mtp_verify_graph_buf_.draft_tokens,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_,
                mtp_verify_result_dev_, 1, K, static_cast<int>(kVocab),
                samp_ws, samp_ws_bytes, primary_stream_, 1, needs_radix);
            launch_mtp_verify_rollback_impl(
                mtp_verify_graph_buf_.state_indices,
                /*active_batch_size_dev=*/nullptr,
                /*max_batch_size=*/1,
                K,
                snap_base,
                static_cast<int>(mtp_snapshot_stride()));

            Q4_CHECK(cudaMemcpyAsync(mtp_verify_result_host_, mtp_verify_result_dev_,
                                     sizeof(MtpVerifyDeviceOutput),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            const MtpVerifyDeviceOutput dev_out = mtp_verify_result_host_[0];

            if (dev_out.accepted < 0 || dev_out.accepted > K) {
                throw std::runtime_error(
                    "Q4Engine::forward_decode_mtp_verify: invalid accepted count");
            }
            if (src.ple_next_prior != nullptr && in.host_verify_tokens != nullptr) {
                const int a = dev_out.accepted;
                if (a == 0) {
                    *src.ple_next_prior = {src.ple_prior[1], in.host_verify_tokens[0]};
                } else {
                    *src.ple_next_prior = {in.host_verify_tokens[a - 1], in.host_verify_tokens[a]};
                }
            }
            MtpVerifyStepResult res{};
            res.drafted = dev_out.drafted;
            res.accepted = dev_out.accepted;
            res.rejected = dev_out.rejected;
            res.emitted_token = dev_out.emitted_token;
            for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
                res.committed_tokens[i] = dev_out.committed_tokens[i];
            }
            res.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
            return res;
        }
    }

    EngineForwardInputs fwd = in.forward;
    if (in.host_verify_tokens != nullptr) {
        q4::PleTable::History dummy_next{};
        stage_ple_async(std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
                        in.forward.ple_prior, dummy_next);
        fwd.host_tokens_for_ple = {};
    }

    mtp_init_verify_seq_lens_kernel<<<1, 32, 0, primary_stream_>>>(
        fwd.seq_lens, mtp_verify_seq_lens_, 1, M);
    Q4_CHECK(cudaGetLastError());

    auto eager_scope = arena_.scope();
    const int eager_topk_k = b1_use_fused_topk
        ? ((in.host_temperatures[0] <= 0.0f) ? 1 : in.host_top_ks[0])
        : 0;
    float* eager_topk_vals =
        b1_use_fused_topk ? arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(eager_topk_k)) : nullptr;
    int32_t* eager_topk_ids =
        b1_use_fused_topk ? arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(eager_topk_k)) : nullptr;
    q4::BF16* eager_logits =
        (is_stochastic && !b1_use_fused_topk) ? arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kVocab) : nullptr;

    EngineForwardOutputs fout{};
    fout.out_token_ids = is_stochastic ? nullptr : mtp_verify_out_tokens_;
    fout.out_logits = eager_logits;
    fout.out_topk_vals = eager_topk_vals;
    fout.out_topk_ids = eager_topk_ids;
    fout.topk_k = eager_topk_k;
    fout.out_multi_hidden = mtp_last_multi_hidden_buf_;
    fout.all_token_outputs = true;

    // Single batched 40-layer forward pass with per-token state snapshots into
    // dedicated slots [max_resident_states .. max_resident_states + K].
    run_forward_impl(fwd, fout, /*is_decode=*/true, /*in_graph_capture=*/false, snap_base);

    if (b1_use_fused_topk) {
        bool needs_radix = false;
        stage_stochastic_sampling_params(1, K, in.host_temperatures, in.host_top_ks,
                                         in.host_top_ps, in.host_u_accept, in.host_u_sample,
                                         needs_radix);
        launch_mtp_verify_stochastic_from_topk_f32(
            eager_topk_vals, eager_topk_ids, in.draft_tokens,
            samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
            samp_u_accept_dev_, samp_u_sample_dev_,
            mtp_verify_result_dev_, 1, K, eager_topk_k, static_cast<int>(kVocab),
            primary_stream_, 1);
    } else if (is_stochastic) {
        bool needs_radix = false;
        stage_stochastic_sampling_params(1, K, in.host_temperatures, in.host_top_ks,
                                         in.host_top_ps, in.host_u_accept, in.host_u_sample,
                                         needs_radix);
        const size_t samp_ws_bytes =
            estimate_batched_sampler_workspace_bytes(static_cast<size_t>(M), kVocab, needs_radix);
        void* samp_ws = arena_.alloc_bytes(samp_ws_bytes, kArenaAlignment);
        launch_mtp_verify_stochastic_bf16(
            eager_logits, in.draft_tokens,
            samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
            samp_u_accept_dev_, samp_u_sample_dev_,
            mtp_verify_result_dev_, 1, K, static_cast<int>(kVocab),
            samp_ws, samp_ws_bytes, primary_stream_, 1, needs_radix);
    } else {
        MtpVerifyParams vp{};
        vp.batch_size = 1;
        vp.draft_len = K;
        vp.vocab_size = static_cast<int>(kVocab);
        vp.greedy = true;
        vp.draft_tokens = in.draft_tokens;
        vp.target_tokens = mtp_verify_out_tokens_;
        vp.bonus_tokens = mtp_verify_out_tokens_ + K;
        vp.out_results = mtp_verify_result_dev_;
        mtp_verify_drafts(vp, primary_stream_);
    }

    // GPU-driven zero-host-wait rollback right after verify and BEFORE stream sync.
    // Skips cleanly on GPU when accepted == K (no host sync bubble, no 81x cudaMemcpyAsync).
    launch_mtp_verify_rollback_impl(
        fwd.state_indices,
        /*active_batch_size_dev=*/nullptr,
        /*max_batch_size=*/1,
        K,
        snap_base,
        static_cast<int>(mtp_snapshot_stride()));

    Q4_CHECK(cudaMemcpyAsync(mtp_verify_result_host_, mtp_verify_result_dev_,
                             sizeof(MtpVerifyDeviceOutput),
                             cudaMemcpyDeviceToHost, primary_stream_));
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    const MtpVerifyDeviceOutput dev_out = mtp_verify_result_host_[0];

    if (dev_out.accepted < 0 || dev_out.accepted > K) {
        throw std::runtime_error("Q4Engine::forward_decode_mtp_verify: invalid accepted count");
    }

    if (in.forward.ple_next_prior != nullptr && in.host_verify_tokens != nullptr) {
        const int a = dev_out.accepted;
        if (a == 0) {
            *in.forward.ple_next_prior = {in.forward.ple_prior[1], in.host_verify_tokens[0]};
        } else {
            *in.forward.ple_next_prior = {in.host_verify_tokens[a - 1], in.host_verify_tokens[a]};
        }
    }

    MtpVerifyStepResult res{};
    res.drafted = dev_out.drafted;
    res.accepted = dev_out.accepted;
    res.rejected = dev_out.rejected;
    res.emitted_token = dev_out.emitted_token;
    for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
        res.committed_tokens[i] = dev_out.committed_tokens[i];
    }
    res.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
    return res;
}

Q4Engine::MtpVerifyStepResult Q4Engine::forward_decode_mtp_verify_b1_pipelined(
    const MtpB1PipelinedVerifyInputs& in) {
    const int K = in.draft_len;
    const int M = K + 1;
    const int req_k = in.is_stochastic
                          ? ((in.host_temperatures != nullptr && in.host_temperatures[0] <= 0.0f)
                                 ? 1
                                 : (in.host_top_ks != nullptr ? in.host_top_ks[0] : 0))
                          : 0;
    if (!can_pipeline_b1_mtp_verify(K, in.is_stochastic, req_k)) {
        throw std::logic_error(
            "Q4Engine::forward_decode_mtp_verify_b1_pipelined: pipeline preconditions not met");
    }
    if (in.is_stochastic &&
        (in.host_temperatures == nullptr || in.host_top_ks == nullptr ||
         in.host_top_ps == nullptr || in.host_u_accept == nullptr ||
         in.host_u_sample == nullptr)) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_b1_pipelined: missing stochastic sampling params");
    }

    const size_t k_idx = static_cast<size_t>(K - 1);
    MtpB1VerifyMetaSlab& h = *mtp_b1_verify_meta_host_;
    h.pending_tok = in.pending_tok;
    h.ple_prior[0] = in.ple_prior[0];
    h.ple_prior[1] = in.ple_prior[1];
    for (int t = 0; t < M; ++t) {
        const size_t pos = in.start_pos + static_cast<size_t>(t);
        h.positions[t] = static_cast<int64_t>(pos);
        h.positions_i32[t] = static_cast<int32_t>(pos);
        h.visible_blocks[t] = static_cast<int32_t>((pos + 1u) / 4u);
    }
    if (in.host_inline_draft_tokens != nullptr) {
        h.use_inline_drafts = 1u;
        for (int d = 0; d < K; ++d) {
            h.inline_draft_tokens[d] = in.host_inline_draft_tokens[d];
        }
    } else {
        h.use_inline_drafts = 0u;
    }
    h.state_index = static_cast<int32_t>(in.state_slot);
    h.seq_len = static_cast<int32_t>(in.start_pos + static_cast<size_t>(M));
    h.total_tokens = M;
    h.draft_len = K;
    h.has_initial_state = 1u;

    // 1 single contiguous pinned H2D (~224 B) queued right behind any in-flight mtp_draft_full_graph.
    Q4_CHECK(cudaMemcpyAsync(mtp_b1_verify_meta_dev_, mtp_b1_verify_meta_host_,
                             sizeof(MtpB1VerifyMetaSlab),
                             cudaMemcpyHostToDevice, primary_stream_));
    if (in.block_table_dirty) {
        const size_t copy_pages =
            std::min(in.pages.size(), SessionGeometry::kMaxPagesPerSequence);
        if (copy_pages > 0) {
            std::copy_n(in.pages.data(), copy_pages, mtp_b1_verify_bt_host_);
            Q4_CHECK(cudaMemcpyAsync(mtp_verify_graph_buf_.block_table, mtp_b1_verify_bt_host_,
                                     copy_pages * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
        }
    }
    if (in.is_stochastic) {
        bool needs_radix = false;
        stage_stochastic_sampling_params(1, K, in.host_temperatures, in.host_top_ks,
                                         in.host_top_ps, in.host_u_accept, in.host_u_sample,
                                         needs_radix);
    }

    const int32_t* src_drafts =
        (in.src_draft_tokens_dev != nullptr) ? in.src_draft_tokens_dev : mtp_draft_full_buf_.draft_out;
    mtp_prepare_b1_verify_from_draft_and_ple_kernel<<<1, 256, 0, primary_stream_>>>(
        mtp_b1_verify_meta_dev_,
        src_drafts,
        mtp_verify_graph_buf_.token_ids, mtp_verify_graph_buf_.positions,
        mtp_verify_graph_buf_.positions_i32, mtp_verify_graph_buf_.seq_ids,
        mtp_verify_graph_buf_.state_indices, mtp_verify_graph_buf_.cu_seqlens_q,
        mtp_verify_graph_buf_.seq_lens, mtp_verify_graph_buf_.visible_blocks,
        mtp_verify_graph_buf_.has_initial_states, mtp_verify_graph_buf_.draft_tokens,
        ple_hash_consts_dev_,
        weights_.ple_table_gpu(),
        weights_.ple_staging().device_raw());
    Q4_CHECK(cudaGetLastError());

    if (!in.is_stochastic) {
        Q4_CHECK(cudaGraphLaunch(mtp_verify_b1_graph_exec_[k_idx], primary_stream_));
    } else {
        const int cap_k = mtp_verify_b1_topk_graph_k_[k_idx];
        auto replay_scope = arena_.scope();
        float* topk_vals =
            arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
        int32_t* topk_ids =
            arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
        if (topk_vals != mtp_verify_b1_topk_graph_vals_[k_idx] ||
            topk_ids != mtp_verify_b1_topk_graph_ids_[k_idx]) {
            throw std::logic_error(
                "Q4Engine::forward_decode_mtp_verify_b1_pipelined: arena topk address drift");
        }
        Q4_CHECK(cudaGraphLaunch(mtp_verify_b1_topk_graph_exec_[k_idx], primary_stream_));
    }

    Q4_CHECK(cudaStreamSynchronize(primary_stream_));

    const MtpVerifyDeviceOutput dev_out = mtp_verify_result_host_[0];
    if (dev_out.accepted < 0 || dev_out.accepted > K) {
        throw std::runtime_error(
            "Q4Engine::forward_decode_mtp_verify_b1_pipelined: invalid accepted count");
    }
    MtpVerifyStepResult res{};
    res.drafted = dev_out.drafted;
    res.accepted = dev_out.accepted;
    res.rejected = dev_out.rejected;
    res.emitted_token = dev_out.emitted_token;
    for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
        res.committed_tokens[i] = dev_out.committed_tokens[i];
    }
    res.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
    return res;
}

const Q4Engine::MtpVerifyGraphBuffers* Q4Engine::verify_batch_graph_buffers(
    size_t bucket_size) const noexcept {
    const int bi = mtp_graph_bucket_index(bucket_size);
    if (bi < 0) return nullptr;
    const auto& vb = mtp_verify_batch_graph_buf_[static_cast<size_t>(bi)];
    return (vb.token_ids != nullptr && vb.bucket_size == bucket_size) ? &vb : nullptr;
}

bool Q4Engine::has_captured_mtp_verify_graph_b1(int draft_len) const noexcept {
    if (draft_len < 1 || draft_len > static_cast<int>(kMtpMaxDraftSteps)) return false;
    return mtp_verify_b1_graph_exec_[static_cast<size_t>(draft_len - 1)] != nullptr;
}

bool Q4Engine::has_captured_mtp_verify_logits_graph_b1(int draft_len) const noexcept {
    if (draft_len < 1 || draft_len > static_cast<int>(kMtpMaxDraftSteps)) return false;
    const size_t k_idx = static_cast<size_t>(draft_len - 1);
    return mtp_verify_b1_logits_graph_exec_[k_idx] != nullptr &&
           mtp_verify_b1_logits_graph_out_[k_idx] != nullptr;
}

bool Q4Engine::has_captured_mtp_verify_topk_graph_b1(int draft_len) const noexcept {
    if (draft_len < 1 || draft_len > static_cast<int>(kMtpMaxDraftSteps)) return false;
    const size_t k_idx = static_cast<size_t>(draft_len - 1);
    return mtp_verify_b1_topk_graph_exec_[k_idx] != nullptr &&
           mtp_verify_b1_topk_graph_vals_[k_idx] != nullptr &&
           mtp_verify_b1_topk_graph_ids_[k_idx] != nullptr;
}

bool Q4Engine::has_captured_mtp_verify_graph(size_t bucket_size) const noexcept {
    if (bucket_size == 1u) {
        return has_captured_mtp_verify_graph_b1(
            static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth)));
    }
    const int bi = mtp_graph_bucket_index(bucket_size);
    if (bi < 0) return false;
    return mtp_verify_batch_graph_exec_[static_cast<size_t>(bi)] != nullptr;
}

bool Q4Engine::has_captured_mtp_verify_logits_graph(size_t bucket_size) const noexcept {
    if (bucket_size == 1u) {
        return has_captured_mtp_verify_logits_graph_b1(
            static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth)));
    }
    const int bi = mtp_graph_bucket_index(bucket_size);
    if (bi < 0) return false;
    const size_t sbi = static_cast<size_t>(bi);
    return mtp_verify_batch_logits_graph_exec_[sbi] != nullptr &&
           mtp_verify_batch_logits_graph_out_[sbi] != nullptr;
}

bool Q4Engine::has_captured_mtp_verify_topk_graph(size_t bucket_size) const noexcept {
    if (bucket_size == 1u) {
        return has_captured_mtp_verify_topk_graph_b1(
            static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth)));
    }
    const int bi = mtp_graph_bucket_index(bucket_size);
    if (bi < 0) return false;
    const size_t sbi = static_cast<size_t>(bi);
    return mtp_verify_batch_topk_graph_exec_[sbi] != nullptr &&
           mtp_verify_batch_topk_graph_vals_[sbi] != nullptr &&
           mtp_verify_batch_topk_graph_ids_[sbi] != nullptr;
}

// Keep the decode batch width stable until a request finishes. Only live lanes
// participate, even when a graph is replayed with a different amount of padding.
// The last target row is the bonus. A stop token must itself become the bonus.
static __global__ void mtp_verify_sync_greedy_kernel(
    const int32_t* __restrict__ drafts, const int32_t* __restrict__ targets,
    int stride, int depth, int active, const int32_t* __restrict__ active_dev,
    MtpVerifyDeviceOutput* __restrict__ results) {
    static_assert(kMtpMaxBatchSize < 32);
    if (active_dev) active = eng_ld_ca_s32(active_dev);
    const int b = static_cast<int>(threadIdx.x);
    if (b >= active) return;
    const int32_t* d = drafts + b * depth;
    const int32_t* t = targets + b;
    int accepted = 0;
    while (accepted < depth) {
        const int token = eng_ld_ca_s32(t + accepted * stride);
        if (token != eng_ld_ca_s32(d + accepted) ||
            token == Qwen4Tokenizer::kDefaultEosTokenId ||
            token == Qwen4Tokenizer::kDefaultImEndTokenId) break;
        ++accepted;
    }
    const int common = __reduce_min_sync((1u << active) - 1u, accepted);
    const int emitted = eng_ld_ca_s32(t + common * stride);
    auto& result = results[b];
    result.drafted = depth;
    result.accepted = common;
    result.rejected = depth - common;
    result.needs_rollback = common < depth;
    result.emitted_token = emitted;
    #pragma unroll
    for (int i = 0; i <= static_cast<int>(kMtpMaxDraftSteps); ++i) {
        result.committed_tokens[i] = i < common ? eng_ld_ca_s32(d + i) : (i == common ? emitted : 0);
    }
}

static void launch_mtp_batch_greedy(const MtpVerifyParams& vp, bool sync_greedy,
                                    int active, const int32_t* active_dev, cudaStream_t stream) {
    if (!sync_greedy || vp.batch_size == 1) {
        mtp_verify_drafts(vp, stream);
        return;
    }
    mtp_verify_sync_greedy_kernel<<<1, 32, 0, stream>>>(
        vp.draft_tokens, vp.target_tokens, vp.target_stride, vp.draft_len,
        active, active_dev, vp.out_results);
    Q4_CHECK(cudaGetLastError());
}

Q4Engine::MtpVerifyBatchStepResult Q4Engine::forward_decode_mtp_verify_batch(
    const MtpVerifyBatchStepInputs& in) {
    if (!mtp_enabled()) {
        throw std::runtime_error("Q4Engine::forward_decode_mtp_verify_batch called with mtp_depth == 0");
    }
    const int B = in.forward.num_seqs;
    const int K = in.draft_len;
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    const size_t snap_stride = mtp_snapshot_stride();
    const int max_b = static_cast<int>(mtp_max_verify_batch(cfg_.max_batch_size));
    if (B < 1 || B > max_b) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch: batch_size out of [1, max_mtp_batch]");
    }
    if (K < 1 || K > configured_k) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch: draft_len must be in [1, configured mtp_depth]");
    }
    const int steps = K + 1;
    const int M = B * steps;
    if (in.forward.total_tokens != M) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch: total_tokens must equal B * (K + 1)");
    }
    if (in.draft_tokens == nullptr) {
        throw std::invalid_argument("Q4Engine::forward_decode_mtp_verify_batch: null draft_tokens");
    }
    const bool is_stochastic = !in.forward.sampling.greedy;
    if (is_stochastic) {
        if (in.host_temperatures == nullptr || in.host_top_ks == nullptr ||
            in.host_top_ps == nullptr || in.host_u_accept == nullptr ||
            in.host_u_sample == nullptr) {
            throw std::invalid_argument(
                "Q4Engine::forward_decode_mtp_verify_batch: stochastic MTP verify requires per-lane sampling params and uniforms");
        }
    }
    const int active_b = (in.active_batch_size > 0) ? in.active_batch_size : B;
    if (active_b < 1 || active_b > B) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch: active_batch_size out of [1, batch_size]");
    }

    // Fast delegate to B=1 CUDA Graph verify path when batch_size == 1.
    if (B == 1) {
        MtpVerifyStepInputs single{};
        single.forward = in.forward;
        if (in.forward.ple_priors.size() == 1u) {
            single.forward.ple_prior = in.forward.ple_priors[0];
        }
        q4::PleTable::History single_next{};
        if (!in.forward.next_ple_priors.empty()) {
            single.forward.ple_next_prior = &single_next;
        }
        single.draft_len = K;
        single.draft_tokens = in.draft_tokens;
        single.host_verify_tokens = in.host_verify_tokens;
        single.host_temperatures = in.host_temperatures;
        single.host_top_ks = in.host_top_ks;
        single.host_top_ps = in.host_top_ps;
        single.host_u_accept = in.host_u_accept;
        single.host_u_sample = in.host_u_sample;
        MtpVerifyBatchStepResult out{};
        out.batch_size = 1;
        out.lanes[0] = forward_decode_mtp_verify(single);
        out.accepted_multi_hidden = out.lanes[0].accepted_multi_hidden;
        if (!in.forward.next_ple_priors.empty()) {
            in.forward.next_ple_priors[0] = single_next;
        }
        return out;
    }

    const int snap_base = static_cast<int>(cfg_.max_resident_states);
    const int graph_max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    const int graph_max_vis = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));

    const int bi = mtp_graph_bucket_index(static_cast<size_t>(B));
    const bool can_use_verify_batch_graph =
        cfg_.enable_cuda_graphs &&
        bi >= 0 &&
        K == configured_k &&
        !is_stochastic &&
        !in.forward.is_2d_mrope &&
        !mtp_verify_batch_graph_capture_failed_[static_cast<size_t>(bi)] &&
        in.forward.max_pages > 0 &&
        in.forward.max_pages <= graph_max_pages &&
        in.forward.max_visible_blocks <= graph_max_vis &&
        mtp_verify_batch_graph_buf_[static_cast<size_t>(bi)].token_ids != nullptr;

    if (can_use_verify_batch_graph) {
        const size_t sbi = static_cast<size_t>(bi);
        auto& vb = mtp_verify_batch_graph_buf_[sbi];
        if (mtp_verify_batch_graph_exec_[sbi] == nullptr) {
            reset_mtp_verify_graph_buf_for_capture(vb, static_cast<size_t>(B));
            EngineForwardInputs cap_in{};
            cap_in.token_ids = vb.token_ids;
            cap_in.positions = vb.positions;
            cap_in.positions_i32 = vb.positions_i32;
            cap_in.seq_ids = vb.seq_ids;
            cap_in.state_indices = vb.state_indices;
            cap_in.cu_seqlens_q = vb.cu_seqlens_q;
            cap_in.seq_lens = vb.seq_lens;
            cap_in.visible_blocks = vb.visible_blocks;
            cap_in.block_table = vb.block_table;
            cap_in.has_initial_states = vb.has_initial_states;
            cap_in.num_seqs = B;
            cap_in.total_tokens = M;
            cap_in.max_pages = graph_max_pages;
            cap_in.max_visible_blocks = graph_max_vis;
            cap_in.is_2d_mrope = false;
            cap_in.sampling = in.forward.sampling;

            EngineForwardOutputs cap_out{};
            cap_out.out_token_ids = mtp_verify_out_tokens_;
            cap_out.out_logits = nullptr;
            cap_out.out_multi_hidden = mtp_last_multi_hidden_buf_;
            cap_out.all_token_outputs = true;

            MtpVerifyParams cap_vp{};
            cap_vp.batch_size = B;
            cap_vp.draft_len = K;
            cap_vp.vocab_size = static_cast<int>(kVocab);
            cap_vp.greedy = true;
            cap_vp.draft_tokens = vb.draft_tokens;
            cap_vp.target_tokens = mtp_verify_out_tokens_;
            cap_vp.bonus_tokens = mtp_verify_out_tokens_ + static_cast<size_t>(K) * static_cast<size_t>(B);
            cap_vp.target_stride = B;
            cap_vp.out_results = mtp_verify_result_dev_;

            const int seq_len_threads = 64;
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            try {
                Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
                in_graph_capture_ = true;
                mtp_init_verify_seq_lens_kernel<<<(M + seq_len_threads - 1) / seq_len_threads,
                                                  seq_len_threads, 0, primary_stream_>>>(
                    cap_in.seq_lens, mtp_verify_seq_lens_, B, steps);
                Q4_CHECK(cudaGetLastError());
                run_forward_impl(cap_in, cap_out, /*is_decode=*/true,
                                 /*in_graph_capture=*/true, snap_base);
                launch_mtp_batch_greedy(cap_vp, cfg_.mtp_sync_greedy, B,
                                        mtp_verify_active_b_dev_, primary_stream_);
                launch_mtp_verify_rollback_impl(
                    vb.state_indices,
                    mtp_verify_active_b_dev_,
                    B,
                    K,
                    snap_base,
                    static_cast<int>(snap_stride));
                in_graph_capture_ = false;
                Q4_CHECK(cudaStreamEndCapture(primary_stream_, &mtp_verify_batch_graph_[sbi]));
                const cudaError_t inst = cudaGraphInstantiate(&mtp_verify_batch_graph_exec_[sbi],
                                                              mtp_verify_batch_graph_[sbi],
                                                              nullptr, nullptr, 0);
                cudaGraphDestroy(mtp_verify_batch_graph_[sbi]);
                mtp_verify_batch_graph_[sbi] = nullptr;
                Q4_CHECK(inst);
            } catch (...) {
                in_graph_capture_ = false;
                cudaGraph_t discarded = nullptr;
                cudaStreamEndCapture(primary_stream_, &discarded);
                if (discarded != nullptr) cudaGraphDestroy(discarded);
                if (mtp_verify_batch_graph_[sbi] != nullptr) {
                    cudaGraphDestroy(mtp_verify_batch_graph_[sbi]);
                    mtp_verify_batch_graph_[sbi] = nullptr;
                }
                if (mtp_verify_batch_graph_exec_[sbi] != nullptr) {
                    cudaGraphExecDestroy(mtp_verify_batch_graph_exec_[sbi]);
                    mtp_verify_batch_graph_exec_[sbi] = nullptr;
                }
                mtp_verify_batch_graph_capture_failed_[sbi] = true;
            }
        }

        if (mtp_verify_batch_graph_exec_[sbi] != nullptr) {
            if (in.host_verify_tokens != nullptr) {
                if (in.forward.ple_priors.size() != static_cast<size_t>(B)) {
                    throw std::invalid_argument(
                        "Q4Engine::forward_decode_mtp_verify_batch: ple_priors size mismatch");
                }
                std::array<q4::PleTable::History, kMtpMaxBatchSize> dummy_next{};
                stage_ple_step_major_async(
                    std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
                    static_cast<size_t>(B), static_cast<size_t>(steps),
                    in.forward.ple_priors,
                    std::span<q4::PleTable::History>(dummy_next.data(), static_cast<size_t>(B)));
            }

            const EngineForwardInputs& src = in.forward;
            const bool pre_staged =
                (src.token_ids == vb.token_ids &&
                 src.positions == vb.positions &&
                 src.positions_i32 == vb.positions_i32 &&
                 src.seq_ids == vb.seq_ids &&
                 src.state_indices == vb.state_indices &&
                 src.cu_seqlens_q == vb.cu_seqlens_q &&
                 src.seq_lens == vb.seq_lens &&
                 src.visible_blocks == vb.visible_blocks &&
                 src.block_table == vb.block_table &&
                 src.has_initial_states == vb.has_initial_states &&
                 in.draft_tokens == vb.draft_tokens &&
                 src.max_pages == graph_max_pages);
            if (!pre_staged) {
                mtp_stage_verify_graph_inputs_kernel<<<B, 256, 0, primary_stream_>>>(
                    src.token_ids, src.positions, src.positions_i32, src.seq_ids,
                    src.state_indices, src.cu_seqlens_q, src.seq_lens, src.visible_blocks,
                    src.block_table, src.has_initial_states, in.draft_tokens,
                    vb.token_ids, vb.positions, vb.positions_i32, vb.seq_ids,
                    vb.state_indices, vb.cu_seqlens_q, vb.seq_lens, vb.visible_blocks,
                    vb.block_table, vb.has_initial_states, vb.draft_tokens,
                    B, M, K, src.max_pages, graph_max_pages);
                Q4_CHECK(cudaGetLastError());
            }

            if (active_b != mtp_verify_active_b_cached_) {
                *mtp_verify_active_b_host_ = static_cast<int32_t>(active_b);
                Q4_CHECK(cudaMemcpyAsync(mtp_verify_active_b_dev_, mtp_verify_active_b_host_,
                                         sizeof(int32_t),
                                         cudaMemcpyHostToDevice, primary_stream_));
                mtp_verify_active_b_cached_ = active_b;
            }
            Q4_CHECK(cudaGraphLaunch(mtp_verify_batch_graph_exec_[sbi], primary_stream_));

            Q4_CHECK(cudaMemcpyAsync(mtp_verify_result_host_, mtp_verify_result_dev_,
                                     static_cast<size_t>(active_b) * sizeof(MtpVerifyDeviceOutput),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            const MtpVerifyDeviceOutput* dev_out = mtp_verify_result_host_;

            MtpVerifyBatchStepResult result{};
            result.batch_size = active_b;
            result.accepted_multi_hidden = mtp_last_multi_hidden_buf_;

            for (int b = 0; b < active_b; ++b) {
                const auto& dvo = dev_out[static_cast<size_t>(b)];
                if (dvo.accepted < 0 || dvo.accepted > K) {
                    throw std::runtime_error(
                        "Q4Engine::forward_decode_mtp_verify_batch: invalid accepted count");
                }
                if (!in.forward.next_ple_priors.empty() && in.host_verify_tokens != nullptr) {
                    q4::PleTable::History prior = in.forward.ple_priors[static_cast<size_t>(b)];
                    const size_t n_commit = static_cast<size_t>(dvo.accepted) + 1u;
                    for (size_t i = 0; i < n_commit; ++i) {
                        prior[0] = prior[1];
                        prior[1] = in.host_verify_tokens[i * static_cast<size_t>(B) + static_cast<size_t>(b)];
                    }
                    in.forward.next_ple_priors[static_cast<size_t>(b)] = prior;
                }
                auto& lane_res = result.lanes[static_cast<size_t>(b)];
                lane_res.drafted = dvo.drafted;
                lane_res.accepted = dvo.accepted;
                lane_res.rejected = dvo.rejected;
                lane_res.emitted_token = dvo.emitted_token;
                for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
                    lane_res.committed_tokens[i] = dvo.committed_tokens[i];
                }
                lane_res.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
            }

            return result;
        }
    }

    // Batched stochastic MTP verify CUDA Graph for buckets B in {2, 4, 8, 16}:
    // - When M = B * (K + 1) <= 32 and all active lanes satisfy temp <= 0 or 1 <= top_k <= 64:
    //   fused launch_lm_head_topk_bf16_batched into tiny [M, 64] top-K buffer (ZERO [M, 248320]
    //   logits DRAM traffic!) + lossless launch_mtp_verify_stochastic_from_topk_f32.
    // - Otherwise: full [M, kVocab] BF16 logits into arena_ + launch_mtp_verify_stochastic_bf16.
    bool batch_all_fast_topk = is_stochastic && (M <= 32);
    int batch_max_active_k = 1;
    if (batch_all_fast_topk) {
        for (int b = 0; b < active_b; ++b) {
            const float t = in.host_temperatures[b];
            const int32_t k = in.host_top_ks[b];
            if (t > 0.0f) {
                if (k <= 0 || k > 64) {
                    batch_all_fast_topk = false;
                    break;
                }
                if (k > batch_max_active_k) batch_max_active_k = k;
            }
        }
    }

    const bool can_use_verify_batch_topk_graph =
        cfg_.enable_cuda_graphs &&
        bi >= 0 &&
        K == configured_k &&
        batch_all_fast_topk &&
        !in.forward.is_2d_mrope &&
        !mtp_verify_batch_topk_graph_capture_failed_[static_cast<size_t>(bi)] &&
        in.forward.max_pages > 0 &&
        in.forward.max_pages <= graph_max_pages &&
        in.forward.max_visible_blocks <= graph_max_vis &&
        mtp_verify_batch_graph_buf_[static_cast<size_t>(bi)].token_ids != nullptr;

    if (can_use_verify_batch_topk_graph) {
        const size_t sbi = static_cast<size_t>(bi);
        auto& vb = mtp_verify_batch_graph_buf_[sbi];
        if (mtp_verify_batch_topk_graph_exec_[sbi] == nullptr ||
            batch_max_active_k > mtp_verify_batch_topk_graph_k_[sbi]) {
            const int cap_k =
                (mtp_verify_batch_topk_graph_exec_[sbi] == nullptr) ? batch_max_active_k : 64;
            if (mtp_verify_batch_topk_graph_exec_[sbi] != nullptr) {
                cudaGraphExecDestroy(mtp_verify_batch_topk_graph_exec_[sbi]);
                mtp_verify_batch_topk_graph_exec_[sbi] = nullptr;
            }
            if (mtp_verify_batch_topk_graph_[sbi] != nullptr) {
                cudaGraphDestroy(mtp_verify_batch_topk_graph_[sbi]);
                mtp_verify_batch_topk_graph_[sbi] = nullptr;
            }
            mtp_verify_batch_topk_graph_vals_[sbi] = nullptr;
            mtp_verify_batch_topk_graph_ids_[sbi] = nullptr;
            mtp_verify_batch_topk_graph_k_[sbi] = 0;

            reset_mtp_verify_graph_buf_for_capture(vb, static_cast<size_t>(B));
            auto cap_scope = arena_.scope();
            float* cap_vals = arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
            int32_t* cap_ids = arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));

            EngineForwardInputs cap_in{};
            cap_in.token_ids = vb.token_ids;
            cap_in.positions = vb.positions;
            cap_in.positions_i32 = vb.positions_i32;
            cap_in.seq_ids = vb.seq_ids;
            cap_in.state_indices = vb.state_indices;
            cap_in.cu_seqlens_q = vb.cu_seqlens_q;
            cap_in.seq_lens = vb.seq_lens;
            cap_in.visible_blocks = vb.visible_blocks;
            cap_in.block_table = vb.block_table;
            cap_in.has_initial_states = vb.has_initial_states;
            cap_in.num_seqs = B;
            cap_in.total_tokens = M;
            cap_in.max_pages = graph_max_pages;
            cap_in.max_visible_blocks = graph_max_vis;
            cap_in.is_2d_mrope = false;
            cap_in.sampling.greedy = false;
            cap_in.sampling.temperature = 1.0f;

            EngineForwardOutputs cap_out{};
            cap_out.out_token_ids = nullptr;
            cap_out.out_logits = nullptr;
            cap_out.out_topk_vals = cap_vals;
            cap_out.out_topk_ids = cap_ids;
            cap_out.topk_k = cap_k;
            cap_out.out_multi_hidden = mtp_last_multi_hidden_buf_;
            cap_out.all_token_outputs = true;

            const int seq_len_threads = 64;
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            try {
                Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
                in_graph_capture_ = true;
                mtp_init_verify_seq_lens_kernel<<<(M + seq_len_threads - 1) / seq_len_threads,
                                                  seq_len_threads, 0, primary_stream_>>>(
                    cap_in.seq_lens, mtp_verify_seq_lens_, B, steps);
                Q4_CHECK(cudaGetLastError());
                run_forward_impl(cap_in, cap_out, /*is_decode=*/true,
                                 /*in_graph_capture=*/true, snap_base);
                in_graph_capture_ = false;
                Q4_CHECK(cudaStreamEndCapture(primary_stream_, &mtp_verify_batch_topk_graph_[sbi]));
                const cudaError_t inst = cudaGraphInstantiate(&mtp_verify_batch_topk_graph_exec_[sbi],
                                                              mtp_verify_batch_topk_graph_[sbi],
                                                              nullptr, nullptr, 0);
                cudaGraphDestroy(mtp_verify_batch_topk_graph_[sbi]);
                mtp_verify_batch_topk_graph_[sbi] = nullptr;
                Q4_CHECK(inst);
                mtp_verify_batch_topk_graph_vals_[sbi] = cap_vals;
                mtp_verify_batch_topk_graph_ids_[sbi] = cap_ids;
                mtp_verify_batch_topk_graph_k_[sbi] = cap_k;
            } catch (...) {
                in_graph_capture_ = false;
                cudaGraph_t discarded = nullptr;
                cudaStreamEndCapture(primary_stream_, &discarded);
                if (discarded != nullptr) cudaGraphDestroy(discarded);
                if (mtp_verify_batch_topk_graph_[sbi] != nullptr) {
                    cudaGraphDestroy(mtp_verify_batch_topk_graph_[sbi]);
                    mtp_verify_batch_topk_graph_[sbi] = nullptr;
                }
                if (mtp_verify_batch_topk_graph_exec_[sbi] != nullptr) {
                    cudaGraphExecDestroy(mtp_verify_batch_topk_graph_exec_[sbi]);
                    mtp_verify_batch_topk_graph_exec_[sbi] = nullptr;
                }
                mtp_verify_batch_topk_graph_vals_[sbi] = nullptr;
                mtp_verify_batch_topk_graph_ids_[sbi] = nullptr;
                mtp_verify_batch_topk_graph_k_[sbi] = 0;
                mtp_verify_batch_topk_graph_capture_failed_[sbi] = true;
            }
        }

        if (mtp_verify_batch_topk_graph_exec_[sbi] != nullptr &&
            mtp_verify_batch_topk_graph_vals_[sbi] != nullptr &&
            mtp_verify_batch_topk_graph_ids_[sbi] != nullptr &&
            mtp_verify_batch_topk_graph_k_[sbi] >= batch_max_active_k) {
            if (in.host_verify_tokens != nullptr) {
                if (in.forward.ple_priors.size() != static_cast<size_t>(B)) {
                    throw std::invalid_argument(
                        "Q4Engine::forward_decode_mtp_verify_batch: ple_priors size mismatch");
                }
                std::array<q4::PleTable::History, kMtpMaxBatchSize> dummy_next{};
                stage_ple_step_major_async(
                    std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
                    static_cast<size_t>(B), static_cast<size_t>(steps),
                    in.forward.ple_priors,
                    std::span<q4::PleTable::History>(dummy_next.data(), static_cast<size_t>(B)));
            }

            const EngineForwardInputs& src = in.forward;
            const bool pre_staged =
                (src.token_ids == vb.token_ids &&
                 src.positions == vb.positions &&
                 src.positions_i32 == vb.positions_i32 &&
                 src.seq_ids == vb.seq_ids &&
                 src.state_indices == vb.state_indices &&
                 src.cu_seqlens_q == vb.cu_seqlens_q &&
                 src.seq_lens == vb.seq_lens &&
                 src.visible_blocks == vb.visible_blocks &&
                 src.block_table == vb.block_table &&
                 src.has_initial_states == vb.has_initial_states &&
                 in.draft_tokens == vb.draft_tokens &&
                 src.max_pages == graph_max_pages);
            if (!pre_staged) {
                mtp_stage_verify_graph_inputs_kernel<<<B, 256, 0, primary_stream_>>>(
                    src.token_ids, src.positions, src.positions_i32, src.seq_ids,
                    src.state_indices, src.cu_seqlens_q, src.seq_lens, src.visible_blocks,
                    src.block_table, src.has_initial_states, in.draft_tokens,
                    vb.token_ids, vb.positions, vb.positions_i32, vb.seq_ids,
                    vb.state_indices, vb.cu_seqlens_q, vb.seq_lens, vb.visible_blocks,
                    vb.block_table, vb.has_initial_states, vb.draft_tokens,
                    B, M, K, src.max_pages, graph_max_pages);
                Q4_CHECK(cudaGetLastError());
            }

            const int cap_k = mtp_verify_batch_topk_graph_k_[sbi];
            auto replay_scope = arena_.scope();
            float* topk_vals = arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
            int32_t* topk_ids = arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
            if (topk_vals != mtp_verify_batch_topk_graph_vals_[sbi] ||
                topk_ids != mtp_verify_batch_topk_graph_ids_[sbi]) {
                throw std::logic_error(
                    "Q4Engine::forward_decode_mtp_verify_batch: arena topk address drift");
            }

            Q4_CHECK(cudaGraphLaunch(mtp_verify_batch_topk_graph_exec_[sbi], primary_stream_));

            bool needs_radix = false;
            stage_stochastic_sampling_params(active_b, K, in.host_temperatures, in.host_top_ks,
                                             in.host_top_ps, in.host_u_accept, in.host_u_sample,
                                             needs_radix);
            launch_mtp_verify_stochastic_from_topk_f32(
                topk_vals, topk_ids, vb.draft_tokens,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_,
                mtp_verify_result_dev_, active_b, K, cap_k, static_cast<int>(kVocab),
                primary_stream_, B);
            launch_mtp_verify_rollback_impl(
                vb.state_indices,
                /*active_batch_size_dev=*/nullptr,
                active_b,
                K,
                snap_base,
                static_cast<int>(snap_stride));

            Q4_CHECK(cudaMemcpyAsync(mtp_verify_result_host_, mtp_verify_result_dev_,
                                     static_cast<size_t>(active_b) * sizeof(MtpVerifyDeviceOutput),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            const MtpVerifyDeviceOutput* dev_out = mtp_verify_result_host_;

            MtpVerifyBatchStepResult result{};
            result.batch_size = active_b;
            result.accepted_multi_hidden = mtp_last_multi_hidden_buf_;

            for (int b = 0; b < active_b; ++b) {
                const auto& dvo = dev_out[static_cast<size_t>(b)];
                if (dvo.accepted < 0 || dvo.accepted > K) {
                    throw std::runtime_error(
                        "Q4Engine::forward_decode_mtp_verify_batch: invalid accepted count");
                }
                if (!in.forward.next_ple_priors.empty() && in.host_verify_tokens != nullptr) {
                    q4::PleTable::History prior = in.forward.ple_priors[static_cast<size_t>(b)];
                    const size_t n_commit = static_cast<size_t>(dvo.accepted) + 1u;
                    for (size_t i = 0; i < n_commit; ++i) {
                        prior[0] = prior[1];
                        prior[1] = in.host_verify_tokens[i * static_cast<size_t>(B) + static_cast<size_t>(b)];
                    }
                    in.forward.next_ple_priors[static_cast<size_t>(b)] = prior;
                }
                auto& lane_res = result.lanes[static_cast<size_t>(b)];
                lane_res.drafted = dvo.drafted;
                lane_res.accepted = dvo.accepted;
                lane_res.rejected = dvo.rejected;
                lane_res.emitted_token = dvo.emitted_token;
                for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
                    lane_res.committed_tokens[i] = dvo.committed_tokens[i];
                }
                lane_res.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
            }

            return result;
        }
    }

    const bool can_use_verify_batch_logits_graph =
        cfg_.enable_cuda_graphs &&
        bi >= 0 &&
        K == configured_k &&
        is_stochastic &&
        !in.forward.is_2d_mrope &&
        !mtp_verify_batch_logits_graph_capture_failed_[static_cast<size_t>(bi)] &&
        in.forward.max_pages > 0 &&
        in.forward.max_pages <= graph_max_pages &&
        in.forward.max_visible_blocks <= graph_max_vis &&
        mtp_verify_batch_graph_buf_[static_cast<size_t>(bi)].token_ids != nullptr;

    if (can_use_verify_batch_logits_graph) {
        const size_t sbi = static_cast<size_t>(bi);
        auto& vb = mtp_verify_batch_graph_buf_[sbi];
        if (mtp_verify_batch_logits_graph_exec_[sbi] == nullptr) {
            reset_mtp_verify_graph_buf_for_capture(vb, static_cast<size_t>(B));
            auto cap_scope = arena_.scope();
            q4::BF16* cap_logits = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kVocab);

            EngineForwardInputs cap_in{};
            cap_in.token_ids = vb.token_ids;
            cap_in.positions = vb.positions;
            cap_in.positions_i32 = vb.positions_i32;
            cap_in.seq_ids = vb.seq_ids;
            cap_in.state_indices = vb.state_indices;
            cap_in.cu_seqlens_q = vb.cu_seqlens_q;
            cap_in.seq_lens = vb.seq_lens;
            cap_in.visible_blocks = vb.visible_blocks;
            cap_in.block_table = vb.block_table;
            cap_in.has_initial_states = vb.has_initial_states;
            cap_in.num_seqs = B;
            cap_in.total_tokens = M;
            cap_in.max_pages = graph_max_pages;
            cap_in.max_visible_blocks = graph_max_vis;
            cap_in.is_2d_mrope = false;
            cap_in.sampling.greedy = false;
            cap_in.sampling.temperature = 1.0f;

            EngineForwardOutputs cap_out{};
            cap_out.out_token_ids = nullptr;
            cap_out.out_logits = cap_logits;
            cap_out.out_multi_hidden = mtp_last_multi_hidden_buf_;
            cap_out.all_token_outputs = true;

            const int seq_len_threads = 64;
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            try {
                Q4_CHECK(cudaStreamBeginCapture(primary_stream_, cudaStreamCaptureModeThreadLocal));
                in_graph_capture_ = true;
                mtp_init_verify_seq_lens_kernel<<<(M + seq_len_threads - 1) / seq_len_threads,
                                                  seq_len_threads, 0, primary_stream_>>>(
                    cap_in.seq_lens, mtp_verify_seq_lens_, B, steps);
                Q4_CHECK(cudaGetLastError());
                run_forward_impl(cap_in, cap_out, /*is_decode=*/true,
                                 /*in_graph_capture=*/true, snap_base);
                in_graph_capture_ = false;
                Q4_CHECK(cudaStreamEndCapture(primary_stream_, &mtp_verify_batch_logits_graph_[sbi]));
                const cudaError_t inst = cudaGraphInstantiate(&mtp_verify_batch_logits_graph_exec_[sbi],
                                                              mtp_verify_batch_logits_graph_[sbi],
                                                              nullptr, nullptr, 0);
                cudaGraphDestroy(mtp_verify_batch_logits_graph_[sbi]);
                mtp_verify_batch_logits_graph_[sbi] = nullptr;
                Q4_CHECK(inst);
                mtp_verify_batch_logits_graph_out_[sbi] = cap_logits;
            } catch (...) {
                in_graph_capture_ = false;
                cudaGraph_t discarded = nullptr;
                cudaStreamEndCapture(primary_stream_, &discarded);
                if (discarded != nullptr) cudaGraphDestroy(discarded);
                if (mtp_verify_batch_logits_graph_[sbi] != nullptr) {
                    cudaGraphDestroy(mtp_verify_batch_logits_graph_[sbi]);
                    mtp_verify_batch_logits_graph_[sbi] = nullptr;
                }
                if (mtp_verify_batch_logits_graph_exec_[sbi] != nullptr) {
                    cudaGraphExecDestroy(mtp_verify_batch_logits_graph_exec_[sbi]);
                    mtp_verify_batch_logits_graph_exec_[sbi] = nullptr;
                }
                mtp_verify_batch_logits_graph_out_[sbi] = nullptr;
                mtp_verify_batch_logits_graph_capture_failed_[sbi] = true;
            }
        }

        if (mtp_verify_batch_logits_graph_exec_[sbi] != nullptr &&
            mtp_verify_batch_logits_graph_out_[sbi] != nullptr) {
            if (in.host_verify_tokens != nullptr) {
                if (in.forward.ple_priors.size() != static_cast<size_t>(B)) {
                    throw std::invalid_argument(
                        "Q4Engine::forward_decode_mtp_verify_batch: ple_priors size mismatch");
                }
                std::array<q4::PleTable::History, kMtpMaxBatchSize> dummy_next{};
                stage_ple_step_major_async(
                    std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
                    static_cast<size_t>(B), static_cast<size_t>(steps),
                    in.forward.ple_priors,
                    std::span<q4::PleTable::History>(dummy_next.data(), static_cast<size_t>(B)));
            }

            const EngineForwardInputs& src = in.forward;
            const bool pre_staged =
                (src.token_ids == vb.token_ids &&
                 src.positions == vb.positions &&
                 src.positions_i32 == vb.positions_i32 &&
                 src.seq_ids == vb.seq_ids &&
                 src.state_indices == vb.state_indices &&
                 src.cu_seqlens_q == vb.cu_seqlens_q &&
                 src.seq_lens == vb.seq_lens &&
                 src.visible_blocks == vb.visible_blocks &&
                 src.block_table == vb.block_table &&
                 src.has_initial_states == vb.has_initial_states &&
                 in.draft_tokens == vb.draft_tokens &&
                 src.max_pages == graph_max_pages);
            if (!pre_staged) {
                mtp_stage_verify_graph_inputs_kernel<<<B, 256, 0, primary_stream_>>>(
                    src.token_ids, src.positions, src.positions_i32, src.seq_ids,
                    src.state_indices, src.cu_seqlens_q, src.seq_lens, src.visible_blocks,
                    src.block_table, src.has_initial_states, in.draft_tokens,
                    vb.token_ids, vb.positions, vb.positions_i32, vb.seq_ids,
                    vb.state_indices, vb.cu_seqlens_q, vb.seq_lens, vb.visible_blocks,
                    vb.block_table, vb.has_initial_states, vb.draft_tokens,
                    B, M, K, src.max_pages, graph_max_pages);
                Q4_CHECK(cudaGetLastError());
            }

            auto replay_scope = arena_.scope();
            q4::BF16* logits = arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kVocab);
            if (logits != mtp_verify_batch_logits_graph_out_[sbi]) {
                throw std::logic_error(
                    "Q4Engine::forward_decode_mtp_verify_batch: arena logits address drift");
            }

            Q4_CHECK(cudaGraphLaunch(mtp_verify_batch_logits_graph_exec_[sbi], primary_stream_));

            bool needs_radix = false;
            stage_stochastic_sampling_params(active_b, K, in.host_temperatures, in.host_top_ks,
                                             in.host_top_ps, in.host_u_accept, in.host_u_sample,
                                             needs_radix);
            const size_t samp_rows = static_cast<size_t>(active_b) * static_cast<size_t>(steps);
            const size_t samp_ws_bytes =
                estimate_batched_sampler_workspace_bytes(samp_rows, kVocab, needs_radix);
            void* samp_ws = arena_.alloc_bytes(samp_ws_bytes, kArenaAlignment);

            launch_mtp_verify_stochastic_bf16(
                logits, vb.draft_tokens,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_,
                mtp_verify_result_dev_, active_b, K, static_cast<int>(kVocab),
                samp_ws, samp_ws_bytes, primary_stream_, B, needs_radix);
            launch_mtp_verify_rollback_impl(
                vb.state_indices,
                /*active_batch_size_dev=*/nullptr,
                active_b,
                K,
                snap_base,
                static_cast<int>(snap_stride));

            Q4_CHECK(cudaMemcpyAsync(mtp_verify_result_host_, mtp_verify_result_dev_,
                                     static_cast<size_t>(active_b) * sizeof(MtpVerifyDeviceOutput),
                                     cudaMemcpyDeviceToHost, primary_stream_));
            Q4_CHECK(cudaStreamSynchronize(primary_stream_));
            const MtpVerifyDeviceOutput* dev_out = mtp_verify_result_host_;

            MtpVerifyBatchStepResult result{};
            result.batch_size = active_b;
            result.accepted_multi_hidden = mtp_last_multi_hidden_buf_;

            for (int b = 0; b < active_b; ++b) {
                const auto& dvo = dev_out[static_cast<size_t>(b)];
                if (dvo.accepted < 0 || dvo.accepted > K) {
                    throw std::runtime_error(
                        "Q4Engine::forward_decode_mtp_verify_batch: invalid accepted count");
                }
                if (!in.forward.next_ple_priors.empty() && in.host_verify_tokens != nullptr) {
                    q4::PleTable::History prior = in.forward.ple_priors[static_cast<size_t>(b)];
                    const size_t n_commit = static_cast<size_t>(dvo.accepted) + 1u;
                    for (size_t i = 0; i < n_commit; ++i) {
                        prior[0] = prior[1];
                        prior[1] = in.host_verify_tokens[i * static_cast<size_t>(B) + static_cast<size_t>(b)];
                    }
                    in.forward.next_ple_priors[static_cast<size_t>(b)] = prior;
                }
                auto& lane_res = result.lanes[static_cast<size_t>(b)];
                lane_res.drafted = dvo.drafted;
                lane_res.accepted = dvo.accepted;
                lane_res.rejected = dvo.rejected;
                lane_res.emitted_token = dvo.emitted_token;
                for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
                    lane_res.committed_tokens[i] = dvo.committed_tokens[i];
                }
                lane_res.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
            }

            return result;
        }
    }

    EngineForwardInputs fwd = in.forward;
    if (in.host_verify_tokens != nullptr) {
        if (in.forward.ple_priors.size() != static_cast<size_t>(B)) {
            throw std::invalid_argument(
                "Q4Engine::forward_decode_mtp_verify_batch: ple_priors size mismatch");
        }
        std::array<q4::PleTable::History, kMtpMaxBatchSize> dummy_next{};
        stage_ple_step_major_async(
            std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
            static_cast<size_t>(B), static_cast<size_t>(steps),
            in.forward.ple_priors,
            std::span<q4::PleTable::History>(dummy_next.data(), static_cast<size_t>(B)));
        fwd.host_tokens_for_ple = {};
    }

    const int seq_len_threads = 64;
    mtp_init_verify_seq_lens_kernel<<<(M + seq_len_threads - 1) / seq_len_threads,
                                      seq_len_threads, 0, primary_stream_>>>(
        fwd.seq_lens, mtp_verify_seq_lens_, B, steps);
    Q4_CHECK(cudaGetLastError());

    auto eager_scope = arena_.scope();
    const int eager_topk_k = batch_all_fast_topk ? batch_max_active_k : 0;
    float* eager_topk_vals =
        batch_all_fast_topk ? arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(eager_topk_k)) : nullptr;
    int32_t* eager_topk_ids =
        batch_all_fast_topk ? arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(eager_topk_k)) : nullptr;
    q4::BF16* eager_logits =
        (is_stochastic && !batch_all_fast_topk) ? arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kVocab) : nullptr;

    EngineForwardOutputs fout{};
    fout.out_token_ids = is_stochastic ? nullptr : mtp_verify_out_tokens_;
    fout.out_logits = eager_logits;
    fout.out_topk_vals = eager_topk_vals;
    fout.out_topk_ids = eager_topk_ids;
    fout.topk_k = eager_topk_k;
    fout.out_multi_hidden = mtp_last_multi_hidden_buf_;
    fout.all_token_outputs = true;

    // Single batched 40-layer forward pass in step-major [K + 1, B] layout with
    // per-lane, per-step state snapshots into dedicated slots
    // [max_resident_states + b * K + t] for t in [0, K - 1].
    run_forward_impl(fwd, fout, /*is_decode=*/true, /*in_graph_capture=*/false, snap_base);

    if (batch_all_fast_topk) {
        bool needs_radix = false;
        stage_stochastic_sampling_params(active_b, K, in.host_temperatures, in.host_top_ks,
                                         in.host_top_ps, in.host_u_accept, in.host_u_sample,
                                         needs_radix);
        launch_mtp_verify_stochastic_from_topk_f32(
            eager_topk_vals, eager_topk_ids, in.draft_tokens,
            samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
            samp_u_accept_dev_, samp_u_sample_dev_,
            mtp_verify_result_dev_, active_b, K, eager_topk_k, static_cast<int>(kVocab),
            primary_stream_, B);
    } else if (is_stochastic) {
        bool needs_radix = false;
        stage_stochastic_sampling_params(active_b, K, in.host_temperatures, in.host_top_ks,
                                         in.host_top_ps, in.host_u_accept, in.host_u_sample,
                                         needs_radix);
        const size_t samp_rows = static_cast<size_t>(active_b) * static_cast<size_t>(steps);
        const size_t samp_ws_bytes =
            estimate_batched_sampler_workspace_bytes(samp_rows, kVocab, needs_radix);
        void* samp_ws = arena_.alloc_bytes(samp_ws_bytes, kArenaAlignment);

        launch_mtp_verify_stochastic_bf16(
            eager_logits, in.draft_tokens,
            samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
            samp_u_accept_dev_, samp_u_sample_dev_,
            mtp_verify_result_dev_, active_b, K, static_cast<int>(kVocab),
            samp_ws, samp_ws_bytes, primary_stream_, B, needs_radix);
    } else {
        MtpVerifyParams vp{};
        vp.batch_size = B;
        vp.draft_len = K;
        vp.vocab_size = static_cast<int>(kVocab);
        vp.greedy = true;
        vp.draft_tokens = in.draft_tokens;
        vp.target_tokens = mtp_verify_out_tokens_;
        vp.bonus_tokens = mtp_verify_out_tokens_ + static_cast<size_t>(K) * static_cast<size_t>(B);
        vp.target_stride = B;
        vp.out_results = mtp_verify_result_dev_;
        launch_mtp_batch_greedy(vp, cfg_.mtp_sync_greedy, active_b, nullptr, primary_stream_);
    }

    // GPU-driven zero-host-wait selective rollback: copies ONLY active lanes with accepted < K
    // across all 81 state buffers in 1 single 256-bit kernel launch BEFORE stream sync.
    launch_mtp_verify_rollback_impl(
        fwd.state_indices,
        /*active_batch_size_dev=*/nullptr,
        active_b,
        K,
        snap_base,
        static_cast<int>(snap_stride));

    Q4_CHECK(cudaMemcpyAsync(mtp_verify_result_host_, mtp_verify_result_dev_,
                             static_cast<size_t>(active_b) * sizeof(MtpVerifyDeviceOutput),
                             cudaMemcpyDeviceToHost, primary_stream_));
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));
    const MtpVerifyDeviceOutput* dev_out = mtp_verify_result_host_;

    MtpVerifyBatchStepResult result{};
    result.batch_size = active_b;
    result.accepted_multi_hidden = mtp_last_multi_hidden_buf_;

    for (int b = 0; b < active_b; ++b) {
        const auto& dvo = dev_out[static_cast<size_t>(b)];
        if (dvo.accepted < 0 || dvo.accepted > K) {
            throw std::runtime_error(
                "Q4Engine::forward_decode_mtp_verify_batch: invalid accepted count");
        }
        if (!in.forward.next_ple_priors.empty() && in.host_verify_tokens != nullptr) {
            q4::PleTable::History prior = in.forward.ple_priors[static_cast<size_t>(b)];
            const size_t n_commit = static_cast<size_t>(dvo.accepted) + 1u;
            for (size_t i = 0; i < n_commit; ++i) {
                prior[0] = prior[1];
                prior[1] = in.host_verify_tokens[i * static_cast<size_t>(B) + static_cast<size_t>(b)];
            }
            in.forward.next_ple_priors[static_cast<size_t>(b)] = prior;
        }
        auto& lane_res = result.lanes[static_cast<size_t>(b)];
        lane_res.drafted = dvo.drafted;
        lane_res.accepted = dvo.accepted;
        lane_res.rejected = dvo.rejected;
        lane_res.emitted_token = dvo.emitted_token;
        for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
            lane_res.committed_tokens[i] = dvo.committed_tokens[i];
        }
        lane_res.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
    }

    return result;
}

void Q4Engine::mtp_sync_and_draft_tree_b1(const MtpTreeDraftInputs& in,
                                          MtpTreeDraftOutputs& out) {
    if (!mtp_enabled()) {
        if (in.draft_steps <= 0) return;
        throw std::runtime_error("Q4Engine::mtp_sync_and_draft_tree_b1 called with mtp_depth == 0");
    }
    if (in.total_tokens <= 0) {
        return;
    }
    const int T = in.total_tokens;
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    if (in.draft_steps < 0 || in.draft_steps > configured_k) {
        throw std::invalid_argument(
            "Q4Engine::mtp_sync_and_draft_tree_b1: draft_steps out of [0, configured_k]");
    }
    if (in.slot_main == kInvalidStateSlot) {
        throw std::invalid_argument("Q4Engine::mtp_sync_and_draft_tree_b1: invalid slot_main");
    }
    if (in.draft_steps == 0) {
        // Sync-only fallback: update MTP QSA KV cache & raw tail without drafting.
        auto sync_scope = arena_.scope();
        int32_t* slots_dev = arena_.alloc<int32_t>(2u);
        int32_t* cu1_dev = arena_.alloc<int32_t>(2u);
        int32_t* sids1_dev = arena_.alloc<int32_t>(1u);
        mtp_init_tree_b2_slots_kernel<<<1, 32, 0, primary_stream_>>>(
            slots_dev, cu1_dev, sids1_dev,
            static_cast<int32_t>(in.slot_main),
            static_cast<int32_t>(in.slot_scratch));
        Q4_CHECK(cudaGetLastError());
        const bool is_dec = (T == 1);
        run_mtp_sync_only_impl(
            in.shifted_token_ids,
            in.multi_hidden_in != nullptr ? in.multi_hidden_in : mtp_last_multi_hidden_buf_,
            in.positions, in.positions_i32,
            in.seq_ids != nullptr ? in.seq_ids : sids1_dev,
            slots_dev,
            in.cu_seqlens_q != nullptr ? in.cu_seqlens_q : (is_dec ? cu1_dev : nullptr),
            in.seq_lens, in.block_table_a,
            1, T, in.max_pages, is_dec, in.is_2d_mrope);
        return;
    }
    if (out.draft_tokens_a == nullptr || out.draft_tokens_b == nullptr) {
        throw std::invalid_argument(
            "Q4Engine::mtp_sync_and_draft_tree_b1: null draft_tokens_{a,b} output");
    }
    if (in.draft_steps >= 2) {
        if (in.slot_scratch == kInvalidStateSlot || in.slot_scratch == in.slot_main) {
            throw std::invalid_argument(
                "Q4Engine::mtp_sync_and_draft_tree_b1: distinct slot_scratch required for draft_steps >= 2");
        }
        if (in.block_table_b == nullptr) {
            throw std::invalid_argument(
                "Q4Engine::mtp_sync_and_draft_tree_b1: block_table_b required for draft_steps >= 2");
        }
    }
    if (T > static_cast<int>(cfg_.max_batched_tokens)) {
        throw std::invalid_argument(
            "Q4Engine::mtp_sync_and_draft_tree_b1: total_tokens exceeds max_batched_tokens");
    }

    // Fallback to linear MTP draft if draft-only INT4 lm_head is unavailable.
    if (mtp_draft_lm_head_int4_ == nullptr || mtp_draft_lm_head_scales_ == nullptr) {
        auto fb_scope = arena_.scope();
        int32_t* slots_dev = arena_.alloc<int32_t>(2u);
        int32_t* cu1_dev = arena_.alloc<int32_t>(2u);
        int32_t* sids1_dev = arena_.alloc<int32_t>(1u);
        mtp_init_tree_b2_slots_kernel<<<1, 32, 0, primary_stream_>>>(
            slots_dev, cu1_dev, sids1_dev,
            static_cast<int32_t>(in.slot_main),
            static_cast<int32_t>(in.slot_scratch));
        Q4_CHECK(cudaGetLastError());
        MtpSyncInputs lin{};
        lin.draft_token_ids = in.shifted_token_ids;
        lin.positions = in.positions;
        lin.positions_i32 = in.positions_i32;
        lin.seq_ids = in.seq_ids != nullptr ? in.seq_ids : sids1_dev;
        lin.state_indices = slots_dev;
        lin.cu_seqlens_q = in.cu_seqlens_q != nullptr ? in.cu_seqlens_q : (T == 1 ? cu1_dev : nullptr);
        lin.seq_lens = in.seq_lens;
        lin.visible_blocks = in.visible_blocks;
        lin.block_table = in.block_table_a;
        lin.multi_hidden_in =
            in.multi_hidden_in != nullptr ? in.multi_hidden_in : mtp_last_multi_hidden_buf_;
        lin.num_seqs = 1;
        lin.total_tokens = T;
        lin.max_pages = in.max_pages;
        lin.max_visible_blocks = in.max_visible_blocks;
        lin.draft_steps = in.draft_steps;
        lin.is_2d_mrope = in.is_2d_mrope;
        MtpDraftBatchOutputs lin_out{out.draft_tokens_a};
        mtp_sync_and_draft(lin, lin_out);
        Q4_CHECK(cudaMemcpyAsync(out.draft_tokens_b, out.draft_tokens_a,
                                 static_cast<size_t>(in.draft_steps) * sizeof(int32_t),
                                 cudaMemcpyDeviceToDevice, primary_stream_));
        return;
    }

    auto scope = arena_.scope();
    const bool dual = cfg_.enable_dual_stream;
    const bool is_decode_sync = (T == 1);
    const q4::BF16* multi_hid_in =
        in.multi_hidden_in != nullptr ? in.multi_hidden_in : mtp_last_multi_hidden_buf_;

    // Temporary B=2 tree drafting buffers allocated strictly from scratch pool (zero extra persistent VRAM).
    q4::BF16* tree_hid_a = arena_.alloc<q4::BF16>(2u * kHcDim);
    q4::BF16* tree_hid_b = arena_.alloc<q4::BF16>(2u * kHcDim);
    q4::BF16* tree_sample = arena_.alloc<q4::BF16>(2u * kHidden);
    int32_t* tree_topk = arena_.alloc<int32_t>(2u * kMtpQsaTopKWidth);
    int32_t* step0_top2_ids = arena_.alloc<int32_t>(2u);
    int32_t* slots_dev = arena_.alloc<int32_t>(2u);
    int32_t* cu1_dev = arena_.alloc<int32_t>(2u);
    int32_t* sids1_dev = arena_.alloc<int32_t>(1u);
    mtp_init_tree_b2_slots_kernel<<<1, 32, 0, primary_stream_>>>(
        slots_dev, cu1_dev, sids1_dev,
        static_cast<int32_t>(in.slot_main),
        static_cast<int32_t>(in.slot_scratch));
    Q4_CHECK(cudaGetLastError());

    const int32_t* step0_cu =
        (in.cu_seqlens_q != nullptr) ? in.cu_seqlens_q : (is_decode_sync ? cu1_dev : nullptr);
    const int32_t* step0_sids =
        (in.seq_ids != nullptr) ? in.seq_ids : (is_decode_sync ? sids1_dev : nullptr);

    // Step 0 (B=1, T shifted tokens) -> last row sample_hidden -> Top-2 INT4 draft lm_head (a0, b0).
    {
        auto s0_scope = arena_.scope();
        MtpDraftStepParams p0{};
        p0.spec_step_idx = 0;
        p0.share_topk_index = true;
        p0.skip_topk = false;
        p0.is_decode = is_decode_sync;
        p0.greedy = true;
        p0.is_2d_mrope = in.is_2d_mrope;
        p0.num_seqs = 1;
        p0.total_tokens = T;
        p0.max_pages = in.max_pages;
        p0.num_kv_pages = static_cast<int>(cfg_.max_kv_pages);
        p0.max_visible_blocks = in.max_visible_blocks;
        p0.num_sms = q4_get_device_sm_count();
        p0.eps = kEngineNormEps;
        p0.sm_scale = kEngineQsaScale;
        p0.input_ids = in.shifted_token_ids;
        p0.shared_embed_tokens = weights_.embed_tokens();
        p0.multi_hidden_in = multi_hid_in;
        p0.shared_lm_head = nullptr; // Top-2 INT4 lm_head runs right below on last row
        p0.draft_lm_head_int4 = nullptr;
        p0.draft_lm_head_scales = nullptr;
        p0.positions = in.positions;
        p0.positions_i32 = in.positions_i32;
        p0.seq_ids = step0_sids;
        p0.state_indices = slots_dev;
        p0.cu_seqlens_q = step0_cu;
        p0.seq_lens = in.seq_lens;
        p0.visible_blocks = in.visible_blocks;
        p0.block_table = in.block_table_a;
        p0.rope_table = rope_table_;
        p0.kv_main_cache = mtp_kv_main_cache_;
        p0.kv_index_cache = mtp_kv_index_cache_;
        p0.qsa_raw_tail_k = mtp_qsa_raw_tail_k_;
        p0.qsa_raw_tail_pos = mtp_qsa_raw_tail_pos_;
        p0.shared_topk_indices = is_decode_sync ? tree_topk : mtp_shared_topk_indices_;
        p0.aux_stream = dual ? aux_stream_.handle : nullptr;
        p0.aux_blas = dual ? aux_blas_.handle : nullptr;
        p0.moe_fork_event = dual ? moe_fork_evt_.handle : nullptr;
        p0.moe_join_event = dual ? moe_join_evt_.handle : nullptr;

        MtpDraftStepOutputs o0{};
        if (is_decode_sync) {
            o0.sample_hidden = tree_sample;
            o0.next_multi_hidden = tree_hid_a;
            o0.out_token_ids = nullptr;
            mtp_draft_step(p0, o0, *mtp_weights_, arena_, primary_blas_.handle, primary_stream_);
        } else {
            if (step0_cu == nullptr) {
                throw std::invalid_argument(
                    "Q4Engine::mtp_sync_and_draft_tree_b1: cu_seqlens_q required when total_tokens > 1");
            }
            q4::BF16* step0_multi = arena_.alloc<q4::BF16>(static_cast<size_t>(T) * kHcDim);
            q4::BF16* step0_sample = arena_.alloc<q4::BF16>(static_cast<size_t>(T) * kHidden);
            o0.sample_hidden = step0_sample;
            o0.next_multi_hidden = step0_multi;
            o0.out_token_ids = nullptr;
            mtp_draft_step(p0, o0, *mtp_weights_, arena_, primary_blas_.handle, primary_stream_);
            mtp_extract_step0_last_rows_v8_kernel<<<dim3(3u, 1u), 256, 0, primary_stream_>>>(
                step0_sample, step0_multi, mtp_shared_topk_indices_, step0_cu,
                tree_sample, tree_hid_a, tree_topk, 1);
            Q4_CHECK(cudaGetLastError());
        }

        const size_t top2_ws_bytes =
            mtp_draft_lm_head_int4_top2_workspace_bytes(1, q4_get_device_sm_count());
        void* top2_ws = arena_.alloc_bytes(top2_ws_bytes, kArenaAlignment);
        launch_mtp_draft_lm_head_int4_top2(
            tree_sample, mtp_draft_lm_head_int4_, mtp_draft_lm_head_scales_,
            step0_top2_ids, out.out_step0_top2_logits,
            top2_ws, top2_ws_bytes, 1,
            static_cast<int>(kVocab), static_cast<int>(kHidden),
            primary_stream_, q4_get_device_sm_count());
        mtp_scatter_tree_step0_top2_kernel<<<1, 32, 0, primary_stream_>>>(
            step0_top2_ids, out.draft_tokens_a, out.draft_tokens_b);
        Q4_CHECK(cudaGetLastError());
    }

    if (in.draft_steps == 1) {
        return;
    }

    // Copy ONLY the 1 MTP QSA layer's KV page(s) touched by Step 0 from block_table_a -> block_table_b
    // AFTER Step 0 completes so Branch B steps 1..K-1 see exact Step-0 MTP KV (including page-boundary
    // crossings) without copying the 10 target QSA layers.
    mtp_copy_tree_step0_kv_pages_kernel<<<q4_get_device_sm_count(), 256, 0, primary_stream_>>>(
        mtp_kv_main_cache_, mtp_kv_index_cache_,
        in.positions, in.block_table_a, in.block_table_b,
        T, in.max_pages, static_cast<int>(cfg_.max_kv_pages));
    Q4_CHECK(cudaGetLastError());

    // Steps 1..K-1 along both branches as B=2 using existing MTP layer + INT4 draft argmax.
    int32_t* tree_bt = arena_.alloc<int32_t>(2u * static_cast<size_t>(in.max_pages));
    int64_t* tree_pos = arena_.alloc<int64_t>(6u);
    int32_t* tree_pos_i32 = arena_.alloc<int32_t>(2u);
    int32_t* tree_seq_lens = arena_.alloc<int32_t>(2u);
    int32_t* tree_vis = arena_.alloc<int32_t>(2u);
    int32_t* tree_sids = arena_.alloc<int32_t>(2u);
    int32_t* tree_cu = arena_.alloc<int32_t>(3u);
    int64_t* tree_tok_i64 = arena_.alloc<int64_t>(2u);
    int32_t* tree_tok_i32 = arena_.alloc<int32_t>(2u);

    mtp_prep_tree_b2_step1_kernel<<<1, 256, 0, primary_stream_>>>(
        tree_hid_a, tree_topk,
        mtp_qsa_raw_tail_k_, mtp_qsa_raw_tail_pos_,
        mtp_raw_tail_k_bak_, mtp_raw_tail_pos_bak_,
        in.positions, is_decode_sync ? nullptr : step0_cu, in.seq_lens,
        in.block_table_a, in.block_table_b,
        out.draft_tokens_a, out.draft_tokens_b,
        tree_bt, tree_pos, tree_pos_i32, tree_seq_lens, tree_vis,
        tree_sids, tree_cu, tree_tok_i64,
        static_cast<int32_t>(in.slot_main), static_cast<int32_t>(in.slot_scratch),
        in.max_pages, T, in.is_2d_mrope);
    Q4_CHECK(cudaGetLastError());

    q4::BF16* cur_hid = tree_hid_a;
    q4::BF16* nxt_hid = tree_hid_b;
    for (int s = 1; s < in.draft_steps; ++s) {
        MtpDraftStepParams ps{};
        ps.spec_step_idx = s;
        ps.share_topk_index = true;
        ps.skip_topk = true;
        ps.is_decode = true;
        ps.greedy = true;
        ps.is_2d_mrope = in.is_2d_mrope;
        ps.num_seqs = 2;
        ps.total_tokens = 2;
        ps.max_pages = in.max_pages;
        ps.num_kv_pages = static_cast<int>(cfg_.max_kv_pages);
        ps.max_visible_blocks = in.max_visible_blocks;
        ps.num_sms = q4_get_device_sm_count();
        ps.eps = kEngineNormEps;
        ps.sm_scale = kEngineQsaScale;
        ps.input_ids = tree_tok_i64;
        ps.shared_embed_tokens = weights_.embed_tokens();
        ps.multi_hidden_in = cur_hid;
        ps.shared_lm_head = weights_.lm_head();
        ps.draft_lm_head_int4 = mtp_draft_lm_head_int4_;
        ps.draft_lm_head_scales = mtp_draft_lm_head_scales_;
        ps.positions = tree_pos;
        ps.positions_i32 = tree_pos_i32;
        ps.seq_ids = tree_sids;
        ps.state_indices = slots_dev;
        ps.cu_seqlens_q = tree_cu;
        ps.seq_lens = tree_seq_lens;
        ps.visible_blocks = tree_vis;
        ps.block_table = tree_bt;
        ps.rope_table = rope_table_;
        ps.kv_main_cache = mtp_kv_main_cache_;
        ps.kv_index_cache = mtp_kv_index_cache_;
        ps.qsa_raw_tail_k = mtp_qsa_raw_tail_k_;
        ps.qsa_raw_tail_pos = mtp_qsa_raw_tail_pos_;
        ps.shared_topk_indices = tree_topk;
        ps.aux_stream = dual ? aux_stream_.handle : nullptr;
        ps.aux_blas = dual ? aux_blas_.handle : nullptr;
        ps.moe_fork_event = dual ? moe_fork_evt_.handle : nullptr;
        ps.moe_join_event = dual ? moe_join_evt_.handle : nullptr;

        MtpDraftStepOutputs os{};
        os.sample_hidden = tree_sample;
        os.next_multi_hidden = nxt_hid;
        os.out_token_ids = tree_tok_i32;
        mtp_draft_step(ps, os, *mtp_weights_, arena_, primary_blas_.handle, primary_stream_);

        mtp_tree_b2_step_advance_kernel<<<1, 64, 0, primary_stream_>>>(
            tree_tok_i32, out.draft_tokens_a, out.draft_tokens_b,
            tree_pos, tree_pos_i32, tree_seq_lens, tree_vis, tree_tok_i64,
            mtp_raw_tail_k_bak_, mtp_raw_tail_pos_bak_,
            mtp_qsa_raw_tail_k_, mtp_qsa_raw_tail_pos_,
            static_cast<int32_t>(in.slot_main), s, in.draft_steps, in.is_2d_mrope);
        Q4_CHECK(cudaGetLastError());
        std::swap(cur_hid, nxt_hid);
    }
}

Q4Engine::MtpTreeVerifyStepResult Q4Engine::forward_decode_mtp_tree_b1(
    const MtpTreeVerifyStepInputs& in) {
    if (!mtp_enabled()) {
        throw std::runtime_error("Q4Engine::forward_decode_mtp_tree_b1 called with mtp_depth == 0");
    }
    const int K = in.draft_len;
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    if (K < 1 || K > configured_k) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_tree_b1: draft_len must be in [1, configured mtp_depth]");
    }
    if (2u * static_cast<size_t>(K) > mtp_allocated_snapshot_slot_count()) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_tree_b1: insufficient snapshot slots for 2-branch tree");
    }
    const int steps = K + 1;
    const int M = 2 * steps;
    if (in.forward.num_seqs != 2 || in.forward.total_tokens != M) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_tree_b1: expects B=2 and total_tokens == 2 * (K + 1)");
    }
    if (in.slot_main == kInvalidStateSlot || in.slot_scratch == kInvalidStateSlot ||
        in.slot_main == in.slot_scratch) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_tree_b1: distinct valid slot_main and slot_scratch required");
    }
    if (in.draft_tokens_a == nullptr || in.draft_tokens_b == nullptr) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_tree_b1: null draft_tokens_{a,b}");
    }
    const bool is_stochastic = !in.forward.sampling.greedy;
    if (is_stochastic) {
        if (in.host_temperature == nullptr || in.host_top_k == nullptr ||
            in.host_top_p == nullptr || in.host_u_accept_a == nullptr ||
            in.host_u_accept_b == nullptr || in.host_u_sample == nullptr) {
            throw std::invalid_argument(
                "Q4Engine::forward_decode_mtp_tree_b1: stochastic tree verify requires sampling params and uniforms");
        }
    }

    // 1. Copy root resident state (slot_main -> slot_scratch) in 1 fused 256-bit launch.
    if (in.copy_root_state_to_scratch) {
        launch_fused_state_copy(
            state_copy_pool_table(/*include_mtp_raw_tail=*/false),
            StateCopyLayout{},
            /*ops_dev=*/nullptr,
            /*num_ops=*/1,
            static_cast<int32_t>(in.slot_main),
            static_cast<int32_t>(in.slot_scratch),
            static_cast<int32_t>(cfg_.max_resident_states),
            primary_stream_);
    }

    // 2. Stage PLE for step-major [K+1, 2] if host_verify_tokens is provided.
    EngineForwardInputs fwd = in.forward;
    fwd.tree_verify = true;
    if (in.host_verify_tokens != nullptr) {
        std::array<q4::PleTable::History, 2> priors{};
        if (in.forward.ple_priors.size() == 2u) {
            priors[0] = in.forward.ple_priors[0];
            priors[1] = in.forward.ple_priors[1];
        } else {
            priors[0] = in.forward.ple_prior;
            priors[1] = in.forward.ple_prior;
        }
        std::array<q4::PleTable::History, 2> dummy_next{};
        stage_ple_step_major_async(
            std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
            2u, static_cast<size_t>(steps),
            std::span<const q4::PleTable::History>(priors.data(), 2u),
            std::span<q4::PleTable::History>(dummy_next.data(), 2u));
        fwd.host_tokens_for_ple = {};
    }

    const int snap_base = static_cast<int>(cfg_.max_resident_states);
    const int snap_stride = static_cast<int>(mtp_snapshot_stride());
    const int graph_max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    const int graph_max_vis = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));

    auto scope = arena_.scope();

    // 3. Single B=2 (M = 2*(K+1)) target model forward pass with snapshots for both branches.
    //    For stochastic top-k (M <= 12 <= 16), reuse captured B=2 topk verify graph when available.
    int req_k = 0;
    if (is_stochastic) {
        if (in.host_temperature[0] <= 0.0f) {
            req_k = 1;
        } else if (in.host_top_k[0] >= 1 && in.host_top_k[0] <= kMtpTreeMaxTopK) {
            req_k = in.host_top_k[0];
        } else {
            throw std::invalid_argument(
                "Q4Engine::forward_decode_mtp_tree_b1: stochastic top_k must be in [1, 64]");
        }
    }
    const int bi2 = mtp_graph_bucket_index(2u);
    const bool reuse_b2_topk_graph =
        is_stochastic &&
        cfg_.enable_cuda_graphs &&
        bi2 >= 0 &&
        K == configured_k &&
        !fwd.is_2d_mrope &&
        fwd.max_pages > 0 && fwd.max_pages <= graph_max_pages &&
        fwd.max_visible_blocks <= graph_max_vis &&
        mtp_verify_batch_topk_graph_exec_[static_cast<size_t>(bi2)] != nullptr &&
        mtp_verify_batch_topk_graph_vals_[static_cast<size_t>(bi2)] != nullptr &&
        mtp_verify_batch_topk_graph_ids_[static_cast<size_t>(bi2)] != nullptr &&
        mtp_verify_batch_topk_graph_k_[static_cast<size_t>(bi2)] >= req_k;

    int32_t* out_toks_dev = nullptr;
    float* topk_vals = nullptr;
    int32_t* topk_ids = nullptr;
    int cap_k = req_k;
    const int32_t* rollback_state_indices = fwd.state_indices;

    if (reuse_b2_topk_graph) {
        const size_t sbi = static_cast<size_t>(bi2);
        auto& vb = mtp_verify_batch_graph_buf_[sbi];
        cap_k = mtp_verify_batch_topk_graph_k_[sbi];
        topk_vals = arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
        topk_ids = arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
        if (topk_vals != mtp_verify_batch_topk_graph_vals_[sbi] ||
            topk_ids != mtp_verify_batch_topk_graph_ids_[sbi]) {
            throw std::logic_error(
                "Q4Engine::forward_decode_mtp_tree_b1: arena topk address drift");
        }
        // Pass nullptr as src_draft_tokens to skip the draft copy cleanly without __restrict__ aliasing
        // (topk graph does not read vb.draft_tokens, avoiding a 2*K OOB read past [K] in.draft_tokens_a).
        mtp_stage_verify_graph_inputs_kernel<<<2, 256, 0, primary_stream_>>>(
            fwd.token_ids, fwd.positions, fwd.positions_i32, fwd.seq_ids,
            fwd.state_indices, fwd.cu_seqlens_q, fwd.seq_lens, fwd.visible_blocks,
            fwd.block_table, fwd.has_initial_states, nullptr,
            vb.token_ids, vb.positions, vb.positions_i32, vb.seq_ids,
            vb.state_indices, vb.cu_seqlens_q, vb.seq_lens, vb.visible_blocks,
            vb.block_table, vb.has_initial_states, vb.draft_tokens,
            2, M, K, fwd.max_pages, graph_max_pages);
        Q4_CHECK(cudaGetLastError());
        Q4_CHECK(cudaGraphLaunch(mtp_verify_batch_topk_graph_exec_[sbi], primary_stream_));
        rollback_state_indices = vb.state_indices;
    } else {
        mtp_init_verify_seq_lens_kernel<<<1, 64, 0, primary_stream_>>>(
            fwd.seq_lens, mtp_verify_seq_lens_, 2, steps);
        Q4_CHECK(cudaGetLastError());

        EngineForwardOutputs fout{};
        if (is_stochastic) {
            topk_vals = arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
            topk_ids = arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(cap_k));
            fout.out_topk_vals = topk_vals;
            fout.out_topk_ids = topk_ids;
            fout.topk_k = cap_k;
        } else {
            out_toks_dev = arena_.alloc<int32_t>(static_cast<size_t>(M));
            fout.out_token_ids = out_toks_dev;
        }
        fout.out_multi_hidden = mtp_last_multi_hidden_buf_;
        fout.all_token_outputs = true;

        run_forward_impl(fwd, fout, /*is_decode=*/true, /*in_graph_capture=*/false, snap_base);
    }

    // 4. Verify both branches via the lossless 2-branch tree verify kernel.
    if (!is_stochastic) {
        launch_mtp_verify_tree_2branch_greedy(
            in.draft_tokens_a,
            in.draft_tokens_b,
            out_toks_dev + 0,
            out_toks_dev + 1,
            mtp_tree_verify_result_dev_,
            /*batch_size=*/1,
            K,
            primary_stream_,
            /*target_stride=*/2);
    } else {
        // Stage (temp, top_k, top_p, u_sample[K+1], u_accept_a[K], u_accept_b[K]) in 1 H2D buffer.
        std::array<double, 2 * kMtpMaxDraftSteps> u_acc_both{};
        std::copy_n(in.host_u_accept_a, static_cast<size_t>(K), u_acc_both.data());
        std::copy_n(in.host_u_accept_b, static_cast<size_t>(K),
                    u_acc_both.data() + static_cast<size_t>(K));
        samp_temps_host_[0] = in.host_temperature[0];
        samp_top_ks_host_[0] = in.host_top_k[0];
        samp_top_ps_host_[0] = in.host_top_p[0];
        std::copy_n(in.host_u_sample, static_cast<size_t>(steps), samp_u_sample_host_);
        std::copy_n(u_acc_both.data(), static_cast<size_t>(2 * K), samp_u_accept_host_);
        Q4_CHECK(cudaMemcpyAsync(samp_param_slab_dev_, samp_param_slab_host_,
                                 samp_param_slab_bytes_,
                                 cudaMemcpyHostToDevice, primary_stream_));

        launch_mtp_verify_tree_2branch_stochastic(
            topk_vals,
            topk_ids,
            topk_vals + static_cast<size_t>(cap_k),
            topk_ids + static_cast<size_t>(cap_k),
            in.draft_tokens_a,
            in.draft_tokens_b,
            in.draft_topk_probs_a,
            in.draft_topk_probs_b,
            samp_temps_dev_,
            samp_top_ks_dev_,
            samp_top_ps_dev_,
            samp_u_accept_dev_,
            samp_u_accept_dev_ + static_cast<size_t>(K),
            samp_u_sample_dev_,
            mtp_tree_verify_result_dev_,
            /*batch_size=*/1,
            K,
            cap_k,
            static_cast<int>(kVocab),
            primary_stream_,
            /*batch_stride=*/2);
    }

    // 5. GPU-driven rollback ONLY for the winning branch (losing branch skipped; full accept skipped).
    mtp_tree_result_to_verify_rollback_kernel<<<1, 32, 0, primary_stream_>>>(
        mtp_tree_verify_result_dev_, mtp_verify_result_dev_, K);
    Q4_CHECK(cudaGetLastError());
    launch_mtp_verify_rollback_impl(
        rollback_state_indices,
        /*active_batch_size_dev=*/nullptr,
        /*max_batch_size=*/2,
        K,
        snap_base,
        snap_stride);

    // 6. Copy 48-byte MtpTree2BranchVerifyDeviceOutput D2H and synchronize once.
    Q4_CHECK(cudaMemcpyAsync(mtp_tree_verify_result_host_, mtp_tree_verify_result_dev_,
                             sizeof(MtpTree2BranchVerifyDeviceOutput),
                             cudaMemcpyDeviceToHost, primary_stream_));
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));

    const MtpTree2BranchVerifyDeviceOutput host_res = *mtp_tree_verify_result_host_;
    if (host_res.accepted_len < 0 || host_res.accepted_len > K ||
        (host_res.winning_branch != 0 && host_res.winning_branch != 1)) {
        throw std::runtime_error(
            "Q4Engine::forward_decode_mtp_tree_b1: invalid tree verify output");
    }

    if (in.forward.ple_next_prior != nullptr && in.host_verify_tokens != nullptr) {
        q4::PleTable::History prior =
            (in.forward.ple_priors.size() == 2u)
                ? in.forward.ple_priors[static_cast<size_t>(host_res.winning_branch)]
                : in.forward.ple_prior;
        const size_t n_commit = static_cast<size_t>(host_res.accepted_len) + 1u;
        for (size_t t = 0; t < n_commit; ++t) {
            prior[0] = prior[1];
            prior[1] = in.host_verify_tokens[t * 2u + static_cast<size_t>(host_res.winning_branch)];
        }
        *in.forward.ple_next_prior = prior;
    }

    MtpTreeVerifyStepResult out{};
    out.verify = host_res;
    out.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
    return out;
}

bool Q4Engine::can_pipeline_batch_mtp_verify(size_t bucket_size,
                                             int draft_len,
                                             bool is_stochastic,
                                             int max_top_k) const noexcept {
    if (!mtp_enabled() || !cfg_.enable_cuda_graphs || !weights_.ple_table_on_gpu() ||
        ple_hash_consts_dev_ == nullptr || mtp_batch_verify_meta_host_ == nullptr ||
        mtp_batch_verify_meta_dev_ == nullptr || mtp_batch_verify_bt_host_ == nullptr) {
        return false;
    }
    const int bi = mtp_graph_bucket_index(bucket_size);
    if (bi < 0) return false;
    const size_t sbi = static_cast<size_t>(bi);
    if (mtp_verify_batch_graph_buf_[sbi].token_ids == nullptr) return false;
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    if (draft_len < 1 || draft_len != configured_k) return false;
    if (!is_stochastic) {
        return mtp_verify_batch_graph_exec_[sbi] != nullptr;
    }
    const size_t total_m = bucket_size * static_cast<size_t>(draft_len + 1);
    return total_m <= 32u &&
           mtp_verify_batch_topk_graph_exec_[sbi] != nullptr &&
           mtp_verify_batch_topk_graph_vals_[sbi] != nullptr &&
           mtp_verify_batch_topk_graph_ids_[sbi] != nullptr &&
           max_top_k >= 1 && max_top_k <= mtp_verify_batch_topk_graph_k_[sbi];
}

void Q4Engine::mtp_sync_and_draft_batch_async(const MtpSyncInputs& in,
                                              int32_t* dev_draft_out,
                                              int32_t* pinned_draft_out_host,
                                              cudaEvent_t done_event) {
    MtpDraftBatchOutputs mout{};
    mout.draft_tokens = dev_draft_out;
    mtp_sync_and_draft(in, mout);
    if (in.num_seqs > 0 && in.draft_steps > 0 &&
        dev_draft_out != nullptr && pinned_draft_out_host != nullptr) {
        const size_t total_drafts =
            static_cast<size_t>(in.num_seqs) * static_cast<size_t>(in.draft_steps);
        Q4_CHECK(cudaMemcpyAsync(pinned_draft_out_host, dev_draft_out,
                                 total_drafts * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, primary_stream_));
    }
    if (done_event != nullptr) {
        Q4_CHECK(cudaEventRecord(done_event, primary_stream_));
    }
}

Q4Engine::MtpVerifyBatchStepResult Q4Engine::forward_decode_mtp_verify_batch_pipelined(
    const MtpBatchPipelinedVerifyInputs& in) {
    const size_t B_cap = in.bucket_size;
    const int B = static_cast<int>(B_cap);
    const int K = in.draft_len;
    const int active_b = (in.active_batch_size > 0) ? in.active_batch_size : B;
    if (active_b < 1 || active_b > B) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch_pipelined: invalid active_batch_size");
    }
    if (in.lanes.size() != B_cap) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch_pipelined: lanes.size() != bucket_size");
    }
    int max_top_k = 1;
    if (in.is_stochastic) {
        if (in.host_temperatures == nullptr || in.host_top_ks == nullptr ||
            in.host_top_ps == nullptr || in.host_u_accept == nullptr ||
            in.host_u_sample == nullptr) {
            throw std::invalid_argument(
                "Q4Engine::forward_decode_mtp_verify_batch_pipelined: missing stochastic params");
        }
        for (int b = 0; b < active_b; ++b) {
            if (in.host_temperatures[b] > 0.0f) {
                const int tk = in.host_top_ks[b];
                if (tk <= 0 || tk > 64) {
                    throw std::invalid_argument(
                        "Q4Engine::forward_decode_mtp_verify_batch_pipelined: stochastic top_k must be in [1, 64]");
                }
                if (tk > max_top_k) max_top_k = tk;
            }
        }
    }
    if (!can_pipeline_batch_mtp_verify(B_cap, K, in.is_stochastic, max_top_k)) {
        throw std::logic_error(
            "Q4Engine::forward_decode_mtp_verify_batch_pipelined: pipeline preconditions not met");
    }

    const size_t sbi = static_cast<size_t>(mtp_graph_bucket_index(B_cap));
    auto& vb = mtp_verify_batch_graph_buf_[sbi];
    const int steps = K + 1;
    const int M = B * steps;
    const int graph_max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    const int graph_max_vis = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));

    // 一次主机到显存拷贝上传连续的通道元数据缓冲区（约 1 KiB）及脏块表。
    std::copy_n(in.lanes.data(), B_cap, mtp_batch_verify_meta_host_);
    Q4_CHECK(cudaMemcpyAsync(mtp_batch_verify_meta_dev_, mtp_batch_verify_meta_host_,
                             B_cap * sizeof(MtpBatchVerifyLaneMeta),
                             cudaMemcpyHostToDevice, primary_stream_));
    if (!in.lane_pages.empty()) {
        if (in.lane_pages.size() != B_cap) {
            throw std::invalid_argument(
                "Q4Engine::forward_decode_mtp_verify_batch_pipelined: lane_pages size mismatch");
        }
        for (size_t b = 0; b < B_cap; ++b) {
            const bool dirty = in.lane_block_table_dirty.empty() ||
                               (b < in.lane_block_table_dirty.size() &&
                                in.lane_block_table_dirty[b] != 0u);
            if (!dirty) continue;
            const auto pages = in.lane_pages[b];
            const size_t copy_pages =
                std::min(pages.size(), SessionGeometry::kMaxPagesPerSequence);
            if (copy_pages > 0) {
                int32_t* host_row =
                    mtp_batch_verify_bt_host_ + b * SessionGeometry::kMaxPagesPerSequence;
                std::copy_n(pages.data(), copy_pages, host_row);
                Q4_CHECK(cudaMemcpyAsync(
                    vb.block_table + b * SessionGeometry::kMaxPagesPerSequence,
                    host_row, copy_pages * sizeof(int32_t),
                    cudaMemcpyHostToDevice, primary_stream_));
            }
        }
    }

    // Fuse GPU draft-to-verify scatter + GPU PLE n-gram gather directly behind any in-flight async draft.
    const int src_stride = (in.src_draft_stride > 0) ? in.src_draft_stride : K;
    mtp_prepare_batch_verify_from_draft_and_ple_kernel<<<B, 256, 0, primary_stream_>>>(
        mtp_batch_verify_meta_dev_,
        in.src_draft_tokens_dev,
        B, K, src_stride,
        vb.token_ids, vb.positions, vb.positions_i32, vb.seq_ids,
        vb.state_indices, vb.cu_seqlens_q, vb.seq_lens, vb.visible_blocks,
        vb.has_initial_states, vb.draft_tokens,
        ple_hash_consts_dev_,
        weights_.ple_table_gpu(),
        weights_.ple_staging().device_raw());
    Q4_CHECK(cudaGetLastError());

    // Delegate into forward_decode_mtp_verify_batch with pre-staged vb.* buffers (zero extra staging,
    // zero CPU PLE work, reuses captured B_cap CUDA Graph + GPU rollback + single host sync!).
    MtpVerifyBatchStepInputs vin{};
    vin.forward.token_ids = vb.token_ids;
    vin.forward.positions = vb.positions;
    vin.forward.positions_i32 = vb.positions_i32;
    vin.forward.seq_ids = vb.seq_ids;
    vin.forward.state_indices = vb.state_indices;
    vin.forward.cu_seqlens_q = vb.cu_seqlens_q;
    vin.forward.seq_lens = vb.seq_lens;
    vin.forward.visible_blocks = vb.visible_blocks;
    vin.forward.block_table = vb.block_table;
    vin.forward.has_initial_states = vb.has_initial_states;
    vin.forward.num_seqs = B;
    vin.forward.total_tokens = M;
    vin.forward.max_pages = graph_max_pages;
    vin.forward.max_visible_blocks = graph_max_vis;
    vin.forward.is_2d_mrope = false;
    vin.forward.sampling.greedy = !in.is_stochastic;
    vin.forward.sampling.temperature = in.is_stochastic ? 1.0f : 0.0f;
    vin.draft_len = K;
    vin.draft_tokens = vb.draft_tokens;
    vin.host_verify_tokens = nullptr; // PLE already gathered on GPU above!
    vin.active_batch_size = active_b;
    vin.host_temperatures = in.host_temperatures;
    vin.host_top_ks = in.host_top_ks;
    vin.host_top_ps = in.host_top_ps;
    vin.host_u_accept = in.host_u_accept;
    vin.host_u_sample = in.host_u_sample;
    return forward_decode_mtp_verify_batch(vin);
}

void Q4Engine::forward_decode_mtp_verify_batch_async(const MtpVerifyBatchStepInputs& in,
                                                     MtpVerifyDeviceOutput* pinned_out_host,
                                                     cudaEvent_t done_event) {
    if (!mtp_enabled()) {
        throw std::runtime_error(
            "Q4Engine::forward_decode_mtp_verify_batch_async called with mtp_depth == 0");
    }
    const int B = in.forward.num_seqs;
    const int K = in.draft_len;
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    const size_t snap_stride = mtp_snapshot_stride();
    const int max_b = static_cast<int>(mtp_max_verify_batch(cfg_.max_batch_size));
    if (B < 1 || B > max_b) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch_async: batch_size out of [1, max_mtp_batch]");
    }
    if (K < 1 || K > configured_k) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch_async: draft_len out of [1, configured_k]");
    }
    const int steps = K + 1;
    const int M = B * steps;
    if (in.forward.total_tokens != M) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch_async: total_tokens != B * (K + 1)");
    }
    if (in.draft_tokens == nullptr) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch_async: null draft_tokens");
    }
    const bool is_stochastic = !in.forward.sampling.greedy;
    if (is_stochastic &&
        (in.host_temperatures == nullptr || in.host_top_ks == nullptr ||
         in.host_top_ps == nullptr || in.host_u_accept == nullptr ||
         in.host_u_sample == nullptr)) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch_async: missing stochastic params");
    }
    const int active_b = (in.active_batch_size > 0) ? in.active_batch_size : B;
    if (active_b < 1 || active_b > B) {
        throw std::invalid_argument(
            "Q4Engine::forward_decode_mtp_verify_batch_async: invalid active_batch_size");
    }

    MtpVerifyDeviceOutput* dst_host =
        (pinned_out_host != nullptr) ? pinned_out_host : mtp_verify_result_host_;
    const int snap_base = static_cast<int>(cfg_.max_resident_states);
    const int graph_max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
    const int graph_max_vis = static_cast<int>(std::min<size_t>(
        kMaxLength / 4u,
        std::max<size_t>(1u, cfg_.max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));

    // Fast path: replay already-captured greedy batch verify graph asynchronously (ZERO host sync).
    const int bi = (B >= 2) ? mtp_graph_bucket_index(static_cast<size_t>(B)) : -1;
    if (bi >= 0 && !is_stochastic && K == configured_k && !in.forward.is_2d_mrope &&
        mtp_verify_batch_graph_exec_[static_cast<size_t>(bi)] != nullptr &&
        in.forward.max_pages > 0 && in.forward.max_pages <= graph_max_pages &&
        in.forward.max_visible_blocks <= graph_max_vis) {
        const size_t sbi = static_cast<size_t>(bi);
        auto& vb = mtp_verify_batch_graph_buf_[sbi];
        if (in.host_verify_tokens != nullptr) {
            if (in.forward.ple_priors.size() != static_cast<size_t>(B)) {
                throw std::invalid_argument(
                    "Q4Engine::forward_decode_mtp_verify_batch_async: ple_priors size mismatch");
            }
            std::array<q4::PleTable::History, kMtpMaxBatchSize> dummy_next{};
            stage_ple_step_major_async(
                std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
                static_cast<size_t>(B), static_cast<size_t>(steps),
                in.forward.ple_priors,
                std::span<q4::PleTable::History>(dummy_next.data(), static_cast<size_t>(B)));
        }
        const EngineForwardInputs& src = in.forward;
        const bool pre_staged =
            (src.token_ids == vb.token_ids && src.positions == vb.positions &&
             src.positions_i32 == vb.positions_i32 && src.seq_ids == vb.seq_ids &&
             src.state_indices == vb.state_indices && src.cu_seqlens_q == vb.cu_seqlens_q &&
             src.seq_lens == vb.seq_lens && src.visible_blocks == vb.visible_blocks &&
             src.block_table == vb.block_table && src.has_initial_states == vb.has_initial_states &&
             in.draft_tokens == vb.draft_tokens && src.max_pages == graph_max_pages);
        if (!pre_staged) {
            mtp_stage_verify_graph_inputs_kernel<<<B, 256, 0, primary_stream_>>>(
                src.token_ids, src.positions, src.positions_i32, src.seq_ids,
                src.state_indices, src.cu_seqlens_q, src.seq_lens, src.visible_blocks,
                src.block_table, src.has_initial_states, in.draft_tokens,
                vb.token_ids, vb.positions, vb.positions_i32, vb.seq_ids,
                vb.state_indices, vb.cu_seqlens_q, vb.seq_lens, vb.visible_blocks,
                vb.block_table, vb.has_initial_states, vb.draft_tokens,
                B, M, K, src.max_pages, graph_max_pages);
            Q4_CHECK(cudaGetLastError());
        }
        if (active_b != mtp_verify_active_b_cached_) {
            *mtp_verify_active_b_host_ = static_cast<int32_t>(active_b);
            Q4_CHECK(cudaMemcpyAsync(mtp_verify_active_b_dev_, mtp_verify_active_b_host_,
                                     sizeof(int32_t), cudaMemcpyHostToDevice, primary_stream_));
            mtp_verify_active_b_cached_ = active_b;
        }
        Q4_CHECK(cudaGraphLaunch(mtp_verify_batch_graph_exec_[sbi], primary_stream_));
        Q4_CHECK(cudaMemcpyAsync(dst_host, mtp_verify_result_dev_,
                                 static_cast<size_t>(active_b) * sizeof(MtpVerifyDeviceOutput),
                                 cudaMemcpyDeviceToHost, primary_stream_));
        if (done_event != nullptr) {
            Q4_CHECK(cudaEventRecord(done_event, primary_stream_));
        }
        return;
    }

    // Eager async path (covers B=1, uncaptured buckets, variable K, and stochastic).
    EngineForwardInputs fwd = in.forward;
    if (in.host_verify_tokens != nullptr) {
        if (B == 1 && in.forward.ple_priors.empty()) {
            q4::PleTable::History dummy_next{};
            stage_ple_async(
                std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
                in.forward.ple_prior, dummy_next);
        } else {
            if (in.forward.ple_priors.size() != static_cast<size_t>(B)) {
                throw std::invalid_argument(
                    "Q4Engine::forward_decode_mtp_verify_batch_async: ple_priors size mismatch");
            }
            std::array<q4::PleTable::History, kMtpMaxBatchSize> dummy_next{};
            stage_ple_step_major_async(
                std::span<const int64_t>(in.host_verify_tokens, static_cast<size_t>(M)),
                static_cast<size_t>(B), static_cast<size_t>(steps),
                in.forward.ple_priors,
                std::span<q4::PleTable::History>(dummy_next.data(), static_cast<size_t>(B)));
        }
        fwd.host_tokens_for_ple = {};
    }

    const int seq_len_threads = 64;
    mtp_init_verify_seq_lens_kernel<<<(M + seq_len_threads - 1) / seq_len_threads,
                                      seq_len_threads, 0, primary_stream_>>>(
        fwd.seq_lens, mtp_verify_seq_lens_, B, steps);
    Q4_CHECK(cudaGetLastError());

    bool all_fast_topk = is_stochastic && (M <= 32);
    int max_active_k = 1;
    if (all_fast_topk) {
        for (int b = 0; b < active_b; ++b) {
            const float t = in.host_temperatures[b];
            const int32_t k = in.host_top_ks[b];
            if (t > 0.0f) {
                if (k <= 0 || k > 64) {
                    all_fast_topk = false;
                    break;
                }
                if (k > max_active_k) max_active_k = k;
            }
        }
    }

    auto eager_scope = arena_.scope();
    const int topk_k = all_fast_topk ? max_active_k : 0;
    float* topk_vals = all_fast_topk
        ? arena_.alloc<float>(static_cast<size_t>(M) * static_cast<size_t>(topk_k))
        : nullptr;
    int32_t* topk_ids = all_fast_topk
        ? arena_.alloc<int32_t>(static_cast<size_t>(M) * static_cast<size_t>(topk_k))
        : nullptr;
    q4::BF16* logits = (is_stochastic && !all_fast_topk)
        ? arena_.alloc<q4::BF16>(static_cast<size_t>(M) * kVocab)
        : nullptr;

    EngineForwardOutputs fout{};
    fout.out_token_ids = is_stochastic ? nullptr : mtp_verify_out_tokens_;
    fout.out_logits = logits;
    fout.out_topk_vals = topk_vals;
    fout.out_topk_ids = topk_ids;
    fout.topk_k = topk_k;
    fout.out_multi_hidden = mtp_last_multi_hidden_buf_;
    fout.all_token_outputs = true;

    run_forward_impl(fwd, fout, /*is_decode=*/true, /*in_graph_capture=*/false, snap_base);

    if (all_fast_topk) {
        bool needs_radix = false;
        stage_stochastic_sampling_params(active_b, K, in.host_temperatures, in.host_top_ks,
                                         in.host_top_ps, in.host_u_accept, in.host_u_sample,
                                         needs_radix);
        launch_mtp_verify_stochastic_from_topk_f32(
            topk_vals, topk_ids, in.draft_tokens,
            samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
            samp_u_accept_dev_, samp_u_sample_dev_,
            mtp_verify_result_dev_, active_b, K, topk_k, static_cast<int>(kVocab),
            primary_stream_, B);
    } else if (is_stochastic) {
        bool needs_radix = false;
        stage_stochastic_sampling_params(active_b, K, in.host_temperatures, in.host_top_ks,
                                         in.host_top_ps, in.host_u_accept, in.host_u_sample,
                                         needs_radix);
        const size_t samp_rows = static_cast<size_t>(active_b) * static_cast<size_t>(steps);
        const size_t samp_ws_bytes =
            estimate_batched_sampler_workspace_bytes(samp_rows, kVocab, needs_radix);
        void* samp_ws = arena_.alloc_bytes(samp_ws_bytes, kArenaAlignment);
        launch_mtp_verify_stochastic_bf16(
            logits, in.draft_tokens,
            samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
            samp_u_accept_dev_, samp_u_sample_dev_,
            mtp_verify_result_dev_, active_b, K, static_cast<int>(kVocab),
            samp_ws, samp_ws_bytes, primary_stream_, B, needs_radix);
    } else {
        MtpVerifyParams vp{};
        vp.batch_size = B;
        vp.draft_len = K;
        vp.vocab_size = static_cast<int>(kVocab);
        vp.greedy = true;
        vp.draft_tokens = in.draft_tokens;
        vp.target_tokens = mtp_verify_out_tokens_;
        vp.bonus_tokens =
            mtp_verify_out_tokens_ + static_cast<size_t>(K) * static_cast<size_t>(B);
        vp.target_stride = (B > 1) ? B : 0;
        vp.out_results = mtp_verify_result_dev_;
        launch_mtp_batch_greedy(vp, cfg_.mtp_sync_greedy, active_b, nullptr, primary_stream_);
    }

    launch_mtp_verify_rollback_impl(
        fwd.state_indices,
        /*active_batch_size_dev=*/nullptr,
        active_b,
        K,
        snap_base,
        static_cast<int>(snap_stride));

    Q4_CHECK(cudaMemcpyAsync(dst_host, mtp_verify_result_dev_,
                             static_cast<size_t>(active_b) * sizeof(MtpVerifyDeviceOutput),
                             cudaMemcpyDeviceToHost, primary_stream_));
    if (done_event != nullptr) {
        Q4_CHECK(cudaEventRecord(done_event, primary_stream_));
    }
}

Q4Engine::MtpVerifyBatchStepResult Q4Engine::collect_mtp_verify_batch_result(
    const MtpVerifyBatchStepInputs& in,
    const MtpVerifyDeviceOutput* host_dev_out) const {
    const int B = in.forward.num_seqs;
    const int K = in.draft_len;
    const int active_b = (in.active_batch_size > 0) ? in.active_batch_size : B;
    const MtpVerifyDeviceOutput* dev_out =
        (host_dev_out != nullptr) ? host_dev_out : mtp_verify_result_host_;
    if (dev_out == nullptr) {
        throw std::runtime_error(
            "Q4Engine::collect_mtp_verify_batch_result: null host verify output");
    }

    MtpVerifyBatchStepResult result{};
    result.batch_size = active_b;
    result.accepted_multi_hidden = mtp_last_multi_hidden_buf_;

    for (int b = 0; b < active_b; ++b) {
        const auto& dvo = dev_out[static_cast<size_t>(b)];
        if (dvo.accepted < 0 || dvo.accepted > K) {
            throw std::runtime_error(
                "Q4Engine::collect_mtp_verify_batch_result: invalid accepted count");
        }
        if (!in.forward.next_ple_priors.empty() && in.host_verify_tokens != nullptr) {
            q4::PleTable::History prior = in.forward.ple_priors[static_cast<size_t>(b)];
            const size_t n_commit = static_cast<size_t>(dvo.accepted) + 1u;
            for (size_t i = 0; i < n_commit; ++i) {
                prior[0] = prior[1];
                prior[1] = in.host_verify_tokens[i * static_cast<size_t>(B) + static_cast<size_t>(b)];
            }
            in.forward.next_ple_priors[static_cast<size_t>(b)] = prior;
        }
        auto& lane_res = result.lanes[static_cast<size_t>(b)];
        lane_res.drafted = dvo.drafted;
        lane_res.accepted = dvo.accepted;
        lane_res.rejected = dvo.rejected;
        lane_res.emitted_token = dvo.emitted_token;
        for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
            lane_res.committed_tokens[i] = dvo.committed_tokens[i];
        }
        lane_res.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
    }
    return result;
}

Q4Engine::MixedMtpStepResult Q4Engine::forward_mixed_mtp(const MixedMtpStepInputs& in,
                                                         int32_t* out_prefill_token_ids) {
    if (!mtp_enabled()) {
        throw std::runtime_error("Q4Engine::forward_mixed_mtp called with mtp_depth == 0");
    }
    std::string err;
    if (!validate_mixed_forward_inputs(in.forward, &err)) {
        throw std::invalid_argument(err);
    }
    const int K = in.draft_len;
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    if (K < 1 || K > configured_k) {
        throw std::invalid_argument(
            "Q4Engine::forward_mixed_mtp: draft_len must be in [1, configured mtp_depth]");
    }
    const int steps = K + 1;
    if (in.forward.decode_mtp_tokens_per_seq != steps) {
        throw std::invalid_argument(
            "Q4Engine::forward_mixed_mtp: forward.decode_mtp_tokens_per_seq must equal draft_len + 1");
    }
    const int B_d = in.forward.num_decode_seqs;
    if (B_d < 1 || B_d > static_cast<int>(mtp_max_batch_size())) {
        throw std::invalid_argument(
            "Q4Engine::forward_mixed_mtp: num_decode_seqs out of [1, max_mtp_batch]");
    }
    const int M_d = B_d * steps;
    if (in.forward.num_emit_seqs < M_d || in.forward.emit_token_indices == nullptr) {
        throw std::invalid_argument(
            "Q4Engine::forward_mixed_mtp: num_emit_seqs must be >= B_d * (K + 1) with non-null emit_token_indices");
    }
    if (in.draft_tokens == nullptr) {
        throw std::invalid_argument("Q4Engine::forward_mixed_mtp: null draft_tokens");
    }
    const int E = in.forward.num_emit_seqs;
    const int num_pf_emit = E - M_d;
    if (num_pf_emit > 0 && out_prefill_token_ids == nullptr) {
        throw std::invalid_argument(
            "Q4Engine::forward_mixed_mtp: non-null out_prefill_token_ids required when prefill emits tokens");
    }
    const bool is_stochastic = !in.forward.sampling.greedy;
    if (is_stochastic) {
        if (in.host_decode_temperatures == nullptr || in.host_decode_top_ks == nullptr ||
            in.host_decode_top_ps == nullptr || in.host_decode_u_accept == nullptr ||
            in.host_decode_u_sample == nullptr) {
            throw std::invalid_argument(
                "Q4Engine::forward_mixed_mtp: missing decode stochastic sampling params");
        }
        if (num_pf_emit > 0 &&
            (in.host_prefill_temperatures == nullptr || in.host_prefill_top_ks == nullptr ||
             in.host_prefill_top_ps == nullptr || in.host_prefill_u_sample == nullptr)) {
            throw std::invalid_argument(
                "Q4Engine::forward_mixed_mtp: missing prefill stochastic sampling params");
        }
    }

    const int snap_base = static_cast<int>(cfg_.max_resident_states);
    const int snap_stride = static_cast<int>(mtp_snapshot_stride());
    auto scope = arena_.scope();

    bool use_fused_topk = is_stochastic && (E <= 32);
    int max_active_k = 1;
    if (use_fused_topk) {
        for (int b = 0; b < B_d; ++b) {
            if (in.host_decode_temperatures[b] > 0.0f) {
                const int tk = in.host_decode_top_ks[b];
                if (tk <= 0 || tk > 64) {
                    use_fused_topk = false;
                    break;
                }
                if (tk > max_active_k) max_active_k = tk;
            }
        }
    }
    if (use_fused_topk && num_pf_emit > 0) {
        for (int i = 0; i < num_pf_emit; ++i) {
            if (in.host_prefill_temperatures[i] > 0.0f) {
                const int tk = in.host_prefill_top_ks[i];
                if (tk <= 0 || tk > 64) {
                    use_fused_topk = false;
                    break;
                }
                if (tk > max_active_k) max_active_k = tk;
            }
        }
    }

    EngineForwardInputs fwd = in.forward;
    EngineForwardOutputs fout{};
    fout.out_multi_hidden = mtp_last_multi_hidden_buf_;

    int32_t* emit_toks_dev = nullptr;
    float* topk_vals = nullptr;
    int32_t* topk_ids = nullptr;
    q4::BF16* logits = nullptr;

    if (!is_stochastic) {
        fwd.sampling.greedy = true;
        fwd.sampling.temperature = 0.0f;
        emit_toks_dev = arena_.alloc<int32_t>(static_cast<size_t>(E));
        fout.out_token_ids = emit_toks_dev;
    } else if (use_fused_topk) {
        fwd.sampling.greedy = false;
        fwd.sampling.temperature = 1.0f;
        topk_vals = arena_.alloc<float>(static_cast<size_t>(E) * static_cast<size_t>(max_active_k));
        topk_ids = arena_.alloc<int32_t>(static_cast<size_t>(E) * static_cast<size_t>(max_active_k));
        fout.out_topk_vals = topk_vals;
        fout.out_topk_ids = topk_ids;
        fout.topk_k = max_active_k;
    } else {
        fwd.sampling.greedy = false;
        fwd.sampling.temperature = 1.0f;
        logits = arena_.alloc<q4::BF16>(static_cast<size_t>(E) * kVocab);
        fout.out_logits = logits;
    }

    // 1. 统一的混合批（预填充+解码）多步投机 40 层前向计算（含解码状态快照）。
    run_forward_impl(fwd, fout, /*is_decode=*/false, /*in_graph_capture=*/false, snap_base);

    // 2. Verify decode lanes [0..B_d-1] and sample any last-chunk prefill rows [M_d..E-1].
    if (!is_stochastic) {
        MtpVerifyParams vp{};
        vp.batch_size = B_d;
        vp.draft_len = K;
        vp.vocab_size = static_cast<int>(kVocab);
        vp.greedy = true;
        vp.draft_tokens = in.draft_tokens;
        vp.target_tokens = emit_toks_dev;
        vp.bonus_tokens = emit_toks_dev + static_cast<size_t>(K) * static_cast<size_t>(B_d);
        vp.target_stride = (B_d > 1) ? B_d : 0;
        vp.out_results = mtp_verify_result_dev_;
        mtp_verify_drafts(vp, primary_stream_);

        if (num_pf_emit > 0) {
            Q4_CHECK(cudaMemcpyAsync(out_prefill_token_ids, emit_toks_dev + M_d,
                                     static_cast<size_t>(num_pf_emit) * sizeof(int32_t),
                                     cudaMemcpyDeviceToDevice, primary_stream_));
        }
    } else {
        bool dec_needs_radix = false;
        stage_stochastic_sampling_params(B_d, K, in.host_decode_temperatures, in.host_decode_top_ks,
                                         in.host_decode_top_ps, in.host_decode_u_accept,
                                         in.host_decode_u_sample, dec_needs_radix);
        if (use_fused_topk) {
            launch_mtp_verify_stochastic_from_topk_f32(
                topk_vals, topk_ids, in.draft_tokens,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_,
                mtp_verify_result_dev_, B_d, K, max_active_k, static_cast<int>(kVocab),
                primary_stream_, B_d);
        } else {
            const size_t samp_ws_bytes =
                estimate_batched_sampler_workspace_bytes(static_cast<size_t>(M_d), kVocab, dec_needs_radix);
            void* samp_ws = arena_.alloc_bytes(samp_ws_bytes, kArenaAlignment);
            launch_mtp_verify_stochastic_bf16(
                logits, in.draft_tokens,
                samp_temps_dev_, samp_top_ks_dev_, samp_top_ps_dev_,
                samp_u_accept_dev_, samp_u_sample_dev_,
                mtp_verify_result_dev_, B_d, K, static_cast<int>(kVocab),
                samp_ws, samp_ws_bytes, primary_stream_, B_d, dec_needs_radix);
        }

        if (num_pf_emit > 0) {
            // Stage prefill sampling params into disjoint scratch-pool buffers (zero race with samp_param_slab_host_).
            float* pf_temps = arena_.alloc<float>(static_cast<size_t>(num_pf_emit));
            int32_t* pf_top_ks = arena_.alloc<int32_t>(static_cast<size_t>(num_pf_emit));
            float* pf_top_ps = arena_.alloc<float>(static_cast<size_t>(num_pf_emit));
            double* pf_us = arena_.alloc<double>(static_cast<size_t>(num_pf_emit));
            Q4_CHECK(cudaMemcpyAsync(pf_temps, in.host_prefill_temperatures,
                                     static_cast<size_t>(num_pf_emit) * sizeof(float),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(pf_top_ks, in.host_prefill_top_ks,
                                     static_cast<size_t>(num_pf_emit) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(pf_top_ps, in.host_prefill_top_ps,
                                     static_cast<size_t>(num_pf_emit) * sizeof(float),
                                     cudaMemcpyHostToDevice, primary_stream_));
            Q4_CHECK(cudaMemcpyAsync(pf_us, in.host_prefill_u_sample,
                                     static_cast<size_t>(num_pf_emit) * sizeof(double),
                                     cudaMemcpyHostToDevice, primary_stream_));
            if (use_fused_topk) {
                launch_sample_from_topk_f32_batched(
                    topk_vals + static_cast<size_t>(M_d) * static_cast<size_t>(max_active_k),
                    topk_ids + static_cast<size_t>(M_d) * static_cast<size_t>(max_active_k),
                    out_prefill_token_ids,
                    pf_temps, pf_top_ks, pf_top_ps, pf_us,
                    num_pf_emit, max_active_k, static_cast<int>(kVocab), primary_stream_);
            } else {
                bool pf_needs_radix = false;
                for (int i = 0; i < num_pf_emit; ++i) {
                    if (in.host_prefill_temperatures[i] > 0.0f &&
                        (in.host_prefill_top_ks[i] <= 0 || in.host_prefill_top_ks[i] > 64)) {
                        pf_needs_radix = true;
                        break;
                    }
                }
                const size_t pf_ws_bytes =
                    estimate_batched_sampler_workspace_bytes(static_cast<size_t>(num_pf_emit), kVocab, pf_needs_radix);
                void* pf_ws = arena_.alloc_bytes(pf_ws_bytes, kArenaAlignment);
                launch_sample_bf16_batched(
                    logits + static_cast<size_t>(M_d) * kVocab,
                    out_prefill_token_ids,
                    pf_temps, pf_top_ks, pf_top_ps, pf_us,
                    num_pf_emit, static_cast<int>(kVocab),
                    pf_ws, pf_ws_bytes, primary_stream_, pf_needs_radix);
            }
        }
    }

    // 3. GPU-driven selective rollback ONLY on decode lanes [0..B_d-1] (prefill slots untouched).
    launch_mtp_verify_rollback_impl(
        fwd.state_indices,
        /*active_batch_size_dev=*/nullptr,
        B_d,
        K,
        snap_base,
        snap_stride);

    Q4_CHECK(cudaMemcpyAsync(mtp_verify_result_host_, mtp_verify_result_dev_,
                             static_cast<size_t>(B_d) * sizeof(MtpVerifyDeviceOutput),
                             cudaMemcpyDeviceToHost, primary_stream_));
    Q4_CHECK(cudaStreamSynchronize(primary_stream_));

    MixedMtpStepResult res{};
    res.num_prefill_emitted = num_pf_emit;
    res.out_multi_hidden = mtp_last_multi_hidden_buf_;
    res.decode_verify.batch_size = B_d;
    res.decode_verify.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
    for (int b = 0; b < B_d; ++b) {
        const auto& dvo = mtp_verify_result_host_[static_cast<size_t>(b)];
        if (dvo.accepted < 0 || dvo.accepted > K) {
            throw std::runtime_error(
                "Q4Engine::forward_mixed_mtp: invalid decode accepted count");
        }
        auto& lane = res.decode_verify.lanes[static_cast<size_t>(b)];
        lane.drafted = dvo.drafted;
        lane.accepted = dvo.accepted;
        lane.rejected = dvo.rejected;
        lane.emitted_token = dvo.emitted_token;
        for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
            lane.committed_tokens[i] = dvo.committed_tokens[i];
        }
        lane.accepted_multi_hidden = mtp_last_multi_hidden_buf_;
    }
    return res;
}

} // namespace q4::engine

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
