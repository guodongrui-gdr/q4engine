#pragma once

// SM120 Paged GQA Decode / Speculative Verify & DFlash2 Bidirectional-Block Attention.
// Included by native/engine/ops/paged_gqa_decode.cu at file scope.
// Target: NVIDIA RTX PRO 6000 Blackwell (SM120, 188 SMs, 128 MiB L2, CUDA 13.0).
// SASS Red Lines: STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.

#include "engine/ops/paged_gqa_attn_common.cuh"

namespace q4::engine::gqa_decode_detail {

using BF16 = gqa_detail::BF16;
using Word = gqa_detail::Word;

// ============================================================================
// Register / Swizzle / NVFP4 Device Helpers (0 local arrays, 0 spills)
// ============================================================================
__device__ __forceinline__ Word pack_bf16x2_u32(float a, float b) {
    return gqa_detail::pack_pair<false>(a, b);
}

// Swizzle an 8-BF16 (16-byte) chunk index within a 128-BF16 row to eliminate SMEM bank conflicts
// on uint4 writes and all ldmatrix.m8n8.x4 / ldmatrix.m8n8.x4.trans reads.
__device__ __forceinline__ int swizzle_col8(int row, int col8) {
    return ((col8 >> 3) ^ (row & 7)) << 3;
}

// Dequantize 4 NVFP4 nibbles (packed in low 16 bits of pk2) + 1 FP8 E4M3FN scale into 4 floats.
// Bit-exact parity with gqa_detail::dequant_nvfp4_16_to_bf16; zero LUT / local memory.
__device__ __forceinline__ void dequant_nvfp4_4_to_f32(
    uint16_t pk2, uint8_t sf_b, float& f0, float& f1, float& f2, float& f3) {
    constexpr uint32_t kBias = 0x7E807E80u; // 2^126 in BF16x2
    uint32_t r0, r1, r2, r3;
    gqa_detail::unpack_nvfp4_u32_raw(static_cast<uint32_t>(pk2), r0, r1, r2, r3);
    (void)r2;
    (void)r3;
    uint32_t sf2_u = gqa_detail::e4m3fn_to_bf16x2_u32_dev(sf_b);
    if ((sf_b & 0x7Fu) < 0x48u) {
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(sf2_u) : "r"(sf2_u), "r"(kBias));
    } else {
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r0) : "r"(r0), "r"(kBias));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r1) : "r"(r1), "r"(kBias));
    }
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r0) : "r"(r0), "r"(sf2_u));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r1) : "r"(r1), "r"(sf2_u));
    const float2 p01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0));
    const float2 p23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1));
    f0 = p01.x;
    f1 = p01.y;
    f2 = p23.x;
    f3 = p23.y;
}

// Fast power-of-2 modulo / page-index helpers (fall back cleanly for arbitrary non-pow2 sizes).
struct FastDivMod {
    int32_t divisor;
    int32_t shift;
    int32_t mask; // >= 0 when divisor is a power of 2

    __device__ __forceinline__ explicit FastDivMod(int32_t d) {
        divisor = (d > 0) ? d : 1;
        const bool is_pow2 = (divisor & (divisor - 1)) == 0;
        shift = is_pow2 ? (__ffs(divisor) - 1) : 0;
        mask = is_pow2 ? (divisor - 1) : -1;
    }

    __device__ __forceinline__ int32_t mod(int32_t x) const {
        return (mask >= 0) ? (x & mask) : (x % divisor);
    }

    __device__ __forceinline__ void divmod(int32_t x, int32_t& q, int32_t& r) const {
        if (mask >= 0) {
            q = x >> shift;
            r = x & mask;
        } else {
            q = x / divisor;
            r = x - q * divisor;
        }
    }
};

__device__ __forceinline__ void resolve_swa_kv_ptrs(
    const SwaRingKvView& swa_kv,
    const FastDivMod& dm,
    int32_t slot,
    int32_t pos,
    int32_t kvh,
    const BF16*& k_ptr,
    const BF16*& v_ptr) {
    const int32_t ring_pos = dm.mod(pos);
    const int64_t off = static_cast<int64_t>(slot) * swa_kv.slot_stride_elems +
                        static_cast<int64_t>(swa_kv.layer_idx) * swa_kv.layer_stride_elems +
                        static_cast<int64_t>(ring_pos) * swa_kv.token_stride_elems +
                        static_cast<int64_t>(kvh) * swa_kv.head_stride_elems;
    k_ptr = static_cast<const BF16*>(swa_kv.k_base) + off;
    v_ptr = static_cast<const BF16*>(swa_kv.v_base) + off;
}

__device__ __forceinline__ void resolve_bf16_kv_ptrs(
    GqaKvMode kv_mode,
    const SwaRingKvView& swa_kv,
    const PagedBf16KvView& paged_kv,
    const FastDivMod& dm,
    int32_t slot,
    int32_t pos,
    int32_t kvh,
    const BF16*& k_ptr,
    const BF16*& v_ptr) {
    if (kv_mode == GqaKvMode::LocalSwaBf16) {
        resolve_swa_kv_ptrs(swa_kv, dm, slot, pos, kvh, k_ptr, v_ptr);
    } else {
        int32_t logical_page = 0;
        int32_t page_off = 0;
        dm.divmod(pos, logical_page, page_off);
        const int32_t phys_page =
            __ldg(&paged_kv.page_table[static_cast<int64_t>(slot) * paged_kv.max_pages_per_seq +
                                       logical_page]);
        const int64_t off = static_cast<int64_t>(phys_page) * paged_kv.page_stride_elems +
                            static_cast<int64_t>(paged_kv.layer_idx) * paged_kv.layer_stride_elems +
                            static_cast<int64_t>(page_off) * paged_kv.token_stride_elems +
                            static_cast<int64_t>(kvh) * paged_kv.head_stride_elems;
        k_ptr = static_cast<const BF16*>(paged_kv.k_base) + off;
        v_ptr = static_cast<const BF16*>(paged_kv.v_base) + off;
    }
}

__device__ __forceinline__ const uint8_t* resolve_nvfp4_entry_ptr(
    const PagedNvfp4KvView& nvfp4_kv,
    const FastDivMod& dm,
    int32_t slot,
    int32_t pos,
    int32_t kvh) {
    int32_t logical_page = 0;
    int32_t page_off = 0;
    dm.divmod(pos, logical_page, page_off);
    const int32_t phys_page =
        __ldg(&nvfp4_kv.page_table[static_cast<int64_t>(slot) * nvfp4_kv.max_pages_per_seq +
                                   logical_page]);
    const int64_t off = static_cast<int64_t>(phys_page) * nvfp4_kv.page_stride_bytes +
                        static_cast<int64_t>(nvfp4_kv.layer_idx) * nvfp4_kv.layer_stride_bytes +
                        static_cast<int64_t>(page_off) * nvfp4_kv.token_stride_bytes +
                        static_cast<int64_t>(kvh) * nvfp4_kv.head_stride_bytes;
    return nvfp4_kv.kv_base + off;
}

// Shared 4-warp SMEM online-softmax merge for general/dynamic decode & DFlash2 kernels.
template <bool kSplitK, bool kStaticHeadDim, int kStaticD>
__device__ __forceinline__ void merge_warp4_smem_outputs(
    const float* s_m,
    const float* s_l,
    const float* s_o,
    int head_dim,
    int tid,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    int64_t ml_idx,
    BF16* out_row,
    const BF16* gate_row,
    GqaGateActivation gate_act,
    bool pdl_trigger,
    const BF16* attn_sinks = nullptr,
    int qh = 0) {
    const float m0 = s_m[0], m1 = s_m[1], m2 = s_m[2], m3 = s_m[3];
    const float l0 = s_l[0], l1 = s_l[1], l2 = s_l[2], l3 = s_l[3];
    const float m_max = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    const float w0 =
        (l0 > 0.0f && m_max != -INFINITY) ? gqa_detail::ex2_approx_ftz_f32(m0 - m_max) : 0.0f;
    const float w1 =
        (l1 > 0.0f && m_max != -INFINITY) ? gqa_detail::ex2_approx_ftz_f32(m1 - m_max) : 0.0f;
    const float w2 =
        (l2 > 0.0f && m_max != -INFINITY) ? gqa_detail::ex2_approx_ftz_f32(m2 - m_max) : 0.0f;
    const float w3 =
        (l3 > 0.0f && m_max != -INFINITY) ? gqa_detail::ex2_approx_ftz_f32(m3 - m_max) : 0.0f;
    const float l_sum = (l0 * w0 + l1 * w1) + (l2 * w2 + l3 * w3);

    const int dim = kStaticHeadDim ? kStaticD : head_dim;
    if constexpr (kSplitK) {
        (void)attn_sinks;
        (void)qh;
        if (tid == 0) {
            partial_m[ml_idx] = m_max;
            partial_l[ml_idx] = l_sum;
        }
        for (int d = tid; d < dim; d += 128) {
            partial_o[ml_idx * dim + d] =
                (s_o[d] * w0 + s_o[dim + d] * w1) +
                (s_o[2 * dim + d] * w2 + s_o[3 * dim + d] * w3);
        }
    } else {
        float inv_l = 0.0f;
        if (l_sum > 0.0f) {
            if (attn_sinks != nullptr) {
                const float sink_log2 = __bfloat162float(attn_sinks[qh]) * gqa_detail::kLog2E;
                const float m_final = fmaxf(m_max, sink_log2);
                const float w_kv = gqa_detail::ex2_approx_ftz_f32(m_max - m_final);
                const float w_sink = gqa_detail::ex2_approx_ftz_f32(sink_log2 - m_final);
                const float l_final = fmaf(l_sum, w_kv, w_sink);
                inv_l = w_kv * gqa_detail::fast_rcp_pos_f32(l_final);
            } else {
                inv_l = gqa_detail::fast_rcp_pos_f32(l_sum);
            }
        }
        const bool use_gate = (gate_row != nullptr) && (gate_act != GqaGateActivation::None);
        if constexpr (kStaticHeadDim && kStaticD <= 128) {
            BF16 out_val = __float2bfloat16_rn(0.0f);
            if (tid < kStaticD) {
                float acc = ((s_o[tid] * w0 + s_o[kStaticD + tid] * w1) +
                             (s_o[2 * kStaticD + tid] * w2 + s_o[3 * kStaticD + tid] * w3)) *
                            inv_l;
                if (use_gate) {
                    acc *= gqa_detail::apply_gate_act_dev(__bfloat162float(gate_row[tid]), gate_act);
                }
                out_val = __float2bfloat16_rn(acc);
            }
            if (pdl_trigger) {
                gqa_detail::pdl_trigger_launch();
            }
            if (tid < kStaticD) {
                out_row[tid] = out_val;
            }
        } else if constexpr (kStaticHeadDim && kStaticD == 256) {
            float acc0 = ((s_o[tid] * w0 + s_o[256 + tid] * w1) +
                          (s_o[512 + tid] * w2 + s_o[768 + tid] * w3)) * inv_l;
            float acc1 = ((s_o[tid + 128] * w0 + s_o[256 + tid + 128] * w1) +
                          (s_o[512 + tid + 128] * w2 + s_o[768 + tid + 128] * w3)) * inv_l;
            if (use_gate) {
                acc0 *= gqa_detail::apply_gate_act_dev(__bfloat162float(gate_row[tid]), gate_act);
                acc1 *= gqa_detail::apply_gate_act_dev(
                    __bfloat162float(gate_row[tid + 128]), gate_act);
            }
            if (pdl_trigger) {
                gqa_detail::pdl_trigger_launch();
            }
            out_row[tid] = __float2bfloat16_rn(acc0);
            out_row[tid + 128] = __float2bfloat16_rn(acc1);
        } else {
            if (pdl_trigger) {
                gqa_detail::pdl_trigger_launch();
            }
            for (int d = tid; d < dim; d += 128) {
                float acc = ((s_o[d] * w0 + s_o[dim + d] * w1) +
                             (s_o[2 * dim + d] * w2 + s_o[3 * dim + d] * w3)) * inv_l;
                if (use_gate) {
                    acc *= gqa_detail::apply_gate_act_dev(__bfloat162float(gate_row[d]), gate_act);
                }
                out_row[d] = __float2bfloat16_rn(acc);
            }
        }
    }
}

// ============================================================================
// Reusable Tensor Core 16x16 Attention Tile Step (head_dim == 128)
// Computes:
//   S[16, 16] = Q_smem[q_row_base..+15, 0..127] @ K_smem[kv_row_base..+15, 0..127]^T
//   Online FP32 softmax with mask (col < valid_cols, and optional per-row lower bound)
//   -> P_bf16[16, 16] in registers (0 SMEM round-trip!)
//   Rescale O_acc[16, 128] + accumulate P @ V_smem[kv_row_base..+15, 0..127]
// ============================================================================
template <bool kCheckLowerBound>
__device__ __forceinline__ void tc_attn_step_16x16_d128(
    const BF16 (*q_smem)[128],
    const BF16 (*k_smem)[128],
    const BF16 (*v_smem)[128],
    int q_row_base,
    int kv_row_base,
    int valid_cols, // number of valid columns in [0, 16]
    int32_t tok_base,
    int32_t min_k_lo,
    int32_t min_k_hi,
    int lane,
    float scale_log2,
    float& m_lo,
    float& m_hi,
    float& l_lo,
    float& l_hi,
    float o[16][4]) {
    const int tid_in_grp = lane & 3;

    // Precompute ldmatrix row/col coordinates for this lane.
    const int q_r = q_row_base + (lane & 7) + ((lane & 8) ? 8 : 0);
    const int q_c_off = (lane & 16) ? 8 : 0;

    const int k_r = kv_row_base + (lane & 7) + ((lane & 16) ? 8 : 0);
    const int k_c_off = (lane & 8) ? 8 : 0;

    const int v_r = kv_row_base + (lane & 7) + ((lane & 8) ? 8 : 0);
    const int v_c_off = (lane & 16) ? 8 : 0;

    // 1. S[16, 16] = Q[16, 128] @ K[16, 128]^T via 8 x 2 mma_m16n8k16_bf16_f32
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k_base = ks * 16;
        Word qa0, qa1, qa2, qa3;
        gqa_detail::ldmatrix_x4_b16(
            qa0, qa1, qa2, qa3, &q_smem[q_r][swizzle_col8(q_r, k_base + q_c_off)]);

        Word kb0_0, kb1_0, kb0_1, kb1_1;
        gqa_detail::ldmatrix_x4_b16(
            kb0_0, kb1_0, kb0_1, kb1_1, &k_smem[k_r][swizzle_col8(k_r, k_base + k_c_off)]);

        gqa_detail::mma_m16n8k16_bf16_f32(s0, s1, s2, s3, qa0, qa1, qa2, qa3, kb0_0, kb1_0);
        gqa_detail::mma_m16n8k16_bf16_f32(s4, s5, s6, s7, qa0, qa1, qa2, qa3, kb0_1, kb1_1);
    }

    // 2. Apply scale & column / per-row sliding-window mask
    const int c0 = 2 * tid_in_grp;
    const int c1 = c0 + 1;
    const int c4 = 8 + c0;
    const int c5 = c4 + 1;

    if constexpr (kCheckLowerBound) {
        const int32_t kp0 = tok_base + c0;
        const int32_t kp1 = tok_base + c1;
        const int32_t kp4 = tok_base + c4;
        const int32_t kp5 = tok_base + c5;
        s0 = (c0 < valid_cols && kp0 >= min_k_lo) ? (s0 * scale_log2) : -INFINITY;
        s1 = (c1 < valid_cols && kp1 >= min_k_lo) ? (s1 * scale_log2) : -INFINITY;
        s2 = (c0 < valid_cols && kp0 >= min_k_hi) ? (s2 * scale_log2) : -INFINITY;
        s3 = (c1 < valid_cols && kp1 >= min_k_hi) ? (s3 * scale_log2) : -INFINITY;
        s4 = (c4 < valid_cols && kp4 >= min_k_lo) ? (s4 * scale_log2) : -INFINITY;
        s5 = (c5 < valid_cols && kp5 >= min_k_lo) ? (s5 * scale_log2) : -INFINITY;
        s6 = (c4 < valid_cols && kp4 >= min_k_hi) ? (s6 * scale_log2) : -INFINITY;
        s7 = (c5 < valid_cols && kp5 >= min_k_hi) ? (s7 * scale_log2) : -INFINITY;
    } else {
        (void)tok_base;
        (void)min_k_lo;
        (void)min_k_hi;
        s0 = (c0 < valid_cols) ? (s0 * scale_log2) : -INFINITY;
        s1 = (c1 < valid_cols) ? (s1 * scale_log2) : -INFINITY;
        s2 = (c0 < valid_cols) ? (s2 * scale_log2) : -INFINITY;
        s3 = (c1 < valid_cols) ? (s3 * scale_log2) : -INFINITY;
        s4 = (c4 < valid_cols) ? (s4 * scale_log2) : -INFINITY;
        s5 = (c5 < valid_cols) ? (s5 * scale_log2) : -INFINITY;
        s6 = (c4 < valid_cols) ? (s6 * scale_log2) : -INFINITY;
        s7 = (c5 < valid_cols) ? (s7 * scale_log2) : -INFINITY;
    }

    // 3. Online FP32 softmax across the 4 lanes of each row group (only 2 XOR shuffles!)
    float m_tile_lo = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
    m_tile_lo = fmaxf(m_tile_lo, __shfl_xor_sync(0xffffffffu, m_tile_lo, 1));
    m_tile_lo = fmaxf(m_tile_lo, __shfl_xor_sync(0xffffffffu, m_tile_lo, 2));

    float m_tile_hi = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
    m_tile_hi = fmaxf(m_tile_hi, __shfl_xor_sync(0xffffffffu, m_tile_hi, 1));
    m_tile_hi = fmaxf(m_tile_hi, __shfl_xor_sync(0xffffffffu, m_tile_hi, 2));

    const float m_new_lo = fmaxf(m_lo, m_tile_lo);
    const float m_new_hi = fmaxf(m_hi, m_tile_hi);

    const float alpha_lo = (m_lo == -INFINITY)
        ? 0.0f
        : ((m_new_lo == m_lo) ? 1.0f : gqa_detail::ex2_approx_ftz_f32(m_lo - m_new_lo));
    const float alpha_hi = (m_hi == -INFINITY)
        ? 0.0f
        : ((m_new_hi == m_hi) ? 1.0f : gqa_detail::ex2_approx_ftz_f32(m_hi - m_new_hi));

    const float p0 = (s0 == -INFINITY) ? 0.0f : gqa_detail::ex2_approx_ftz_f32(s0 - m_new_lo);
    const float p1 = (s1 == -INFINITY) ? 0.0f : gqa_detail::ex2_approx_ftz_f32(s1 - m_new_lo);
    const float p2 = (s2 == -INFINITY) ? 0.0f : gqa_detail::ex2_approx_ftz_f32(s2 - m_new_hi);
    const float p3 = (s3 == -INFINITY) ? 0.0f : gqa_detail::ex2_approx_ftz_f32(s3 - m_new_hi);
    const float p4 = (s4 == -INFINITY) ? 0.0f : gqa_detail::ex2_approx_ftz_f32(s4 - m_new_lo);
    const float p5 = (s5 == -INFINITY) ? 0.0f : gqa_detail::ex2_approx_ftz_f32(s5 - m_new_lo);
    const float p6 = (s6 == -INFINITY) ? 0.0f : gqa_detail::ex2_approx_ftz_f32(s6 - m_new_hi);
    const float p7 = (s7 == -INFINITY) ? 0.0f : gqa_detail::ex2_approx_ftz_f32(s7 - m_new_hi);

    float l_tile_lo = (p0 + p1) + (p4 + p5);
    l_tile_lo += __shfl_xor_sync(0xffffffffu, l_tile_lo, 1);
    l_tile_lo += __shfl_xor_sync(0xffffffffu, l_tile_lo, 2);

    float l_tile_hi = (p2 + p3) + (p6 + p7);
    l_tile_hi += __shfl_xor_sync(0xffffffffu, l_tile_hi, 1);
    l_tile_hi += __shfl_xor_sync(0xffffffffu, l_tile_hi, 2);

    l_lo = l_lo * alpha_lo + l_tile_lo;
    l_hi = l_hi * alpha_hi + l_tile_hi;
    m_lo = m_new_lo;
    m_hi = m_new_hi;

    // 4. Rescale running O accumulators
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        o[t][0] *= alpha_lo;
        o[t][1] *= alpha_lo;
        o[t][2] *= alpha_hi;
        o[t][3] *= alpha_hi;
    }

    // 5. Pack P directly into m16n8k16 operand A registers (0 SMEM round-trip, 0 shuffles!)
    const Word pa0 = pack_bf16x2_u32(p0, p1);
    const Word pa1 = pack_bf16x2_u32(p2, p3);
    const Word pa2 = pack_bf16x2_u32(p4, p5);
    const Word pa3 = pack_bf16x2_u32(p6, p7);

    // 6. O[16, 128] += P[16, 16] @ V[16, 128] via 8 x ldmatrix_x4_trans + 16 x m16n8k16
    #pragma unroll
    for (int ds = 0; ds < 8; ++ds) {
        const int d_base = ds * 16;
        Word vb0_0, vb1_0, vb0_1, vb1_1;
        gqa_detail::ldmatrix_x4_trans_b16(
            vb0_0, vb1_0, vb0_1, vb1_1, &v_smem[v_r][swizzle_col8(v_r, d_base + v_c_off)]);

        gqa_detail::mma_m16n8k16_bf16_f32(
            o[2 * ds][0], o[2 * ds][1], o[2 * ds][2], o[2 * ds][3],
            pa0, pa1, pa2, pa3, vb0_0, vb1_0);
        gqa_detail::mma_m16n8k16_bf16_f32(
            o[2 * ds + 1][0], o[2 * ds + 1][1], o[2 * ds + 1][2], o[2 * ds + 1][3],
            pa0, pa1, pa2, pa3, vb0_1, vb1_1);
    }
}

// ============================================================================
// PART A - Kernel 1: General Decode/Verify Stage 1 (kHeadDim in {64, 128, 256})
// Handles arbitrary gqa_group (1, 2, 4, 8, ...) and all 3 KV modes with 0 spills.
// Grid: (split_k, num_q_heads, total_q), Block: 128 (4 warps).
// ============================================================================
template <GqaKvMode kKvMode, bool kSplitK, int kHeadDim>
__global__ __launch_bounds__(128, 4) void gqa_decode_general_stage1_kernel(
    GqaDecodeParams params,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t split_k) {
    constexpr int kElems = kHeadDim / 32; // 2, 4, or 8

    const int split_id = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int q_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int gqa_group = params.num_q_heads / params.num_kv_heads;
    const int kvh = qh / gqa_group;
    const int K = params.tokens_per_seq;
    const int b = (K == 1) ? q_idx : (q_idx / K);
    const int k_in_seq = (K == 1) ? 0 : (q_idx - b * K);

    const int32_t slot = __ldg(&params.slot_ids[b]);
    const int32_t kv_len = __ldg(&params.kv_lens[b]);
    const int32_t q_pos = (kv_len - K) + k_in_seq;
    const int32_t k_end = (kv_len > 0 && q_pos >= 0) ? (q_pos + 1) : 0;
    int32_t k_start = (params.sliding_window > 0) ? (q_pos - params.sliding_window + 1) : 0;
    if (k_start < 0) k_start = 0;
    if (k_start > k_end) k_start = k_end;
    int32_t slice_start = k_start;
    int32_t slice_end = k_end;
    if constexpr (kSplitK) {
        const int32_t visible_len = k_end - k_start;
        const int32_t raw_chunk = (visible_len + split_k - 1) / split_k;
        const int32_t chunk = (raw_chunk + 3) & ~3;
        const int64_t s0 = static_cast<int64_t>(k_start) + static_cast<int64_t>(split_id) * chunk;
        slice_start = (s0 < k_end) ? static_cast<int32_t>(s0) : k_end;
        const int64_t s1 = s0 + chunk;
        slice_end = (s1 < k_end) ? static_cast<int32_t>(s1) : k_end;

        if (slice_start >= slice_end) {
            if (params.pdl_wait) {
                gqa_detail::pdl_wait_primary();
            }
            gqa_detail::pdl_trigger_launch();
            if (tid == 0) {
                const int64_t ml_idx =
                    (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * split_k + split_id;
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
            return;
        }
    } else {
        (void)split_id;
        (void)partial_o;
        (void)partial_m;
        (void)partial_l;
        (void)split_k;
    }

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    const int d_off = lane * kElems;
    const BF16* q_row =
        params.q + (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * kHeadDim;

    float q_reg[kElems];
    float o_reg[kElems];
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        q_reg[i] = __bfloat162float(q_row[d_off + i]);
        o_reg[i] = 0.0f;
    }

    const float scale_log2 = params.attn_scale * gqa_detail::kLog2E;
    const FastDivMod dm(
        (kKvMode == GqaKvMode::LocalSwaBf16)
            ? params.swa_kv.window_size
            : ((kKvMode == GqaKvMode::GlobalPagedBf16) ? params.paged_bf16_kv.page_tokens
                                                       : params.paged_nvfp4_kv.page_tokens));

    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (int32_t pos = slice_start + warp; pos < slice_end; pos += 4) {
        float dot = 0.0f;
        float v_reg[kElems];

        if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4 && kHeadDim == 128) {
            const uint8_t* entry =
                resolve_nvfp4_entry_ptr(params.paged_nvfp4_kv, dm, slot, pos, kvh);
            const uint16_t pk =
                *reinterpret_cast<const uint16_t*>(entry + kGqaNvfp4KDataOffset + lane * 2);
            const uint16_t pv =
                *reinterpret_cast<const uint16_t*>(entry + kGqaNvfp4VDataOffset + lane * 2);
            const uint8_t k_sf = entry[kGqaNvfp4KScaleOffset + (lane >> 2)];
            const uint8_t v_sf = entry[kGqaNvfp4VScaleOffset + (lane >> 2)];
            float k0, k1, k2, k3;
            dequant_nvfp4_4_to_f32(pk, k_sf, k0, k1, k2, k3);
            dot = fmaf(q_reg[0], k0, fmaf(q_reg[1], k1, fmaf(q_reg[2], k2, q_reg[3] * k3)));
            dequant_nvfp4_4_to_f32(pv, v_sf, v_reg[0], v_reg[1], v_reg[2], v_reg[3]);
        } else {
            const BF16* k_ptr = nullptr;
            const BF16* v_ptr = nullptr;
            resolve_bf16_kv_ptrs(
                kKvMode, params.swa_kv, params.paged_bf16_kv, dm, slot, pos, kvh, k_ptr, v_ptr);
            if constexpr (kHeadDim == 128) {
                const uint2 ku = gqa_detail::ld_global_na_en_u2(k_ptr + d_off);
                const uint2 vu = gqa_detail::ld_global_na_en_u2(v_ptr + d_off);
                const float2 k01 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
                const float2 k23 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
                const float2 v01 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
                const float2 v23 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
                dot = fmaf(q_reg[0], k01.x,
                           fmaf(q_reg[1], k01.y, fmaf(q_reg[2], k23.x, q_reg[3] * k23.y)));
                v_reg[0] = v01.x;
                v_reg[1] = v01.y;
                v_reg[2] = v23.x;
                v_reg[3] = v23.y;
            } else if constexpr (kHeadDim == 256) {
                const uint4 ku = gqa_detail::ld_global_na_en_u4(k_ptr + d_off);
                const uint4 vu = gqa_detail::ld_global_na_en_u4(v_ptr + d_off);
                const float2 k01 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
                const float2 k23 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
                const float2 k45 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.z));
                const float2 k67 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.w));
                const float2 v01 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
                const float2 v23 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
                const float2 v45 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.z));
                const float2 v67 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.w));
                dot = fmaf(q_reg[0], k01.x,
                      fmaf(q_reg[1], k01.y,
                      fmaf(q_reg[2], k23.x,
                      fmaf(q_reg[3], k23.y,
                      fmaf(q_reg[4], k45.x,
                      fmaf(q_reg[5], k45.y,
                      fmaf(q_reg[6], k67.x, q_reg[7] * k67.y)))))));
                v_reg[0] = v01.x; v_reg[1] = v01.y;
                v_reg[2] = v23.x; v_reg[3] = v23.y;
                v_reg[4] = v45.x; v_reg[5] = v45.y;
                v_reg[6] = v67.x; v_reg[7] = v67.y;
            } else {
                #pragma unroll
                for (int i = 0; i < kElems; ++i) {
                    dot = fmaf(q_reg[i], __bfloat162float(k_ptr[d_off + i]), dot);
                    v_reg[i] = __bfloat162float(v_ptr[d_off + i]);
                }
            }
        }

        const float s = gqa_detail::warp_sum(dot) * scale_log2;
        const float m_new = fmaxf(m_w, s);
        const float alpha = (m_w == -INFINITY)
            ? 0.0f
            : ((m_new == m_w) ? 1.0f : gqa_detail::ex2_approx_ftz_f32(m_w - m_new));
        const float p = gqa_detail::ex2_approx_ftz_f32(s - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int i = 0; i < kElems; ++i) {
            o_reg[i] = fmaf(p, v_reg[i], o_reg[i] * alpha);
        }
    }

    // 4-warp merge in SMEM
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][kHeadDim];

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        s_o[warp][d_off + i] = o_reg[i];
    }
    __syncthreads();

    if constexpr (kSplitK) {
        gqa_detail::pdl_trigger_launch();
    }

    const int64_t ml_idx = kSplitK
        ? ((static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * split_k + split_id)
        : 0;
    const bool use_gate =
        (!kSplitK) && (params.gate != nullptr) && (params.gate_act != GqaGateActivation::None);
    const BF16* g_row = use_gate
        ? (params.gate + static_cast<int64_t>(q_idx) * params.gate_row_stride +
           static_cast<int64_t>(qh) * kHeadDim)
        : nullptr;
    BF16* out_row = kSplitK
        ? nullptr
        : (params.out + (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * kHeadDim);
    merge_warp4_smem_outputs<kSplitK, true, kHeadDim>(
        s_m, s_l, &s_o[0][0], kHeadDim, tid,
        partial_o, partial_m, partial_l, ml_idx,
        out_row, g_row, params.gate_act, params.pdl_trigger,
        params.attn_sinks, qh);
}

__device__ __forceinline__ void cp_async16_l2_128(BF16* dst, const BF16* src, bool valid) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
                    "l"(src),
                    "r"(valid ? 16 : 0)
                 : "memory");
}

// ============================================================================
// PART A - Kernel 2: SM120 Grouped FlashDecoding Fast Path (head_dim == 64, gqa_group == 8)
// 8 warps (256 threads) per CTA -> 1 warp per query head sharing 1 KV head (8x KV reuse).
// Within each warp, 4 quarter-warps (8 lanes each) process 4 KV tokens in parallel using
// 128-bit LDS.128 reads (8 BF16/lane, zero bank conflicts) and 3-step butterfly reductions
// (0.75 shfl/key vs 5.0 shfl/key previously).
// 2-stage double-buffered cp.async.cg.L2::128B SMEM (16 KiB -> up to 6 CTAs/SM) overlaps
// next-tile GDDR7 prefetch with current-tile compute using 1 __syncthreads() per tile.
// All state is explicit scalar floats (zero local arrays, zero spills).
// Grid: (split_k, num_kv_heads, batch_size * tokens_per_seq), Block: 256.
// ============================================================================
template <GqaKvMode kKvMode, bool kSplitK, bool kHasSinks>
__global__ __launch_bounds__(256, 4) void gqa_decode_g8_d64_stage1_kernel(
    GqaDecodeParams params,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t split_k) {
    static_assert(kKvMode == GqaKvMode::LocalSwaBf16 || kKvMode == GqaKvMode::GlobalPagedBf16,
                  "gqa_decode_g8_d64_stage1_kernel supports BF16 KV modes only");
    constexpr int kTileKv = 32;

    const int split_id = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int q_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qw = lane >> 3;   // 0..3 quarter-warp (4 tokens in parallel per warp)
    const int sub = lane & 7;   // 0..7 -> 8 BF16 elements (16 B) per lane
    const int qh = kvh * 8 + warp;

    const int K = params.tokens_per_seq;
    const int b = (K == 1) ? q_idx : (q_idx / K);
    const int k_in_seq = (K == 1) ? 0 : (q_idx - b * K);

    const int32_t slot = __ldg(&params.slot_ids[b]);
    const int32_t kv_len = __ldg(&params.kv_lens[b]);
    const int32_t q_pos = (kv_len - K) + k_in_seq;
    const int32_t k_end = (kv_len > 0 && q_pos >= 0) ? (q_pos + 1) : 0;
    int32_t k_start = (params.sliding_window > 0) ? (q_pos - params.sliding_window + 1) : 0;
    if (k_start < 0) k_start = 0;
    if (k_start > k_end) k_start = k_end;

    int32_t slice_start = k_start;
    int32_t slice_end = k_end;
    if constexpr (kSplitK) {
        const int32_t visible_len = k_end - k_start;
        const int32_t tiles = (visible_len + kTileKv - 1) >> 5;
        const int32_t per = tiles / split_k;
        const int32_t extra = tiles - per * split_k;
        const int32_t start_tile = split_id * per + min(split_id, extra);
        const int32_t num_tiles = per + ((split_id < extra) ? 1 : 0);
        const int64_t s0 = static_cast<int64_t>(k_start) + static_cast<int64_t>(start_tile) * kTileKv;
        slice_start = (s0 < k_end) ? static_cast<int32_t>(s0) : k_end;
        const int64_t s1 = s0 + static_cast<int64_t>(num_tiles) * kTileKv;
        slice_end = (s1 < k_end) ? static_cast<int32_t>(s1) : k_end;

        if (slice_start >= slice_end) {
            if (params.pdl_wait) {
                gqa_detail::pdl_wait_primary();
            }
            gqa_detail::pdl_trigger_launch();
            if (lane == 0) {
                const int64_t ml_idx =
                    (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * split_k + split_id;
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
            return;
        }
    } else {
        (void)split_id;
        (void)partial_o;
        (void)partial_m;
        (void)partial_l;
        (void)split_k;
    }

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    // Load Q row (8 BF16 elements per lane -> 8 explicit FP32 scalars).
    const BF16* q_row =
        params.q + (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * 64;
    const uint4 q_u4 = gqa_detail::ld_global_ca_u4(q_row + sub * 8);
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_u4.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_u4.y));
    const float2 q45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_u4.z));
    const float2 q67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_u4.w));
    const float q0 = q01.x, q1 = q01.y, q2 = q23.x, q3 = q23.y;
    const float q4 = q45.x, q5 = q45.y, q6 = q67.x, q7 = q67.y;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    // Double-buffered SMEM: 2 * 2 * 32 * 64 * 2 B = 16 KiB (no swizzle needed: 128 B row stride).
    alignas(16) __shared__ BF16 s_k[2][kTileKv][64];
    alignas(16) __shared__ BF16 s_v[2][kTileKv][64];

    const int load_row = tid >> 3;
    const int load_c8 = tid & 7;
    const float scale_log2 = params.attn_scale * gqa_detail::kLog2E;

    const FastDivMod dm(
        (kKvMode == GqaKvMode::LocalSwaBf16) ? params.swa_kv.window_size
                                             : params.paged_bf16_kv.page_tokens);

    const BF16* k_base_ptr = nullptr;
    const BF16* v_base_ptr = nullptr;
    const int32_t* seq_page_table = nullptr;
    int64_t paged_layer_head_col_off = 0;
    if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
        (void)seq_page_table;
        (void)paged_layer_head_col_off;
        const auto& swa = params.swa_kv;
        const int64_t base_off =
            static_cast<int64_t>(slot) * swa.slot_stride_elems +
            static_cast<int64_t>(swa.layer_idx) * swa.layer_stride_elems +
            static_cast<int64_t>(kvh) * swa.head_stride_elems +
            static_cast<int64_t>(load_c8) * 8;
        k_base_ptr = static_cast<const BF16*>(swa.k_base) + base_off;
        v_base_ptr = static_cast<const BF16*>(swa.v_base) + base_off;
    } else {
        const auto& paged = params.paged_bf16_kv;
        k_base_ptr = static_cast<const BF16*>(paged.k_base);
        v_base_ptr = static_cast<const BF16*>(paged.v_base);
        seq_page_table = paged.page_table + static_cast<int64_t>(slot) * paged.max_pages_per_seq;
        paged_layer_head_col_off =
            static_cast<int64_t>(paged.layer_idx) * paged.layer_stride_elems +
            static_cast<int64_t>(kvh) * paged.head_stride_elems +
            static_cast<int64_t>(load_c8) * 8;
    }

    // Issue async 16 B copy for all 32 K and V rows of a tile into `buf`.
    // When valid == false, src_size = 0 zero-fills SMEM without dereferencing src.
    auto issue_tile = [&](int buf, int32_t tile_base, int32_t tile_len) {
        const bool valid = (load_row < tile_len);
        if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
            const int32_t pos = valid ? (tile_base + load_row) : tile_base;
            const int32_t ring_pos = dm.mod(pos);
            const int64_t tok_off =
                static_cast<int64_t>(ring_pos) * params.swa_kv.token_stride_elems;
            cp_async16_l2_128(&s_k[buf][load_row][load_c8 * 8], k_base_ptr + tok_off, valid);
            cp_async16_l2_128(&s_v[buf][load_row][load_c8 * 8], v_base_ptr + tok_off, valid);
        } else {
            const auto& paged = params.paged_bf16_kv;
            if (paged.page_tokens >= kTileKv) {
                int32_t lp0 = 0;
                int32_t off0 = 0;
                dm.divmod(tile_base, lp0, off0);
                const int32_t split_row = paged.page_tokens - off0;
                const int32_t phys0 = __ldg(seq_page_table + lp0);
                if (tile_len <= split_row) {
                    const int64_t page_base =
                        static_cast<int64_t>(phys0) * paged.page_stride_elems +
                        paged_layer_head_col_off +
                        static_cast<int64_t>(off0) * paged.token_stride_elems;
                    const int64_t row_off = valid
                        ? (static_cast<int64_t>(load_row) * paged.token_stride_elems)
                        : 0;
                    cp_async16_l2_128(
                        &s_k[buf][load_row][load_c8 * 8], k_base_ptr + page_base + row_off, valid);
                    cp_async16_l2_128(
                        &s_v[buf][load_row][load_c8 * 8], v_base_ptr + page_base + row_off, valid);
                } else {
                    const int32_t phys1 = __ldg(seq_page_table + lp0 + 1);
                    const bool in_p0 = (load_row < split_row);
                    const int32_t phys = valid ? (in_p0 ? phys0 : phys1) : phys0;
                    const int32_t po = valid ? (in_p0 ? (off0 + load_row) : (load_row - split_row)) : off0;
                    const int64_t off =
                        static_cast<int64_t>(phys) * paged.page_stride_elems +
                        paged_layer_head_col_off +
                        static_cast<int64_t>(po) * paged.token_stride_elems;
                    cp_async16_l2_128(&s_k[buf][load_row][load_c8 * 8], k_base_ptr + off, valid);
                    cp_async16_l2_128(&s_v[buf][load_row][load_c8 * 8], v_base_ptr + off, valid);
                }
            } else {
                const int32_t pos = valid ? (tile_base + load_row) : tile_base;
                int32_t lp = 0;
                int32_t po = 0;
                dm.divmod(pos, lp, po);
                const int32_t phys = __ldg(seq_page_table + lp);
                const int64_t off =
                    static_cast<int64_t>(phys) * paged.page_stride_elems +
                    paged_layer_head_col_off +
                    static_cast<int64_t>(po) * paged.token_stride_elems;
                cp_async16_l2_128(&s_k[buf][load_row][load_c8 * 8], k_base_ptr + off, valid);
                cp_async16_l2_128(&s_v[buf][load_row][load_c8 * 8], v_base_ptr + off, valid);
            }
        }
    };

    auto dot_q_k_raw = [&](uint4 ku) -> float {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
        const float2 k45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.z));
        const float2 k67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.w));
        float d = fmaf(q0, k01.x, q1 * k01.y);
        d = fmaf(q2, k23.x, fmaf(q3, k23.y, d));
        d = fmaf(q4, k45.x, fmaf(q5, k45.y, d));
        d = fmaf(q6, k67.x, fmaf(q7, k67.y, d));
        return d;
    };

    auto dot_q_k_reduce8 = [&](uint4 ku) -> float {
        float d = dot_q_k_raw(ku);
        d += __shfl_xor_sync(0xffffffffu, d, 4);
        d += __shfl_xor_sync(0xffffffffu, d, 2);
        d += __shfl_xor_sync(0xffffffffu, d, 1);
        return d;
    };

    auto acc_p_v = [&](float p, uint4 vu) {
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
        const float2 v45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.z));
        const float2 v67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.w));
        o0 = fmaf(p, v01.x, o0);
        o1 = fmaf(p, v01.y, o1);
        o2 = fmaf(p, v23.x, o2);
        o3 = fmaf(p, v23.y, o3);
        o4 = fmaf(p, v45.x, o4);
        o5 = fmaf(p, v45.y, o5);
        o6 = fmaf(p, v67.x, o6);
        o7 = fmaf(p, v67.y, o7);
    };

    if (slice_start < slice_end) {
        int stage = 0;
        issue_tile(0, slice_start, min(kTileKv, slice_end - slice_start));
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        // Loop invariant: tile_base is ready in `stage`, and `stage ^ 1` is free to overwrite
        // because all warps passed the barrier after finishing the previous tile.
        for (int32_t tile_base = slice_start; tile_base < slice_end; tile_base += kTileKv) {
            const int32_t tile_len = min(kTileKv, slice_end - tile_base);
            const int32_t next_base = tile_base + kTileKv;
            const bool has_next = (next_base < slice_end);
            const int next_stage = stage ^ 1;

            if (has_next) {
                issue_tile(next_stage, next_base, min(kTileKv, slice_end - next_base));
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            if (tile_len == kTileKv) {
                // Full 32-key tile: each quarter-warp processes 8 keys (2 x 4-key softmax batches).
                #pragma unroll
                for (int r0 = 0; r0 < kTileKv; r0 += 16) {
                    const uint4 ku0 = *reinterpret_cast<const uint4*>(&s_k[stage][r0 + 0 + qw][sub * 8]);
                    const uint4 ku1 = *reinterpret_cast<const uint4*>(&s_k[stage][r0 + 4 + qw][sub * 8]);
                    const float s0 = dot_q_k_reduce8(ku0) * scale_log2;
                    const uint4 ku2 = *reinterpret_cast<const uint4*>(&s_k[stage][r0 + 8 + qw][sub * 8]);
                    const float s1 = dot_q_k_reduce8(ku1) * scale_log2;
                    const uint4 ku3 = *reinterpret_cast<const uint4*>(&s_k[stage][r0 + 12 + qw][sub * 8]);
                    const float s2 = dot_q_k_reduce8(ku2) * scale_log2;
                    const float s3 = dot_q_k_reduce8(ku3) * scale_log2;

                    const float m_blk = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                    const float m_new = fmaxf(m_max, m_blk);
                    const float alpha =
                        (l_sum > 0.0f) ? gqa_detail::ex2_approx_ftz_f32(m_max - m_new) : 0.0f;
                    const float p0 = gqa_detail::ex2_approx_ftz_f32(s0 - m_new);
                    const float p1 = gqa_detail::ex2_approx_ftz_f32(s1 - m_new);
                    const float p2 = gqa_detail::ex2_approx_ftz_f32(s2 - m_new);
                    const float p3 = gqa_detail::ex2_approx_ftz_f32(s3 - m_new);
                    l_sum = fmaf(l_sum, alpha, (p0 + p1) + (p2 + p3));
                    m_max = m_new;

                    const uint4 vu0 = *reinterpret_cast<const uint4*>(&s_v[stage][r0 + 0 + qw][sub * 8]);
                    const uint4 vu1 = *reinterpret_cast<const uint4*>(&s_v[stage][r0 + 4 + qw][sub * 8]);
                    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                    o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
                    acc_p_v(p0, vu0);
                    const uint4 vu2 = *reinterpret_cast<const uint4*>(&s_v[stage][r0 + 8 + qw][sub * 8]);
                    acc_p_v(p1, vu1);
                    const uint4 vu3 = *reinterpret_cast<const uint4*>(&s_v[stage][r0 + 12 + qw][sub * 8]);
                    acc_p_v(p2, vu2);
                    acc_p_v(p3, vu3);
                }
            } else {
                // Partial tail tile (1..31 keys). Keep warp reductions convergent across all 32 lanes.
                for (int r0 = 0; r0 < tile_len; r0 += 4) {
                    const int r = r0 + qw;
                    const bool valid = (r < tile_len);
                    float dot = 0.0f;
                    if (valid) {
                        const uint4 ku = *reinterpret_cast<const uint4*>(&s_k[stage][r][sub * 8]);
                        dot = dot_q_k_raw(ku);
                    }
                    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                    if (valid) {
                        const float s = dot * scale_log2;
                        const float m_new = fmaxf(m_max, s);
                        const float alpha =
                            (l_sum > 0.0f) ? gqa_detail::ex2_approx_ftz_f32(m_max - m_new) : 0.0f;
                        const float p = gqa_detail::ex2_approx_ftz_f32(s - m_new);
                        l_sum = fmaf(l_sum, alpha, p);
                        m_max = m_new;
                        const uint4 vu = *reinterpret_cast<const uint4*>(&s_v[stage][r][sub * 8]);
                        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                        o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
                        acc_p_v(p, vu);
                    }
                }
            }

            if (has_next) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
            }
            stage = next_stage;
        }
    }

    // Merge the 4 quarter-warps (0, 1, 2, 3) into quarter-warp 0 using warp shuffles only.
    auto merge_partner = [&](int mask) {
        const float m_p = __shfl_xor_sync(0xffffffffu, m_max, mask);
        const float l_p = __shfl_xor_sync(0xffffffffu, l_sum, mask);
        const float m_new = fmaxf(m_max, m_p);
        const float w_self = (l_sum > 0.0f) ? gqa_detail::ex2_approx_ftz_f32(m_max - m_new) : 0.0f;
        const float w_p = (l_p > 0.0f) ? gqa_detail::ex2_approx_ftz_f32(m_p - m_new) : 0.0f;
        const float op0 = __shfl_xor_sync(0xffffffffu, o0, mask);
        const float op1 = __shfl_xor_sync(0xffffffffu, o1, mask);
        const float op2 = __shfl_xor_sync(0xffffffffu, o2, mask);
        const float op3 = __shfl_xor_sync(0xffffffffu, o3, mask);
        const float op4 = __shfl_xor_sync(0xffffffffu, o4, mask);
        const float op5 = __shfl_xor_sync(0xffffffffu, o5, mask);
        const float op6 = __shfl_xor_sync(0xffffffffu, o6, mask);
        const float op7 = __shfl_xor_sync(0xffffffffu, o7, mask);
        o0 = fmaf(op0, w_p, o0 * w_self);
        o1 = fmaf(op1, w_p, o1 * w_self);
        o2 = fmaf(op2, w_p, o2 * w_self);
        o3 = fmaf(op3, w_p, o3 * w_self);
        o4 = fmaf(op4, w_p, o4 * w_self);
        o5 = fmaf(op5, w_p, o5 * w_self);
        o6 = fmaf(op6, w_p, o6 * w_self);
        o7 = fmaf(op7, w_p, o7 * w_self);
        l_sum = fmaf(l_sum, w_self, l_p * w_p);
        m_max = m_new;
    };
    merge_partner(8);
    merge_partner(16);

    if constexpr (kSplitK) {
        gqa_detail::pdl_trigger_launch();
        if (qw == 0) {
            const int64_t ml_idx =
                (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * split_k + split_id;
            if (sub == 0) {
                partial_m[ml_idx] = m_max;
                partial_l[ml_idx] = l_sum;
            }
            float* out_p = partial_o + ml_idx * 64 + sub * 8;
            *reinterpret_cast<float4*>(out_p + 0) = make_float4(o0, o1, o2, o3);
            *reinterpret_cast<float4*>(out_p + 4) = make_float4(o4, o5, o6, o7);
        }
    } else {
        if (params.pdl_trigger) {
            gqa_detail::pdl_trigger_launch();
        }
        if (qw == 0) {
            float inv = 0.0f;
            if (l_sum > 0.0f) {
                if constexpr (kHasSinks) {
                    const float sink_log2 =
                        __bfloat162float(params.attn_sinks[qh]) * gqa_detail::kLog2E;
                    const float m_final = fmaxf(m_max, sink_log2);
                    const float w_kv = gqa_detail::ex2_approx_ftz_f32(m_max - m_final);
                    const float w_sink = gqa_detail::ex2_approx_ftz_f32(sink_log2 - m_final);
                    const float den = __fadd_rn(__fmul_rn(l_sum, w_kv), w_sink);
                    inv = (den > 0.0f) ? gqa_detail::fast_rcp_pos_f32(den) : 0.0f;
                    o0 = __fmul_rn(o0, w_kv);
                    o1 = __fmul_rn(o1, w_kv);
                    o2 = __fmul_rn(o2, w_kv);
                    o3 = __fmul_rn(o3, w_kv);
                    o4 = __fmul_rn(o4, w_kv);
                    o5 = __fmul_rn(o5, w_kv);
                    o6 = __fmul_rn(o6, w_kv);
                    o7 = __fmul_rn(o7, w_kv);
                } else {
                    inv = gqa_detail::fast_rcp_pos_f32(l_sum);
                }
            }
            BF16* out_row =
                params.out + (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * 64;
            uint4 packed = make_uint4(0u, 0u, 0u, 0u);
            if (inv > 0.0f) {
                packed = make_uint4(
                    pack_bf16x2_u32(__fmul_rn(o0, inv), __fmul_rn(o1, inv)),
                    pack_bf16x2_u32(__fmul_rn(o2, inv), __fmul_rn(o3, inv)),
                    pack_bf16x2_u32(__fmul_rn(o4, inv), __fmul_rn(o5, inv)),
                    pack_bf16x2_u32(__fmul_rn(o6, inv), __fmul_rn(o7, inv)));
            }
            *reinterpret_cast<uint4*>(out_row + sub * 8) = packed;
        }
    }
}

// ============================================================================
// PART A - Kernel 3: Arbitrary head_dim Dynamic-SMEM Fallback (0 local arrays)
// ============================================================================
template <GqaKvMode kKvMode, bool kSplitK>
__global__ __launch_bounds__(128, 2) void gqa_decode_general_dyn_stage1_kernel(
    GqaDecodeParams params,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t split_k) {
    extern __shared__ float dyn_smem[];

    const int split_id = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int q_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int head_dim = params.head_dim;
    const int gqa_group = params.num_q_heads / params.num_kv_heads;
    const int kvh = qh / gqa_group;
    const int K = params.tokens_per_seq;
    const int b = (K == 1) ? q_idx : (q_idx / K);
    const int k_in_seq = (K == 1) ? 0 : (q_idx - b * K);

    const int32_t slot = __ldg(&params.slot_ids[b]);
    const int32_t kv_len = __ldg(&params.kv_lens[b]);
    const int32_t q_pos = (kv_len - K) + k_in_seq;
    const int32_t k_end = (kv_len > 0 && q_pos >= 0) ? (q_pos + 1) : 0;
    int32_t k_start = (params.sliding_window > 0) ? (q_pos - params.sliding_window + 1) : 0;
    if (k_start < 0) k_start = 0;
    if (k_start > k_end) k_start = k_end;
    int32_t slice_start = k_start;
    int32_t slice_end = k_end;
    if constexpr (kSplitK) {
        const int32_t visible_len = k_end - k_start;
        const int32_t raw_chunk = (visible_len + split_k - 1) / split_k;
        const int32_t chunk = (raw_chunk + 3) & ~3;
        const int64_t s0 = static_cast<int64_t>(k_start) + static_cast<int64_t>(split_id) * chunk;
        slice_start = (s0 < k_end) ? static_cast<int32_t>(s0) : k_end;
        const int64_t s1 = s0 + chunk;
        slice_end = (s1 < k_end) ? static_cast<int32_t>(s1) : k_end;

        if (slice_start >= slice_end) {
            if (params.pdl_wait) {
                gqa_detail::pdl_wait_primary();
            }
            gqa_detail::pdl_trigger_launch();
            if (tid == 0) {
                const int64_t ml_idx =
                    (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * split_k + split_id;
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
            return;
        }
    } else {
        (void)split_id;
        (void)partial_o;
        (void)partial_m;
        (void)partial_l;
        (void)split_k;
    }

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    float* s_m = dyn_smem;               // [4]
    float* s_l = s_m + 4;                // [4]
    float* s_q = s_l + 4;                // [head_dim]
    float* s_o = s_q + head_dim;         // [4 * head_dim]
    float* my_o = s_o + warp * head_dim;

    const BF16* q_row =
        params.q + (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * head_dim;
    for (int d = tid; d < head_dim; d += 128) {
        s_q[d] = __bfloat162float(q_row[d]);
    }
    for (int d = lane; d < head_dim; d += 32) {
        my_o[d] = 0.0f;
    }
    __syncthreads();

    const float scale_log2 = params.attn_scale * gqa_detail::kLog2E;
    const FastDivMod dm(
        (kKvMode == GqaKvMode::LocalSwaBf16) ? params.swa_kv.window_size
                                             : params.paged_bf16_kv.page_tokens);

    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (int32_t pos = slice_start + warp; pos < slice_end; pos += 4) {
        const BF16* k_ptr = nullptr;
        const BF16* v_ptr = nullptr;
        resolve_bf16_kv_ptrs(
            kKvMode, params.swa_kv, params.paged_bf16_kv, dm, slot, pos, kvh, k_ptr, v_ptr);

        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot = fmaf(s_q[d], __bfloat162float(k_ptr[d]), dot);
        }
        const float s = gqa_detail::warp_sum(dot) * scale_log2;
        const float m_new = fmaxf(m_w, s);
        const float alpha = (m_w == -INFINITY)
            ? 0.0f
            : ((m_new == m_w) ? 1.0f : gqa_detail::ex2_approx_ftz_f32(m_w - m_new));
        const float p = gqa_detail::ex2_approx_ftz_f32(s - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        for (int d = lane; d < head_dim; d += 32) {
            my_o[d] = fmaf(p, __bfloat162float(v_ptr[d]), my_o[d] * alpha);
        }
    }

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    __syncthreads();

    if constexpr (kSplitK) {
        gqa_detail::pdl_trigger_launch();
    }

    const int64_t ml_idx = kSplitK
        ? ((static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * split_k + split_id)
        : 0;
    const bool use_gate =
        (!kSplitK) && (params.gate != nullptr) && (params.gate_act != GqaGateActivation::None);
    const BF16* g_row = use_gate
        ? (params.gate + static_cast<int64_t>(q_idx) * params.gate_row_stride +
           static_cast<int64_t>(qh) * head_dim)
        : nullptr;
    BF16* out_row = kSplitK
        ? nullptr
        : (params.out + (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * head_dim);
    merge_warp4_smem_outputs<kSplitK, false, 0>(
        s_m, s_l, s_o, head_dim, tid,
        partial_o, partial_m, partial_l, ml_idx,
        out_row, g_row, params.gate_act, params.pdl_trigger,
        params.attn_sinks, qh);
}

// ============================================================================
// Shared Stage 2 Split-K Combine Kernel (Part A & Part B)
// Grid: (num_q_heads, total_q), Block: 128. Dynamic SMEM: split_k * sizeof(float).
// Numerically stable base-2 log-sum-exp combine + optional per-head sink + fused gate + PDL.
// ============================================================================
__global__ __launch_bounds__(128, 4) void gqa_decode_splitk_combine_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const BF16* __restrict__ gate,
    const BF16* __restrict__ attn_sinks,
    BF16* __restrict__ out,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t split_k,
    int32_t gate_row_stride,
    GqaGateActivation gate_act,
    bool pdl_trigger) {
    extern __shared__ float s_scale[]; // [split_k]
    __shared__ float s_inv_l;

    const int qh = static_cast<int>(blockIdx.x);
    const int q_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int64_t base_ml =
        (static_cast<int64_t>(q_idx) * num_q_heads + qh) * static_cast<int64_t>(split_k);

    // Wait for Stage 1 partial writes strictly before reading partial_m / partial_l / partial_o.
    gqa_detail::pdl_wait_primary();

    // Warp 0 computes global max m_max, per-split weights s_scale[s], and total inv_l.
    if (tid < 32) {
        float local_m = -INFINITY;
        for (int s = tid; s < split_k; s += 32) {
            const float l_s = partial_l[base_ml + s];
            if (l_s > 0.0f) {
                local_m = fmaxf(local_m, partial_m[base_ml + s]);
            }
        }
        float m_max = gqa_detail::warp_max(local_m);
        const bool has_kv = (m_max != -INFINITY);
        float sink_log2 = -INFINITY;
        if (attn_sinks != nullptr && has_kv) {
            sink_log2 = __bfloat162float(attn_sinks[qh]) * gqa_detail::kLog2E;
            m_max = fmaxf(m_max, sink_log2);
        }

        float local_l = 0.0f;
        for (int s = tid; s < split_k; s += 32) {
            const float l_s = partial_l[base_ml + s];
            float w = 0.0f;
            if (l_s > 0.0f && has_kv) {
                w = gqa_detail::ex2_approx_ftz_f32(partial_m[base_ml + s] - m_max);
                local_l = fmaf(l_s, w, local_l);
            }
            s_scale[s] = w;
        }
        float l_total = gqa_detail::warp_sum(local_l);
        if (tid == 0) {
            if (attn_sinks != nullptr && has_kv) {
                l_total += gqa_detail::ex2_approx_ftz_f32(sink_log2 - m_max);
            }
            s_inv_l = (l_total > 0.0f) ? gqa_detail::fast_rcp_pos_f32(l_total) : 0.0f;
        }
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    const bool use_gate = (gate != nullptr) && (gate_act != GqaGateActivation::None);
    const BF16* g_row = use_gate
        ? (gate + static_cast<int64_t>(q_idx) * gate_row_stride +
           static_cast<int64_t>(qh) * head_dim)
        : nullptr;
    BF16* out_row = out + (static_cast<int64_t>(q_idx) * num_q_heads + qh) * head_dim;

    if (head_dim <= 128) {
        BF16 out_val = __float2bfloat16_rn(0.0f);
        if (tid < head_dim) {
            float acc = 0.0f;
            if (inv_l > 0.0f) {
                for (int s = 0; s < split_k; ++s) {
                    const float w = s_scale[s];
                    if (w != 0.0f) {
                        acc = fmaf(
                            w, partial_o[(base_ml + s) * static_cast<int64_t>(head_dim) + tid],
                            acc);
                    }
                }
                acc *= inv_l;
                if (use_gate) {
                    acc *= gqa_detail::apply_gate_act_dev(__bfloat162float(g_row[tid]), gate_act);
                }
            }
            out_val = __float2bfloat16_rn(acc);
        }
        if (pdl_trigger) {
            gqa_detail::pdl_trigger_launch();
        }
        if (tid < head_dim) {
            out_row[tid] = out_val;
        }
    } else {
        if (pdl_trigger) {
            gqa_detail::pdl_trigger_launch();
        }
        for (int d = tid; d < head_dim; d += 128) {
            float acc = 0.0f;
            if (inv_l > 0.0f) {
                for (int s = 0; s < split_k; ++s) {
                    const float w = s_scale[s];
                    if (w != 0.0f) {
                        acc = fmaf(
                            w, partial_o[(base_ml + s) * static_cast<int64_t>(head_dim) + d], acc);
                    }
                }
                acc *= inv_l;
                if (use_gate) {
                    acc *= gqa_detail::apply_gate_act_dev(__bfloat162float(g_row[d]), gate_act);
                }
            }
            out_row[d] = __float2bfloat16_rn(acc);
        }
    }
}

// ============================================================================
// PART B - Kernel 1: SM120 DFlash2-16 4:1 GQA Tensor Core Kernel
// Specialized for head_dim == 128, gqa_group == 4, block_size <= 16.
// Grid: (split_k, num_kv_heads, batch_size), Block: 128 (4 warps).
// 64 Q rows (K=16 x 4 Q heads) share 1 KV head -> 64x KV reuse!
// SMEM = 32 KiB (Q: 16 KiB, K: 8 KiB, V: 8 KiB) -> 3 CTAs/SM on SM120!
// ============================================================================
template <bool kSplitK>
__global__ __launch_bounds__(128, 2) void dflash2_gqa_tc4_kernel(
    DFlash2GqaAttnParams params,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t split_k) {
    constexpr int kHeadDim = 128;
    constexpr int kGqaGroup = 4;
    constexpr int kMaxQRows = 64; // 16 draft tokens x 4 Q heads
    constexpr int kBc = 32;

    const int split_id = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int K = params.block_size;
    const int32_t slot = __ldg(&params.slot_ids[b]);
    const int32_t ctx_len = __ldg(&params.ctx_lens[b]);
    const int32_t ctx_end = (ctx_len > 0) ? ctx_len : 0;
    // Exact per-query-token window boundary (ki in [0, K), q_pos = ctx_end + ki):
    //   k_pos >= max(0, ctx_end + ki - (sliding_window - 1)) for committed prefix ctx_kv.
    // Union across all ki in [0, K) starts at ki == 0:
    int32_t ctx_start =
        (params.sliding_window > 0) ? (ctx_end - (params.sliding_window - 1)) : 0;
    if (ctx_start < 0) ctx_start = 0;
    if (ctx_start > ctx_end) ctx_start = ctx_end;
    int32_t max_q_win_start =
        (params.sliding_window > 0) ? (ctx_end + (K - 1) - (params.sliding_window - 1)) : 0;
    if (max_q_win_start < 0) max_q_win_start = 0;

    const bool do_block = (!kSplitK) || (split_id == 0);
    int32_t slice_start = ctx_start;
    int32_t slice_end = ctx_end;
    if constexpr (kSplitK) {
        const int32_t num_ctx = ctx_end - ctx_start;
        const int32_t raw_chunk = (num_ctx + split_k - 1) / split_k;
        const int32_t chunk = (raw_chunk + 15) & ~15;
        const int64_t s0 = static_cast<int64_t>(ctx_start) + static_cast<int64_t>(split_id) * chunk;
        slice_start = (s0 < ctx_end) ? static_cast<int32_t>(s0) : ctx_end;
        const int64_t s1 = s0 + chunk;
        slice_end = (s1 < ctx_end) ? static_cast<int32_t>(s1) : ctx_end;

        if (slice_start >= slice_end && !do_block) {
            if (params.pdl_wait) {
                gqa_detail::pdl_wait_primary();
            }
            gqa_detail::pdl_trigger_launch();
            if (tid < kMaxQRows) {
                const int ki = tid >> 2;
                const int g = tid & 3;
                if (ki < K) {
                    const int q_idx = b * K + ki;
                    const int qh = kvh * kGqaGroup + g;
                    const int64_t ml_idx =
                        (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * split_k +
                        split_id;
                    partial_m[ml_idx] = -INFINITY;
                    partial_l[ml_idx] = 0.0f;
                }
            }
            return;
        }
    } else {
        (void)split_id;
        (void)partial_o;
        (void)partial_m;
        (void)partial_l;
        (void)split_k;
    }

    // 32 KiB SMEM (16B aligned for uint4 / float4 / ldmatrix):
    //   q[64][128] (16 KiB, also reused for Direct-Write BF16 epilogue)
    //   kv union: k[32][128] + v[32][128] (16 KiB, also reused as float[4][8][128] for Split-K)
    __shared__ alignas(16) BF16 smem_q[kMaxQRows][kHeadDim];
    __shared__ alignas(16) union {
        struct {
            BF16 k[kBc][kHeadDim];
            BF16 v[kBc][kHeadDim];
        } bf16;
        float stage_o[4][8][kHeadDim];
    } smem_kv;

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    // Load 64 Q rows (K draft tokens x 4 Q heads) into swizzled smem_q.
    {
        const int col_chunk = tid & 15;
        const int r_grp = tid >> 4;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int r = it * 8 + r_grp;
            const int ki = r >> 2;
            const int g = r & 3;
            const int col_swiz = (col_chunk ^ (r & 7)) * 8;
            if (ki < K) {
                const int q_idx = b * K + ki;
                const int qh = kvh * kGqaGroup + g;
                const BF16* q_ptr =
                    params.q + (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * kHeadDim +
                    col_chunk * 8;
                *reinterpret_cast<uint4*>(&smem_q[r][col_swiz]) =
                    gqa_detail::ld_global_ca_u4(q_ptr);
            } else {
                *reinterpret_cast<uint4*>(&smem_q[r][col_swiz]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    float m_lo = -INFINITY;
    float m_hi = -INFINITY;
    float l_lo = 0.0f;
    float l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        o[t][0] = 0.0f;
        o[t][1] = 0.0f;
        o[t][2] = 0.0f;
        o[t][3] = 0.0f;
    }

    const float scale_log2 = params.attn_scale * gqa_detail::kLog2E;
    const FastDivMod dm(params.ctx_kv.window_size);
    const int warp_q_base = warp * 16;
    const bool warp_has_q = (warp * 4) < K;

    // Exact per-row sliding-window lower bounds for this lane's two Q rows (grp and grp + 8).
    const int ki_lo = (warp_q_base + grp) >> 2;
    const int ki_hi = (warp_q_base + grp + 8) >> 2;
    int32_t min_k_lo =
        (params.sliding_window > 0) ? (ctx_end + ki_lo - (params.sliding_window - 1)) : 0;
    int32_t min_k_hi =
        (params.sliding_window > 0) ? (ctx_end + ki_hi - (params.sliding_window - 1)) : 0;
    if (min_k_lo < 0) min_k_lo = 0;
    if (min_k_hi < 0) min_k_hi = 0;

    // 1. Prefix context tiles from ctx_kv (SWA ring buffer), Bc = 32 tokens/tile.
    for (int32_t tile_base = slice_start; tile_base < slice_end; tile_base += kBc) {
        const int col_chunk = tid & 15;
        const int r_grp = tid >> 4;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int tok_loc = it * 8 + r_grp;
            const int32_t pos = tile_base + tok_loc;
            const int col_swiz = (col_chunk ^ (tok_loc & 7)) * 8;
            if (pos < slice_end) {
                const BF16* k_ptr = nullptr;
                const BF16* v_ptr = nullptr;
                resolve_swa_kv_ptrs(params.ctx_kv, dm, slot, pos, kvh, k_ptr, v_ptr);
                *reinterpret_cast<uint4*>(&smem_kv.bf16.k[tok_loc][col_swiz]) =
                    gqa_detail::ld_global_na_en_u4(k_ptr + col_chunk * 8);
                *reinterpret_cast<uint4*>(&smem_kv.bf16.v[tok_loc][col_swiz]) =
                    gqa_detail::ld_global_na_en_u4(v_ptr + col_chunk * 8);
            } else {
                *reinterpret_cast<uint4*>(&smem_kv.bf16.k[tok_loc][col_swiz]) =
                    make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem_kv.bf16.v[tok_loc][col_swiz]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (warp_has_q) {
            const int valid0 = min(16, slice_end - tile_base);
            if (tile_base < max_q_win_start) {
                tc_attn_step_16x16_d128<true>(
                    smem_q, smem_kv.bf16.k, smem_kv.bf16.v, warp_q_base, 0, valid0, tile_base,
                    min_k_lo, min_k_hi, lane, scale_log2, m_lo, m_hi, l_lo, l_hi, o);
            } else {
                tc_attn_step_16x16_d128<false>(
                    smem_q, smem_kv.bf16.k, smem_kv.bf16.v, warp_q_base, 0, valid0, 0, 0, 0, lane,
                    scale_log2, m_lo, m_hi, l_lo, l_hi, o);
            }

            const int32_t sub1_base = tile_base + 16;
            if (sub1_base < slice_end) {
                const int valid1 = min(16, slice_end - sub1_base);
                if (sub1_base < max_q_win_start) {
                    tc_attn_step_16x16_d128<true>(
                        smem_q, smem_kv.bf16.k, smem_kv.bf16.v, warp_q_base, 16, valid1, sub1_base,
                        min_k_lo, min_k_hi, lane, scale_log2, m_lo, m_hi, l_lo, l_hi, o);
                } else {
                    tc_attn_step_16x16_d128<false>(
                        smem_q, smem_kv.bf16.k, smem_kv.bf16.v, warp_q_base, 16, valid1, 0, 0, 0,
                        lane, scale_log2, m_lo, m_hi, l_lo, l_hi, o);
                }
            }
        }

        if (tile_base + kBc < slice_end || do_block) {
            __syncthreads();
        }
    }

    // 2. Bidirectional draft block [0, K) from k_block / v_block (handled on split 0 or split_k=1).
    if (do_block) {
        const int col_chunk = tid & 15;
        const int r_grp = tid >> 4;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int kj = it * 8 + r_grp;
            const int col_swiz = (col_chunk ^ (kj & 7)) * 8;
            if (kj < K) {
                const int64_t kv_off =
                    (static_cast<int64_t>(b * K + kj) * params.num_kv_heads + kvh) * kHeadDim +
                    col_chunk * 8;
                *reinterpret_cast<uint4*>(&smem_kv.bf16.k[kj][col_swiz]) =
                    gqa_detail::ld_global_ca_u4(params.k_block + kv_off);
                *reinterpret_cast<uint4*>(&smem_kv.bf16.v[kj][col_swiz]) =
                    gqa_detail::ld_global_ca_u4(params.v_block + kv_off);
            } else {
                *reinterpret_cast<uint4*>(&smem_kv.bf16.k[kj][col_swiz]) =
                    make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem_kv.bf16.v[kj][col_swiz]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (warp_has_q) {
            tc_attn_step_16x16_d128<false>(
                smem_q, smem_kv.bf16.k, smem_kv.bf16.v, warp_q_base, 0, K, 0, 0, 0, lane,
                scale_log2, m_lo, m_hi, l_lo, l_hi, o);
        }
    }

    // ------------------------------------------------------------------------
    // Epilogue: each warp already holds its complete 16 Q rows (0 cross-warp merge!)
    // ------------------------------------------------------------------------
    __syncthreads();

    if constexpr (kSplitK) {
        gqa_detail::pdl_trigger_launch();
        if (!warp_has_q) return;

        // Stage 8 rows at a time in smem_kv.stage_o[warp][8][128] for 100% coalesced float4 stores.
        const int sw = (grp & 7) << 3;
        const int d_base = lane * 4;

        // First 8 rows: r_loc = 0..7 (grp)
        if (tid_in_grp == 0) {
            const int r = warp_q_base + grp;
            const int ki = r >> 2;
            const int g = r & 3;
            if (ki < K) {
                const int64_t ml_idx =
                    (static_cast<int64_t>(b * K + ki) * params.num_q_heads + kvh * kGqaGroup + g) *
                        split_k +
                    split_id;
                partial_m[ml_idx] = m_lo;
                partial_l[ml_idx] = l_lo;
            }
        }
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int d = t * 8 + tid_in_grp * 2;
            *reinterpret_cast<float2*>(&smem_kv.stage_o[warp][grp][d ^ sw]) =
                make_float2(o[t][0], o[t][1]);
        }
        __syncwarp();
        #pragma unroll
        for (int r8 = 0; r8 < 8; ++r8) {
            const int r = warp_q_base + r8;
            const int ki = r >> 2;
            const int g = r & 3;
            if (ki < K) {
                const int64_t ml_idx =
                    (static_cast<int64_t>(b * K + ki) * params.num_q_heads + kvh * kGqaGroup + g) *
                        split_k +
                    split_id;
                const int d_sw = d_base ^ ((r8 & 7) << 3);
                *reinterpret_cast<float4*>(partial_o + ml_idx * kHeadDim + d_base) =
                    *reinterpret_cast<const float4*>(&smem_kv.stage_o[warp][r8][d_sw]);
            }
        }
        __syncwarp();

        // Next 8 rows: r_loc = 8..15 (grp + 8)
        if (tid_in_grp == 0) {
            const int r = warp_q_base + grp + 8;
            const int ki = r >> 2;
            const int g = r & 3;
            if (ki < K) {
                const int64_t ml_idx =
                    (static_cast<int64_t>(b * K + ki) * params.num_q_heads + kvh * kGqaGroup + g) *
                        split_k +
                    split_id;
                partial_m[ml_idx] = m_hi;
                partial_l[ml_idx] = l_hi;
            }
        }
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int d = t * 8 + tid_in_grp * 2;
            *reinterpret_cast<float2*>(&smem_kv.stage_o[warp][grp][d ^ sw]) =
                make_float2(o[t][2], o[t][3]);
        }
        __syncwarp();
        #pragma unroll
        for (int r8 = 0; r8 < 8; ++r8) {
            const int r = warp_q_base + 8 + r8;
            const int ki = r >> 2;
            const int g = r & 3;
            if (ki < K) {
                const int64_t ml_idx =
                    (static_cast<int64_t>(b * K + ki) * params.num_q_heads + kvh * kGqaGroup + g) *
                        split_k +
                    split_id;
                const int d_sw = d_base ^ ((r8 & 7) << 3);
                *reinterpret_cast<float4*>(partial_o + ml_idx * kHeadDim + d_base) =
                    *reinterpret_cast<const float4*>(&smem_kv.stage_o[warp][r8][d_sw]);
            }
        }
    } else {
        if (params.pdl_trigger) {
            gqa_detail::pdl_trigger_launch();
        }
        if (!warp_has_q) return;

        const float inv_l_lo = (l_lo > 0.0f) ? gqa_detail::fast_rcp_pos_f32(l_lo) : 0.0f;
        const float inv_l_hi = (l_hi > 0.0f) ? gqa_detail::fast_rcp_pos_f32(l_hi) : 0.0f;

        const int sw_lo = (grp & 7) << 3;
        const int sw_hi = ((grp + 8) & 7) << 3;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int d = t * 8 + tid_in_grp * 2;
            *reinterpret_cast<Word*>(&smem_q[warp_q_base + grp][d ^ sw_lo]) =
                pack_bf16x2_u32(o[t][0] * inv_l_lo, o[t][1] * inv_l_lo);
            *reinterpret_cast<Word*>(&smem_q[warp_q_base + grp + 8][d ^ sw_hi]) =
                pack_bf16x2_u32(o[t][2] * inv_l_hi, o[t][3] * inv_l_hi);
        }
        __syncwarp();

        const int d_base = lane * 4;
        #pragma unroll
        for (int r_loc = 0; r_loc < 16; ++r_loc) {
            const int r = warp_q_base + r_loc;
            const int ki = r >> 2;
            const int g = r & 3;
            if (ki < K) {
                const int qh = kvh * kGqaGroup + g;
                const int d_sw = d_base ^ ((r_loc & 7) << 3);
                *reinterpret_cast<uint2*>(
                    params.out +
                    (static_cast<int64_t>(b * K + ki) * params.num_q_heads + qh) * kHeadDim +
                    d_base) = *reinterpret_cast<const uint2*>(&smem_q[r][d_sw]);
            }
        }
    }
}

// ============================================================================
// PART B - Kernel 2: General DFlash2 Bidirectional-Block + Prefix Context Kernel
// Supports arbitrary block_size, gqa_group, and kHeadDim in {64, 128, 256}.
// Grid: (split_k, num_q_heads, batch_size * block_size), Block: 128 (4 warps).
// ============================================================================
template <bool kSplitK, int kHeadDim>
__global__ __launch_bounds__(128, 4) void dflash2_gqa_general_kernel(
    DFlash2GqaAttnParams params,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t split_k) {
    constexpr int kElems = kHeadDim / 32;

    const int split_id = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int q_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int K = params.block_size;
    const int b = q_idx / K;
    const int ki = q_idx - b * K;
    const int gqa_group = params.num_q_heads / params.num_kv_heads;
    const int kvh = qh / gqa_group;

    const int32_t slot = __ldg(&params.slot_ids[b]);
    const int32_t ctx_len = __ldg(&params.ctx_lens[b]);
    const int32_t ctx_end = (ctx_len > 0) ? ctx_len : 0;
    // Exact per-query-token window boundary (#97): k_pos >= ctx_end + ki - (sliding_window - 1)
    int32_t ctx_start =
        (params.sliding_window > 0) ? (ctx_end + ki - (params.sliding_window - 1)) : 0;
    if (ctx_start < 0) ctx_start = 0;
    if (ctx_start > ctx_end) ctx_start = ctx_end;
    const bool do_block = (!kSplitK) || (split_id == 0);
    int32_t slice_start = ctx_start;
    int32_t slice_end = ctx_end;
    if constexpr (kSplitK) {
        const int32_t num_ctx = ctx_end - ctx_start;
        const int32_t raw_chunk = (num_ctx + split_k - 1) / split_k;
        const int32_t chunk = (raw_chunk + 3) & ~3;
        const int64_t s0 = static_cast<int64_t>(ctx_start) + static_cast<int64_t>(split_id) * chunk;
        slice_start = (s0 < ctx_end) ? static_cast<int32_t>(s0) : ctx_end;
        const int64_t s1 = s0 + chunk;
        slice_end = (s1 < ctx_end) ? static_cast<int32_t>(s1) : ctx_end;

        if (slice_start >= slice_end && !do_block) {
            if (params.pdl_wait) {
                gqa_detail::pdl_wait_primary();
            }
            gqa_detail::pdl_trigger_launch();
            if (tid == 0) {
                const int64_t ml_idx =
                    (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * split_k + split_id;
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
            return;
        }
    } else {
        (void)split_id;
        (void)partial_o;
        (void)partial_m;
        (void)partial_l;
        (void)split_k;
    }

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    const int d_off = lane * kElems;
    const BF16* q_row =
        params.q + (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * kHeadDim;

    float q_reg[kElems];
    float o_reg[kElems];
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        q_reg[i] = __bfloat162float(q_row[d_off + i]);
        o_reg[i] = 0.0f;
    }

    const float scale_log2 = params.attn_scale * gqa_detail::kLog2E;
    const FastDivMod dm(params.ctx_kv.window_size);

    float m_w = -INFINITY;
    float l_w = 0.0f;

    // 1. Prefix context [slice_start, slice_end)
    for (int32_t pos = slice_start + warp; pos < slice_end; pos += 4) {
        const BF16* k_ptr = nullptr;
        const BF16* v_ptr = nullptr;
        resolve_swa_kv_ptrs(params.ctx_kv, dm, slot, pos, kvh, k_ptr, v_ptr);
        float dot = 0.0f;
        float v_reg[kElems];
        #pragma unroll
        for (int i = 0; i < kElems; ++i) {
            dot = fmaf(q_reg[i], __bfloat162float(k_ptr[d_off + i]), dot);
            v_reg[i] = __bfloat162float(v_ptr[d_off + i]);
        }
        const float s = gqa_detail::warp_sum(dot) * scale_log2;
        const float m_new = fmaxf(m_w, s);
        const float alpha = (m_w == -INFINITY)
            ? 0.0f
            : ((m_new == m_w) ? 1.0f : gqa_detail::ex2_approx_ftz_f32(m_w - m_new));
        const float p = gqa_detail::ex2_approx_ftz_f32(s - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int i = 0; i < kElems; ++i) {
            o_reg[i] = fmaf(p, v_reg[i], o_reg[i] * alpha);
        }
    }

    // 2. Bidirectional draft block [0, K)
    if (do_block) {
        for (int32_t kj = warp; kj < K; kj += 4) {
            const int64_t kv_off =
                (static_cast<int64_t>(b * K + kj) * params.num_kv_heads + kvh) * kHeadDim;
            const BF16* k_ptr = params.k_block + kv_off;
            const BF16* v_ptr = params.v_block + kv_off;
            float dot = 0.0f;
            float v_reg[kElems];
            #pragma unroll
            for (int i = 0; i < kElems; ++i) {
                dot = fmaf(q_reg[i], __bfloat162float(k_ptr[d_off + i]), dot);
                v_reg[i] = __bfloat162float(v_ptr[d_off + i]);
            }
            const float s = gqa_detail::warp_sum(dot) * scale_log2;
            const float m_new = fmaxf(m_w, s);
            const float alpha = (m_w == -INFINITY)
                ? 0.0f
                : ((m_new == m_w) ? 1.0f : gqa_detail::ex2_approx_ftz_f32(m_w - m_new));
            const float p = gqa_detail::ex2_approx_ftz_f32(s - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;
            #pragma unroll
            for (int i = 0; i < kElems; ++i) {
                o_reg[i] = fmaf(p, v_reg[i], o_reg[i] * alpha);
            }
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][kHeadDim];

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        s_o[warp][d_off + i] = o_reg[i];
    }
    __syncthreads();

    if constexpr (kSplitK) {
        gqa_detail::pdl_trigger_launch();
    }

    const int64_t ml_idx = kSplitK
        ? ((static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * split_k + split_id)
        : 0;
    BF16* out_row = kSplitK
        ? nullptr
        : (params.out + (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * kHeadDim);
    merge_warp4_smem_outputs<kSplitK, true, kHeadDim>(
        s_m, s_l, &s_o[0][0], kHeadDim, tid,
        partial_o, partial_m, partial_l, ml_idx,
        out_row, nullptr, GqaGateActivation::None, params.pdl_trigger);
}

// ============================================================================
// PART B - Kernel 3: Arbitrary head_dim Dynamic-SMEM Fallback for DFlash2
// ============================================================================
template <bool kSplitK>
__global__ __launch_bounds__(128, 2) void dflash2_gqa_general_dyn_kernel(
    DFlash2GqaAttnParams params,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t split_k) {
    extern __shared__ float dyn_smem[];

    const int split_id = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int q_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int head_dim = params.head_dim;
    const int K = params.block_size;
    const int b = q_idx / K;
    const int ki = q_idx - b * K;
    const int gqa_group = params.num_q_heads / params.num_kv_heads;
    const int kvh = qh / gqa_group;

    const int32_t slot = __ldg(&params.slot_ids[b]);
    const int32_t ctx_len = __ldg(&params.ctx_lens[b]);
    const int32_t ctx_end = (ctx_len > 0) ? ctx_len : 0;
    // Exact per-query-token window boundary (#97): k_pos >= ctx_end + ki - (sliding_window - 1)
    int32_t ctx_start =
        (params.sliding_window > 0) ? (ctx_end + ki - (params.sliding_window - 1)) : 0;
    if (ctx_start < 0) ctx_start = 0;
    if (ctx_start > ctx_end) ctx_start = ctx_end;
    const bool do_block = (!kSplitK) || (split_id == 0);
    int32_t slice_start = ctx_start;
    int32_t slice_end = ctx_end;
    if constexpr (kSplitK) {
        const int32_t num_ctx = ctx_end - ctx_start;
        const int32_t raw_chunk = (num_ctx + split_k - 1) / split_k;
        const int32_t chunk = (raw_chunk + 3) & ~3;
        const int64_t s0 = static_cast<int64_t>(ctx_start) + static_cast<int64_t>(split_id) * chunk;
        slice_start = (s0 < ctx_end) ? static_cast<int32_t>(s0) : ctx_end;
        const int64_t s1 = s0 + chunk;
        slice_end = (s1 < ctx_end) ? static_cast<int32_t>(s1) : ctx_end;

        if (slice_start >= slice_end && !do_block) {
            if (params.pdl_wait) {
                gqa_detail::pdl_wait_primary();
            }
            gqa_detail::pdl_trigger_launch();
            if (tid == 0) {
                const int64_t ml_idx =
                    (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * split_k + split_id;
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
            return;
        }
    } else {
        (void)split_id;
        (void)partial_o;
        (void)partial_m;
        (void)partial_l;
        (void)split_k;
    }

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    float* s_m = dyn_smem;
    float* s_l = s_m + 4;
    float* s_q = s_l + 4;
    float* s_o = s_q + head_dim;
    float* my_o = s_o + warp * head_dim;

    const BF16* q_row =
        params.q + (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * head_dim;
    for (int d = tid; d < head_dim; d += 128) {
        s_q[d] = __bfloat162float(q_row[d]);
    }
    for (int d = lane; d < head_dim; d += 32) {
        my_o[d] = 0.0f;
    }
    __syncthreads();

    const float scale_log2 = params.attn_scale * gqa_detail::kLog2E;
    const FastDivMod dm(params.ctx_kv.window_size);

    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (int32_t pos = slice_start + warp; pos < slice_end; pos += 4) {
        const BF16* k_ptr = nullptr;
        const BF16* v_ptr = nullptr;
        resolve_swa_kv_ptrs(params.ctx_kv, dm, slot, pos, kvh, k_ptr, v_ptr);
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot = fmaf(s_q[d], __bfloat162float(k_ptr[d]), dot);
        }
        const float s = gqa_detail::warp_sum(dot) * scale_log2;
        const float m_new = fmaxf(m_w, s);
        const float alpha = (m_w == -INFINITY)
            ? 0.0f
            : ((m_new == m_w) ? 1.0f : gqa_detail::ex2_approx_ftz_f32(m_w - m_new));
        const float p = gqa_detail::ex2_approx_ftz_f32(s - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        for (int d = lane; d < head_dim; d += 32) {
            my_o[d] = fmaf(p, __bfloat162float(v_ptr[d]), my_o[d] * alpha);
        }
    }

    if (do_block) {
        for (int32_t kj = warp; kj < K; kj += 4) {
            const int64_t kv_off =
                (static_cast<int64_t>(b * K + kj) * params.num_kv_heads + kvh) * head_dim;
            const BF16* k_ptr = params.k_block + kv_off;
            const BF16* v_ptr = params.v_block + kv_off;
            float dot = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                dot = fmaf(s_q[d], __bfloat162float(k_ptr[d]), dot);
            }
            const float s = gqa_detail::warp_sum(dot) * scale_log2;
            const float m_new = fmaxf(m_w, s);
            const float alpha = (m_w == -INFINITY)
                ? 0.0f
                : ((m_new == m_w) ? 1.0f : gqa_detail::ex2_approx_ftz_f32(m_w - m_new));
            const float p = gqa_detail::ex2_approx_ftz_f32(s - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;
            for (int d = lane; d < head_dim; d += 32) {
                my_o[d] = fmaf(p, __bfloat162float(v_ptr[d]), my_o[d] * alpha);
            }
        }
    }

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    __syncthreads();

    if constexpr (kSplitK) {
        gqa_detail::pdl_trigger_launch();
    }

    const int64_t ml_idx = kSplitK
        ? ((static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * split_k + split_id)
        : 0;
    BF16* out_row = kSplitK
        ? nullptr
        : (params.out + (static_cast<int64_t>(q_idx) * params.num_q_heads + qh) * head_dim);
    merge_warp4_smem_outputs<kSplitK, false, 0>(
        s_m, s_l, s_o, head_dim, tid,
        partial_o, partial_m, partial_l, ml_idx,
        out_row, nullptr, GqaGateActivation::None, params.pdl_trigger);
}

// ============================================================================
// High-Throughput SM120a Decode (Bc=64 Warp-Private Zero-Sync)
// & Joint Kt=4 Multi-Query Verify + FP16-MMA Zero-Cvt NVFP4 Fast Path.
// Compiled GPU instruction guarantees: STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.
// ============================================================================
struct W25Tile {
    int64_t base;
    int64_t other;
    int64_t stride;
    int32_t cut;

    __device__ __forceinline__ int64_t offset(int32_t row) const {
        return (row < cut ? base : other) + static_cast<int64_t>(row) * stride;
    }
};

template <GqaKvMode kKvMode>
__device__ __forceinline__ W25Tile w25_locate_tile(
    const GqaDecodeParams& p, int32_t slot, int32_t kvh, int32_t pos, int32_t len) {
    if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
        const auto& v = p.swa_kv;
        const int32_t n = v.window_size;
        const int32_t off = ((n & (n - 1)) == 0) ? (pos & (n - 1)) : (pos % n);
        const int64_t base = static_cast<int64_t>(slot) * v.slot_stride_elems +
                             static_cast<int64_t>(v.layer_idx) * v.layer_stride_elems +
                             static_cast<int64_t>(kvh) * v.head_stride_elems +
                             static_cast<int64_t>(off) * v.token_stride_elems;
        return {base, base - static_cast<int64_t>(n) * v.token_stride_elems,
                v.token_stride_elems, n - off};
    } else if constexpr (kKvMode == GqaKvMode::GlobalPagedBf16) {
        const auto& b = p.paged_bf16_kv;
        const int32_t n = b.page_tokens;
        const int32_t page = (n == 256) ? (pos >> 8) : (pos / n);
        const int32_t off = pos - page * n;
        const int32_t cut = n - off;
        const int32_t* table =
            b.page_table + static_cast<int64_t>(slot) * b.max_pages_per_seq + page;
        const int32_t phys = __ldg(table);
        const int32_t next = (len > cut) ? __ldg(table + 1) : phys;
        const int64_t bias = static_cast<int64_t>(b.layer_idx) * b.layer_stride_elems +
                             static_cast<int64_t>(kvh) * b.head_stride_elems;
        return {bias + static_cast<int64_t>(phys) * b.page_stride_elems +
                    static_cast<int64_t>(off) * b.token_stride_elems,
                bias + static_cast<int64_t>(next) * b.page_stride_elems -
                    static_cast<int64_t>(cut) * b.token_stride_elems,
                b.token_stride_elems, cut};
    } else {
        const auto& f = p.paged_nvfp4_kv;
        const int32_t n = f.page_tokens;
        const int32_t page = (n == 256) ? (pos >> 8) : (pos / n);
        const int32_t off = pos - page * n;
        const int32_t cut = n - off;
        const int32_t* table =
            f.page_table + static_cast<int64_t>(slot) * f.max_pages_per_seq + page;
        const int32_t phys = __ldg(table);
        const int32_t next = (len > cut) ? __ldg(table + 1) : phys;
        const int64_t bias = static_cast<int64_t>(f.layer_idx) * f.layer_stride_bytes +
                             static_cast<int64_t>(kvh) * f.head_stride_bytes;
        return {bias + static_cast<int64_t>(phys) * f.page_stride_bytes +
                    static_cast<int64_t>(off) * f.token_stride_bytes,
                bias + static_cast<int64_t>(next) * f.page_stride_bytes -
                    static_cast<int64_t>(cut) * f.token_stride_bytes,
                f.token_stride_bytes, cut};
    }
}

template <GqaKvMode kKvMode, int kN>
__device__ __forceinline__ bool w25_stage_q(
    const BF16* src, BF16 (*dst)[128], int tid, bool active) {
    uint4 data[kN];
    Word high = 0u;
    (void)high;
    if (active) {
        #pragma unroll
        for (int j = 0; j < kN; ++j) {
            const uint4 a = gqa_detail::ld_global_ca_u4(src + (tid + (256 / kN) * j) * 8);
            data[j] = a;
#if Q4_GQA_HAS_E2M1_CVT
            if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
                high = max(high, max(max(gqa_detail::max_abs_bf16x2(a.x), gqa_detail::max_abs_bf16x2(a.y)),
                                     max(gqa_detail::max_abs_bf16x2(a.z), gqa_detail::max_abs_bf16x2(a.w))));
            }
#endif
        }
    }
    bool half_path = false;
#if Q4_GQA_HAS_E2M1_CVT
    if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
        half_path = !__syncthreads_or(high > 0x4680u);
    }
#endif
    if (active) {
        #pragma unroll
        for (int j = 0; j < kN; ++j) {
            const int r = (tid >> 4) + (16 / kN) * j;
            const int c = (tid & 15) * 8;
            const uint4 a = data[j];
            *reinterpret_cast<uint4*>(&dst[r][swizzle_col8(r, c)]) = half_path
                ? make_uint4(gqa_detail::bf16x2_to_f16x2(a.x), gqa_detail::bf16x2_to_f16x2(a.y),
                             gqa_detail::bf16x2_to_f16x2(a.z), gqa_detail::bf16x2_to_f16x2(a.w))
                : a;
        }
    }
    return half_path;
}

template <bool kHalf>
__device__ __forceinline__ void w25_expand_store32(
    uint4 data, uint16_t scales, uint4* dst, int sw) {
#if Q4_GQA_HAS_E2M1_CVT
    if constexpr (kHalf) {
        Word s;
        asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(s) : "h"(scales));
        const Word lo = __byte_perm(s, s, 0x1010u);
        const Word hi = __byte_perm(s, s, 0x3232u);
        dst[sw ^ 0] = gqa_detail::expand8_f16(data.x, lo);
        dst[sw ^ 1] = gqa_detail::expand8_f16(data.y, lo);
        dst[sw ^ 2] = gqa_detail::expand8_f16(data.z, hi);
        dst[sw ^ 3] = gqa_detail::expand8_f16(data.w, hi);
        return;
    }
#endif
    uint4 y[4];
    gqa_detail::dequant_nvfp4_32_to_bf16(
        data, static_cast<uint8_t>(scales & 0xFFu), static_cast<uint8_t>(scales >> 8), y);
    dst[sw ^ 0] = y[0];
    dst[sw ^ 1] = y[1];
    dst[sw ^ 2] = y[2];
    dst[sw ^ 3] = y[3];
}

__device__ __forceinline__ void w25_copy16_async(BF16* dst, const BF16* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
                    "l"(src),
                    "r"(valid ? 16 : 0)
                 : "memory");
}

template <GqaKvMode kKvMode, bool kHalf, int kRows, int kThreads>
__device__ __forceinline__ void w25_load_kv(
    const GqaDecodeParams& p, int32_t slot, int32_t kvh, int32_t base, int32_t len,
    BF16 (*k)[128], BF16 (*v)[128]) {
    const int tid = static_cast<int>(threadIdx.x) & (kThreads - 1);
    const W25Tile tile = w25_locate_tile<kKvMode>(p, slot, kvh, base, len);
    if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
        const int col = tid & 3;
        #pragma unroll
        for (int j = 0; j < (kRows * 4) / kThreads; ++j) {
            const int r = ((tid >> 2) & (kRows - 1)) + j * (kThreads / 4);
            const int sw = (col * 4) ^ (r & 7);
            uint4 pk{}, pv{};
            uint16_t sk = 0, sv = 0;
            if (r < len) {
                const uint8_t* entry = p.paged_nvfp4_kv.kv_base + tile.offset(r);
                pk = __ldg(reinterpret_cast<const uint4*>(entry + kGqaNvfp4KDataOffset) + col);
                pv = __ldg(reinterpret_cast<const uint4*>(entry + kGqaNvfp4VDataOffset) + col);
                sk = __ldg(reinterpret_cast<const uint16_t*>(entry + kGqaNvfp4KScaleOffset) + col);
                sv = __ldg(reinterpret_cast<const uint16_t*>(entry + kGqaNvfp4VScaleOffset) + col);
            }
            w25_expand_store32<kHalf>(pk, sk, reinterpret_cast<uint4*>(k[r]), sw);
            asm volatile("" ::: "memory");
            w25_expand_store32<kHalf>(pv, sv, reinterpret_cast<uint4*>(v[r]), sw);
        }
    } else {
        constexpr bool is_ring = (kKvMode == GqaKvMode::LocalSwaBf16);
        const BF16* kb = static_cast<const BF16*>(is_ring ? p.swa_kv.k_base : p.paged_bf16_kv.k_base);
        const BF16* vb = static_cast<const BF16*>(is_ring ? p.swa_kv.v_base : p.paged_bf16_kv.v_base);
        const int col = (tid & 15) * 8;
        #pragma unroll
        for (int j = 0; j < (kRows * 16) / kThreads; ++j) {
            const int r = (tid >> 4) + j * (kThreads / 16);
            const int sw = swizzle_col8(r, col);
            const int64_t off = tile.offset(r < len ? r : 0) + col;
            w25_copy16_async(&k[r][sw], kb + off, r < len);
            w25_copy16_async(&v[r][sw], vb + off, r < len);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    }
}

struct W25PackedPrefetch {
    uint4 k;
    uint4 v;
    uint16_t sk;
    uint16_t sv;
};

__device__ __forceinline__ W25PackedPrefetch w25_prefetch_nvfp4(
    const GqaDecodeParams& p, int32_t slot, int32_t kvh, int32_t pos, int32_t end) {
    W25PackedPrefetch next{};
    if (pos < end) {
        const auto& f = p.paged_nvfp4_kv;
        const int32_t page = (f.page_tokens == 256) ? (pos >> 8) : (pos / f.page_tokens);
        const int32_t off = pos - page * f.page_tokens;
        const int32_t phys =
            __ldg(f.page_table + static_cast<int64_t>(slot) * f.max_pages_per_seq + page);
        const uint8_t* entry = f.kv_base +
                               static_cast<int64_t>(phys) * f.page_stride_bytes +
                               static_cast<int64_t>(off) * f.token_stride_bytes +
                               static_cast<int64_t>(f.layer_idx) * f.layer_stride_bytes +
                               static_cast<int64_t>(kvh) * f.head_stride_bytes;
        const int col = static_cast<int>(threadIdx.x) & 3;
        next.k = gqa_detail::ld_global_ca_u4(entry + kGqaNvfp4KDataOffset + col * 16);
        next.v = gqa_detail::ld_global_ca_u4(entry + kGqaNvfp4VDataOffset + col * 16);
        next.sk = __ldg(reinterpret_cast<const uint16_t*>(entry + kGqaNvfp4KScaleOffset) + col);
        next.sv = __ldg(reinterpret_cast<const uint16_t*>(entry + kGqaNvfp4VScaleOffset) + col);
    }
    return next;
}

// Single-Token Decode Kernel (head_dim == 128, gqa_group == 16, Bc = 64):
// - 4 warps x 16 warp-private KV rows = ZERO __syncthreads() inside the entire KV loop!
// - Hoisted 1-or-2 page tile locator + cp.async (BF16) + FP16-MMA zero-cvt NVFP4 (SM120a)!
// - 3 CTAs/SM (__maxnreg__(168), 32 KiB SMEM union, 0 spills!).
template <GqaKvMode kKvMode, bool kDirect>
__global__ __maxnreg__(168) void gqa_decode_tc16_stage1_w25_kernel(
    GqaDecodeParams params,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t split_k) {
    constexpr int kBc = 64;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = lane >> 2;
    const int pair = lane & 3;
    const int split = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    const int32_t slot = __ldg(params.slot_ids + b);
    const int32_t end = max(0, __ldg(params.kv_lens + b));
    const int32_t start = (params.sliding_window > 0) ? max(0, end - params.sliding_window) : 0;
    const int64_t head0 = static_cast<int64_t>(b) * params.num_q_heads + kvh * 16;

    int32_t lo = start;
    int32_t hi = end;
    if constexpr (!kDirect) {
        const int32_t tiles = (end - start + kBc - 1) / kBc;
        const int32_t per = tiles / split_k;
        const int32_t extra = tiles - per * split_k;
        lo += (split * per + min(split, extra)) * kBc;
        hi = min(end, lo + (per + (split < extra ? 1 : 0)) * kBc);
        if (lo >= hi) {
            gqa_detail::pdl_trigger_launch();
            if (tid < 16) {
                const int64_t idx = (head0 + tid) * split_k + split;
                partial_m[idx] = -INFINITY;
                partial_l[idx] = 0.0f;
            }
            return;
        }
    } else if (lo >= hi) {
        if (params.pdl_trigger) gqa_detail::pdl_trigger_launch();
        for (int idx = tid; idx < 16 * 128; idx += 128) {
            params.out[head0 * 128 + idx] = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    __shared__ alignas(16) union {
        struct { BF16 k[kBc][128], v[kBc][128]; } kv;
        struct {
            float4 ml[4][8];
            float4 peer[4][3][4][32];
        } merge;
    } smem;

    const bool half_path = w25_stage_q<kKvMode, 2>(params.q + head0 * 128, smem.kv.k, tid, true);
    __syncthreads();
    uint4 q[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = lane & 15;
        const int c = j * 16 + ((lane & 16) >> 1);
        gqa_detail::ldmatrix_x4_b16(
            q[j].x, q[j].y, q[j].z, q[j].w, &smem.kv.k[r][swizzle_col8(r, c)]);
    }
    __syncthreads(); // all warps finished reading Q, reuse shared buffer for warp-private K/V

    float4 o[16] = {};
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const float scale = params.attn_scale * gqa_detail::kLog2E;

    auto consume = [&]<bool kHalf>() {
        for (int32_t base = lo + warp * 16; base < hi; base += kBc) {
            const int32_t valid = min(16, hi - base);
            __syncwarp();
            w25_load_kv<kKvMode, kHalf, 16, 32>(
                params, slot, kvh, base, valid, smem.kv.k + warp * 16, smem.kv.v + warp * 16);
            __syncwarp();

            float4 s[2] = {};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = warp * 16 + (lane & 7) + ((lane & 16) >> 1);
                const int c = j * 16 + (lane & 8);
                uint4 k;
                gqa_detail::ldmatrix_x4_b16(
                    k.x, k.y, k.z, k.w, &smem.kv.k[r][swizzle_col8(r, c)]);
                gqa_detail::mma_m16n8k16<kHalf>(
                    s[0].x, s[0].y, s[0].z, s[0].w, q[j].x, q[j].y, q[j].z, q[j].w, k.x, k.y);
                gqa_detail::mma_m16n8k16<kHalf>(
                    s[1].x, s[1].y, s[1].z, s[1].w, q[j].x, q[j].y, q[j].z, q[j].w, k.z, k.w);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                s[j].x *= scale; s[j].y *= scale;
                s[j].z *= scale; s[j].w *= scale;
            }
            if (valid < 16) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (2 * pair + j * 8 >= valid) { s[j].x = -INFINITY; s[j].z = -INFINITY; }
                    if (2 * pair + j * 8 + 1 >= valid) { s[j].y = -INFINITY; s[j].w = -INFINITY; }
                }
            }
            float n0 = fmaxf(fmaxf(s[0].x, s[0].y), fmaxf(s[1].x, s[1].y));
            float n1 = fmaxf(fmaxf(s[0].z, s[0].w), fmaxf(s[1].z, s[1].w));
            n0 = fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, 1));
            n0 = fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, 2));
            n1 = fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, 1));
            n1 = fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, 2));
            n0 = fmaxf(n0, m0);
            n1 = fmaxf(n1, m1);
            const float a0 = gqa_detail::ex2_approx_ftz_f32(m0 - n0);
            const float a1 = gqa_detail::ex2_approx_ftz_f32(m1 - n1);
            m0 = n0;
            m1 = n1;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                s[j].x = gqa_detail::ex2_approx_ftz_f32(s[j].x - n0);
                s[j].y = gqa_detail::ex2_approx_ftz_f32(s[j].y - n0);
                s[j].z = gqa_detail::ex2_approx_ftz_f32(s[j].z - n1);
                s[j].w = gqa_detail::ex2_approx_ftz_f32(s[j].w - n1);
            }
            l0 = fmaf(l0, a0, (s[0].x + s[0].y) + (s[1].x + s[1].y));
            l1 = fmaf(l1, a1, (s[0].z + s[0].w) + (s[1].z + s[1].w));
            const uint4 p = make_uint4(
                gqa_detail::pack_pair<kHalf>(s[0].x, s[0].y),
                gqa_detail::pack_pair<kHalf>(s[0].z, s[0].w),
                gqa_detail::pack_pair<kHalf>(s[1].x, s[1].y),
                gqa_detail::pack_pair<kHalf>(s[1].z, s[1].w));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = warp * 16 + (lane & 15);
                const int c = 16 * j + ((lane & 16) >> 1);
                uint4 v;
                gqa_detail::ldmatrix_x4_trans_b16(
                    v.x, v.y, v.z, v.w, &smem.kv.v[r][swizzle_col8(r, c)]);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float4& x = o[2 * j + h];
                    x.x *= a0; x.y *= a0; x.z *= a1; x.w *= a1;
                    gqa_detail::mma_m16n8k16<kHalf>(
                        x.x, x.y, x.z, x.w, p.x, p.y, p.z, p.w, h ? v.z : v.x, h ? v.w : v.y);
                }
            }
        }
    };

#if Q4_GQA_HAS_E2M1_CVT
    if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
        if (half_path) consume.template operator()<true>();
        else consume.template operator()<false>();
    } else {
        consume.template operator()<false>();
    }
#else
    (void)half_path;
    consume.template operator()<false>();
#endif

    __syncthreads();
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (pair == 0) {
        smem.merge.ml[warp][row] = make_float4(m0, m1, l0, l1);
    }
    float4 own[4] = {};
    #pragma unroll
    for (int dest = 0; dest < 4; ++dest) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (dest == warp) own[j] = o[dest * 4 + j];
            else smem.merge.peer[dest][(warp ^ dest) - 1][j][lane] = o[dest * 4 + j];
        }
    }
    __syncthreads();

    if constexpr (!kDirect) {
        gqa_detail::pdl_trigger_launch();
    } else if (params.pdl_trigger &&
               (params.gate == nullptr || params.gate_act == GqaGateActivation::None)) {
        gqa_detail::pdl_trigger_launch();
    }

    float4 ml[4];
    ml[0] = make_float4(m0, m1, l0, l1);
    #pragma unroll
    for (int src = 1; src < 4; ++src) {
        ml[src] = smem.merge.ml[warp ^ src][row];
    }
    const bool gated = kDirect && (params.gate != nullptr) &&
                       (params.gate_act != GqaGateActivation::None);

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = row + h * 8;
        const int64_t idx = (head0 + r) * split_k + split;
        float m = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 4; ++i) m = fmaxf(m, h ? ml[i].y : ml[i].x);
        float w[4], l = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float mi = h ? ml[i].y : ml[i].x;
            w[i] = (m == -INFINITY) ? 0.0f : gqa_detail::ex2_approx_ftz_f32(mi - m);
            l = fmaf(h ? ml[i].w : ml[i].z, w[i], l);
        }
        if constexpr (!kDirect) {
            if (warp == 0 && pair == 0) {
                partial_m[idx] = m;
                partial_l[idx] = l;
            }
        }
        const float inv = (kDirect && l > 0.0f) ? gqa_detail::fast_rcp_pos_f32(l) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = warp * 32 + j * 8 + 2 * pair;
            float x = (h ? own[j].z : own[j].x) * w[0];
            float y = (h ? own[j].w : own[j].y) * w[0];
            #pragma unroll
            for (int i = 1; i < 4; ++i) {
                const float4 a = smem.merge.peer[warp][i - 1][j][lane];
                x = fmaf(h ? a.z : a.x, w[i], x);
                y = fmaf(h ? a.w : a.y, w[i], y);
            }
            if constexpr (!kDirect) {
                *reinterpret_cast<float2*>(partial_o + idx * 128 + d) = make_float2(x, y);
            } else {
                x *= inv;
                y *= inv;
                if (gated) {
                    const BF16* g = params.gate + static_cast<int64_t>(b) * params.gate_row_stride +
                                    (kvh * 16 + r) * 128 + d;
                    x *= gqa_detail::apply_gate_act_dev(__bfloat162float(g[0]), params.gate_act);
                    y *= gqa_detail::apply_gate_act_dev(__bfloat162float(g[1]), params.gate_act);
                }
                *reinterpret_cast<Word*>(params.out + (head0 + r) * 128 + d) =
                    gqa_detail::pack_pair<false>(x, y);
            }
        }
    }
    if (kDirect && gated && params.pdl_trigger) {
        gqa_detail::pdl_trigger_launch();
    }
}

// Joint Kt=4 Multi-Query KV-Sharing Speculative Verify Kernel (tokens_per_seq > 1):
// - 4 warps = 4 verify tokens x 16 Q heads = 64 Q rows sharing ONE Bc=32 K/V tile load!
// - L2-aligned grid = (ceil(K/4), split_k, B * num_kv_heads) -> effective 256x KV reuse for K=16!
// - Pipelined FP16-MMA zero-cvt NVFP4 fast path on SM120a!
// - 3 CTAs/SM (__maxnreg__(168), 32 KiB SMEM, 0 spills!).
template <GqaKvMode kKvMode, bool kDirect>
__global__ __maxnreg__(168) void gqa_verify_joint_tc16_stage1_w25_kernel(
    GqaDecodeParams params,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t split_k) {
    __shared__ alignas(16) struct {
        BF16 q[64][128];
        BF16 k[32][128];
        BF16 v[32][128];
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sid = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z) / params.num_kv_heads;
    const int kvh = static_cast<int>(blockIdx.z) - b * params.num_kv_heads;
    const int K = params.tokens_per_seq;
    const int first = static_cast<int>(blockIdx.x) * 4;
    const int ki = first + warp;
    const int qi = b * K + ki;
    const bool active = (ki < K);

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    const int32_t slot = __ldg(params.slot_ids + b);
    const int32_t prefix = __ldg(params.kv_lens + b) - K;
    const int32_t window = params.sliding_window;
    const int32_t k_end = prefix + ki + 1;
    const int32_t k_start = (window > 0) ? max(0, k_end - window) : 0;
    const int32_t union_start = (window > 0) ? max(0, prefix + first + 1 - window) : 0;
    const int32_t union_end = max(0, prefix + min(first + 4, K));

    int32_t begin = union_start;
    int32_t end = union_end;
    if constexpr (!kDirect) {
        const int32_t tiles = (union_end - union_start + 31) / 32;
        const int32_t per = tiles / split_k;
        const int32_t extra = tiles - per * split_k;
        begin += (sid * per + min(sid, extra)) * 32;
        end = min(union_end, begin + (per + (sid < extra ? 1 : 0)) * 32);
    }
    const int64_t row0 = static_cast<int64_t>(qi) * params.num_q_heads + kvh * 16;

    const bool half_path = w25_stage_q<kKvMode, 8>(
        params.q + (active ? row0 : 0) * 128, smem.q + warp * 16, lane, active && begin < end);

    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float o[16][4] = {};
    const float scale = params.attn_scale * gqa_detail::kLog2E;
    const int qr = lane & 15;
    const int qc = (lane & 16) >> 1;
    const int kr = (lane & 7) + qc;
    const int kc = lane & 8;
    const int pair = 2 * (lane & 3);

    auto consume = [&]<bool kHalf>() {
        constexpr bool pipeline = kHalf && (kKvMode == GqaKvMode::GlobalPagedNvfp4);
        const int rkv = tid >> 2;
        W25PackedPrefetch pending{};
        if constexpr (pipeline) {
            pending = w25_prefetch_nvfp4(params, slot, kvh, begin + rkv, end);
        }
        for (int32_t base = begin; base < end; base += 32) {
            const int32_t len = min(end - base, 32);
            if constexpr (pipeline) {
                const int sw = ((tid & 3) * 4) ^ (rkv & 7);
                w25_expand_store32<true>(
                    pending.k, pending.sk, reinterpret_cast<uint4*>(smem.k[rkv]), sw);
                w25_expand_store32<true>(
                    pending.v, pending.sv, reinterpret_cast<uint4*>(smem.v[rkv]), sw);
            } else {
                w25_load_kv<kKvMode, kHalf, 32, 128>(
                    params, slot, kvh, base, len, smem.k, smem.v);
            }
            __syncthreads();
            if constexpr (pipeline) {
                pending = w25_prefetch_nvfp4(params, slot, kvh, base + 32 + rkv, end);
            }
            if (active && base < k_end && base + len > k_start) {
                float s[4][4] = {};
                #pragma unroll
                for (int d = 0; d < 128; d += 16) {
                    Word a0, a1, a2, a3;
                    gqa_detail::ldmatrix_x4_b16(
                        a0, a1, a2, a3, &smem.q[16 * warp + qr][swizzle_col8(qr, d + qc)]);
                    #pragma unroll
                    for (int j = 0; j < 4; j += 2) {
                        Word b0, b1, b2, b3;
                        gqa_detail::ldmatrix_x4_b16(
                            b0, b1, b2, b3, &smem.k[8 * j + kr][swizzle_col8(kr, d + kc)]);
                        gqa_detail::mma_m16n8k16<kHalf>(
                            s[j][0], s[j][1], s[j][2], s[j][3], a0, a1, a2, a3, b0, b1);
                        gqa_detail::mma_m16n8k16<kHalf>(
                            s[j + 1][0], s[j + 1][1], s[j + 1][2], s[j + 1][3],
                            a0, a1, a2, a3, b2, b3);
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) s[j][i] *= scale;
                }
                if (!(len == 32 && base >= k_start && base + 32 <= k_end)) {
                    const int32_t stop = min(base + len, k_end);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const int32_t pos = base + j * 8 + pair + i;
                            if (pos < k_start || pos >= stop) {
                                s[j][i] = -INFINITY;
                                s[j][i + 2] = -INFINITY;
                            }
                        }
                    }
                }

                Word p[4][2];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int i = 2 * r;
                    float maxima[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) maxima[j] = fmaxf(s[j][i], s[j][i + 1]);
                    float next = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
                    next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 1));
                    next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 2));
                    next = fmaxf(m[r], next);
                    const float alpha = gqa_detail::ex2_approx_ftz_f32(m[r] - next);
                    m[r] = next;
                    float sums[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float x = gqa_detail::ex2_approx_ftz_f32(s[j][i] - next);
                        const float y = gqa_detail::ex2_approx_ftz_f32(s[j][i + 1] - next);
                        p[j][r] = gqa_detail::pack_pair<kHalf>(x, y);
                        sums[j] = x + y;
                    }
                    l[r] = fmaf(l[r], alpha, (sums[0] + sums[1]) + (sums[2] + sums[3]));
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        o[j][i] *= alpha;
                        o[j][i + 1] *= alpha;
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    #pragma unroll
                    for (int t = 0; t < 16; t += 2) {
                        Word b0, b1, b2, b3;
                        gqa_detail::ldmatrix_x4_trans_b16(
                            b0, b1, b2, b3, &smem.v[8 * j + qr][swizzle_col8(qr, 8 * t + qc)]);
                        gqa_detail::mma_m16n8k16<kHalf>(
                            o[t][0], o[t][1], o[t][2], o[t][3],
                            p[j][0], p[j][1], p[j + 1][0], p[j + 1][1], b0, b1);
                        gqa_detail::mma_m16n8k16<kHalf>(
                            o[t + 1][0], o[t + 1][1], o[t + 1][2], o[t + 1][3],
                            p[j][0], p[j][1], p[j + 1][0], p[j + 1][1], b2, b3);
                    }
                }
            }
            __syncthreads();
        }
    };

#if Q4_GQA_HAS_E2M1_CVT
    if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
        if (half_path) consume.template operator()<true>();
        else consume.template operator()<false>();
    } else {
        consume.template operator()<false>();
    }
#else
    (void)half_path;
    consume.template operator()<false>();
#endif

    if constexpr (!kDirect) {
        gqa_detail::pdl_trigger_launch();
    }
    if (!active) {
        if (kDirect && params.pdl_trigger) gqa_detail::pdl_trigger_launch();
        return;
    }

    const bool gated = kDirect && (params.gate != nullptr) &&
                       (params.gate_act != GqaGateActivation::None);
    if (kDirect && !gated && params.pdl_trigger) {
        gqa_detail::pdl_trigger_launch();
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
        const int head = (lane >> 2) + r * 8;
        if constexpr (!kDirect) {
            const int64_t ml = (row0 + head) * split_k + sid;
            if (pair == 0) {
                partial_m[ml] = m[r];
                partial_l[ml] = l[r];
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                *reinterpret_cast<float2*>(partial_o + ml * 128 + j * 8 + pair) =
                    make_float2(o[j][2 * r], o[j][2 * r + 1]);
            }
        } else {
            const float inv = (l[r] > 0.0f) ? gqa_detail::fast_rcp_pos_f32(l[r]) : 0.0f;
            const int64_t gate_row =
                static_cast<int64_t>(qi) * params.gate_row_stride + (kvh * 16 + head) * 128;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = j * 8 + pair;
                float x = o[j][2 * r] * inv;
                float y = o[j][2 * r + 1] * inv;
                if (gated) {
                    x *= gqa_detail::apply_gate_act_dev(
                        __bfloat162float(params.gate[gate_row + d]), params.gate_act);
                    y *= gqa_detail::apply_gate_act_dev(
                        __bfloat162float(params.gate[gate_row + d + 1]), params.gate_act);
                }
                *reinterpret_cast<Word*>(params.out + (row0 + head) * 128 + d) =
                    gqa_detail::pack_pair<false>(x, y);
            }
        }
    }
    if (kDirect && gated && params.pdl_trigger) {
        gqa_detail::pdl_trigger_launch();
    }
}

// ============================================================================
// Multi-Warp Split-K Combine Kernel (D=128, split_k <= 192)
// Each of W warps reduces up to R contiguous splits in registers (skipping empty
// splits via __ballot_sync), then warp 0 merges W tuples + applies fused gate.
// ============================================================================
template <int kWarps, int kSplitsPerWarp, bool kEarly = false>
__global__ __launch_bounds__(32 * kWarps)
void gqa_decode_splitk_combine_w25_kernel(
    const float4* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const BF16* __restrict__ gate,
    BF16* __restrict__ out,
    int32_t split_k,
    int32_t gate_row_stride,
    GqaGateActivation gate_act,
    bool pdl_trigger) {
    static_assert(kSplitsPerWarp <= 32 && kWarps <= 32);
    constexpr unsigned kMask = 0xffffffffu;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int64_t head = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
    const int first = warp * kSplitsPerWarp;
    const int64_t base = head * split_k + first;

    __shared__ float4 s_num[kWarps][32];
    __shared__ float2 s_stats[kWarps];

    gqa_detail::pdl_wait_primary();

    const bool in_range = (lane < kSplitsPerWarp) && (first + lane < split_k);
    const float len = in_range ? partial_l[base + lane] : 0.0f;
    const float mx = in_range ? partial_m[base + lane] : -INFINITY;
    const bool valid = (len > 0.0f) && (mx != -INFINITY);
    const unsigned live = __ballot_sync(kMask, valid);

    float4 v[kSplitsPerWarp];
    #pragma unroll
    for (int j = 0; j < kSplitsPerWarp; ++j) {
        v[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (live & (1u << j)) {
            v[j] = partial_o[(base + j) * 32 + lane];
        }
    }

    // O-proj may prefetch weights while the split reductions finish.
    if (kEarly && pdl_trigger) gqa_detail::pdl_trigger_launch();

    const float top = gqa_detail::warp_max(valid ? mx : -INFINITY);
    const float w = valid ? gqa_detail::ex2_approx_ftz_f32(mx - top) : 0.0f;
    const float sum = gqa_detail::warp_sum(valid ? len * w : 0.0f);
    if (lane == 0) {
        s_stats[warp] = make_float2(top, sum);
    }

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int j = 0; j < kSplitsPerWarp; ++j) {
        const float scale = __shfl_sync(kMask, w, j);
        acc.x = fmaf(v[j].x, scale, acc.x);
        acc.y = fmaf(v[j].y, scale, acc.y);
        acc.z = fmaf(v[j].z, scale, acc.z);
        acc.w = fmaf(v[j].w, scale, acc.w);
    }
    s_num[warp][lane] = acc;
    __syncthreads();

    if (!kEarly && pdl_trigger) {
        gqa_detail::pdl_trigger_launch();
    }
    if (warp != 0) {
        return;
    }

    const bool gated = (gate != nullptr) && (gate_act != GqaGateActivation::None);
    float4 mul = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (gated) {
        const BF16* g = gate + static_cast<int64_t>(blockIdx.y) * gate_row_stride +
                        static_cast<int64_t>(blockIdx.x) * 128 + lane * 4;
        mul.x = gqa_detail::apply_gate_act_dev(__bfloat162float(g[0]), gate_act);
        mul.y = gqa_detail::apply_gate_act_dev(__bfloat162float(g[1]), gate_act);
        mul.z = gqa_detail::apply_gate_act_dev(__bfloat162float(g[2]), gate_act);
        mul.w = gqa_detail::apply_gate_act_dev(__bfloat162float(g[3]), gate_act);
    }

    const float2 st = (lane < kWarps) ? s_stats[lane] : make_float2(-INFINITY, 0.0f);
    const float peak = gqa_detail::warp_max(st.x);
    const float coeff = (st.y > 0.0f && peak != -INFINITY)
        ? gqa_detail::ex2_approx_ftz_f32(st.x - peak) : 0.0f;
    const float den = gqa_detail::warp_sum(st.y * coeff);
    const float inv = (den > 0.0f) ? gqa_detail::fast_rcp_pos_f32(den) : 0.0f;

    float4 merged = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < kWarps; ++i) {
        const float4 z = s_num[i][lane];
        const float t = __shfl_sync(kMask, coeff, i);
        merged.x = fmaf(z.x, t, merged.x);
        merged.y = fmaf(z.y, t, merged.y);
        merged.z = fmaf(z.z, t, merged.z);
        merged.w = fmaf(z.w, t, merged.w);
    }

    uint2 packed = make_uint2(0u, 0u);
    if (inv > 0.0f) {
        packed.x = pack_bf16x2_u32(merged.x * inv * mul.x, merged.y * inv * mul.y);
        packed.y = pack_bf16x2_u32(merged.z * inv * mul.z, merged.w * inv * mul.w);
    }
    reinterpret_cast<uint2*>(out)[head * 32 + lane] = packed;
}

// Multi-Warp Split-K Combine Kernel (D=64, split_k <= 128, optional attn_sinks, no gate).
// Each of W warps reduces up to R contiguous splits with coalesced float2 loads (skipping
// empty splits via __ballot_sync), then warp 0 merges W tuples + folds optional sink logit.
template <int kWarps, int kSplitsPerWarp>
__global__ __launch_bounds__(32 * kWarps)
void gqa_decode_splitk_combine_d64_kernel(
    const float2* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const BF16* __restrict__ attn_sinks,
    BF16* __restrict__ out,
    int32_t split_k,
    bool pdl_trigger) {
    static_assert(kSplitsPerWarp <= 32 && kWarps <= 32);
    constexpr unsigned kMask = 0xffffffffu;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int qh = static_cast<int>(blockIdx.x);
    const int64_t head = static_cast<int64_t>(blockIdx.y) * gridDim.x + qh;
    const int first = warp * kSplitsPerWarp;
    const int64_t base = head * split_k + first;

    __shared__ float2 s_num[kWarps][32];
    __shared__ float2 s_stats[kWarps];

    gqa_detail::pdl_wait_primary();

    const bool in_range = (lane < kSplitsPerWarp) && (first + lane < split_k);
    const float len = in_range ? partial_l[base + lane] : 0.0f;
    const float mx = in_range ? partial_m[base + lane] : -INFINITY;
    const bool valid = (len > 0.0f) && (mx != -INFINITY);
    const unsigned live = __ballot_sync(kMask, valid);

    float2 v[kSplitsPerWarp];
    #pragma unroll
    for (int j = 0; j < kSplitsPerWarp; ++j) {
        v[j] = make_float2(0.0f, 0.0f);
        if (live & (1u << j)) {
            v[j] = partial_o[(base + j) * 32 + lane];
        }
    }

    const float top = gqa_detail::warp_max(valid ? mx : -INFINITY);
    const float w = valid ? gqa_detail::ex2_approx_ftz_f32(mx - top) : 0.0f;
    const float sum = gqa_detail::warp_sum(valid ? len * w : 0.0f);
    if (lane == 0) {
        s_stats[warp] = make_float2(top, sum);
    }

    float2 acc = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int j = 0; j < kSplitsPerWarp; ++j) {
        const float scale = __shfl_sync(kMask, w, j);
        acc.x = fmaf(v[j].x, scale, acc.x);
        acc.y = fmaf(v[j].y, scale, acc.y);
    }
    s_num[warp][lane] = acc;
    __syncthreads();

    if (pdl_trigger) {
        gqa_detail::pdl_trigger_launch();
    }
    if (warp != 0) {
        return;
    }

    const float2 st = (lane < kWarps) ? s_stats[lane] : make_float2(-INFINITY, 0.0f);
    float peak = gqa_detail::warp_max(st.x);
    const bool has_kv = (peak != -INFINITY);
    float sink_log2 = -INFINITY;
    if (attn_sinks != nullptr && has_kv) {
        sink_log2 = __bfloat162float(attn_sinks[qh]) * gqa_detail::kLog2E;
        peak = fmaxf(peak, sink_log2);
    }
    const float coeff = (st.y > 0.0f && has_kv)
        ? gqa_detail::ex2_approx_ftz_f32(st.x - peak) : 0.0f;
    float den = gqa_detail::warp_sum(__fmul_rn(st.y, coeff));
    if (attn_sinks != nullptr && has_kv) {
        den = __fadd_rn(den, gqa_detail::ex2_approx_ftz_f32(sink_log2 - peak));
    }
    const float inv = (den > 0.0f) ? gqa_detail::fast_rcp_pos_f32(den) : 0.0f;

    float2 merged = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < kWarps; ++i) {
        const float2 z = s_num[i][lane];
        const float t = __shfl_sync(kMask, coeff, i);
        merged.x = fmaf(z.x, t, merged.x);
        merged.y = fmaf(z.y, t, merged.y);
    }

    Word packed = 0u;
    if (inv > 0.0f) {
        packed = pack_bf16x2_u32(__fmul_rn(merged.x, inv), __fmul_rn(merged.y, inv));
    }
    reinterpret_cast<Word*>(out)[head * 32 + lane] = packed;
}

inline void launch_gqa_splitk_combine_dispatch(
    const float* partial_o,
    const float* partial_m,
    const float* partial_l,
    const BF16* gate,
    BF16* out,
    int32_t total_q,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t split_k,
    int32_t gate_row_stride,
    GqaGateActivation gate_act,
    bool pdl_trigger,
    cudaStream_t stream,
    const BF16* attn_sinks = nullptr) {
    const dim3 grid(static_cast<unsigned>(num_q_heads), static_cast<unsigned>(total_q));
    if (head_dim == 64 && split_k <= 128 &&
        (gate == nullptr || gate_act == GqaGateActivation::None)) {
        auto launch_d64 = [&]<int kW, int kR>() {
            gqa_detail::launch_gqa_kernel(
                gqa_decode_splitk_combine_d64_kernel<kW, kR>,
                grid, dim3(kW * 32), 0, stream, /*use_pdl=*/true,
                reinterpret_cast<const float2*>(partial_o), partial_m, partial_l,
                attn_sinks, out, split_k, pdl_trigger);
        };
        if (split_k <= 16) launch_d64.template operator()<2, 8>();
        else if (split_k <= 32) launch_d64.template operator()<4, 8>();
        else if (split_k <= 64) launch_d64.template operator()<4, 16>();
        else launch_d64.template operator()<8, 16>();
        return;
    }
    if (head_dim == 128 && split_k <= 192 && attn_sinks == nullptr) {
        auto launch_w25 = [&]<int kW, int kR>() {
            if constexpr (kW == 4 && kR == 8) {
                if (total_q == 1 && pdl_trigger) {
                    gqa_detail::launch_gqa_kernel(
                        gqa_decode_splitk_combine_w25_kernel<kW, kR, true>,
                        grid, dim3(kW * 32), 0, stream, /*use_pdl=*/true,
                        reinterpret_cast<const float4*>(partial_o), partial_m, partial_l,
                        gate, out, split_k, gate_row_stride, gate_act, pdl_trigger);
                    return;
                }
            }
            gqa_detail::launch_gqa_kernel(
                gqa_decode_splitk_combine_w25_kernel<kW, kR>,
                grid, dim3(kW * 32), 0, stream, /*use_pdl=*/true,
                reinterpret_cast<const float4*>(partial_o), partial_m, partial_l,
                gate, out, split_k, gate_row_stride, gate_act, pdl_trigger);
        };
        if (split_k <= 16) launch_w25.template operator()<2, 8>();
        else if (split_k <= 32) launch_w25.template operator()<4, 8>();
        else if (split_k <= 64) launch_w25.template operator()<4, 16>();
        else if (split_k <= 96) launch_w25.template operator()<8, 12>();
        else launch_w25.template operator()<8, 24>();
        return;
    }
    const dim3 block(128);
    const size_t smem = static_cast<size_t>(split_k) * sizeof(float);
    gqa_detail::launch_gqa_kernel(
        gqa_decode_splitk_combine_kernel,
        grid, block, smem, stream, /*use_pdl=*/true,
        partial_o, partial_m, partial_l,
        gate, attn_sinks, out,
        num_q_heads, head_dim, split_k,
        gate_row_stride, gate_act,
        pdl_trigger);
}

// ============================================================================
// Dispatch Helpers
// ============================================================================
inline int32_t gqa_decode_kv_span(const GqaDecodeParams& params) noexcept {
    if (params.kv_mode == GqaKvMode::LocalSwaBf16) return params.swa_kv.window_size;
    if (params.kv_mode == GqaKvMode::GlobalPagedNvfp4) return params.paged_nvfp4_kv.page_tokens;
    return params.paged_bf16_kv.page_tokens;
}

template <GqaKvMode kKvMode, bool kSplitK>
inline void dispatch_gqa_decode_stage1_mode(
    const GqaDecodeParams& params,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    int32_t split_k,
    cudaStream_t stream) {
    const int total_q = params.batch_size * params.tokens_per_seq;
    const int gqa_group = params.num_q_heads / params.num_kv_heads;
    const bool use_pdl = kSplitK || params.pdl_wait || params.pdl_trigger;

    if (params.head_dim == 128 && gqa_group == 16 && params.attn_sinks == nullptr) {
        const int32_t span = gqa_decode_kv_span(params);
        if (params.tokens_per_seq > 1 && span >= 32) {
            const dim3 grid(
                static_cast<unsigned>((params.tokens_per_seq + 3) / 4),
                static_cast<unsigned>(split_k),
                static_cast<unsigned>(params.batch_size * params.num_kv_heads));
            gqa_detail::launch_gqa_kernel(
                gqa_verify_joint_tc16_stage1_w25_kernel<kKvMode, !kSplitK>,
                grid, dim3(128), 0, stream, use_pdl,
                params, partial_o, partial_m, partial_l, split_k);
            return;
        }
        if (params.tokens_per_seq == 1 && span >= 64) {
            const dim3 grid(
                static_cast<unsigned>(split_k),
                static_cast<unsigned>(params.num_kv_heads),
                static_cast<unsigned>(params.batch_size));
            gqa_detail::launch_gqa_kernel(
                gqa_decode_tc16_stage1_w25_kernel<kKvMode, !kSplitK>,
                grid, dim3(128), 0, stream, use_pdl,
                params, partial_o, partial_m, partial_l, split_k);
            return;
        }
        // Tiny-span edge cases fall through to gqa_decode_general_stage1_kernel<kKvMode, kSplitK, 128>.
    }

    if constexpr (kKvMode == GqaKvMode::LocalSwaBf16 || kKvMode == GqaKvMode::GlobalPagedBf16) {
        if (params.head_dim == 64 && gqa_group == 8 &&
            params.gate == nullptr && params.tokens_per_seq >= 1) {
            const dim3 grid(
                static_cast<unsigned>(split_k),
                static_cast<unsigned>(params.num_kv_heads),
                static_cast<unsigned>(total_q));
            if constexpr (kSplitK) {
                gqa_detail::launch_gqa_kernel(
                    gqa_decode_g8_d64_stage1_kernel<kKvMode, true, false>,
                    grid, dim3(256), 0, stream, use_pdl,
                    params, partial_o, partial_m, partial_l, split_k);
            } else if (params.attn_sinks != nullptr) {
                gqa_detail::launch_gqa_kernel(
                    gqa_decode_g8_d64_stage1_kernel<kKvMode, false, true>,
                    grid, dim3(256), 0, stream, use_pdl,
                    params, partial_o, partial_m, partial_l, split_k);
            } else {
                gqa_detail::launch_gqa_kernel(
                    gqa_decode_g8_d64_stage1_kernel<kKvMode, false, false>,
                    grid, dim3(256), 0, stream, use_pdl,
                    params, partial_o, partial_m, partial_l, split_k);
            }
            return;
        }
    }

    const dim3 grid(
        static_cast<unsigned>(split_k),
        static_cast<unsigned>(params.num_q_heads),
        static_cast<unsigned>(total_q));
    const dim3 block(128);

    if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
        // NVFP4 KV cache is defined strictly for head_dim == 128.
        gqa_detail::launch_gqa_kernel(
            gqa_decode_general_stage1_kernel<GqaKvMode::GlobalPagedNvfp4, kSplitK, 128>,
            grid, block, 0, stream, use_pdl,
            params, partial_o, partial_m, partial_l, split_k);
    } else {
        if (params.head_dim == 64) {
            gqa_detail::launch_gqa_kernel(
                gqa_decode_general_stage1_kernel<kKvMode, kSplitK, 64>,
                grid, block, 0, stream, use_pdl,
                params, partial_o, partial_m, partial_l, split_k);
        } else if (params.head_dim == 128) {
            gqa_detail::launch_gqa_kernel(
                gqa_decode_general_stage1_kernel<kKvMode, kSplitK, 128>,
                grid, block, 0, stream, use_pdl,
                params, partial_o, partial_m, partial_l, split_k);
        } else if (params.head_dim == 256) {
            gqa_detail::launch_gqa_kernel(
                gqa_decode_general_stage1_kernel<kKvMode, kSplitK, 256>,
                grid, block, 0, stream, use_pdl,
                params, partial_o, partial_m, partial_l, split_k);
        } else {
            const size_t smem_bytes =
                (8u + 5u * static_cast<size_t>(params.head_dim)) * sizeof(float);
            gqa_detail::launch_gqa_kernel(
                gqa_decode_general_dyn_stage1_kernel<kKvMode, kSplitK>,
                grid, block, smem_bytes, stream, use_pdl,
                params, partial_o, partial_m, partial_l, split_k);
        }
    }
}

template <bool kSplitK>
inline void dispatch_gqa_decode_stage1(
    const GqaDecodeParams& params,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    int32_t split_k,
    cudaStream_t stream) {
    switch (params.kv_mode) {
        case GqaKvMode::LocalSwaBf16:
            dispatch_gqa_decode_stage1_mode<GqaKvMode::LocalSwaBf16, kSplitK>(
                params, partial_o, partial_m, partial_l, split_k, stream);
            break;
        case GqaKvMode::GlobalPagedBf16:
            dispatch_gqa_decode_stage1_mode<GqaKvMode::GlobalPagedBf16, kSplitK>(
                params, partial_o, partial_m, partial_l, split_k, stream);
            break;
        case GqaKvMode::GlobalPagedNvfp4:
            dispatch_gqa_decode_stage1_mode<GqaKvMode::GlobalPagedNvfp4, kSplitK>(
                params, partial_o, partial_m, partial_l, split_k, stream);
            break;
    }
}

template <bool kSplitK>
inline void dispatch_dflash2_stage1(
    const DFlash2GqaAttnParams& params,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    int32_t split_k,
    cudaStream_t stream) {
    const int B = params.batch_size;
    const int K = params.block_size;
    const int total_q = B * K;
    const int gqa_group = params.num_q_heads / params.num_kv_heads;
    const bool use_pdl = kSplitK || params.pdl_wait || params.pdl_trigger;

    if (params.head_dim == 128 && gqa_group == 4 && K <= 16) {
        const dim3 grid(
            static_cast<unsigned>(split_k),
            static_cast<unsigned>(params.num_kv_heads),
            static_cast<unsigned>(B));
        const dim3 block(128);
        gqa_detail::launch_gqa_kernel(
            dflash2_gqa_tc4_kernel<kSplitK>,
            grid, block, 0, stream, use_pdl,
            params, partial_o, partial_m, partial_l, split_k);
        return;
    }

    const dim3 grid(
        static_cast<unsigned>(split_k),
        static_cast<unsigned>(params.num_q_heads),
        static_cast<unsigned>(total_q));
    const dim3 block(128);

    if (params.head_dim == 64) {
        gqa_detail::launch_gqa_kernel(
            dflash2_gqa_general_kernel<kSplitK, 64>,
            grid, block, 0, stream, use_pdl,
            params, partial_o, partial_m, partial_l, split_k);
    } else if (params.head_dim == 128) {
        gqa_detail::launch_gqa_kernel(
            dflash2_gqa_general_kernel<kSplitK, 128>,
            grid, block, 0, stream, use_pdl,
            params, partial_o, partial_m, partial_l, split_k);
    } else if (params.head_dim == 256) {
        gqa_detail::launch_gqa_kernel(
            dflash2_gqa_general_kernel<kSplitK, 256>,
            grid, block, 0, stream, use_pdl,
            params, partial_o, partial_m, partial_l, split_k);
    } else {
        const size_t smem_bytes =
            (8u + 5u * static_cast<size_t>(params.head_dim)) * sizeof(float);
        gqa_detail::launch_gqa_kernel(
            dflash2_gqa_general_dyn_kernel<kSplitK>,
            grid, block, smem_bytes, stream, use_pdl,
            params, partial_o, partial_m, partial_l, split_k);
    }
}

inline int plan_gqa_g8_d64_split_k(
    int total_q_tokens,
    int num_kv_heads,
    int max_kv_len,
    int max_split_k,
    int num_sms) noexcept {
    if (total_q_tokens <= 0 || num_kv_heads <= 0 || max_split_k <= 1 || num_sms <= 0) {
        return 1;
    }
    // Avoid split-KV combine overhead on short contexts (< 256 tokens).
    if (max_kv_len < 256) {
        return 1;
    }
    constexpr int kMinTokensPerSplit = 64; // at least 2 full 32-token tiles per split
    int max_useful = (max_kv_len + kMinTokensPerSplit - 1) / kMinTokensPerSplit;
    if (max_useful > max_split_k) max_useful = max_split_k;
    if (max_useful <= 1) {
        return 1;
    }

    const int base_ctas = total_q_tokens * num_kv_heads;
    auto wave_eff = [&](int sk) -> float {
        const int ctas = base_ctas * sk;
        const int waves = (ctas + num_sms - 1) / num_sms;
        return static_cast<float>(ctas) / static_cast<float>(waves * num_sms);
    };

    // Keep split_k = 1 when base CTAs already occupy >= 2 waves cleanly (e.g., B=64 -> 512 CTAs, 90.8%).
    if (base_ctas >= 2 * num_sms && wave_eff(1) >= 0.88f) {
        return 1;
    }

    // Target 2-4 waves to keep multiple 2-stage cp.async CTAs resident per SM and hide GDDR7 latency.
    const int target_ctas =
        (max_kv_len >= 8192) ? (4 * num_sms)
        : (max_kv_len >= 2048) ? (3 * num_sms)
        : (2 * num_sms);

    int scan_lo = std::max(1, (2 * num_sms + base_ctas - 1) / base_ctas);
    int lo_sk = std::min(max_useful, std::max(1, target_ctas / base_ctas));
    int hi_sk = std::min(max_useful, (target_ctas + base_ctas - 1) / base_ctas + 2);
    if (scan_lo > lo_sk) scan_lo = lo_sk;
    if (hi_sk < lo_sk) hi_sk = lo_sk;

    int best_sk = lo_sk;
    float best_eff = wave_eff(best_sk);
    for (int sk = scan_lo; sk <= hi_sk; ++sk) {
        const float eff = wave_eff(sk);
        if (eff > best_eff + 0.03f ||
            (eff >= best_eff - 0.01f && sk < best_sk && base_ctas * sk >= 2 * num_sms)) {
            best_eff = eff;
            best_sk = sk;
        }
    }
    return std::clamp(best_sk, 1, max_useful);
}

} // namespace q4::engine::gqa_decode_detail

namespace q4::engine {

void launch_gqa_decode(const GqaDecodeParams& params, cudaStream_t stream) {
    if (params.batch_size <= 0 || params.tokens_per_seq <= 0 ||
        params.num_q_heads <= 0 || params.num_kv_heads <= 0 || params.head_dim <= 0) {
        return;
    }
    if (params.num_q_heads % params.num_kv_heads != 0) {
        throw std::invalid_argument("launch_gqa_decode: num_q_heads must be divisible by num_kv_heads");
    }
    if (params.kv_mode == GqaKvMode::GlobalPagedNvfp4 &&
        params.head_dim != kGqaNvfp4HeadDim) {
        throw std::invalid_argument("launch_gqa_decode: GlobalPagedNvfp4 requires head_dim == 128");
    }

    const int total_q = params.batch_size * params.tokens_per_seq;
    int eff_hint = (params.max_kv_len_hint > 0)
        ? params.max_kv_len_hint
        : ((params.sliding_window > 0) ? params.sliding_window : 2048);

    const int gqa_group = params.num_q_heads / params.num_kv_heads;
    const bool tc16_shape =
        (params.head_dim == 128 && gqa_group == 16 && params.attn_sinks == nullptr);
    const int32_t kv_span = gqa_decode_detail::gqa_decode_kv_span(params);
    const bool use_joint_verify = tc16_shape && (params.tokens_per_seq > 1) && (kv_span >= 32);
    const bool use_w25_decode = tc16_shape && (params.tokens_per_seq == 1) && (kv_span >= 64);
    const bool use_tc16 = use_joint_verify || use_w25_decode;
    const bool use_g8_d64 =
        (params.head_dim == 64) && (gqa_group == 8) &&
        (params.gate == nullptr) && (params.tokens_per_seq >= 1) &&
        (params.kv_mode == GqaKvMode::LocalSwaBf16 ||
         params.kv_mode == GqaKvMode::GlobalPagedBf16);
    if ((use_joint_verify || use_g8_d64) && params.sliding_window > 0) {
        eff_hint = std::min(eff_hint, params.sliding_window);
    }
    const int base_q_units = use_joint_verify
        ? (params.batch_size * ((params.tokens_per_seq + 3) / 4))
        : total_q;
    // In TC16 and grouped D=64 paths, 1 CTA covers all Q heads of 1 KV head -> base CTAs = base_q_units * num_kv_heads.
    // In general path, 1 CTA covers 1 Q head -> base CTAs = total_q * num_q_heads.
    const int eff_kv_heads_for_plan =
        (use_tc16 || use_g8_d64) ? params.num_kv_heads : params.num_q_heads;
    // Occupancy-aware split budget (both Bc=64 decode & Kt=4 verify fit 3 thread blocks/SM):
    // - Avoid leaving 60 SMs idle on B=32 K=1 (64 base CTAs) and B=8 K=16 (64 base CTAs) at <=4K!
    // - Kt=4 verify: 3-wave (1.5*SM*2 = 564 CTAs) for >4K, 2-wave (2*SM = 376 CTAs) for 1K..4K.
    // - Bc=64 decode: 2-wave (2*SM = 376 CTAs) when base_ctas >= 32 & hint >= 256; up to 128..188
    //   splits on long KV (>8K/>64K) whenever workspace accommodates it.
    const int base_ctas = base_q_units * eff_kv_heads_for_plan;
    const int sm_count = std::max(1, q4_get_device_sm_count(kGqaSm120DefaultSms));
    int sm_budget = sm_count;
    if (use_joint_verify) {
        if (eff_hint > 4096) {
            sm_budget = std::max(1, (sm_count * 3) / 2); // target = 2 * (1.5 * sm_count) = 3 waves (564 on 188 SM)
        } else if (eff_hint >= 1024) {
            sm_budget = sm_count * 2;                    // target = 1 * (2 * sm_count) = 2 waves (376 on 188 SM)
        }
    } else if (use_w25_decode && eff_hint >= 256 && eff_hint <= 4096 && base_ctas >= 32) {
        sm_budget = sm_count * 2;                        // B>=16 AR: 2 waves (sk=4..5 @ B=32, 0 idle SMs!)
    }
    int eff_max_sk = params.max_split_k;
    if (use_w25_decode && params.max_split_k >= 64 && params.workspace != nullptr) {
        if (eff_hint > 65536) {
            eff_max_sk = std::max(eff_max_sk, sm_count);
        } else if (eff_hint > 8192) {
            eff_max_sk = std::max(eff_max_sk, std::min(128, sm_count));
        }
    }
    int split_k = 1;
    if (use_g8_d64) {
        if (params.sliding_window > 0 && params.sliding_window <= 256) {
            // Short sliding windows (<= 256 keys) complete faster in one CTA without split-KV combine.
            split_k = 1;
        } else {
            split_k = gqa_decode_detail::plan_gqa_g8_d64_split_k(
                base_q_units, eff_kv_heads_for_plan, eff_hint, eff_max_sk, sm_count);
        }
    } else {
        split_k = plan_gqa_split_k(
            base_q_units, eff_kv_heads_for_plan, eff_hint, eff_max_sk, sm_budget);
    }

    if (split_k > 1) {
        if (params.workspace == nullptr) {
            split_k = 1;
        } else {
            while (split_k > 1 &&
                   gqa_decode_workspace_bytes(
                       total_q, params.num_q_heads, params.head_dim, split_k) >
                       params.workspace_bytes) {
                --split_k;
            }
        }
    }

    if (split_k <= 1) {
        gqa_decode_detail::dispatch_gqa_decode_stage1<false>(
            params, nullptr, nullptr, nullptr, 1, stream);
        return;
    }

    const GqaDecodeWorkspaceLayout ws = compute_gqa_decode_workspace_layout(
        total_q, params.num_q_heads, params.head_dim, split_k);
    auto* ws_bytes = static_cast<uint8_t*>(params.workspace);
    auto* partial_o = reinterpret_cast<float*>(ws_bytes + ws.partial_o_offset);
    auto* partial_m = reinterpret_cast<float*>(ws_bytes + ws.partial_m_offset);
    auto* partial_l = reinterpret_cast<float*>(ws_bytes + ws.partial_l_offset);

    gqa_decode_detail::dispatch_gqa_decode_stage1<true>(
        params, partial_o, partial_m, partial_l, split_k, stream);

    gqa_decode_detail::launch_gqa_splitk_combine_dispatch(
        partial_o, partial_m, partial_l,
        params.gate, params.out,
        total_q, params.num_q_heads, params.head_dim, split_k,
        params.gate_row_stride, params.gate_act,
        params.pdl_trigger, stream, params.attn_sinks);
}

void launch_dflash2_gqa_attn(const DFlash2GqaAttnParams& params, cudaStream_t stream) {
    if (params.batch_size <= 0 || params.block_size <= 0 ||
        params.num_q_heads <= 0 || params.num_kv_heads <= 0 || params.head_dim <= 0) {
        return;
    }
    if (params.num_q_heads % params.num_kv_heads != 0) {
        throw std::invalid_argument(
            "launch_dflash2_gqa_attn: num_q_heads must be divisible by num_kv_heads");
    }

    const int B = params.batch_size;
    const int K = params.block_size;
    const int total_q = B * K;
    const int gqa_group = params.num_q_heads / params.num_kv_heads;
    const int eff_hint = (params.max_ctx_len_hint > 0)
        ? params.max_ctx_len_hint
        : ((params.sliding_window > 0) ? params.sliding_window : 2048);

    const bool use_tc4 = (params.head_dim == 128 && gqa_group == 4 && K <= 16);
    const int base_q_units = use_tc4 ? B : (total_q * gqa_group);
    int split_k = plan_gqa_split_k(base_q_units, params.num_kv_heads, eff_hint, params.max_split_k);

    if (split_k > 1) {
        if (params.workspace == nullptr) {
            split_k = 1;
        } else {
            while (split_k > 1 &&
                   gqa_decode_workspace_bytes(
                       total_q, params.num_q_heads, params.head_dim, split_k) >
                       params.workspace_bytes) {
                --split_k;
            }
        }
    }

    if (split_k <= 1) {
        gqa_decode_detail::dispatch_dflash2_stage1<false>(
            params, nullptr, nullptr, nullptr, 1, stream);
        return;
    }

    const GqaDecodeWorkspaceLayout ws = compute_gqa_decode_workspace_layout(
        total_q, params.num_q_heads, params.head_dim, split_k);
    auto* ws_bytes = static_cast<uint8_t*>(params.workspace);
    auto* partial_o = reinterpret_cast<float*>(ws_bytes + ws.partial_o_offset);
    auto* partial_m = reinterpret_cast<float*>(ws_bytes + ws.partial_m_offset);
    auto* partial_l = reinterpret_cast<float*>(ws_bytes + ws.partial_l_offset);

    gqa_decode_detail::dispatch_dflash2_stage1<true>(
        params, partial_o, partial_m, partial_l, split_k, stream);

    gqa_decode_detail::launch_gqa_splitk_combine_dispatch(
        partial_o, partial_m, partial_l,
        /*gate=*/nullptr, params.out,
        total_q, params.num_q_heads, params.head_dim, split_k,
        /*gate_row_stride=*/0, GqaGateActivation::None,
        params.pdl_trigger, stream);
}

} // namespace q4::engine
