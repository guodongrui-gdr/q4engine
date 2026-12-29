#include "engine/models/qwen4/qsa.hpp"
#include "cuda.hpp"
#include "engine/ops/sm120_primitives.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>

namespace q4::engine {
namespace {

using BF16 = __nv_bfloat16;
using Word = uint32_t;

// ============================================================================
// SM120 设备端辅助函数与底层显卡指令封装
// ============================================================================
__device__ __forceinline__ float bf16_round_dev(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float e4m3fn_to_f32_dev(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ uint8_t f32_to_e4m3fn_dev(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

// Fast exact E2M1x8 -> FP32 dot product / scaled accumulation (zero redundant byte masks).
// Each nibble maps to sign | (mag << 22), scaled by non-FTZ mul.rn.f32 by 2^126 (0x7E800000).
// Bit-identical to {+-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}.

__device__ __forceinline__ uint32_t float_to_ordered_u32_dev(float x) {
    uint32_t bits = __float_as_uint(x);
    const bool is_nan = (bits & 0x7FFFFFFFu) > 0x7F800000u;
    if (bits == 0x80000000u) bits = 0u;  // canonicalize -0.0f == +0.0f
    const uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u;
    return is_nan ? 0u : (bits ^ mask);
}

__device__ __forceinline__ float warp_sum(float v) {
    return warp_reduce_sum_f32(v);
}

// SM120 依赖核函数提前启动辅助函数：
// - 生产者核函数在所有退出路径（以及收尾写回前）调用 pdl_trigger_launch() 发出启动信号，
//   让依赖的消费者核函数可以提前启动并初始化共享内存或预取元数据。
// - 消费者核函数在读取任何由生产者写入的缓冲区之前，必须先调用 pdl_wait_primary() 等待信号。
// 说明：这里故意保留本地实现（而非转调 sm120_primitives.cuh），以确保提前启动内置指令周围
// 保留显式的编译器内存屏障（`asm volatile("" ::: "memory")`）。
__device__ __forceinline__ void pdl_trigger_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("" ::: "memory");
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void pdl_wait_primary() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
    asm volatile("" ::: "memory");
#endif
}

// 使用 L1::evict_normal 的一致性 L1+L2 缓存全局读取（不使用只读缓存，也不使用强同步访存）。
// volatile 可防止 LLVM/ptxas 将等待前序核函数信号之后的读取重排到 cudaGridDependencySynchronize() 之前。
struct alignas(32) uint8_v {
    uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
};

struct alignas(32) f32x8 {
    float x[8];
};

__device__ __forceinline__ uint8_v make_zero_u8v() {
    return uint8_v{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint8_v ld_global_ca_v8_b32(const void* ptr) {
    uint8_v v;
    asm volatile("ld.global.L1::evict_normal.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
                   "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
                 : "l"(ptr));
    return v;
}

// SM120 streaming loads bypassing L1 allocation while RETAINING L2 (default L2 = evict_normal):
// Streaming paged NVFP4 KV & FP8 index K never thrash the 28 KiB L1 cache (with 100 KiB SMEM carveout)
// while keeping 4K..128K KV (2.25..72 MiB) hot in Blackwell's 128 MiB L2 for cross-CTA reuse.
__device__ __forceinline__ uint8_v ld_global_na_en_v8_b32(const void* ptr) {
    uint8_v v;
    asm volatile("ld.global.L1::no_allocate.L2::evict_normal.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
                   "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_global_na_en_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::128B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_t ld_global_na_en_u8(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.u8 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr));
    return static_cast<uint8_t>(v);
}

// SM120 流式 256/128/64/32 位读取（绕过一级缓存分配，二级缓存中用后先回收）：
// 对于只读一次的流式张量（1q/4q/8q 中的 index_k_cache、评分缓冲、读完即弃的 q/gate/qkv），
// 绕过一级缓存且尽量不挤出二级缓存中的热点 KV 与页表。
__device__ __forceinline__ uint8_v ld_global_ef_v8_b32(const void* ptr) {
    uint8_v v;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
                   "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_v ld_global_na_ef_128b_v8_b32(const void* ptr) {
    uint8_v v;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
                   "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_na_ef_u4(const void* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 ld_global_na_ef_u2(const void* ptr, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 ld_global_ef_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_global_ef_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.L1::evict_first.f32 %0, [%1];"
                 : "=f"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ f32x8 ld_global_en_f8(const void* ptr) {
    f32x8 v;
    asm volatile("ld.global.L1::evict_normal.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=f"(v.x[0]), "=f"(v.x[1]), "=f"(v.x[2]), "=f"(v.x[3]),
                   "=f"(v.x[4]), "=f"(v.x[5]), "=f"(v.x[6]), "=f"(v.x[7])
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_en_f4(const void* ptr) {
    float4 v;
    asm volatile("ld.global.L1::evict_normal.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float2 ld_global_en_f2(const void* ptr) {
    float2 v;
    asm volatile("ld.global.L1::evict_normal.v2.f32 {%0,%1}, [%2];"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_wb_f8(void* ptr, const f32x8& v) {
    asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr),
                    "f"(v.x[0]), "f"(v.x[1]), "f"(v.x[2]), "f"(v.x[3]),
                    "f"(v.x[4]), "f"(v.x[5]), "f"(v.x[6]), "f"(v.x[7])
                 : "memory");
}

__device__ __forceinline__ uint4 ld_global_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::evict_normal.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_global_ca_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.L1::evict_normal.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_t ld_global_ca_u8(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.L1::evict_normal.u8 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ uint16_t ld_global_ca_u16(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.L1::evict_normal.u16 %0, [%1];"
                 : "=h"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ int32_t ld_global_ca_s32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.L1::evict_normal.s32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_global_ca_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.L1::evict_normal.f32 %0, [%1];"
                 : "=f"(v)
                 : "l"(ptr));
    return v;
}

// SM120 BF16 Tensor Core ldmatrix helpers (ldmatrix_x4_b16 and mma_m16n8k16_bf16_f32
// are imported from engine/ops/sm120_primitives.cuh):
__device__ __forceinline__ void ldmatrix_x2_b16(
    Word& r0, Word& r1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    Word& r0, Word& r1, Word& r2, Word& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

// SM120 native FP8 E4M3 Tensor Core MMA: D[16,8] += A[16,32] * B[32,8] (row.col, f32 accum).
// Matches native/experts.cu operand mapping.
__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    Word a0, Word a1, Word a2, Word a3,
    Word b0, Word b1,
    float& d0, float& d1, float& d2, float& d3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int64_t select_mrope_pos(
    int rot_pair,
    int64_t pos_t,
    int64_t pos_h,
    int64_t pos_w,
    bool is_2d,
    int mrope_h,
    int mrope_w) {
    if (!is_2d) return pos_t;
    const int mod3 = rot_pair % 3;
    if (mod3 == 1 && rot_pair < 3 * mrope_h) return pos_h;
    if (mod3 == 2 && rot_pair < 3 * mrope_w) return pos_w;
    return pos_t;
}

// Pack 8 elements held by lane within a 16-element NVFP4 group shared with (lane ^ 1).
__device__ __forceinline__ void pack_nvfp4_8_dev(
    const float vals[8],
    int lane,
    uint8_t* dst144) {
    float amax = 0.0f;
    bool has_nan = false;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float ax = fabsf(vals[i]);
        if (ax != ax) {
            has_nan = true;
        } else if (ax > amax) {
            amax = ax;
        }
    }
    const float other_amax = __shfl_xor_sync(0xffffffffu, amax, 1);
    const int other_nan = __shfl_xor_sync(0xffffffffu, static_cast<int>(has_nan), 1);
    amax = fmaxf(amax, other_amax);
    has_nan = has_nan || (other_nan != 0);

    uint8_t sf = 0x7Fu;
    if (!has_nan) {
        const float raw_scale = fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f);
        sf = f32_to_e4m3fn_dev(raw_scale);
    }
    const float s = e4m3fn_to_f32_dev(sf);
    const float t0 = 0.25f * s;
    const float t1 = 0.75f * s;
    const float t2 = 1.25f * s;
    const float t3 = 1.75f * s;
    const float t4 = 2.50f * s;
    const float t5 = 3.50f * s;
    const float t6 = 5.00f * s;

    uint32_t packed4 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v0 = vals[2 * i];
        const float ax0 = fabsf(v0);
        const uint32_t c0 = (ax0 > t0) + (ax0 >= t1) + (ax0 > t2) + (ax0 >= t3) +
                            (ax0 > t4) + (ax0 >= t5) + (ax0 > t6);
        const uint8_t lo = static_cast<uint8_t>(c0 | ((__float_as_uint(v0) >> 28) & 8u));

        const float v1 = vals[2 * i + 1];
        const float ax1 = fabsf(v1);
        const uint32_t c1 = (ax1 > t0) + (ax1 >= t1) + (ax1 > t2) + (ax1 >= t3) +
                            (ax1 > t4) + (ax1 >= t5) + (ax1 > t6);
        const uint8_t hi = static_cast<uint8_t>(c1 | ((__float_as_uint(v1) >> 28) & 8u));
        packed4 |= static_cast<uint32_t>(lo | (hi << 4)) << (8 * i);
    }
    *reinterpret_cast<uint32_t*>(dst144 + lane * 4) = packed4;
    // 把 16 个 E4M3FN 缩放字节合并成 4 次 32 位写入（写入事务数减少 4 倍）。
    const uint32_t sf0 = static_cast<uint32_t>(sf);
    const uint32_t sf1 = __shfl_down_sync(0xffffffffu, sf0, 2);
    const uint32_t sf2 = __shfl_down_sync(0xffffffffu, sf0, 4);
    const uint32_t sf3 = __shfl_down_sync(0xffffffffu, sf0, 6);
    if ((lane & 7) == 0) {
        const uint32_t sf_pack4 = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
        *reinterpret_cast<uint32_t*>(dst144 + kQsaNvfp4DataBytes + (lane >> 1)) = sf_pack4;
    }
}

__device__ __forceinline__ float ex2_approx_ftz_f32(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_rcp_pos_f32(float d) {
    // Caller guarantees d is finite > 0 (or NaN). 1 NR step gives ~23-bit IEEE precision, zero CALL.REL.
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = r * fmaf(-d, r, 2.0f);
    return r;
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    // Single-MUFU SM120 sigmoid: 0.5 + 0.5 * tanh(0.5 * x).
    // Across all 65,536 BF16 inputs: max_abs=3.52e-6 (~1100x finer than BF16),
    // exact on +-0/+-inf, NaN-preserving, 0 CALL, 0 BRA.
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}

// ============================================================================
// 1a. M-RoPE cos/sin table builder ([max_pos, 64] BF16, base = 1e7)
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_build_rope_table_kernel(BF16* __restrict__ out, int max_pos) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(max_pos) * kQsaRopeHalf;
    if (idx >= total) return;
    const int pos = static_cast<int>(idx / kQsaRopeHalf);
    const int d = static_cast<int>(idx % kQsaRopeHalf);
    // -2.0 * log2(1e7) / 64.0
    constexpr float kInvFreqLog2Step = -0.7266717707566105f;
    const float inv_freq = exp2f(static_cast<float>(d) * kInvFreqLog2Step);
    const float angle = static_cast<float>(pos) * inv_freq;
    float s, c;
    sincosf(angle, &s, &c);
    BF16* row = out + static_cast<int64_t>(pos) * kQsaRopeDim;
    row[d] = __float2bfloat16_rn(c);
    row[kQsaRopeHalf + d] = __float2bfloat16_rn(s);
}

// 一致性 L1+L2 缓存 64 位读取（不使用强同步访存，用于 int64_t 位置或 raw_tail_pos）。
__device__ __forceinline__ int64_t ld_global_ca_s64(const int64_t* ptr) {
    int64_t v;
    asm volatile("ld.global.L1::evict_normal.s64 %0, [%1];"
                 : "=l"(v)
                 : "l"(ptr));
    return v;
}

// ============================================================================
// 1b. Main Q/K RMSNorm + M-RoPE + NVFP4 KV quant/pack/scatter + Index Q
//     按词元优先的一维网格（num_tokens * 12），每个线程块含 2 个线程束（64 线程）：
//       blk_h in 0..7  -> 2 pure Q+gate warps (early gate writeback)
//       blk_h == 8     -> 2 pure K NVFP4 warps
//       blk_h == 9     -> 2 pure V NVFP4 warps (parallel with K!)
//       blk_h in 10..11-> 2 pure Index Q FP8 warps
//     按词元排列线程块可提升同一词元各头在显存行与 L2/L1 缓存中的局部性，
//     读完即弃的 qkv/index_qk 在二级缓存中标记为用后先回收。
// ============================================================================
template <bool kIs2D, bool kUseL2Ef>
__global__ __launch_bounds__(64, 16)
void qsa_prepare_main_and_iq_kernel(QsaPrepareParams p) {
    const int bid = static_cast<int>(blockIdx.x);
    const int token = bid / 12;
    const int blk_h = bid - token * 12;  // 0..11
    const int warp_id = threadIdx.x >> 5;            // 0 or 1
    const int lane = threadIdx.x & 31;
    if (token >= p.num_tokens) return;

    const int seq = ld_global_ca_s32(&p.seq_ids[token]);
    if (seq < 0 || seq >= p.num_seqs) return;

    const BF16* rope_table = reinterpret_cast<const BF16*>(p.rope_table);
    const int64_t pos_t = ld_global_ca_s64(&p.positions[token]);
    const int64_t pos_h = kIs2D ? ld_global_ca_s64(&p.positions[p.num_tokens + token]) : pos_t;
    const int64_t pos_w = kIs2D ? ld_global_ca_s64(&p.positions[2 * p.num_tokens + token]) : pos_t;
    const uint64_t pol_ef = l2_evict_first_policy();
    auto ld_in_u4 = [&](const void* ptr) -> uint4 {
        if constexpr (kUseL2Ef) return ld_global_na_ef_u4(ptr, pol_ef);
        else return ld_global_ca_u4(reinterpret_cast<const uint4*>(ptr));
    };
    auto ld_in_u2 = [&](const void* ptr) -> uint2 {
        if constexpr (kUseL2Ef) return ld_global_na_ef_u2(ptr, pol_ef);
        else return ld_global_ca_u2(reinterpret_cast<const uint2*>(ptr));
    };

    const BF16* qkv_row = reinterpret_cast<const BF16*>(p.qkv) +
                          static_cast<int64_t>(token) * p.qkv_stride;

    if (blk_h < 8) {
        const int head = blk_h * 2 + warp_id;
        const BF16* src = qkv_row + 2 * head * kQsaHeadDim;
        const BF16* nw = reinterpret_cast<const BF16*>(p.q_norm_w);

        const uint4 raw_x = ld_in_u4(src + lane * 8);
        const uint4 raw_g = ld_in_u4(src + kQsaHeadDim + lane * 8);
        const uint4 raw_w = __ldg(reinterpret_cast<const uint4*>(nw + lane * 8));

        // Overlap gate_out writeback with Q RMSNorm + M-RoPE compute.
        BF16* g_dst = reinterpret_cast<BF16*>(p.gate_out) +
                      (static_cast<int64_t>(token) * kQsaNumQHeads + head) * kQsaHeadDim;
        *reinterpret_cast<uint4*>(g_dst + lane * 8) = raw_g;

        float x[8];
        float sum_sq = 0.0f;
        const BF16* bx = reinterpret_cast<const BF16*>(&raw_x);
        const BF16* bw = reinterpret_cast<const BF16*>(&raw_w);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float val = __bfloat162float(bx[i]);
            x[i] = val;
            sum_sq = fmaf(val, val, sum_sq);
        }
        sum_sq = warp_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaHeadDim)) + p.eps);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = __bfloat162float(bw[i]) + 1.0f;
            x[i] = bf16_round_dev(x[i] * inv_rms * w);
        }

        if constexpr (!kIs2D) {
            if (lane < 8) {
                int64_t ap = pos_t;
                if (ap < 0) ap = 0;
                if (ap >= p.max_context) ap = p.max_context - 1;
                const int r_off = (lane & 3) * 8;
                const uint4 raw_c = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + r_off]));
                const uint4 raw_s = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    const float c = __bfloat162float(bc[i]);
                    const float s = __bfloat162float(bs[i]);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c + partner * s)
                                 : bf16_round_dev(x[i] * c - partner * s);
                }
            }
        } else {
            int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                true, p.mrope_h, p.mrope_w);
            if (axis_pos < 0) axis_pos = 0;
            if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
            const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
            const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
            const int r_off = (lane & 3) * 8;
            float c_reg[8], s_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
            }
            if (lane < 8) {
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c_reg[i] + partner * s_reg[i])
                                 : bf16_round_dev(x[i] * c_reg[i] - partner * s_reg[i]);
                }
            }
        }

        BF16* q_dst = reinterpret_cast<BF16*>(p.q_out) +
                      (static_cast<int64_t>(token) * kQsaNumQHeads + head) * kQsaHeadDim;
        uint4 q_pack;
        BF16* bq = reinterpret_cast<BF16*>(&q_pack);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bq[i] = __float2bfloat16_rn(x[i]);
        }
        *reinterpret_cast<uint4*>(q_dst + lane * 8) = q_pack;
    } else if (blk_h == 8) {
        const int head = warp_id;
        const BF16* src = qkv_row + (2 * kQsaNumQHeads + head) * kQsaHeadDim;
        const BF16* nw = reinterpret_cast<const BF16*>(p.k_norm_w);

        const uint4 raw_x = ld_in_u4(src + lane * 8);
        const uint4 raw_w = __ldg(reinterpret_cast<const uint4*>(nw + lane * 8));

        float x[8];
        float sum_sq = 0.0f;
        const BF16* bx = reinterpret_cast<const BF16*>(&raw_x);
        const BF16* bw = reinterpret_cast<const BF16*>(&raw_w);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float val = __bfloat162float(bx[i]);
            x[i] = val;
            sum_sq = fmaf(val, val, sum_sq);
        }
        sum_sq = warp_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaHeadDim)) + p.eps);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = __bfloat162float(bw[i]) + 1.0f;
            x[i] = bf16_round_dev(x[i] * inv_rms * w);
        }

        if constexpr (!kIs2D) {
            if (lane < 8) {
                int64_t ap = pos_t;
                if (ap < 0) ap = 0;
                if (ap >= p.max_context) ap = p.max_context - 1;
                const int r_off = (lane & 3) * 8;
                const uint4 raw_c = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + r_off]));
                const uint4 raw_s = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    const float c = __bfloat162float(bc[i]);
                    const float s = __bfloat162float(bs[i]);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c + partner * s)
                                 : bf16_round_dev(x[i] * c - partner * s);
                }
            }
        } else {
            int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                true, p.mrope_h, p.mrope_w);
            if (axis_pos < 0) axis_pos = 0;
            if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
            const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
            const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
            const int r_off = (lane & 3) * 8;
            float c_reg[8], s_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
            }
            if (lane < 8) {
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c_reg[i] + partner * s_reg[i])
                                 : bf16_round_dev(x[i] * c_reg[i] - partner * s_reg[i]);
                }
            }
        }

        const int q_end = ld_global_ca_s32(&p.cu_seqlens_q[seq + 1]);
        const int logical_pos = ld_global_ca_s32(&p.seq_lens[seq]) - (q_end - token);
        if (logical_pos < 0 || logical_pos >= kQsaMaxContext) return;
        const int lp = logical_pos / kQsaPageSize;
        const int po = logical_pos % kQsaPageSize;
        if (lp < 0 || lp >= p.max_pages) return;
        const int pp = ld_global_ca_s32(&p.block_table[seq * p.max_pages + lp]);
        if (pp < 0 || pp >= p.num_pages) return;

        uint8_t* entry =
            p.main_kv_cache +
            (static_cast<int64_t>(pp) * kQsaPageSize + po) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
            static_cast<int64_t>(head) * kQsaNvfp4EntryBytes;
        pack_nvfp4_8_dev(x, lane, entry);
    } else if (blk_h == 9) {
        const int head = warp_id;
        const BF16* src = qkv_row + (2 * kQsaNumQHeads + kQsaNumKVHeads + head) * kQsaHeadDim;
        const uint4 raw_v = ld_in_u4(src + lane * 8);

        const int q_end = ld_global_ca_s32(&p.cu_seqlens_q[seq + 1]);
        const int logical_pos = ld_global_ca_s32(&p.seq_lens[seq]) - (q_end - token);
        if (logical_pos < 0 || logical_pos >= kQsaMaxContext) return;
        const int lp = logical_pos / kQsaPageSize;
        const int po = logical_pos % kQsaPageSize;
        if (lp < 0 || lp >= p.max_pages) return;
        const int pp = ld_global_ca_s32(&p.block_table[seq * p.max_pages + lp]);
        if (pp < 0 || pp >= p.num_pages) return;

        uint8_t* entry =
            p.main_kv_cache +
            (static_cast<int64_t>(pp) * kQsaPageSize + po) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
            static_cast<int64_t>(head) * kQsaNvfp4EntryBytes;
        const BF16* bv = reinterpret_cast<const BF16*>(&raw_v);
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __bfloat162float(bv[i]);
        }
        pack_nvfp4_8_dev(v, lane, entry + kQsaNvfp4HalfBytes);
    } else {
        const int iqh = (blk_h - 10) * 2 + warp_id;
        const BF16* src = reinterpret_cast<const BF16*>(p.index_qk) +
                          static_cast<int64_t>(token) * p.idx_stride +
                          iqh * kQsaIndexDim;
        const BF16* nw = reinterpret_cast<const BF16*>(p.iq_norm_w);

        float x[4];
        float sum_sq = 0.0f;
        const uint2 raw_x = ld_in_u2(src + lane * 4);
        const uint2 raw_w = __ldg(reinterpret_cast<const uint2*>(nw + lane * 4));
        const BF16* bx = reinterpret_cast<const BF16*>(&raw_x);
        const BF16* bw = reinterpret_cast<const BF16*>(&raw_w);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float val = __bfloat162float(bx[i]);
            x[i] = val;
            sum_sq = fmaf(val, val, sum_sq);
        }
        sum_sq = warp_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIndexDim)) + p.eps);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float w = __bfloat162float(bw[i]) + 1.0f;
            x[i] = bf16_round_dev(x[i] * inv_rms * w);
        }

        if constexpr (!kIs2D) {
            if (lane < 16) {
                int64_t ap = pos_t;
                if (ap < 0) ap = 0;
                if (ap >= p.max_context) ap = p.max_context - 1;
                const int r_off = (lane & 7) * 4;
                const uint2 raw_c = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + r_off]));
                const uint2 raw_s = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                const bool is_hi = (lane >= 8);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float partner = __shfl_xor_sync(0x0000FFFFu, x[i], 8);
                    const float c = __bfloat162float(bc[i]);
                    const float s = __bfloat162float(bs[i]);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c + partner * s)
                                 : bf16_round_dev(x[i] * c - partner * s);
                }
            }
        } else {
            int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                true, p.mrope_h, p.mrope_w);
            if (axis_pos < 0) axis_pos = 0;
            if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
            const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
            const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
            const int r_off = (lane & 7) * 4;
            float c_reg[4], s_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
            }
            if (lane < 16) {
                const bool is_hi = (lane >= 8);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float partner = __shfl_xor_sync(0x0000FFFFu, x[i], 8);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c_reg[i] + partner * s_reg[i])
                                 : bf16_round_dev(x[i] * c_reg[i] - partner * s_reg[i]);
                }
            }
        }

        uint8_t* dst = p.iq_out +
                       (static_cast<int64_t>(token) * kQsaIndexHeads + iqh) * kQsaIndexDim;
        uint32_t pack4 = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            pack4 |= static_cast<uint32_t>(f32_to_e4m3fn_dev(x[i])) << (8 * i);
        }
        *reinterpret_cast<uint32_t*>(dst + lane * 4) = pack4;
    }
}

// ============================================================================
// 1c+1d. 融合 4 线程束的索引 K 压缩 + 无竞争的未压缩尾部环形缓冲区更新
//        Only g_local == 0 can ever read raw_tail_k/raw_tail_pos (since for
//        g_local >= 1, gp0 = (chunk_start/4 + g_local)*4 > chunk_start).
//        Therefore g_local == 0 updates raw_tail_k/raw_tail_pos immediately
//        after finishing its own read, eliminating a separate kernel launch.
// ============================================================================
__global__ __launch_bounds__(128)
void qsa_compress_and_tail_kernel(QsaPrepareParams p) {
    constexpr int kWarpsPerBlock = 4;
    const int seq = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_local = static_cast<int>(blockIdx.y) * kWarpsPerBlock + warp_id;
    if (seq >= p.num_seqs) { pdl_trigger_launch(); return; }

    const bool do_tail = (g_local == 0);
    const bool try_comp = (g_local < p.max_groups_per_seq);
    if (!do_tail && !try_comp) { pdl_trigger_launch(); return; }

    const int q_start = ld_global_ca_s32(&p.cu_seqlens_q[seq]);
    const int q_end = ld_global_ca_s32(&p.cu_seqlens_q[seq + 1]);
    const int q_len = q_end - q_start;
    if (q_len <= 0) { pdl_trigger_launch(); return; }

    const int chunk_end = ld_global_ca_s32(&p.seq_lens[seq]) - 1;
    const int chunk_start = chunk_end - q_len + 1;
    const int slot = (p.state_indices != nullptr)
        ? ld_global_ca_s32(&p.state_indices[seq])
        : seq;
    const bool has_init = (slot >= 0) &&
        (p.has_initial_states == nullptr || ld_global_ca_u8(&p.has_initial_states[seq]) != 0u);
    const BF16* idx_qk = reinterpret_cast<const BF16*>(p.index_qk);
    BF16* raw_tail = reinterpret_cast<BF16*>(p.raw_tail_k);
    pdl_wait_primary();

    if (try_comp && chunk_start >= 0 && chunk_end < kQsaMaxContext) {
        const int first_g = chunk_start / kQsaCompressRatio;
        const int end_g = (chunk_end + 1) / kQsaCompressRatio;
        const int g = first_g + g_local;
        if (g < end_g) {
            const int lp = g / kQsaBlocksPerPage;
            const int po = g % kQsaBlocksPerPage;
            const int pp = (lp >= 0 && lp < p.max_pages)
                ? ld_global_ca_s32(&p.block_table[seq * p.max_pages + lp])
                : -1;
            if (pp >= 0 && pp < p.num_pages) {
                const int gp0 = g * kQsaCompressRatio;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int r = 0; r < kQsaCompressRatio; ++r) {
                    const int pos = gp0 + r;
                    uint2 raw = make_uint2(0u, 0u);
                    if (pos >= chunk_start) {
                        const BF16* src_row =
                            idx_qk +
                            static_cast<int64_t>(q_start + (pos - chunk_start)) * p.idx_stride +
                            kQsaIndexHeads * kQsaIndexDim;
                        raw = ld_global_ca_u2(reinterpret_cast<const uint2*>(src_row + lane * 4));
                    } else if (has_init) {
                        const BF16* src_row =
                            raw_tail +
                            (static_cast<int64_t>(slot) * kQsaCompressRatio + (pos & 3)) *
                                kQsaIndexDim;
                        raw = ld_global_ca_u2(reinterpret_cast<const uint2*>(src_row + lane * 4));
                    }
                    const BF16* br = reinterpret_cast<const BF16*>(&raw);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sum[i] += __bfloat162float(br[i]);
                    }
                }

                float pooled[4];
                float sum_sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pooled[i] = bf16_round_dev(sum[i] * (1.0f / static_cast<float>(kQsaCompressRatio)));
                    sum_sq += pooled[i] * pooled[i];
                }
                sum_sq = warp_sum(sum_sq);
                const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIndexDim)) + p.eps);
                const BF16* nw = reinterpret_cast<const BF16*>(p.ik_norm_w);
                const uint2 raw_w = __ldg(reinterpret_cast<const uint2*>(nw + lane * 4));
                const BF16* bw = reinterpret_cast<const BF16*>(&raw_w);

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float w = __bfloat162float(bw[i]) + 1.0f;
                    pooled[i] = bf16_round_dev(pooled[i] * inv_rms * w);
                }

                int64_t pos_t = gp0;
                int64_t pos_h = gp0;
                int64_t pos_w = gp0;
                if (p.is_2d_mrope) {
                    if (gp0 >= chunk_start) {
                        const int tok0 = q_start + (gp0 - chunk_start);
                        pos_t = ld_global_ca_s64(&p.positions[tok0]);
                        pos_h = ld_global_ca_s64(&p.positions[p.num_tokens + tok0]);
                        pos_w = ld_global_ca_s64(&p.positions[2 * p.num_tokens + tok0]);
                    } else if (p.raw_tail_pos != nullptr) {
                        if (has_init) {
                            const int64_t* tp = p.raw_tail_pos +
                                                (static_cast<int64_t>(slot) * kQsaCompressRatio +
                                                 (gp0 & 3)) *
                                                    3;
                            pos_t = ld_global_ca_s64(&tp[0]);
                            pos_h = ld_global_ca_s64(&tp[1]);
                            pos_w = ld_global_ca_s64(&tp[2]);
                        } else {
                            pos_t = 0;
                            pos_h = 0;
                            pos_w = 0;
                        }
                    }
                }
                const BF16* rope_table = reinterpret_cast<const BF16*>(p.rope_table);
                if (!p.is_2d_mrope) {
                    if (lane < 16) {
                        int64_t ap = pos_t;
                        if (ap < 0) ap = 0;
                        if (ap >= p.max_context) ap = p.max_context - 1;
                        const int r_off = (lane & 7) * 4;
                        const uint2 raw_c = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + r_off]));
                        const uint2 raw_s = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                        const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                        const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                        const bool is_hi = (lane >= 8);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float partner = __shfl_xor_sync(0x0000FFFFu, pooled[i], 8);
                            const float c = __bfloat162float(bc[i]);
                            const float s = __bfloat162float(bs[i]);
                            pooled[i] = is_hi ? bf16_round_dev(pooled[i] * c + partner * s)
                                              : bf16_round_dev(pooled[i] * c - partner * s);
                        }
                    }
                } else {
                    int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                        true, p.mrope_h, p.mrope_w);
                    if (axis_pos < 0) axis_pos = 0;
                    if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
                    const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
                    const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
                    const int r_off = (lane & 7) * 4;
                    float c_reg[4], s_reg[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                        s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
                    }
                    if (lane < 16) {
                        const bool is_hi = (lane >= 8);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float partner = __shfl_xor_sync(0x0000FFFFu, pooled[i], 8);
                            pooled[i] = is_hi ? bf16_round_dev(pooled[i] * c_reg[i] + partner * s_reg[i])
                                              : bf16_round_dev(pooled[i] * c_reg[i] - partner * s_reg[i]);
                        }
                    }
                }

                uint8_t* dst = p.index_k_cache +
                               (static_cast<int64_t>(pp) * kQsaBlocksPerPage + po) * kQsaIndexDim;
                uint32_t pack4 = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pack4 |= static_cast<uint32_t>(f32_to_e4m3fn_dev(pooled[i])) << (8 * i);
                }
                *reinterpret_cast<uint32_t*>(dst + lane * 4) = pack4;
            }
        }
    }

    pdl_trigger_launch();
    if (do_tail && slot >= 0) {
        const int n_write = q_len < kQsaCompressRatio ? q_len : kQsaCompressRatio;
        uint32_t written_mask = 0u;
        for (int r = 0; r < n_write; ++r) {
            const int tok = q_end - n_write + r;
            const int logical_pos = chunk_end - n_write + 1 + r;
            if (logical_pos < 0) continue;
            const int ring_slot = logical_pos & 3;
            written_mask |= (1u << ring_slot);
            const BF16* src = idx_qk + static_cast<int64_t>(tok) * p.idx_stride +
                              kQsaIndexHeads * kQsaIndexDim;
            BF16* dst = raw_tail +
                        (static_cast<int64_t>(slot) * kQsaCompressRatio + ring_slot) * kQsaIndexDim;
            *reinterpret_cast<uint2*>(dst + lane * 4) =
                ld_global_ca_u2(reinterpret_cast<const uint2*>(src + lane * 4));
            if (p.is_2d_mrope && p.raw_tail_pos != nullptr && lane == 0) {
                int64_t* tp = p.raw_tail_pos +
                              (static_cast<int64_t>(slot) * kQsaCompressRatio + ring_slot) * 3;
                tp[0] = ld_global_ca_s64(&p.positions[tok]);
                tp[1] = ld_global_ca_s64(&p.positions[p.num_tokens + tok]);
                tp[2] = ld_global_ca_s64(&p.positions[2 * p.num_tokens + tok]);
            }
        }
        if (!has_init && written_mask != 0xFu) {
            #pragma unroll
            for (int ring_slot = 0; ring_slot < kQsaCompressRatio; ++ring_slot) {
                if ((written_mask & (1u << ring_slot)) == 0u) {
                    BF16* dst = raw_tail +
                                (static_cast<int64_t>(slot) * kQsaCompressRatio + ring_slot) * kQsaIndexDim;
                    *reinterpret_cast<uint2*>(dst + lane * 4) = make_uint2(0u, 0u);
                    if (p.is_2d_mrope && p.raw_tail_pos != nullptr && lane == 0) {
                        int64_t* tp = p.raw_tail_pos +
                                      (static_cast<int64_t>(slot) * kQsaCompressRatio + ring_slot) * 3;
                        tp[0] = 0;
                        tp[1] = 0;
                        tp[2] = 0;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 1e. Single-launch fused QSA prepare for num_tokens <= 2048 (decode/verify &
//     small-chunk prefill):
//     - Eliminates the second kernel launch barrier between main_and_iq and
//       compress_and_tail (zero data dependency between them: disjoint writes
//       and disjoint index_qk heads [0..3] vs [4]).
//     - 将 K（blk_h=8）与 V（blk_h=9）的 NVFP4 打包拆到不同的 64 线程线程块，
//       便于低批量解码时在空闲 SM 上并行执行 K 和 V。
//     - 100% bit-identical to the 2-kernel pipeline for both 1D and 2D M-RoPE.
// ============================================================================
template <bool kIs2D>
__global__ __launch_bounds__(64, 16)
void qsa_prepare_fused_kernel(QsaPrepareParams p, int groups_grid_y) {
    const int bid = static_cast<int>(blockIdx.x);
    const int warp_id = threadIdx.x >> 5;  // 0 or 1
    const int lane = threadIdx.x & 31;
    const int comp_ctas = p.num_seqs * groups_grid_y;
    const BF16* rope_table = reinterpret_cast<const BF16*>(p.rope_table);

    if (bid < comp_ctas) {
        const int seq = (groups_grid_y == 1) ? bid : (bid / groups_grid_y);
        const int g_blk = (groups_grid_y == 1) ? 0 : (bid - seq * groups_grid_y);
        const int g_local = g_blk * 2 + warp_id;
        const bool do_tail = (g_local == 0);
        const bool try_comp = (g_local < p.max_groups_per_seq);
        if (!do_tail && !try_comp) { pdl_trigger_launch(); return; }

        const int q_start = ld_global_ca_s32(&p.cu_seqlens_q[seq]);
        const int q_end = ld_global_ca_s32(&p.cu_seqlens_q[seq + 1]);
        const int q_len = q_end - q_start;
        if (q_len <= 0) { pdl_trigger_launch(); return; }

        const int chunk_end = ld_global_ca_s32(&p.seq_lens[seq]) - 1;
        const int chunk_start = chunk_end - q_len + 1;
        const int slot = (p.state_indices != nullptr)
            ? ld_global_ca_s32(&p.state_indices[seq])
            : seq;
        const bool has_init = (slot >= 0) &&
            (p.has_initial_states == nullptr || ld_global_ca_u8(&p.has_initial_states[seq]) != 0u);
        const BF16* idx_qk = reinterpret_cast<const BF16*>(p.index_qk);
        BF16* raw_tail = reinterpret_cast<BF16*>(p.raw_tail_k);
        pdl_wait_primary();

        if (try_comp && chunk_start >= 0 && chunk_end < kQsaMaxContext) {
            const int first_g = chunk_start / kQsaCompressRatio;
            const int end_g = (chunk_end + 1) / kQsaCompressRatio;
            const int g = first_g + g_local;
            if (g < end_g) {
                const int lp = g / kQsaBlocksPerPage;
                const int po = g % kQsaBlocksPerPage;
                const int pp = (lp >= 0 && lp < p.max_pages)
                    ? ld_global_ca_s32(&p.block_table[seq * p.max_pages + lp])
                    : -1;
                if (pp >= 0 && pp < p.num_pages) {
                    const int gp0 = g * kQsaCompressRatio;
                    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int r = 0; r < kQsaCompressRatio; ++r) {
                        const int pos = gp0 + r;
                        uint2 raw = make_uint2(0u, 0u);
                        if (pos >= chunk_start) {
                            const BF16* src_row =
                                idx_qk +
                                static_cast<int64_t>(q_start + (pos - chunk_start)) * p.idx_stride +
                                kQsaIndexHeads * kQsaIndexDim;
                            raw = ld_global_ca_u2(reinterpret_cast<const uint2*>(src_row + lane * 4));
                        } else if (has_init) {
                            const BF16* src_row =
                                raw_tail +
                                (static_cast<int64_t>(slot) * kQsaCompressRatio + (pos & 3)) *
                                    kQsaIndexDim;
                            raw = ld_global_ca_u2(reinterpret_cast<const uint2*>(src_row + lane * 4));
                        }
                        const BF16* br = reinterpret_cast<const BF16*>(&raw);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            sum[i] += __bfloat162float(br[i]);
                        }
                    }

                    float pooled[4];
                    float sum_sq = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        pooled[i] = bf16_round_dev(sum[i] * (1.0f / static_cast<float>(kQsaCompressRatio)));
                        sum_sq = fmaf(pooled[i], pooled[i], sum_sq);
                    }
                    sum_sq = warp_sum(sum_sq);
                    const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIndexDim)) + p.eps);
                    const BF16* nw = reinterpret_cast<const BF16*>(p.ik_norm_w);
                    const uint2 raw_w = __ldg(reinterpret_cast<const uint2*>(nw + lane * 4));
                    const BF16* bw = reinterpret_cast<const BF16*>(&raw_w);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        pooled[i] = bf16_round_dev(pooled[i] * inv_rms * (__bfloat162float(bw[i]) + 1.0f));
                    }

                    if constexpr (!kIs2D) {
                        if (lane < 16) {
                            int64_t ap = gp0;
                            if (ap < 0) ap = 0;
                            if (ap >= p.max_context) ap = p.max_context - 1;
                            const int r_off = (lane & 7) * 4;
                            const uint2 raw_c = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + r_off]));
                            const uint2 raw_s = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                            const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                            const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                            const bool is_hi = (lane >= 8);
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float partner = __shfl_xor_sync(0x0000FFFFu, pooled[i], 8);
                                const float c = __bfloat162float(bc[i]);
                                const float s = __bfloat162float(bs[i]);
                                pooled[i] = is_hi ? bf16_round_dev(pooled[i] * c + partner * s)
                                                  : bf16_round_dev(pooled[i] * c - partner * s);
                            }
                        }
                    } else {
                        int64_t pos_t = gp0, pos_h = gp0, pos_w = gp0;
                        if (gp0 >= chunk_start) {
                            const int tok0 = q_start + (gp0 - chunk_start);
                            pos_t = ld_global_ca_s64(&p.positions[tok0]);
                            pos_h = ld_global_ca_s64(&p.positions[p.num_tokens + tok0]);
                            pos_w = ld_global_ca_s64(&p.positions[2 * p.num_tokens + tok0]);
                        } else if (p.raw_tail_pos != nullptr) {
                            if (has_init) {
                                const int64_t* tp = p.raw_tail_pos +
                                                    (static_cast<int64_t>(slot) * kQsaCompressRatio +
                                                     (gp0 & 3)) * 3;
                                pos_t = ld_global_ca_s64(&tp[0]);
                                pos_h = ld_global_ca_s64(&tp[1]);
                                pos_w = ld_global_ca_s64(&tp[2]);
                            } else {
                                pos_t = 0;
                                pos_h = 0;
                                pos_w = 0;
                            }
                        }
                        int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                            true, p.mrope_h, p.mrope_w);
                        if (axis_pos < 0) axis_pos = 0;
                        if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
                        const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
                        const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
                        const int r_off = (lane & 7) * 4;
                        float c_reg[4], s_reg[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                            s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
                        }
                        if (lane < 16) {
                            const bool is_hi = (lane >= 8);
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float partner = __shfl_xor_sync(0x0000FFFFu, pooled[i], 8);
                                pooled[i] = is_hi ? bf16_round_dev(pooled[i] * c_reg[i] + partner * s_reg[i])
                                                  : bf16_round_dev(pooled[i] * c_reg[i] - partner * s_reg[i]);
                            }
                        }
                    }

                    uint8_t* dst = p.index_k_cache +
                                   (static_cast<int64_t>(pp) * kQsaBlocksPerPage + po) * kQsaIndexDim;
                    uint32_t pack4 = 0u;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        pack4 |= static_cast<uint32_t>(f32_to_e4m3fn_dev(pooled[i])) << (8 * i);
                    }
                    *reinterpret_cast<uint32_t*>(dst + lane * 4) = pack4;
                }
            }
        }

        pdl_trigger_launch();
        if (do_tail && slot >= 0) {
            const int n_write = q_len < kQsaCompressRatio ? q_len : kQsaCompressRatio;
            uint32_t written_mask = 0u;
            for (int r = 0; r < n_write; ++r) {
                const int tok = q_end - n_write + r;
                const int logical_pos = chunk_end - n_write + 1 + r;
                if (logical_pos < 0) continue;
                const int ring_slot = logical_pos & 3;
                written_mask |= (1u << ring_slot);
                const BF16* src = idx_qk + static_cast<int64_t>(tok) * p.idx_stride +
                                  kQsaIndexHeads * kQsaIndexDim;
                BF16* dst = raw_tail +
                            (static_cast<int64_t>(slot) * kQsaCompressRatio + ring_slot) * kQsaIndexDim;
                *reinterpret_cast<uint2*>(dst + lane * 4) =
                    ld_global_ca_u2(reinterpret_cast<const uint2*>(src + lane * 4));
                if constexpr (kIs2D) {
                    if (p.raw_tail_pos != nullptr && lane == 0) {
                        int64_t* tp = p.raw_tail_pos +
                                      (static_cast<int64_t>(slot) * kQsaCompressRatio + ring_slot) * 3;
                        tp[0] = ld_global_ca_s64(&p.positions[tok]);
                        tp[1] = ld_global_ca_s64(&p.positions[p.num_tokens + tok]);
                        tp[2] = ld_global_ca_s64(&p.positions[2 * p.num_tokens + tok]);
                    }
                }
            }
            if (!has_init && written_mask != 0xFu) {
                #pragma unroll
                for (int ring_slot = 0; ring_slot < kQsaCompressRatio; ++ring_slot) {
                    if ((written_mask & (1u << ring_slot)) == 0u) {
                        BF16* dst = raw_tail +
                                    (static_cast<int64_t>(slot) * kQsaCompressRatio + ring_slot) * kQsaIndexDim;
                        *reinterpret_cast<uint2*>(dst + lane * 4) = make_uint2(0u, 0u);
                        if constexpr (kIs2D) {
                            if (p.raw_tail_pos != nullptr && lane == 0) {
                                int64_t* tp = p.raw_tail_pos +
                                              (static_cast<int64_t>(slot) * kQsaCompressRatio + ring_slot) * 3;
                                tp[0] = 0;
                                tp[1] = 0;
                                tp[2] = 0;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    const int m = bid - comp_ctas;
    const int token = m / 12;
    const int blk_h = m - token * 12;  // 0..7=Q+gate, 8=K, 9=V, 10..11=IQ
    if (token >= p.num_tokens) { pdl_trigger_launch(); return; }

    const int seq = ld_global_ca_s32(&p.seq_ids[token]);
    if (seq < 0 || seq >= p.num_seqs) { pdl_trigger_launch(); return; }

    pdl_wait_primary();
    const BF16* qkv_row = reinterpret_cast<const BF16*>(p.qkv) +
                          static_cast<int64_t>(token) * p.qkv_stride;

    if (blk_h < 8) {
        const int head = blk_h * 2 + warp_id;
        const BF16* src = qkv_row + 2 * head * kQsaHeadDim;
        const BF16* nw = reinterpret_cast<const BF16*>(p.q_norm_w);

        const uint4 raw_x = ld_global_ca_u4(reinterpret_cast<const uint4*>(src + lane * 8));
        const uint4 raw_g = ld_global_ca_u4(reinterpret_cast<const uint4*>(src + kQsaHeadDim + lane * 8));
        const uint4 raw_w = __ldg(reinterpret_cast<const uint4*>(nw + lane * 8));

        BF16* g_dst = reinterpret_cast<BF16*>(p.gate_out) +
                      (static_cast<int64_t>(token) * kQsaNumQHeads + head) * kQsaHeadDim;
        *reinterpret_cast<uint4*>(g_dst + lane * 8) = raw_g;

        float x[8];
        float sum_sq = 0.0f;
        const BF16* bx = reinterpret_cast<const BF16*>(&raw_x);
        const BF16* bw = reinterpret_cast<const BF16*>(&raw_w);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float val = __bfloat162float(bx[i]);
            x[i] = val;
            sum_sq = fmaf(val, val, sum_sq);
        }
        sum_sq = warp_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaHeadDim)) + p.eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = bf16_round_dev(x[i] * inv_rms * (__bfloat162float(bw[i]) + 1.0f));
        }

        const int64_t pos_t = ld_global_ca_s64(&p.positions[token]);
        if constexpr (!kIs2D) {
            if (lane < 8) {
                int64_t ap = pos_t;
                if (ap < 0) ap = 0;
                if (ap >= p.max_context) ap = p.max_context - 1;
                const int r_off = (lane & 3) * 8;
                const uint4 raw_c = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + r_off]));
                const uint4 raw_s = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    const float c = __bfloat162float(bc[i]);
                    const float s = __bfloat162float(bs[i]);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c + partner * s)
                                 : bf16_round_dev(x[i] * c - partner * s);
                }
            }
        } else {
            const int64_t pos_h = ld_global_ca_s64(&p.positions[p.num_tokens + token]);
            const int64_t pos_w = ld_global_ca_s64(&p.positions[2 * p.num_tokens + token]);
            int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                true, p.mrope_h, p.mrope_w);
            if (axis_pos < 0) axis_pos = 0;
            if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
            const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
            const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
            const int r_off = (lane & 3) * 8;
            float c_reg[8], s_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
            }
            if (lane < 8) {
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c_reg[i] + partner * s_reg[i])
                                 : bf16_round_dev(x[i] * c_reg[i] - partner * s_reg[i]);
                }
            }
        }

        BF16* q_dst = reinterpret_cast<BF16*>(p.q_out) +
                      (static_cast<int64_t>(token) * kQsaNumQHeads + head) * kQsaHeadDim;
        uint4 q_pack;
        BF16* bq = reinterpret_cast<BF16*>(&q_pack);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bq[i] = __float2bfloat16_rn(x[i]);
        }
        pdl_trigger_launch();
        *reinterpret_cast<uint4*>(q_dst + lane * 8) = q_pack;
    } else if (blk_h == 8) {
        const int head = warp_id;
        const BF16* src = qkv_row + (2 * kQsaNumQHeads + head) * kQsaHeadDim;
        const BF16* nw = reinterpret_cast<const BF16*>(p.k_norm_w);

        const uint4 raw_x = ld_global_ca_u4(reinterpret_cast<const uint4*>(src + lane * 8));
        const uint4 raw_w = __ldg(reinterpret_cast<const uint4*>(nw + lane * 8));

        float x[8];
        float sum_sq = 0.0f;
        const BF16* bx = reinterpret_cast<const BF16*>(&raw_x);
        const BF16* bw = reinterpret_cast<const BF16*>(&raw_w);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float val = __bfloat162float(bx[i]);
            x[i] = val;
            sum_sq = fmaf(val, val, sum_sq);
        }
        sum_sq = warp_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaHeadDim)) + p.eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = bf16_round_dev(x[i] * inv_rms * (__bfloat162float(bw[i]) + 1.0f));
        }

        const int64_t pos_t = ld_global_ca_s64(&p.positions[token]);
        if constexpr (!kIs2D) {
            if (lane < 8) {
                int64_t ap = pos_t;
                if (ap < 0) ap = 0;
                if (ap >= p.max_context) ap = p.max_context - 1;
                const int r_off = (lane & 3) * 8;
                const uint4 raw_c = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + r_off]));
                const uint4 raw_s = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    const float c = __bfloat162float(bc[i]);
                    const float s = __bfloat162float(bs[i]);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c + partner * s)
                                 : bf16_round_dev(x[i] * c - partner * s);
                }
            }
        } else {
            const int64_t pos_h = ld_global_ca_s64(&p.positions[p.num_tokens + token]);
            const int64_t pos_w = ld_global_ca_s64(&p.positions[2 * p.num_tokens + token]);
            int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                true, p.mrope_h, p.mrope_w);
            if (axis_pos < 0) axis_pos = 0;
            if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
            const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
            const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
            const int r_off = (lane & 3) * 8;
            float c_reg[8], s_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
            }
            if (lane < 8) {
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c_reg[i] + partner * s_reg[i])
                                 : bf16_round_dev(x[i] * c_reg[i] - partner * s_reg[i]);
                }
            }
        }

        const int q_end = ld_global_ca_s32(&p.cu_seqlens_q[seq + 1]);
        const int logical_pos = ld_global_ca_s32(&p.seq_lens[seq]) - (q_end - token);
        if (logical_pos < 0 || logical_pos >= kQsaMaxContext) { pdl_trigger_launch(); return; }
        const int lp = logical_pos / kQsaPageSize;
        const int po = logical_pos % kQsaPageSize;
        if (lp < 0 || lp >= p.max_pages) { pdl_trigger_launch(); return; }
        const int pp = ld_global_ca_s32(&p.block_table[seq * p.max_pages + lp]);
        if (pp < 0 || pp >= p.num_pages) { pdl_trigger_launch(); return; }

        uint8_t* entry =
            p.main_kv_cache +
            (static_cast<int64_t>(pp) * kQsaPageSize + po) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
            static_cast<int64_t>(head) * kQsaNvfp4EntryBytes;
        pdl_trigger_launch();
        pack_nvfp4_8_dev(x, lane, entry);
    } else if (blk_h == 9) {
        const int head = warp_id;
        const BF16* src = qkv_row + (2 * kQsaNumQHeads + kQsaNumKVHeads + head) * kQsaHeadDim;
        const uint4 raw_v = ld_global_ca_u4(reinterpret_cast<const uint4*>(src + lane * 8));

        const int q_end = ld_global_ca_s32(&p.cu_seqlens_q[seq + 1]);
        const int logical_pos = ld_global_ca_s32(&p.seq_lens[seq]) - (q_end - token);
        if (logical_pos < 0 || logical_pos >= kQsaMaxContext) { pdl_trigger_launch(); return; }
        const int lp = logical_pos / kQsaPageSize;
        const int po = logical_pos % kQsaPageSize;
        if (lp < 0 || lp >= p.max_pages) { pdl_trigger_launch(); return; }
        const int pp = ld_global_ca_s32(&p.block_table[seq * p.max_pages + lp]);
        if (pp < 0 || pp >= p.num_pages) { pdl_trigger_launch(); return; }

        uint8_t* entry =
            p.main_kv_cache +
            (static_cast<int64_t>(pp) * kQsaPageSize + po) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
            static_cast<int64_t>(head) * kQsaNvfp4EntryBytes;
        const BF16* bv = reinterpret_cast<const BF16*>(&raw_v);
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __bfloat162float(bv[i]);
        }
        pdl_trigger_launch();
        pack_nvfp4_8_dev(v, lane, entry + kQsaNvfp4HalfBytes);
    } else {
        const int iqh = (blk_h - 10) * 2 + warp_id;
        const BF16* src = reinterpret_cast<const BF16*>(p.index_qk) +
                          static_cast<int64_t>(token) * p.idx_stride +
                          iqh * kQsaIndexDim;
        const BF16* nw = reinterpret_cast<const BF16*>(p.iq_norm_w);

        float x[4];
        float sum_sq = 0.0f;
        const uint2 raw_x = ld_global_ca_u2(reinterpret_cast<const uint2*>(src + lane * 4));
        const uint2 raw_w = __ldg(reinterpret_cast<const uint2*>(nw + lane * 4));
        const BF16* bx = reinterpret_cast<const BF16*>(&raw_x);
        const BF16* bw = reinterpret_cast<const BF16*>(&raw_w);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float val = __bfloat162float(bx[i]);
            x[i] = val;
            sum_sq = fmaf(val, val, sum_sq);
        }
        sum_sq = warp_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIndexDim)) + p.eps);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = bf16_round_dev(x[i] * inv_rms * (__bfloat162float(bw[i]) + 1.0f));
        }

        const int64_t pos_t = ld_global_ca_s64(&p.positions[token]);
        if constexpr (!kIs2D) {
            if (lane < 16) {
                int64_t ap = pos_t;
                if (ap < 0) ap = 0;
                if (ap >= p.max_context) ap = p.max_context - 1;
                const int r_off = (lane & 7) * 4;
                const uint2 raw_c = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + r_off]));
                const uint2 raw_s = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                const bool is_hi = (lane >= 8);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float partner = __shfl_xor_sync(0x0000FFFFu, x[i], 8);
                    const float c = __bfloat162float(bc[i]);
                    const float s = __bfloat162float(bs[i]);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c + partner * s)
                                 : bf16_round_dev(x[i] * c - partner * s);
                }
            }
        } else {
            const int64_t pos_h = ld_global_ca_s64(&p.positions[p.num_tokens + token]);
            const int64_t pos_w = ld_global_ca_s64(&p.positions[2 * p.num_tokens + token]);
            int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                true, p.mrope_h, p.mrope_w);
            if (axis_pos < 0) axis_pos = 0;
            if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
            const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
            const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
            const int r_off = (lane & 7) * 4;
            float c_reg[4], s_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
            }
            if (lane < 16) {
                const bool is_hi = (lane >= 8);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float partner = __shfl_xor_sync(0x0000FFFFu, x[i], 8);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c_reg[i] + partner * s_reg[i])
                                 : bf16_round_dev(x[i] * c_reg[i] - partner * s_reg[i]);
                }
            }
        }

        uint8_t* dst = p.iq_out +
                       (static_cast<int64_t>(token) * kQsaIndexHeads + iqh) * kQsaIndexDim;
        uint32_t pack4 = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            pack4 |= static_cast<uint32_t>(f32_to_e4m3fn_dev(x[i])) << (8 * i);
        }
        pdl_trigger_launch();
        *reinterpret_cast<uint32_t*>(dst + lane * 4) = pack4;
    }
}

// ============================================================================
// 1f. 单次启动的多步验证 QSA 准备核函数（步优先布局 [verify_steps, B]）：
//     - 用每层 1 次兼容 CUDA 图捕获与 SM120 提前启动的核函数调用，
//       替代 gather_qsa_raw_tail + verify_steps * qsa_prepare +
//       (verify_steps - 1) * snapshot_dense_raw_tail + scatter_qsa_raw_tail。
//     - 并行 256 线程（8 个线程束）设计：
//         * comp_ctas = num_seqs（每序列 1 个线程块）：在等待前序核函数完成前先加载初始尾部环，
//           等待完成后加载 cur_k[0..min(S,16)-1] 到 5.5 KiB 共享内存（通过 __syncthreads() 避免先读后写冲突），
//           跨线程束并行完成所有不超过 (S+3)/4 组的压缩，随即发出后续核函数提前启动信号，
//           并并行写回全部 S-1 份快照与 1 份最终尾部环（S<=8 时单轮并行完成），
//           与下游 qsa_index_score 重叠执行。
//         * 其余 M * 3 个线程块并行处理全部 M = B * verify_steps 个词元的
//           Q+门控（blk_h 0..1，每线程块 8 个头）、主 K（blk_h 2，线程束 0..1）、
//           主 V（blk_h 2，线程束 2..3）与索引 Q（blk_h 2，线程束 4..7）。
//     - 对一维和二维 M-RoPE（含 S > 16）均与串行流程逐位一致。
// ============================================================================
template <bool kIs2D>
__global__ __launch_bounds__(256, kIs2D ? 3 : 4)
void qsa_prepare_verify_multistep_kernel(QsaPrepareVerifyMultistepParams p, int comp_ctas) {
    static_assert(kQsaNumQHeads == 16 && kQsaNumKVHeads == 2 && kQsaIndexHeads == 4,
                  "qsa_prepare_verify_multistep_kernel 256T layout assumes 16Q / 2KV / 4IQ heads");
    constexpr int kVerifyMaxSmemSteps = 16;

    __shared__ uint2 s_init_k[kQsaCompressRatio][32];
    __shared__ uint2 s_cur_k[kVerifyMaxSmemSteps][32];
    __shared__ int64_t s_init_pos[kIs2D ? kQsaCompressRatio : 1][3];
    __shared__ int64_t s_cur_pos[kIs2D ? kVerifyMaxSmemSteps : 1][3];

    const int bid = static_cast<int>(blockIdx.x);
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const BF16* rope_table = reinterpret_cast<const BF16*>(p.rope_table);
    const int total_tokens = (p.cu_seqlens_q != nullptr && p.total_tokens > 0)
        ? p.total_tokens
        : (p.num_seqs * p.verify_steps);
    const int64_t pos_stride =
        static_cast<int64_t>((p.positions_stride > 0) ? p.positions_stride : total_tokens);

    if (bid < comp_ctas) {
        const int b = bid;
        const int row_start = (p.cu_seqlens_q != nullptr)
            ? ld_global_ca_s32(&p.cu_seqlens_q[b])
            : 0;
        const int steps_b = (p.cu_seqlens_q != nullptr)
            ? (ld_global_ca_s32(&p.cu_seqlens_q[b + 1]) - row_start)
            : p.verify_steps;
        if (steps_b <= 0) {
            pdl_wait_primary();
            pdl_trigger_launch();
            return;
        }
        const int slot = (p.state_indices != nullptr)
            ? ld_global_ca_s32(&p.state_indices[b])
            : b;
        const bool has_init = (slot >= 0) &&
            (p.has_initial_states == nullptr || ld_global_ca_u8(&p.has_initial_states[b]) != 0u);
        const int final_seq_len = ld_global_ca_s32(&p.final_seq_lens[b]);
        const int start_pos = final_seq_len - steps_b;

        BF16* raw_tail_pool = reinterpret_cast<BF16*>(p.raw_tail_k_pool);
        const BF16* idx_qk = reinterpret_cast<const BF16*>(p.index_qk);

        // 第一步（等待前序核函数完成前）：线程束 0..3 将初始尾部环 ring[0..3] 加载到共享内存。
        if (warp_id < kQsaCompressRatio) {
            uint2 rk = make_uint2(0u, 0u);
            if (has_init) {
                const BF16* src_pool = raw_tail_pool +
                    (static_cast<int64_t>(slot) * kQsaCompressRatio + warp_id) * kQsaIndexDim +
                    lane * 4;
                rk = ld_global_ca_u2(reinterpret_cast<const uint2*>(src_pool));
            }
            s_init_k[warp_id][lane] = rk;
            if constexpr (kIs2D) {
                if (p.raw_tail_pos_pool != nullptr && lane == 0) {
                    int64_t pt = 0, ph = 0, pw = 0;
                    if (has_init) {
                        const int64_t* sp = p.raw_tail_pos_pool +
                            (static_cast<int64_t>(slot) * kQsaCompressRatio + warp_id) * 3;
                        pt = ld_global_ca_s64(&sp[0]);
                        ph = ld_global_ca_s64(&sp[1]);
                        pw = ld_global_ca_s64(&sp[2]);
                    }
                    s_init_pos[warp_id][0] = pt;
                    s_init_pos[warp_id][1] = ph;
                    s_init_pos[warp_id][2] = pw;
                }
            }
        }

        pdl_wait_primary();

        // 第二步（等待前序核函数完成后）：线程束 0..7 将 cur_k[0..min(steps_b,16)-1] 加载到共享内存。
        const int smem_steps =
            (steps_b < kVerifyMaxSmemSteps) ? steps_b : kVerifyMaxSmemSteps;
        for (int u = warp_id; u < smem_steps; u += 8) {
            const int tok = (p.cu_seqlens_q != nullptr)
                ? (row_start + u)
                : (u * p.num_seqs + b);
            const BF16* src_k = idx_qk +
                static_cast<int64_t>(tok) * p.idx_stride +
                kQsaIndexHeads * kQsaIndexDim;
            s_cur_k[u][lane] = ld_global_ca_u2(reinterpret_cast<const uint2*>(src_k + lane * 4));
            if constexpr (kIs2D) {
                if (p.raw_tail_pos_pool != nullptr && lane == 0) {
                    s_cur_pos[u][0] = ld_global_ca_s64(&p.positions[tok]);
                    s_cur_pos[u][1] = ld_global_ca_s64(&p.positions[pos_stride + tok]);
                    s_cur_pos[u][2] = ld_global_ca_s64(&p.positions[2 * pos_stride + tok]);
                }
            }
        }
        // 确保 raw_tail_pool[slot] 与 index_qk 的全部共享内存读取在任何写回前完成（避免先读后写冲突）。
        __syncthreads();

        auto load_ring_k = [&](int u_src, int pos_src, int r) -> uint2 {
            if (u_src < 0 || pos_src < 0) return s_init_k[r][lane];
            if (u_src < kVerifyMaxSmemSteps) return s_cur_k[u_src][lane];
            const int tok = (p.cu_seqlens_q != nullptr)
                ? (row_start + u_src)
                : (u_src * p.num_seqs + b);
            const BF16* src_k = idx_qk +
                static_cast<int64_t>(tok) * p.idx_stride +
                kQsaIndexHeads * kQsaIndexDim;
            return ld_global_ca_u2(reinterpret_cast<const uint2*>(src_k + lane * 4));
        };

        auto load_ring_pos = [&](int u_src, int pos_src, int r,
                                 int64_t& pt, int64_t& ph, int64_t& pw) {
            if (u_src < 0 || pos_src < 0) {
                pt = s_init_pos[r][0];
                ph = s_init_pos[r][1];
                pw = s_init_pos[r][2];
            } else if (u_src < kVerifyMaxSmemSteps) {
                pt = s_cur_pos[u_src][0];
                ph = s_cur_pos[u_src][1];
                pw = s_cur_pos[u_src][2];
            } else {
                const int tok = (p.cu_seqlens_q != nullptr)
                    ? (row_start + u_src)
                    : (u_src * p.num_seqs + b);
                pt = ld_global_ca_s64(&p.positions[tok]);
                ph = ld_global_ca_s64(&p.positions[pos_stride + tok]);
                pw = ld_global_ca_s64(&p.positions[2 * pos_stride + tok]);
            }
        };

        // 第三步：并行压缩 [0..steps_b-1] 区间内所有已凑满的 4 词元分组。
        const int first_comp_pos = (start_pos < 0) ? 3 : (start_pos | 3);
        const int first_comp_t = first_comp_pos - start_pos;
        for (int g_idx = warp_id; ; g_idx += 8) {
            const int t_comp = first_comp_t + g_idx * kQsaCompressRatio;
            if (t_comp >= steps_b) break;
            const int logical_pos = start_pos + t_comp;
            if (logical_pos >= kQsaMaxContext) break;

            const int g = logical_pos >> 2;
            const int lp = g / kQsaBlocksPerPage;
            const int po = g % kQsaBlocksPerPage;
            const int pp = (lp >= 0 && lp < p.max_pages)
                ? ld_global_ca_s32(&p.block_table[b * p.max_pages + lp])
                : -1;
            if (pp >= 0 && pp < p.num_pages) {
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                auto accum_u2 = [&](const uint2& u) {
                    const BF16* br = reinterpret_cast<const BF16*>(&u);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sum[i] += __bfloat162float(br[i]);
                    }
                };
                // Exact FP32 accumulation order r = 0, 1, 2, 3.
                accum_u2(load_ring_k(t_comp - 3, logical_pos - 3, 0));
                accum_u2(load_ring_k(t_comp - 2, logical_pos - 2, 1));
                accum_u2(load_ring_k(t_comp - 1, logical_pos - 1, 2));
                accum_u2(load_ring_k(t_comp,     logical_pos,     3));

                float pooled[4];
                float sum_sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pooled[i] = bf16_round_dev(sum[i] * (1.0f / static_cast<float>(kQsaCompressRatio)));
                    sum_sq = fmaf(pooled[i], pooled[i], sum_sq);
                }
                sum_sq = warp_sum(sum_sq);
                const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIndexDim)) + p.eps);
                const BF16* ik_nw = reinterpret_cast<const BF16*>(p.ik_norm_w);
                const uint2 raw_ik_w = __ldg(reinterpret_cast<const uint2*>(ik_nw + lane * 4));
                const BF16* bw = reinterpret_cast<const BF16*>(&raw_ik_w);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pooled[i] = bf16_round_dev(pooled[i] * inv_rms * (__bfloat162float(bw[i]) + 1.0f));
                }

                const int64_t gp0 = static_cast<int64_t>(g) * kQsaCompressRatio;
                if constexpr (!kIs2D) {
                    if (lane < 16) {
                        int64_t ap = gp0;
                        if (ap < 0) ap = 0;
                        if (ap >= p.max_context) ap = p.max_context - 1;
                        const int r_off = (lane & 7) * 4;
                        const uint2 raw_c = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + r_off]));
                        const uint2 raw_s = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                        const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                        const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                        const bool is_hi = (lane >= 8);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float partner = __shfl_xor_sync(0x0000FFFFu, pooled[i], 8);
                            const float c = __bfloat162float(bc[i]);
                            const float s = __bfloat162float(bs[i]);
                            pooled[i] = is_hi ? bf16_round_dev(pooled[i] * c + partner * s)
                                              : bf16_round_dev(pooled[i] * c - partner * s);
                        }
                    }
                } else {
                    int64_t pos_t = gp0, pos_h = gp0, pos_w = gp0;
                    if (p.raw_tail_pos_pool != nullptr) {
                        load_ring_pos(t_comp - 3, logical_pos - 3, 0, pos_t, pos_h, pos_w);
                    }
                    int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                        true, p.mrope_h, p.mrope_w);
                    if (axis_pos < 0) axis_pos = 0;
                    if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
                    const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
                    const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
                    const int r_off = (lane & 7) * 4;
                    float c_reg[4], s_reg[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                        s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
                    }
                    if (lane < 16) {
                        const bool is_hi = (lane >= 8);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float partner = __shfl_xor_sync(0x0000FFFFu, pooled[i], 8);
                            pooled[i] = is_hi ? bf16_round_dev(pooled[i] * c_reg[i] + partner * s_reg[i])
                                              : bf16_round_dev(pooled[i] * c_reg[i] - partner * s_reg[i]);
                        }
                    }
                }

                uint8_t* dst = p.index_k_cache +
                    (static_cast<int64_t>(pp) * kQsaBlocksPerPage + po) * kQsaIndexDim;
                uint32_t pack4 = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pack4 |= static_cast<uint32_t>(f32_to_e4m3fn_dev(pooled[i])) << (8 * i);
                }
                *reinterpret_cast<uint32_t*>(dst + lane * 4) = pack4;
            }
        }

        // 所有 index_k_cache 写入均已在发出提前启动信号前完成；快照与最终尾部环
        // 不会被下游 qsa_index_score/qsa_sparse_attn 读取，因此可以安全重叠执行。
        pdl_trigger_launch();

        // 第四步（发出提前启动信号后）：统一并行写回 (steps_b - 1) 份快照与 1 份最终尾部环。
        // steps_b == 1 时只写回最终尾部环，不写任何快照；
        // steps_b <= 8 时，最多 7 份快照加 1 份最终尾部环可在 8 个线程束的一轮并行写入内完成。
        for (int idx = warp_id; idx < steps_b; idx += 8) {
            const bool is_final = (idx == steps_b - 1);
            const int dst_slot = is_final
                ? slot
                : ((p.snap_base_slot >= 0) ? (p.snap_base_slot + b * p.snap_stride + idx) : -1);
            if (dst_slot < 0) continue;

            const int p_t = start_pos + idx;
            BF16* dst_ring = raw_tail_pool +
                static_cast<int64_t>(dst_slot) * kQsaCompressRatio * kQsaIndexDim + lane * 4;
            #pragma unroll
            for (int r = 0; r < kQsaCompressRatio; ++r) {
                const int dist = (p_t - r) & 3;
                const int u_src = idx - dist;
                const int pos_src = p_t - dist;
                *reinterpret_cast<uint2*>(dst_ring + r * kQsaIndexDim) = load_ring_k(u_src, pos_src, r);
            }
            if constexpr (kIs2D) {
                if (p.raw_tail_pos_pool != nullptr && lane < kQsaCompressRatio) {
                    const int r = lane;
                    const int dist = (p_t - r) & 3;
                    const int u_src = idx - dist;
                    const int pos_src = p_t - dist;
                    int64_t pt, ph, pw;
                    load_ring_pos(u_src, pos_src, r, pt, ph, pw);
                    int64_t* dp = p.raw_tail_pos_pool +
                        (static_cast<int64_t>(dst_slot) * kQsaCompressRatio + r) * 3;
                    dp[0] = pt;
                    dp[1] = ph;
                    dp[2] = pw;
                }
            }
        }
        return;
    }

    const int m = bid - comp_ctas;
    const int token = m / 3;
    const int blk_h = m - token * 3;  // 0..1=Q+gate (8 heads each), 2=K(w0..1)+V(w2..3)+IQ(w4..7)
    if (token >= total_tokens) { pdl_trigger_launch(); return; }

    const int b = (p.seq_ids != nullptr)
        ? ld_global_ca_s32(&p.seq_ids[token])
        : ((p.num_seqs == 1) ? 0 : (token % p.num_seqs));
    if (b < 0 || b >= p.num_seqs) {
        pdl_wait_primary();
        pdl_trigger_launch();
        return;
    }

    pdl_wait_primary();
    const BF16* qkv_row = reinterpret_cast<const BF16*>(p.qkv) +
                          static_cast<int64_t>(token) * p.qkv_stride;

    if (blk_h < 2) {
        const int head = blk_h * 8 + warp_id;
        const BF16* src = qkv_row + 2 * head * kQsaHeadDim;
        const BF16* nw = reinterpret_cast<const BF16*>(p.q_norm_w);

        const uint4 raw_x = ld_global_ca_u4(reinterpret_cast<const uint4*>(src + lane * 8));
        const uint4 raw_g = ld_global_ca_u4(reinterpret_cast<const uint4*>(src + kQsaHeadDim + lane * 8));
        const uint4 raw_w = __ldg(reinterpret_cast<const uint4*>(nw + lane * 8));

        BF16* g_dst = reinterpret_cast<BF16*>(p.gate_out) +
                      (static_cast<int64_t>(token) * kQsaNumQHeads + head) * kQsaHeadDim;
        *reinterpret_cast<uint4*>(g_dst + lane * 8) = raw_g;

        float x[8];
        float sum_sq = 0.0f;
        const BF16* bx = reinterpret_cast<const BF16*>(&raw_x);
        const BF16* bw = reinterpret_cast<const BF16*>(&raw_w);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float val = __bfloat162float(bx[i]);
            x[i] = val;
            sum_sq = fmaf(val, val, sum_sq);
        }
        sum_sq = warp_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaHeadDim)) + p.eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = bf16_round_dev(x[i] * inv_rms * (__bfloat162float(bw[i]) + 1.0f));
        }

        const int64_t pos_t = ld_global_ca_s64(&p.positions[token]);
        if constexpr (!kIs2D) {
            if (lane < 8) {
                int64_t ap = pos_t;
                if (ap < 0) ap = 0;
                if (ap >= p.max_context) ap = p.max_context - 1;
                const int r_off = (lane & 3) * 8;
                const uint4 raw_c = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + r_off]));
                const uint4 raw_s = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    const float c = __bfloat162float(bc[i]);
                    const float s = __bfloat162float(bs[i]);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c + partner * s)
                                 : bf16_round_dev(x[i] * c - partner * s);
                }
            }
        } else {
            const int64_t pos_h = ld_global_ca_s64(&p.positions[pos_stride + token]);
            const int64_t pos_w = ld_global_ca_s64(&p.positions[2 * pos_stride + token]);
            int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                true, p.mrope_h, p.mrope_w);
            if (axis_pos < 0) axis_pos = 0;
            if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
            const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
            const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
            const int r_off = (lane & 3) * 8;
            float c_reg[8], s_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
            }
            if (lane < 8) {
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c_reg[i] + partner * s_reg[i])
                                 : bf16_round_dev(x[i] * c_reg[i] - partner * s_reg[i]);
                }
            }
        }

        BF16* q_dst = reinterpret_cast<BF16*>(p.q_out) +
                      (static_cast<int64_t>(token) * kQsaNumQHeads + head) * kQsaHeadDim;
        uint4 q_pack;
        BF16* bq = reinterpret_cast<BF16*>(&q_pack);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bq[i] = __float2bfloat16_rn(x[i]);
        }
        *reinterpret_cast<uint4*>(q_dst + lane * 8) = q_pack;
        pdl_trigger_launch();
    } else if (warp_id < 2) {
        const int head = warp_id;
        const BF16* src = qkv_row + (2 * kQsaNumQHeads + head) * kQsaHeadDim;
        const BF16* nw = reinterpret_cast<const BF16*>(p.k_norm_w);

        const uint4 raw_x = ld_global_ca_u4(reinterpret_cast<const uint4*>(src + lane * 8));
        const uint4 raw_w = __ldg(reinterpret_cast<const uint4*>(nw + lane * 8));

        float x[8];
        float sum_sq = 0.0f;
        const BF16* bx = reinterpret_cast<const BF16*>(&raw_x);
        const BF16* bw = reinterpret_cast<const BF16*>(&raw_w);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float val = __bfloat162float(bx[i]);
            x[i] = val;
            sum_sq = fmaf(val, val, sum_sq);
        }
        sum_sq = warp_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaHeadDim)) + p.eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = bf16_round_dev(x[i] * inv_rms * (__bfloat162float(bw[i]) + 1.0f));
        }

        const int64_t pos_t = ld_global_ca_s64(&p.positions[token]);
        if constexpr (!kIs2D) {
            if (lane < 8) {
                int64_t ap = pos_t;
                if (ap < 0) ap = 0;
                if (ap >= p.max_context) ap = p.max_context - 1;
                const int r_off = (lane & 3) * 8;
                const uint4 raw_c = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + r_off]));
                const uint4 raw_s = __ldg(reinterpret_cast<const uint4*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    const float c = __bfloat162float(bc[i]);
                    const float s = __bfloat162float(bs[i]);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c + partner * s)
                                 : bf16_round_dev(x[i] * c - partner * s);
                }
            }
        } else {
            const int64_t pos_h = ld_global_ca_s64(&p.positions[pos_stride + token]);
            const int64_t pos_w = ld_global_ca_s64(&p.positions[2 * pos_stride + token]);
            int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                true, p.mrope_h, p.mrope_w);
            if (axis_pos < 0) axis_pos = 0;
            if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
            const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
            const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
            const int r_off = (lane & 3) * 8;
            float c_reg[8], s_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
            }
            if (lane < 8) {
                const bool is_hi = (lane >= 4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor_sync(0x000000FFu, x[i], 4);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c_reg[i] + partner * s_reg[i])
                                 : bf16_round_dev(x[i] * c_reg[i] - partner * s_reg[i]);
                }
            }
        }

        const int logical_pos = (p.cu_seqlens_q != nullptr)
            ? (ld_global_ca_s32(&p.final_seq_lens[b]) -
               (ld_global_ca_s32(&p.cu_seqlens_q[b + 1]) - token))
            : (ld_global_ca_s32(&p.final_seq_lens[b]) - p.verify_steps +
               ((p.num_seqs == 1) ? token : (token / p.num_seqs)));
        if (logical_pos < 0 || logical_pos >= kQsaMaxContext) { pdl_trigger_launch(); return; }
        const int lp = logical_pos / kQsaPageSize;
        const int po = logical_pos % kQsaPageSize;
        if (lp < 0 || lp >= p.max_pages) { pdl_trigger_launch(); return; }
        const int pp = ld_global_ca_s32(&p.block_table[b * p.max_pages + lp]);
        if (pp < 0 || pp >= p.num_pages) { pdl_trigger_launch(); return; }

        uint8_t* entry =
            p.main_kv_cache +
            (static_cast<int64_t>(pp) * kQsaPageSize + po) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
            static_cast<int64_t>(head) * kQsaNvfp4EntryBytes;
        pack_nvfp4_8_dev(x, lane, entry);
        pdl_trigger_launch();
    } else if (warp_id < 4) {
        const int head = warp_id - 2;
        const BF16* src = qkv_row + (2 * kQsaNumQHeads + kQsaNumKVHeads + head) * kQsaHeadDim;
        const uint4 raw_v = ld_global_ca_u4(reinterpret_cast<const uint4*>(src + lane * 8));

        const int logical_pos = (p.cu_seqlens_q != nullptr)
            ? (ld_global_ca_s32(&p.final_seq_lens[b]) -
               (ld_global_ca_s32(&p.cu_seqlens_q[b + 1]) - token))
            : (ld_global_ca_s32(&p.final_seq_lens[b]) - p.verify_steps +
               ((p.num_seqs == 1) ? token : (token / p.num_seqs)));
        if (logical_pos < 0 || logical_pos >= kQsaMaxContext) { pdl_trigger_launch(); return; }
        const int lp = logical_pos / kQsaPageSize;
        const int po = logical_pos % kQsaPageSize;
        if (lp < 0 || lp >= p.max_pages) { pdl_trigger_launch(); return; }
        const int pp = ld_global_ca_s32(&p.block_table[b * p.max_pages + lp]);
        if (pp < 0 || pp >= p.num_pages) { pdl_trigger_launch(); return; }

        uint8_t* entry =
            p.main_kv_cache +
            (static_cast<int64_t>(pp) * kQsaPageSize + po) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
            static_cast<int64_t>(head) * kQsaNvfp4EntryBytes;
        const BF16* bv = reinterpret_cast<const BF16*>(&raw_v);
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __bfloat162float(bv[i]);
        }
        pack_nvfp4_8_dev(v, lane, entry + kQsaNvfp4HalfBytes);
        pdl_trigger_launch();
    } else {
        const int iqh = warp_id - 4;
        const BF16* src = reinterpret_cast<const BF16*>(p.index_qk) +
                          static_cast<int64_t>(token) * p.idx_stride +
                          iqh * kQsaIndexDim;
        const BF16* nw = reinterpret_cast<const BF16*>(p.iq_norm_w);

        float x[4];
        float sum_sq = 0.0f;
        const uint2 raw_x = ld_global_ca_u2(reinterpret_cast<const uint2*>(src + lane * 4));
        const uint2 raw_w = __ldg(reinterpret_cast<const uint2*>(nw + lane * 4));
        const BF16* bx = reinterpret_cast<const BF16*>(&raw_x);
        const BF16* bw = reinterpret_cast<const BF16*>(&raw_w);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float val = __bfloat162float(bx[i]);
            x[i] = val;
            sum_sq = fmaf(val, val, sum_sq);
        }
        sum_sq = warp_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIndexDim)) + p.eps);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = bf16_round_dev(x[i] * inv_rms * (__bfloat162float(bw[i]) + 1.0f));
        }

        const int64_t pos_t = ld_global_ca_s64(&p.positions[token]);
        if constexpr (!kIs2D) {
            if (lane < 16) {
                int64_t ap = pos_t;
                if (ap < 0) ap = 0;
                if (ap >= p.max_context) ap = p.max_context - 1;
                const int r_off = (lane & 7) * 4;
                const uint2 raw_c = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + r_off]));
                const uint2 raw_s = __ldg(reinterpret_cast<const uint2*>(&rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r_off]));
                const BF16* bc = reinterpret_cast<const BF16*>(&raw_c);
                const BF16* bs = reinterpret_cast<const BF16*>(&raw_s);
                const bool is_hi = (lane >= 8);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float partner = __shfl_xor_sync(0x0000FFFFu, x[i], 8);
                    const float c = __bfloat162float(bc[i]);
                    const float s = __bfloat162float(bs[i]);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c + partner * s)
                                 : bf16_round_dev(x[i] * c - partner * s);
                }
            }
        } else {
            const int64_t pos_h = ld_global_ca_s64(&p.positions[pos_stride + token]);
            const int64_t pos_w = ld_global_ca_s64(&p.positions[2 * pos_stride + token]);
            int64_t axis_pos = select_mrope_pos(lane, pos_t, pos_h, pos_w,
                                                true, p.mrope_h, p.mrope_w);
            if (axis_pos < 0) axis_pos = 0;
            if (axis_pos >= p.max_context) axis_pos = p.max_context - 1;
            const float cos_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + lane]));
            const float sin_v = __bfloat162float(__ldg(&rope_table[axis_pos * kQsaRopeDim + kQsaRopeHalf + lane]));
            const int r_off = (lane & 7) * 4;
            float c_reg[4], s_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                c_reg[i] = __shfl_sync(0xffffffffu, cos_v, r_off + i);
                s_reg[i] = __shfl_sync(0xffffffffu, sin_v, r_off + i);
            }
            if (lane < 16) {
                const bool is_hi = (lane >= 8);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float partner = __shfl_xor_sync(0x0000FFFFu, x[i], 8);
                    x[i] = is_hi ? bf16_round_dev(x[i] * c_reg[i] + partner * s_reg[i])
                                 : bf16_round_dev(x[i] * c_reg[i] - partner * s_reg[i]);
                }
            }
        }

        uint8_t* dst = p.iq_out +
                       (static_cast<int64_t>(token) * kQsaIndexHeads + iqh) * kQsaIndexDim;
        uint32_t pack4 = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            pack4 |= static_cast<uint32_t>(f32_to_e4m3fn_dev(x[i])) << (8 * i);
        }
        *reinterpret_cast<uint32_t*>(dst + lane * 4) = pack4;
        pdl_trigger_launch();
    }
}

// ============================================================================
// 2a. SM120 FP8 E4M3 张量核心索引打分核函数
//     - 对 K 和 Q 使用原生 256 位一致性向量读取（每个 128 字节压缩块与查询头的加载指令减半）
//     - 合并为单次向量写入的输出写回（tid4=0/1 -> qa，tid4=2/3 -> qb）
//     - 三条专用分发路径（均兼容 CUDA 图捕获，可变缓冲区不使用只读缓存）：
//         * 1Q（解码 / num_queries <= num_seqs）：0 共享内存，0 屏障同步，2 级 K 预取
//         * 8Q（小规模多查询 / 验证 M=2..31）：纯寄存器共享 K（K 复用 4 倍），
//           0 共享内存，0 屏障同步
//         * 32Q（预填充 / 大规模验证 M>=32）：4 个线程束 × 8Q 在无银行冲突的双缓冲共享内存中
//           共享 64 块 K 分片（K 复用 16 倍，每 64 次矩阵乘加仅 1 次同步），
//           并自动支持按线程束退回到不等长多序列路径。
// ============================================================================
__device__ __forceinline__ void index_score_mma_k128_v8(
    const uint8_v& k0, const uint8_v& k1, const uint8_v& q,
    float& d0, float& d1, float& d2, float& d3) {
    mma_m16n8k32_e4m3_f32(k0.x0, k1.x0, k0.x1, k1.x1, q.x0, q.x1, d0, d1, d2, d3);
    mma_m16n8k32_e4m3_f32(k0.x2, k1.x2, k0.x3, k1.x3, q.x2, q.x3, d0, d1, d2, d3);
    mma_m16n8k32_e4m3_f32(k0.x4, k1.x4, k0.x5, k1.x5, q.x4, q.x5, d0, d1, d2, d3);
    mma_m16n8k32_e4m3_f32(k0.x6, k1.x6, k0.x7, k1.x7, q.x6, q.x7, d0, d1, d2, d3);
}

__device__ __forceinline__ void index_score_load_k16_v8(
    const uint8_t* index_k_cache,
    const int32_t* seq_table,
    int max_pages,
    int num_pages,
    int warp_block_base,
    int vis_max,
    int group,
    int tid4,
    uint8_v& k0, uint8_v& k1) {
    k0 = make_zero_u8v();
    k1 = make_zero_u8v();
    if (warp_block_base >= vis_max) return;
    constexpr int kBlocksPerWarp = 16;
    const int lp = warp_block_base / kQsaBlocksPerPage;
    const int po_base = warp_block_base % kQsaBlocksPerPage;
    const int pp = (lp >= 0 && lp < max_pages) ? ld_global_ca_s32(&seq_table[lp]) : -1;
    if (pp < 0 || pp >= num_pages) return;

    const int rem = vis_max - warp_block_base;
    const uint8_t* k_base =
        index_k_cache +
        (static_cast<int64_t>(pp) * kQsaBlocksPerPage + po_base) * kQsaIndexDim +
        tid4 * 32;
    if (rem >= kBlocksPerWarp) {
        k0 = ld_global_ef_v8_b32(k_base + group * kQsaIndexDim);
        k1 = ld_global_ef_v8_b32(k_base + (group + 8) * kQsaIndexDim);
    } else {
        if (group < rem) {
            k0 = ld_global_ef_v8_b32(k_base + group * kQsaIndexDim);
        }
        if (group + 8 < rem) {
            k1 = ld_global_ef_v8_b32(k_base + (group + 8) * kQsaIndexDim);
        }
    }
}

// Fast incremental-page K8 loader for contiguous 64-block slices (0 div/mod in inner loop,
// reloads page table only once every 8+ iterations when crossing a 528-block page boundary).
// 保持在二级缓存中正常留存，因为 32Q 路径下 16..128 个 Q 分片会共享相同的 K 块。
// row_in_chunk is in [0..15]; chunk_block_base is a multiple of 16, and kQsaBlocksPerPage (528)
// is a multiple of 16, so all 16 blocks of a chunk always reside in the same physical page.
__device__ __forceinline__ uint8_v index_score_load_k8_v8_inc(
    const uint8_t* index_k_cache,
    const int32_t* seq_table,
    int max_pages,
    int num_pages,
    int chunk_block_base,
    int vis_max,
    int& lp,
    int& po_base,
    int& pp,
    int row_in_chunk,
    int tid4) {
    if (po_base >= kQsaBlocksPerPage) {
        po_base -= kQsaBlocksPerPage;
        ++lp;
        pp = (lp >= 0 && lp < max_pages) ? ld_global_ca_s32(&seq_table[lp]) : -1;
    }
    if (chunk_block_base + row_in_chunk >= vis_max) return make_zero_u8v();
    if (pp < 0 || pp >= num_pages) return make_zero_u8v();
    const uint8_t* k_ptr =
        index_k_cache +
        (static_cast<int64_t>(pp) * kQsaBlocksPerPage + po_base + row_in_chunk) * kQsaIndexDim +
        tid4 * 32;
    return ld_global_na_en_v8_b32(k_ptr);
}

// 按 FP8 张量核心矩阵乘加布局对齐的无银行冲突共享内存写入：
// 线程束 warp = 2*c + half 读取分片 c 的行 {half*4+0..3}（线程 0..15）与 {half*4+8..11}（线程 16..31），
// 通过线程束内距离 16 的蝶形交换（shuffle xor 16）互换 4 个 uint32，再执行 2 次无冲突的 128 位共享内存写入
// 到 smem_k[c][k_step][lane] = {k0.x(2s), k1.x(2s), k0.x(2s+1), k1.x(2s+1)}。
// 后续消费线程束每次矩阵乘加只需 1 次无冲突的 128 位共享内存读取，无额外搬运指令，仅占 4 个 K 寄存器。
__device__ __forceinline__ void index_score_store_smem_k8_qmma(
    uint4 (*smem_buf)[4][32], int warp, int lane, const uint8_v& kv) {
    const int c = warp >> 1;
    const int half = warp & 1;
    const bool is_r1 = (lane >= 16);
    const uint32_t s0 = is_r1 ? kv.x0 : kv.x4;
    const uint32_t s1 = is_r1 ? kv.x1 : kv.x5;
    const uint32_t s2 = is_r1 ? kv.x2 : kv.x6;
    const uint32_t s3 = is_r1 ? kv.x3 : kv.x7;
    const uint32_t p0 = __shfl_xor_sync(0xffffffffu, s0, 16);
    const uint32_t p1 = __shfl_xor_sync(0xffffffffu, s1, 16);
    const uint32_t p2 = __shfl_xor_sync(0xffffffffu, s2, 16);
    const uint32_t p3 = __shfl_xor_sync(0xffffffffu, s3, 16);
    const int dst_lane = (half << 4) | (lane & 15);
    const int k_base = is_r1 ? 2 : 0;
    const uint4 v_lo = is_r1
        ? make_uint4(p0, kv.x4, p1, kv.x5)
        : make_uint4(kv.x0, p0, kv.x1, p1);
    const uint4 v_hi = is_r1
        ? make_uint4(p2, kv.x6, p3, kv.x7)
        : make_uint4(kv.x2, p2, kv.x3, p3);
    smem_buf[c][k_base + 0][dst_lane] = v_lo;
    smem_buf[c][k_base + 1][dst_lane] = v_hi;
}

__device__ __forceinline__ void index_score_eval_2pairs_smem_write(
    const uint4 (*smem_buf)[4][32], int c, int lane,
    const uint8_v& qa, const uint8_v& qb,
    bool do_a, bool do_b,
    int wb, int group, int tid4,
    int vis_a, int vis_b,
    float* out_a, float* out_b) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

    const uint4 k0 = smem_buf[c][0][lane];
    mma_m16n8k32_e4m3_f32(k0.x, k0.y, k0.z, k0.w, qa.x0, qa.x1, a0, a1, a2, a3);
    mma_m16n8k32_e4m3_f32(k0.x, k0.y, k0.z, k0.w, qb.x0, qb.x1, b0, b1, b2, b3);
    const uint4 k1 = smem_buf[c][1][lane];
    mma_m16n8k32_e4m3_f32(k1.x, k1.y, k1.z, k1.w, qa.x2, qa.x3, a0, a1, a2, a3);
    mma_m16n8k32_e4m3_f32(k1.x, k1.y, k1.z, k1.w, qb.x2, qb.x3, b0, b1, b2, b3);
    const uint4 k2 = smem_buf[c][2][lane];
    mma_m16n8k32_e4m3_f32(k2.x, k2.y, k2.z, k2.w, qa.x4, qa.x5, a0, a1, a2, a3);
    mma_m16n8k32_e4m3_f32(k2.x, k2.y, k2.z, k2.w, qb.x4, qb.x5, b0, b1, b2, b3);
    const uint4 k3 = smem_buf[c][3][lane];
    mma_m16n8k32_e4m3_f32(k3.x, k3.y, k3.z, k3.w, qa.x6, qa.x7, a0, a1, a2, a3);
    mma_m16n8k32_e4m3_f32(k3.x, k3.y, k3.z, k3.w, qb.x6, qb.x7, b0, b1, b2, b3);

    const int b_id = wb + group + ((tid4 & 1) << 3);
    {
        float s0 = fmaxf(a0, 0.0f) + fmaxf(a1, 0.0f);
        float s1 = fmaxf(a2, 0.0f) + fmaxf(a3, 0.0f);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        const float s_out = (tid4 & 1) ? s1 : s0;
        if (do_a && b_id < vis_a) out_a[b_id] = s_out;
    }
    {
        float s0 = fmaxf(b0, 0.0f) + fmaxf(b1, 0.0f);
        float s1 = fmaxf(b2, 0.0f) + fmaxf(b3, 0.0f);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        const float s_out = (tid4 & 1) ? s1 : s0;
        if (do_b && b_id < vis_b) out_b[b_id] = s_out;
    }
}

__device__ __forceinline__ void index_score_eval_pair_write(
    const uint8_v& k0, const uint8_v& k1, const uint8_v& q_pair,
    int wb, int group, int tid4, int vis_lane, float* out_lane) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    index_score_mma_k128_v8(k0, k1, q_pair, d0, d1, d2, d3);
    float s0 = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f);
    float s1 = fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    const int b_id = wb + group + ((tid4 & 1) << 3);
    const float s_out = (tid4 & 1) ? s1 : s0;
    if (b_id < vis_lane) {
        out_lane[b_id] = s_out;
    }
}

// 交错执行 2 组独立查询对（4 个查询）的矩阵乘加、ReLU 与单次合并写回。
// 交错排布可隐藏矩阵乘加指令的写后读数据依赖延迟，同时把寄存器数控制在 80 以内。
__device__ __forceinline__ void index_score_eval_2pairs_write(
    const uint8_v& k0, const uint8_v& k1,
    const uint8_v& qa, const uint8_v& qb,
    bool do_a, bool do_b,
    int wb, int group, int tid4,
    int vis_a, int vis_b,
    float* out_a, float* out_b) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

    mma_m16n8k32_e4m3_f32(k0.x0, k1.x0, k0.x1, k1.x1, qa.x0, qa.x1, a0, a1, a2, a3);
    mma_m16n8k32_e4m3_f32(k0.x0, k1.x0, k0.x1, k1.x1, qb.x0, qb.x1, b0, b1, b2, b3);
    mma_m16n8k32_e4m3_f32(k0.x2, k1.x2, k0.x3, k1.x3, qa.x2, qa.x3, a0, a1, a2, a3);
    mma_m16n8k32_e4m3_f32(k0.x2, k1.x2, k0.x3, k1.x3, qb.x2, qb.x3, b0, b1, b2, b3);
    mma_m16n8k32_e4m3_f32(k0.x4, k1.x4, k0.x5, k1.x5, qa.x4, qa.x5, a0, a1, a2, a3);
    mma_m16n8k32_e4m3_f32(k0.x4, k1.x4, k0.x5, k1.x5, qb.x4, qb.x5, b0, b1, b2, b3);
    mma_m16n8k32_e4m3_f32(k0.x6, k1.x6, k0.x7, k1.x7, qa.x6, qa.x7, a0, a1, a2, a3);
    mma_m16n8k32_e4m3_f32(k0.x6, k1.x6, k0.x7, k1.x7, qb.x6, qb.x7, b0, b1, b2, b3);

    const int b_id = wb + group + ((tid4 & 1) << 3);
    {
        float s0 = fmaxf(a0, 0.0f) + fmaxf(a1, 0.0f);
        float s1 = fmaxf(a2, 0.0f) + fmaxf(a3, 0.0f);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        const float s_out = (tid4 & 1) ? s1 : s0;
        if (do_a && b_id < vis_a) out_a[b_id] = s_out;
    }
    {
        float s0 = fmaxf(b0, 0.0f) + fmaxf(b1, 0.0f);
        float s1 = fmaxf(b2, 0.0f) + fmaxf(b3, 0.0f);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        const float s_out = (tid4 & 1) ? s1 : s0;
        if (do_b && b_id < vis_b) out_b[b_id] = s_out;
    }
}

template <bool kAllChunks>
__device__ __forceinline__ void index_score_run_pair_fallback(
    const QsaIndexParams& p,
    int q0, int q1,
    int vis0, int seq0, bool do_q0,
    int vis1, int seq1, bool do_q1,
    int cta_start, int grid_step,
    int warp, int group, int tid4) {
    if (!do_q0 && !do_q1) return;
    constexpr int kBlocksPerWarp = 16;
    const bool same_seq_pair = do_q0 && do_q1 && (seq0 == seq1);
    const int num_passes = (do_q0 && do_q1 && !same_seq_pair) ? 2 : 1;

    for (int pass = 0; pass < num_passes; ++pass) {
        const bool use_q0 = (pass == 0) ? do_q0 : false;
        const bool paired = (pass == 0) && same_seq_pair;
        const int qa = use_q0 ? q0 : q1;
        const int seqa = use_q0 ? seq0 : seq1;
        const int visa = use_q0 ? vis0 : vis1;
        const int visb = paired ? vis1 : 0;
        const int vis_max = (paired && visb > visa) ? visb : visa;

        int wb = kAllChunks ? cta_start : (cta_start + warp * kBlocksPerWarp);
        if (wb >= vis_max) continue;

        uint8_v q_reg = make_zero_u8v();
        if (group < kQsaIndexHeads || paired) {
            const int q_sel = (group < kQsaIndexHeads) ? qa : q1;
            const int h_sel = group & 3;
            const uint8_t* qr =
                p.iq + (static_cast<int64_t>(q_sel) * kQsaIndexHeads + h_sel) * kQsaIndexDim +
                tid4 * 32;
            q_reg = ld_global_ca_v8_b32(qr);
        }

        const int32_t* seq_table = p.block_table + static_cast<int64_t>(seqa) * p.max_pages;
        float* out_lane = (tid4 < 2)
            ? (p.logits_workspace + static_cast<int64_t>(qa) * p.logits_stride)
            : (p.logits_workspace + static_cast<int64_t>(q1) * p.logits_stride);
        const int vis_lane = (tid4 < 2) ? visa : visb;

        for (; wb < vis_max; wb += grid_step) {
            if constexpr (kAllChunks) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int cb = wb + c * kBlocksPerWarp;
                    if (cb >= vis_max) break;
                    uint8_v k0, k1;
                    index_score_load_k16_v8(p.index_k_cache, seq_table, p.max_pages, p.num_pages,
                                            cb, vis_max, group, tid4, k0, k1);
                    index_score_eval_pair_write(k0, k1, q_reg, cb, group, tid4, vis_lane, out_lane);
                }
            } else {
                uint8_v k0, k1;
                index_score_load_k16_v8(p.index_k_cache, seq_table, p.max_pages, p.num_pages,
                                        wb, vis_max, group, tid4, k0, k1);
                index_score_eval_pair_write(k0, k1, q_reg, wb, group, tid4, vis_lane, out_lane);
            }
        }
    }
}

// Incremental-page 16-block FP8 K loader with SM120 128B L2 streaming prefetch
// (ZERO div/mod 528 in hot loop; reloads page table only at 528-block page boundaries).
__device__ __forceinline__ void index_score_load_k16_v8_inc(
    const uint8_t* index_k_cache,
    int pp, int po_base, int wb, int vis_max,
    int group, int tid4,
    uint8_v& k0, uint8_v& k1) {
    if (wb >= vis_max || pp < 0) {
        k0 = make_zero_u8v();
        k1 = make_zero_u8v();
        return;
    }
    const int rem = vis_max - wb;
    const uint8_t* k_base =
        index_k_cache +
        (static_cast<int64_t>(pp) * kQsaBlocksPerPage + po_base) * kQsaIndexDim +
        tid4 * 32;
    if (rem >= 16) {
        k0 = ld_global_na_ef_128b_v8_b32(k_base + group * kQsaIndexDim);
        k1 = ld_global_na_ef_128b_v8_b32(k_base + (group + 8) * kQsaIndexDim);
    } else {
        k0 = (group < rem) ? ld_global_na_ef_128b_v8_b32(k_base + group * kQsaIndexDim)
                           : make_zero_u8v();
        k1 = (group + 8 < rem) ? ld_global_na_ef_128b_v8_b32(k_base + (group + 8) * kQsaIndexDim)
                               : make_zero_u8v();
    }
}

__device__ __forceinline__ void index_score_step_page(
    const int32_t* seq_table, int max_pages, int num_pages, int step_blocks,
    int& lp, int& po, int& pp) {
    po += step_blocks;
    if (po >= kQsaBlocksPerPage) {
        po -= kQsaBlocksPerPage;
        ++lp;
        const int raw_pp = (lp >= 0 && lp < max_pages) ? ld_global_ca_s32(&seq_table[lp]) : -1;
        pp = (raw_pp >= 0 && raw_pp < num_pages) ? raw_pp : -1;
    }
}

// 每线程块 1 个查询的解码核函数（连续分片、递增翻页、
// 绕过一级缓存并按 128 字节粒度读取的 256 位加载 + 2 级 K 预取，0 共享内存，0 屏障同步，支持 SM120 提前启动）。
template <int kWarpsPerCta>
__global__ __launch_bounds__(kWarpsPerCta * 32)
void qsa_index_score_1q_kernel(QsaIndexParams p) {
    constexpr int kBlocksPerWarp = 16;
    constexpr int kBlocksPerCta = kWarpsPerCta * kBlocksPerWarp;
    static_assert(kQsaBlocksPerPage % kBlocksPerWarp == 0,
                  "kQsaBlocksPerPage must be a multiple of kBlocksPerWarp");

    const int q0 = static_cast<int>(blockIdx.x);
    if (q0 >= p.num_queries) { pdl_trigger_launch(); return; }

    const int vis0 = ld_global_ca_s32(&p.visible_blocks[q0]);
    if (vis0 <= kQsaTopKBlocks) { pdl_trigger_launch(); return; }
    const int seq0 = ld_global_ca_s32(&p.seq_ids[q0]);
    if (seq0 < 0 || seq0 >= p.num_seqs) { pdl_trigger_launch(); return; }

    const int warp = (kWarpsPerCta > 1) ? (threadIdx.x >> 5) : 0;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    const int total_tiles = (vis0 + kBlocksPerCta - 1) / kBlocksPerCta;
    const int gy = static_cast<int>(gridDim.y);
    const int by = static_cast<int>(blockIdx.y);
    const int tiles_per_cta = total_tiles / gy;
    const int rem_tiles = total_tiles % gy;
    const int t_start = by * tiles_per_cta + ((by < rem_tiles) ? by : rem_tiles);
    const int t_end = t_start + tiles_per_cta + ((by < rem_tiles) ? 1 : 0);
    if (t_start >= t_end) { pdl_trigger_launch(); return; }

    const int wb_start = t_start * kBlocksPerCta + warp * kBlocksPerWarp;
    const int wb_end = min(t_end * kBlocksPerCta, vis0);
    if (wb_start >= wb_end) { pdl_trigger_launch(); return; }

    const int32_t* seq_table = p.block_table + static_cast<int64_t>(seq0) * p.max_pages;
    float* out_a = p.logits_workspace + static_cast<int64_t>(q0) * p.logits_stride;
    const int vis_lane = (tid4 < 2) ? vis0 : 0;

    int cur_lp = wb_start / kQsaBlocksPerPage;
    int cur_po = wb_start % kQsaBlocksPerPage;
    const int raw_pp = (cur_lp >= 0 && cur_lp < p.max_pages) ? ld_global_ca_s32(&seq_table[cur_lp]) : -1;
    int cur_pp = (raw_pp >= 0 && raw_pp < p.num_pages) ? raw_pp : -1;

    pdl_wait_primary();

    uint8_v q_reg = make_zero_u8v();
    if (group < kQsaIndexHeads) {
        const uint8_t* qr =
            p.iq + (static_cast<int64_t>(q0) * kQsaIndexHeads + group) * kQsaIndexDim +
            tid4 * 32;
        q_reg = ld_global_ca_v8_b32(qr);
    }

    uint8_v k0, k1;
    index_score_load_k16_v8_inc(p.index_k_cache, cur_pp, cur_po, wb_start, vis0,
                                group, tid4, k0, k1);
    for (int wb = wb_start; wb < wb_end; wb += kBlocksPerCta) {
        const int next_wb = wb + kBlocksPerCta;
        uint8_v nk0, nk1;
        if (next_wb < wb_end) {
            index_score_step_page(seq_table, p.max_pages, p.num_pages, kBlocksPerCta,
                                  cur_lp, cur_po, cur_pp);
            index_score_load_k16_v8_inc(p.index_k_cache, cur_pp, cur_po, next_wb, vis0,
                                        group, tid4, nk0, nk1);
        } else {
            pdl_trigger_launch();
        }
        index_score_eval_pair_write(k0, k1, q_reg, wb, group, tid4, vis_lane, out_a);
        k0 = nk0;
        k1 = nk1;
    }
}

// 按序列分组的多查询验证索引打分核函数（grid_x = num_seqs，num_queries <= 64）。
// 避免 B=2..8 DFlash2/MTP 验证（[0,1,0,1,...] 与 [0,1,2,3,...]）因跨序列不匹配而退回慢路径：
// 收集属于 seq = blockIdx.x 的所有活跃查询，在每轮最多 4 个（kMax4Q=true，2 级 K 预取，每 SM 6 个线程块）
// 或 8 个（kMax4Q=false，K 复用 8 倍）查询之间共享 FP8 K（在 210K-383K 上下文可将显存读取减少 4-8 倍），
// 使用连续分片与递增翻页（循环内不做除 528 / 取模 528），配合绕过一级缓存、128 字节粒度的 256 位流式加载。
template <bool kMax4Q>
__global__ __launch_bounds__(128, kMax4Q ? 5 : 4)
void qsa_index_score_byseq_kernel(QsaIndexParams p) {
    constexpr int kWarpsPerCta = 4;
    constexpr int kBlocksPerWarp = 16;
    constexpr int kBlocksPerCta = kWarpsPerCta * kBlocksPerWarp;  // 64
    constexpr int kChunkQ = kMax4Q ? 4 : 8;

    __shared__ int s_qids[64];
    __shared__ int s_vis[64];
    __shared__ int s_nq;
    __shared__ int s_vis_max;

    const int seq = static_cast<int>(blockIdx.x);
    if (seq >= p.num_seqs) { pdl_trigger_launch(); return; }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    if (warp == 0) {
        int count = 0;
        int vmax = 0;
        const int n_lim = (p.num_queries < 64) ? p.num_queries : 64;
        for (int q_base = 0; q_base < n_lim; q_base += 32) {
            const int qi = q_base + lane;
            bool match = false;
            int vi = 0;
            if (qi < n_lim) {
                const int si = ld_global_ca_s32(&p.seq_ids[qi]);
                if (si == seq) {
                    vi = ld_global_ca_s32(&p.visible_blocks[qi]);
                    if (vi > kQsaTopKBlocks) match = true;
                }
            }
            const unsigned int mask = __ballot_sync(0xffffffffu, match);
            if (match) {
                const int pos = count + __popc(mask & ((1u << lane) - 1u));
                s_qids[pos] = qi;
                s_vis[pos] = vi;
                if (vi > vmax) vmax = vi;
            }
            count += __popc(mask);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vmax = max(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
        }
        if (lane == 0) {
            s_nq = count;
            s_vis_max = vmax;
        }
    }
    __syncthreads();

    const int nq = s_nq;
    const int seq_vis_max = s_vis_max;
    if (nq <= 0 || seq_vis_max <= kQsaTopKBlocks) { pdl_trigger_launch(); return; }

    const int total_tiles = (seq_vis_max + kBlocksPerCta - 1) / kBlocksPerCta;
    const int gy = static_cast<int>(gridDim.y);
    const int by = static_cast<int>(blockIdx.y);
    const int tiles_per_cta = total_tiles / gy;
    const int rem_tiles = total_tiles % gy;
    const int t_start = by * tiles_per_cta + ((by < rem_tiles) ? by : rem_tiles);
    const int t_end = t_start + tiles_per_cta + ((by < rem_tiles) ? 1 : 0);
    if (t_start >= t_end) { pdl_trigger_launch(); return; }

    const int wb_start = t_start * kBlocksPerCta + warp * kBlocksPerWarp;
    const int wb_tile_end = t_end * kBlocksPerCta;
    const int32_t* seq_table = p.block_table + static_cast<int64_t>(seq) * p.max_pages;

    const int init_lp = wb_start / kQsaBlocksPerPage;
    const int init_po = wb_start % kQsaBlocksPerPage;
    const int raw_pp = (init_lp >= 0 && init_lp < p.max_pages) ? ld_global_ca_s32(&seq_table[init_lp]) : -1;
    const int init_pp = (raw_pp >= 0 && raw_pp < p.num_pages) ? raw_pp : -1;

    pdl_wait_primary();

    auto load_q_pair = [&](int i0, int i1) -> uint8_v {
        const bool a0 = (i0 < nq);
        const bool a1 = (i1 < nq);
        if ((group < kQsaIndexHeads && a0) || (group >= kQsaIndexHeads && a1)) {
            const int q_sel = (group < kQsaIndexHeads) ? s_qids[i0] : s_qids[i1];
            const int h_sel = group & 3;
            const uint8_t* qr =
                p.iq + (static_cast<int64_t>(q_sel) * kQsaIndexHeads + h_sel) * kQsaIndexDim +
                tid4 * 32;
            return ld_global_ca_v8_b32(qr);
        }
        return make_zero_u8v();
    };
    auto pair_vis_lane = [&](int i0, int i1) -> int {
        const int v0 = (i0 < nq) ? s_vis[i0] : 0;
        const int v1 = (i1 < nq) ? s_vis[i1] : 0;
        return (tid4 < 2) ? v0 : v1;
    };
    auto pair_out_lane = [&](int i0, int i1) -> float* {
        const int q_sel = (tid4 < 2) ? ((i0 < nq) ? s_qids[i0] : 0) : ((i1 < nq) ? s_qids[i1] : 0);
        return p.logits_workspace + static_cast<int64_t>(q_sel) * p.logits_stride;
    };

    for (int q_off = 0; q_off < nq; q_off += kChunkQ) {
        const int q_rem = min(kChunkQ, nq - q_off);
        const bool is_last_pass = (q_off + kChunkQ >= nq);

        int chunk_vis_max = 0;
        #pragma unroll
        for (int i = 0; i < kChunkQ; ++i) {
            if (i < q_rem) {
                const int vi = s_vis[q_off + i];
                if (vi > chunk_vis_max) chunk_vis_max = vi;
            }
        }
        const int wb_end = min(wb_tile_end, chunk_vis_max);
        if (wb_start >= wb_end) {
            if (is_last_pass) pdl_trigger_launch();
            continue;
        }

        const uint8_v qp0 = load_q_pair(q_off + 0, q_off + 1);
        const uint8_v qp1 = load_q_pair(q_off + 2, q_off + 3);
        const int vl0 = pair_vis_lane(q_off + 0, q_off + 1);
        const int vl1 = pair_vis_lane(q_off + 2, q_off + 3);
        const bool do_p1 = (q_rem > 2);

        int cur_lp = init_lp;
        int cur_po = init_po;
        int cur_pp = init_pp;

        if constexpr (kMax4Q) {
            float* out0 = pair_out_lane(q_off + 0, q_off + 1);
            float* out1 = pair_out_lane(q_off + 2, q_off + 3);
            uint8_v k0, k1;
            index_score_load_k16_v8_inc(p.index_k_cache, cur_pp, cur_po, wb_start, chunk_vis_max,
                                        group, tid4, k0, k1);
            for (int wb = wb_start; wb < wb_end; wb += kBlocksPerCta) {
                const int next_wb = wb + kBlocksPerCta;
                uint8_v nk0, nk1;
                if (next_wb < wb_end) {
                    index_score_step_page(seq_table, p.max_pages, p.num_pages, kBlocksPerCta,
                                          cur_lp, cur_po, cur_pp);
                    index_score_load_k16_v8_inc(p.index_k_cache, cur_pp, cur_po, next_wb,
                                                chunk_vis_max, group, tid4, nk0, nk1);
                } else if (is_last_pass) {
                    pdl_trigger_launch();
                }
                index_score_eval_2pairs_write(
                    k0, k1, qp0, qp1, true, do_p1,
                    wb, group, tid4, vl0, vl1, out0, out1);
                k0 = nk0;
                k1 = nk1;
            }
        } else {
            const uint8_v qp2 = load_q_pair(q_off + 4, q_off + 5);
            const uint8_v qp3 = load_q_pair(q_off + 6, q_off + 7);
            const int vl2 = pair_vis_lane(q_off + 4, q_off + 5);
            const int vl3 = pair_vis_lane(q_off + 6, q_off + 7);
            const bool do_p2 = (q_rem > 4);
            const bool do_p3 = (q_rem > 6);

            for (int wb = wb_start; wb < wb_end; wb += kBlocksPerCta) {
                uint8_v k0, k1;
                index_score_load_k16_v8_inc(p.index_k_cache, cur_pp, cur_po, wb, chunk_vis_max,
                                            group, tid4, k0, k1);
                const int next_wb = wb + kBlocksPerCta;
                if (next_wb < wb_end) {
                    index_score_step_page(seq_table, p.max_pages, p.num_pages, kBlocksPerCta,
                                          cur_lp, cur_po, cur_pp);
                } else if (is_last_pass) {
                    pdl_trigger_launch();
                }
                index_score_eval_2pairs_write(
                    k0, k1, qp0, qp1, true, do_p1,
                    wb, group, tid4, vl0, vl1,
                    pair_out_lane(q_off + 0, q_off + 1),
                    pair_out_lane(q_off + 2, q_off + 3));
                if (do_p2) {
                    index_score_eval_2pairs_write(
                        k0, k1, qp2, qp3, true, do_p3,
                        wb, group, tid4, vl2, vl3,
                        pair_out_lane(q_off + 4, q_off + 5),
                        pair_out_lane(q_off + 6, q_off + 7));
                }
            }
        }
    }
}

// 每线程块 4 个查询的 MTP 验证核函数（K 复用 4 倍、256 位加载 + 2 级 K 预取，0 共享内存，
// 0 屏障同步，支持 SM120 提前启动）。适配 B=1..8 且 K+1 <= 4 的验证批次，避免跨序列不匹配。
__global__ __launch_bounds__(128)
void qsa_index_score_4q_kernel(QsaIndexParams p) {
    constexpr int kWarpsPerCta = 4;
    constexpr int kBlocksPerWarp = 16;
    constexpr int kBlocksPerCta = kWarpsPerCta * kBlocksPerWarp;  // 64

    const int q_base = static_cast<int>(blockIdx.x) * 4;
    if (q_base >= p.num_queries) { pdl_trigger_launch(); return; }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int cta_start = static_cast<int>(blockIdx.y) * kBlocksPerCta;
    const int grid_step = static_cast<int>(gridDim.y) * kBlocksPerCta;

    int my_vis = 0;
    int my_seq = -1;
    bool my_do = false;
    if (lane < 4) {
        const int qi = q_base + lane;
        if (qi < p.num_queries) {
            my_vis = ld_global_ca_s32(&p.visible_blocks[qi]);
            if (my_vis > kQsaTopKBlocks) {
                my_seq = ld_global_ca_s32(&p.seq_ids[qi]);
                my_do = (my_seq >= 0 && my_seq < p.num_seqs);
            }
        }
    }
    const unsigned int do_mask = __ballot_sync(0xffffffffu, my_do) & 0x0Fu;
    if (do_mask == 0u) { pdl_trigger_launch(); return; }

    const int first_active = __ffs(do_mask) - 1;
    const int common_seq = __shfl_sync(0xffffffffu, my_seq, first_active);
    const unsigned int mismatch_mask =
        __ballot_sync(0xffffffffu, my_do && (my_seq != common_seq)) & 0x0Fu;

    int vis_max = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int vi = __shfl_sync(0xffffffffu, my_vis, i);
        if ((do_mask & (1u << i)) && vi > vis_max) {
            vis_max = vi;
        }
    }

    if (mismatch_mask == 0u) {
        int wb = cta_start + warp * kBlocksPerWarp;
        if (wb >= vis_max) { pdl_trigger_launch(); return; }

        auto pair_vis_lane = [&](int i0, int i1) -> int {
            const bool a0 = (do_mask & (1u << i0)) != 0u;
            const bool a1 = (do_mask & (1u << i1)) != 0u;
            const int v0 = __shfl_sync(0xffffffffu, my_vis, i0);
            const int v1 = __shfl_sync(0xffffffffu, my_vis, i1);
            return (tid4 < 2) ? (a0 ? v0 : 0) : (a1 ? v1 : 0);
        };
        const int vl0 = pair_vis_lane(0, 1);
        const int vl1 = pair_vis_lane(2, 3);
        const bool do_a = (do_mask & 0x03u) != 0u;
        const bool do_b = (do_mask & 0x0Cu) != 0u;

        float* out_base = p.logits_workspace +
                          static_cast<int64_t>(q_base + (tid4 >> 1)) * p.logits_stride;
        const int64_t pair_stride = static_cast<int64_t>(p.logits_stride) * 2;
        const int32_t* seq_table = p.block_table + static_cast<int64_t>(common_seq) * p.max_pages;

        pdl_wait_primary();

        auto load_q_pair = [&](int i0, int i1) -> uint8_v {
            const bool a0 = (do_mask & (1u << i0)) != 0u;
            const bool a1 = (do_mask & (1u << i1)) != 0u;
            if ((group < kQsaIndexHeads && a0) || (group >= kQsaIndexHeads && a1)) {
                const int q_sel = (group < kQsaIndexHeads) ? (q_base + i0) : (q_base + i1);
                const int h_sel = group & 3;
                const uint8_t* qr =
                    p.iq + (static_cast<int64_t>(q_sel) * kQsaIndexHeads + h_sel) * kQsaIndexDim +
                    tid4 * 32;
                return ld_global_ca_v8_b32(qr);
            }
            return make_zero_u8v();
        };
        const uint8_v qp0 = load_q_pair(0, 1);
        const uint8_v qp1 = load_q_pair(2, 3);

        uint8_v k0, k1;
        index_score_load_k16_v8(p.index_k_cache, seq_table, p.max_pages, p.num_pages,
                                wb, vis_max, group, tid4, k0, k1);
        for (; wb < vis_max; wb += grid_step) {
            const int next_wb = wb + grid_step;
            uint8_v nk0, nk1;
            if (next_wb < vis_max) {
                index_score_load_k16_v8(p.index_k_cache, seq_table, p.max_pages, p.num_pages,
                                        next_wb, vis_max, group, tid4, nk0, nk1);
            } else {
                pdl_trigger_launch();
            }
            index_score_eval_2pairs_write(
                k0, k1, qp0, qp1, do_a, do_b,
                wb, group, tid4, vl0, vl1, out_base, out_base + pair_stride);
            k0 = nk0;
            k1 = nk1;
        }
        return;
    }

    pdl_wait_primary();
    #pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
        const int i0 = 2 * pr;
        const int i1 = i0 + 1;
        const int v0 = __shfl_sync(0xffffffffu, my_vis, i0);
        const int s0 = __shfl_sync(0xffffffffu, my_seq, i0);
        const int v1 = __shfl_sync(0xffffffffu, my_vis, i1);
        const int s1 = __shfl_sync(0xffffffffu, my_seq, i1);
        index_score_run_pair_fallback<false>(
            p, q_base + i0, q_base + i1,
            v0, s0, (do_mask & (1u << i0)) != 0u,
            v1, s1, (do_mask & (1u << i1)) != 0u,
            cta_start, grid_step, warp, group, tid4);
    }
    pdl_trigger_launch();
}

// 每线程块 8 个查询的纯寄存器共享核函数（K 复用 4 倍、256 位加载，0 共享内存，0 屏障同步，支持 SM120 提前启动）。
__global__ __launch_bounds__(128)
void qsa_index_score_8q_kernel(QsaIndexParams p) {
    constexpr int kWarpsPerCta = 4;
    constexpr int kBlocksPerWarp = 16;
    constexpr int kBlocksPerCta = kWarpsPerCta * kBlocksPerWarp;  // 64
    constexpr int kPairs = 4;                                     // 8 queries

    const int q_base = static_cast<int>(blockIdx.x) * (2 * kPairs);
    if (q_base >= p.num_queries) { pdl_trigger_launch(); return; }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int cta_start = static_cast<int>(blockIdx.y) * kBlocksPerCta;
    const int grid_step = static_cast<int>(gridDim.y) * kBlocksPerCta;

    // 线程 0..7 读取这 8 个查询的可见块数与序列编号，并通过线程束广播共享（不用共享内存）。
    int my_vis = 0;
    int my_seq = -1;
    bool my_do = false;
    if (lane < 8) {
        const int qi = q_base + lane;
        if (qi < p.num_queries) {
            my_vis = ld_global_ca_s32(&p.visible_blocks[qi]);
            if (my_vis > kQsaTopKBlocks) {
                my_seq = ld_global_ca_s32(&p.seq_ids[qi]);
                my_do = (my_seq >= 0 && my_seq < p.num_seqs);
            }
        }
    }
    const unsigned int do_mask = __ballot_sync(0xffffffffu, my_do) & 0xFFu;
    if (do_mask == 0u) { pdl_trigger_launch(); return; }

    const int first_active = __ffs(do_mask) - 1;
    const int common_seq = __shfl_sync(0xffffffffu, my_seq, first_active);
    const unsigned int mismatch_mask =
        __ballot_sync(0xffffffffu, my_do && (my_seq != common_seq)) & 0xFFu;

    int vis_max = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int vi = __shfl_sync(0xffffffffu, my_vis, i);
        if ((do_mask & (1u << i)) && vi > vis_max) {
            vis_max = vi;
        }
    }

    if (mismatch_mask == 0u) {
        int wb = cta_start + warp * kBlocksPerWarp;
        if (wb >= vis_max) { pdl_trigger_launch(); return; }

        pdl_wait_primary();

        auto load_q_pair = [&](int i0, int i1) -> uint8_v {
            const bool a0 = (do_mask & (1u << i0)) != 0u;
            const bool a1 = (do_mask & (1u << i1)) != 0u;
            if ((group < kQsaIndexHeads && a0) || (group >= kQsaIndexHeads && a1)) {
                const int q_sel = (group < kQsaIndexHeads) ? (q_base + i0) : (q_base + i1);
                const int h_sel = group & 3;
                const uint8_t* qr =
                    p.iq + (static_cast<int64_t>(q_sel) * kQsaIndexHeads + h_sel) * kQsaIndexDim +
                    tid4 * 32;
                return ld_global_ca_v8_b32(qr);
            }
            return make_zero_u8v();
        };
        auto pair_vis_lane = [&](int i0, int i1) -> int {
            const bool a0 = (do_mask & (1u << i0)) != 0u;
            const bool a1 = (do_mask & (1u << i1)) != 0u;
            const int v0 = __shfl_sync(0xffffffffu, my_vis, i0);
            const int v1 = __shfl_sync(0xffffffffu, my_vis, i1);
            return (tid4 < 2) ? (a0 ? v0 : 0) : (a1 ? v1 : 0);
        };

        const uint8_v qp0 = load_q_pair(0, 1);
        const uint8_v qp1 = load_q_pair(2, 3);
        const uint8_v qp2 = load_q_pair(4, 5);
        const uint8_v qp3 = load_q_pair(6, 7);
        const int vl0 = pair_vis_lane(0, 1);
        const int vl1 = pair_vis_lane(2, 3);
        const int vl2 = pair_vis_lane(4, 5);
        const int vl3 = pair_vis_lane(6, 7);

        float* out_base = p.logits_workspace +
                          static_cast<int64_t>(q_base + (tid4 >> 1)) * p.logits_stride;
        const int64_t pair_stride = static_cast<int64_t>(p.logits_stride) * 2;
        const int32_t* seq_table = p.block_table + static_cast<int64_t>(common_seq) * p.max_pages;
        for (; wb < vis_max; wb += grid_step) {
            uint8_v k0, k1;
            index_score_load_k16_v8(p.index_k_cache, seq_table, p.max_pages, p.num_pages,
                                    wb, vis_max, group, tid4, k0, k1);
            if (wb + grid_step >= vis_max) {
                pdl_trigger_launch();
            }
            index_score_eval_2pairs_write(
                k0, k1, qp0, qp1, (do_mask & 0x03u) != 0u, (do_mask & 0x0Cu) != 0u,
                wb, group, tid4, vl0, vl1, out_base, out_base + pair_stride);
            index_score_eval_2pairs_write(
                k0, k1, qp2, qp3, (do_mask & 0x30u) != 0u, (do_mask & 0xC0u) != 0u,
                wb, group, tid4, vl2, vl3, out_base + 2 * pair_stride, out_base + 3 * pair_stride);
        }
        return;
    }

    pdl_wait_primary();
    // Ragged multi-seq fallback (zero barriers, zero local stack arrays).
    #pragma unroll
    for (int pr = 0; pr < kPairs; ++pr) {
        const int i0 = 2 * pr;
        const int i1 = i0 + 1;
        const int v0 = __shfl_sync(0xffffffffu, my_vis, i0);
        const int s0 = __shfl_sync(0xffffffffu, my_seq, i0);
        const int v1 = __shfl_sync(0xffffffffu, my_vis, i1);
        const int s1 = __shfl_sync(0xffffffffu, my_seq, i1);
        index_score_run_pair_fallback<false>(
            p, q_base + i0, q_base + i1,
            v0, s0, (do_mask & (1u << i0)) != 0u,
            v1, s1, (do_mask & (1u << i1)) != 0u,
            cta_start, grid_step, warp, group, tid4);
    }
    pdl_trigger_launch();
}

// 每线程块 32 个查询的共享内存核函数（8 个线程束 × 4 查询 = 32Q，K 复用 16 倍，256 位加载，
// 16 KiB 双缓冲、按 FP8 张量核心矩阵乘加布局对齐且无银行冲突的共享内存：0 额外搬运，4 个活跃 K 寄存器）。
__global__ __launch_bounds__(256)
void qsa_index_score_32q_kernel(QsaIndexParams p) {
    constexpr int kWarpsPerCta = 8;
    constexpr int kBlocksPerWarpLoad = 8;
    constexpr int kBlocksPerMma = 16;
    constexpr int kBlocksPerCta = kWarpsPerCta * kBlocksPerWarpLoad;  // 64
    constexpr int kMmaChunks = kBlocksPerCta / kBlocksPerMma;         // 4
    static_assert(kQsaBlocksPerPage % kBlocksPerMma == 0,
                  "kQsaBlocksPerPage must be a multiple of 16");

    __shared__ __align__(32) uint4 smem_k[2][kMmaChunks][4][32];  // 16 KiB（按 FP8 矩阵乘加布局对齐）
    __shared__ int s_vis[32];
    __shared__ int s_seq[32];
    __shared__ uint32_t s_do_mask;
    __shared__ int s_same_seq;
    __shared__ int s_common_seq;
    __shared__ int s_vis_max;

    const int q_base = static_cast<int>(blockIdx.x) * 32;
    if (q_base >= p.num_queries) { pdl_trigger_launch(); return; }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int cta_start = static_cast<int>(blockIdx.y) * kBlocksPerCta;
    const int grid_step = static_cast<int>(gridDim.y) * kBlocksPerCta;

    if (warp == 0) {
        const int qi = q_base + lane;
        int v = 0;
        int s = -1;
        bool active = false;
        if (qi < p.num_queries) {
            v = ld_global_ca_s32(&p.visible_blocks[qi]);
            if (v > kQsaTopKBlocks) {
                s = ld_global_ca_s32(&p.seq_ids[qi]);
                active = (s >= 0 && s < p.num_seqs);
            }
        }
        s_vis[lane] = active ? v : 0;
        s_seq[lane] = active ? s : -1;

        const unsigned int dmask = __ballot_sync(0xffffffffu, active);
        int vmax = active ? v : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vmax = max(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
        }
        int cseq = -1;
        int same = 0;
        if (dmask != 0u) {
            const int fa = __ffs(dmask) - 1;
            cseq = __shfl_sync(0xffffffffu, s, fa);
            const unsigned int mm = __ballot_sync(0xffffffffu, active && (s != cseq));
            same = (mm == 0u) ? 1 : 0;
        }
        if (lane == 0) {
            s_do_mask = dmask;
            s_same_seq = same;
            s_common_seq = cseq;
            s_vis_max = vmax;
        }
    }
    __syncthreads();

    const uint32_t all_do_mask = s_do_mask;
    if (all_do_mask == 0u) { pdl_trigger_launch(); return; }

    const int w_q_off = warp * 4;
    const uint32_t w_do_mask = (all_do_mask >> w_q_off) & 0x0Fu;

    if (s_same_seq) {
        const int vis_max = s_vis_max;
        const int total_tiles = (vis_max + kBlocksPerCta - 1) / kBlocksPerCta;
        const int gy = static_cast<int>(gridDim.y);
        const int by = static_cast<int>(blockIdx.y);
        const int tiles_per_cta = total_tiles / gy;
        const int rem_tiles = total_tiles % gy;
        const int t_start = by * tiles_per_cta + ((by < rem_tiles) ? by : rem_tiles);
        const int t_end = t_start + tiles_per_cta + ((by < rem_tiles) ? 1 : 0);
        if (t_start >= t_end) { pdl_trigger_launch(); return; }

        pdl_wait_primary();

        // Each warp owns 4 queries (2 pairs) in 16 registers total.
        const int v0 = s_vis[w_q_off + 0];
        const int v1 = s_vis[w_q_off + 1];
        const int v2 = s_vis[w_q_off + 2];
        const int v3 = s_vis[w_q_off + 3];
        const int warp_vis_max = max(max(v0, v1), max(v2, v3));

        auto load_q_pair = [&](int q_lo, int q_hi, bool a_lo, bool a_hi) -> uint8_v {
            if ((group < kQsaIndexHeads && a_lo) || (group >= kQsaIndexHeads && a_hi)) {
                const int q_sel = (group < kQsaIndexHeads) ? q_lo : q_hi;
                const int h_sel = group & 3;
                const uint8_t* qr =
                    p.iq + (static_cast<int64_t>(q_sel) * kQsaIndexHeads + h_sel) * kQsaIndexDim +
                    tid4 * 32;
                return ld_global_ef_v8_b32(qr);
            }
            return make_zero_u8v();
        };

        const uint8_v qa = load_q_pair(q_base + w_q_off + 0, q_base + w_q_off + 1, v0 > 0, v1 > 0);
        const uint8_v qb = load_q_pair(q_base + w_q_off + 2, q_base + w_q_off + 3, v2 > 0, v3 > 0);
        const int vis_a = (tid4 < 2) ? v0 : v1;
        const int vis_b = (tid4 < 2) ? v2 : v3;
        const bool do_a = (w_do_mask & 0x03u) != 0u;
        const bool do_b = (w_do_mask & 0x0Cu) != 0u;

        float* out_a = p.logits_workspace +
                       static_cast<int64_t>(q_base + w_q_off + (tid4 >> 1)) * p.logits_stride;
        float* out_b = out_a + static_cast<int64_t>(p.logits_stride) * 2;
        const int32_t* seq_table = p.block_table + static_cast<int64_t>(s_common_seq) * p.max_pages;

        // Contiguous slice [wb_start, wb_end) improves DRAM row hits and eliminates inner-loop div/mod 528.
        // Warp = 2*c + half loads chunk c rows {half*4+0..3} (lanes 0..15) and {half*4+8..11} (lanes 16..31).
        const int wb_start = t_start * kBlocksPerCta;
        const int wb_end = t_end * kBlocksPerCta;
        const int w_chunk_off = (warp >> 1) * kBlocksPerMma;
        const int row_in_chunk = ((warp & 1) << 2) + (group & 3) + ((group & 4) << 1);
        const int w_init_chunk = wb_start + w_chunk_off;
        int cur_lp = w_init_chunk / kQsaBlocksPerPage;
        int cur_po = w_init_chunk % kQsaBlocksPerPage;
        int cur_pp = (cur_lp >= 0 && cur_lp < p.max_pages) ? ld_global_ca_s32(&seq_table[cur_lp]) : -1;

        // 预加载：8 个线程束各读 8 个块（每线程 1 次 256 位读取）写入 smem_k[0]。
        {
            const uint8_v k_init = index_score_load_k8_v8_inc(
                p.index_k_cache, seq_table, p.max_pages, p.num_pages,
                w_init_chunk, vis_max, cur_lp, cur_po, cur_pp, row_in_chunk, tid4);
            index_score_store_smem_k8_qmma(smem_k[0], warp, lane, k_init);
        }
        __syncthreads();

        int buf = 0;
        for (int wb = wb_start; wb < wb_end; wb += kBlocksPerCta) {
            const int next_wb = wb + kBlocksPerCta;
            uint8_v nk;
            if (next_wb < wb_end) {
                cur_po += kBlocksPerCta;
                nk = index_score_load_k8_v8_inc(
                    p.index_k_cache, seq_table, p.max_pages, p.num_pages,
                    next_wb + w_chunk_off, vis_max, cur_lp, cur_po, cur_pp, row_in_chunk, tid4);
            } else {
                pdl_trigger_launch();
            }

            if (w_do_mask != 0u) {
                #pragma unroll
                for (int c = 0; c < kMmaChunks; ++c) {
                    const int cb = wb + c * kBlocksPerMma;
                    if (cb >= warp_vis_max) break;
                    index_score_eval_2pairs_smem_write(
                        smem_k[buf], c, lane, qa, qb, do_a, do_b,
                        cb, group, tid4, vis_a, vis_b, out_a, out_b);
                }
            }

            if (next_wb < wb_end) {
                index_score_store_smem_k8_qmma(smem_k[buf ^ 1], warp, lane, nk);
                __syncthreads();
                buf ^= 1;
            }
        }
        return;
    }

    pdl_wait_primary();
    // Ragged multi-seq fallback: each warp independently runs its 2 pairs across all 4 chunks.
    if (w_do_mask == 0u) { pdl_trigger_launch(); return; }
    #pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
        const int i0 = w_q_off + 2 * pr;
        const int i1 = i0 + 1;
        const int v0 = s_vis[i0];
        const int v1 = s_vis[i1];
        index_score_run_pair_fallback<true>(
            p, q_base + i0, q_base + i1,
            v0, s_seq[i0], v0 > 0,
            v1, s_seq[i1], v1 > 0,
            cta_start, grid_step, 0, group, tid4);
    }
    pdl_trigger_launch();
}

// ============================================================================
// 2b. Deterministic tie-free legal Top-512 selector (CUDA-Graph safe)
//     - 3 趟高位基数选择（11 + 11 + 10 = 32 位，2048 个桶 = 8 KB 共享内存）
//     - 32 字节对齐时使用原生 256 位宽读取（每次 8 个 float），否则自动
//       回退到 128 位或标量读取以兼容任意步长、对齐方式及非 8 倍数尾部
//     - Pass-0 zero-score register aggregation eliminates ReLU 0.0f atomic contention
//     - 2-barrier parallel histogram scan (eliminates inter-warp scan barrier)
//     - 两个专用核函数：
//         * reg_kernel（256 线程，8.4 KiB 共享内存 -> 每 SM 可驻留 5-6 个线程块）：vis <= 4096（16K 上下文），
//           通过 out_pos = gt_pos + min(eq_pos, tie_needed) 单趟按升序直接输出，
//           无需双调排序，也无需回读全局内存。
//         * large_kernel（512 线程，18.5 KiB 共享内存 -> 每 SM 至少 2 个线程块）：vis > 4096（最长 1M），
//           用共享内存压缩候选集到 out_smem[512]，配合基于线程束洗牌的双调排序
//           （同步屏障由 47 次降到 14 次，无需回读全局内存）及升序流式回退路径。
// ============================================================================
template <int kThreads, int kCopies = 1>
__device__ __forceinline__ void topk_clear_hist(uint32_t* hist, int tid) {
    uint4* h4 = reinterpret_cast<uint4*>(hist);
    constexpr int kU4Total = (2048 * kCopies) / 4;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int i = tid; i < kU4Total; i += kThreads) {
        h4[i] = z;
    }
}

__device__ __forceinline__ void topk_load_vec4(
    const float* scores, int vis, int base_idx, bool aligned16,
    uint32_t& k0, uint32_t& k1, uint32_t& k2, uint32_t& k3) {
    if (aligned16 && base_idx + 3 < vis) {
        const uint4 raw = ld_global_ef_u4(&scores[base_idx]);
        k0 = float_to_ordered_u32_dev(__uint_as_float(raw.x));
        k1 = float_to_ordered_u32_dev(__uint_as_float(raw.y));
        k2 = float_to_ordered_u32_dev(__uint_as_float(raw.z));
        k3 = float_to_ordered_u32_dev(__uint_as_float(raw.w));
    } else {
        k0 = (base_idx + 0 < vis) ? float_to_ordered_u32_dev(ld_global_ef_f32(&scores[base_idx + 0])) : 0u;
        k1 = (base_idx + 1 < vis) ? float_to_ordered_u32_dev(ld_global_ef_f32(&scores[base_idx + 1])) : 0u;
        k2 = (base_idx + 2 < vis) ? float_to_ordered_u32_dev(ld_global_ef_f32(&scores[base_idx + 2])) : 0u;
        k3 = (base_idx + 3 < vis) ? float_to_ordered_u32_dev(ld_global_ef_f32(&scores[base_idx + 3])) : 0u;
    }
}

template <bool kCacheL2 = false>
__device__ __forceinline__ void topk_load_vec8(
    const float* scores, int vis, int base_idx, bool aligned32, bool aligned16,
    uint32_t k[8]) {
    if (aligned32 && base_idx + 7 < vis) {
        const uint8_v raw = kCacheL2
            ? ld_global_ca_v8_b32(&scores[base_idx])
            : ld_global_ef_v8_b32(&scores[base_idx]);
        k[0] = float_to_ordered_u32_dev(__uint_as_float(raw.x0));
        k[1] = float_to_ordered_u32_dev(__uint_as_float(raw.x1));
        k[2] = float_to_ordered_u32_dev(__uint_as_float(raw.x2));
        k[3] = float_to_ordered_u32_dev(__uint_as_float(raw.x3));
        k[4] = float_to_ordered_u32_dev(__uint_as_float(raw.x4));
        k[5] = float_to_ordered_u32_dev(__uint_as_float(raw.x5));
        k[6] = float_to_ordered_u32_dev(__uint_as_float(raw.x6));
        k[7] = float_to_ordered_u32_dev(__uint_as_float(raw.x7));
    } else {
        topk_load_vec4(scores, vis, base_idx + 0, aligned16, k[0], k[1], k[2], k[3]);
        topk_load_vec4(scores, vis, base_idx + 4, aligned16, k[4], k[5], k[6], k[7]);
    }
}

__device__ __forceinline__ float ordered_u32_to_float_dev(uint32_t u) {
    // Bit-exact inverse of float_to_ordered_u32_dev for all non-NaN ordered keys (u != 0u).
    const uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u ^ mask);
}

__device__ __forceinline__ void topk_load_raw_vec4(
    const float* scores, int vis, int base_idx, bool aligned16,
    float& f0, float& f1, float& f2, float& f3) {
    if (aligned16 && base_idx + 3 < vis) {
        const uint4 raw = ld_global_ef_u4(&scores[base_idx]);
        f0 = __uint_as_float(raw.x);
        f1 = __uint_as_float(raw.y);
        f2 = __uint_as_float(raw.z);
        f3 = __uint_as_float(raw.w);
    } else {
        f0 = (base_idx + 0 < vis) ? ld_global_ef_f32(&scores[base_idx + 0]) : -INFINITY;
        f1 = (base_idx + 1 < vis) ? ld_global_ef_f32(&scores[base_idx + 1]) : -INFINITY;
        f2 = (base_idx + 2 < vis) ? ld_global_ef_f32(&scores[base_idx + 2]) : -INFINITY;
        f3 = (base_idx + 3 < vis) ? ld_global_ef_f32(&scores[base_idx + 3]) : -INFINITY;
    }
}

__device__ __forceinline__ void topk_load_raw_vec8(
    const float* scores, int vis, int base_idx, bool aligned32, bool aligned16,
    float f[8]) {
    if (aligned32 && base_idx + 7 < vis) {
        const uint8_v raw = ld_global_ef_v8_b32(&scores[base_idx]);
        f[0] = __uint_as_float(raw.x0);
        f[1] = __uint_as_float(raw.x1);
        f[2] = __uint_as_float(raw.x2);
        f[3] = __uint_as_float(raw.x3);
        f[4] = __uint_as_float(raw.x4);
        f[5] = __uint_as_float(raw.x5);
        f[6] = __uint_as_float(raw.x6);
        f[7] = __uint_as_float(raw.x7);
    } else {
        topk_load_raw_vec4(scores, vis, base_idx + 0, aligned16, f[0], f[1], f[2], f[3]);
        topk_load_raw_vec4(scores, vis, base_idx + 4, aligned16, f[4], f[5], f[6], f[7]);
    }
}

// Fast 3-instruction warp-uniform histogram collapse (0 __match_any_sync software emulation!).
// 将命中同一领头桶的所有线程合并为单次共享内存 atomicAdd（争用降低最多 32 倍）。
// on ties/plateaus/narrow distributions), with negligible cost on diverse bins.
__device__ __forceinline__ void topk_hist_accum_fast(
    uint32_t* hist, uint32_t bin, bool valid, int lane) {
    const unsigned int active = __ballot_sync(0xffffffffu, valid);
    if (active == 0u) return;
    const int leader = __ffs(active) - 1;
    const uint32_t leader_bin = __shfl_sync(0xffffffffu, bin, leader);
    const unsigned int same = __ballot_sync(0xffffffffu, valid && (bin == leader_bin));
    if (lane == leader) {
        atomicAdd(&hist[leader_bin], static_cast<uint32_t>(__popc(same)));
    }
    if (valid && (bin != leader_bin)) {
        atomicAdd(&hist[bin], 1u);
    }
}

__device__ __forceinline__ uint32_t topk_pass_shift(int pass) {
    return (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
}

__device__ __forceinline__ uint32_t topk_pass_bin_mask(int pass) {
    return (pass < 2) ? 0x7FFu : 0x3FFu;
}

__device__ __forceinline__ int topk_pass_num_bins(int pass) {
    return (pass < 2) ? 2048 : 1024;
}

__device__ __forceinline__ void topk_hist_accum_pass0(
    uint32_t* hist, uint32_t key, bool valid, uint32_t& zero_cnt) {
    if (!valid) return;
    if (key == 0x80000000u) {
        ++zero_cnt;
    } else {
        atomicAdd(&hist[key >> 21], 1u);
    }
}

__device__ __forceinline__ void topk_flush_zeros_pass0(
    uint32_t* hist, int lane, uint32_t zero_cnt) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_xor_sync(0xffffffffu, zero_cnt, off);
    }
    if (lane == 0 && zero_cnt > 0u) {
        atomicAdd(&hist[1024], zero_cnt);
    }
}

__device__ __forceinline__ void topk_hist_accum_1(
    uint32_t* hist, uint32_t key, bool valid, uint32_t pval, uint32_t pmask,
    uint32_t shift, uint32_t bmask) {
    if (valid && ((key & pmask) == pval)) {
        atomicAdd(&hist[(key >> shift) & bmask], 1u);
    }
}

// 2-barrier parallel descending histogram scan across all kWarps warps.
// Supports kCopies in {1, 2, 4} replicated histograms (summed on the fly in Pass 0).
template <int kWarps, int kCopies = 1>
__device__ __forceinline__ void topk_scan_hist(
    const uint32_t* hist,
    int warp,
    int lane,
    int pass,
    uint32_t shift,
    uint32_t bmask,
    int s_warp_sum[kWarps],
    uint32_t& s_prefix_val,
    uint32_t& s_prefix_mask,
    int& s_remaining,
    int& s_total_above,
    int& s_hit_cnt,
    int& s_done) {
    const int num_bins = topk_pass_num_bins(pass);
    const int bins_per_warp = num_bins / kWarps;
    const int bins_per_thr = bins_per_warp >> 5;
    const int warp_hi = (num_bins - 1) - warp * bins_per_warp;
    const int thr_hi = warp_hi - lane * bins_per_thr;

    auto read_bin = [&](int b) -> uint32_t {
        uint32_t c = hist[b];
        if constexpr (kCopies >= 2) c += hist[2048 + b];
        if constexpr (kCopies >= 4) c += hist[4096 + b] + hist[6144 + b];
        return c;
    };

    int local_sum = 0;
    if constexpr (kWarps == 8) {
        if (bins_per_thr == 8) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) local_sum += static_cast<int>(read_bin(thr_hi - j));
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) local_sum += static_cast<int>(read_bin(thr_hi - j));
        }
    } else if constexpr (kWarps == 16) {
        if (bins_per_thr == 4) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) local_sum += static_cast<int>(read_bin(thr_hi - j));
        } else {
            #pragma unroll
            for (int j = 0; j < 2; ++j) local_sum += static_cast<int>(read_bin(thr_hi - j));
        }
    } else {
        if (bins_per_thr == 2) {
            local_sum = static_cast<int>(read_bin(thr_hi) + read_bin(thr_hi - 1));
        } else {
            local_sum = static_cast<int>(read_bin(thr_hi));
        }
    }

    int incl = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off) incl += up;
    }
    if (lane == 31) {
        s_warp_sum[warp] = incl;
    }
    // Read s_remaining right BEFORE __syncthreads() (not across the hist loop -> STACK:0!)
    // so hit_w's update to s_remaining after __syncthreads() cannot race with slow warps!
    const int rem = s_remaining;
    __syncthreads();

    // Every warp independently locates (hit_w, prev_w) in registers (0 extra barriers!).
    int w_incl = (lane < kWarps) ? s_warp_sum[lane] : 0;
    #pragma unroll
    for (int off = 1; off < kWarps; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, w_incl, off);
        if (lane >= off) w_incl += up;
    }
    const unsigned int w_hit_mask = __ballot_sync(0xffffffffu, (lane < kWarps) && (w_incl >= rem));
    const int hit_w = __ffs(w_hit_mask) - 1;
    const int prev_w = (hit_w > 0) ? __shfl_sync(0xffffffffu, w_incl, hit_w - 1) : 0;

    if (warp == hit_w) {
        const int need = rem - prev_w;
        const unsigned int hit_mask = __ballot_sync(0xffffffffu, incl >= need);
        const int hit_lane = __ffs(hit_mask) - 1;
        if (lane == hit_lane) {
            int run = prev_w + (incl - local_sum);
            int hit_bin = thr_hi;
            int hit_cnt = 0;
            for (int j = 0; j < bins_per_thr; ++j) {
                const int b = thr_hi - j;
                const int c = static_cast<int>(read_bin(b));
                if (run + c >= rem) {
                    hit_bin = b;
                    hit_cnt = c;
                    break;
                }
                run += c;
            }
            const int above = run;
            const int new_rem = rem - above;
            s_prefix_val = s_prefix_val | (static_cast<uint32_t>(hit_bin) << shift);
            s_prefix_mask = s_prefix_mask | (bmask << shift);
            s_remaining = new_rem;
            s_total_above += above;
            s_hit_cnt = hit_cnt;
            s_done = (pass == 2) || (hit_cnt == new_rem);
        }
    }
    __syncthreads();
}

template <int kWarps>
__device__ __forceinline__ void topk_warp_block_prefix(
    int my_gt, int my_eq, int warp, int lane,
    int s_gt_warp[kWarps], int s_eq_warp[kWarps],
    int& gt_off, int& eq_off, int& gt_chunk, int& eq_chunk) {
    int gt_incl = my_gt;
    int eq_incl = my_eq;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int g_up = __shfl_up_sync(0xffffffffu, gt_incl, off);
        const int e_up = __shfl_up_sync(0xffffffffu, eq_incl, off);
        if (lane >= off) {
            gt_incl += g_up;
            eq_incl += e_up;
        }
    }
    if (lane == 31) {
        s_gt_warp[warp] = gt_incl;
        s_eq_warp[warp] = eq_incl;
    }
    __syncthreads();

    int gw = (lane < kWarps) ? s_gt_warp[lane] : 0;
    int ew = (lane < kWarps) ? s_eq_warp[lane] : 0;
    #pragma unroll
    for (int off = 1; off < kWarps; off <<= 1) {
        const int g_up = __shfl_up_sync(0xffffffffu, gw, off);
        const int e_up = __shfl_up_sync(0xffffffffu, ew, off);
        if (lane >= off) {
            gw += g_up;
            ew += e_up;
        }
    }
    const int gt_prev = (warp > 0) ? __shfl_sync(0xffffffffu, gw, warp - 1) : 0;
    const int eq_prev = (warp > 0) ? __shfl_sync(0xffffffffu, ew, warp - 1) : 0;
    gt_chunk = __shfl_sync(0xffffffffu, gw, kWarps - 1);
    eq_chunk = __shfl_sync(0xffffffffu, ew, kWarps - 1);
    gt_off = gt_prev + (gt_incl - my_gt);
    eq_off = eq_prev + (eq_incl - my_eq);
}

// Single-pass canonical strictly-ascending emit of 8 elements per thread.
// Uses the exact rank identity: out_pos(i) = gt_before(i) + min(eq_before(i), tie_needed).
// Guarantees bit-exact canonical ascending Top-512 output with ZERO sorting!
template <int kWarps>
__device__ __forceinline__ void topk_emit_vec8_canonical(
    int base_idx,
    int vis,
    int warp,
    int lane,
    const uint32_t k[8],
    uint32_t cutoff,
    uint32_t cutoff_mask,
    int tie_needed,
    int& cur_gt,
    int& cur_eq,
    int s_gt_warp[kWarps],
    int s_eq_warp[kWarps],
    int32_t* out) {
    uint32_t gt_bits = 0u;
    uint32_t eq_bits = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (base_idx + i < vis) {
            const uint32_t mk = k[i] & cutoff_mask;
            if (mk > cutoff) gt_bits |= (1u << i);
            else if (mk == cutoff) eq_bits |= (1u << i);
        }
    }

    int gt_off, eq_off, gt_chunk, eq_chunk;
    topk_warp_block_prefix<kWarps>(
        __popc(gt_bits), __popc(eq_bits),
        warp, lane, s_gt_warp, s_eq_warp,
        gt_off, eq_off, gt_chunk, eq_chunk);

    int gt_pos = cur_gt + gt_off;
    int eq_pos = cur_eq + eq_off;
    if ((gt_bits | eq_bits) != 0u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (gt_bits & (1u << i)) {
                const int eq_sel = (eq_pos < tie_needed) ? eq_pos : tie_needed;
                out[gt_pos + eq_sel] = base_idx + i;
                ++gt_pos;
            } else if (eq_bits & (1u << i)) {
                if (eq_pos < tie_needed) {
                    out[gt_pos + eq_pos] = base_idx + i;
                }
                ++eq_pos;
            }
        }
    }
    cur_gt += gt_chunk;
    cur_eq += eq_chunk;
}

// 借助线程束洗牌加速的共享内存 512 元双调排序，直接合并写入 out[]。
// Stages k=2..32 and all j<=16 sub-stages run 100% in registers via __shfl_xor_sync:
// 14 __syncthreads() total (down from 45) and ZERO global readback!
// Supports kThreads == 512 or 1024 (for 1024 threads, warps 0..15 sort while warps 16..31 sync cleanly).
template <int kThreads = 512>
__device__ __forceinline__ void topk_bitonic_sort_asc_512_to_out(
    int32_t* data, int32_t* out, int tid) {
    const bool active = (kThreads == 512) || (tid < 512);
    if (active) {
        int32_t v = data[tid];
        // k = 2, 4, 8, 16, 32 entirely within warps (0 barriers).
        #pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            const bool desc = (tid & k) != 0;
            #pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int32_t p = __shfl_xor_sync(0xffffffffu, v, j);
                const bool want_max = (((tid & j) != 0) != desc);
                v = want_max ? max(v, p) : min(v, p);
            }
        }
        data[tid] = v;
    }
    __syncthreads();

    // k = 64, 128, 256, 512：外层 j >= 32 走共享内存，内层 j = 16..1 走线程束洗牌。
    #pragma unroll
    for (int k = 64; k <= 512; k <<= 1) {
        const bool desc = (k < 512) && ((tid & k) != 0);
        for (int j = k >> 1; j >= 32; j >>= 1) {
            if (active && (tid & j) == 0) {
                const int hi = tid | j;
                const int32_t a = data[tid];
                const int32_t b = data[hi];
                if ((a > b) != desc) {
                    data[tid] = b;
                    data[hi] = a;
                }
            }
            __syncthreads();
        }
        if (active) {
            int32_t v = data[tid];
            #pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                const int32_t p = __shfl_xor_sync(0xffffffffu, v, j);
                const bool want_max = (((tid & j) != 0) != desc);
                v = want_max ? max(v, p) : min(v, p);
            }
            if (k < 512) {
                data[tid] = v;
            } else {
                out[tid] = v;
            }
        }
        if (k < 512) {
            __syncthreads();
        }
    }
}

// 借助线程束洗牌加速的共享内存双调排序，适用于 2 的幂次长度 n ∈ {512, 1024, 2048}。
// Supports kThreads == 512 or 1024 (all 1024 threads sort n >= 1024 in parallel).
template <int kThreads = 512>
__device__ __forceinline__ void topk_bitonic_sort_asc_pow2(int32_t* data, int n, int tid) {
    // Stages k = 2..32 entirely within warps (0 inner barriers).
    for (int base = 0; base < n; base += kThreads) {
        const int idx = base + tid;
        if (idx < n) {
            int32_t v = data[idx];
            #pragma unroll
            for (int k = 2; k <= 32; k <<= 1) {
                const bool desc = (idx & k) != 0;
                #pragma unroll
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int32_t p = __shfl_xor_sync(0xffffffffu, v, j);
                    const bool want_max = (((idx & j) != 0) != desc);
                    v = want_max ? max(v, p) : min(v, p);
                }
            }
            data[idx] = v;
        }
    }
    __syncthreads();

    // k = 64..n：外层 j >= 32 走共享内存，内层 j = 16..1 走线程束洗牌。
    for (int k = 64; k <= n; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            for (int pair = tid; pair < (n >> 1); pair += kThreads) {
                const int lo = ((pair & ~(j - 1)) << 1) | (pair & (j - 1));
                const int hi = lo | j;
                const bool asc = (k == n) || ((lo & k) == 0);
                const int32_t a = data[lo];
                const int32_t b = data[hi];
                if ((a > b) == asc) {
                    data[lo] = b;
                    data[hi] = a;
                }
            }
            __syncthreads();
        }
        for (int base = 0; base < n; base += kThreads) {
            const int idx = base + tid;
            if (idx < n) {
                const bool desc = (k < n) && ((idx & k) != 0);
                int32_t v = data[idx];
                #pragma unroll
                for (int j = 16; j > 0; j >>= 1) {
                    const int32_t p = __shfl_xor_sync(0xffffffffu, v, j);
                    const bool want_max = (((idx & j) != 0) != desc);
                    v = want_max ? max(v, p) : min(v, p);
                }
                data[idx] = v;
            }
        }
        __syncthreads();
    }
}

// Single-pass register-resident Top-512 kernel for all contexts up to 128K (vis <= 32768):
//   - <256, 1, 1>: vis <=  2048 (  8K 上下文),  9.4 KiB 共享内存 (每 SM 6 个线程块), 1 次 256 位读取
//   - <512, 1, 2>: vis <=  4096 ( 16K 上下文), 17.7 KiB 共享内存 (每 SM 3 个线程块), 1 次 256 位读取
//   - <512, 2, 2>: vis <=  8192 ( 32K 上下文), 17.7 KiB 共享内存 (每 SM 3 个线程块), 2 次 256 位读取
//   - <1024,4, 4>: vis <= 32768 (128K 上下文), 34.4 KiB 共享内存, 4 路首趟直方图, 2-4 次 256 位读取
// All variants read scores ONCE from global memory, run Passes 1-2 100% in registers,
// and emit 100% canonical ascending Top-512 with ZERO bitonic sort and ZERO global readback!
template <int kThreads, int kMaxChunks, int kPass0Copies>
__global__ __launch_bounds__(kThreads)
void qsa_topk512_reg_kernel(QsaIndexParams p) {
    constexpr int kWarps = kThreads / 32;
    constexpr int kChunk8 = kThreads * 8;

    __shared__ __align__(16) uint32_t hist[kPass0Copies * 2048];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_remaining;
    __shared__ int s_total_above;
    __shared__ int s_hit_cnt;
    __shared__ int s_done;
    __shared__ int s_gt_warp[2][kWarps];
    __shared__ int s_eq_warp[2][kWarps];
    __shared__ int s_scan_warp[kWarps];

    const int q_idx = blockIdx.x;
    const int tid = threadIdx.x;
    if (q_idx >= p.num_queries) { pdl_trigger_launch(); return; }

    const int vis = ld_global_ca_s32(&p.visible_blocks[q_idx]);
    int32_t* out = p.selected_blocks + static_cast<int64_t>(q_idx) * kQsaTopKBlocks;

    if (vis <= kQsaTopKBlocks) {
        pdl_wait_primary();
        pdl_trigger_launch();
        if constexpr (kThreads == 256) {
            out[tid] = (tid < vis) ? tid : -1;
            out[tid + 256] = (tid + 256 < vis) ? (tid + 256) : -1;
        } else if constexpr (kThreads == 512) {
            out[tid] = (tid < vis) ? tid : -1;
        } else {
            if (tid < kQsaTopKBlocks) out[tid] = (tid < vis) ? tid : -1;
        }
        return;
    }

    const float* scores = p.logits_workspace + static_cast<int64_t>(q_idx) * p.logits_stride;
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(scores);
    const bool aligned32 = (s_addr & 31u) == 0u;
    const bool aligned16 = (s_addr & 15u) == 0u;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t* my_hist0 = hist + ((warp & (kPass0Copies - 1)) * 2048);

    if (tid == 0) {
        s_prefix_val = 0u;
        s_prefix_mask = 0u;
        s_remaining = kQsaTopKBlocks;
        s_total_above = 0;
        s_hit_cnt = vis;
        s_done = 0;
    }
    topk_clear_hist<kThreads, kPass0Copies>(hist, tid);
    pdl_wait_primary();

    if (vis <= kMaxChunks * kChunk8) {
        uint32_t c0[8], c1[8];
        uint32_t c2[8], c3[8];
        const int b0 = tid * 8;
        const int b1 = kChunk8 + tid * 8;
        const int b2 = 2 * kChunk8 + tid * 8;
        const int b3 = 3 * kChunk8 + tid * 8;

        topk_load_vec8(scores, vis, b0, aligned32, aligned16, c0);
        if constexpr (kMaxChunks >= 2) {
            if (vis > kChunk8) topk_load_vec8(scores, vis, b1, aligned32, aligned16, c1);
        }
        if constexpr (kMaxChunks >= 4) {
            if (vis > 2 * kChunk8) topk_load_vec8(scores, vis, b2, aligned32, aligned16, c2);
            if (vis > 3 * kChunk8) topk_load_vec8(scores, vis, b3, aligned32, aligned16, c3);
        }
        __syncthreads();

        // Pass 0 (11 bits, shift=21, pmask=0): zero-score reg aggregation + replicated hist.
        {
            uint32_t zero_cnt = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) topk_hist_accum_pass0(my_hist0, c0[i], b0 + i < vis, zero_cnt);
            if constexpr (kMaxChunks >= 2) {
                if (vis > kChunk8) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) topk_hist_accum_pass0(my_hist0, c1[i], b1 + i < vis, zero_cnt);
                }
            }
            if constexpr (kMaxChunks >= 4) {
                if (vis > 2 * kChunk8) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) topk_hist_accum_pass0(my_hist0, c2[i], b2 + i < vis, zero_cnt);
                }
                if (vis > 3 * kChunk8) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) topk_hist_accum_pass0(my_hist0, c3[i], b3 + i < vis, zero_cnt);
                }
            }
            topk_flush_zeros_pass0(my_hist0, lane, zero_cnt);
            __syncthreads();
            topk_scan_hist<kWarps, kPass0Copies>(hist, warp, lane, 0, 21u, 0x7FFu, s_scan_warp,
                                                 s_prefix_val, s_prefix_mask, s_remaining,
                                                 s_total_above, s_hit_cnt, s_done);
        }

        // Passes 1 & 2: 100% in registers, single-copy hist[0..2047] (very sparse active set).
        for (int pass = 1; pass < 3 && !s_done; ++pass) {
            const uint32_t shift = topk_pass_shift(pass);
            const uint32_t bmask = topk_pass_bin_mask(pass);
            topk_clear_hist<kThreads, 1>(hist, tid);
            __syncthreads();

            const uint32_t pval = s_prefix_val;
            const uint32_t pmask = s_prefix_mask;
            #pragma unroll
            for (int i = 0; i < 8; ++i) topk_hist_accum_1(hist, c0[i], b0 + i < vis, pval, pmask, shift, bmask);
            if constexpr (kMaxChunks >= 2) {
                if (vis > kChunk8) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) topk_hist_accum_1(hist, c1[i], b1 + i < vis, pval, pmask, shift, bmask);
                }
            }
            if constexpr (kMaxChunks >= 4) {
                if (vis > 2 * kChunk8) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) topk_hist_accum_1(hist, c2[i], b2 + i < vis, pval, pmask, shift, bmask);
                }
                if (vis > 3 * kChunk8) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) topk_hist_accum_1(hist, c3[i], b3 + i < vis, pval, pmask, shift, bmask);
                }
            }
            __syncthreads();
            topk_scan_hist<kWarps, 1>(hist, warp, lane, pass, shift, bmask, s_scan_warp,
                                      s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                                      s_hit_cnt, s_done);
        }

        const uint32_t cutoff = s_prefix_val;
        const uint32_t cutoff_mask = s_prefix_mask;
        const int total_above = s_total_above;
        const int tie_needed = kQsaTopKBlocks - total_above;
        int cur_gt = 0;
        int cur_eq = 0;

        pdl_trigger_launch();
        topk_emit_vec8_canonical<kWarps>(
            b0, vis, warp, lane, c0, cutoff, cutoff_mask, tie_needed,
            cur_gt, cur_eq, s_gt_warp[0], s_eq_warp[0], out);
        if constexpr (kMaxChunks >= 2) {
            if (vis > kChunk8 && (cur_gt < total_above || cur_eq < tie_needed)) {
                topk_emit_vec8_canonical<kWarps>(
                    b1, vis, warp, lane, c1, cutoff, cutoff_mask, tie_needed,
                    cur_gt, cur_eq, s_gt_warp[1], s_eq_warp[1], out);
            }
        }
        if constexpr (kMaxChunks >= 4) {
            if (vis > 2 * kChunk8 && (cur_gt < total_above || cur_eq < tie_needed)) {
                topk_emit_vec8_canonical<kWarps>(
                    b2, vis, warp, lane, c2, cutoff, cutoff_mask, tie_needed,
                    cur_gt, cur_eq, s_gt_warp[0], s_eq_warp[0], out);
            }
            if (vis > 3 * kChunk8 && (cur_gt < total_above || cur_eq < tie_needed)) {
                topk_emit_vec8_canonical<kWarps>(
                    b3, vis, warp, lane, c3, cutoff, cutoff_mask, tie_needed,
                    cur_gt, cur_eq, s_gt_warp[1], s_eq_warp[1], out);
            }
        }
        return;
    }

    // Defensive fallback if vis exceeds kMaxChunks * kChunk8.
    __syncthreads();
    for (int pass = 0; pass < 3; ++pass) {
        const uint32_t shift = topk_pass_shift(pass);
        const uint32_t bmask = topk_pass_bin_mask(pass);
        if (pass > 0) {
            topk_clear_hist<kThreads, 1>(hist, tid);
            __syncthreads();
        }
        const uint32_t pval = s_prefix_val;
        const uint32_t pmask = s_prefix_mask;
        uint32_t zero_cnt = 0u;
        for (int chunk_base = 0; chunk_base < vis; chunk_base += kChunk8) {
            const int base_idx = chunk_base + tid * 8;
            if (base_idx < vis) {
                uint32_t kv[8];
                topk_load_vec8(scores, vis, base_idx, aligned32, aligned16, kv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (pass == 0) topk_hist_accum_pass0(my_hist0, kv[i], base_idx + i < vis, zero_cnt);
                    else topk_hist_accum_1(hist, kv[i], base_idx + i < vis, pval, pmask, shift, bmask);
                }
            }
        }
        if (pass == 0) topk_flush_zeros_pass0(my_hist0, lane, zero_cnt);
        __syncthreads();
        if (pass == 0) {
            topk_scan_hist<kWarps, kPass0Copies>(hist, warp, lane, 0, shift, bmask, s_scan_warp,
                                                 s_prefix_val, s_prefix_mask, s_remaining,
                                                 s_total_above, s_hit_cnt, s_done);
        } else {
            topk_scan_hist<kWarps, 1>(hist, warp, lane, pass, shift, bmask, s_scan_warp,
                                      s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                                      s_hit_cnt, s_done);
        }
        if (s_done) break;
    }
    const uint32_t cutoff = s_prefix_val;
    const uint32_t cutoff_mask = s_prefix_mask;
    const int total_above = s_total_above;
    const int tie_needed = kQsaTopKBlocks - total_above;
    int cur_gt = 0, cur_eq = 0, buf = 0;
    pdl_trigger_launch();
    for (int chunk_base = 0; chunk_base < vis; chunk_base += kChunk8) {
        const int base_idx = chunk_base + tid * 8;
        uint32_t kv[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (base_idx < vis) topk_load_vec8(scores, vis, base_idx, aligned32, aligned16, kv);
        topk_emit_vec8_canonical<kWarps>(
            base_idx, vis, warp, lane, kv, cutoff, cutoff_mask, tie_needed,
            cur_gt, cur_eq, s_gt_warp[buf], s_eq_warp[buf], out);
        buf ^= 1;
        if (cur_gt >= total_above && cur_eq >= tie_needed) break;
    }
}

// 长上下文 Top-512 选择核函数（vis > 4096，最长支持 1M）：
// 支持 512 线程（大批量预填充时每 SM 可驻留 2-3 个线程块）与 1024 线程（低/中并发 B=1..188 时
// 单 SM 32 个线程束翻倍在途流式读取并让 8192 采样全程驻留寄存器，无需多趟重读全局内存）。
// 使用绕过一级缓存且二级缓存用后先回收的 256 位流式读取 + 确定性单趟采样枢轴过滤：
//   - 带黄金比例桶内抖动的采样选出精确 32 位下界枢轴，目标保留约 1152-1280 个候选（小于 kCompCap=2560）。
//   - 单趟 2 级流式扫描 scores[]，用 NaN 精确的 3 层最大值归约树快速跳过未命中分块，
//     将所有大于枢轴的键值压缩到共享内存 cand_key/cand_idx[2560]，随后完全在共享内存内完成选择。
//   - 枢轴处并列值（含全零）通过捕获缓冲或可提前退出的升序扫描处理；遇极端分布时平滑回退到精确 3 趟基数选择。
template <int kThreads = 512>
__global__ __launch_bounds__(kThreads, kThreads == 512 ? 2 : 1)
void qsa_topk512_large_kernel(QsaIndexParams p) {
    constexpr int kWarps = kThreads / 32;  // 16 or 32
    constexpr int kChunk8 = kThreads * 8;  // 4096 or 8192
    constexpr int kCompCap = 2560;
    constexpr int kEqBufCap = 2048;

    __shared__ __align__(16) uint32_t hist[2048];
    __shared__ uint32_t cand_key[kCompCap];
    __shared__ int32_t cand_idx[kCompCap];
    __shared__ int32_t out_smem[kQsaTopKBlocks];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_remaining;
    __shared__ int s_total_above;
    __shared__ int s_hit_cnt;
    __shared__ int s_done;
    __shared__ int s_gt_cnt;
    __shared__ int s_eq_cnt;
    __shared__ int s_eq_buf_cnt;
    __shared__ int s_eq_first_chunk;
    __shared__ uint32_t s_piv_min;
    __shared__ int s_gt_warp[2][kWarps];
    __shared__ int s_eq_warp[2][kWarps];
    __shared__ int s_scan_warp[kWarps];

    const int q_idx = blockIdx.x;
    const int tid = threadIdx.x;
    if (q_idx >= p.num_queries) { pdl_trigger_launch(); return; }

    const int vis = ld_global_ca_s32(&p.visible_blocks[q_idx]);
    int32_t* out = p.selected_blocks + static_cast<int64_t>(q_idx) * kQsaTopKBlocks;

    if (vis <= kQsaTopKBlocks) {
        pdl_wait_primary();
        pdl_trigger_launch();
        if constexpr (kThreads == 512) {
            out[tid] = (tid < vis) ? tid : -1;
        } else {
            if (tid < kQsaTopKBlocks) out[tid] = (tid < vis) ? tid : -1;
        }
        return;
    }

    const float* scores = p.logits_workspace + static_cast<int64_t>(q_idx) * p.logits_stride;
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(scores);
    const bool aligned32 = (s_addr & 31u) == 0u;
    const bool aligned16 = (s_addr & 15u) == 0u;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        s_prefix_val = 0u;
        s_prefix_mask = 0u;
        s_remaining = kQsaTopKBlocks;
        s_total_above = 0;
        s_hit_cnt = vis;
        s_done = 0;
        s_gt_cnt = 0;
        s_eq_cnt = 0;
    }
    topk_clear_hist<kThreads>(hist, tid);
    pdl_wait_primary();

    if (vis <= kChunk8) {
        // 若落入此分支且 vis <= 4096，走纯寄存器快速路径（每线程 1 次 256 位流式读取）。
        const int base0 = tid * 8;
        uint32_t a[8];
        topk_load_vec8(scores, vis, base0, aligned32, aligned16, a);
        __syncthreads();

        {
            uint32_t zero_cnt = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                topk_hist_accum_pass0(hist, a[i], base0 + i < vis, zero_cnt);
            }
            topk_flush_zeros_pass0(hist, lane, zero_cnt);
            __syncthreads();
            topk_scan_hist<kWarps>(hist, warp, lane, 0, 21u, 0x7FFu, s_scan_warp,
                                   s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                                   s_hit_cnt, s_done);
        }
        for (int pass = 1; pass < 3 && !s_done; ++pass) {
            const uint32_t shift = topk_pass_shift(pass);
            const uint32_t bmask = topk_pass_bin_mask(pass);
            topk_clear_hist<kThreads>(hist, tid);
            __syncthreads();
            const uint32_t pval = s_prefix_val;
            const uint32_t pmask = s_prefix_mask;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                topk_hist_accum_1(hist, a[i], base0 + i < vis, pval, pmask, shift, bmask);
            }
            __syncthreads();
            topk_scan_hist<kWarps>(hist, warp, lane, pass, shift, bmask, s_scan_warp,
                                   s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                                   s_hit_cnt, s_done);
        }
        int cur_gt = 0, cur_eq = 0;
        pdl_trigger_launch();
        topk_emit_vec8_canonical<kWarps>(
            base0, vis, warp, lane, a, s_prefix_val, s_prefix_mask,
            kQsaTopKBlocks - s_total_above, cur_gt, cur_eq,
            s_gt_warp[0], s_eq_warp[0], out);
        return;
    }

    // ------------------------------------------------------------------------
    // Fast 1-Pass Deterministic Anti-Aliased Sampled-Pivot Filter (1.0x DRAM!):
    // - Uses S=2048 samples for vis <= 65536 and S=4096 for > 65536 with
    //   golden-ratio intra-bucket jitter (eliminates power-of-2 periodic aliasing!).
    // - Runs FULL 3-pass (32-bit exact) in-register sample radix select with
    //   warp-aggregated __match_any_sync histograms (0 global reads, exact tie key!).
    // - Reuses idle hist[2048] to capture eq indices during Sweep 1 when ties fit,
    //   eliminating the second DRAM pass even on Case 2 ties; dense ties start at
    //   s_eq_first_chunk and exit after 1-2 chunks.
    // ------------------------------------------------------------------------
    if (vis >= 8192) {
        const bool half_sample = (vis <= 32768);
        const bool use_8k_reg_sample = (kThreads == 1024) && (vis > 65536);
        const bool use_16k_sample = (kThreads == 512) && (vis >= 262144);
        const int sample_n = half_sample
            ? 2048
            : (use_8k_reg_sample ? 8192 : (use_16k_sample ? 16384 : 4096));
        const bool sample_active = (kThreads == 1024)
            ? (half_sample ? (tid < 256) : (use_8k_reg_sample ? true : (tid < 512)))
            : ((!half_sample) || (tid < 256));
        const int n8 = vis >> 3;
        const int b_shift = half_sample
            ? 8
            : (use_8k_reg_sample ? 10 : (use_16k_sample ? 11 : 9));
        auto calc_sample_base = [&](int b_id, int sh) -> int {
            const int b_lo = static_cast<int>((static_cast<int64_t>(b_id) * n8) >> sh);
            const int b_hi = static_cast<int>((static_cast<int64_t>(b_id + 1) * n8) >> sh);
            const int span = b_hi - b_lo;
            const uint32_t h = static_cast<uint32_t>(b_id) * 2654435761u;
            const int off = (span > 1) ? static_cast<int>(__umulhi(h, static_cast<uint32_t>(span))) : 0;
            return (b_lo + off) * 8;
        };
        uint32_t sk[8];
        if constexpr (kThreads == 1024) {
            if (sample_active) {
                topk_load_vec8<true>(scores, vis, calc_sample_base(tid, b_shift),
                                     aligned32, aligned16, sk);
            }
        } else {
            const int b_id0 = use_16k_sample ? (tid * 4) : tid;
            const int sample_base = calc_sample_base(b_id0, b_shift);
            if (!use_16k_sample && sample_active) {
                topk_load_vec8<true>(scores, vis, sample_base, aligned32, aligned16, sk);
            }
        }

        // Target ~1152 elements (>piv) for <=65536 and ~1280 for longer contexts (centered in [512, 2560]).
        const int target_gt = (use_8k_reg_sample || use_16k_sample) ? 1280 : 1152;
        int r_piv = (target_gt * sample_n + vis - 1) / vis;
        if (r_piv < 10) r_piv = 10;
        if (r_piv > sample_n - 1) r_piv = sample_n - 1;

        // hist[2048] was already cleared above before pdl_wait_primary()!
        if (tid == 0) {
            s_prefix_val = 0u;
            s_prefix_mask = 0u;
            s_remaining = r_piv;
            s_total_above = 0;
            s_hit_cnt = sample_n;
            s_done = 0;
            s_gt_cnt = 0;
            s_eq_cnt = 0;
            s_eq_buf_cnt = 0;
            s_eq_first_chunk = vis;
            s_piv_min = 0xFFFFFFFFu;
        }
        __syncthreads();

        // Exact 32-bit sample radix select: 100% register-resident for kThreads == 1024 up to 1M
        // (zero global re-reads across all passes and atomicMin).
        int sample_done_pass = 2;
        for (int sp = 0; sp < 3; ++sp) {
            const uint32_t sshift = topk_pass_shift(sp);
            const uint32_t sbmask = topk_pass_bin_mask(sp);
            if (sp > 0) {
                topk_clear_hist<kThreads>(hist, tid);
                __syncthreads();
            }
            const uint32_t spval = s_prefix_val;
            const uint32_t spmask = s_prefix_mask;
            if constexpr (kThreads == 1024) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool ok = sample_active && (sp == 0 || ((sk[i] & spmask) == spval));
                    const uint32_t bin = ok ? ((sk[i] >> sshift) & sbmask) : 0u;
                    topk_hist_accum_fast(hist, bin, ok, lane);
                }
            } else {
                const int n_ek = use_16k_sample ? 4 : 1;
                #pragma unroll 1
                for (int ek = 0; ek < n_ek; ++ek) {
                    if (use_16k_sample) {
                        topk_load_vec8<true>(scores, vis, calc_sample_base(tid * 4 + ek, 11),
                                             aligned32, aligned16, sk);
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const bool ok = sample_active && (sp == 0 || ((sk[i] & spmask) == spval));
                        const uint32_t bin = ok ? ((sk[i] >> sshift) & sbmask) : 0u;
                        topk_hist_accum_fast(hist, bin, ok, lane);
                    }
                }
            }
            __syncthreads();
            topk_scan_hist<kWarps>(hist, warp, lane, sp, sshift, sbmask, s_scan_warp,
                                   s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                                   s_hit_cnt, s_done);
            if (s_done) {
                sample_done_pass = sp;
                break;
            }
        }

        uint32_t piv = s_prefix_val;
        if (sample_done_pass < 2) {
            const uint32_t spval = s_prefix_val;
            const uint32_t spmask = s_prefix_mask;
            uint32_t my_min = 0xFFFFFFFFu;
            if constexpr (kThreads == 1024) {
                if (sample_active) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if ((sk[i] & spmask) == spval) {
                            my_min = min(my_min, sk[i]);
                        }
                    }
                }
            } else {
                const int n_ek = use_16k_sample ? 4 : 1;
                #pragma unroll 1
                for (int ek = 0; ek < n_ek; ++ek) {
                    if (use_16k_sample) {
                        topk_load_vec8<true>(scores, vis, calc_sample_base(tid * 4 + ek, 11),
                                             aligned32, aligned16, sk);
                    }
                    if (sample_active) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if ((sk[i] & spmask) == spval) {
                                my_min = min(my_min, sk[i]);
                            }
                        }
                    }
                }
            }
            if (my_min != 0xFFFFFFFFu) {
                atomicMin(&s_piv_min, my_min);
            }
            __syncthreads();
            piv = s_piv_min;
        }

        if (piv != 0u) {
            const float piv_f = ordered_u32_to_float_dev(piv);
            const int sample_above = s_total_above;
            const int sample_eq = s_hit_cnt;
            // Capture eq indices into idle hist[2048] during Sweep 1 ONLY when Case 2 is plausible
            // (sample_above <= 2/3 * r_piv) AND eq_cnt is expected to fit cheaply without a dense scan.
            const int eq_sample_thresh =
                half_sample ? 56 : (use_8k_reg_sample ? 128 : (use_16k_sample ? 200 : 72));
            bool eq_full = (sample_above > ((r_piv * 2) / 3)) || (sample_eq > eq_sample_thresh);
            int my_eq_total = 0;
            int my_first_eq_chunk = vis;

            // 单趟无屏障的 2 级软件流水线 256 位流式扫描（绕过一级缓存、128 字节粒度），
            // 直接用原始 float 与 piv_f 比较（对 99.1% 的元素跳过有序 uint32 转换，
            // 并提升 210K-383K 上下文时每 SM 的访存并行度）。
            auto process_sweep_chunk = [&](int chunk_base, int base_idx,
                                           const float fv[8], uint32_t gt_m, uint32_t eq_m) -> bool {
                if (__any_sync(0xffffffffu, gt_m != 0u)) {
                    const int my_gt = __popc(gt_m);
                    int incl = my_gt;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int up = __shfl_up_sync(0xffffffffu, incl, off);
                        if (lane >= off) incl += up;
                    }
                    const int w_total = __shfl_sync(0xffffffffu, incl, 31);
                    int w_base = 0;
                    if (lane == 31) w_base = atomicAdd(&s_gt_cnt, w_total);
                    w_base = __shfl_sync(0xffffffffu, w_base, 31);
                    if (w_base + w_total > kCompCap) return true;
                    int pos = w_base + (incl - my_gt);
                    if (gt_m != 0u) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (gt_m & (1u << i)) {
                                cand_key[pos] = float_to_ordered_u32_dev(fv[i]);
                                cand_idx[pos] = base_idx + i;
                                ++pos;
                            }
                        }
                    }
                }
                if (eq_m != 0u) {
                    my_eq_total += __popc(eq_m);
                    if (my_first_eq_chunk == vis) my_first_eq_chunk = chunk_base;
                }
                if (!eq_full && __any_sync(0xffffffffu, eq_m != 0u)) {
                    const int my_eq = __popc(eq_m);
                    int e_incl = my_eq;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int up = __shfl_up_sync(0xffffffffu, e_incl, off);
                        if (lane >= off) e_incl += up;
                    }
                    const int ew_total = __shfl_sync(0xffffffffu, e_incl, 31);
                    int ew_base = 0;
                    if (lane == 31) ew_base = atomicAdd(&s_eq_buf_cnt, ew_total);
                    ew_base = __shfl_sync(0xffffffffu, ew_base, 31);
                    if (ew_base + ew_total > kEqBufCap) {
                        eq_full = true;
                    } else if (eq_m != 0u) {
                        int epos = ew_base + (e_incl - my_eq);
                        int32_t* eq_idx = reinterpret_cast<int32_t*>(hist);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (eq_m & (1u << i)) {
                                eq_idx[epos] = base_idx + i;
                                ++epos;
                            }
                        }
                    }
                }
                return false;
            };

            // 扫描第 1 步：
            //   1. NaN 精确的 3 层 fmaxf 归约树 + 单次大于等于比较与线程束投票：在约 99% 未命中的分块上
            //      跳过 gt_m/eq_m 掩码构建与 process_sweep_chunk（IEEE-754 精确）。
            //   2. 外层每 32,768 块用非原子易失读轮询溢出标志，避免每轮内层循环与线程束间原子争用。
            //   3. 对 full_end2 做 2 块交替展开（r0/r1）并预偏移基址指针，消除多余搬运与地址重复计算，
            //      同时每轮保持 2 条 256 位流式加载在途。
            auto eval_full_chunk = [&](int chunk_base, const uint8_v& raw) -> bool {
                const float f0 = __uint_as_float(raw.x0);
                const float f1 = __uint_as_float(raw.x1);
                const float f2 = __uint_as_float(raw.x2);
                const float f3 = __uint_as_float(raw.x3);
                const float f4 = __uint_as_float(raw.x4);
                const float f5 = __uint_as_float(raw.x5);
                const float f6 = __uint_as_float(raw.x6);
                const float f7 = __uint_as_float(raw.x7);
                const float mx = fmaxf(
                    fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)),
                    fmaxf(fmaxf(f4, f5), fmaxf(f6, f7)));
                if (__builtin_expect(__any_sync(0xffffffffu, mx >= piv_f), 0)) {
                    float fv[8] = {f0, f1, f2, f3, f4, f5, f6, f7};
                    uint32_t gt_m = 0u;
                    uint32_t eq_m = 0u;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float x = fv[i];
                        if (x > piv_f) gt_m |= (1u << i);
                        else if (x == piv_f) eq_m |= (1u << i);
                    }
                    return process_sweep_chunk(chunk_base, chunk_base + tid * 8, fv, gt_m, eq_m);
                }
                return false;
            };

            bool sweep_overflow = false;
            constexpr int kChunk16 = 2 * kChunk8;
            constexpr int kOuterPollSpan = 32768;
            const int full_end2 = aligned32 ? (vis & ~(kChunk16 - 1)) : 0;
            if (full_end2 >= kChunk16) {
                const float* s_ptr = scores + tid * 8;
                uint8_v r0 = ld_global_na_ef_128b_v8_b32(s_ptr);
                uint8_v r1 = ld_global_na_ef_128b_v8_b32(s_ptr + kChunk8);
                const int pipe_end = full_end2 - kChunk16;
                for (int outer = 0; outer < pipe_end; outer += kOuterPollSpan) {
                    if (outer > 0) {
                        const int cur_gt_chk =
                            (lane == 0) ? *reinterpret_cast<const volatile int*>(&s_gt_cnt) : 0;
                        if (__shfl_sync(0xffffffffu, cur_gt_chk, 0) > kCompCap) {
                            sweep_overflow = true;
                            break;
                        }
                    }
                    const int inner_end =
                        (outer + kOuterPollSpan < pipe_end) ? (outer + kOuterPollSpan) : pipe_end;
                    for (int cb = outer; cb < inner_end; cb += kChunk16) {
                        if (eval_full_chunk(cb, r0)) {
                            sweep_overflow = true;
                            break;
                        }
                        r0 = ld_global_na_ef_128b_v8_b32(s_ptr + cb + kChunk16);
                        if (eval_full_chunk(cb + kChunk8, r1)) {
                            sweep_overflow = true;
                            break;
                        }
                        r1 = ld_global_na_ef_128b_v8_b32(s_ptr + cb + kChunk16 + kChunk8);
                    }
                    if (sweep_overflow) break;
                }
                if (!sweep_overflow) {
                    if (eval_full_chunk(pipe_end, r0) || eval_full_chunk(pipe_end + kChunk8, r1)) {
                        sweep_overflow = true;
                    }
                }
            }
            if (!sweep_overflow) {
                for (int chunk_base = full_end2; chunk_base < vis; chunk_base += kChunk8) {
                    if (chunk_base > 0 && ((chunk_base & (kOuterPollSpan - 1)) == 0)) {
                        const int cur_gt_chk =
                            (lane == 0) ? *reinterpret_cast<const volatile int*>(&s_gt_cnt) : 0;
                        if (__shfl_sync(0xffffffffu, cur_gt_chk, 0) > kCompCap) break;
                    }
                    const int base_idx = chunk_base + tid * 8;
                    uint32_t gt_m = 0u;
                    uint32_t eq_m = 0u;
                    float fv[8];
                    if (base_idx < vis) {
                        topk_load_raw_vec8(scores, vis, base_idx, aligned32, aligned16, fv);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (base_idx + i < vis) {
                                const float x = fv[i];
                                if (x > piv_f) gt_m |= (1u << i);
                                else if (x == piv_f) eq_m |= (1u << i);
                            }
                        }
                    }
                    if (process_sweep_chunk(chunk_base, base_idx, fv, gt_m, eq_m)) break;
                }
            }
            if (__any_sync(0xffffffffu, my_eq_total > 0)) {
                int eq_sum = my_eq_total;
                int eq_min_c = my_first_eq_chunk;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    eq_sum += __shfl_xor_sync(0xffffffffu, eq_sum, off);
                    eq_min_c = min(eq_min_c, __shfl_xor_sync(0xffffffffu, eq_min_c, off));
                }
                if (lane == 0) {
                    atomicAdd(&s_eq_cnt, eq_sum);
                    atomicMin(&s_eq_first_chunk, eq_min_c);
                }
            }
            __syncthreads();

            const int gt_cnt = s_gt_cnt;
            const int eq_cnt = s_eq_cnt;
            const int eq_buf_cnt = s_eq_buf_cnt;
            const int eq_first_chunk = s_eq_first_chunk;
            __syncthreads();  // 确保所有线程束都读完计数器快照后，0 号线程再重置共享内存。

            if (gt_cnt >= kQsaTopKBlocks && gt_cnt <= kCompCap) {
                // 情况 1（99.9% 常见情况）：所有 Top-512 候选都已在共享内存 cand_key/cand_idx 中。
                if (tid == 0) {
                    s_prefix_val = 0u;
                    s_prefix_mask = 0u;
                    s_remaining = kQsaTopKBlocks;
                    s_total_above = 0;
                    s_hit_cnt = gt_cnt;
                    s_done = 0;
                    s_gt_cnt = 0;
                    s_eq_cnt = 0;
                }
                topk_clear_hist<kThreads>(hist, tid);
                __syncthreads();

                const int gt_round = (gt_cnt + kThreads - 1) & ~(kThreads - 1);
                for (int sp = 0; sp < 3; ++sp) {
                    const uint32_t sshift = topk_pass_shift(sp);
                    const uint32_t sbmask = topk_pass_bin_mask(sp);
                    if (sp > 0) {
                        topk_clear_hist<kThreads>(hist, tid);
                        __syncthreads();
                    }
                    const uint32_t spval = s_prefix_val;
                    const uint32_t spmask = s_prefix_mask;
                    for (int ci = tid; ci < gt_round; ci += kThreads) {
                        bool ok = false;
                        uint32_t bin = 0u;
                        if (ci < gt_cnt) {
                            const uint32_t ck = cand_key[ci];
                            ok = (sp == 0) || ((ck & spmask) == spval);
                            if (ok) bin = (ck >> sshift) & sbmask;
                        }
                        topk_hist_accum_fast(hist, bin, ok, lane);
                    }
                    __syncthreads();
                    topk_scan_hist<kWarps>(hist, warp, lane, sp, sshift, sbmask, s_scan_warp,
                                           s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                                           s_hit_cnt, s_done);
                    if (s_done) break;
                }

                const uint32_t cutoff = s_prefix_val;
                const uint32_t cutoff_mask = s_prefix_mask;
                const int total_above = s_total_above;
                const int tie_needed = kQsaTopKBlocks - total_above;
                const int final_eq = s_hit_cnt;
                const unsigned int lane_lt = (1u << lane) - 1u;

                if (final_eq == tie_needed) {
                    for (int ci = tid; ci < gt_round; ci += kThreads) {
                        bool is_gt = false;
                        bool is_eq = false;
                        int32_t orig = 0;
                        if (ci < gt_cnt) {
                            const uint32_t mk = cand_key[ci] & cutoff_mask;
                            orig = cand_idx[ci];
                            is_gt = (mk > cutoff);
                            is_eq = (mk == cutoff);
                        }
                        const unsigned int gm = __ballot_sync(0xffffffffu, is_gt);
                        if (gm != 0u) {
                            int wb = 0;
                            if (lane == 0) wb = atomicAdd(&s_gt_cnt, __popc(gm));
                            wb = __shfl_sync(0xffffffffu, wb, 0);
                            if (is_gt) out_smem[wb + __popc(gm & lane_lt)] = orig;
                        }
                        const unsigned int em = __ballot_sync(0xffffffffu, is_eq);
                        if (em != 0u) {
                            int wb = 0;
                            if (lane == 0) wb = atomicAdd(&s_eq_cnt, __popc(em));
                            wb = __shfl_sync(0xffffffffu, wb, 0);
                            if (is_eq) out_smem[total_above + wb + __popc(em & lane_lt)] = orig;
                        }
                    }
                    __syncthreads();
                    pdl_trigger_launch();
                    topk_bitonic_sort_asc_512_to_out<kThreads>(out_smem, out, tid);
                    return;
                } else if (final_eq <= kEqBufCap) {
                    // Compact ONLY the final_eq tie elements into idle hist[0..final_eq-1]
                    // so we sort only final_eq elements (typically <= 512) instead of all gt_cnt!
                    int32_t* tie_idx = reinterpret_cast<int32_t*>(hist);
                    for (int ci = tid; ci < gt_round; ci += kThreads) {
                        bool is_gt = false;
                        bool is_eq = false;
                        int32_t orig = 0;
                        if (ci < gt_cnt) {
                            const uint32_t mk = cand_key[ci] & cutoff_mask;
                            orig = cand_idx[ci];
                            is_gt = (mk > cutoff);
                            is_eq = (mk == cutoff);
                        }
                        const unsigned int gm = __ballot_sync(0xffffffffu, is_gt);
                        if (gm != 0u) {
                            int wb = 0;
                            if (lane == 0) wb = atomicAdd(&s_gt_cnt, __popc(gm));
                            wb = __shfl_sync(0xffffffffu, wb, 0);
                            if (is_gt) out_smem[wb + __popc(gm & lane_lt)] = orig;
                        }
                        const unsigned int em = __ballot_sync(0xffffffffu, is_eq);
                        if (em != 0u) {
                            int wb = 0;
                            if (lane == 0) wb = atomicAdd(&s_eq_cnt, __popc(em));
                            wb = __shfl_sync(0xffffffffu, wb, 0);
                            if (is_eq) tie_idx[wb + __popc(em & lane_lt)] = orig;
                        }
                    }
                    const int pow2 = (final_eq <= 512) ? 512 : ((final_eq <= 1024) ? 1024 : 2048);
                    for (int ci = tid; ci < pow2; ci += kThreads) {
                        if (ci >= final_eq) tie_idx[ci] = 0x7FFFFFFF;
                    }
                    __syncthreads();
                    topk_bitonic_sort_asc_pow2<kThreads>(tie_idx, pow2, tid);
                    if (tid < tie_needed) {
                        out_smem[total_above + tid] = tie_idx[tid];
                    }
                    __syncthreads();
                    pdl_trigger_launch();
                    topk_bitonic_sort_asc_512_to_out<kThreads>(out_smem, out, tid);
                    return;
                }
            }

            if (gt_cnt < kQsaTopKBlocks && (gt_cnt + eq_cnt) >= kQsaTopKBlocks) {
                // Case 2 (ties at exact 32-bit pivot): exact cutoff IS piv!
                if (tid < gt_cnt) {
                    out_smem[tid] = cand_idx[tid];
                }
                const int need_eq = kQsaTopKBlocks - gt_cnt;
                if (eq_cnt <= kEqBufCap && eq_buf_cnt == eq_cnt) {
                    // Fast path: ALL eq indices were captured in hist[] during Sweep 1 (0 extra DRAM!).
                    int32_t* eq_idx = reinterpret_cast<int32_t*>(hist);
                    if (eq_cnt == need_eq) {
                        if (tid < need_eq) out_smem[gt_cnt + tid] = eq_idx[tid];
                    } else {
                        const int pow2 = (eq_cnt <= 512) ? 512 : ((eq_cnt <= 1024) ? 1024 : 2048);
                        for (int ci = tid; ci < pow2; ci += kThreads) {
                            if (ci >= eq_cnt) eq_idx[ci] = 0x7FFFFFFF;
                        }
                        __syncthreads();
                        topk_bitonic_sort_asc_pow2<kThreads>(eq_idx, pow2, tid);
                        if (tid < need_eq) out_smem[gt_cnt + tid] = eq_idx[tid];
                    }
                    __syncthreads();
                    pdl_trigger_launch();
                    topk_bitonic_sort_asc_512_to_out<kThreads>(out_smem, out, tid);
                    return;
                }
                // Dense ties (> 2048 eq elements): early-exit canonical scan starting at eq_first_chunk!
                int cur_eq = 0;
                int buf = 0;
                for (int chunk_base = eq_first_chunk; chunk_base < vis && cur_eq < need_eq; chunk_base += kChunk8) {
                    const int base_idx = chunk_base + tid * 8;
                    uint32_t eq_bits = 0u;
                    if (base_idx < vis) {
                        float fv[8];
                        topk_load_raw_vec8(scores, vis, base_idx, aligned32, aligned16, fv);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (base_idx + i < vis && fv[i] == piv_f) {
                                eq_bits |= (1u << i);
                            }
                        }
                    }
                    int gt_off, eq_off, gt_chunk, eq_chunk;
                    topk_warp_block_prefix<kWarps>(
                        0, __popc(eq_bits), warp, lane,
                        s_gt_warp[buf], s_eq_warp[buf],
                        gt_off, eq_off, gt_chunk, eq_chunk);
                    int ep = cur_eq + eq_off;
                    if (eq_bits != 0u && ep < need_eq) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (eq_bits & (1u << i)) {
                                if (ep < need_eq) out_smem[gt_cnt + ep] = base_idx + i;
                                ++ep;
                            }
                        }
                    }
                    cur_eq += eq_chunk;
                    buf ^= 1;
                }
                __syncthreads();
                pdl_trigger_launch();
                topk_bitonic_sort_asc_512_to_out<kThreads>(out_smem, out, tid);
                return;
            }
        }

        // 情况 3（极少数极端回退）：先同步再由 0 号线程重置共享内存（覆盖 piv == 0u 跳过分支）。
        __syncthreads();
        if (tid == 0) {
            s_prefix_val = 0u;
            s_prefix_mask = 0u;
            s_remaining = kQsaTopKBlocks;
            s_total_above = 0;
            s_hit_cnt = vis;
            s_done = 0;
            s_gt_cnt = 0;
            s_eq_cnt = 0;
        }
        __syncthreads();
    }

    int cur_pass = 0;
    bool compacted = false;
    for (; cur_pass < 3; ++cur_pass) {
        const uint32_t shift = topk_pass_shift(cur_pass);
        const uint32_t bmask = topk_pass_bin_mask(cur_pass);
        topk_clear_hist<kThreads>(hist, tid);
        __syncthreads();

        const uint32_t pval = s_prefix_val;
        const uint32_t pmask = s_prefix_mask;
        uint32_t zero_cnt = 0u;
        for (int chunk_base = 0; chunk_base < vis; chunk_base += kChunk8) {
            const int base_idx = chunk_base + tid * 8;
            uint32_t kv[8];
            if (base_idx < vis) {
                topk_load_vec8(scores, vis, base_idx, aligned32, aligned16, kv);
            }
            if (cur_pass == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool valid = (base_idx + i < vis);
                    const bool is_zero = valid && (kv[i] == 0x80000000u);
                    if (is_zero) ++zero_cnt;
                    const bool ok = valid && !is_zero;
                    const uint32_t bin = ok ? (kv[i] >> 21) : 0u;
                    topk_hist_accum_fast(hist, bin, ok, lane);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool ok = (base_idx + i < vis) && ((kv[i] & pmask) == pval);
                    const uint32_t bin = ok ? ((kv[i] >> shift) & bmask) : 0u;
                    topk_hist_accum_fast(hist, bin, ok, lane);
                }
            }
        }
        if (cur_pass == 0) {
            topk_flush_zeros_pass0(hist, lane, zero_cnt);
        }
        __syncthreads();

        topk_scan_hist<kWarps>(hist, warp, lane, cur_pass, shift, bmask, s_scan_warp,
                               s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                               s_hit_cnt, s_done);

        if (s_done) break;
        if (s_hit_cnt <= kEqBufCap) {
            compacted = true;
            break;
        }
    }

    if (compacted) {
        // Barrier-free global sweep: collect gt -> out_smem[], eq (<= 1024) -> (cand_key, cand_idx),
        // 并在单趟 256 位读取中同时构建下一趟直方图。
        const uint32_t pval_c = s_prefix_val;
        const uint32_t pmask_c = s_prefix_mask;
        const int nxt_pass = cur_pass + 1;
        const uint32_t nxt_shift = topk_pass_shift(nxt_pass);
        const uint32_t nxt_bmask = topk_pass_bin_mask(nxt_pass);
        const int cand_cnt = s_hit_cnt;

        topk_clear_hist<kThreads>(hist, tid);
        __syncthreads();

        for (int chunk_base = 0; chunk_base < vis; chunk_base += kChunk8) {
            const int base_idx = chunk_base + tid * 8;
            if (base_idx < vis) {
                uint32_t kv[8];
                topk_load_vec8(scores, vis, base_idx, aligned32, aligned16, kv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int idx = base_idx + i;
                    if (idx < vis) {
                        const uint32_t k = kv[i];
                        const uint32_t mk = k & pmask_c;
                        if (mk > pval_c) {
                            out_smem[atomicAdd(&s_gt_cnt, 1)] = idx;
                        } else if (mk == pval_c) {
                            const int ep = atomicAdd(&s_eq_cnt, 1);
                            cand_key[ep] = k;
                            cand_idx[ep] = idx;
                            atomicAdd(&hist[(k >> nxt_shift) & nxt_bmask], 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();

        for (int sp = nxt_pass; sp < 3; ++sp) {
            const uint32_t sshift = topk_pass_shift(sp);
            const uint32_t sbmask = topk_pass_bin_mask(sp);
            if (sp > nxt_pass) {
                topk_clear_hist<kThreads>(hist, tid);
                __syncthreads();
                const uint32_t spval = s_prefix_val;
                const uint32_t spmask = s_prefix_mask;
                for (int ci = tid; ci < cand_cnt; ci += kThreads) {
                    const uint32_t ck = cand_key[ci];
                    if ((ck & spmask) == spval) {
                        atomicAdd(&hist[(ck >> sshift) & sbmask], 1u);
                    }
                }
                __syncthreads();
            }
            topk_scan_hist<kWarps>(hist, warp, lane, sp, sshift, sbmask, s_scan_warp,
                                   s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                                   s_hit_cnt, s_done);
            if (s_done) break;
        }

        const uint32_t cutoff = s_prefix_val;
        const uint32_t cutoff_mask = s_prefix_mask;
        const int total_above = s_total_above;
        const int tie_needed = kQsaTopKBlocks - total_above;
        const int final_eq = s_hit_cnt;

        if (final_eq == tie_needed) {
            if (tid == 0) s_eq_cnt = 0;
            __syncthreads();
            for (int ci = tid; ci < cand_cnt; ci += kThreads) {
                const uint32_t mk = cand_key[ci] & cutoff_mask;
                const int32_t orig = cand_idx[ci];
                if (mk > cutoff) {
                    out_smem[atomicAdd(&s_gt_cnt, 1)] = orig;
                } else if (mk == cutoff) {
                    out_smem[total_above + atomicAdd(&s_eq_cnt, 1)] = orig;
                }
            }
        } else {
            const int pow2 = (cand_cnt <= 512) ? 512 : ((cand_cnt <= 1024) ? 1024 : 2048);
            for (int ci = tid; ci < pow2; ci += kThreads) {
                if (ci < cand_cnt) {
                    const uint32_t mk = cand_key[ci] & cutoff_mask;
                    const int32_t orig = cand_idx[ci];
                    if (mk > cutoff) {
                        out_smem[atomicAdd(&s_gt_cnt, 1)] = orig;
                        cand_idx[ci] = 0x7FFFFFFF;
                    } else if (mk != cutoff) {
                        cand_idx[ci] = 0x7FFFFFFF;
                    }
                } else {
                    cand_idx[ci] = 0x7FFFFFFF;
                }
            }
            __syncthreads();
            topk_bitonic_sort_asc_pow2<kThreads>(cand_idx, pow2, tid);
            if (tid < tie_needed) {
                out_smem[total_above + tid] = cand_idx[tid];
            }
        }
        __syncthreads();

        // Canonicalize out_smem[0..511] strictly ascending & emit directly to out[tid].
        pdl_trigger_launch();
        topk_bitonic_sort_asc_512_to_out<kThreads>(out_smem, out, tid);
        return;
    }

    // Fallback deterministic canonical-ascending streaming emit (ZERO sort!).
    const uint32_t cutoff = s_prefix_val;
    const uint32_t cutoff_mask = s_prefix_mask;
    const int total_above = s_total_above;
    const int tie_needed = kQsaTopKBlocks - total_above;
    int cur_gt = 0;
    int cur_eq = 0;
    int buf = 0;

    pdl_trigger_launch();
    for (int chunk_base = 0; chunk_base < vis; chunk_base += kChunk8) {
        const int base_idx = chunk_base + tid * 8;
        uint32_t kv[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (base_idx < vis) {
            topk_load_vec8(scores, vis, base_idx, aligned32, aligned16, kv);
        }
        topk_emit_vec8_canonical<kWarps>(
            base_idx, vis, warp, lane, kv, cutoff, cutoff_mask, tie_needed,
            cur_gt, cur_eq, s_gt_warp[buf], s_eq_warp[buf], out);
        buf ^= 1;
        if (cur_gt >= total_above && cur_eq >= tie_needed) {
            break;
        }
    }
}

// ============================================================================
// 2c. 3-Stage PDL-Chained Split-CTA Top-512 Selector (vis >= 65536, B <= 8)
//     Splits the long-context score scan across S=16 (64K..128K blocks) or
//     S=32 (128K..256K blocks / 1M tokens) thread blocks per query so L2/HBM
//     bandwidth is saturated across 16-32 SMs instead of 1 SM:
//       - Stage 0 (B CTAs x 1024 threads): deterministic golden-ratio 8192-sample
//         exact 32-bit pivot selection + per-query header initialization.
//       - Stage 1 (B x S CTAs x 256 threads): 2-deep pipelined 256-bit streaming
//         scan over disjoint 2048-aligned slices, compacting score > piv into a
//         fixed candidate buffer and score == piv into a tie buffer via CTA-local
//         shared-memory buffering (at most 1 global atomic per CTA on common inputs).
//       - Stage 2 (B CTAs x 1024 threads): register-resident 3-pass radix select
//         over <=4096 candidates + exact smallest-index tie breaking + header reset,
//         with automatic exact 3-pass fallback on overflow, underflow, or all-NaN.
// ============================================================================
constexpr int kQsaTopkSplitMaxQueries = 8;
constexpr int kQsaTopkSplitCandCap = 4096;
constexpr int kQsaTopkSplitEqCap = 2048;
constexpr int kQsaTopkSplitHeaderStride = 32;  // 128-byte cache-line isolated per query

constexpr int kSplitHdrPiv = 0;         // 32-bit exact ordered pivot key (bit-cast uint32_t)
constexpr int kSplitHdrMode = 1;        // 0=small (vis<=512), 1=active split, 2=fallback
constexpr int kSplitHdrGtCnt = 2;       // atomic count of elements strictly > piv
constexpr int kSplitHdrEqCnt = 3;       // atomic count of elements == piv
constexpr int kSplitHdrEqBufCnt = 4;    // atomic count of equal indices stored in eq buffer
constexpr int kSplitHdrEqFirstIdx = 5;  // atomic minimum index of any element == piv
constexpr int kSplitHdrCaptureEq = 6;   // 1 when Stage 1 should capture equal indices, else 0
constexpr int kSplitHdrOverflow = 7;    // 1 if gt_cnt exceeded kQsaTopkSplitCandCap

constexpr int kQsaTopkSplitModeSmall = 0;
constexpr int kQsaTopkSplitModeActive = 1;
constexpr int kQsaTopkSplitModeFallback = 2;

// Fixed ~321 KiB static device workspace (zero cudaMalloc, zero leaks under
// compute-sanitizer, fixed addresses ready before any CUDA Graph capture).
__device__ __align__(256) int32_t g_qsa_topk_split_hdr[
    kQsaTopkSplitMaxQueries * kQsaTopkSplitHeaderStride];
__device__ __align__(256) uint32_t g_qsa_topk_split_cand_key[
    kQsaTopkSplitMaxQueries * kQsaTopkSplitCandCap];
__device__ __align__(256) int32_t g_qsa_topk_split_cand_idx[
    kQsaTopkSplitMaxQueries * kQsaTopkSplitCandCap];
__device__ __align__(256) int32_t g_qsa_topk_split_eq_idx[
    kQsaTopkSplitMaxQueries * kQsaTopkSplitEqCap];

// Stage 0: 1 CTA (1024 threads) per query computes the exact 32-bit sampled pivot
// from 8192 golden-ratio jittered samples and initializes the per-query header.
__global__ __launch_bounds__(1024, 1)
void qsa_topk512_split_pivot_kernel(QsaIndexParams p) {
    constexpr int kThreads = 1024;
    constexpr int kWarps = kThreads / 32;
    constexpr int kSampleN = 8192;
    constexpr int kBucketShift = 10;  // 1024 buckets x 8 elements = 8192 samples

    __shared__ __align__(16) uint32_t hist[2048];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_remaining;
    __shared__ int s_total_above;
    __shared__ int s_hit_cnt;
    __shared__ int s_done;
    __shared__ uint32_t s_piv_min;
    __shared__ int s_scan_warp[kWarps];

    const int q_idx = blockIdx.x;
    const int tid = threadIdx.x;
    if (q_idx >= p.num_queries || q_idx >= kQsaTopkSplitMaxQueries) {
        pdl_trigger_launch();
        return;
    }

    const int vis = ld_global_ca_s32(&p.visible_blocks[q_idx]);
    int32_t* hdr = g_qsa_topk_split_hdr + q_idx * kQsaTopkSplitHeaderStride;

    if (vis <= kQsaTopKBlocks) {
        pdl_wait_primary();
        pdl_trigger_launch();
        if (tid == 0) {
            hdr[kSplitHdrPiv] = 0;
            hdr[kSplitHdrMode] = kQsaTopkSplitModeSmall;
            hdr[kSplitHdrGtCnt] = 0;
            hdr[kSplitHdrEqCnt] = 0;
            hdr[kSplitHdrEqBufCnt] = 0;
            hdr[kSplitHdrEqFirstIdx] = 0;
            hdr[kSplitHdrCaptureEq] = 0;
            hdr[kSplitHdrOverflow] = 0;
        }
        return;
    }

    if (vis < kSampleN) {
        pdl_wait_primary();
        pdl_trigger_launch();
        if (tid == 0) {
            hdr[kSplitHdrPiv] = 0;
            hdr[kSplitHdrMode] = kQsaTopkSplitModeFallback;
            hdr[kSplitHdrGtCnt] = 0;
            hdr[kSplitHdrEqCnt] = 0;
            hdr[kSplitHdrEqBufCnt] = 0;
            hdr[kSplitHdrEqFirstIdx] = vis;
            hdr[kSplitHdrCaptureEq] = 0;
            hdr[kSplitHdrOverflow] = 0;
        }
        return;
    }

    // Target ~1600 candidates strictly above the pivot (centered safely inside [512, 4096]).
    constexpr int kTargetGt = 1600;
    int r_piv = (kTargetGt * kSampleN + vis - 1) / vis;
    if (r_piv < 12) r_piv = 12;
    if (r_piv > kSampleN - 1) r_piv = kSampleN - 1;

    if (tid == 0) {
        s_prefix_val = 0u;
        s_prefix_mask = 0u;
        s_remaining = r_piv;
        s_total_above = 0;
        s_hit_cnt = kSampleN;
        s_done = 0;
        s_piv_min = 0xFFFFFFFFu;
    }
    topk_clear_hist<kThreads>(hist, tid);
    __syncthreads();

    const float* scores = p.logits_workspace + static_cast<int64_t>(q_idx) * p.logits_stride;
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(scores);
    const bool aligned32 = (s_addr & 31u) == 0u;
    const bool aligned16 = (s_addr & 15u) == 0u;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n8 = vis >> 3;
    const int b_lo = static_cast<int>((static_cast<int64_t>(tid) * n8) >> kBucketShift);
    const int b_hi = static_cast<int>((static_cast<int64_t>(tid + 1) * n8) >> kBucketShift);
    const int span = b_hi - b_lo;
    const uint32_t hash = static_cast<uint32_t>(tid) * 2654435761u;
    const int off = (span > 1) ? static_cast<int>(__umulhi(hash, static_cast<uint32_t>(span))) : 0;
    const int sample_base = (b_lo + off) * 8;

    pdl_wait_primary();

    uint32_t sk[8];
    topk_load_vec8<true>(scores, vis, sample_base, aligned32, aligned16, sk);

    int sample_done_pass = 2;
    for (int sp = 0; sp < 3; ++sp) {
        const uint32_t sshift = topk_pass_shift(sp);
        const uint32_t sbmask = topk_pass_bin_mask(sp);
        if (sp > 0) {
            topk_clear_hist<kThreads>(hist, tid);
            __syncthreads();
        }
        const uint32_t spval = s_prefix_val;
        const uint32_t spmask = s_prefix_mask;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool ok = (sp == 0) || ((sk[i] & spmask) == spval);
            const uint32_t bin = ok ? ((sk[i] >> sshift) & sbmask) : 0u;
            topk_hist_accum_fast(hist, bin, ok, lane);
        }
        __syncthreads();
        topk_scan_hist<kWarps>(hist, warp, lane, sp, sshift, sbmask, s_scan_warp,
                               s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                               s_hit_cnt, s_done);
        if (s_done) {
            sample_done_pass = sp;
            break;
        }
    }

    uint32_t piv = s_prefix_val;
    if (sample_done_pass < 2) {
        const uint32_t spval = s_prefix_val;
        const uint32_t spmask = s_prefix_mask;
        uint32_t my_min = 0xFFFFFFFFu;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((sk[i] & spmask) == spval) {
                my_min = min(my_min, sk[i]);
            }
        }
        if (my_min != 0xFFFFFFFFu) {
            atomicMin(&s_piv_min, my_min);
        }
        __syncthreads();
        piv = s_piv_min;
    }

    const int sample_above = s_total_above;
    const int sample_eq = s_hit_cnt;
    const int capture_eq = ((sample_above <= ((r_piv * 2) / 3)) && (sample_eq <= 128)) ? 1 : 0;

    pdl_trigger_launch();
    if (tid == 0) {
        hdr[kSplitHdrPiv] = static_cast<int32_t>(piv);
        hdr[kSplitHdrMode] = (piv != 0u) ? kQsaTopkSplitModeActive : kQsaTopkSplitModeFallback;
        hdr[kSplitHdrGtCnt] = 0;
        hdr[kSplitHdrEqCnt] = 0;
        hdr[kSplitHdrEqBufCnt] = 0;
        hdr[kSplitHdrEqFirstIdx] = vis;
        hdr[kSplitHdrCaptureEq] = capture_eq;
        hdr[kSplitHdrOverflow] = 0;
    }
}

// Stage 1: S CTAs per query (256 threads each) scan disjoint 2048-aligned slices of scores[]
// using 2-deep software-pipelined 256-bit streaming loads and compact hits via CTA-local SMEM.
__global__ __launch_bounds__(256, 2)
void qsa_topk512_split_scan_kernel(QsaIndexParams p) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;  // 8
    constexpr int kChunk8 = kThreads * 8;  // 2048
    constexpr int kChunk16 = 2 * kChunk8;  // 4096
    constexpr int kLocalCandCap = 512;
    constexpr int kLocalEqCap = 256;

    __shared__ uint32_t s_cand_key[kLocalCandCap];
    __shared__ int32_t s_cand_idx[kLocalCandCap];
    __shared__ int32_t s_eq_idx[kLocalEqCap];
    __shared__ int s_local_gt;
    __shared__ int s_local_eq_buf;
    __shared__ int s_global_gt_base;
    __shared__ int s_global_eq_base;
    __shared__ int s_cta_ovf;
    __shared__ int s_warp_eq_sum[kWarps];
    __shared__ int s_warp_eq_min[kWarps];

    const int q_idx = blockIdx.x;
    const int s_idx = blockIdx.y;
    const int split_s = gridDim.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (q_idx >= p.num_queries || q_idx >= kQsaTopkSplitMaxQueries) {
        pdl_trigger_launch();
        return;
    }

    if (tid == 0) {
        s_local_gt = 0;
        s_local_eq_buf = 0;
        s_global_gt_base = 0;
        s_global_eq_base = 0;
        s_cta_ovf = 0;
    }
    const int vis = ld_global_ca_s32(&p.visible_blocks[q_idx]);
    const float* scores = p.logits_workspace + static_cast<int64_t>(q_idx) * p.logits_stride;
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(scores);
    const bool aligned32 = (s_addr & 31u) == 0u;
    const bool aligned16 = (s_addr & 15u) == 0u;

    int32_t* hdr = g_qsa_topk_split_hdr + q_idx * kQsaTopkSplitHeaderStride;
    __syncthreads();

    pdl_wait_primary();

    const int mode = ld_global_ca_s32(&hdr[kSplitHdrMode]);
    if (mode != kQsaTopkSplitModeActive) {
        pdl_trigger_launch();
        return;
    }

    const int n_chunks = (vis + kChunk8 - 1) >> 11;
    const int chunk_lo = (s_idx * n_chunks) / split_s;
    const int chunk_hi = ((s_idx + 1) * n_chunks) / split_s;
    const int slice_start = chunk_lo * kChunk8;
    const int slice_end_raw = chunk_hi * kChunk8;
    const int slice_end = (slice_end_raw < vis) ? slice_end_raw : vis;
    if (slice_start >= slice_end) {
        pdl_trigger_launch();
        return;
    }

    const uint32_t piv = static_cast<uint32_t>(ld_global_ca_s32(&hdr[kSplitHdrPiv]));
    const float piv_f = ordered_u32_to_float_dev(piv);
    const int capture_eq = ld_global_ca_s32(&hdr[kSplitHdrCaptureEq]);

    bool eq_full = (capture_eq == 0);
    int my_eq_total = 0;
    int my_first_eq_idx = vis;
    bool sweep_overflow = false;

    auto process_sweep_chunk = [&](int base_idx, const float fv[8],
                                   uint32_t gt_m, uint32_t eq_m) -> bool {
        if (__any_sync(0xffffffffu, gt_m != 0u)) {
            const int my_gt = __popc(gt_m);
            int incl = my_gt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, incl, off);
                if (lane >= off) incl += up;
            }
            const int w_total = __shfl_sync(0xffffffffu, incl, 31);
            int w_base = -1;
            if (lane == 31) {
                int cur = *reinterpret_cast<volatile int*>(&s_local_gt);
                while (cur + w_total <= kLocalCandCap) {
                    const int prev = atomicCAS(&s_local_gt, cur, cur + w_total);
                    if (prev == cur) {
                        w_base = cur;
                        break;
                    }
                    cur = prev;
                }
            }
            w_base = __shfl_sync(0xffffffffu, w_base, 31);
            if (w_base >= 0) {
                if (gt_m != 0u) {
                    int pos = w_base + (incl - my_gt);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (gt_m & (1u << i)) {
                            s_cand_key[pos] = float_to_ordered_u32_dev(fv[i]);
                            s_cand_idx[pos] = base_idx + i;
                            ++pos;
                        }
                    }
                }
            } else {
                // Local CTA buffer full: append this warp's hits directly to the shared global buffer.
                int g_base = 0;
                if (lane == 31) g_base = atomicAdd(&hdr[kSplitHdrGtCnt], w_total);
                g_base = __shfl_sync(0xffffffffu, g_base, 31);
                if (g_base + w_total > kQsaTopkSplitCandCap) {
                    if (lane == 31) {
                        atomicExch(&hdr[kSplitHdrOverflow], 1);
                        s_cta_ovf = 1;
                    }
                    return true;
                }
                if (gt_m != 0u) {
                    int pos = g_base + (incl - my_gt);
                    uint32_t* g_cand_key = g_qsa_topk_split_cand_key + q_idx * kQsaTopkSplitCandCap;
                    int32_t* g_cand_idx = g_qsa_topk_split_cand_idx + q_idx * kQsaTopkSplitCandCap;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (gt_m & (1u << i)) {
                            g_cand_key[pos] = float_to_ordered_u32_dev(fv[i]);
                            g_cand_idx[pos] = base_idx + i;
                            ++pos;
                        }
                    }
                }
            }
        }

        if (eq_m != 0u) {
            my_eq_total += __popc(eq_m);
            const int first_i = base_idx + (__ffs(eq_m) - 1);
            if (first_i < my_first_eq_idx) my_first_eq_idx = first_i;
        }

        if (!eq_full && __any_sync(0xffffffffu, eq_m != 0u)) {
            const int my_eq = __popc(eq_m);
            int e_incl = my_eq;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, e_incl, off);
                if (lane >= off) e_incl += up;
            }
            const int ew_total = __shfl_sync(0xffffffffu, e_incl, 31);
            int ew_base = -1;
            if (lane == 31) {
                int cur = *reinterpret_cast<volatile int*>(&s_local_eq_buf);
                while (cur + ew_total <= kLocalEqCap) {
                    const int prev = atomicCAS(&s_local_eq_buf, cur, cur + ew_total);
                    if (prev == cur) {
                        ew_base = cur;
                        break;
                    }
                    cur = prev;
                }
            }
            ew_base = __shfl_sync(0xffffffffu, ew_base, 31);
            if (ew_base >= 0) {
                if (eq_m != 0u) {
                    int epos = ew_base + (e_incl - my_eq);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (eq_m & (1u << i)) {
                            s_eq_idx[epos] = base_idx + i;
                            ++epos;
                        }
                    }
                }
            } else {
                int ge_base = 0;
                if (lane == 31) ge_base = atomicAdd(&hdr[kSplitHdrEqBufCnt], ew_total);
                ge_base = __shfl_sync(0xffffffffu, ge_base, 31);
                if (ge_base + ew_total > kQsaTopkSplitEqCap) {
                    eq_full = true;
                } else if (eq_m != 0u) {
                    int epos = ge_base + (e_incl - my_eq);
                    int32_t* g_eq_idx = g_qsa_topk_split_eq_idx + q_idx * kQsaTopkSplitEqCap;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (eq_m & (1u << i)) {
                            g_eq_idx[epos] = base_idx + i;
                            ++epos;
                        }
                    }
                }
            }
        }
        return false;
    };

    auto eval_full_chunk = [&](int chunk_base, const uint8_v& raw) -> bool {
        const float f0 = __uint_as_float(raw.x0);
        const float f1 = __uint_as_float(raw.x1);
        const float f2 = __uint_as_float(raw.x2);
        const float f3 = __uint_as_float(raw.x3);
        const float f4 = __uint_as_float(raw.x4);
        const float f5 = __uint_as_float(raw.x5);
        const float f6 = __uint_as_float(raw.x6);
        const float f7 = __uint_as_float(raw.x7);
        const float mx = fmaxf(
            fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)),
            fmaxf(fmaxf(f4, f5), fmaxf(f6, f7)));
        if (__builtin_expect(__any_sync(0xffffffffu, mx >= piv_f), 0)) {
            float fv[8] = {f0, f1, f2, f3, f4, f5, f6, f7};
            uint32_t gt_m = 0u;
            uint32_t eq_m = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = fv[i];
                if (x > piv_f) gt_m |= (1u << i);
                else if (x == piv_f) eq_m |= (1u << i);
            }
            return process_sweep_chunk(chunk_base + tid * 8, fv, gt_m, eq_m);
        }
        return false;
    };

    const int slice_len = slice_end - slice_start;
    const int full_end2 = aligned32 ? (slice_start + (slice_len & ~(kChunk16 - 1))) : slice_start;
    if (full_end2 > slice_start) {
        const float* s_ptr = scores + tid * 8;
        uint8_v r0 = ld_global_na_ef_128b_v8_b32(s_ptr + slice_start);
        uint8_v r1 = ld_global_na_ef_128b_v8_b32(s_ptr + slice_start + kChunk8);
        const int pipe_end = full_end2 - kChunk16;
        for (int cb = slice_start; cb < pipe_end; cb += kChunk16) {
            if (eval_full_chunk(cb, r0)) {
                sweep_overflow = true;
                break;
            }
            r0 = ld_global_na_ef_128b_v8_b32(s_ptr + cb + kChunk16);
            if (eval_full_chunk(cb + kChunk8, r1)) {
                sweep_overflow = true;
                break;
            }
            r1 = ld_global_na_ef_128b_v8_b32(s_ptr + cb + kChunk16 + kChunk8);
        }
        if (!sweep_overflow) {
            if (eval_full_chunk(pipe_end, r0) || eval_full_chunk(pipe_end + kChunk8, r1)) {
                sweep_overflow = true;
            }
        }
    }

    if (!sweep_overflow) {
        for (int cb = full_end2; cb < slice_end; cb += kChunk8) {
            const int base_idx = cb + tid * 8;
            uint32_t gt_m = 0u;
            uint32_t eq_m = 0u;
            float fv[8];
            if (base_idx < slice_end) {
                topk_load_raw_vec8(scores, slice_end, base_idx, aligned32, aligned16, fv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (base_idx + i < slice_end) {
                        const float x = fv[i];
                        if (x > piv_f) gt_m |= (1u << i);
                        else if (x == piv_f) eq_m |= (1u << i);
                    }
                }
            }
            if (process_sweep_chunk(base_idx, fv, gt_m, eq_m)) {
                sweep_overflow = true;
                break;
            }
        }
    }

    // Reduce equal-to-pivot count and minimum index per warp before the CTA barrier.
    int w_eq_sum = my_eq_total;
    int w_eq_min = my_first_eq_idx;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w_eq_sum += __shfl_xor_sync(0xffffffffu, w_eq_sum, off);
        w_eq_min = min(w_eq_min, __shfl_xor_sync(0xffffffffu, w_eq_min, off));
    }
    if (lane == 0) {
        s_warp_eq_sum[warp] = w_eq_sum;
        s_warp_eq_min[warp] = w_eq_min;
    }
    __syncthreads();

    if (s_cta_ovf != 0) {
        pdl_trigger_launch();
        return;
    }

    const int local_gt = s_local_gt;
    const int local_eq = s_local_eq_buf;
    if (tid == 0) {
        int cta_eq_sum = 0;
        int cta_eq_min = vis;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            cta_eq_sum += s_warp_eq_sum[w];
            if (s_warp_eq_min[w] < cta_eq_min) cta_eq_min = s_warp_eq_min[w];
        }
        if (local_gt > 0) {
            const int gb = atomicAdd(&hdr[kSplitHdrGtCnt], local_gt);
            s_global_gt_base = gb;
            if (gb + local_gt > kQsaTopkSplitCandCap) {
                atomicExch(&hdr[kSplitHdrOverflow], 1);
                s_cta_ovf = 1;
            }
        }
        if (s_cta_ovf == 0) {
            if (local_eq > 0) {
                s_global_eq_base = atomicAdd(&hdr[kSplitHdrEqBufCnt], local_eq);
            }
            if (cta_eq_sum > 0) {
                atomicAdd(&hdr[kSplitHdrEqCnt], cta_eq_sum);
                atomicMin(&hdr[kSplitHdrEqFirstIdx], cta_eq_min);
            }
        }
    }
    __syncthreads();

    pdl_trigger_launch();
    if (s_cta_ovf == 0) {
        if (local_gt > 0) {
            const int g_base = s_global_gt_base;
            uint32_t* g_cand_key = g_qsa_topk_split_cand_key + q_idx * kQsaTopkSplitCandCap;
            int32_t* g_cand_idx = g_qsa_topk_split_cand_idx + q_idx * kQsaTopkSplitCandCap;
            for (int i = tid; i < local_gt; i += kThreads) {
                g_cand_key[g_base + i] = s_cand_key[i];
                g_cand_idx[g_base + i] = s_cand_idx[i];
            }
        }
        if (local_eq > 0) {
            const int ge_base = s_global_eq_base;
            if (ge_base + local_eq <= kQsaTopkSplitEqCap) {
                int32_t* g_eq_idx = g_qsa_topk_split_eq_idx + q_idx * kQsaTopkSplitEqCap;
                for (int i = tid; i < local_eq; i += kThreads) {
                    g_eq_idx[ge_base + i] = s_eq_idx[i];
                }
            }
        }
    }
}

// Stage 2: 1 CTA (1024 threads) per query finalizes the canonical strictly-ascending
// Top-512 output from the Stage 1 candidate/tie buffers, resets the header counters,
// and falls back to exact 3-pass radix selection if overflow/underflow/all-NaN occurred.
__global__ __launch_bounds__(1024, 1)
void qsa_topk512_split_finalize_kernel(QsaIndexParams p) {
    constexpr int kThreads = 1024;
    constexpr int kWarps = kThreads / 32;  // 32
    constexpr int kChunk8 = kThreads * 8;  // 8192
    constexpr int kFallbackCompCap = 2048;

    __shared__ __align__(16) uint32_t hist[2048];
    __shared__ uint32_t s_fb_key[kFallbackCompCap];
    __shared__ int32_t s_fb_idx[kFallbackCompCap];
    __shared__ int32_t out_smem[kQsaTopKBlocks];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int s_remaining;
    __shared__ int s_total_above;
    __shared__ int s_hit_cnt;
    __shared__ int s_done;
    __shared__ int s_gt_cnt;
    __shared__ int s_eq_cnt;
    __shared__ int s_gt_warp[2][kWarps];
    __shared__ int s_eq_warp[2][kWarps];
    __shared__ int s_scan_warp[kWarps];

    const int q_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (q_idx >= p.num_queries || q_idx >= kQsaTopkSplitMaxQueries) {
        pdl_trigger_launch();
        return;
    }

    if (tid == 0) {
        s_prefix_val = 0u;
        s_prefix_mask = 0u;
        s_remaining = kQsaTopKBlocks;
        s_total_above = 0;
        s_hit_cnt = 0;
        s_done = 0;
        s_gt_cnt = 0;
        s_eq_cnt = 0;
    }
    topk_clear_hist<kThreads>(hist, tid);

    const int vis = ld_global_ca_s32(&p.visible_blocks[q_idx]);
    int32_t* out = p.selected_blocks + static_cast<int64_t>(q_idx) * kQsaTopKBlocks;
    int32_t* hdr = g_qsa_topk_split_hdr + q_idx * kQsaTopkSplitHeaderStride;
    __syncthreads();

    pdl_wait_primary();

    const int mode = ld_global_ca_s32(&hdr[kSplitHdrMode]);
    if (mode == kQsaTopkSplitModeSmall || vis <= kQsaTopKBlocks) {
        pdl_trigger_launch();
        if (tid < kQsaTopKBlocks) {
            out[tid] = (tid < vis) ? tid : -1;
        }
        return;
    }

    const int gt_cnt = ld_global_ca_s32(&hdr[kSplitHdrGtCnt]);
    const int overflow = ld_global_ca_s32(&hdr[kSplitHdrOverflow]);

    auto reset_hdr_counters = [&]() {
        if (tid == 0) {
            hdr[kSplitHdrGtCnt] = 0;
            hdr[kSplitHdrEqCnt] = 0;
            hdr[kSplitHdrEqBufCnt] = 0;
            hdr[kSplitHdrOverflow] = 0;
        }
    };

    // Case 1 (common path): all Top-512 candidates are in g_cand_key/g_cand_idx[0..gt_cnt-1].
    // Hold up to 4096 keys directly in 4 registers per thread (1024 threads x 4 = 4096).
    if (mode == kQsaTopkSplitModeActive && overflow == 0 &&
        gt_cnt >= kQsaTopKBlocks && gt_cnt <= kQsaTopkSplitCandCap) {
        const uint32_t* g_cand_key = g_qsa_topk_split_cand_key + q_idx * kQsaTopkSplitCandCap;
        const int32_t* g_cand_idx = g_qsa_topk_split_cand_idx + q_idx * kQsaTopkSplitCandCap;
        uint32_t ck[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ci = k * kThreads + tid;
            ck[k] = (ci < gt_cnt)
                ? static_cast<uint32_t>(
                      ld_global_ca_s32(reinterpret_cast<const int32_t*>(&g_cand_key[ci])))
                : 0u;
        }

        for (int sp = 0; sp < 3; ++sp) {
            const uint32_t sshift = topk_pass_shift(sp);
            const uint32_t sbmask = topk_pass_bin_mask(sp);
            if (sp > 0) {
                topk_clear_hist<kThreads>(hist, tid);
                __syncthreads();
            }
            const uint32_t spval = s_prefix_val;
            const uint32_t spmask = s_prefix_mask;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int ci = k * kThreads + tid;
                const bool ok = (ci < gt_cnt) && ((sp == 0) || ((ck[k] & spmask) == spval));
                const uint32_t bin = ok ? ((ck[k] >> sshift) & sbmask) : 0u;
                topk_hist_accum_fast(hist, bin, ok, lane);
            }
            __syncthreads();
            topk_scan_hist<kWarps>(hist, warp, lane, sp, sshift, sbmask, s_scan_warp,
                                   s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                                   s_hit_cnt, s_done);
            if (s_done) break;
        }

        const uint32_t cutoff = s_prefix_val;
        const uint32_t cutoff_mask = s_prefix_mask;
        const int total_above = s_total_above;
        const int tie_needed = kQsaTopKBlocks - total_above;
        const int final_eq = s_hit_cnt;
        const unsigned int lane_lt = (1u << lane) - 1u;

        if (final_eq == tie_needed) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int ci = k * kThreads + tid;
                bool is_gt = false;
                bool is_eq = false;
                if (ci < gt_cnt) {
                    const uint32_t mk = ck[k] & cutoff_mask;
                    is_gt = (mk > cutoff);
                    is_eq = (mk == cutoff);
                }
                const unsigned int gm = __ballot_sync(0xffffffffu, is_gt);
                if (gm != 0u) {
                    int wb = 0;
                    if (lane == 0) wb = atomicAdd(&s_gt_cnt, __popc(gm));
                    wb = __shfl_sync(0xffffffffu, wb, 0);
                    if (is_gt) {
                        out_smem[wb + __popc(gm & lane_lt)] = ld_global_ca_s32(&g_cand_idx[ci]);
                    }
                }
                const unsigned int em = __ballot_sync(0xffffffffu, is_eq);
                if (em != 0u) {
                    int wb = 0;
                    if (lane == 0) wb = atomicAdd(&s_eq_cnt, __popc(em));
                    wb = __shfl_sync(0xffffffffu, wb, 0);
                    if (is_eq) {
                        out_smem[total_above + wb + __popc(em & lane_lt)] =
                            ld_global_ca_s32(&g_cand_idx[ci]);
                    }
                }
            }
            __syncthreads();
            reset_hdr_counters();
            pdl_trigger_launch();
            topk_bitonic_sort_asc_512_to_out<kThreads>(out_smem, out, tid);
            return;
        } else if (final_eq <= kQsaTopkSplitEqCap) {
            int32_t* tie_idx = reinterpret_cast<int32_t*>(hist);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int ci = k * kThreads + tid;
                bool is_gt = false;
                bool is_eq = false;
                if (ci < gt_cnt) {
                    const uint32_t mk = ck[k] & cutoff_mask;
                    is_gt = (mk > cutoff);
                    is_eq = (mk == cutoff);
                }
                const unsigned int gm = __ballot_sync(0xffffffffu, is_gt);
                if (gm != 0u) {
                    int wb = 0;
                    if (lane == 0) wb = atomicAdd(&s_gt_cnt, __popc(gm));
                    wb = __shfl_sync(0xffffffffu, wb, 0);
                    if (is_gt) {
                        out_smem[wb + __popc(gm & lane_lt)] = ld_global_ca_s32(&g_cand_idx[ci]);
                    }
                }
                const unsigned int em = __ballot_sync(0xffffffffu, is_eq);
                if (em != 0u) {
                    int wb = 0;
                    if (lane == 0) wb = atomicAdd(&s_eq_cnt, __popc(em));
                    wb = __shfl_sync(0xffffffffu, wb, 0);
                    if (is_eq) {
                        tie_idx[wb + __popc(em & lane_lt)] = ld_global_ca_s32(&g_cand_idx[ci]);
                    }
                }
            }
            const int pow2 = (final_eq <= 512) ? 512 : ((final_eq <= 1024) ? 1024 : 2048);
            for (int ci = tid; ci < pow2; ci += kThreads) {
                if (ci >= final_eq) tie_idx[ci] = 0x7FFFFFFF;
            }
            __syncthreads();
            topk_bitonic_sort_asc_pow2<kThreads>(tie_idx, pow2, tid);
            if (tid < tie_needed) {
                out_smem[total_above + tid] = tie_idx[tid];
            }
            __syncthreads();
            reset_hdr_counters();
            pdl_trigger_launch();
            topk_bitonic_sort_asc_512_to_out<kThreads>(out_smem, out, tid);
            return;
        }
    }

    const float* scores = p.logits_workspace + static_cast<int64_t>(q_idx) * p.logits_stride;
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(scores);
    const bool aligned32 = (s_addr & 31u) == 0u;
    const bool aligned16 = (s_addr & 15u) == 0u;

    // Case 2 (ties at exact 32-bit pivot): cutoff == piv.
    if (mode == kQsaTopkSplitModeActive && overflow == 0 && gt_cnt < kQsaTopKBlocks) {
        const int eq_cnt = ld_global_ca_s32(&hdr[kSplitHdrEqCnt]);
        if ((gt_cnt + eq_cnt) >= kQsaTopKBlocks) {
            const uint32_t piv = static_cast<uint32_t>(ld_global_ca_s32(&hdr[kSplitHdrPiv]));
            const int eq_buf_cnt = ld_global_ca_s32(&hdr[kSplitHdrEqBufCnt]);
            const int eq_first_idx = ld_global_ca_s32(&hdr[kSplitHdrEqFirstIdx]);
            const int32_t* g_cand_idx = g_qsa_topk_split_cand_idx + q_idx * kQsaTopkSplitCandCap;
            const int32_t* g_eq_idx = g_qsa_topk_split_eq_idx + q_idx * kQsaTopkSplitEqCap;
            if (tid < gt_cnt) {
                out_smem[tid] = ld_global_ca_s32(&g_cand_idx[tid]);
            }
            const int need_eq = kQsaTopKBlocks - gt_cnt;
            if (eq_cnt <= kQsaTopkSplitEqCap && eq_buf_cnt == eq_cnt) {
                // Fast path: every equal-to-pivot index was captured across Stage 1 CTAs.
                if (eq_cnt == need_eq) {
                    if (tid < need_eq) {
                        out_smem[gt_cnt + tid] = ld_global_ca_s32(&g_eq_idx[tid]);
                    }
                } else {
                    int32_t* eq_smem = reinterpret_cast<int32_t*>(hist);
                    const int pow2 = (eq_cnt <= 512) ? 512 : ((eq_cnt <= 1024) ? 1024 : 2048);
                    for (int ci = tid; ci < pow2; ci += kThreads) {
                        eq_smem[ci] = (ci < eq_cnt) ? ld_global_ca_s32(&g_eq_idx[ci]) : 0x7FFFFFFF;
                    }
                    __syncthreads();
                    topk_bitonic_sort_asc_pow2<kThreads>(eq_smem, pow2, tid);
                    if (tid < need_eq) {
                        out_smem[gt_cnt + tid] = eq_smem[tid];
                    }
                }
                __syncthreads();
                reset_hdr_counters();
                pdl_trigger_launch();
                topk_bitonic_sort_asc_512_to_out<kThreads>(out_smem, out, tid);
                return;
            }

            // Dense-tie path (>2048 equal elements or uncaptured ties): early-exit ascending scan
            // starting from the aligned chunk containing the minimum equal index.
            const float piv_f = ordered_u32_to_float_dev(piv);
            const int eq_start_chunk =
                (eq_first_idx > 0 && eq_first_idx < vis) ? (eq_first_idx & ~(kChunk8 - 1)) : 0;
            int cur_eq = 0;
            int buf = 0;
            for (int chunk_base = eq_start_chunk; chunk_base < vis && cur_eq < need_eq;
                 chunk_base += kChunk8) {
                const int base_idx = chunk_base + tid * 8;
                uint32_t eq_bits = 0u;
                if (base_idx < vis) {
                    float fv[8];
                    topk_load_raw_vec8(scores, vis, base_idx, aligned32, aligned16, fv);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (base_idx + i < vis && fv[i] == piv_f) {
                            eq_bits |= (1u << i);
                        }
                    }
                }
                int gt_off, eq_off, gt_chunk, eq_chunk;
                topk_warp_block_prefix<kWarps>(
                    0, __popc(eq_bits), warp, lane,
                    s_gt_warp[buf], s_eq_warp[buf],
                    gt_off, eq_off, gt_chunk, eq_chunk);
                int ep = cur_eq + eq_off;
                if (eq_bits != 0u && ep < need_eq) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (eq_bits & (1u << i)) {
                            if (ep < need_eq) out_smem[gt_cnt + ep] = base_idx + i;
                            ++ep;
                        }
                    }
                }
                cur_eq += eq_chunk;
                buf ^= 1;
            }
            __syncthreads();
            reset_hdr_counters();
            pdl_trigger_launch();
            topk_bitonic_sort_asc_512_to_out<kThreads>(out_smem, out, tid);
            return;
        }
    }

    // Case 3 (exact fallback for overflow, underflow, all-NaN, small runtime vis, or >2048
    // ties strictly above piv): exact 3-pass radix selection directly on scores[].
    __syncthreads();
    if (tid == 0) {
        s_prefix_val = 0u;
        s_prefix_mask = 0u;
        s_remaining = kQsaTopKBlocks;
        s_total_above = 0;
        s_hit_cnt = vis;
        s_done = 0;
        s_gt_cnt = 0;
        s_eq_cnt = 0;
    }
    reset_hdr_counters();
    __syncthreads();

    int cur_pass = 0;
    bool compacted = false;
    for (; cur_pass < 3; ++cur_pass) {
        const uint32_t shift = topk_pass_shift(cur_pass);
        const uint32_t bmask = topk_pass_bin_mask(cur_pass);
        topk_clear_hist<kThreads>(hist, tid);
        __syncthreads();

        const uint32_t pval = s_prefix_val;
        const uint32_t pmask = s_prefix_mask;
        uint32_t zero_cnt = 0u;
        for (int chunk_base = 0; chunk_base < vis; chunk_base += kChunk8) {
            const int base_idx = chunk_base + tid * 8;
            uint32_t kv[8];
            if (base_idx < vis) {
                topk_load_vec8(scores, vis, base_idx, aligned32, aligned16, kv);
            }
            if (cur_pass == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool valid = (base_idx + i < vis);
                    const bool is_zero = valid && (kv[i] == 0x80000000u);
                    if (is_zero) ++zero_cnt;
                    const bool ok = valid && !is_zero;
                    const uint32_t bin = ok ? (kv[i] >> 21) : 0u;
                    topk_hist_accum_fast(hist, bin, ok, lane);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool ok = (base_idx + i < vis) && ((kv[i] & pmask) == pval);
                    const uint32_t bin = ok ? ((kv[i] >> shift) & bmask) : 0u;
                    topk_hist_accum_fast(hist, bin, ok, lane);
                }
            }
        }
        if (cur_pass == 0) {
            topk_flush_zeros_pass0(hist, lane, zero_cnt);
        }
        __syncthreads();

        topk_scan_hist<kWarps>(hist, warp, lane, cur_pass, shift, bmask, s_scan_warp,
                               s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                               s_hit_cnt, s_done);

        if (s_done) break;
        if (s_hit_cnt <= kFallbackCompCap) {
            compacted = true;
            break;
        }
    }

    if (compacted) {
        const uint32_t pval_c = s_prefix_val;
        const uint32_t pmask_c = s_prefix_mask;
        const int nxt_pass = cur_pass + 1;
        const uint32_t nxt_shift = topk_pass_shift(nxt_pass);
        const uint32_t nxt_bmask = topk_pass_bin_mask(nxt_pass);
        const int cand_cnt = s_hit_cnt;

        topk_clear_hist<kThreads>(hist, tid);
        __syncthreads();

        for (int chunk_base = 0; chunk_base < vis; chunk_base += kChunk8) {
            const int base_idx = chunk_base + tid * 8;
            if (base_idx < vis) {
                uint32_t kv[8];
                topk_load_vec8(scores, vis, base_idx, aligned32, aligned16, kv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int idx = base_idx + i;
                    if (idx < vis) {
                        const uint32_t k = kv[i];
                        const uint32_t mk = k & pmask_c;
                        if (mk > pval_c) {
                            out_smem[atomicAdd(&s_gt_cnt, 1)] = idx;
                        } else if (mk == pval_c) {
                            const int ep = atomicAdd(&s_eq_cnt, 1);
                            s_fb_key[ep] = k;
                            s_fb_idx[ep] = idx;
                            atomicAdd(&hist[(k >> nxt_shift) & nxt_bmask], 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();

        for (int sp = nxt_pass; sp < 3; ++sp) {
            const uint32_t sshift = topk_pass_shift(sp);
            const uint32_t sbmask = topk_pass_bin_mask(sp);
            if (sp > nxt_pass) {
                topk_clear_hist<kThreads>(hist, tid);
                __syncthreads();
                const uint32_t spval = s_prefix_val;
                const uint32_t spmask = s_prefix_mask;
                for (int ci = tid; ci < cand_cnt; ci += kThreads) {
                    const uint32_t ck = s_fb_key[ci];
                    if ((ck & spmask) == spval) {
                        atomicAdd(&hist[(ck >> sshift) & sbmask], 1u);
                    }
                }
                __syncthreads();
            }
            topk_scan_hist<kWarps>(hist, warp, lane, sp, sshift, sbmask, s_scan_warp,
                                   s_prefix_val, s_prefix_mask, s_remaining, s_total_above,
                                   s_hit_cnt, s_done);
            if (s_done) break;
        }

        const uint32_t cutoff = s_prefix_val;
        const uint32_t cutoff_mask = s_prefix_mask;
        const int total_above = s_total_above;
        const int tie_needed = kQsaTopKBlocks - total_above;
        const int final_eq = s_hit_cnt;

        if (final_eq == tie_needed) {
            if (tid == 0) s_eq_cnt = 0;
            __syncthreads();
            for (int ci = tid; ci < cand_cnt; ci += kThreads) {
                const uint32_t mk = s_fb_key[ci] & cutoff_mask;
                const int32_t orig = s_fb_idx[ci];
                if (mk > cutoff) {
                    out_smem[atomicAdd(&s_gt_cnt, 1)] = orig;
                } else if (mk == cutoff) {
                    out_smem[total_above + atomicAdd(&s_eq_cnt, 1)] = orig;
                }
            }
        } else {
            const int pow2 = (cand_cnt <= 512) ? 512 : ((cand_cnt <= 1024) ? 1024 : 2048);
            for (int ci = tid; ci < pow2; ci += kThreads) {
                if (ci < cand_cnt) {
                    const uint32_t mk = s_fb_key[ci] & cutoff_mask;
                    const int32_t orig = s_fb_idx[ci];
                    if (mk > cutoff) {
                        out_smem[atomicAdd(&s_gt_cnt, 1)] = orig;
                        s_fb_idx[ci] = 0x7FFFFFFF;
                    } else if (mk != cutoff) {
                        s_fb_idx[ci] = 0x7FFFFFFF;
                    }
                } else {
                    s_fb_idx[ci] = 0x7FFFFFFF;
                }
            }
            __syncthreads();
            topk_bitonic_sort_asc_pow2<kThreads>(s_fb_idx, pow2, tid);
            if (tid < tie_needed) {
                out_smem[total_above + tid] = s_fb_idx[tid];
            }
        }
        __syncthreads();
        pdl_trigger_launch();
        topk_bitonic_sort_asc_512_to_out<kThreads>(out_smem, out, tid);
        return;
    }

    const uint32_t cutoff = s_prefix_val;
    const uint32_t cutoff_mask = s_prefix_mask;
    const int total_above = s_total_above;
    const int tie_needed = kQsaTopKBlocks - total_above;
    int cur_gt = 0;
    int cur_eq = 0;
    int buf = 0;

    pdl_trigger_launch();
    for (int chunk_base = 0; chunk_base < vis; chunk_base += kChunk8) {
        const int base_idx = chunk_base + tid * 8;
        uint32_t kv[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (base_idx < vis) {
            topk_load_vec8(scores, vis, base_idx, aligned32, aligned16, kv);
        }
        topk_emit_vec8_canonical<kWarps>(
            base_idx, vis, warp, lane, kv, cutoff, cutoff_mask, tie_needed,
            cur_gt, cur_eq, s_gt_warp[buf], s_eq_warp[buf], out);
        buf ^= 1;
        if (cur_gt >= total_above && cur_eq >= tie_needed) {
            break;
        }
    }
}

// ============================================================================
// 3a. FlashDecoding Split-K 归约核函数（正常缓存的 256 位一致性读取，不使用强同步访存）
// ============================================================================
// 面向 split_k == 2（B=32、B=64 解码）的专用单线程束归约核函数：
// 消除动态循环展开膨胀（寄存器 75 -> <=40，全局读取指令 74 -> 5），在等待前序核函数完成前预取 gate，
// 安全处理空分片而不读取未初始化的 partial_acc，并触发后续核函数提前启动。
__global__ __launch_bounds__(32, 16)
void qsa_sparse_attn_decode_reduce_sk2_kernel(QsaAttnParams p) {
    const int q_idx = blockIdx.x;
    const int qh = blockIdx.y;
    const int lane = threadIdx.x;
    if (q_idx >= p.num_queries || qh >= kQsaNumQHeads) { pdl_trigger_launch(); return; }

    const int64_t base_ml = (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * 2;
    const int d0 = lane * 8;
    const BF16* g_row = reinterpret_cast<const BF16*>(p.gate) +
                        (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * kQsaHeadDim;
    BF16* out_row = reinterpret_cast<BF16*>(p.out) +
                    (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * kQsaHeadDim;

    const uint64_t pol_ef = l2_evict_first_policy();
    const uint4 g_u4 = ld_global_na_ef_u4(g_row + d0, pol_ef);
    pdl_wait_primary();

    // base_ml is strictly even -> 8-byte aligned float2 loads for (l0, l1) and (m0, m1).
    const float2 lv = ld_global_en_f2(&p.partial_l[base_ml]);
    const float2 mv = ld_global_en_f2(&p.partial_m[base_ml]);
    const bool v0 = (lv.x > 0.0f);
    const bool v1 = (lv.y > 0.0f);

    float l_global = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (v0 && v1) {
        // 连续发出两次 256 位 partial_acc 读取以重叠延迟，并用 1 次以 2 为底指数 + 8 次乘加完成归约。
        const f32x8 a0 = ld_global_en_f8(p.partial_acc + (base_ml + 0) * kQsaHeadDim + d0);
        const f32x8 a1 = ld_global_en_f8(p.partial_acc + (base_ml + 1) * kQsaHeadDim + d0);
        if (mv.x >= mv.y) {
            const float w = ex2_approx_ftz_f32(mv.y - mv.x);
            l_global = fmaf(lv.y, w, lv.x);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(a1.x[i], w, a0.x[i]);
        } else {
            const float w = ex2_approx_ftz_f32(mv.x - mv.y);
            l_global = fmaf(lv.x, w, lv.y);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(a0.x[i], w, a1.x[i]);
        }
    } else if (v0) {
        l_global = lv.x;
        const f32x8 a0 = ld_global_en_f8(p.partial_acc + (base_ml + 0) * kQsaHeadDim + d0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = a0.x[i];
    } else if (v1) {
        l_global = lv.y;
        const f32x8 a1 = ld_global_en_f8(p.partial_acc + (base_ml + 1) * kQsaHeadDim + d0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = a1.x[i];
    }

    const BF16* bg = reinterpret_cast<const BF16*>(&g_u4);
    const float inv_l = (l_global > 0.0f) ? fast_rcp_pos_f32(l_global) : 0.0f;
    uint4 out_u4;
    BF16* bo = reinterpret_cast<BF16*>(&out_u4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float norm = bf16_round_dev(acc[i] * inv_l);
        const float sig = sigmoid_dev(__bfloat162float(bg[i]));
        bo[i] = __float2bfloat16_rn(norm * sig);
    }
    pdl_trigger_launch();
    *reinterpret_cast<uint4*>(out_row + d0) = out_u4;
}

template <int kWarps>
__global__ __launch_bounds__(kWarps * 32)
void qsa_sparse_attn_decode_reduce_kernel(QsaAttnParams p) {
    const int q_idx = blockIdx.x;
    const int qh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (q_idx >= p.num_queries || qh >= kQsaNumQHeads) { pdl_trigger_launch(); return; }

    const int split_k = p.split_k;
    const int64_t base_ml = (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * split_k;
    const int d0 = lane * 8;
    const BF16* g_row = reinterpret_cast<const BF16*>(p.gate) +
                        (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * kQsaHeadDim;
    BF16* out_row = reinterpret_cast<BF16*>(p.out) +
                    (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * kQsaHeadDim;

    if constexpr (kWarps == 1) {
        // Prefetch p.gate (not written by tc_1q) before waiting on primary split-K completion.
        const uint4 g_u4 = ld_global_ca_u4(reinterpret_cast<const uint4*>(g_row + d0));
        pdl_wait_primary();

        float m_local = -INFINITY;
        for (int s = lane; s < split_k; s += 32) {
            if (ld_global_ca_f32(&p.partial_l[base_ml + s]) > 0.0f) {
                m_local = fmaxf(m_local, ld_global_ca_f32(&p.partial_m[base_ml + s]));
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, offset));
        }
        const float m_global = m_local;

        float l_global = 0.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (m_global > -INFINITY) {
            for (int s = 0; s < split_k; ++s) {
                const float ls = ld_global_ca_f32(&p.partial_l[base_ml + s]);
                if (ls <= 0.0f) continue;
                const float ms = ld_global_ca_f32(&p.partial_m[base_ml + s]);
                const float w = ex2_approx_ftz_f32(ms - m_global);
                l_global += ls * w;
                const f32x8 v = ld_global_en_f8(p.partial_acc + (base_ml + s) * kQsaHeadDim + d0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = fmaf(v.x[i], w, acc[i]);
                }
            }
        }

        const BF16* bg = reinterpret_cast<const BF16*>(&g_u4);
        const float inv_l = (l_global > 0.0f) ? fast_rcp_pos_f32(l_global) : 0.0f;
        uint4 out_u4;
        BF16* bo = reinterpret_cast<BF16*>(&out_u4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float norm = bf16_round_dev(acc[i] * inv_l);
            const float sig = sigmoid_dev(__bfloat162float(bg[i]));
            bo[i] = __float2bfloat16_rn(norm * sig);
        }
        pdl_trigger_launch();
        *reinterpret_cast<uint4*>(out_row + d0) = out_u4;
    } else {
        __shared__ float s_m[kWarps];
        __shared__ float s_l[kWarps];
        __shared__ __align__(32) float s_acc[kWarps][kQsaHeadDim];

        uint4 g_u4 = make_uint4(0u, 0u, 0u, 0u);
        if (warp == 0) {
            g_u4 = ld_global_ca_u4(reinterpret_cast<const uint4*>(g_row + d0));
        }
        pdl_wait_primary();

        float m_local = -INFINITY;
        for (int s = threadIdx.x; s < split_k; s += kWarps * 32) {
            if (ld_global_ca_f32(&p.partial_l[base_ml + s]) > 0.0f) {
                m_local = fmaxf(m_local, ld_global_ca_f32(&p.partial_m[base_ml + s]));
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, offset));
        }
        if (lane == 0) s_m[warp] = m_local;
        __syncthreads();

        float m_global = s_m[0];
        #pragma unroll
        for (int w = 1; w < kWarps; ++w) {
            m_global = fmaxf(m_global, s_m[w]);
        }

        float l_part = 0.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (m_global > -INFINITY) {
            for (int s = warp; s < split_k; s += kWarps) {
                const float ls = ld_global_ca_f32(&p.partial_l[base_ml + s]);
                if (ls <= 0.0f) continue;
                const float ms = ld_global_ca_f32(&p.partial_m[base_ml + s]);
                const float w = ex2_approx_ftz_f32(ms - m_global);
                l_part += ls * w;
                const f32x8 v = ld_global_en_f8(p.partial_acc + (base_ml + s) * kQsaHeadDim + d0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = fmaf(v.x[i], w, acc[i]);
                }
            }
        }
        if (lane == 0) s_l[warp] = l_part;
        *reinterpret_cast<float4*>(&s_acc[warp][d0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(&s_acc[warp][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        __syncthreads();
        pdl_trigger_launch();

        if (warp == 0) {
            float l_global = s_l[0];
            #pragma unroll
            for (int w = 1; w < kWarps; ++w) {
                l_global += s_l[w];
                const float4 aw0 = *reinterpret_cast<const float4*>(&s_acc[w][d0]);
                const float4 aw1 = *reinterpret_cast<const float4*>(&s_acc[w][d0 + 4]);
                acc[0] += aw0.x; acc[1] += aw0.y; acc[2] += aw0.z; acc[3] += aw0.w;
                acc[4] += aw1.x; acc[5] += aw1.y; acc[6] += aw1.z; acc[7] += aw1.w;
            }
            const BF16* bg = reinterpret_cast<const BF16*>(&g_u4);
            const float inv_l = (l_global > 0.0f) ? fast_rcp_pos_f32(l_global) : 0.0f;
            uint4 out_u4;
            BF16* bo = reinterpret_cast<BF16*>(&out_u4);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float norm = bf16_round_dev(acc[i] * inv_l);
                const float sig = sigmoid_dev(__bfloat162float(bg[i]));
                bo[i] = __float2bfloat16_rn(norm * sig);
            }
            *reinterpret_cast<uint4*>(out_row + d0) = out_u4;
        }
    }
}

// D-split FlashDecoding reduce kernel for low-M decode (M=1..5):
// 将 kQsaHeadDim (256) 拆分到 kDSplits 个线程块（2、4 或 8），使 SM120 在一轮调度内启动 96..160 个线程块，
// 并借助 SM120 提前启动机制预取 gate，在每个线程块内单趟缓存 softmax 权重。
template <int kWarps, int kDSplits, bool kEarlyTrigger = false>
__global__ __launch_bounds__(kWarps * 32)
void qsa_sparse_attn_decode_reduce_dsplit_kernel(QsaAttnParams p) {
    constexpr int kElemsPerLane = kQsaHeadDim / (32 * kDSplits);  // 1, 2, or 4
    constexpr int kDimsPerCta = kQsaHeadDim / kDSplits;           // 32, 64, or 128
    constexpr int kMaxCachedSk = 128;

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_pm[kMaxCachedSk];
    __shared__ float s_pl[kMaxCachedSk];
    __shared__ __align__(32) float s_acc[kWarps][kDimsPerCta];

    const int q_idx = blockIdx.x;
    const int qh = blockIdx.y;
    const int d_blk = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (q_idx >= p.num_queries || qh >= kQsaNumQHeads) { pdl_trigger_launch(); return; }

    const int split_k = p.split_k;
    const int64_t base_ml = (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * split_k;
    const int d_off = d_blk * kDimsPerCta + lane * kElemsPerLane;
    const BF16* g_row = reinterpret_cast<const BF16*>(p.gate) +
                        (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * kQsaHeadDim + d_off;
    BF16* out_row = reinterpret_cast<BF16*>(p.out) +
                    (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * kQsaHeadDim + d_off;

    // Prefetch p.gate (not written by tc_1q) before waiting on primary split-K completion.
    uint2 g2_pref = make_uint2(0u, 0u);
    uint32_t g1_pref = 0u;
    uint16_t g0_pref = 0u;
    if (warp == 0) {
        if constexpr (kElemsPerLane == 4) {
            g2_pref = ld_global_ca_u2(reinterpret_cast<const uint2*>(g_row));
        } else if constexpr (kElemsPerLane == 2) {
            const uint32_t* gp = reinterpret_cast<const uint32_t*>(g_row);
            asm volatile("ld.global.L1::evict_normal.u32 %0, [%1];" : "=r"(g1_pref) : "l"(gp));
        } else {
            g0_pref = ld_global_ca_u16(g_row);
        }
    }
    pdl_wait_primary();
    // The projection may fetch immutable weights now. Activation reads
    // remain behind its grid dependency until all partials are merged.
    if constexpr (kEarlyTrigger) pdl_trigger_launch();

    const bool use_cache = (split_k <= kMaxCachedSk);
    float m_local = -INFINITY;
    for (int s = threadIdx.x; s < split_k; s += kWarps * 32) {
        const float ls = ld_global_ca_f32(&p.partial_l[base_ml + s]);
        float ms = -INFINITY;
        if (ls > 0.0f) {
            ms = ld_global_ca_f32(&p.partial_m[base_ml + s]);
            m_local = fmaxf(m_local, ms);
        }
        if (use_cache) {
            s_pl[s] = ls;
            s_pm[s] = ms;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, off));
    }
    if (lane == 0) s_m[warp] = m_local;
    __syncthreads();

    float m_global = s_m[0];
    #pragma unroll
    for (int w = 1; w < kWarps; ++w) {
        m_global = fmaxf(m_global, s_m[w]);
    }

    float l_part = 0.0f;
    float acc[kElemsPerLane];
    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) acc[i] = 0.0f;

    if (m_global > -INFINITY) {
        for (int s = warp; s < split_k; s += kWarps) {
            const float ls = use_cache ? s_pl[s] : ld_global_ca_f32(&p.partial_l[base_ml + s]);
            if (ls <= 0.0f) continue;
            const float ms = use_cache ? s_pm[s] : ld_global_ca_f32(&p.partial_m[base_ml + s]);
            const float w = ex2_approx_ftz_f32(ms - m_global);
            l_part = fmaf(ls, w, l_part);
            const float* src = p.partial_acc + (base_ml + s) * kQsaHeadDim + d_off;
            if constexpr (kElemsPerLane == 4) {
                const float4 v = ld_global_en_f4(src);
                acc[0] = fmaf(v.x, w, acc[0]);
                acc[1] = fmaf(v.y, w, acc[1]);
                acc[2] = fmaf(v.z, w, acc[2]);
                acc[3] = fmaf(v.w, w, acc[3]);
            } else if constexpr (kElemsPerLane == 2) {
                const float2 v = ld_global_en_f2(src);
                acc[0] = fmaf(v.x, w, acc[0]);
                acc[1] = fmaf(v.y, w, acc[1]);
            } else {
                acc[0] = fmaf(ld_global_ca_f32(src), w, acc[0]);
            }
        }
    }
    if (lane == 0) s_l[warp] = l_part;

    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        s_acc[warp][lane * kElemsPerLane + i] = acc[i];
    }
    __syncthreads();
    if constexpr (!kEarlyTrigger) pdl_trigger_launch();

    if (warp == 0) {
        float l_global = s_l[0];
        #pragma unroll
        for (int w = 1; w < kWarps; ++w) {
            l_global += s_l[w];
            #pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) {
                acc[i] += s_acc[w][lane * kElemsPerLane + i];
            }
        }
        const float inv_l = (l_global > 0.0f) ? fast_rcp_pos_f32(l_global) : 0.0f;
        if constexpr (kElemsPerLane == 4) {
            const BF16* bg = reinterpret_cast<const BF16*>(&g2_pref);
            uint2 o2;
            BF16* bo = reinterpret_cast<BF16*>(&o2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                bo[i] = __float2bfloat16_rn(
                    bf16_round_dev(acc[i] * inv_l) * sigmoid_dev(__bfloat162float(bg[i])));
            }
            *reinterpret_cast<uint2*>(out_row) = o2;
        } else if constexpr (kElemsPerLane == 2) {
            const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&g1_pref);
            const float2 gf = __bfloat1622float2(g2);
            *reinterpret_cast<__nv_bfloat162*>(out_row) = __floats2bfloat162_rn(
                bf16_round_dev(acc[0] * inv_l) * sigmoid_dev(gf.x),
                bf16_round_dev(acc[1] * inv_l) * sigmoid_dev(gf.y));
        } else {
            const BF16 gb = *reinterpret_cast<const BF16*>(&g0_pref);
            out_row[0] = __float2bfloat16_rn(
                bf16_round_dev(acc[0] * inv_l) * sigmoid_dev(__bfloat162float(gb)));
        }
    }
}

__device__ __forceinline__ uint32_t e4m3fn_to_bf16x2_u32_dev(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    __nv_bfloat162 s = __float2bfloat162_rn(__half2float(__half(hr)));
    return *reinterpret_cast<const uint32_t*>(&s);
}

// Fast bit-exact NVFP4 E2M1x8 -> BF16x8 dequant (compile-time fast-scale specialization).
// When kFastScale==true (guaranteed by warp-uniform __all_sync((sf_b & 0x7F) < 0x48), i.e. |sf| < 4.0),
// sf2_u already holds (sf * 2^126) with zero overflow/underflow, halving mul.rn.bf16x2 from 8 -> 4.
// Bit-identical across all 16 E2M1 x 256 E4M3FN codes (incl. +-0, subnormals, NaN scales).
__device__ __forceinline__ void unpack_nvfp4_u32_raw(
    uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    auto make_pair = [](uint32_t m_raw, uint32_t s_raw) -> uint32_t {
        uint32_t m, p;
        asm("lop3.b32 %0, %1, 0x01C001C0, 0, 0xC0;" : "=r"(m) : "r"(m_raw));
        asm("lop3.b32 %0, %1, %2, 0x80008000, 0xF8;" : "=r"(p) : "r"(m), "r"(s_raw));
        return p;
    };
    const uint32_t p04 = make_pair(w << 6, w << 12);
    const uint32_t p15 = make_pair(w << 2, w << 8);
    const uint32_t p26 = make_pair(w >> 2, w << 4);
    const uint32_t p37 = make_pair(w >> 6, w);

    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r0) : "r"(p04), "r"(p15));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r1) : "r"(p26), "r"(p37));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(r2) : "r"(p04), "r"(p15));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(r3) : "r"(p26), "r"(p37));
}

__device__ __forceinline__ void unpack_nvfp4_u32_perm_raw(
    uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    // Outputs BF16x2 pairs in [0,4], [1,5], [2,6], [3,7] order (zero PRMT instructions!).
    auto make_pair = [](uint32_t m_raw, uint32_t s_raw) -> uint32_t {
        uint32_t m, p;
        asm("lop3.b32 %0, %1, 0x01C001C0, 0, 0xC0;" : "=r"(m) : "r"(m_raw));
        asm("lop3.b32 %0, %1, %2, 0x80008000, 0xF8;" : "=r"(p) : "r"(m), "r"(s_raw));
        return p;
    };
    r0 = make_pair(w << 6, w << 12);
    r1 = make_pair(w << 2, w << 8);
    r2 = make_pair(w >> 2, w << 4);
    r3 = make_pair(w >> 6, w);
}

__device__ __forceinline__ uint4 perm_bf16x8_for_nvfp4(uint4 v) {
    return make_uint4(
        __byte_perm(v.x, v.z, 0x5410u),
        __byte_perm(v.x, v.z, 0x7632u),
        __byte_perm(v.y, v.w, 0x5410u),
        __byte_perm(v.y, v.w, 0x7632u));
}

template <bool kFastScale, bool kPermuted = false>
__device__ __forceinline__ uint4 dequant_nvfp4_u32_to_bf16_u4_t(uint32_t w, uint32_t sf2_u) {
    constexpr uint32_t kBias = 0x7E807E80u;  // 2^126 in BF16x2
    uint32_t r0, r1, r2, r3;
    if constexpr (kPermuted) {
        unpack_nvfp4_u32_perm_raw(w, r0, r1, r2, r3);
    } else {
        unpack_nvfp4_u32_raw(w, r0, r1, r2, r3);
    }
    if constexpr (!kFastScale) {
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r0) : "r"(r0), "r"(kBias));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r1) : "r"(r1), "r"(kBias));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r2) : "r"(r2), "r"(kBias));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r3) : "r"(r3), "r"(kBias));
    }
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r0) : "r"(r0), "r"(sf2_u));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r1) : "r"(r1), "r"(sf2_u));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r2) : "r"(r2), "r"(sf2_u));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r3) : "r"(r3), "r"(sf2_u));
    return make_uint4(r0, r1, r2, r3);
}

template <bool kPermuted = false>
__device__ __forceinline__ void dequant_nvfp4_u2_to_smem(
    uint2 pk, uint8_t sf_b, uint4* dst) {
    constexpr uint32_t kBias = 0x7E807E80u;
    const bool fast_scale = __all_sync(0xffffffffu, (sf_b & 0x7Fu) < 0x48u);
    uint32_t sf2_u = e4m3fn_to_bf16x2_u32_dev(sf_b);
    if (fast_scale) {
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(sf2_u) : "r"(sf2_u), "r"(kBias));
        dst[0] = dequant_nvfp4_u32_to_bf16_u4_t<true, kPermuted>(pk.x, sf2_u);
        dst[1] = dequant_nvfp4_u32_to_bf16_u4_t<true, kPermuted>(pk.y, sf2_u);
    } else {
        dst[0] = dequant_nvfp4_u32_to_bf16_u4_t<false, kPermuted>(pk.x, sf2_u);
        dst[1] = dequant_nvfp4_u32_to_bf16_u4_t<false, kPermuted>(pk.y, sf2_u);
    }
}

// 128-bit (32-element = 2 NVFP4 groups) permuted dequant for 128T (8 threads/row) kernels.
__device__ __forceinline__ void dequant_nvfp4_u4_to_smem_perm(
    uint4 pk, uint16_t sf16, uint4* dst) {
    constexpr uint32_t kBias = 0x7E807E80u;
    const uint8_t s0 = static_cast<uint8_t>(sf16 & 0xFFu);
    const uint8_t s1 = static_cast<uint8_t>(sf16 >> 8);
    const bool fast_scale = __all_sync(0xffffffffu, ((s0 & 0x7Fu) < 0x48u) && ((s1 & 0x7Fu) < 0x48u));
    uint32_t sf0_u = e4m3fn_to_bf16x2_u32_dev(s0);
    uint32_t sf1_u = e4m3fn_to_bf16x2_u32_dev(s1);
    if (fast_scale) {
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(sf0_u) : "r"(sf0_u), "r"(kBias));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(sf1_u) : "r"(sf1_u), "r"(kBias));
        dst[0] = dequant_nvfp4_u32_to_bf16_u4_t<true, true>(pk.x, sf0_u);
        dst[1] = dequant_nvfp4_u32_to_bf16_u4_t<true, true>(pk.y, sf0_u);
        dst[2] = dequant_nvfp4_u32_to_bf16_u4_t<true, true>(pk.z, sf1_u);
        dst[3] = dequant_nvfp4_u32_to_bf16_u4_t<true, true>(pk.w, sf1_u);
    } else {
        dst[0] = dequant_nvfp4_u32_to_bf16_u4_t<false, true>(pk.x, sf0_u);
        dst[1] = dequant_nvfp4_u32_to_bf16_u4_t<false, true>(pk.y, sf0_u);
        dst[2] = dequant_nvfp4_u32_to_bf16_u4_t<false, true>(pk.z, sf1_u);
        dst[3] = dequant_nvfp4_u32_to_bf16_u4_t<false, true>(pk.w, sf1_u);
    }
}

__device__ __forceinline__ bool smem_bsearch_sorted_i32(const int32_t* arr, int n, int target) {
    if (n <= 0) return false;
    int lo = 0;
    int hi = n;
    #pragma unroll
    for (int it = 0; it < 10; ++it) {
        const int mid = (lo + hi) >> 1;
        const bool less = (mid < n) && (arr[mid] < target);
        lo = less ? (mid + 1) : lo;
        hi = less ? hi : mid;
    }
    return (lo < n) && (arr[lo] == target);
}

// Resolve logical block ID -> physical block index (pp * 528 + po_blk), or -1 if invalid/OOB.
__device__ __forceinline__ int resolve_phys_block(
    int bid, int vis, const int32_t* seq_table, int max_pages, int num_pages) {
    if (bid < 0 || bid >= vis) return -1;
    const int lp = bid / kQsaBlocksPerPage;
    if (lp < 0 || lp >= max_pages) return -1;
    const int pp = ld_global_ca_s32(&seq_table[lp]);
    if (pp < 0 || pp >= num_pages) return -1;
    return pp * kQsaBlocksPerPage + (bid % kQsaBlocksPerPage);
}

// ============================================================================
// 3b. SM120 BF16 张量核心单查询稀疏注意力（支持 Split-K 解码）
//     - 物理块表预解析并存入共享内存（热点循环内无除 528 / 取模 528，也无 seq_table 间接寻址）
//     - 直接使用一致性 L1+L2 缓存全局读取 + 无分支反量化
//     - smem_K 与 smem_V 分开存放（23.7 KB -> 每 SM 驻留 4 个线程块，寄存器 <= 64，每分片 3 次同步）
// ============================================================================
template <bool kUseSplitK, bool kIdentitySelected = false>
__global__ __launch_bounds__(256, 4)
void qsa_sparse_attn_tc_1q_kernel(QsaAttnParams p) {
    static_assert(kQsaTopKBlocks <= kQsaBlocksPerPage,
                  "Identity selected_blocks [0..511] must lie within logical page 0");
    constexpr int kTileBlocks = 4;
    constexpr int kTileTokens = kTileBlocks * kQsaCompressRatio;  // 16
    constexpr int kKvStride = 264;
    constexpr int kPStride = 24;
    constexpr float kLog2E = 1.4426950408889634f;

    __shared__ union {
        __align__(16) BF16 q[kQsaGqaGroup][kKvStride];
        __align__(16) float s_partial[8][kTileTokens][kQsaGqaGroup];
    } smem_qs;
    __shared__ __align__(16) BF16 smem_K[kTileTokens][kKvStride];
    __shared__ __align__(16) BF16 smem_V[kTileTokens][kKvStride];
    __shared__ __align__(16) BF16 smem_P[kQsaGqaGroup][kPStride];
    __shared__ __align__(16) uint32_t smem_u[kIdentitySelected ? 1 : (kQsaTopKBlocks + 4)];  // (phys_blk << 1) | valid
    __shared__ float smem_l[kQsaGqaGroup];
    __shared__ float smem_m[kQsaGqaGroup];
    __shared__ float smem_alpha[kQsaGqaGroup];
    __shared__ __align__(16) uint8_t smem_valid[kTileTokens];

    const int q_idx = blockIdx.x;
    const int kvh = blockIdx.y;
    const int split_id = kUseSplitK ? static_cast<int>(blockIdx.z) : 0;
    const int split_k = kUseSplitK ? p.split_k : 1;
    if (q_idx >= p.num_queries) { pdl_trigger_launch(); return; }

    const int seq = ld_global_ca_s32(&p.seq_ids[q_idx]);
    const int pos = ld_global_ca_s32(&p.positions[q_idx]);
    if (seq < 0 || seq >= p.num_seqs || pos < 0 || pos >= kQsaMaxContext) { pdl_trigger_launch(); return; }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int seq_len = pos + 1;
    const int visible = seq_len / kQsaCompressRatio;
    const int chosen = visible < kQsaTopKBlocks ? visible : kQsaTopKBlocks;
    const int tail = seq_len % kQsaCompressRatio;
    const float q_scale = p.sm_scale * kLog2E;

    const int blocks_per_split = kUseSplitK ? ((chosen + split_k - 1) / split_k) : chosen;
    const int b_start = kUseSplitK ? (split_id * blocks_per_split) : 0;
    const int b_end = kUseSplitK ? min(b_start + blocks_per_split, chosen) : chosen;
    const int split_blocks = (b_end > b_start) ? (b_end - b_start) : 0;
    const bool do_tail = (!kUseSplitK || split_id == split_k - 1) && (tail > 0);
    const int num_main_tiles = (split_blocks + kTileBlocks - 1) / kTileBlocks;
    const int num_total_tiles = num_main_tiles + (do_tail ? 1 : 0);

    // 空分片快速退出（跳过 Q 读取、矩阵加载、共享内存转置与 8 KiB 清零写回）。
    if constexpr (kUseSplitK) {
        if (num_total_tiles == 0) {
            pdl_wait_primary();
            pdl_trigger_launch();
            if (tid < kQsaGqaGroup) {
                const int qh = kvh * kQsaGqaGroup + tid;
                const int64_t ml_idx =
                    (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * split_k + split_id;
                p.partial_m[ml_idx] = -INFINITY;
                p.partial_l[ml_idx] = 0.0f;
            }
            return;
        }
    }

    const int32_t* sel_row = kIdentitySelected
        ? nullptr
        : (p.selected_blocks + static_cast<int64_t>(q_idx) * kQsaTopKBlocks);
    const int32_t* seq_table = p.block_table + static_cast<int64_t>(seq) * p.max_pages;
    const int tail_pb = do_tail
        ? resolve_phys_block(visible, visible + 1, seq_table, p.max_pages, p.num_pages)
        : -1;
    int id_pb_start = -1;
    if constexpr (kIdentitySelected) {
        if (split_blocks > 0 && p.max_pages > 0) {
            const int pp0 = ld_global_ca_s32(&seq_table[0]);
            if (pp0 >= 0 && pp0 < p.num_pages) {
                id_pb_start = pp0 * kQsaBlocksPerPage + b_start;
            }
        }
    }
    if (tid < kQsaGqaGroup) {
        smem_l[tid] = 0.0f;
        smem_m[tid] = -INFINITY;
        smem_alpha[tid] = 0.0f;
    }

    // Wait for primary producer (qsa_topk512 or qsa_prepare) strictly before reading q / selected_blocks / KV.
    pdl_wait_primary();

    // Prologue: load permuted Q into smem_qs.q AND pre-resolve physical blocks into smem_u in parallel!
    {
        const int qh_local = tid >> 5;
        const int q_col = (tid & 31) * 8;
        const BF16* q_src = reinterpret_cast<const BF16*>(p.q) +
                            (static_cast<int64_t>(q_idx) * kQsaNumQHeads +
                             kvh * kQsaGqaGroup + qh_local) * kQsaHeadDim;
        *reinterpret_cast<uint4*>(&smem_qs.q[qh_local][q_col]) =
            perm_bf16x8_for_nvfp4(ld_global_ca_u4(reinterpret_cast<const uint4*>(q_src + q_col)));
        if constexpr (!kIdentitySelected) {
            for (int i = tid; i < num_main_tiles * kTileBlocks; i += 256) {
                uint32_t ent = 0u;
                if (i < split_blocks) {
                    const int bid = ld_global_ca_s32(&sel_row[b_start + i]);
                    const int pb = resolve_phys_block(bid, visible, seq_table, p.max_pages, p.num_pages);
                    if (pb >= 0) ent = (static_cast<uint32_t>(pb) << 1) | 1u;
                }
                smem_u[i] = ent;
            }
        }
    }
    __syncthreads();

    const int q_ldm_row = lane & 7;
    const int q_ldm_col = (lane & 8) ? 8 : 0;
    const int k_slice = warp * 32;
    Word qb0_0, qb1_0, qb0_1, qb1_1;
    ldmatrix_x2_b16(qb0_0, qb1_0, &smem_qs.q[q_ldm_row][k_slice + q_ldm_col]);
    ldmatrix_x2_b16(qb0_1, qb1_1, &smem_qs.q[q_ldm_row][k_slice + 16 + q_ldm_col]);

    const int k_ldm_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int k_ldm_col = (lane & 16) ? 8 : 0;
    const int v_ldm_row = ((lane & 16) ? 8 : 0) + (lane & 7);
    const int v_ldm_col = (lane & 8) ? 8 : 0;

    const int load_r = warp * 2 + ((lane >> 2) & 1);
    const int load_g = ((lane >> 3) << 2) | (lane & 3);
    const int load_d = load_g * 16;
    const int load_g_off = load_g * 8;

    const int d_base0 = warp * 32;
    const int d_base1 = d_base0 + 16;
    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;

    const int c0 = tid_in_grp * 2;
    const int c1 = c0 + 1;
    const int blk_in_tile = warp >> 1;
    const int tok_in_blk = load_r & 3;
    const uint8_t* kv_base = p.main_kv_cache + static_cast<int64_t>(kvh) * kQsaNvfp4EntryBytes;

    uint4* k_dst = reinterpret_cast<uint4*>(&smem_K[load_r][load_d]);
    uint4* v_dst = reinterpret_cast<uint4*>(&smem_V[load_r][load_d]);
    float* smem_alpha_w = &smem_alpha[warp];

    auto load_tile_raw = [&](int t, uint32_t& valid, uint2& pk, uint2& pv, uint32_t& sk, uint32_t& sv) {
        valid = 0u;
        uint32_t phys_tok = 0u;
        if (t < num_main_tiles) {
            if constexpr (kIdentitySelected) {
                const int blk_idx = t * kTileBlocks + blk_in_tile;
                if (blk_idx < split_blocks && id_pb_start >= 0) {
                    phys_tok = (static_cast<uint32_t>(id_pb_start + blk_idx) << 2) +
                               static_cast<uint32_t>(tok_in_blk);
                    valid = 1u;
                }
            } else {
                const uint32_t ent = smem_u[t * kTileBlocks + blk_in_tile];
                if (ent & 1u) {
                    phys_tok = ((ent >> 1) << 2) + static_cast<uint32_t>(tok_in_blk);
                    valid = 1u;
                }
            }
        } else if (load_r < tail && tail_pb >= 0) {
            phys_tok = (static_cast<uint32_t>(tail_pb) << 2) + static_cast<uint32_t>(load_r);
            valid = 1u;
        }
        if (valid != 0u) {
            const uint8_t* entry = kv_base +
                static_cast<uint64_t>(phys_tok) *
                    static_cast<uint64_t>(kQsaNumKVHeads * kQsaNvfp4EntryBytes);
            pk = ld_global_na_en_u2(entry + load_g_off);
            sk = ld_global_na_en_u8(entry + kQsaNvfp4DataBytes + load_g);
            pv = ld_global_na_en_u2(entry + kQsaNvfp4HalfBytes + load_g_off);
            sv = ld_global_na_en_u8(entry + kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + load_g);
        } else {
            pk = make_uint2(0u, 0u);
            pv = make_uint2(0u, 0u);
            sk = 0u;
            sv = 0u;
        }
    };

    float my_m = -INFINITY;
    float my_l = 0.0f;

    uint32_t cur_valid = 0u;
    uint2 cur_pk{}, cur_pv{};
    uint32_t cur_sk_b = 0u, cur_sv_b = 0u;
    if (num_total_tiles > 0) {
        load_tile_raw(0, cur_valid, cur_pk, cur_pv, cur_sk_b, cur_sv_b);
    }

    for (int tile_idx = 0; tile_idx < num_total_tiles; ++tile_idx) {
        if (load_g == 0) {
            smem_valid[load_r] = static_cast<uint8_t>(cur_valid);
        }
        dequant_nvfp4_u2_to_smem<true>(cur_pk, static_cast<uint8_t>(cur_sk_b), k_dst);
        const uint2 v_pk_now = cur_pv;
        const uint32_t v_sv_now = cur_sv_b;
        __syncthreads();  // BAR #1

        dequant_nvfp4_u2_to_smem<true>(v_pk_now, static_cast<uint8_t>(v_sv_now), v_dst);
        if (tile_idx + 1 < num_total_tiles) {
            load_tile_raw(tile_idx + 1, cur_valid, cur_pk, cur_pv, cur_sk_b, cur_sv_b);
        }

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        Word ka0, ka1, ka2, ka3;
        ldmatrix_x4_b16(ka0, ka1, ka2, ka3, &smem_K[k_ldm_row][k_slice + k_ldm_col]);
        mma_m16n8k16_bf16_f32(s0, s1, s2, s3, ka0, ka1, ka2, ka3, qb0_0, qb1_0);

        ldmatrix_x4_b16(ka0, ka1, ka2, ka3, &smem_K[k_ldm_row][k_slice + 16 + k_ldm_col]);
        mma_m16n8k16_bf16_f32(s0, s1, s2, s3, ka0, ka1, ka2, ka3, qb0_1, qb1_1);

        const int sp_c0 = c0 ^ ((group_id >> 2) << 1);
        const int sp_c1 = c0 ^ (((group_id + 8) >> 2) << 1);
        *reinterpret_cast<float2*>(&smem_qs.s_partial[warp][group_id][sp_c0]) = make_float2(s0, s1);
        *reinterpret_cast<float2*>(&smem_qs.s_partial[warp][group_id + 8][sp_c1]) = make_float2(s2, s3);
        __syncthreads();  // BAR #2

        {
            const int tok = lane & 15;
            const bool valid_tok = (lane < kTileTokens) && (smem_valid[tok] != 0u);
            const int sp_q = warp ^ ((tok >> 2) << 1);
            const float p0 = smem_qs.s_partial[0][tok][sp_q];
            const float p1 = smem_qs.s_partial[1][tok][sp_q];
            const float p2 = smem_qs.s_partial[2][tok][sp_q];
            const float p3 = smem_qs.s_partial[3][tok][sp_q];
            const float p4 = smem_qs.s_partial[4][tok][sp_q];
            const float p5 = smem_qs.s_partial[5][tok][sp_q];
            const float p6 = smem_qs.s_partial[6][tok][sp_q];
            const float p7 = smem_qs.s_partial[7][tok][sp_q];
            const float sum = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
            const float sr = valid_tok ? (sum * q_scale) : -INFINITY;
            float m_cur = sr;
            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                m_cur = fmaxf(m_cur, __shfl_xor_sync(0xffffffffu, m_cur, offset));
            }
            const float m_new = fmaxf(my_m, m_cur);
            const float alpha = (my_m == -INFINITY) ? 0.0f : ex2_approx_ftz_f32(my_m - m_new);
            const float prob = (valid_tok && m_new != -INFINITY) ? ex2_approx_ftz_f32(sr - m_new) : 0.0f;
            const BF16 p_bf16 = __float2bfloat16_rn(prob);
            float l_tile = __bfloat162float(p_bf16);
            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                l_tile += __shfl_xor_sync(0xffffffffu, l_tile, offset);
            }
            if (lane < kTileTokens) {
                smem_P[warp][lane] = p_bf16;
            }
            my_m = m_new;
            my_l = my_l * alpha + l_tile;
            if (lane == 0) {
                *smem_alpha_w = alpha;
            }
        }
        __syncthreads();  // BAR #3

        const float alpha0 = smem_alpha[c0];
        const float alpha1 = smem_alpha[c1];
        acc0_0 *= alpha0; acc0_1 *= alpha1; acc0_2 *= alpha0; acc0_3 *= alpha1;
        acc1_0 *= alpha0; acc1_1 *= alpha1; acc1_2 *= alpha0; acc1_3 *= alpha1;

        Word pb0, pb1;
        ldmatrix_x2_b16(pb0, pb1, &smem_P[q_ldm_row][q_ldm_col]);

        Word va0, va1, va2, va3;
        ldmatrix_x4_trans_b16(va0, va1, va2, va3, &smem_V[v_ldm_row][d_base0 + v_ldm_col]);
        mma_m16n8k16_bf16_f32(acc0_0, acc0_1, acc0_2, acc0_3, va0, va1, va2, va3, pb0, pb1);

        ldmatrix_x4_trans_b16(va0, va1, va2, va3, &smem_V[v_ldm_row][d_base1 + v_ldm_col]);
        mma_m16n8k16_bf16_f32(acc1_0, acc1_1, acc1_2, acc1_3, va0, va1, va2, va3, pb0, pb1);
    }

    constexpr int kUnperm[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    if constexpr (!kUseSplitK) {
        if (lane == 0) {
            smem_l[warp] = my_l;
            smem_m[warp] = my_m;
        }
        __syncthreads();

        const float l0 = smem_l[c0];
        const float l1 = smem_l[c1];
        const float inv_l0 = (l0 > 0.0f) ? fast_rcp_pos_f32(l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? fast_rcp_pos_f32(l1) : 0.0f;

        // 归一化后的 BF16 输出经由 smem_K 中转，以便 128 位合并读取 gate 并写回 out。
        smem_K[c0][d_base0 + group_id]     = __float2bfloat16_rn(acc0_0 * inv_l0);
        smem_K[c1][d_base0 + group_id]     = __float2bfloat16_rn(acc0_1 * inv_l1);
        smem_K[c0][d_base0 + group_id + 8] = __float2bfloat16_rn(acc0_2 * inv_l0);
        smem_K[c1][d_base0 + group_id + 8] = __float2bfloat16_rn(acc0_3 * inv_l1);
        smem_K[c0][d_base1 + group_id]     = __float2bfloat16_rn(acc1_0 * inv_l0);
        smem_K[c1][d_base1 + group_id]     = __float2bfloat16_rn(acc1_1 * inv_l1);
        smem_K[c0][d_base1 + group_id + 8] = __float2bfloat16_rn(acc1_2 * inv_l0);
        smem_K[c1][d_base1 + group_id + 8] = __float2bfloat16_rn(acc1_3 * inv_l1);
        __syncthreads();

        const int d_col = lane * 8;
        const int64_t qo_base =
            (static_cast<int64_t>(q_idx) * kQsaNumQHeads + kvh * kQsaGqaGroup + warp) * kQsaHeadDim;
        const uint4 g_u4 = ld_global_ca_u4(
            reinterpret_cast<const uint4*>(reinterpret_cast<const BF16*>(p.gate) + qo_base + d_col));
        const uint4 a_u4 = *reinterpret_cast<const uint4*>(&smem_K[warp][d_col]);
        const BF16* bg = reinterpret_cast<const BF16*>(&g_u4);
        const BF16* ba = reinterpret_cast<const BF16*>(&a_u4);
        uint4 o_u4;
        BF16* bo = reinterpret_cast<BF16*>(&o_u4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bo[i] = __float2bfloat16_rn(
                __bfloat162float(ba[kUnperm[i]]) * sigmoid_dev(__bfloat162float(bg[i])));
        }
        pdl_trigger_launch();
        *reinterpret_cast<uint4*>(reinterpret_cast<BF16*>(p.out) + qo_base + d_col) = o_u4;
    } else {
        // 单屏障 split-K 收尾：提前发出启动信号，让 decode_reduce 在写回 partial_m/l/acc 时先行启动并预取 p.gate。
        pdl_trigger_launch();
        if (lane == 0) {
            const int qh = kvh * kQsaGqaGroup + warp;
            const int64_t ml_idx =
                (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * split_k + split_id;
            p.partial_m[ml_idx] = my_m;
            p.partial_l[ml_idx] = my_l;
        }
        float* s_out = reinterpret_cast<float*>(&smem_K[0][0]);
        auto store_s_tile = [&](int d_base, float a0, float a1, float a2, float a3) {
            const int d0 = d_base + group_id;
            const int d1 = d0 + 8;
            s_out[c0 * kQsaHeadDim + d0] = a0;
            s_out[c1 * kQsaHeadDim + d0] = a1;
            s_out[c0 * kQsaHeadDim + d1] = a2;
            s_out[c1 * kQsaHeadDim + d1] = a3;
        };
        store_s_tile(d_base0, acc0_0, acc0_1, acc0_2, acc0_3);
        store_s_tile(d_base1, acc1_0, acc1_1, acc1_2, acc1_3);
        __syncthreads();

        const int qh = kvh * kQsaGqaGroup + warp;
        const int64_t ml_idx =
            (static_cast<int64_t>(q_idx) * kQsaNumQHeads + qh) * split_k + split_id;
        const float* s_src = s_out + warp * kQsaHeadDim + lane * 8;
        f32x8 v;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v.x[i] = s_src[kUnperm[i]];
        }
        st_global_wb_f8(p.partial_acc + ml_idx * kQsaHeadDim + lane * 8, v);
    }
}

// ============================================================================
// 3c. Shared 128T 2-Query GQA-8 BF16 Tensor Core Prefill Engine
//     qsa_sparse_attn_prefill_kernel（128 线程，每 SM 驻留 4 个线程块）直接使用该结构，
//     当 4 个查询出现明显分歧（smem_not_same != 0）时，4q_kernel 也将其作为两个独立的
//     128 线程半块（分别使用屏障编号 1 与 2，各同步 128 线程）并行执行。
// ============================================================================
struct QsaPrefill2Q128Smem {
    static constexpr int kTileTokens = 16;
    static constexpr int kKvStride = 264;
    __align__(16) BF16 K[kTileTokens][kKvStride];      // 8,448 B (also prologue Q[16][264])
    __align__(16) BF16 V[kTileTokens][kKvStride];      // 8,448 B (also prologue sel0/sel1)
    __align__(16) float s[2][2][kTileTokens][8];       // 2,048 B (0-conflict 2-way K-half sum)
    __align__(16) uint32_t u_entry[1028];              // 4,112 B: (phys_blk << 2) | mask2
    __align__(16) uint8_t valid[kTileTokens];          // 16 B: bit0=qa, bit1=qb
    int not_same;
    int not_sorted;
    int union_len;
    int warp_cnt[3][4];
};

template <bool kHalfBarrier>
__device__ __forceinline__ void qsa_sync_128(int half_id) {
    if constexpr (!kHalfBarrier) {
        __syncthreads();
    } else {
        if (half_id == 0) {
            asm volatile("bar.sync 1, 128;" ::: "memory");
        } else {
            asm volatile("bar.sync 2, 128;" ::: "memory");
        }
    }
}

template <bool kHalfBarrier, bool kIdentitySelected = false>
__device__ __forceinline__ void qsa_prefill_2q_128t_body(
    const QsaAttnParams& p,
    int q0,
    int kvh,
    int ltid,
    int half_id,
    QsaPrefill2Q128Smem& sm,
    bool sel_preloaded) {
    static_assert(kQsaTopKBlocks <= kQsaBlocksPerPage,
                  "Identity selected_blocks [0..511] must lie within logical page 0");
    constexpr int kTileBlocks = 4;
    constexpr float kLog2E = 1.4426950408889634f;

    if (q0 >= p.num_queries) {
        if constexpr (!kHalfBarrier) pdl_trigger_launch();
        return;
    }
    const int q1 = q0 + 1;

    const int seq0 = ld_global_ca_s32(&p.seq_ids[q0]);
    const int pos0 = ld_global_ca_s32(&p.positions[q0]);
    const bool do_q0 = (seq0 >= 0 && seq0 < p.num_seqs && pos0 >= 0 && pos0 < kQsaMaxContext);

    int seq1 = -1, pos1 = -1;
    bool do_q1 = false;
    if (q1 < p.num_queries) {
        seq1 = ld_global_ca_s32(&p.seq_ids[q1]);
        pos1 = ld_global_ca_s32(&p.positions[q1]);
        do_q1 = (seq1 >= 0 && seq1 < p.num_seqs && pos1 >= 0 && pos1 < kQsaMaxContext);
    }
    if (!do_q0 && !do_q1) {
        if constexpr (!kHalfBarrier) pdl_trigger_launch();
        return;
    }

    if constexpr (!kHalfBarrier) {
        pdl_wait_primary();
    }

    const int warp = ltid >> 5;          // 0..3
    const int lane = ltid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int my_q = warp >> 1;          // 0 or 1
    const int my_h = warp & 1;           // 0 or 1
    const int k_half_base = my_h * 128;  // 0 or 128
    const float q_scale = p.sm_scale * kLog2E;

    const int q_ldm_row = lane & 7;
    const int q_ldm_col = (lane & 8) ? 8 : 0;
    const int k_ldm_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int k_ldm_col = (lane & 16) ? 8 : 0;
    const int v_ldm_row = ((lane & 16) ? 8 : 0) + (lane & 7);
    const int v_ldm_col = (lane & 8) ? 8 : 0;

    // 128 个线程加载 16 行 -> 每 4 词元块 1 个线程束，每行 8 线程（16B 128 位读取，无银行冲突的 128 位共享内存写入）。
    const int blk_in_tile = warp;
    const int tok_in_blk = (lane >> 1) & 3;
    const int load_r = warp * 4 + tok_in_blk;
    const int load_gp = ((lane >> 3) << 1) | (lane & 1);  // 0..7 (2 NVFP4 groups = 32 BF16 = 16B packed)
    const int load_d = load_gp * 32;
    const int load_off = load_gp * 16;
    const int c0 = tid_in_grp * 2;
    const int c1 = c0 + 1;
    const uint8_t* kv_base = p.main_kv_cache + static_cast<int64_t>(kvh) * kQsaNvfp4EntryBytes;
    uint4* k_dst = reinterpret_cast<uint4*>(&sm.K[load_r][load_d]);
    uint4* v_dst = reinterpret_cast<uint4*>(&sm.V[load_r][load_d]);

    const bool q_aligned32 = (reinterpret_cast<uintptr_t>(p.q) & 31u) == 0u;
    const bool sel_aligned32 = kIdentitySelected
        ? false
        : ((reinterpret_cast<uintptr_t>(p.selected_blocks) & 31u) == 0u);
    const bool same_seq_pair = do_q0 && do_q1 && (seq0 == seq1);
    const int num_passes = (do_q0 && do_q1 && !same_seq_pair) ? 2 : 1;

    #pragma unroll 1
    for (int pass = 0; pass < num_passes; ++pass) {
        const bool use_q0 = (pass == 0) ? do_q0 : false;
        const bool paired = (pass == 0) && same_seq_pair;
        const int qa = use_q0 ? q0 : q1;
        const int qb = paired ? q1 : qa;
        const int seqa = use_q0 ? seq0 : seq1;
        const int posa = use_q0 ? pos0 : pos1;
        const int posb = paired ? pos1 : posa;

        const int visa = (posa + 1) / kQsaCompressRatio;
        const int chosena = visa < kQsaTopKBlocks ? visa : kQsaTopKBlocks;
        const int taila = (posa + 1) % kQsaCompressRatio;
        const int visb = paired ? ((posb + 1) / kQsaCompressRatio) : 0;
        const int chosenb = paired ? (visb < kQsaTopKBlocks ? visb : kQsaTopKBlocks) : 0;
        const int tailb = paired ? ((posb + 1) % kQsaCompressRatio) : 0;

        const int32_t* sel_a = kIdentitySelected
            ? nullptr
            : (p.selected_blocks + static_cast<int64_t>(qa) * kQsaTopKBlocks);
        const int32_t* sel_b = kIdentitySelected
            ? nullptr
            : (p.selected_blocks + static_cast<int64_t>(qb) * kQsaTopKBlocks);
        const int32_t* seq_table = p.block_table + static_cast<int64_t>(seqa) * p.max_pages;
        int pb_base = -1;
        if constexpr (kIdentitySelected) {
            if (p.max_pages > 0) {
                const int pp0 = ld_global_ca_s32(&seq_table[0]);
                if (pp0 >= 0 && pp0 < p.num_pages) {
                    pb_base = pp0 * kQsaBlocksPerPage;
                }
            }
        }

        int32_t* s_sel0 = reinterpret_cast<int32_t*>(&sm.V[0][0]);
        int32_t* s_sel1 = s_sel0 + kQsaTopKBlocks;
        {
            if (q_aligned32) {
                const int q_col = (ltid & 15) * 16;
                const int qh_local = ltid >> 4;  // 0..7
                const BF16* qa_src = reinterpret_cast<const BF16*>(p.q) +
                                     (static_cast<int64_t>(qa) * kQsaNumQHeads +
                                      kvh * kQsaGqaGroup + qh_local) * kQsaHeadDim;
                const uint8_v r0 = ld_global_ef_v8_b32(qa_src + q_col);
                *reinterpret_cast<uint4*>(&sm.K[qh_local][q_col]) =
                    perm_bf16x8_for_nvfp4(make_uint4(r0.x0, r0.x1, r0.x2, r0.x3));
                *reinterpret_cast<uint4*>(&sm.K[qh_local][q_col + 8]) =
                    perm_bf16x8_for_nvfp4(make_uint4(r0.x4, r0.x5, r0.x6, r0.x7));
                if (paired) {
                    const BF16* qb_src = reinterpret_cast<const BF16*>(p.q) +
                                         (static_cast<int64_t>(qb) * kQsaNumQHeads +
                                          kvh * kQsaGqaGroup + qh_local) * kQsaHeadDim;
                    const uint8_v r1 = ld_global_ef_v8_b32(qb_src + q_col);
                    *reinterpret_cast<uint4*>(&sm.K[kQsaGqaGroup + qh_local][q_col]) =
                        perm_bf16x8_for_nvfp4(make_uint4(r1.x0, r1.x1, r1.x2, r1.x3));
                    *reinterpret_cast<uint4*>(&sm.K[kQsaGqaGroup + qh_local][q_col + 8]) =
                        perm_bf16x8_for_nvfp4(make_uint4(r1.x4, r1.x5, r1.x6, r1.x7));
                }
            } else {
                for (int r2 = 0; r2 < 2; ++r2) {
                    const int qh_local = r2 * 4 + warp;
                    const int q_col = lane * 8;
                    const BF16* qa_src = reinterpret_cast<const BF16*>(p.q) +
                                         (static_cast<int64_t>(qa) * kQsaNumQHeads +
                                          kvh * kQsaGqaGroup + qh_local) * kQsaHeadDim;
                    *reinterpret_cast<uint4*>(&sm.K[qh_local][q_col]) =
                        perm_bf16x8_for_nvfp4(ld_global_ef_u4(qa_src + q_col));
                    if (paired) {
                        const BF16* qb_src = reinterpret_cast<const BF16*>(p.q) +
                                             (static_cast<int64_t>(qb) * kQsaNumQHeads +
                                              kvh * kQsaGqaGroup + qh_local) * kQsaHeadDim;
                        *reinterpret_cast<uint4*>(&sm.K[kQsaGqaGroup + qh_local][q_col]) =
                            perm_bf16x8_for_nvfp4(ld_global_ef_u4(qb_src + q_col));
                    }
                }
            }
            if constexpr (!kIdentitySelected) {
                if (!(sel_preloaded && pass == 0 && paired)) {
                    if (sel_aligned32) {
                        const int k = ltid >> 6;  // 0 -> sel_a, 1 -> sel_b
                        const int off = (ltid & 63) * 8;
                        if (k == 0) {
                            const uint8_v v = ld_global_ef_v8_b32(&sel_a[off]);
                            *reinterpret_cast<uint4*>(&s_sel0[off]) = make_uint4(v.x0, v.x1, v.x2, v.x3);
                            *reinterpret_cast<uint4*>(&s_sel0[off + 4]) = make_uint4(v.x4, v.x5, v.x6, v.x7);
                        } else if (paired) {
                            const uint8_v v = ld_global_ef_v8_b32(&sel_b[off]);
                            *reinterpret_cast<uint4*>(&s_sel1[off]) = make_uint4(v.x0, v.x1, v.x2, v.x3);
                            *reinterpret_cast<uint4*>(&s_sel1[off + 4]) = make_uint4(v.x4, v.x5, v.x6, v.x7);
                        }
                    } else {
                        for (int i = ltid; i < chosena; i += 128) {
                            s_sel0[i] = ld_global_ca_s32(&sel_a[i]);
                        }
                        if (paired) {
                            for (int i = ltid; i < chosenb; i += 128) {
                                s_sel1[i] = ld_global_ca_s32(&sel_b[i]);
                            }
                        }
                    }
                }
                if (ltid == 0) {
                    sm.not_same = (chosena != chosenb) ? 1 : 0;
                    sm.not_sorted = 0;
                    sm.union_len = chosena;
                }
            }
        }
        qsa_sync_128<kHalfBarrier>(half_id);

        Word qreg[8][2];
        {
            const int qr_base = (my_q == 0 || !paired ? 0 : kQsaGqaGroup) + q_ldm_row;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                ldmatrix_x2_b16(qreg[ks][0], qreg[ks][1],
                                &sm.K[qr_base][k_half_base + ks * 16 + q_ldm_col]);
            }
        }

        int union_len = 0;
        int num_main_tiles = 0;
        if constexpr (kIdentitySelected) {
            union_len = paired ? max(chosena, chosenb) : chosena;
            num_main_tiles = (union_len + kTileBlocks - 1) / kTileBlocks;
            // Protect sm.K (used for Q preload above) against WAR before tile_idx == 0 writes K into sm.K.
            qsa_sync_128<kHalfBarrier>(half_id);
        } else {
            // Build pre-resolved, 3-bucketed (mask=3, mask=1, mask=2) sm.u_entry.
            if (!paired) {
                for (int i = ltid; i < chosena; i += 128) {
                    const int pb = resolve_phys_block(s_sel0[i], visa, seq_table, p.max_pages, p.num_pages);
                    sm.u_entry[i] = (pb >= 0) ? ((static_cast<uint32_t>(pb) << 2) | 1u) : 0u;
                }
            } else {
                for (int i = ltid; i < chosena; i += 128) {
                    const int a = s_sel0[i];
                    if (chosena == chosenb && a != s_sel1[i]) sm.not_same = 1;
                    if (a < 0 || a >= visa || (i > 0 && s_sel0[i - 1] >= a)) sm.not_sorted = 1;
                }
                for (int i = ltid; i < chosenb; i += 128) {
                    const int b = s_sel1[i];
                    if (b < 0 || b >= visb || (i > 0 && s_sel1[i - 1] >= b)) sm.not_sorted = 1;
                }
                qsa_sync_128<kHalfBarrier>(half_id);

                if (sm.not_same == 0) {
                    for (int i = ltid; i < chosena; i += 128) {
                        const int bid = s_sel0[i];
                        const uint32_t m0 = (bid >= 0 && bid < visa) ? 1u : 0u;
                        const uint32_t m1 = (bid >= 0 && bid < visb) ? 2u : 0u;
                        const uint32_t m = m0 | m1;
                        const int pb = (m != 0u)
                            ? resolve_phys_block(bid, max(visa, visb), seq_table, p.max_pages, p.num_pages)
                            : -1;
                        sm.u_entry[i] = (pb >= 0) ? ((static_cast<uint32_t>(pb) << 2) | m) : 0u;
                    }
                } else if (sm.not_sorted == 0) {
                    // Single-barrier deterministic 3-bucket partition: [mask==3 | mask==1 | mask==2]
                    uint32_t b_bits = 0u, o0_bits = 0u, o1_bits = 0u;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int j = ltid * 4 + r;
                        if (j < chosena) {
                            if (smem_bsearch_sorted_i32(s_sel1, chosenb, s_sel0[j])) {
                                b_bits |= (1u << r);
                            } else {
                                o0_bits |= (1u << r);
                            }
                        }
                        if (j < chosenb && !smem_bsearch_sorted_i32(s_sel0, chosena, s_sel1[j])) {
                            o1_bits |= (1u << r);
                        }
                    }
                    const int my_b = __popc(b_bits);
                    const int my_0 = __popc(o0_bits);
                    const int my_1 = __popc(o1_bits);
                    int ib = my_b, i0 = my_0, i1 = my_1;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int ub = __shfl_up_sync(0xffffffffu, ib, off);
                        const int u0 = __shfl_up_sync(0xffffffffu, i0, off);
                        const int u1 = __shfl_up_sync(0xffffffffu, i1, off);
                        if (lane >= off) { ib += ub; i0 += u0; i1 += u1; }
                    }
                    if (lane == 31) {
                        sm.warp_cnt[0][warp] = ib;
                        sm.warp_cnt[1][warp] = i0;
                        sm.warp_cnt[2][warp] = i1;
                    }
                    qsa_sync_128<kHalfBarrier>(half_id);

                    int wb_b = 0, tot_b = 0, wb_0 = 0, wb_1 = 0, tot_1 = 0;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const int cb = sm.warp_cnt[0][w];
                        const int c0w = sm.warp_cnt[1][w];
                        const int c1w = sm.warp_cnt[2][w];
                        if (w < warp) { wb_b += cb; wb_0 += c0w; wb_1 += c1w; }
                        tot_b += cb;
                        tot_1 += c1w;
                    }
                    int pos_b = wb_b + (ib - my_b);
                    int pos_0 = tot_b + wb_0 + (i0 - my_0);
                    int pos_1 = chosena + wb_1 + (i1 - my_1);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int j = ltid * 4 + r;
                        if (b_bits & (1u << r)) {
                            const int pb = resolve_phys_block(s_sel0[j], visa, seq_table, p.max_pages, p.num_pages);
                            sm.u_entry[pos_b++] = (pb >= 0) ? ((static_cast<uint32_t>(pb) << 2) | 3u) : 0u;
                        } else if (o0_bits & (1u << r)) {
                            const int pb = resolve_phys_block(s_sel0[j], visa, seq_table, p.max_pages, p.num_pages);
                            sm.u_entry[pos_0++] = (pb >= 0) ? ((static_cast<uint32_t>(pb) << 2) | 1u) : 0u;
                        }
                        if (o1_bits & (1u << r)) {
                            const int pb = resolve_phys_block(s_sel1[j], visb, seq_table, p.max_pages, p.num_pages);
                            sm.u_entry[pos_1++] = (pb >= 0) ? ((static_cast<uint32_t>(pb) << 2) | 2u) : 0u;
                        }
                    }
                    if (ltid == 0) sm.union_len = chosena + tot_1;
                } else {
                    for (int i = ltid; i < chosena; i += 128) {
                        const int pb = resolve_phys_block(s_sel0[i], visa, seq_table, p.max_pages, p.num_pages);
                        sm.u_entry[i] = (pb >= 0) ? ((static_cast<uint32_t>(pb) << 2) | 1u) : 0u;
                    }
                    for (int i = ltid; i < chosenb; i += 128) {
                        const int pb = resolve_phys_block(s_sel1[i], visb, seq_table, p.max_pages, p.num_pages);
                        sm.u_entry[chosena + i] = (pb >= 0) ? ((static_cast<uint32_t>(pb) << 2) | 2u) : 0u;
                    }
                    if (ltid == 0) sm.union_len = chosena + chosenb;
                }
            }
            qsa_sync_128<kHalfBarrier>(half_id);

            union_len = sm.union_len;
            num_main_tiles = (union_len + kTileBlocks - 1) / kTileBlocks;
            if (ltid < 4) {
                const int pad_i = union_len + ltid;
                if (pad_i < num_main_tiles * kTileBlocks) sm.u_entry[pad_i] = 0u;
            }
            qsa_sync_128<kHalfBarrier>(half_id);
        }

        const bool has_tail = (taila > 0) || (paired && tailb > 0);
        const int tail_pba = (taila > 0)
            ? resolve_phys_block(visa, visa + 1, seq_table, p.max_pages, p.num_pages)
            : -1;
        const int tail_pbb = (paired && tailb > 0)
            ? resolve_phys_block(visb, visb + 1, seq_table, p.max_pages, p.num_pages)
            : -1;
        const int num_total_tiles = num_main_tiles + (has_tail ? 1 : 0);

        float acc[8][4];
        #pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            acc[ds][0] = 0.0f; acc[ds][1] = 0.0f; acc[ds][2] = 0.0f; acc[ds][3] = 0.0f;
        }
        float my_m0 = -INFINITY, my_l0 = 0.0f;
        float my_m1 = -INFINITY, my_l1 = 0.0f;

        if (num_total_tiles > 0) {
            constexpr int64_t kRowStrideBytes = kQsaNumKVHeads * kQsaNvfp4EntryBytes;  // 576
            constexpr int64_t kBlkStrideBytes = kQsaCompressRatio * kRowStrideBytes;   // 2304
            const uint8_t* kv_tok_base = kv_base + static_cast<int64_t>(tok_in_blk) * kRowStrideBytes;
            auto load_main_tile_raw = [&](int t, uint8_t& row_mask, uint4& pk, uint4& pv, uint16_t& sk, uint16_t& sv) {
                int64_t phys_blk = 0;
                if constexpr (kIdentitySelected) {
                    const int blk_idx = t * kTileBlocks + blk_in_tile;
                    uint8_t m = 0u;
                    if (pb_base >= 0) {
                        if (blk_idx < chosena) m |= 1u;
                        if (paired && blk_idx < chosenb) m |= 2u;
                    }
                    row_mask = m;
                    phys_blk = static_cast<int64_t>(pb_base + blk_idx);
                } else {
                    const uint32_t ent = sm.u_entry[t * kTileBlocks + blk_in_tile];
                    row_mask = static_cast<uint8_t>(ent & 3u);
                    phys_blk = static_cast<int64_t>(ent >> 2);
                }
                if (row_mask != 0u) {
                    const uint8_t* entry = kv_tok_base + phys_blk * kBlkStrideBytes;
                    pk = ld_global_ca_u4(reinterpret_cast<const uint4*>(entry + load_off));
                    sk = ld_global_ca_u16(reinterpret_cast<const uint16_t*>(entry + kQsaNvfp4DataBytes + load_gp * 2));
                    pv = ld_global_ca_u4(reinterpret_cast<const uint4*>(entry + kQsaNvfp4HalfBytes + load_off));
                    sv = ld_global_ca_u16(reinterpret_cast<const uint16_t*>(entry + kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + load_gp * 2));
                } else {
                    pk = make_uint4(0u, 0u, 0u, 0u);
                    pv = make_uint4(0u, 0u, 0u, 0u);
                    sk = 0u;
                    sv = 0u;
                }
            };
            auto load_tail_tile_raw = [&](uint8_t& row_mask, uint4& pk, uint4& pv, uint16_t& sk, uint16_t& sv) {
                row_mask = 0u;
                pk = make_uint4(0u, 0u, 0u, 0u);
                pv = make_uint4(0u, 0u, 0u, 0u);
                sk = 0u;
                sv = 0u;
                int64_t phys_blk = 0;
                if (blk_in_tile == 0 && tok_in_blk < taila && tail_pba >= 0) {
                    phys_blk = tail_pba;
                    row_mask = 1u;
                } else if (blk_in_tile == 1 && tok_in_blk < tailb && tail_pbb >= 0) {
                    phys_blk = tail_pbb;
                    row_mask = 2u;
                }
                if (row_mask != 0u) {
                    const uint8_t* entry = kv_tok_base + phys_blk * kBlkStrideBytes;
                    pk = ld_global_ca_u4(reinterpret_cast<const uint4*>(entry + load_off));
                    sk = ld_global_ca_u16(reinterpret_cast<const uint16_t*>(entry + kQsaNvfp4DataBytes + load_gp * 2));
                    pv = ld_global_ca_u4(reinterpret_cast<const uint4*>(entry + kQsaNvfp4HalfBytes + load_off));
                    sv = ld_global_ca_u16(reinterpret_cast<const uint16_t*>(entry + kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + load_gp * 2));
                }
            };

            uint8_t cur_mask = 0u;
            uint4 cur_pk{}, cur_pv{};
            uint16_t cur_sk = 0u, cur_sv = 0u;
            if (num_main_tiles > 0) {
                load_main_tile_raw(0, cur_mask, cur_pk, cur_pv, cur_sk, cur_sv);
            } else {
                load_tail_tile_raw(cur_mask, cur_pk, cur_pv, cur_sk, cur_sv);
            }

            const int p_sl0 = (tid_in_grp * 2) * 4 + (group_id >> 1);
            const int p_sl1 = p_sl0 + 4;
            const bool p_odd_h = (group_id & 1) != 0;

            for (int tile_idx = 0; tile_idx < num_total_tiles; ++tile_idx) {
                if (load_gp == 0) sm.valid[load_r] = cur_mask;
                dequant_nvfp4_u4_to_smem_perm(cur_pk, cur_sk, k_dst);
                const uint4 v_pk_now = cur_pv;
                const uint16_t v_sv_now = cur_sv;
                qsa_sync_128<kHalfBarrier>(half_id);  // BAR #1

                const uint4 vm_all = *reinterpret_cast<const uint4*>(&sm.valid[0]);
                const uint32_t vm_or = vm_all.x | vm_all.y | vm_all.z | vm_all.w;
                const uint32_t tile_qmask = (vm_or | (vm_or >> 8) | (vm_or >> 16) | (vm_or >> 24)) & 3u;
                const bool my_q_active = ((tile_qmask >> my_q) & 1u) != 0u;
                const int vm_sh = (group_id & 3) * 8 + my_q;
                const bool vm_lo = (((group_id < 4 ? vm_all.x : vm_all.y) >> vm_sh) & 1u) != 0u;
                const bool vm_hi = (((group_id < 4 ? vm_all.z : vm_all.w) >> vm_sh) & 1u) != 0u;

                const int next_t = tile_idx + 1;
                if (next_t < num_main_tiles) {
                    load_main_tile_raw(next_t, cur_mask, cur_pk, cur_pv, cur_sk, cur_sv);
                } else if (next_t < num_total_tiles) {
                    load_tail_tile_raw(cur_mask, cur_pk, cur_pv, cur_sk, cur_sv);
                }
                dequant_nvfp4_u4_to_smem_perm(v_pk_now, v_sv_now, v_dst);

                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                if (my_q_active) {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    Word ka0, ka1, ka2, ka3;
                    ldmatrix_x4_b16(ka0, ka1, ka2, ka3, &sm.K[k_ldm_row][k_half_base + k_ldm_col]);
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        Word nka0, nka1, nka2, nka3;
                        if (ks + 1 < 8) {
                            ldmatrix_x4_b16(nka0, nka1, nka2, nka3,
                                            &sm.K[k_ldm_row][k_half_base + (ks + 1) * 16 + k_ldm_col]);
                        }
                        if ((ks & 1) == 0) {
                            mma_m16n8k16_bf16_f32(s0, s1, s2, s3, ka0, ka1, ka2, ka3, qreg[ks][0], qreg[ks][1]);
                        } else {
                            mma_m16n8k16_bf16_f32(t0, t1, t2, t3, ka0, ka1, ka2, ka3, qreg[ks][0], qreg[ks][1]);
                        }
                        if (ks + 1 < 8) {
                            ka0 = nka0; ka1 = nka1; ka2 = nka2; ka3 = nka3;
                        }
                    }
                    s0 += t0; s1 += t1; s2 += t2; s3 += t3;
                    *reinterpret_cast<float2*>(&sm.s[my_q][my_h][group_id][c0]) = make_float2(s0, s1);
                    *reinterpret_cast<float2*>(&sm.s[my_q][my_h][group_id + 8][c0]) = make_float2(s2, s3);
                }
                qsa_sync_128<kHalfBarrier>(half_id);  // BAR #2

                if (my_q_active) {
                    const float2 o_lo = *reinterpret_cast<const float2*>(&sm.s[my_q][my_h ^ 1][group_id][c0]);
                    const float2 o_hi = *reinterpret_cast<const float2*>(&sm.s[my_q][my_h ^ 1][group_id + 8][c0]);
                    const float raw0 = vm_lo ? (s0 + o_lo.x) : -INFINITY;
                    const float raw1 = vm_lo ? (s1 + o_lo.y) : -INFINITY;
                    const float raw2 = vm_hi ? (s2 + o_hi.x) : -INFINITY;
                    const float raw3 = vm_hi ? (s3 + o_hi.y) : -INFINITY;

                    float mc0 = fmaxf(raw0, raw2);
                    float mc1 = fmaxf(raw1, raw3);
                    #pragma unroll
                    for (int o = 16; o >= 4; o >>= 1) {
                        mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffffu, mc0, o));
                        mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffffu, mc1, o));
                    }
                    const float mn0 = fmaxf(my_m0, mc0);
                    const float mn1 = fmaxf(my_m1, mc1);
                    const bool need_rescale = __any_sync(0xffffffffu, (mn0 != my_m0) || (mn1 != my_m1));
                    const float mn0_nsc = (mn0 == -INFINITY) ? 0.0f : (-mn0 * q_scale);
                    const float mn1_nsc = (mn1 == -INFINITY) ? 0.0f : (-mn1 * q_scale);
                    const float fp0 = ex2_approx_ftz_f32(fmaf(raw0, q_scale, mn0_nsc));
                    const float fp1 = ex2_approx_ftz_f32(fmaf(raw1, q_scale, mn1_nsc));
                    const float fp2 = ex2_approx_ftz_f32(fmaf(raw2, q_scale, mn0_nsc));
                    const float fp3 = ex2_approx_ftz_f32(fmaf(raw3, q_scale, mn1_nsc));

                    const __nv_bfloat162 pk_even_bf2 = __floats2bfloat162_rn(fp0, fp2);
                    const __nv_bfloat162 pk_odd_bf2  = __floats2bfloat162_rn(fp1, fp3);
                    const uint32_t pk_even = *reinterpret_cast<const uint32_t*>(&pk_even_bf2);
                    const uint32_t pk_odd  = *reinterpret_cast<const uint32_t*>(&pk_odd_bf2);

                    float al0 = 1.0f, al1 = 1.0f;
                    if (need_rescale) {
                        al0 = (my_m0 == -INFINITY) ? 0.0f : ex2_approx_ftz_f32((my_m0 - mn0) * q_scale);
                        al1 = (my_m1 == -INFINITY) ? 0.0f : ex2_approx_ftz_f32((my_m1 - mn1) * q_scale);
                    }

                    Word va0, va1, va2, va3;
                    ldmatrix_x4_trans_b16(va0, va1, va2, va3, &sm.V[v_ldm_row][k_half_base + v_ldm_col]);

                    float lt0 = fp0 + fp2;
                    float lt1 = fp1 + fp3;
                    #pragma unroll
                    for (int o = 16; o >= 4; o >>= 1) {
                        lt0 += __shfl_xor_sync(0xffffffffu, lt0, o);
                        lt1 += __shfl_xor_sync(0xffffffffu, lt1, o);
                    }

                    const uint32_t v0_e = __shfl_sync(0xffffffffu, pk_even, p_sl0);
                    const uint32_t v0_o = __shfl_sync(0xffffffffu, pk_odd,  p_sl0);
                    const uint32_t v1_e = __shfl_sync(0xffffffffu, pk_even, p_sl1);
                    const uint32_t v1_o = __shfl_sync(0xffffffffu, pk_odd,  p_sl1);
                    const uint32_t v0 = p_odd_h ? v0_o : v0_e;
                    const uint32_t v1 = p_odd_h ? v1_o : v1_e;
                    const Word pb0 = __byte_perm(v0, v1, 0x5410u);
                    const Word pb1 = __byte_perm(v0, v1, 0x7632u);

                    if (need_rescale) {
                        my_m0 = mn0;
                        my_l0 = fmaf(my_l0, al0, lt0);
                        my_m1 = mn1;
                        my_l1 = fmaf(my_l1, al1, lt1);
                        #pragma unroll
                        for (int ds = 0; ds < 8; ++ds) {
                            acc[ds][0] *= al0; acc[ds][1] *= al1;
                            acc[ds][2] *= al0; acc[ds][3] *= al1;
                        }
                    } else {
                        my_l0 += lt0;
                        my_l1 += lt1;
                    }
                    #pragma unroll
                    for (int ds = 0; ds < 8; ++ds) {
                        Word nva0, nva1, nva2, nva3;
                        if (ds + 1 < 8) {
                            ldmatrix_x4_trans_b16(nva0, nva1, nva2, nva3,
                                                  &sm.V[v_ldm_row][k_half_base + (ds + 1) * 16 + v_ldm_col]);
                        }
                        mma_m16n8k16_bf16_f32(acc[ds][0], acc[ds][1], acc[ds][2], acc[ds][3],
                                              va0, va1, va2, va3, pb0, pb1);
                        if (ds + 1 < 8) {
                            va0 = nva0; va1 = nva1; va2 = nva2; va3 = nva3;
                        }
                    }
                }
            }
        }
        qsa_sync_128<kHalfBarrier>(half_id);

        if (my_q == 0 || paired) {
            const float inv_l0 = (my_l0 > 0.0f) ? fast_rcp_pos_f32(my_l0) : 0.0f;
            const float inv_l1 = (my_l1 > 0.0f) ? fast_rcp_pos_f32(my_l1) : 0.0f;
            const int q_off = my_q * kQsaGqaGroup;
            #pragma unroll
            for (int ds = 0; ds < 8; ++ds) {
                const int d0 = k_half_base + ds * 16 + group_id;
                sm.K[q_off + c0][d0]     = __float2bfloat16_rn(acc[ds][0] * inv_l0);
                sm.K[q_off + c1][d0]     = __float2bfloat16_rn(acc[ds][1] * inv_l1);
                sm.K[q_off + c0][d0 + 8] = __float2bfloat16_rn(acc[ds][2] * inv_l0);
                sm.K[q_off + c1][d0 + 8] = __float2bfloat16_rn(acc[ds][3] * inv_l1);
            }
        }
        qsa_sync_128<kHalfBarrier>(half_id);

        const int d_col = lane * 8;
        const uint64_t pol_ef = l2_evict_first_policy();
        constexpr int kUnperm[8] = {0, 2, 4, 6, 1, 3, 5, 7};
        auto write_query_epilogue = [&](int q_id, int sm_row_off) {
            #pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                const int qh_local = h2 * 4 + warp;
                const int64_t qo_base =
                    (static_cast<int64_t>(q_id) * kQsaNumQHeads + kvh * kQsaGqaGroup + qh_local) * kQsaHeadDim;
                const uint4 g_u4 = ld_global_na_ef_u4(
                    reinterpret_cast<const BF16*>(p.gate) + qo_base + d_col, pol_ef);
                const uint4 a_u4 = *reinterpret_cast<const uint4*>(&sm.K[sm_row_off + qh_local][d_col]);
                const BF16* bg = reinterpret_cast<const BF16*>(&g_u4);
                const BF16* ba = reinterpret_cast<const BF16*>(&a_u4);
                uint4 o_u4;
                BF16* bo = reinterpret_cast<BF16*>(&o_u4);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    bo[i] = __float2bfloat16_rn(__bfloat162float(ba[kUnperm[i]]) * sigmoid_dev(__bfloat162float(bg[i])));
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<BF16*>(p.out) + qo_base + d_col) = o_u4;
            }
        };

        if constexpr (!kHalfBarrier) {
            if (pass + 1 == num_passes) {
                pdl_trigger_launch();
            }
        }
        write_query_epilogue(qa, 0);
        if (paired) {
            write_query_epilogue(qb, kQsaGqaGroup);
        }
        if (pass + 1 < num_passes) {
            qsa_sync_128<kHalfBarrier>(half_id);
        }
    }
}

template <bool kIdentitySelected = false>
__global__ __launch_bounds__(128, 4)
void qsa_sparse_attn_prefill_kernel(QsaAttnParams p) {
    __shared__ QsaPrefill2Q128Smem sm;
    const int q0 = static_cast<int>(blockIdx.x) * 2;
    const int kvh = static_cast<int>(blockIdx.y);
    qsa_prefill_2q_128t_body<false, kIdentitySelected>(p, q0, kvh, threadIdx.x, 0, sm, false);
}

__device__ __forceinline__ int qsa_mask4_to_bucket(uint32_t m) {
    if (m == 15u) return 0;
    if (m == 3u) return 1;
    if (m == 12u) return 2;
    if (m == 1u) return 3;
    if (m == 2u) return 4;
    if (m == 4u) return 5;
    if (m == 8u) return 6;
    return 7;
}

// ============================================================================
// 3d. SM120 自适应三路 4 查询 / 4 查询并集 / 双 2 查询预填充稀疏注意力
//     （256 线程，每 SM 驻留 2 个线程块，约 46.5 KiB 共享内存，零栈帧、零本地内存）
//     - 每线程块快速自适应分发（无需主机同步，兼容 CUDA 图捕获）：
//       * 4 个查询的 Top-512 完全相同（diff == 0）：4 查询共享、2 次同步的快路径循环
//       * 低/中度分歧（已排序，4 路并集 <= kMax4QUnion=928，覆盖 diff=1..138）：
//         8 桶 4 查询并集 2 次同步循环，配合线程束统一的共享内存字节跳过
//         （KV 复用 4 倍，KV 加载量减少 1.4-2.0 倍）
//       * 高度分歧 / 不等长 / 多序列 / 未排序（4 路并集 > 928，diff=140..160+）：
//         拆分为两个独立的 128 线程双查询子块（屏障编号 1 与 2，各同步 128 线程），
//         直接复用已预载在 hs[0..1].V 中的 s_sel0..3（不重读全局内存）。
// ============================================================================
template <bool kIdentitySelected = false>
__global__ __launch_bounds__(256, 2)
void qsa_sparse_attn_prefill_4q_kernel(QsaAttnParams p) {
    static_assert(kQsaTopKBlocks <= kQsaBlocksPerPage,
                  "Identity selected_blocks [0..511] must lie within logical page 0");
    constexpr int kTileBlocks = 4;
    constexpr int kKvStride = 264;
    constexpr int kMax4QUnion = 928;
    constexpr float kLog2E = 1.4426950408889634f;

    __shared__ QsaPrefill2Q128Smem hs[2];  // 2 * 23,136 B = 46,272 B
    __shared__ int s_qids[4];
    __shared__ int s_seqs[4];
    __shared__ int s_viss[4];
    __shared__ int s_chosens[4];
    __shared__ int s_tails[4];
    __shared__ int s_tail_pb[4];
    __shared__ uint8_t s_valid_q[4];
    __shared__ int s_all4_same;
    __shared__ int s_all4_sorted;
    __shared__ int s_use_4q;
    __shared__ int s_u4_len;
    __shared__ int s_preloaded;
    __shared__ int s_skip_4q;
    __shared__ int s_bkt_wc[8][8];  // 256 B

    const int q_base = static_cast<int>(blockIdx.x) * 4;
    const int kvh = static_cast<int>(blockIdx.y);
    if (q_base >= p.num_queries) { pdl_trigger_launch(); return; }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 4) {
        const int qid = q_base + tid;
        s_qids[tid] = qid;
        s_valid_q[tid] = 0u;
        s_seqs[tid] = -1;
        s_viss[tid] = 0;
        s_chosens[tid] = 0;
        s_tails[tid] = 0;
        s_tail_pb[tid] = -1;
        if (qid < p.num_queries) {
            const int s = ld_global_ca_s32(&p.seq_ids[qid]);
            const int po = ld_global_ca_s32(&p.positions[qid]);
            if (s >= 0 && s < p.num_seqs && po >= 0 && po < kQsaMaxContext) {
                s_valid_q[tid] = 1u;
                s_seqs[tid] = s;
                const int v = (po + 1) / kQsaCompressRatio;
                s_viss[tid] = v;
                s_chosens[tid] = v < kQsaTopKBlocks ? v : kQsaTopKBlocks;
                s_tails[tid] = (po + 1) % kQsaCompressRatio;
            }
        }
    }
    __syncthreads();

    const bool all4_same_seq =
        s_valid_q[0] && s_valid_q[1] && s_valid_q[2] && s_valid_q[3] &&
        (s_seqs[0] == s_seqs[1]) && (s_seqs[0] == s_seqs[2]) && (s_seqs[0] == s_seqs[3]);
    const bool all4_eq_len =
        all4_same_seq &&
        (s_chosens[0] == s_chosens[1]) && (s_chosens[0] == s_chosens[2]) &&
        (s_chosens[0] == s_chosens[3]);

    if constexpr (!kIdentitySelected) {
        if (tid == 0) {
            s_all4_same = all4_eq_len ? 1 : 0;
            s_all4_sorted = all4_same_seq ? 1 : 0;
            s_use_4q = 0;
            s_u4_len = s_chosens[0];
            s_preloaded = 0;
        }
    }

    // Wait for primary producer (qsa_topk512 / qsa_prepare) strictly before reading selected_blocks / q / KV / gate.
    pdl_wait_primary();

    if constexpr (!kIdentitySelected) {
    const bool sel_aligned32 = (reinterpret_cast<uintptr_t>(p.selected_blocks) & 31u) == 0u;
    if (all4_same_seq) {
        // Preload all 4 selected_blocks arrays into hs[0].V (q0,q1) and hs[1].V (q2,q3).
        // 当 4 查询并集超过 kMax4QUnion 时，双 2 查询路径直接复用这些数据（s_preloaded == 1）。
        const int half = tid >> 7;
        const int ltid = tid & 127;
        const int k_in_half = ltid >> 6;  // 0 or 1
        const int k = half * 2 + k_in_half;
        int32_t* s_sel_dst = reinterpret_cast<int32_t*>(&hs[half].V[0][0]) + k_in_half * kQsaTopKBlocks;
        const int32_t* sr = p.selected_blocks + static_cast<int64_t>(s_qids[k]) * kQsaTopKBlocks;
        if (sel_aligned32) {
            const int off = (ltid & 63) * 8;
            const uint8_v v = ld_global_ef_v8_b32(&sr[off]);
            *reinterpret_cast<uint4*>(&s_sel_dst[off]) = make_uint4(v.x0, v.x1, v.x2, v.x3);
            *reinterpret_cast<uint4*>(&s_sel_dst[off + 4]) = make_uint4(v.x4, v.x5, v.x6, v.x7);
        } else {
            const int ck = s_chosens[k];
            for (int i = (ltid & 63); i < ck; i += 64) {
                s_sel_dst[i] = ld_global_ca_s32(&sr[i]);
            }
        }
        if (tid == 0) s_preloaded = 1;
        __syncthreads();

        const int32_t* s0 = reinterpret_cast<const int32_t*>(&hs[0].V[0][0]);
        const int32_t* s1 = s0 + kQsaTopKBlocks;
        const int32_t* s2 = reinterpret_cast<const int32_t*>(&hs[1].V[0][0]);
        const int32_t* s3 = s2 + kQsaTopKBlocks;
        const int c0_l = s_chosens[0], c1_l = s_chosens[1], c2_l = s_chosens[2], c3_l = s_chosens[3];
        const int v0 = s_viss[0], v1 = s_viss[1], v2 = s_viss[2], v3 = s_viss[3];
        const int max_c = max(max(c0_l, c1_l), max(c2_l, c3_l));
        for (int i = tid; i < max_c; i += 256) {
            if (all4_eq_len && i < c0_l) {
                const int a = s0[i];
                if (a != s1[i] || a != s2[i] || a != s3[i]) s_all4_same = 0;
            }
            if (i < c0_l && (s0[i] < 0 || s0[i] >= v0 || (i > 0 && s0[i - 1] >= s0[i]))) s_all4_sorted = 0;
            if (i < c1_l && (s1[i] < 0 || s1[i] >= v1 || (i > 0 && s1[i - 1] >= s1[i]))) s_all4_sorted = 0;
            if (i < c2_l && (s2[i] < 0 || s2[i] >= v2 || (i > 0 && s2[i - 1] >= s2[i]))) s_all4_sorted = 0;
            if (i < c3_l && (s3[i] < 0 || s3[i] >= v3 || (i > 0 && s3[i - 1] >= s3[i]))) s_all4_sorted = 0;
        }
        __syncthreads();

        const int max_v = max(max(v0, v1), max(v2, v3));
        const int32_t* seq_table = p.block_table + static_cast<int64_t>(s_seqs[0]) * p.max_pages;

        if (s_all4_same == 1) {
            for (int i = tid; i < c0_l; i += 256) {
                const int bid = s0[i];
                uint32_t m = 0u;
                if (bid >= 0) {
                    if (bid < v0) m |= 1u;
                    if (bid < v1) m |= 2u;
                    if (bid < v2) m |= 4u;
                    if (bid < v3) m |= 8u;
                }
                const int pb = (m != 0u)
                    ? resolve_phys_block(bid, max_v, seq_table, p.max_pages, p.num_pages)
                    : -1;
                hs[0].u_entry[i] = (pb >= 0) ? ((static_cast<uint32_t>(pb) << 4) | m) : 0u;
            }
            if (tid == 0) {
                s_u4_len = c0_l;
                s_use_4q = 1;
            }
        } else if (s_all4_sorted == 1) {
            // Fast 1-warp 32-sample divergence screen: skip full 4-way dedup when u4 > ~944.
            int skip_4q = 0;
            if (c0_l + c1_l + c2_l + c3_l > kMax4QUnion) {
                if (warp == 0) {
                    const int j = lane * 16;
                    int su = 0;
                    if (j < c0_l && j < c1_l && j < c2_l && j < c3_l &&
                        s0[j] == s1[j] && s0[j] == s2[j] && s0[j] == s3[j]) {
                        su = 1;
                    } else {
                        if (j < c0_l) su += 1;
                        if (j < c1_l && !smem_bsearch_sorted_i32(s0, c0_l, s1[j])) su += 1;
                        if (j < c2_l && !smem_bsearch_sorted_i32(s0, c0_l, s2[j]) &&
                            !smem_bsearch_sorted_i32(s1, c1_l, s2[j])) su += 1;
                        if (j < c3_l && !smem_bsearch_sorted_i32(s0, c0_l, s3[j]) &&
                            !smem_bsearch_sorted_i32(s1, c1_l, s3[j]) &&
                            !smem_bsearch_sorted_i32(s2, c2_l, s3[j])) su += 1;
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        su += __shfl_xor_sync(0xffffffffu, su, off);
                    }
                    if (lane == 0) s_skip_4q = (su > 59) ? 1 : 0;
                }
                __syncthreads();
                skip_4q = s_skip_4q;
            }
            if (skip_4q == 0) {
            // 纯寄存器 8 桶 4 路去重：仅当并集大小 <= kMax4QUnion 时走 4 查询并集路径。
            uint32_t m_pack = 0u;
            uint32_t cnt_pack = 0u;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int j = tid * 2 + r;
                if (j < c0_l && j < c1_l && j < c2_l && j < c3_l) {
                    const int x0 = s0[j];
                    if (x0 == s1[j] && x0 == s2[j] && x0 == s3[j]) {
                        m_pack |= (15u << (r * 4));
                        cnt_pack += 1u;
                        continue;
                    }
                }
                if (j < c0_l) {
                    const int x = s0[j];
                    uint32_t m = 1u;
                    if (smem_bsearch_sorted_i32(s1, c1_l, x)) m |= 2u;
                    if (smem_bsearch_sorted_i32(s2, c2_l, x)) m |= 4u;
                    if (smem_bsearch_sorted_i32(s3, c3_l, x)) m |= 8u;
                    m_pack |= (m << (r * 4));
                    cnt_pack += (1u << (qsa_mask4_to_bucket(m) * 4));
                }
                if (j < c1_l) {
                    const int x = s1[j];
                    if (!smem_bsearch_sorted_i32(s0, c0_l, x)) {
                        uint32_t m = 2u;
                        if (smem_bsearch_sorted_i32(s2, c2_l, x)) m |= 4u;
                        if (smem_bsearch_sorted_i32(s3, c3_l, x)) m |= 8u;
                        m_pack |= (m << (8 + r * 4));
                        cnt_pack += (1u << (qsa_mask4_to_bucket(m) * 4));
                    }
                }
                if (j < c2_l) {
                    const int x = s2[j];
                    if (!smem_bsearch_sorted_i32(s0, c0_l, x) &&
                        !smem_bsearch_sorted_i32(s1, c1_l, x)) {
                        uint32_t m = 4u;
                        if (smem_bsearch_sorted_i32(s3, c3_l, x)) m |= 8u;
                        m_pack |= (m << (16 + r * 4));
                        cnt_pack += (1u << (qsa_mask4_to_bucket(m) * 4));
                    }
                }
                if (j < c3_l) {
                    const int x = s3[j];
                    if (!smem_bsearch_sorted_i32(s0, c0_l, x) &&
                        !smem_bsearch_sorted_i32(s1, c1_l, x) &&
                        !smem_bsearch_sorted_i32(s2, c2_l, x)) {
                        m_pack |= (8u << (24 + r * 4));
                        cnt_pack += (1u << (6 * 4));
                    }
                }
            }

            int exc0, exc1, exc2, exc3, exc4, exc5, exc6, exc7;
            auto scan_bkt = [&](int b, int& exc_out) {
                const int mc = static_cast<int>((cnt_pack >> (b * 4)) & 15u);
                int v = mc;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int u = __shfl_up_sync(0xffffffffu, v, off);
                    if (lane >= off) v += u;
                }
                if (lane == 31) s_bkt_wc[b][warp] = v;
                exc_out = v - mc;
            };
            scan_bkt(0, exc0); scan_bkt(1, exc1); scan_bkt(2, exc2); scan_bkt(3, exc3);
            scan_bkt(4, exc4); scan_bkt(5, exc5); scan_bkt(6, exc6); scan_bkt(7, exc7);
            __syncthreads();

            int p0, p1, p2, p3, p4, p5, p6, p7;
            int running = 0;
            auto finish_bkt = [&](int b, int exc, int& pos_out) {
                int wb = 0, bt = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int cw = s_bkt_wc[b][w];
                    if (w < warp) wb += cw;
                    bt += cw;
                }
                pos_out = running + wb + exc;
                running += bt;
            };
            finish_bkt(0, exc0, p0); finish_bkt(1, exc1, p1);
            finish_bkt(2, exc2, p2); finish_bkt(3, exc3, p3);
            finish_bkt(4, exc4, p4); finish_bkt(5, exc5, p5);
            finish_bkt(6, exc6, p6); finish_bkt(7, exc7, p7);

            if (running <= kMax4QUnion) {
                auto emit_item = [&](int bid, uint32_t m) {
                    const int pb = resolve_phys_block(bid, max_v, seq_table, p.max_pages, p.num_pages);
                    const uint32_t ent = (pb >= 0) ? ((static_cast<uint32_t>(pb) << 4) | m) : 0u;
                    int dst_i;
                    if (m == 15u) dst_i = p0++;
                    else if (m == 3u) dst_i = p1++;
                    else if (m == 12u) dst_i = p2++;
                    else if (m == 1u) dst_i = p3++;
                    else if (m == 2u) dst_i = p4++;
                    else if (m == 4u) dst_i = p5++;
                    else if (m == 8u) dst_i = p6++;
                    else dst_i = p7++;
                    hs[0].u_entry[dst_i] = ent;
                };
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int j = tid * 2 + r;
                    const uint32_t m0 = (m_pack >> (r * 4)) & 15u;
                    if (m0 != 0u) emit_item(s0[j], m0);
                    const uint32_t m1 = (m_pack >> (8 + r * 4)) & 15u;
                    if (m1 != 0u) emit_item(s1[j], m1);
                    const uint32_t m2 = (m_pack >> (16 + r * 4)) & 15u;
                    if (m2 != 0u) emit_item(s2[j], m2);
                    const uint32_t m3 = (m_pack >> (24 + r * 4)) & 15u;
                    if (m3 != 0u) emit_item(s3[j], 8u);
                }
                if (tid == 0) {
                    s_u4_len = running;
                    s_use_4q = 1;
                }
            }
            }
        }
    }
    __syncthreads();
    }  // if constexpr (!kIdentitySelected)

    const bool use_4q = kIdentitySelected ? all4_same_seq : (s_use_4q != 0);
    if (!use_4q) {
        // 高分歧 / 不等长 / 尾部路径：拆成两个独立的 128 线程双查询子块（屏障编号 1 与 2，各同步 128 线程）。
        const int half = tid >> 7;
        const int ltid = tid & 127;
        qsa_prefill_2q_128t_body<true, kIdentitySelected>(
            p, q_base + half * 2, kvh, ltid, half, hs[half],
            kIdentitySelected ? false : (s_preloaded != 0));
        pdl_trigger_launch();
        return;
    }

    // ------------------------------------------------------------------------
    // 4 查询共享 / 4 查询并集快速路径（diff == 0 以及低/中分歧且并集 <= 928）
    // ------------------------------------------------------------------------
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int my_q = warp >> 1;          // 0..3
    const int my_h = warp & 1;           // 0..1
    const int k_half_base = my_h * 128;  // 0 or 128
    const float q_scale = p.sm_scale * kLog2E;

    const int q_ldm_row = lane & 7;
    const int q_ldm_col = (lane & 8) ? 8 : 0;
    const int k_ldm_row = ((lane & 8) ? 8 : 0) + (lane & 7);
    const int k_ldm_col = (lane & 16) ? 8 : 0;
    const int v_ldm_row = ((lane & 16) ? 8 : 0) + (lane & 7);
    const int v_ldm_col = (lane & 8) ? 8 : 0;

    const int load_r = warp * 2 + ((lane >> 2) & 1);
    const int load_g = ((lane >> 3) << 2) | (lane & 3);
    const int load_d = load_g * 16;
    const int load_g_off = load_g * 8;
    const int blk_in_tile = warp >> 1;
    const int tok_in_blk = load_r & 3;
    const int c0 = tid_in_grp * 2;
    const int c1 = c0 + 1;
    const uint8_t* kv_base = p.main_kv_cache + static_cast<int64_t>(kvh) * kQsaNvfp4EntryBytes;
    uint4* k_dst = reinterpret_cast<uint4*>(&hs[0].K[load_r][load_d]);
    uint4* v_dst = reinterpret_cast<uint4*>(&hs[0].V[load_r][load_d]);

    const int32_t* seq_table = p.block_table + static_cast<int64_t>(s_seqs[0]) * p.max_pages;
    const int c0_l = s_chosens[0];
    const int c1_l = s_chosens[1];
    const int c2_l = s_chosens[2];
    const int c3_l = s_chosens[3];
    const int u4_len = kIdentitySelected
        ? max(max(c0_l, c1_l), max(c2_l, c3_l))
        : s_u4_len;
    int pb_base = -1;
    if constexpr (kIdentitySelected) {
        if (p.max_pages > 0) {
            const int pp0 = ld_global_ca_s32(&seq_table[0]);
            if (pp0 >= 0 && pp0 < p.num_pages) {
                pb_base = pp0 * kQsaBlocksPerPage;
            }
        }
    }

    // Load all 4 queries' Q into hs[0].K (q0, q1) and hs[1].K (q2, q3) AND resolve tail_pb in parallel!
    const bool q_aligned32 = (reinterpret_cast<uintptr_t>(p.q) & 31u) == 0u;
    {
        if (q_aligned32) {
            const int row = tid >> 4;  // 0..15
            const int qh_local = row & 7;
            const int q_col = (tid & 15) * 16;
            const int q_a = (row < 8) ? 0 : 1;
            const int q_b = (row < 8) ? 2 : 3;
            const BF16* src_a = reinterpret_cast<const BF16*>(p.q) +
                (static_cast<int64_t>(s_qids[q_a]) * kQsaNumQHeads + kvh * kQsaGqaGroup + qh_local) * kQsaHeadDim;
            const uint8_v ra = ld_global_ef_v8_b32(src_a + q_col);
            *reinterpret_cast<uint4*>(&hs[0].K[row][q_col]) =
                perm_bf16x8_for_nvfp4(make_uint4(ra.x0, ra.x1, ra.x2, ra.x3));
            *reinterpret_cast<uint4*>(&hs[0].K[row][q_col + 8]) =
                perm_bf16x8_for_nvfp4(make_uint4(ra.x4, ra.x5, ra.x6, ra.x7));
            const BF16* src_b = reinterpret_cast<const BF16*>(p.q) +
                (static_cast<int64_t>(s_qids[q_b]) * kQsaNumQHeads + kvh * kQsaGqaGroup + qh_local) * kQsaHeadDim;
            const uint8_v rb = ld_global_ef_v8_b32(src_b + q_col);
            *reinterpret_cast<uint4*>(&hs[1].K[row][q_col]) =
                perm_bf16x8_for_nvfp4(make_uint4(rb.x0, rb.x1, rb.x2, rb.x3));
            *reinterpret_cast<uint4*>(&hs[1].K[row][q_col + 8]) =
                perm_bf16x8_for_nvfp4(make_uint4(rb.x4, rb.x5, rb.x6, rb.x7));
        } else {
            const int qh_local = tid >> 5;
            const int q_col = (tid & 31) * 8;
            #pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                const BF16* src = reinterpret_cast<const BF16*>(p.q) +
                    (static_cast<int64_t>(s_qids[qi]) * kQsaNumQHeads + kvh * kQsaGqaGroup + qh_local) * kQsaHeadDim;
                *reinterpret_cast<uint4*>(&hs[qi >> 1].K[(qi & 1) * 8 + qh_local][q_col]) =
                    perm_bf16x8_for_nvfp4(ld_global_ef_u4(src + q_col));
            }
        }
        if (tid < 4 && s_tails[tid] > 0) {
            s_tail_pb[tid] = resolve_phys_block(s_viss[tid], s_viss[tid] + 1, seq_table, p.max_pages, p.num_pages);
        }
    }
    __syncthreads();

    Word qreg[8][2];
    {
        const int qr_base = (my_q & 1) * 8 + q_ldm_row;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            ldmatrix_x2_b16(qreg[ks][0], qreg[ks][1],
                            &hs[my_q >> 1].K[qr_base][k_half_base + ks * 16 + q_ldm_col]);
        }
    }
    const int num_main_tiles = (u4_len + kTileBlocks - 1) / kTileBlocks;
    if constexpr (!kIdentitySelected) {
        if (tid < 4) {
            const int pi = u4_len + tid;
            if (pi < num_main_tiles * kTileBlocks) hs[0].u_entry[pi] = 0u;
        }
    }
    __syncthreads();

    uint8_t tail_qmask = 0u;
    if (s_tails[0] > 0) tail_qmask |= 1u;
    if (s_tails[1] > 0) tail_qmask |= 2u;
    if (s_tails[2] > 0) tail_qmask |= 4u;
    if (s_tails[3] > 0) tail_qmask |= 8u;
    const int num_total_tiles = num_main_tiles + ((tail_qmask != 0u) ? 1 : 0);

    float acc[8][4];
    #pragma unroll
    for (int ds = 0; ds < 8; ++ds) {
        acc[ds][0] = 0.0f; acc[ds][1] = 0.0f; acc[ds][2] = 0.0f; acc[ds][3] = 0.0f;
    }
    float my_m0 = -INFINITY, my_l0 = 0.0f;
    float my_m1 = -INFINITY, my_l1 = 0.0f;

    if (num_total_tiles > 0) {
        constexpr int64_t kRowStrideBytes = kQsaNumKVHeads * kQsaNvfp4EntryBytes;  // 576
        constexpr int64_t kBlkStrideBytes = kQsaCompressRatio * kRowStrideBytes;   // 2304
        const uint8_t* kv_tok_base = kv_base + static_cast<int64_t>(tok_in_blk) * kRowStrideBytes;
        auto load_main_tile_raw = [&](int t, uint8_t& row_mask, uint2& pk, uint2& pv, uint8_t& sk, uint8_t& sv) {
            int64_t phys_blk = 0;
            if constexpr (kIdentitySelected) {
                const int blk_idx = t * kTileBlocks + blk_in_tile;
                uint8_t m = 0u;
                if (pb_base >= 0) {
                    if (blk_idx < c0_l) m |= 1u;
                    if (blk_idx < c1_l) m |= 2u;
                    if (blk_idx < c2_l) m |= 4u;
                    if (blk_idx < c3_l) m |= 8u;
                }
                row_mask = m;
                phys_blk = static_cast<int64_t>(pb_base + blk_idx);
            } else {
                const uint32_t ent = hs[0].u_entry[t * kTileBlocks + blk_in_tile];
                row_mask = static_cast<uint8_t>(ent & 15u);
                phys_blk = static_cast<int64_t>(ent >> 4);
            }
            if (row_mask != 0u) {
                const uint8_t* entry = kv_tok_base + phys_blk * kBlkStrideBytes;
                pk = ld_global_ca_u2(reinterpret_cast<const uint2*>(entry + load_g_off));
                sk = ld_global_ca_u8(entry + kQsaNvfp4DataBytes + load_g);
                pv = ld_global_ca_u2(reinterpret_cast<const uint2*>(entry + kQsaNvfp4HalfBytes + load_g_off));
                sv = ld_global_ca_u8(entry + kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + load_g);
            } else {
                pk = make_uint2(0u, 0u); pv = make_uint2(0u, 0u); sk = 0u; sv = 0u;
            }
        };
        auto load_tail_tile_raw = [&](uint8_t& row_mask, uint2& pk, uint2& pv, uint8_t& sk, uint8_t& sv) {
            row_mask = 0u; pk = make_uint2(0u, 0u); pv = make_uint2(0u, 0u); sk = 0u; sv = 0u;
            const uint8_t qbit = static_cast<uint8_t>(1u << blk_in_tile);
            if ((tail_qmask & qbit) && tok_in_blk < s_tails[blk_in_tile] && s_tail_pb[blk_in_tile] >= 0) {
                row_mask = qbit;
                const uint8_t* entry = kv_tok_base + static_cast<int64_t>(s_tail_pb[blk_in_tile]) * kBlkStrideBytes;
                pk = ld_global_ca_u2(reinterpret_cast<const uint2*>(entry + load_g_off));
                sk = ld_global_ca_u8(entry + kQsaNvfp4DataBytes + load_g);
                pv = ld_global_ca_u2(reinterpret_cast<const uint2*>(entry + kQsaNvfp4HalfBytes + load_g_off));
                sv = ld_global_ca_u8(entry + kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + load_g);
            }
        };

        uint8_t cur_mask = 0u;
        uint2 cur_pk{}, cur_pv{};
        uint8_t cur_sk_b = 0, cur_sv_b = 0;
        if (num_main_tiles > 0) {
            load_main_tile_raw(0, cur_mask, cur_pk, cur_pv, cur_sk_b, cur_sv_b);
        } else {
            load_tail_tile_raw(cur_mask, cur_pk, cur_pv, cur_sk_b, cur_sv_b);
        }

        const int p_sl0 = (tid_in_grp * 2) * 4 + (group_id >> 1);
        const int p_sl1 = p_sl0 + 4;
        const bool p_odd_h = (group_id & 1) != 0;

        auto run_4q_tiles = [&](auto kCheckActiveTag) {
            constexpr bool kCheckActive = decltype(kCheckActiveTag)::value;
            for (int tile_idx = 0; tile_idx < num_total_tiles; ++tile_idx) {
                if (load_g == 0) hs[0].valid[load_r] = cur_mask;
                dequant_nvfp4_u2_to_smem<true>(cur_pk, cur_sk_b, k_dst);
                const uint2 v_pk_now = cur_pv;
                const uint8_t v_sv_now = cur_sv_b;
                __syncthreads();  // BAR #1

                const int next_t = tile_idx + 1;
                if (next_t < num_main_tiles) {
                    load_main_tile_raw(next_t, cur_mask, cur_pk, cur_pv, cur_sk_b, cur_sv_b);
                } else if (next_t < num_total_tiles) {
                    load_tail_tile_raw(cur_mask, cur_pk, cur_pv, cur_sk_b, cur_sv_b);
                }
                dequant_nvfp4_u2_to_smem<true>(v_pk_now, v_sv_now, v_dst);

                const bool vm_lo = ((hs[0].valid[group_id] >> my_q) & 1u) != 0u;
                const bool vm_hi = ((hs[0].valid[group_id + 8] >> my_q) & 1u) != 0u;
                const bool my_q_active = kCheckActive ? __any_sync(0xffffffffu, vm_lo || vm_hi) : true;

                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                if (!kCheckActive || my_q_active) {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    Word ka0, ka1, ka2, ka3;
                    ldmatrix_x4_b16(ka0, ka1, ka2, ka3, &hs[0].K[k_ldm_row][k_half_base + k_ldm_col]);
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        Word nka0, nka1, nka2, nka3;
                        if (ks + 1 < 8) {
                            ldmatrix_x4_b16(nka0, nka1, nka2, nka3,
                                            &hs[0].K[k_ldm_row][k_half_base + (ks + 1) * 16 + k_ldm_col]);
                        }
                        if ((ks & 1) == 0) {
                            mma_m16n8k16_bf16_f32(s0, s1, s2, s3, ka0, ka1, ka2, ka3, qreg[ks][0], qreg[ks][1]);
                        } else {
                            mma_m16n8k16_bf16_f32(t0, t1, t2, t3, ka0, ka1, ka2, ka3, qreg[ks][0], qreg[ks][1]);
                        }
                        if (ks + 1 < 8) {
                            ka0 = nka0; ka1 = nka1; ka2 = nka2; ka3 = nka3;
                        }
                    }
                    s0 += t0; s1 += t1; s2 += t2; s3 += t3;
                    *reinterpret_cast<float2*>(&hs[my_q >> 1].s[my_q & 1][my_h][group_id][c0]) = make_float2(s0, s1);
                    *reinterpret_cast<float2*>(&hs[my_q >> 1].s[my_q & 1][my_h][group_id + 8][c0]) = make_float2(s2, s3);
                }
                __syncthreads();  // BAR #2

                if (!kCheckActive || my_q_active) {
                    const float2 o_lo = *reinterpret_cast<const float2*>(&hs[my_q >> 1].s[my_q & 1][my_h ^ 1][group_id][c0]);
                    const float2 o_hi = *reinterpret_cast<const float2*>(&hs[my_q >> 1].s[my_q & 1][my_h ^ 1][group_id + 8][c0]);
                    const float raw0 = vm_lo ? (s0 + o_lo.x) : -INFINITY;
                    const float raw1 = vm_lo ? (s1 + o_lo.y) : -INFINITY;
                    const float raw2 = vm_hi ? (s2 + o_hi.x) : -INFINITY;
                    const float raw3 = vm_hi ? (s3 + o_hi.y) : -INFINITY;

                    float mc0 = fmaxf(raw0, raw2);
                    float mc1 = fmaxf(raw1, raw3);
                    #pragma unroll
                    for (int o = 16; o >= 4; o >>= 1) {
                        mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffffu, mc0, o));
                        mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffffu, mc1, o));
                    }
                    const float mn0 = fmaxf(my_m0, mc0);
                    const float mn1 = fmaxf(my_m1, mc1);
                    const bool need_rescale = __any_sync(0xffffffffu, (mn0 != my_m0) || (mn1 != my_m1));
                    const float mn0_nsc = (mn0 == -INFINITY) ? 0.0f : (-mn0 * q_scale);
                    const float mn1_nsc = (mn1 == -INFINITY) ? 0.0f : (-mn1 * q_scale);
                    const float fp0 = ex2_approx_ftz_f32(fmaf(raw0, q_scale, mn0_nsc));
                    const float fp1 = ex2_approx_ftz_f32(fmaf(raw1, q_scale, mn1_nsc));
                    const float fp2 = ex2_approx_ftz_f32(fmaf(raw2, q_scale, mn0_nsc));
                    const float fp3 = ex2_approx_ftz_f32(fmaf(raw3, q_scale, mn1_nsc));

                    const __nv_bfloat162 pk_even_bf2 = __floats2bfloat162_rn(fp0, fp2);
                    const __nv_bfloat162 pk_odd_bf2  = __floats2bfloat162_rn(fp1, fp3);
                    const uint32_t pk_even = *reinterpret_cast<const uint32_t*>(&pk_even_bf2);
                    const uint32_t pk_odd  = *reinterpret_cast<const uint32_t*>(&pk_odd_bf2);

                    float al0 = 1.0f, al1 = 1.0f;
                    if (need_rescale) {
                        al0 = (my_m0 == -INFINITY) ? 0.0f : ex2_approx_ftz_f32((my_m0 - mn0) * q_scale);
                        al1 = (my_m1 == -INFINITY) ? 0.0f : ex2_approx_ftz_f32((my_m1 - mn1) * q_scale);
                    }

                    Word va0, va1, va2, va3;
                    ldmatrix_x4_trans_b16(va0, va1, va2, va3, &hs[0].V[v_ldm_row][k_half_base + v_ldm_col]);

                    float lt0 = fp0 + fp2;
                    float lt1 = fp1 + fp3;
                    #pragma unroll
                    for (int o = 16; o >= 4; o >>= 1) {
                        lt0 += __shfl_xor_sync(0xffffffffu, lt0, o);
                        lt1 += __shfl_xor_sync(0xffffffffu, lt1, o);
                    }

                    const uint32_t v0_e = __shfl_sync(0xffffffffu, pk_even, p_sl0);
                    const uint32_t v0_o = __shfl_sync(0xffffffffu, pk_odd,  p_sl0);
                    const uint32_t v1_e = __shfl_sync(0xffffffffu, pk_even, p_sl1);
                    const uint32_t v1_o = __shfl_sync(0xffffffffu, pk_odd,  p_sl1);
                    const uint32_t v0 = p_odd_h ? v0_o : v0_e;
                    const uint32_t v1 = p_odd_h ? v1_o : v1_e;
                    const Word pb0 = __byte_perm(v0, v1, 0x5410u);
                    const Word pb1 = __byte_perm(v0, v1, 0x7632u);

                    if (need_rescale) {
                        my_m0 = mn0;
                        my_l0 = fmaf(my_l0, al0, lt0);
                        my_m1 = mn1;
                        my_l1 = fmaf(my_l1, al1, lt1);
                        #pragma unroll
                        for (int ds = 0; ds < 8; ++ds) {
                            acc[ds][0] *= al0; acc[ds][1] *= al1;
                            acc[ds][2] *= al0; acc[ds][3] *= al1;
                        }
                    } else {
                        my_l0 += lt0;
                        my_l1 += lt1;
                    }
                    #pragma unroll
                    for (int ds = 0; ds < 8; ++ds) {
                        Word nva0, nva1, nva2, nva3;
                        if (ds + 1 < 8) {
                            ldmatrix_x4_trans_b16(nva0, nva1, nva2, nva3,
                                                  &hs[0].V[v_ldm_row][k_half_base + (ds + 1) * 16 + v_ldm_col]);
                        }
                        mma_m16n8k16_bf16_f32(acc[ds][0], acc[ds][1], acc[ds][2], acc[ds][3],
                                              va0, va1, va2, va3, pb0, pb1);
                        if (ds + 1 < 8) {
                            va0 = nva0; va1 = nva1; va2 = nva2; va3 = nva3;
                        }
                    }
                }
            }
        };
        if (kIdentitySelected ? all4_eq_len : (s_all4_same == 1)) {
            run_4q_tiles(std::false_type{});
        } else {
            run_4q_tiles(std::true_type{});
        }
    }
    __syncthreads();

    {
        const float inv_l0 = (my_l0 > 0.0f) ? fast_rcp_pos_f32(my_l0) : 0.0f;
        const float inv_l1 = (my_l1 > 0.0f) ? fast_rcp_pos_f32(my_l1) : 0.0f;
        BF16 (*s_out)[kKvStride] = &hs[my_q >> 1].K[(my_q & 1) * 8];
        #pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            const int d0 = k_half_base + ds * 16 + group_id;
            s_out[c0][d0]     = __float2bfloat16_rn(acc[ds][0] * inv_l0);
            s_out[c1][d0]     = __float2bfloat16_rn(acc[ds][1] * inv_l1);
            s_out[c0][d0 + 8] = __float2bfloat16_rn(acc[ds][2] * inv_l0);
            s_out[c1][d0 + 8] = __float2bfloat16_rn(acc[ds][3] * inv_l1);
        }
    }
    __syncthreads();

    const int d_col = lane * 8;
    const uint64_t pol_ef = l2_evict_first_policy();
    constexpr int kUnperm[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    pdl_trigger_launch();
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        BF16 (*s_out)[kKvStride] = &hs[qi >> 1].K[(qi & 1) * 8];
        const int64_t qo_base =
            (static_cast<int64_t>(s_qids[qi]) * kQsaNumQHeads + kvh * kQsaGqaGroup + warp) * kQsaHeadDim;
        const uint4 g_u4 = ld_global_na_ef_u4(reinterpret_cast<const BF16*>(p.gate) + qo_base + d_col, pol_ef);
        const uint4 a_u4 = *reinterpret_cast<const uint4*>(&s_out[warp][d_col]);
        const BF16* bg = reinterpret_cast<const BF16*>(&g_u4);
        const BF16* ba = reinterpret_cast<const BF16*>(&a_u4);
        uint4 o_u4;
        BF16* bo = reinterpret_cast<BF16*>(&o_u4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bo[i] = __float2bfloat16_rn(__bfloat162float(ba[kUnperm[i]]) * sigmoid_dev(__bfloat162float(bg[i])));
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<BF16*>(p.out) + qo_base + d_col) = o_u4;
    }
}

void ensure_qsa_sm120_smem_carveout() {
    static std::once_flag once;
    std::call_once(once, []() {
        Q4_CHECK(cudaFuncSetAttribute(
            qsa_sparse_attn_prefill_4q_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        Q4_CHECK(cudaFuncSetAttribute(
            qsa_sparse_attn_prefill_4q_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        Q4_CHECK(cudaFuncSetAttribute(
            qsa_sparse_attn_prefill_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        Q4_CHECK(cudaFuncSetAttribute(
            qsa_sparse_attn_prefill_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        Q4_CHECK(cudaFuncSetAttribute(
            qsa_sparse_attn_tc_1q_kernel<true, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        Q4_CHECK(cudaFuncSetAttribute(
            qsa_sparse_attn_tc_1q_kernel<true, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        Q4_CHECK(cudaFuncSetAttribute(
            qsa_sparse_attn_tc_1q_kernel<false, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        Q4_CHECK(cudaFuncSetAttribute(
            qsa_sparse_attn_tc_1q_kernel<false, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        Q4_CHECK(cudaFuncSetAttribute(
            qsa_topk512_large_kernel<512>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        Q4_CHECK(cudaFuncSetAttribute(
            qsa_topk512_large_kernel<1024>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
    });
}

bool qsa_topk_large_use_1024() noexcept {
    const char* env = std::getenv("Q4_QSA_TOPK_LARGE_1024");
    if (!env || !*env) return true;
    return !(env[0] == '0' && env[1] == '\0');
}

bool qsa_topk_split_cta_enabled() noexcept {
    const char* env = std::getenv("Q4_QSA_TOPK_SPLIT_CTA");
    if (!env || !*env) return true;
    return !(env[0] == '0' && env[1] == '\0');
}

int qsa_topk_split_s_override() noexcept {
    const char* env = std::getenv("Q4_QSA_TOPK_SPLIT_S");
    if (!env || !*env) return 0;
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (end == env || val <= 0) return 0;
    constexpr int kMaxSplitS = 128;
    return (val > kMaxSplitS) ? kMaxSplitS : static_cast<int>(val);
}
}  // namespace

// ============================================================================
// Public Launch Wrappers (zero cudaMalloc, zero host sync, CUDA-Graph safe)
// ============================================================================
void qsa_build_rope_table(void* out_rope_bf16, int max_pos, cudaStream_t stream) {
    if (max_pos <= 0 || max_pos > kQsaMaxContext) {
        throw std::out_of_range("qsa_build_rope_table: max_pos out of [1, 1048576]");
    }
    if (!out_rope_bf16) {
        throw std::invalid_argument("qsa_build_rope_table: null output pointer");
    }
    const int64_t total = static_cast<int64_t>(max_pos) * kQsaRopeHalf;
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    qsa_build_rope_table_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<BF16*>(out_rope_bf16), max_pos);
    Q4_CHECK(cudaGetLastError());
}

void qsa_prepare(const QsaPrepareParams& params, cudaStream_t stream) {
    if (params.num_tokens <= 0 || params.num_seqs <= 0) return;
    if (params.max_context <= 0 || params.max_context > kQsaMaxContext) {
        throw std::out_of_range("qsa_prepare: invalid max_context");
    }
    if (params.max_pages <= 0 || params.num_pages <= 0) {
        throw std::invalid_argument("qsa_prepare: invalid page dimensions");
    }
    if (!params.qkv || !params.index_qk || !params.positions || !params.seq_ids ||
        !params.cu_seqlens_q || !params.seq_lens || !params.block_table ||
        !params.rope_table || !params.q_norm_w || !params.k_norm_w ||
        !params.iq_norm_w || !params.ik_norm_w || !params.q_out || !params.gate_out ||
        !params.iq_out || !params.main_kv_cache || !params.index_k_cache ||
        !params.raw_tail_k) {
        throw std::invalid_argument("qsa_prepare: null required buffer pointer");
    }

    QsaPrepareParams p = params;
    if (p.qkv_stride <= 0) p.qkv_stride = kQsaQkvWidth;
    if (p.idx_stride <= 0) p.idx_stride = kQsaIndexQkvWidth;
    if (p.qkv_stride < kQsaQkvWidth || p.idx_stride < kQsaIndexQkvWidth) {
        throw std::invalid_argument("qsa_prepare: invalid row stride");
    }

    if (p.num_tokens <= 2048) {
        // 单次启动的融合准备核函数，支持 SM120 提前启动链式调度。
        const int groups_grid_y = (std::max(1, p.max_groups_per_seq) + 1) / 2;
        const int total_ctas = p.num_tokens * 12 + p.num_seqs * groups_grid_y;
        if (p.is_2d_mrope) {
            launch_pdl_kernel_ex(qsa_prepare_fused_kernel<true>, dim3(total_ctas), dim3(64), stream,
                                 p, groups_grid_y);
        } else {
            launch_pdl_kernel_ex(qsa_prepare_fused_kernel<false>, dim3(total_ctas), dim3(64), stream,
                                 p, groups_grid_y);
        }
        return;
    }

    const int grid_main = p.num_tokens * 12;
    if (p.is_2d_mrope) {
        qsa_prepare_main_and_iq_kernel<true, true><<<grid_main, 64, 0, stream>>>(p);
    } else {
        qsa_prepare_main_and_iq_kernel<false, true><<<grid_main, 64, 0, stream>>>(p);
    }
    Q4_CHECK(cudaGetLastError());

    const int groups_grid_y = (std::max(1, p.max_groups_per_seq) + 3) / 4;
    const dim3 grid_comp(p.num_seqs, groups_grid_y);
    launch_pdl_kernel_ex(qsa_compress_and_tail_kernel, grid_comp, dim3(128), stream, p);
}

void launch_qsa_prepare_verify_multistep(const QsaPrepareVerifyMultistepParams& params,
                                         cudaStream_t stream) {
    if (params.num_seqs <= 0) return;
    const bool is_ragged = (params.cu_seqlens_q != nullptr);
    const int total_tokens = (is_ragged && params.total_tokens > 0)
        ? params.total_tokens
        : (params.num_seqs * params.verify_steps);
    if (total_tokens <= 0) return;
    if (!is_ragged && params.verify_steps <= 0) return;
    if (is_ragged && params.num_seqs > 1 && params.seq_ids == nullptr) {
        throw std::invalid_argument(
            "launch_qsa_prepare_verify_multistep: seq_ids required when cu_seqlens_q != nullptr and num_seqs > 1");
    }
    if (params.max_context <= 0 || params.max_context > kQsaMaxContext) {
        throw std::out_of_range("launch_qsa_prepare_verify_multistep: invalid max_context");
    }
    if (params.max_pages <= 0 || params.num_pages <= 0) {
        throw std::invalid_argument("launch_qsa_prepare_verify_multistep: invalid page dimensions");
    }
    if (params.snap_base_slot >= 0 && params.snap_stride < 0) {
        throw std::invalid_argument("launch_qsa_prepare_verify_multistep: negative snap_stride");
    }
    if (!params.qkv || !params.index_qk || !params.positions || !params.final_seq_lens ||
        !params.block_table || !params.rope_table || !params.q_norm_w || !params.k_norm_w ||
        !params.iq_norm_w || !params.ik_norm_w || !params.q_out || !params.gate_out ||
        !params.iq_out || !params.main_kv_cache || !params.index_k_cache ||
        !params.raw_tail_k_pool) {
        throw std::invalid_argument("launch_qsa_prepare_verify_multistep: null required buffer pointer");
    }
    QsaPrepareVerifyMultistepParams p = params;
    if (p.qkv_stride <= 0) p.qkv_stride = kQsaQkvWidth;
    if (p.idx_stride <= 0) p.idx_stride = kQsaIndexQkvWidth;
    if (p.qkv_stride < kQsaQkvWidth || p.idx_stride < kQsaIndexQkvWidth) {
        throw std::invalid_argument("launch_qsa_prepare_verify_multistep: invalid row stride");
    }
    const int comp_ctas = p.num_seqs;
    const int total_ctas = comp_ctas + total_tokens * 3;
    if (p.is_2d_mrope) {
        launch_pdl_kernel_ex(qsa_prepare_verify_multistep_kernel<true>,
                             dim3(total_ctas), dim3(256), stream, p, comp_ctas);
    } else {
        launch_pdl_kernel_ex(qsa_prepare_verify_multistep_kernel<false>,
                             dim3(total_ctas), dim3(256), stream, p, comp_ctas);
    }
}

void qsa_index_score(const QsaIndexParams& params, cudaStream_t stream) {
    if (params.num_queries <= 0 || params.max_visible_blocks <= kQsaTopKBlocks) return;
    if (params.logits_stride < params.max_visible_blocks) {
        throw std::invalid_argument("qsa_index_score: logits_stride < max_visible_blocks");
    }
    if (!params.iq || !params.index_k_cache || !params.block_table ||
        !params.seq_ids || !params.visible_blocks || !params.logits_workspace) {
        throw std::invalid_argument("qsa_index_score: null required buffer pointer");
    }
    const int num_sms = q4_get_device_sm_count();
    if (params.num_queries == 1 || params.num_queries <= params.num_seqs) {
        // 解码路径（每序列 1 个查询）：每线程块 1 个查询，256 位读取 + 2 级 K 预取 + 提前启动。
        const int grid_x = params.num_queries;
        const int raw_y64 = (params.max_visible_blocks + 63) / 64;
        if (grid_x * raw_y64 < num_sms) {
            constexpr int kBlocksPerCta = 16;  // 每线程块 1 个线程束，用于在短上下文或 M=1 解码时铺开到各 SM
            const int raw_y16 = (params.max_visible_blocks + kBlocksPerCta - 1) / kBlocksPerCta;
            const int grid_y = std::min(raw_y16, std::max(1, (num_sms * 4) / grid_x));
            launch_pdl_kernel_ex(qsa_index_score_1q_kernel<1>, dim3(grid_x, grid_y), dim3(32), stream,
                                 params);
        } else {
            const int grid_y = std::min(raw_y64, std::max(1, (num_sms * 4) / grid_x));
            launch_pdl_kernel_ex(qsa_index_score_1q_kernel<4>, dim3(grid_x, grid_y), dim3(128), stream,
                                 params);
        }
        return;
    }
    constexpr int kBlocksPerCta = 64;  // 4 warps * 16 blocks (mma M=16)
    const int raw_grid_y = (params.max_visible_blocks + kBlocksPerCta - 1) / kBlocksPerCta;
    const int safe_seqs = std::max(1, params.num_seqs);
    if (params.num_queries >= 32 && params.num_queries >= safe_seqs * 16) {
        // 预填充 / 大规模同序列验证路径：每线程块 32 个查询共享内存复用 K（8 个线程束 × 4 查询，K 复用 16 倍）。
        const int grid_x = (params.num_queries + 31) / 32;
        const int grid_y = std::min(raw_grid_y, std::max(1, (num_sms * 3) / std::max(1, grid_x)));
        launch_pdl_kernel_ex(qsa_index_score_32q_kernel, dim3(grid_x, grid_y), dim3(256), stream,
                             params);
        return;
    }
    if (params.num_queries <= 64 && params.num_seqs > 1) {
        // 按序列分组的多查询验证路径（B=1..8，M=2..64，同时兼容步优先 [0,1,0,1,...] 与序列优先 [0,0,0,0,1,1,1,1]）：
        // 在每序列最多 4 个（2 级预取，每 SM 6 个线程块）或 8 个（K 复用 8 倍，每 SM 5 个线程块）查询间共享 FP8 K，
        // 配合递增翻页与绕过一级缓存、128 字节粒度的 256 位流式读取。
        const int grid_x = params.num_seqs;
        const int grid_y = std::min(raw_grid_y, std::max(1, (num_sms * 4) / std::max(1, grid_x)));
        if (params.num_queries <= safe_seqs * 4) {
            launch_pdl_kernel_ex(qsa_index_score_byseq_kernel<true>, dim3(grid_x, grid_y), dim3(128),
                                 stream, params);
        } else {
            launch_pdl_kernel_ex(qsa_index_score_byseq_kernel<false>, dim3(grid_x, grid_y), dim3(128),
                                 stream, params);
        }
        return;
    }
    if (params.num_queries <= safe_seqs * 4) {
        // MTP 验证路径（B=1..8 且 K+1 ∈ {2,3,4}，含 B=8 K=3 M=32）：每线程块 4 个查询配合 2 级 K 预取。
        const int grid_x = (params.num_queries + 3) / 4;
        const int grid_y = std::min(raw_grid_y, std::max(1, (num_sms * 4) / std::max(1, grid_x)));
        launch_pdl_kernel_ex(qsa_index_score_4q_kernel, dim3(grid_x, grid_y), dim3(128), stream,
                             params);
        return;
    }
    // 中等规模多查询路径（每序列 5..15 个查询，如 B=1 K+1=5）：每线程块 8 个查询寄存器共享 K。
    const int grid_x = (params.num_queries + 7) / 8;
    const int grid_y = std::min(raw_grid_y, std::max(1, (num_sms * 4) / std::max(1, grid_x)));
    launch_pdl_kernel_ex(qsa_index_score_8q_kernel, dim3(grid_x, grid_y), dim3(128), stream, params);
}

void qsa_ensure_topk_split_workspace() {
    ensure_qsa_sm120_smem_carveout();
}

void qsa_topk512(const QsaIndexParams& params, cudaStream_t stream) {
    if (params.num_queries <= 0) return;
    const bool skip_scores = (params.max_visible_blocks > 0 && params.max_visible_blocks <= kQsaTopKBlocks);
    if (!params.visible_blocks || !params.selected_blocks || (!skip_scores && !params.logits_workspace)) {
        throw std::invalid_argument("qsa_topk512: null required buffer pointer");
    }
    const int num_sms = q4_get_device_sm_count();
    const int max_vis_hint = (params.max_visible_blocks > 0)
        ? params.max_visible_blocks
        : params.logits_stride;
    if (max_vis_hint > 0 && max_vis_hint <= 2048) {
        launch_pdl_kernel_ex(qsa_topk512_reg_kernel<256, 1, 1>, dim3(params.num_queries), dim3(256),
                             stream, params);
    } else if (max_vis_hint > 0 && max_vis_hint <= 4096) {
        launch_pdl_kernel_ex(qsa_topk512_reg_kernel<512, 1, 2>, dim3(params.num_queries), dim3(512),
                             stream, params);
    } else if (max_vis_hint > 0 && max_vis_hint <= 8192 && params.num_queries > num_sms) {
        launch_pdl_kernel_ex(qsa_topk512_reg_kernel<512, 2, 2>, dim3(params.num_queries), dim3(512),
                             stream, params);
    } else if (max_vis_hint > 0 &&
               (max_vis_hint <= 16384 || (max_vis_hint <= 32768 && params.num_queries <= num_sms))) {
        launch_pdl_kernel_ex(qsa_topk512_reg_kernel<1024, 4, 4>, dim3(params.num_queries), dim3(1024),
                             stream, params);
    } else if (qsa_topk_split_cta_enabled() &&
               params.num_queries <= kQsaTopkSplitMaxQueries &&
               max_vis_hint >= 65536) {
        const int split_s_override = qsa_topk_split_s_override();
        const int auto_split_s = (max_vis_hint >= 262144) ? 128
                               : ((max_vis_hint >= 131072) ? 32 : 16);
        const int split_s = (split_s_override > 0) ? split_s_override : auto_split_s;
        launch_pdl_kernel_ex(qsa_topk512_split_pivot_kernel,
                             dim3(params.num_queries), dim3(1024), stream, params);
        launch_pdl_kernel_ex(qsa_topk512_split_scan_kernel,
                             dim3(params.num_queries, split_s), dim3(256), stream, params);
        launch_pdl_kernel_ex(qsa_topk512_split_finalize_kernel,
                             dim3(params.num_queries), dim3(1024), stream, params);
    } else {
        ensure_qsa_sm120_smem_carveout();
        if (params.num_queries <= num_sms && qsa_topk_large_use_1024()) {
            launch_pdl_kernel_ex(qsa_topk512_large_kernel<1024>, dim3(params.num_queries),
                                 dim3(1024), stream, params);
        } else {
            launch_pdl_kernel_ex(qsa_topk512_large_kernel<512>, dim3(params.num_queries),
                                 dim3(512), stream, params);
        }
    }
}

void qsa_index_select(const QsaIndexParams& params, cudaStream_t stream) {
    if (params.num_queries <= 0) return;
    if (params.max_visible_blocks > kQsaTopKBlocks) {
        qsa_index_score(params, stream);
    }
    qsa_topk512(params, stream);
}

void qsa_sparse_attn_decode(const QsaAttnParams& params, cudaStream_t stream, int reduction_rows) {
    if (params.num_queries <= 0) return;
    if (params.split_k < 1) {
        throw std::invalid_argument("qsa_sparse_attn_decode: split_k must be >= 1");
    }
    if (!params.q || !params.gate || !params.main_kv_cache ||
        !params.block_table || !params.seq_ids || !params.positions || !params.out) {
        throw std::invalid_argument("qsa_sparse_attn_decode: null required buffer pointer");
    }
    if (params.split_k > 1 &&
        (!params.partial_acc || !params.partial_m || !params.partial_l)) {
        throw std::invalid_argument("qsa_sparse_attn_decode: split_k > 1 requires partial buffers");
    }

    ensure_qsa_sm120_smem_carveout();
    const bool identity_sel = (params.selected_blocks == nullptr);
    if (params.split_k == 1) {
        if (params.num_queries == 1 || params.num_queries <= params.num_seqs) {
            const dim3 grid(params.num_queries, kQsaNumKVHeads);
            if (identity_sel) {
                launch_pdl_kernel_ex(qsa_sparse_attn_tc_1q_kernel<false, true>, grid, dim3(256), stream,
                                     params);
            } else {
                launch_pdl_kernel_ex(qsa_sparse_attn_tc_1q_kernel<false, false>, grid, dim3(256), stream,
                                     params);
            }
            return;
        }
        qsa_sparse_attn_prefill(params, stream);
        return;
    }

    QsaAttnParams eff = params;
    eff.split_k = qsa_effective_split_k(reduction_rows, params.split_k, q4_get_device_sm_count());

    // 所有解码与 MTP 验证批大小均使用 SM120 BF16 张量核心 Split-K 与提前启动链式调度。
    const dim3 grid_split(eff.num_queries, kQsaNumKVHeads, eff.split_k);
    if (identity_sel) {
        launch_pdl_kernel_ex(qsa_sparse_attn_tc_1q_kernel<true, true>, grid_split, dim3(256), stream, eff);
    } else {
        launch_pdl_kernel_ex(qsa_sparse_attn_tc_1q_kernel<true, false>, grid_split, dim3(256), stream, eff);
    }

    // 按单轮 SM 容量对齐的 D 维拆分 FlashDecoding 归约（M=1..5 时不超过 188 个线程块），支持 SM120 提前启动：
    //   M=1 -> dsplit=8（128 个线程块），M=2 -> dsplit=4（128 个线程块），
    //   M=3..5 -> dsplit=2（96..160 个线程块，128 位 float4 读取，零寄存器溢出）。
    // A speculative verify launches all queries but each row must sum the
    // same partial results, in the same order, as the target decode batch.
    if (reduction_rows == 1 && eff.split_k >= 20) {
        const dim3 grid_reduce(eff.num_queries, kQsaNumQHeads, 8);
        if (eff.num_queries == 1) {
            launch_pdl_kernel_ex(qsa_sparse_attn_decode_reduce_dsplit_kernel<4, 8, true>,
                                 grid_reduce, dim3(128), stream, eff);
        } else {
            launch_pdl_kernel_ex(qsa_sparse_attn_decode_reduce_dsplit_kernel<4, 8>,
                                 grid_reduce, dim3(128), stream, eff);
        }
    } else if (reduction_rows == 2 && eff.split_k >= 12) {
        const dim3 grid_reduce(eff.num_queries, kQsaNumQHeads, 4);
        launch_pdl_kernel_ex(qsa_sparse_attn_decode_reduce_dsplit_kernel<4, 4>,
                             grid_reduce, dim3(128), stream, eff);
    } else if (reduction_rows >= 3 && reduction_rows <= 5 && eff.split_k >= 12) {
        const dim3 grid_reduce(eff.num_queries, kQsaNumQHeads, 2);
        launch_pdl_kernel_ex(qsa_sparse_attn_decode_reduce_dsplit_kernel<4, 2>,
                             grid_reduce, dim3(128), stream, eff);
    } else {
        const dim3 grid_reduce(eff.num_queries, kQsaNumQHeads);
        if (eff.split_k >= 20) {
            launch_pdl_kernel_ex(qsa_sparse_attn_decode_reduce_kernel<8>,
                                 grid_reduce, dim3(256), stream, eff);
        } else if (eff.split_k >= 8) {
            launch_pdl_kernel_ex(qsa_sparse_attn_decode_reduce_kernel<4>,
                                 grid_reduce, dim3(128), stream, eff);
        } else if (eff.split_k >= 4) {
            launch_pdl_kernel_ex(qsa_sparse_attn_decode_reduce_kernel<2>,
                                 grid_reduce, dim3(64), stream, eff);
        } else if (eff.split_k == 2) {
            launch_pdl_kernel_ex(qsa_sparse_attn_decode_reduce_sk2_kernel,
                                 grid_reduce, dim3(32), stream, eff);
        } else {
            launch_pdl_kernel_ex(qsa_sparse_attn_decode_reduce_kernel<1>,
                                 grid_reduce, dim3(32), stream, eff);
        }
    }
}

void qsa_sparse_attn_decode(const QsaAttnParams& params, cudaStream_t stream) {
    qsa_sparse_attn_decode(params, stream, params.num_queries);
}

void qsa_sparse_attn_prefill(const QsaAttnParams& params, cudaStream_t stream) {
    if (params.num_queries <= 0) return;
    if (!params.q || !params.gate || !params.main_kv_cache ||
        !params.block_table || !params.seq_ids || !params.positions || !params.out) {
        throw std::invalid_argument("qsa_sparse_attn_prefill: null required buffer pointer");
    }
    ensure_qsa_sm120_smem_carveout();
    const bool identity_sel = (params.selected_blocks == nullptr);
    if (params.num_queries == 1) {
        const dim3 grid(1, kQsaNumKVHeads);
        if (identity_sel) {
            launch_pdl_kernel_ex(qsa_sparse_attn_tc_1q_kernel<false, true>, grid, dim3(256), stream, params);
        } else {
            launch_pdl_kernel_ex(qsa_sparse_attn_tc_1q_kernel<false, false>, grid, dim3(256), stream, params);
        }
        return;
    }
    if (params.num_queries >= 600) {
        const dim3 grid((params.num_queries + 3) / 4, kQsaNumKVHeads);
        if (identity_sel) {
            launch_pdl_kernel_ex(qsa_sparse_attn_prefill_4q_kernel<true>, grid, dim3(256), stream, params);
        } else {
            launch_pdl_kernel_ex(qsa_sparse_attn_prefill_4q_kernel<false>, grid, dim3(256), stream, params);
        }
        return;
    }
    const dim3 grid((params.num_queries + 1) / 2, kQsaNumKVHeads);
    if (identity_sel) {
        launch_pdl_kernel_ex(qsa_sparse_attn_prefill_kernel<true>, grid, dim3(128), stream, params);
    } else {
        launch_pdl_kernel_ex(qsa_sparse_attn_prefill_kernel<false>, grid, dim3(128), stream, params);
    }
}

}  // namespace q4::engine
