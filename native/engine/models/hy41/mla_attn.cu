#include "engine/models/hy41/mla_attn.hpp"

#if defined(__CUDACC__)

#include "cuda.hpp"
#include "engine/core/cuda_raii.hpp"
#include "engine/ops/sm120_primitives.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace q4::engine::hy41 {
namespace {

using BF16 = __nv_bfloat16;
using Word = uint32_t;

inline bool hy41_env_flag_enabled(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return default_val;
    }
    return !(v[0] == '0' && v[1] == '\0');
}

inline int hy41_env_int(const char* name, int default_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return default_val;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || parsed < 0 || parsed > 1000000) {
        return default_val;
    }
    return static_cast<int>(parsed);
}

template <auto Fn>
inline void hy41_ensure_max_dynamic_smem(size_t smem_bytes) {
    static std::atomic<size_t> configured_bytes{0u};
    const size_t prev = configured_bytes.load(std::memory_order_relaxed);
    if (prev >= smem_bytes) {
        return;
    }
    Q4_CHECK(cudaFuncSetAttribute(
        Fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    size_t cur = prev;
    while (cur < smem_bytes &&
           !configured_bytes.compare_exchange_weak(
               cur, smem_bytes, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

inline constexpr float kLog2E = 1.4426950408889634074f;
inline constexpr float kLn2 = 0.6931471805599453094f;
inline constexpr int kMlaInternalMaxPartials = 3072; // ~6 MiB static device BSS (0 cudaMalloc, 0 leak)
inline constexpr int kMlaMaxSplits = 256;

// Static device partial buffers used by Split-KV FlashMLA when caller passes no workspace.
// Zero cudaMalloc -> zero leak under compute-sanitizer --leak-check full and 100% CUDA Graph safe.
__device__ alignas(256) float g_mla_split_o[kMlaInternalMaxPartials * 512];
__device__ alignas(256) float g_mla_split_m[kMlaInternalMaxPartials];
__device__ alignas(256) float g_mla_split_l[kMlaInternalMaxPartials];

// -----------------------------------------------------------------------------
// Host-computed exact non-negative 32-bit FastDivMod (0 CALL.REL.NOINC on device)
// -----------------------------------------------------------------------------
struct HostFastDivMod {
    int32_t divisor = 1;
    uint32_t mul = 0u;
    int32_t shift = 0;
    int32_t pow2_mask = 0; // >= 0 when divisor is a power of 2

    static HostFastDivMod make(int32_t d) noexcept {
        HostFastDivMod dm{};
        dm.divisor = (d > 0) ? d : 1;
        if ((dm.divisor & (dm.divisor - 1)) == 0) {
            dm.pow2_mask = dm.divisor - 1;
            int sh = 0;
            int v = dm.divisor;
            while (v > 1) {
                v >>= 1;
                ++sh;
            }
            dm.shift = sh;
            dm.mul = 0u;
        } else {
            dm.pow2_mask = -1;
            const uint32_t ud = static_cast<uint32_t>(dm.divisor);
            int l = 0;
            uint32_t tmp = ud - 1u;
            while (tmp > 0u) {
                tmp >>= 1;
                ++l;
            }
            const uint64_t one = 1ULL;
            const uint64_t m = ((one << (32 + l)) - one) / ud + one;
            dm.mul = static_cast<uint32_t>(m - (one << 32));
            dm.shift = l - 1;
        }
        return dm;
    }

    __device__ __forceinline__ int32_t div(int32_t x) const {
        if (pow2_mask >= 0) {
            return x >> shift;
        }
        const uint32_t ux = static_cast<uint32_t>(x);
        const uint32_t t = __umulhi(ux, mul);
        return static_cast<int32_t>((t + ((ux - t) >> 1)) >> shift);
    }

    __device__ __forceinline__ void divmod(int32_t x, int32_t& q, int32_t& r) const {
        if (pow2_mask >= 0) {
            q = x >> shift;
            r = x & pow2_mask;
        } else {
            const uint32_t ux = static_cast<uint32_t>(x);
            const uint32_t t = __umulhi(ux, mul);
            q = static_cast<int32_t>((t + ((ux - t) >> 1)) >> shift);
            r = x - q * divisor;
        }
    }
};

// -----------------------------------------------------------------------------
// SM120 PDL, Vectorized Load/Store, Math, FP8 Dequant, and Tensor Core Helpers
// -----------------------------------------------------------------------------
__device__ __forceinline__ void mla_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
    asm volatile("" ::: "memory");
#endif
}

__device__ __forceinline__ void mla_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("" ::: "memory");
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename KernelFn, typename... Args>
inline void launch_mla_pdl(
    KernelFn fn,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    Args... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    Q4_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

__device__ __forceinline__ float dev_ex2_ftz(float x) {
    float res;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(x));
    return res;
}

__device__ __forceinline__ float dev_exp2_f32(float x) {
    float res;
    asm("ex2.approx.f32 %0, %1;" : "=f"(res) : "f"(x));
    return res;
}

__device__ __forceinline__ float dev_exp_nonpos(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    return dev_ex2_ftz(x * kLog2E);
}

__device__ __forceinline__ float dev_log_pos(float x) {
    float lg2;
    asm("lg2.approx.f32 %0, %1;" : "=f"(lg2) : "f"(x));
    return lg2 * kLn2;
}

__device__ __forceinline__ float dev_rcp_pos(float d) {
    // 1 Newton-Raphson step on rcp.approx.f32 -> ~23-bit IEEE accuracy, zero CALL.REL.
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = r * fmaf(-d, r, 2.0f);
    return r;
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    // Single-MUFU SM120 sigmoid: 0.5 + 0.5 * tanh(0.5 * x), 0 CALL, 0 branch.
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float row4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

__device__ __forceinline__ float row4_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ Word dev_pack_bf16x2(float a, float b) {
    Word out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint16_t dev_f32x2_to_e4m3x2(float v0, float v1) {
    uint16_t pair = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(v1), "f"(v0));
    return pair;
}

// Converts 16 FP8 E4M3FN bytes (packed in uint4) with one FP32 group scale into 16 BF16 (2x uint4).
__device__ __forceinline__ void dev_dequant_fp8x16_to_bf16x16(
    uint4 raw, float sc, uint4& out0, uint4& out1) {
    auto cvt4 = [sc](uint32_t w, uint32_t& b_lo, uint32_t& b_hi) {
        uint32_t h0, h1;
        const uint16_t p0 = static_cast<uint16_t>(w & 0xFFFFu);
        const uint16_t p1 = static_cast<uint16_t>(w >> 16);
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(p0));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(p1));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        b_lo = dev_pack_bf16x2(f0.x * sc, f0.y * sc);
        b_hi = dev_pack_bf16x2(f1.x * sc, f1.y * sc);
    };
    cvt4(raw.x, out0.x, out0.y);
    cvt4(raw.y, out0.z, out0.w);
    cvt4(raw.z, out1.x, out1.y);
    cvt4(raw.w, out1.z, out1.w);
}

// Streaming L1-bypass + L2-retain 128-bit and 256-bit loads (ideal for KV cache and shared weights).
__device__ __forceinline__ uint4 ld_global_na_en_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ld_global_na_en_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::128B.v8.u32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

__device__ __forceinline__ uint4 ld_global_ca_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::evict_normal.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ld_global_ca_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::evict_normal.v8.u32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kGroups>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kGroups) : "memory");
}

__device__ __forceinline__ uint4 ld_global_ef_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ld_global_ef_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.v8.u32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

__device__ __forceinline__ float ld_global_ef_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.L1::evict_first.f32 %0, [%1];"
                 : "=f"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ldmatrix_x2_b16(
    Word& r0, Word& r1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    Word& r0, Word& r1, Word& r2, Word& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

// Bank-conflict-free SMEM XOR swizzles (8-BF16 / 16-byte chunk granularity).
__device__ __forceinline__ int swz128(int row, int col) {
    return ((col >> 3) ^ (row & 7)) << 3;
}

__device__ __forceinline__ int swz256(int row, int col) {
    return (col & 128) | ((((col & 127) >> 3) ^ (row & 7)) << 3);
}

__device__ __forceinline__ int swz64(int row, int col) {
    return ((col >> 3) ^ (row & 7)) << 3;
}

__device__ __forceinline__ int swz32(int row, int col) {
    return ((col >> 3) ^ (row & 3)) << 3;
}

__device__ __forceinline__ int swz16(int row, int col) {
    return ((col >> 3) ^ ((row >> 2) & 1)) << 3;
}

// Range-reduced sin/cos using FP64 round-to-nearest + MUFU.SIN/COS (0 stack, 0 CALL.REL).
__device__ __forceinline__ void dev_mrope_sincos(
    int32_t pos, float inv_freq, float& sin_out, float& cos_out) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi = 6.28318530717958647693;
    const double raw = static_cast<double>(pos) * static_cast<double>(inv_freq);
    double turns;
    asm("cvt.rni.f64.f64 %0, %1;" : "=d"(turns) : "d"(raw * kInvTwoPi));
    const double reduced = raw - turns * kTwoPi;
    __sincosf(static_cast<float>(reduced), &sin_out, &cos_out);
}

// Branchless interleaved 3D M-RoPE axis selection for pair_idx in [0, 32).
__device__ __forceinline__ int dev_mrope_axis_for_pair(int pair_idx) {
    if (pair_idx >= 0 && pair_idx < 30) {
        const int q3 = (pair_idx * 11) >> 5; // exact floor(p / 3) for 0 <= p < 30
        return pair_idx - q3 * 3;
    }
    return 0;
}

__device__ __forceinline__ int dev_kv_physical_slot(
    const int32_t* page_table, const HostFastDivMod& page_dm, int page_size, int logical_pos) {
    if (page_table == nullptr || page_size <= 0) {
        return logical_pos;
    }
    int page_idx = 0;
    int page_off = 0;
    page_dm.divmod(logical_pos, page_idx, page_off);
    return __ldg(&page_table[page_idx]) * page_size + page_off;
}

__device__ __forceinline__ uint32_t dev_float_to_ordered_u32(float v) {
    uint32_t u = __float_as_uint(v);
    const bool is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    if (u == 0x80000000u) {
        u = 0u; // canonicalize -0.0f == +0.0f
    }
    const uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u;
    return is_nan ? 0u : (u ^ mask);
}

// -----------------------------------------------------------------------------
// 1. Interleaved 3D M-RoPE kernel (vectorized BF16x2 + uint4 copy, 0 CALL.REL)
// -----------------------------------------------------------------------------
__global__ void hy41_mrope_kernel(
    const BF16* __restrict__ in,
    BF16* __restrict__ out,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    int num_tokens,
    int num_heads,
    HostFastDivMod heads_dm,
    int head_dim,
    int rope_offset,
    int rope_dim,
    float neg_two_log2_theta_over_d,
    bool copy_non_rope) {
    const int head_linear = static_cast<int>(blockIdx.x);
    if (head_linear >= num_tokens * num_heads) {
        return;
    }
    const int t = heads_dm.div(head_linear);
    const int32_t pt = __ldg(&pos_t[t]);
    const int32_t ph = (pos_h != nullptr) ? __ldg(&pos_h[t]) : pt;
    const int32_t pw = (pos_w != nullptr) ? __ldg(&pos_w[t]) : pt;

    const size_t base = static_cast<size_t>(head_linear) * static_cast<size_t>(head_dim);
    const BF16* src = in + base;
    BF16* dst = out + base;
    const int tid = static_cast<int>(threadIdx.x);

    if (copy_non_rope) {
        const bool vec8_ok = ((head_dim & 7) == 0) && ((rope_offset & 7) == 0) &&
                             ((rope_dim & 7) == 0) &&
                             ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
        if (vec8_ok) {
            const int n_u4 = head_dim >> 3;
            const int r_lo = rope_offset >> 3;
            const int r_hi = (rope_offset + rope_dim) >> 3;
            for (int c = tid; c < n_u4; c += static_cast<int>(blockDim.x)) {
                if (c < r_lo || c >= r_hi) {
                    reinterpret_cast<uint4*>(dst)[c] = ld_global_ca_u4(src + (c << 3));
                }
            }
        } else {
            for (int d = tid; d < head_dim; d += static_cast<int>(blockDim.x)) {
                if (d < rope_offset || d >= rope_offset + rope_dim) {
                    dst[d] = src[d];
                }
            }
        }
    }

    const int num_pairs = rope_dim >> 1;
    const bool pair_aligned = ((rope_offset & 1) == 0) &&
                              ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u);
    for (int p = tid; p < num_pairs; p += static_cast<int>(blockDim.x)) {
        const int axis = dev_mrope_axis_for_pair(p);
        const int32_t pos = (axis == 1) ? ph : ((axis == 2) ? pw : pt);
        const float inv_freq = dev_exp2_f32(static_cast<float>(p) * neg_two_log2_theta_over_d);
        float s = 0.0f;
        float c = 1.0f;
        dev_mrope_sincos(pos, inv_freq, s, c);

        const int i0 = rope_offset + (p << 1);
        float x0, x1;
        if (pair_aligned) {
            const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + i0));
            x0 = xf.x;
            x1 = xf.y;
            const float y0 = fmaf(x0, c, -x1 * s);
            const float y1 = fmaf(x1, c, x0 * s);
            *reinterpret_cast<Word*>(dst + i0) = dev_pack_bf16x2(y0, y1);
        } else {
            x0 = __bfloat162float(src[i0]);
            x1 = __bfloat162float(src[i0 + 1]);
            dst[i0] = __float2bfloat16(fmaf(x0, c, -x1 * s));
            dst[i0 + 1] = __float2bfloat16(fmaf(x1, c, x0 * s));
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Vectorized KV Cache append & fused KV prep kernels (single-seq & batched)
// -----------------------------------------------------------------------------
__global__ void hy41_kv_cache_append_bf16_kernel(
    const BF16* __restrict__ compressed_kv,
    BF16* __restrict__ kv_bf16,
    const int32_t* __restrict__ page_table,
    HostFastDivMod page_dm,
    int page_size,
    int start_pos,
    int num_new) {
    constexpr int kComp = static_cast<int>(Hy41Config::kKvCompressedDim); // 576 = 72 * uint4
    const int t = static_cast<int>(blockIdx.x);
    if (t >= num_new) {
        return;
    }
    const int slot = dev_kv_physical_slot(page_table, page_dm, page_size, start_pos + t);
    const BF16* src = compressed_kv + static_cast<size_t>(t) * kComp;
    BF16* dst = kv_bf16 + static_cast<size_t>(slot) * kComp;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < (kComp >> 3)) {
        reinterpret_cast<uint4*>(dst)[tid] = ld_global_ca_u4(src + (tid << 3));
    }
}

// 256 threads per token: 4 groups x 64 threads, each thread handles 1 adjacent BF16 pair -> e4m3x2.
__global__ void hy41_kv_cache_append_fp8_kernel(
    const BF16* __restrict__ compressed_kv,
    uint8_t* __restrict__ latent_fp8,
    float* __restrict__ latent_scales,
    BF16* __restrict__ k_rope_bf16,
    const int32_t* __restrict__ page_table,
    HostFastDivMod page_dm,
    int page_size,
    int start_pos,
    int num_new) {
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);      // 512
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim);   // 64
    constexpr int kComp = static_cast<int>(Hy41Config::kKvCompressedDim); // 576
    const int t = static_cast<int>(blockIdx.x);
    if (t >= num_new) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int slot = dev_kv_physical_slot(page_table, page_dm, page_size, start_pos + t);
    const BF16* src = compressed_kv + static_cast<size_t>(t) * kComp;

    __shared__ float s_group_max[8];
    const int group = tid >> 6;  // 0..3
    const int in_grp = tid & 63; // 0..63
    const float2 vf =
        __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(src)[tid]);
    float local_max = fmaxf(fabsf(vf.x), fabsf(vf.y));
    local_max = warp_reduce_max_f32(local_max);
    const int warp_id = tid >> 5;
    if ((tid & 31) == 0) {
        s_group_max[warp_id] = local_max;
    }
    __syncthreads();

    const float gmax = fmaxf(s_group_max[group * 2], s_group_max[group * 2 + 1]);
    const float scale = fmaxf(gmax * (1.0f / kMlaKvFp8Max), 1.0e-12f);
    const float inv_scale = dev_rcp_pos(scale);

    uint16_t* dst_fp8_x2 =
        reinterpret_cast<uint16_t*>(latent_fp8 + static_cast<size_t>(slot) * kLora);
    dst_fp8_x2[tid] = dev_f32x2_to_e4m3x2(vf.x * inv_scale, vf.y * inv_scale);
    if (in_grp == 0) {
        latent_scales[static_cast<size_t>(slot) * kMlaKvFp8ScaleGroups + group] = scale;
    }
    if (tid < (kRope >> 3)) {
        reinterpret_cast<uint4*>(k_rope_bf16 + static_cast<size_t>(slot) * kRope)[tid] =
            ld_global_ca_u4(src + kLora + (tid << 3));
    }
}

// Fused KV prep (RMSNorm [0..511] + 3D M-RoPE [512..575]) + optional BF16/FP8 paged write.
// Supports both single-sequence (kBatched=false) and multi-sequence graph-safe batched mode.
template <bool kBatched>
__global__ void hy41_kv_prep_and_append_kernel(
    const BF16* __restrict__ kv_a_raw,
    const BF16* __restrict__ kv_a_norm_weight,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    BF16* __restrict__ out_bf16_576,
    int has_cache,
    int is_fp8_cache,
    BF16* __restrict__ cache_bf16,
    uint8_t* __restrict__ cache_fp8,
    float* __restrict__ cache_scales,
    BF16* __restrict__ cache_k_rope,
    const int32_t* __restrict__ page_tables,
    int max_pages_per_seq,
    HostFastDivMod page_dm,
    int page_size,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_page_table_rows,
    const int32_t* __restrict__ dev_write_positions,
    int start_pos,
    int num_new,
    int kv_a_row_stride,
    float rms_eps,
    float neg_two_log2_theta_over_d) {
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);      // 512
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim);   // 64
    constexpr int kComp = static_cast<int>(Hy41Config::kKvCompressedDim); // 576

    const int t = static_cast<int>(blockIdx.x);
    if (t >= num_new) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const BF16* src = kv_a_raw + static_cast<size_t>(t) * static_cast<size_t>(kv_a_row_stride);
    const bool src_pair_aligned = ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u);

    // 1. RMSNorm over [0..511]: each thread handles adjacent pair (2*tid, 2*tid+1).
    __shared__ float s_red[8];
    const int group = tid >> 6;  // 0..3
    const int in_grp = tid & 63; // 0..63
    float2 xf;
    if (src_pair_aligned) {
        xf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(src)[tid]);
    } else {
        xf = make_float2(__bfloat162float(src[tid << 1]), __bfloat162float(src[(tid << 1) + 1]));
    }
    float sq = fmaf(xf.x, xf.x, xf.y * xf.y);
    sq = warp_reduce_sum_f32(sq);
    const int warp_id = tid >> 5;
    if ((tid & 31) == 0) {
        s_red[warp_id] = sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float total_sq = (tid < 8) ? s_red[tid] : 0.0f;
        total_sq = warp_reduce_sum_f32(total_sq);
        if (tid == 0) {
            s_red[0] = rsqrtf(total_sq * (1.0f / static_cast<float>(kLora)) + rms_eps);
        }
    }
    __syncthreads();

    const float rrms = s_red[0];
    const float2 wf =
        __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(kv_a_norm_weight)[tid]);
    // Exact HYV4FlashRMSNorm rounding: weight * bf16(x * rrms).
    const float n0 = __bfloat162float(__float2bfloat16(xf.x * rrms)) * wf.x;
    const float n1 = __bfloat162float(__float2bfloat16(xf.y * rrms)) * wf.y;
    const Word b_pair = dev_pack_bf16x2(n0, n1);

    // 2. 3D M-RoPE over [512..575] (first 32 threads handle 32 pairs).
    __shared__ Word s_rope_pair[32];
    if (tid < 32) {
        const int32_t pt = __ldg(&pos_t[t]);
        const int32_t ph = (pos_h != nullptr) ? __ldg(&pos_h[t]) : pt;
        const int32_t pw = (pos_w != nullptr) ? __ldg(&pos_w[t]) : pt;
        const int axis = dev_mrope_axis_for_pair(tid);
        const int32_t pos = (axis == 1) ? ph : ((axis == 2) ? pw : pt);
        const float inv_freq = dev_exp2_f32(static_cast<float>(tid) * neg_two_log2_theta_over_d);
        float s = 0.0f;
        float c = 1.0f;
        dev_mrope_sincos(pos, inv_freq, s, c);
        float2 rf;
        if (src_pair_aligned) {
            rf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(src + kLora)[tid]);
        } else {
            rf = make_float2(__bfloat162float(src[kLora + (tid << 1)]),
                             __bfloat162float(src[kLora + (tid << 1) + 1]));
        }
        const float y0 = fmaf(rf.x, c, -rf.y * s);
        const float y1 = fmaf(rf.y, c, rf.x * s);
        s_rope_pair[tid] = dev_pack_bf16x2(y0, y1);
    }
    __syncthreads();

    // 3. Optional contiguous BF16 [num_new, 576] output.
    if (out_bf16_576 != nullptr) {
        BF16* dst = out_bf16_576 + static_cast<size_t>(t) * kComp;
        reinterpret_cast<Word*>(dst)[tid] = b_pair;
        if (tid < 32) {
            reinterpret_cast<Word*>(dst + kLora)[tid] = s_rope_pair[tid];
        }
    }

    // 4. Optional paged KV cache write (BF16 or FP8).
    if (has_cache) {
        int32_t logical_pos = start_pos + t;
        const int32_t* pt_ptr = page_tables;
        if constexpr (kBatched) {
            logical_pos = __ldg(&dev_write_positions[t]);
            if (logical_pos < 0) {
                return;
            }
            if (page_tables != nullptr && max_pages_per_seq > 0) {
                const int seq = (token_to_seq != nullptr) ? __ldg(&token_to_seq[t]) : t;
                const int pt_row =
                    (seq_page_table_rows != nullptr) ? __ldg(&seq_page_table_rows[seq]) : seq;
                pt_ptr = page_tables + static_cast<size_t>(pt_row) * max_pages_per_seq;
            }
        }
        const int slot = dev_kv_physical_slot(pt_ptr, page_dm, page_size, logical_pos);
        if (!is_fp8_cache) {
            BF16* dst = cache_bf16 + static_cast<size_t>(slot) * kComp;
            reinterpret_cast<Word*>(dst)[tid] = b_pair;
            if (tid < 32) {
                reinterpret_cast<Word*>(dst + kLora)[tid] = s_rope_pair[tid];
            }
        } else {
            const float2 bf_val = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b_pair));
            float local_max = fmaxf(fabsf(bf_val.x), fabsf(bf_val.y));
            local_max = warp_reduce_max_f32(local_max);
            if ((tid & 31) == 0) {
                s_red[warp_id] = local_max;
            }
            __syncthreads();
            const float gmax = fmaxf(s_red[group * 2], s_red[group * 2 + 1]);
            const float scale = fmaxf(gmax * (1.0f / kMlaKvFp8Max), 1.0e-12f);
            const float inv_scale = dev_rcp_pos(scale);
            uint16_t* dst_fp8_x2 =
                reinterpret_cast<uint16_t*>(cache_fp8 + static_cast<size_t>(slot) * kLora);
            dst_fp8_x2[tid] = dev_f32x2_to_e4m3x2(bf_val.x * inv_scale, bf_val.y * inv_scale);
            if (in_grp == 0) {
                cache_scales[static_cast<size_t>(slot) * kMlaKvFp8ScaleGroups + group] = scale;
            }
            if (tid < 32) {
                reinterpret_cast<Word*>(cache_k_rope + static_cast<size_t>(slot) * kRope)[tid] =
                    s_rope_pair[tid];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Coalesced SMEM-tiled IndexPool 4-to-1 group compression + head weights
// -----------------------------------------------------------------------------
__global__ void hy41_indexpool_compress_groups_kernel(
    const BF16* __restrict__ token_keys,
    const int32_t* __restrict__ group_pos_t,
    const int32_t* __restrict__ group_pos_h,
    const int32_t* __restrict__ group_pos_w,
    const float* __restrict__ w_value,
    const float* __restrict__ w_gate,
    const float* __restrict__ intra_group_ape,
    const float* __restrict__ key_norm_weight,
    BF16* __restrict__ out_group_keys,
    int num_groups,
    float rms_eps,
    float neg_two_log2_theta_over_d) {
    constexpr int kDim = static_cast<int>(Hy41Config::kIndexerHeadDim);     // 128
    constexpr int kRopeDim = static_cast<int>(Hy41Config::kQkRopeHeadDim);  // 64
    constexpr int kNopeDim = kDim - kRopeDim;                               // 64

    const int g = static_cast<int>(blockIdx.x);
    if (g >= num_groups) {
        return;
    }
    const int d = static_cast<int>(threadIdx.x); // 0..127

    // Load 4x128 BF16 token keys into FP32 SMEM via coalesced uint4 loads.
    __shared__ float s_x[4][kDim];
    const BF16* g_src = token_keys + static_cast<size_t>(g) * 4 * kDim;
    if (d < 64) {
        const int slot = d >> 4;     // 0..3
        const int col = (d & 15) * 8;
        const uint4 raw = ld_global_ca_u4(g_src + slot * kDim + col);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        s_x[slot][col + 0] = f0.x; s_x[slot][col + 1] = f0.y;
        s_x[slot][col + 2] = f1.x; s_x[slot][col + 3] = f1.y;
        s_x[slot][col + 4] = f2.x; s_x[slot][col + 5] = f2.y;
        s_x[slot][col + 6] = f3.x; s_x[slot][col + 7] = f3.y;
    }
    __syncthreads();

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float g0 = __ldg(&intra_group_ape[0 * kDim + d]);
    float g1 = __ldg(&intra_group_ape[1 * kDim + d]);
    float g2 = __ldg(&intra_group_ape[2 * kDim + d]);
    float g3 = __ldg(&intra_group_ape[3 * kDim + d]);

    // Tile K=128 in chunks of 16: coalesced float4 global loads into bank-padded SMEM [128][17].
    __shared__ float s_wv[kDim][17];
    __shared__ float s_wg[kDim][17];
    const int load_col4 = (d & 3) * 4; // 4 threads read 16 consecutive floats = 64B coalesced
    const int load_row_base = d >> 2;  // 0..31

    for (int kb = 0; kb < kDim; kb += 16) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = step * 32 + load_row_base;
            const float4 wvf = *reinterpret_cast<const float4*>(w_value + r * kDim + kb + load_col4);
            const float4 wgf = *reinterpret_cast<const float4*>(w_gate + r * kDim + kb + load_col4);
            s_wv[r][load_col4 + 0] = wvf.x;
            s_wv[r][load_col4 + 1] = wvf.y;
            s_wv[r][load_col4 + 2] = wvf.z;
            s_wv[r][load_col4 + 3] = wvf.w;
            s_wg[r][load_col4 + 0] = wgf.x;
            s_wg[r][load_col4 + 1] = wgf.y;
            s_wg[r][load_col4 + 2] = wgf.z;
            s_wg[r][load_col4 + 3] = wgf.w;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float wv = s_wv[d][kk];
            const float wg = s_wg[d][kk];
            const int k = kb + kk;
            const float x0 = s_x[0][k];
            const float x1 = s_x[1][k];
            const float x2 = s_x[2][k];
            const float x3 = s_x[3][k];
            v0 = fmaf(x0, wv, v0);
            v1 = fmaf(x1, wv, v1);
            v2 = fmaf(x2, wv, v2);
            v3 = fmaf(x3, wv, v3);
            g0 = fmaf(x0, wg, g0);
            g1 = fmaf(x1, wg, g1);
            g2 = fmaf(x2, wg, g2);
            g3 = fmaf(x3, wg, g3);
        }
        __syncthreads();
    }

    const float gmax = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
    const float e0 = dev_exp_nonpos(g0 - gmax);
    const float e1 = dev_exp_nonpos(g1 - gmax);
    const float e2 = dev_exp_nonpos(g2 - gmax);
    const float e3 = dev_exp_nonpos(g3 - gmax);
    const float inv_sum = dev_rcp_pos(e0 + e1 + e2 + e3);
    const float pooled = (v0 * e0 + v1 * e1 + v2 * e2 + v3 * e3) * inv_sum;

    __shared__ float s_sq[4];
    float sq = warp_reduce_sum_f32(pooled * pooled);
    const int warp_id = d >> 5;
    if ((d & 31) == 0) {
        s_sq[warp_id] = sq;
    }
    __syncthreads();

    if (d == 0) {
        const float total = (s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3]);
        s_sq[0] = rsqrtf(total * (1.0f / static_cast<float>(kDim)) + rms_eps);
    }
    __syncthreads();

    const float rrms = s_sq[0];
    const BF16 normed_bf16 = __float2bfloat16(pooled * rrms * __ldg(&key_norm_weight[d]));

    BF16* dst = out_group_keys + static_cast<size_t>(g) * kDim;
    __shared__ float s_rot[kRopeDim];
    if (d < kNopeDim) {
        dst[d] = normed_bf16;
    } else {
        s_rot[d - kNopeDim] = __bfloat162float(normed_bf16);
    }
    __syncthreads();

    if (d < 32) {
        const int32_t pt = __ldg(&group_pos_t[g]);
        const int32_t ph = (group_pos_h != nullptr) ? __ldg(&group_pos_h[g]) : pt;
        const int32_t pw = (group_pos_w != nullptr) ? __ldg(&group_pos_w[g]) : pt;
        const int axis = dev_mrope_axis_for_pair(d);
        const int32_t pos = (axis == 1) ? ph : ((axis == 2) ? pw : pt);
        const float inv_freq = dev_exp2_f32(static_cast<float>(d) * neg_two_log2_theta_over_d);
        float s = 0.0f;
        float c = 1.0f;
        dev_mrope_sincos(pos, inv_freq, s, c);
        const float x0 = s_rot[d << 1];
        const float x1 = s_rot[(d << 1) + 1];
        *reinterpret_cast<Word*>(dst + kNopeDim + (d << 1)) =
            dev_pack_bf16x2(fmaf(x0, c, -x1 * s), fmaf(x1, c, x0 * s));
    }
}

// 256-bit v8 vectorized IndexPool head-weights GEMV (small-M and general shapes).
__global__ void hy41_indexpool_head_weights_kernel(
    const BF16* __restrict__ hidden,
    const BF16* __restrict__ w_head_weight,
    float* __restrict__ out_weights,
    int num_queries,
    int hidden_size,
    int num_heads,
    float inv_scale) {
    const int q = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x);
    if (q >= num_queries || h >= num_heads) {
        return;
    }
    const BF16* x_row = hidden + static_cast<size_t>(q) * static_cast<size_t>(hidden_size);
    const BF16* w_row = w_head_weight + static_cast<size_t>(h) * static_cast<size_t>(hidden_size);
    const int tid = static_cast<int>(threadIdx.x);

    auto dot_u4 = [](const uint4& xv, const uint4& wv, float a) -> float {
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        a = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, a));
        a = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, a));
        a = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, a));
        a = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, a));
        return a;
    };

    float acc = 0.0f;
    const int vec16_k = hidden_size >> 4;
    const bool aligned32 = ((reinterpret_cast<uintptr_t>(x_row) & 31u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(w_row) & 31u) == 0u);
    if (aligned32 && vec16_k > 0) {
        for (int i = tid; i < vec16_k; i += static_cast<int>(blockDim.x)) {
            uint4 xa, xb, wa, wb;
            ld_global_ca_v8(x_row + (i << 4), xa, xb);
            ld_global_na_en_v8(w_row + (i << 4), wa, wb);
            acc = dot_u4(xa, wa, acc);
            acc = dot_u4(xb, wb, acc);
        }
        const int tail_start = vec16_k << 4;
        for (int k = tail_start + tid; k < hidden_size; k += static_cast<int>(blockDim.x)) {
            acc = fmaf(__bfloat162float(x_row[k]), __bfloat162float(w_row[k]), acc);
        }
    } else {
        const int vec8_k = hidden_size >> 3;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u);
        if (aligned16 && vec8_k > 0) {
            for (int i = tid; i < vec8_k; i += static_cast<int>(blockDim.x)) {
                const uint4 xv = ld_global_ca_u4(x_row + (i << 3));
                const uint4 wv = ld_global_na_en_u4(w_row + (i << 3));
                acc = dot_u4(xv, wv, acc);
            }
            const int tail_start = vec8_k << 3;
            for (int k = tail_start + tid; k < hidden_size; k += static_cast<int>(blockDim.x)) {
                acc = fmaf(__bfloat162float(x_row[k]), __bfloat162float(w_row[k]), acc);
            }
        } else {
            for (int k = tid; k < hidden_size; k += static_cast<int>(blockDim.x)) {
                acc = fmaf(__bfloat162float(x_row[k]), __bfloat162float(w_row[k]), acc);
            }
        }
    }

    acc = warp_reduce_sum_f32(acc);
    __shared__ float s_red[8];
    const int warp_id = tid >> 5;
    if ((tid & 31) == 0) {
        s_red[warp_id] = acc;
    }
    __syncthreads();
    if (warp_id == 0) {
        float sum = (tid < (static_cast<int>(blockDim.x) >> 5)) ? s_red[tid] : 0.0f;
        sum = warp_reduce_sum_f32(sum);
        if (tid == 0) {
            out_weights[static_cast<size_t>(q) * static_cast<size_t>(num_heads) +
                        static_cast<size_t>(h)] = sum * inv_scale;
        }
    }
}

// High-throughput SM120 BF16 Tensor Core IndexPool head-weights kernel (num_heads == 16,
// hidden_size % 32 == 0, 32B aligned, num_queries >= 64).
// Swaps operands as W[16, K] @ X[8, K]^T so each CTA processes 8 queries x 16 heads (192 CTAs
// on M=1536, reading `hidden` ONCE instead of 16x!), 4 warps split K with 256-bit v8 loads
// and ZERO barriers inside the K-loop, strict FP32 accumulation -> FP32 output directly.
__global__ __launch_bounds__(128, 4) void hy41_indexpool_head_weights_tc_v8_kernel(
    const BF16* __restrict__ hidden,
    const BF16* __restrict__ w_head_weight,
    float* __restrict__ out_weights,
    int num_queries,
    int hidden_size,
    float inv_scale) {
    const int q_base = static_cast<int>(blockIdx.x) * 8;
    if (q_base >= num_queries) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;

    // 6 KiB SMEM: 4 warp-private W[16][32] (4 KiB) + X[8][32] (2 KiB).
    __shared__ alignas(16) BF16 s_w[4][16][32];
    __shared__ alignas(16) BF16 s_x[4][8][32];

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    const int w_r = lane >> 1;          // 0..15
    const int w_c = (lane & 1) << 4;    // 0 or 16 (16 BF16 = 32B -> 1 v8 load!)
    const int x_r = lane >> 2;          // 0..7
    const int x_c = (lane & 3) << 3;    // 0, 8, 16, 24 (8 BF16 = 16B -> 1 uint4 load!)
    const int x_q_idx = q_base + x_r;
    const bool x_valid = (x_q_idx < num_queries);

    const int a_r = lane & 15;
    const int a_c_off = (lane & 16) >> 1;
    const int b_r = lane & 7;
    const int b_c_off = (lane & 8);

    for (int kb = warp * 32; kb < hidden_size; kb += 128) {
        uint4 wa, wb;
        ld_global_na_en_v8(w_head_weight + static_cast<size_t>(w_r) * hidden_size + kb + w_c, wa, wb);
        *reinterpret_cast<uint4*>(&s_w[warp][w_r][swz32(w_r, w_c)]) = wa;
        *reinterpret_cast<uint4*>(&s_w[warp][w_r][swz32(w_r, w_c + 8)]) = wb;

        const uint4 xv = x_valid
                             ? ld_global_ca_u4(hidden + static_cast<size_t>(x_q_idx) * hidden_size + kb + x_c)
                             : zero4;
        *reinterpret_cast<uint4*>(&s_x[warp][x_r][swz32(x_r, x_c)]) = xv;
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16;
            uint4 af;
            ldmatrix_x4_b16(af.x, af.y, af.z, af.w, &s_w[warp][a_r][swz32(a_r, k_off + a_c_off)]);
            Word b0, b1;
            ldmatrix_x2_b16(b0, b1, &s_x[warp][b_r][swz32(b_r, k_off + b_c_off)]);
            mma_m16n8k16_bf16_f32(
                acc.x, acc.y, acc.z, acc.w, af.x, af.y, af.z, af.w, b0, b1);
        }
        __syncwarp();
    }

    // Reduce 4 warps across K -> [8 queries][16 heads] FP32 output.
    __shared__ float s_red[4][8][16];
    const int h0 = lane >> 2;         // 0..7
    const int h1 = h0 + 8;            // 8..15
    const int q0 = (lane & 3) << 1;   // 0, 2, 4, 6
    const int q1 = q0 + 1;            // 1, 3, 5, 7
    s_red[warp][q0][h0] = acc.x;
    s_red[warp][q1][h0] = acc.y;
    s_red[warp][q0][h1] = acc.z;
    s_red[warp][q1][h1] = acc.w;
    __syncthreads();

    const int ql = tid >> 4; // 0..7
    const int h = tid & 15;  // 0..15
    if (q_base + ql < num_queries) {
        const float sum = (s_red[0][ql][h] + s_red[1][ql][h]) +
                          (s_red[2][ql][h] + s_red[3][ql][h]);
        out_weights[static_cast<size_t>(q_base + ql) * 16 + h] = sum * inv_scale;
    }
}

// -----------------------------------------------------------------------------
// 4. Zero-Gather Paged IndexPool BF16 Tensor Core Scoring + 3-Pass Register Top-K
// -----------------------------------------------------------------------------
// With an odd score stride, alternate rows are only 4-byte aligned.
__device__ __forceinline__ void indexpool_store_pair(
    float* row, int col, int valid_groups, float first, float second) {
    if (col >= valid_groups) return;
    float* dst = row + col;
    if (col + 1 < valid_groups && reinterpret_cast<uintptr_t>(dst) % alignof(float2) == 0) {
        *reinterpret_cast<float2*>(dst) = make_float2(first, second);
    } else {
        dst[0] = first;
        if (col + 1 < valid_groups) dst[1] = second;
    }
}

// Evaluates 16-head ReLU weighted group score for 16 groups from Q_reg[8] and swizzled K_smem[16][128].
// Reduces 16 heads via 3 warp shuffles (0 SMEM, 0 barriers); lanes 0..3 write 16 scores.
__device__ __forceinline__ void indexpool_tc_score_16g(
    const uint4 (&q_reg)[8],
    const BF16 (*k_smem)[128],
    float w_lo,
    float w_hi,
    int lane,
    int g_base,
    int valid_groups,
    float* __restrict__ scores_row) {
    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int k_r = (lane & 7) + ((lane & 16) >> 1);
    const int k_c_off = (lane & 8);

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c = ks * 16 + k_c_off;
        uint4 kf;
        ldmatrix_x4_b16(kf.x, kf.y, kf.z, kf.w, &k_smem[k_r][swz128(k_r, c)]);
        mma_m16n8k16_bf16_f32(
            s0.x, s0.y, s0.z, s0.w,
            q_reg[ks].x, q_reg[ks].y, q_reg[ks].z, q_reg[ks].w, kf.x, kf.y);
        mma_m16n8k16_bf16_f32(
            s1.x, s1.y, s1.z, s1.w,
            q_reg[ks].x, q_reg[ks].y, q_reg[ks].z, q_reg[ks].w, kf.z, kf.w);
    }

    // ReLU + per-head weighting for row0 (heads 0..7) and row1 (heads 8..15).
    float v0 = fmaf(w_lo, fmaxf(0.0f, s0.x), w_hi * fmaxf(0.0f, s0.z));
    float v1 = fmaf(w_lo, fmaxf(0.0f, s0.y), w_hi * fmaxf(0.0f, s0.w));
    float v2 = fmaf(w_lo, fmaxf(0.0f, s1.x), w_hi * fmaxf(0.0f, s1.z));
    float v3 = fmaf(w_lo, fmaxf(0.0f, s1.y), w_hi * fmaxf(0.0f, s1.w));

    // Reduce across the 8 head-groups (lanes differing by 4, 8, 16) while preserving (lane & 3).
    #pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
    }

    if (lane < 4) {
        const int c0 = g_base + (lane << 1);
        const int c4 = c0 + 8;
        indexpool_store_pair(scores_row, c0, valid_groups, v0, v1);
        indexpool_store_pair(scores_row, c4, valid_groups, v2, v3);
    }
}

// Evaluates 16-head ReLU weighted group score for 16 groups from Q_reg[8] and swizzled K_smem[16][128].
// Reduces 16 heads via 3-step warp reduce-scatter + permute (8 shuffles total, 0 SMEM, 0 barriers)
// and writes a coalesced 16-lane float store (64 B, 2 contiguous 32B sectors).
__device__ __forceinline__ void indexpool_tc_score_16g_coalesced(
    const uint4 (&q_reg)[8],
    const BF16 (*k_smem)[128],
    float w_lo,
    float w_hi,
    int lane,
    int g_base,
    int valid_groups,
    float* __restrict__ scores_row) {
    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int k_r = (lane & 7) + ((lane & 16) >> 1);
    const int k_c_off = (lane & 8);

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c = ks * 16 + k_c_off;
        uint4 kf;
        ldmatrix_x4_b16(kf.x, kf.y, kf.z, kf.w, &k_smem[k_r][swz128(k_r, c)]);
        mma_m16n8k16_bf16_f32(
            s0.x, s0.y, s0.z, s0.w,
            q_reg[ks].x, q_reg[ks].y, q_reg[ks].z, q_reg[ks].w, kf.x, kf.y);
        mma_m16n8k16_bf16_f32(
            s1.x, s1.y, s1.z, s1.w,
            q_reg[ks].x, q_reg[ks].y, q_reg[ks].z, q_reg[ks].w, kf.z, kf.w);
    }

    float v0 = fmaf(w_lo, fmaxf(0.0f, s0.x), w_hi * fmaxf(0.0f, s0.z));
    float v1 = fmaf(w_lo, fmaxf(0.0f, s0.y), w_hi * fmaxf(0.0f, s0.w));
    float v2 = fmaf(w_lo, fmaxf(0.0f, s1.x), w_hi * fmaxf(0.0f, s1.z));
    float v3 = fmaf(w_lo, fmaxf(0.0f, s1.y), w_hi * fmaxf(0.0f, s1.w));

    // Fold head-groups 4..7 into 0..3.
    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
    v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 16);
    v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 16);

    // Reduce-scatter (v0,v1) to bit3==0 and (v2,v3) to bit3==1.
    const bool hi_8 = (lane & 8) != 0;
    float y0 = hi_8 ? v2 : v0;
    float y1 = hi_8 ? v3 : v1;
    const float sy0 = hi_8 ? v0 : v2;
    const float sy1 = hi_8 ? v1 : v3;
    y0 += __shfl_xor_sync(0xFFFFFFFFu, sy0, 8);
    y1 += __shfl_xor_sync(0xFFFFFFFFu, sy1, 8);

    // Reduce-scatter y0 to bit2==0 and y1 to bit2==1.
    const bool hi_4 = (lane & 4) != 0;
    float z = hi_4 ? y1 : y0;
    const float sz = hi_4 ? y0 : y1;
    z += __shfl_xor_sync(0xFFFFFFFFu, sz, 4);

    // Permute reduced scores so lanes 0..15 hold groups 0..15 in ascending order.
    const int src_lane = (lane & 8) | ((lane & 1) << 2) | ((lane >> 1) & 3);
    const float score = __shfl_sync(0xFFFFFFFFu, z, src_lane);
    if (lane < 16) {
        const int col = g_base + lane;
        if (col < valid_groups) {
            scores_row[col] = score;
        }
    }
}

// Evaluates 16-head ReLU weighted group scores for a query pair (q0, q1) against one swizzled
// K_smem[16][128] tile, loading each K fragment via ldmatrix.x4 once and reusing it across both
// queries. Reduces all 16 heads for both queries via 3-step reduce-scatter + permute (8 shuffles).
// When !kSwapQ0Q1: lanes 0..15 receive q0[0..15] and lanes 16..31 receive q1[0..15].
// When  kSwapQ0Q1: lanes 0..15 receive q1[0..15] and lanes 16..31 receive q0[0..15].
template <bool kSwapQ0Q1>
__device__ __forceinline__ float indexpool_tc_score_16g_pair(
    const uint4 (&q0)[8],
    const uint4 (&q1)[8],
    const BF16 (*k_smem)[128],
    float w0_lo,
    float w0_hi,
    float w1_lo,
    float w1_hi,
    int lane) {
    float4 s0_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s0_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int k_r = (lane & 7) + ((lane & 16) >> 1);
    const int k_c_off = (lane & 8);

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c = ks * 16 + k_c_off;
        uint4 kf;
        ldmatrix_x4_b16(kf.x, kf.y, kf.z, kf.w, &k_smem[k_r][swz128(k_r, c)]);
        mma_m16n8k16_bf16_f32(
            s0_a.x, s0_a.y, s0_a.z, s0_a.w,
            q0[ks].x, q0[ks].y, q0[ks].z, q0[ks].w, kf.x, kf.y);
        mma_m16n8k16_bf16_f32(
            s1_a.x, s1_a.y, s1_a.z, s1_a.w,
            q0[ks].x, q0[ks].y, q0[ks].z, q0[ks].w, kf.z, kf.w);
        mma_m16n8k16_bf16_f32(
            s0_b.x, s0_b.y, s0_b.z, s0_b.w,
            q1[ks].x, q1[ks].y, q1[ks].z, q1[ks].w, kf.x, kf.y);
        mma_m16n8k16_bf16_f32(
            s1_b.x, s1_b.y, s1_b.z, s1_b.w,
            q1[ks].x, q1[ks].y, q1[ks].z, q1[ks].w, kf.z, kf.w);
    }

    const float v0 = fmaf(w0_lo, fmaxf(0.0f, s0_a.x), w0_hi * fmaxf(0.0f, s0_a.z));
    const float v1 = fmaf(w0_lo, fmaxf(0.0f, s0_a.y), w0_hi * fmaxf(0.0f, s0_a.w));
    const float v2 = fmaf(w0_lo, fmaxf(0.0f, s1_a.x), w0_hi * fmaxf(0.0f, s1_a.z));
    const float v3 = fmaf(w0_lo, fmaxf(0.0f, s1_a.y), w0_hi * fmaxf(0.0f, s1_a.w));

    const float u0 = fmaf(w1_lo, fmaxf(0.0f, s0_b.x), w1_hi * fmaxf(0.0f, s0_b.z));
    const float u1 = fmaf(w1_lo, fmaxf(0.0f, s0_b.y), w1_hi * fmaxf(0.0f, s0_b.w));
    const float u2 = fmaf(w1_lo, fmaxf(0.0f, s1_b.x), w1_hi * fmaxf(0.0f, s1_b.z));
    const float u3 = fmaf(w1_lo, fmaxf(0.0f, s1_b.y), w1_hi * fmaxf(0.0f, s1_b.w));

    // Reduce-scatter q0 and q1 into opposite warp halves (4 shuffles).
    const bool hi_16 = (lane & 16) != 0;
    const bool take_b = kSwapQ0Q1 ? (!hi_16) : hi_16;
    float k0 = take_b ? u0 : v0;
    float k1 = take_b ? u1 : v1;
    float k2 = take_b ? u2 : v2;
    float k3 = take_b ? u3 : v3;
    const float sk0 = take_b ? v0 : u0;
    const float sk1 = take_b ? v1 : u1;
    const float sk2 = take_b ? v2 : u2;
    const float sk3 = take_b ? v3 : u3;
    k0 += __shfl_xor_sync(0xFFFFFFFFu, sk0, 16);
    k1 += __shfl_xor_sync(0xFFFFFFFFu, sk1, 16);
    k2 += __shfl_xor_sync(0xFFFFFFFFu, sk2, 16);
    k3 += __shfl_xor_sync(0xFFFFFFFFu, sk3, 16);

    // Reduce-scatter (k0,k1) vs (k2,k3) (2 shuffles).
    const bool hi_8 = (lane & 8) != 0;
    float y0 = hi_8 ? k2 : k0;
    float y1 = hi_8 ? k3 : k1;
    const float sy0 = hi_8 ? k0 : k2;
    const float sy1 = hi_8 ? k1 : k3;
    y0 += __shfl_xor_sync(0xFFFFFFFFu, sy0, 8);
    y1 += __shfl_xor_sync(0xFFFFFFFFu, sy1, 8);

    // Reduce-scatter y0 vs y1 (1 shuffle).
    const bool hi_4 = (lane & 4) != 0;
    float z = hi_4 ? y1 : y0;
    const float sz = hi_4 ? y0 : y1;
    z += __shfl_xor_sync(0xFFFFFFFFu, sz, 4);

    // Permute each 16-lane half into contiguous ascending group order (1 shuffle).
    const int src_lane = (lane & 24) | ((lane & 1) << 2) | ((lane >> 1) & 3);
    return __shfl_sync(0xFFFFFFFFu, z, src_lane);
}

// Scores a 32-group K tile (two 16-group halves) for a warp's query pair (q0, q1) and emits
// coalesced 32-lane (128B) float stores per query while handling causal and odd-stride tails safely.
__device__ __forceinline__ void indexpool_tc_score_32g_pair_and_store(
    const uint4 (&q0)[8],
    const uint4 (&q1)[8],
    const BF16 (*k_smem0)[128],
    const BF16 (*k_smem1)[128],
    float w0_lo,
    float w0_hi,
    float w1_lo,
    float w1_hi,
    int lane,
    int g_base,
    int vg0,
    int vg1,
    float* __restrict__ out0,
    float* __restrict__ out1) {
    const bool act0 = (vg0 > g_base);
    const bool act1 = (vg1 > g_base);
    if (act0 && act1) {
        const float saved_lo = indexpool_tc_score_16g_pair<false>(
            q0, q1, k_smem0, w0_lo, w0_hi, w1_lo, w1_hi, lane);
        if (vg0 > g_base + 16 || vg1 > g_base + 16) {
            const float saved_hi = indexpool_tc_score_16g_pair<true>(
                q0, q1, k_smem1, w0_lo, w0_hi, w1_lo, w1_hi, lane);
            const bool lo_half = (lane < 16);
            const int col0 = g_base + lane;
            if (col0 < vg0) {
                out0[col0] = lo_half ? saved_lo : saved_hi;
            }
            const int col1 = g_base + (lane ^ 16);
            if (col1 < vg1) {
                out1[col1] = lo_half ? saved_hi : saved_lo;
            }
        } else {
            const bool lo_half = (lane < 16);
            const int col = g_base + (lane & 15);
            float* dst = lo_half ? out0 : out1;
            const int vg = lo_half ? vg0 : vg1;
            if (col < vg) {
                dst[col] = saved_lo;
            }
        }
    } else if (act0) {
        indexpool_tc_score_16g_coalesced(q0, k_smem0, w0_lo, w0_hi, lane, g_base, vg0, out0);
        if (vg0 > g_base + 16) {
            indexpool_tc_score_16g_coalesced(q0, k_smem1, w0_lo, w0_hi, lane, g_base + 16, vg0, out0);
        }
    } else if (act1) {
        indexpool_tc_score_16g_coalesced(q1, k_smem0, w1_lo, w1_hi, lane, g_base, vg1, out1);
        if (vg1 > g_base + 16) {
            indexpool_tc_score_16g_coalesced(q1, k_smem1, w1_lo, w1_hi, lane, g_base + 16, vg1, out1);
        }
    }
}

// Loads 16 compressed group keys [g_base .. g_base+15] into swizzled SMEM [16][128] using 1 warp.
// Hoists page-table lookup when all 16 groups stay inside one page (groups_per_page=64).
template <bool kPaged>
__device__ __forceinline__ void indexpool_warp_load_k16(
    const BF16* __restrict__ k_keys,
    const int32_t* __restrict__ seq_page_table,
    const HostFastDivMod& gpp_dm,
    int groups_per_page,
    int g_base,
    int valid_groups,
    int lane,
    BF16 (*dst_smem)[128]) {
    const int col8 = (lane & 15) * 8;
    const int r_par = lane >> 4; // 0 or 1
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    if constexpr (!kPaged) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 1) + r_par;
            const int g = g_base + r;
            const uint4 val = (g < valid_groups)
                                  ? ld_global_na_en_u4(k_keys + static_cast<size_t>(g) * 128 + col8)
                                  : zero4;
            *reinterpret_cast<uint4*>(&dst_smem[r][swz128(r, col8)]) = val;
        }
    } else {
        int lp0 = 0, po0 = 0;
        gpp_dm.divmod(g_base, lp0, po0);
        const bool single_page = (po0 + 16 <= groups_per_page);
        if (single_page) {
            const int phys_page = __ldg(&seq_page_table[lp0]);
            const BF16* base_ptr =
                k_keys + (static_cast<size_t>(phys_page) * groups_per_page + po0) * 128;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = (j << 1) + r_par;
                const uint4 val = (g_base + r < valid_groups)
                                      ? ld_global_na_en_u4(base_ptr + static_cast<size_t>(r) * 128 + col8)
                                      : zero4;
                *reinterpret_cast<uint4*>(&dst_smem[r][swz128(r, col8)]) = val;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = (j << 1) + r_par;
                const int g = g_base + r;
                uint4 val = zero4;
                if (g < valid_groups) {
                    int lp = 0, po = 0;
                    gpp_dm.divmod(g, lp, po);
                    const int phys_g = __ldg(&seq_page_table[lp]) * groups_per_page + po;
                    val = ld_global_na_en_u4(k_keys + static_cast<size_t>(phys_g) * 128 + col8);
                }
                *reinterpret_cast<uint4*>(&dst_smem[r][swz128(r, col8)]) = val;
            }
        }
    }
}

// 1-query-per-CTA BF16 Tensor Core IndexPool scorer (4 warps x 16 groups = 64 groups/CTA).
// ZERO __syncthreads() inside the scoring loop; supports both contiguous & paged multi-seq!
template <bool kPaged, bool kBatched, bool kReuseK>
__global__ __launch_bounds__(128, 4) void hy41_indexpool_score_tc_1q_kernel(
    const BF16* __restrict__ q_idx,
    const BF16* __restrict__ k_keys,
    const int32_t* __restrict__ page_tables,
    int max_pages_per_seq,
    HostFastDivMod gpp_dm,
    int groups_per_page,
    const int32_t* __restrict__ dev_num_groups,
    const int32_t* __restrict__ query_to_seq,
    int num_seqs,
    const float* __restrict__ head_weights,
    const int32_t* __restrict__ query_positions,
    float* __restrict__ scores_out,
    int q_offset,
    int q_count,
    int scores_stride,
    HostFastDivMod grp_dm,
    int prior_group_budget) {
    const int q_local = static_cast<int>(blockIdx.y);
    if (q_local >= q_count) {
        mla_pdl_trigger();
        return;
    }
    mla_pdl_wait();
    const int q_global = q_offset + q_local;
    const int32_t pos = __ldg(&query_positions[q_global]);
    const int own_group = (pos >= 0) ? grp_dm.div(pos) : 0;
    const int seq = (kBatched && query_to_seq != nullptr)
                        ? __ldg(&query_to_seq[q_global])
                        : ((kBatched && num_seqs == 1) ? 0 : q_global);
    const int seq_groups = (kBatched && dev_num_groups != nullptr)
                               ? __ldg(&dev_num_groups[seq])
                               : scores_stride;
    const int valid_groups = (own_group < seq_groups) ? own_group : seq_groups;
    if (valid_groups <= prior_group_budget) {
        mla_pdl_trigger();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_base = static_cast<int>(blockIdx.x) * 64 + warp * 16;
    if (static_cast<int>(blockIdx.x) * 64 >= valid_groups) {
        mla_pdl_trigger();
        return;
    }

    // 16 KiB SMEM: first stages Q[16][128] (4 KiB), then holds 4 warp-private K[16][128] tiles!
    __shared__ alignas(16) BF16 s_buf[4][16][128];
    const BF16* q_src = q_idx + static_cast<size_t>(q_global) * 16 * 128;
    {
        const int r0 = tid >> 4;     // 0..7
        const int col = (tid & 15) * 8;
        *reinterpret_cast<uint4*>(&s_buf[0][r0][swz128(r0, col)]) =
            ld_global_ca_u4(q_src + r0 * 128 + col);
        *reinterpret_cast<uint4*>(&s_buf[0][r0 + 8][swz128(r0 + 8, col)]) =
            ld_global_ca_u4(q_src + (r0 + 8) * 128 + col);
    }
    __syncthreads();

    uint4 q_reg[8];
    const int q_r = lane & 15;
    const int q_c_off = (lane & 16) >> 1;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldmatrix_x4_b16(
            q_reg[ks].x, q_reg[ks].y, q_reg[ks].z, q_reg[ks].w,
            &s_buf[0][q_r][swz128(q_r, ks * 16 + q_c_off)]);
    }
    __syncthreads();

    const int row0 = lane >> 2;
    const float w_lo = __ldg(&head_weights[static_cast<size_t>(q_global) * 16 + row0]);
    const float w_hi = __ldg(&head_weights[static_cast<size_t>(q_global) * 16 + row0 + 8]);
    const int32_t* seq_pt =
        (kPaged && page_tables != nullptr)
            ? (page_tables + static_cast<size_t>(kBatched ? seq : 0) * max_pages_per_seq)
            : nullptr;
    float* out_row = scores_out + static_cast<size_t>(q_local) * scores_stride;

    if (g_base < valid_groups) {
        indexpool_warp_load_k16<kPaged>(
            k_keys, seq_pt, gpp_dm, groups_per_page, g_base, valid_groups, lane, s_buf[warp]);
        __syncwarp();
        if constexpr (kReuseK) {
            indexpool_tc_score_16g_coalesced(
                q_reg, s_buf[warp], w_lo, w_hi, lane, g_base, valid_groups, out_row);
        } else {
            indexpool_tc_score_16g(q_reg, s_buf[warp], w_lo, w_hi, lane, g_base, valid_groups, out_row);
        }
    }
    mla_pdl_trigger();
}

// 8-query shared-K BF16 Tensor Core IndexPool scorer (single-seq T >= 4, 8x K HBM reuse!).
// 4 warps x 2 queries/warp = 8 queries share ONE cooperatively-loaded K[32][128] tile.
template <bool kPaged, bool kReuseK>
__global__ __launch_bounds__(128, 3) void hy41_indexpool_score_tc_8q_kernel(
    const BF16* __restrict__ q_idx,
    const BF16* __restrict__ k_keys,
    const int32_t* __restrict__ page_table,
    HostFastDivMod gpp_dm,
    int groups_per_page,
    const int32_t* __restrict__ dev_num_groups,
    const float* __restrict__ head_weights,
    const int32_t* __restrict__ query_positions,
    float* __restrict__ scores_out,
    int q_offset,
    int q_count,
    int scores_stride,
    HostFastDivMod grp_dm,
    int prior_group_budget) {
    const int q_block_base = static_cast<int>(blockIdx.y) * 8;
    if (q_block_base >= q_count) {
        mla_pdl_trigger();
        return;
    }
    mla_pdl_wait();
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int seq_groups = (dev_num_groups != nullptr) ? __ldg(&dev_num_groups[0]) : scores_stride;

    __shared__ int s_valid[8];
    __shared__ int s_max_valid;
    if (tid < 8) {
        const int ql = q_block_base + tid;
        int vg = 0;
        if (ql < q_count) {
            const int32_t pos = __ldg(&query_positions[q_offset + ql]);
            const int og = (pos >= 0) ? grp_dm.div(pos) : 0;
            const int v = (og < seq_groups) ? og : seq_groups;
            vg = (v > prior_group_budget) ? v : 0;
        }
        s_valid[tid] = vg;
    }
    __syncthreads();

    if (tid == 0) {
        int mv = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (s_valid[i] > mv) mv = s_valid[i];
        }
        s_max_valid = mv;
    }
    __syncthreads();

    const int max_valid = s_max_valid;
    const int g_tile_base = static_cast<int>(blockIdx.x) * 32;
    if (max_valid <= prior_group_budget || g_tile_base >= max_valid) {
        mla_pdl_trigger();
        return;
    }

    const int ql0 = q_block_base + warp * 2;
    const int ql1 = ql0 + 1;
    const int vg0 = s_valid[warp * 2];
    const int vg1 = s_valid[warp * 2 + 1];

    // 16 KiB SMEM: reuse for Q staging (4 warps x 16x128) then K[32][128] (8 KiB).
    __shared__ alignas(16) BF16 s_buf[4][16][128];

    auto load_q_warp = [&](int ql, bool active, uint4 (&q_reg)[8]) {
        if (!active) return;
        const BF16* src = q_idx + static_cast<size_t>(q_offset + ql) * 16 * 128;
        const int col = (lane & 15) * 8;
        const int r_par = lane >> 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 1) + r_par;
            *reinterpret_cast<uint4*>(&s_buf[warp][r][swz128(r, col)]) =
                ld_global_ca_u4(src + r * 128 + col);
        }
        __syncwarp();
        const int qr = lane & 15;
        const int qc = (lane & 16) >> 1;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            ldmatrix_x4_b16(
                q_reg[ks].x, q_reg[ks].y, q_reg[ks].z, q_reg[ks].w,
                &s_buf[warp][qr][swz128(qr, ks * 16 + qc)]);
        }
        __syncwarp();
    };

    uint4 q0[8], q1[8];
    load_q_warp(ql0, vg0 > g_tile_base, q0);
    load_q_warp(ql1, vg1 > g_tile_base, q1);
    __syncthreads();

    // Cooperatively load K[32][128] into s_buf[0][0..15] and s_buf[1][0..15].
    if (warp < 2) {
        indexpool_warp_load_k16<kPaged>(
            k_keys, page_table, gpp_dm, groups_per_page,
            g_tile_base + warp * 16, max_valid, lane, s_buf[warp]);
    }
    __syncthreads();

    const int row0 = lane >> 2;
    if constexpr (kReuseK) {
        const float w0_lo = (vg0 > g_tile_base)
                                ? __ldg(&head_weights[static_cast<size_t>(q_offset + ql0) * 16 + row0])
                                : 0.0f;
        const float w0_hi = (vg0 > g_tile_base)
                                ? __ldg(&head_weights[static_cast<size_t>(q_offset + ql0) * 16 + row0 + 8])
                                : 0.0f;
        const float w1_lo = (vg1 > g_tile_base)
                                ? __ldg(&head_weights[static_cast<size_t>(q_offset + ql1) * 16 + row0])
                                : 0.0f;
        const float w1_hi = (vg1 > g_tile_base)
                                ? __ldg(&head_weights[static_cast<size_t>(q_offset + ql1) * 16 + row0 + 8])
                                : 0.0f;
        float* out0 = scores_out + static_cast<size_t>(ql0) * scores_stride;
        indexpool_tc_score_32g_pair_and_store(
            q0, q1, s_buf[0], s_buf[1], w0_lo, w0_hi, w1_lo, w1_hi,
            lane, g_tile_base, vg0, vg1, out0, out0 + static_cast<size_t>(scores_stride));
    } else {
        if (vg0 > g_tile_base) {
            const float w_lo = __ldg(&head_weights[static_cast<size_t>(q_offset + ql0) * 16 + row0]);
            const float w_hi = __ldg(&head_weights[static_cast<size_t>(q_offset + ql0) * 16 + row0 + 8]);
            float* out0 = scores_out + static_cast<size_t>(ql0) * scores_stride;
            indexpool_tc_score_16g(q0, s_buf[0], w_lo, w_hi, lane, g_tile_base, vg0, out0);
            if (vg0 > g_tile_base + 16) {
                indexpool_tc_score_16g(q0, s_buf[1], w_lo, w_hi, lane, g_tile_base + 16, vg0, out0);
            }
        }
        if (vg1 > g_tile_base) {
            const float w_lo = __ldg(&head_weights[static_cast<size_t>(q_offset + ql1) * 16 + row0]);
            const float w_hi = __ldg(&head_weights[static_cast<size_t>(q_offset + ql1) * 16 + row0 + 8]);
            float* out1 = scores_out + static_cast<size_t>(ql1) * scores_stride;
            indexpool_tc_score_16g(q1, s_buf[0], w_lo, w_hi, lane, g_tile_base, vg1, out1);
            if (vg1 > g_tile_base + 16) {
                indexpool_tc_score_16g(q1, s_buf[1], w_lo, w_hi, lane, g_tile_base + 16, vg1, out1);
            }
        }
    }
    mla_pdl_trigger();
}

// Cooperatively loads 32 compressed group keys [g_base .. g_base + 31] into double-buffered
// swizzled SMEM [2][16][128] using all 128 threads (4 warps) and asynchronous global-to-shared copies.
template <bool kPaged>
__device__ __forceinline__ void indexpool_load_k32_async(
    const BF16* __restrict__ k_keys,
    const int32_t* __restrict__ page_table,
    const HostFastDivMod& gpp_dm,
    int groups_per_page,
    int g_base,
    int max_valid,
    int tid,
    BF16 (*dst_pair)[16][128]) {
    const int col8 = (tid & 15) * 8;
    const int r_base = tid >> 4; // 0..7
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    if constexpr (!kPaged) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = (j << 3) + r_base; // 0..31
            const int half = r >> 4;
            const int r_in = r & 15;
            BF16* smem_p = &dst_pair[half][r_in][swz128(r_in, col8)];
            const int g = g_base + r;
            if (g < max_valid) {
                cp_async_cg_16(smem_p, k_keys + static_cast<size_t>(g) * 128 + col8);
            } else {
                *reinterpret_cast<uint4*>(smem_p) = zero4;
            }
        }
    } else {
        int lp0 = 0, po0 = 0;
        gpp_dm.divmod(g_base, lp0, po0);
        const bool single_page = (po0 + 32 <= groups_per_page);
        if (single_page) {
            const int phys_page = __ldg(&page_table[lp0]);
            const BF16* base_ptr =
                k_keys + (static_cast<size_t>(phys_page) * groups_per_page + po0) * 128;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = (j << 3) + r_base;
                const int half = r >> 4;
                const int r_in = r & 15;
                BF16* smem_p = &dst_pair[half][r_in][swz128(r_in, col8)];
                if (g_base + r < max_valid) {
                    cp_async_cg_16(smem_p, base_ptr + static_cast<size_t>(r) * 128 + col8);
                } else {
                    *reinterpret_cast<uint4*>(smem_p) = zero4;
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = (j << 3) + r_base;
                const int half = r >> 4;
                const int r_in = r & 15;
                BF16* smem_p = &dst_pair[half][r_in][swz128(r_in, col8)];
                const int g = g_base + r;
                if (g < max_valid) {
                    int lp = 0, po = 0;
                    gpp_dm.divmod(g, lp, po);
                    const int phys_g = __ldg(&page_table[lp]) * groups_per_page + po;
                    cp_async_cg_16(smem_p, k_keys + static_cast<size_t>(phys_g) * 128 + col8);
                } else {
                    *reinterpret_cast<uint4*>(smem_p) = zero4;
                }
            }
        }
    }
    cp_async_commit_group();
}

// Persistent K-loop 8-query shared-K BF16 Tensor Core IndexPool scorer.
// Stages each 8-query block's Q[8, 16, 128] and head_weights[8, 16] into registers ONCE per CTA,
// then loops over strided 32-group K tiles using all 4 warps and double-buffered async copies in
// the same 16 KiB shared memory footprint (eliminating redundant Q reloads and CTA launch overhead).
template <bool kPaged, bool kReuseK>
__global__ __launch_bounds__(128, 3) void hy41_indexpool_score_tc_8q_persist_kernel(
    const BF16* __restrict__ q_idx,
    const BF16* __restrict__ k_keys,
    const int32_t* __restrict__ page_table,
    HostFastDivMod gpp_dm,
    int groups_per_page,
    const int32_t* __restrict__ dev_num_groups,
    const float* __restrict__ head_weights,
    const int32_t* __restrict__ query_positions,
    float* __restrict__ scores_out,
    int q_offset,
    int q_count,
    int scores_stride,
    HostFastDivMod grp_dm,
    int prior_group_budget) {
    const int q_block_base = static_cast<int>(blockIdx.y) * 8;
    if (q_block_base >= q_count) {
        mla_pdl_trigger();
        return;
    }
    mla_pdl_wait();
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int seq_groups = (dev_num_groups != nullptr) ? __ldg(&dev_num_groups[0]) : scores_stride;

    __shared__ int s_valid[8];
    __shared__ int s_max_valid;
    if (tid < 8) {
        const int ql = q_block_base + tid;
        int vg = 0;
        if (ql < q_count) {
            const int32_t pos = __ldg(&query_positions[q_offset + ql]);
            const int og = (pos >= 0) ? grp_dm.div(pos) : 0;
            const int v = (og < seq_groups) ? og : seq_groups;
            vg = (v > prior_group_budget) ? v : 0;
        }
        s_valid[tid] = vg;
    }
    __syncthreads();

    if (tid == 0) {
        int mv = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (s_valid[i] > mv) mv = s_valid[i];
        }
        s_max_valid = mv;
    }
    __syncthreads();

    const int max_valid = s_max_valid;
    const int first_g_base = static_cast<int>(blockIdx.x) * 32;
    if (max_valid <= prior_group_budget || first_g_base >= max_valid) {
        mla_pdl_trigger();
        return;
    }

    const int ql0 = q_block_base + warp * 2;
    const int ql1 = ql0 + 1;
    const int vg0 = s_valid[warp * 2];
    const int vg1 = s_valid[warp * 2 + 1];

    // 16 KiB SMEM: stages Q once per warp, then double-buffers K[2][2][16][128] (2 x 8 KiB).
    __shared__ alignas(16) BF16 s_k[2][2][16][128];

    auto load_q_warp = [&](int ql, bool active, uint4 (&q_reg)[8]) {
        if (!active) return;
        BF16 (*q_buf)[128] = s_k[warp >> 1][warp & 1];
        const BF16* src = q_idx + static_cast<size_t>(q_offset + ql) * 16 * 128;
        const int col = (lane & 15) * 8;
        const int r_par = lane >> 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 1) + r_par;
            *reinterpret_cast<uint4*>(&q_buf[r][swz128(r, col)]) =
                ld_global_ca_u4(src + r * 128 + col);
        }
        __syncwarp();
        const int qr = lane & 15;
        const int qc = (lane & 16) >> 1;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            ldmatrix_x4_b16(
                q_reg[ks].x, q_reg[ks].y, q_reg[ks].z, q_reg[ks].w,
                &q_buf[qr][swz128(qr, ks * 16 + qc)]);
        }
        __syncwarp();
    };

    uint4 q0[8], q1[8];
    load_q_warp(ql0, vg0 > first_g_base, q0);
    load_q_warp(ql1, vg1 > first_g_base, q1);

    const int row0 = lane >> 2;
    const float w0_lo = (vg0 > first_g_base)
                            ? __ldg(&head_weights[static_cast<size_t>(q_offset + ql0) * 16 + row0])
                            : 0.0f;
    const float w0_hi = (vg0 > first_g_base)
                            ? __ldg(&head_weights[static_cast<size_t>(q_offset + ql0) * 16 + row0 + 8])
                            : 0.0f;
    const float w1_lo = (vg1 > first_g_base)
                            ? __ldg(&head_weights[static_cast<size_t>(q_offset + ql1) * 16 + row0])
                            : 0.0f;
    const float w1_hi = (vg1 > first_g_base)
                            ? __ldg(&head_weights[static_cast<size_t>(q_offset + ql1) * 16 + row0 + 8])
                            : 0.0f;
    float* out0 = scores_out + static_cast<size_t>(ql0) * scores_stride;
    __syncthreads();

    // Prologue: load first 32-group K tile into stage 0.
    indexpool_load_k32_async<kPaged>(
        k_keys, page_table, gpp_dm, groups_per_page, first_g_base, max_valid, tid, s_k[0]);
    cp_async_wait_group<0>();
    __syncthreads();

    const int k_tile_stride = static_cast<int>(gridDim.x) * 32;
    int stage = 0;
    #pragma unroll 1
    for (int g_base = first_g_base; g_base < max_valid; g_base += k_tile_stride) {
        const int next_g_base = g_base + k_tile_stride;
        const bool has_next = (next_g_base < max_valid);
        const int next_stage = stage ^ 1;

        if (has_next) {
            indexpool_load_k32_async<kPaged>(
                k_keys, page_table, gpp_dm, groups_per_page,
                next_g_base, max_valid, tid, s_k[next_stage]);
        }

        if constexpr (kReuseK) {
            indexpool_tc_score_32g_pair_and_store(
                q0, q1, s_k[stage][0], s_k[stage][1],
                w0_lo, w0_hi, w1_lo, w1_hi, lane, g_base, vg0, vg1,
                out0, out0 + static_cast<size_t>(scores_stride));
        } else {
            float* out1 = out0 + static_cast<size_t>(scores_stride);
            if (vg0 > g_base) {
                indexpool_tc_score_16g(q0, s_k[stage][0], w0_lo, w0_hi, lane, g_base, vg0, out0);
                if (vg0 > g_base + 16) {
                    indexpool_tc_score_16g(q0, s_k[stage][1], w0_lo, w0_hi, lane, g_base + 16, vg0, out0);
                }
            }
            if (vg1 > g_base) {
                indexpool_tc_score_16g(q1, s_k[stage][0], w1_lo, w1_hi, lane, g_base, vg1, out1);
                if (vg1 > g_base + 16) {
                    indexpool_tc_score_16g(q1, s_k[stage][1], w1_lo, w1_hi, lane, g_base + 16, vg1, out1);
                }
            }
        }

        if (has_next) {
            cp_async_wait_group<0>();
            __syncthreads();
            stage = next_stage;
        }
    }
    mla_pdl_trigger();
}

// -----------------------------------------------------------------------------
// Fast 3-Pass (11 + 11 + 10 bit) Register-Resident Top-K + Group Expand Kernel
// -----------------------------------------------------------------------------
__device__ __forceinline__ void topk_clear_hist2048(uint32_t* hist, int tid) {
    uint4* h4 = reinterpret_cast<uint4*>(hist);
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int i = tid; i < 512; i += 256) {
        h4[i] = z;
    }
}

__device__ __forceinline__ void topk_load_u4_keys(
    const float* scores, int vis, int base_idx, bool aligned16, uint32_t k[4]) {
    if (aligned16 && base_idx + 3 < vis) {
        const uint4 raw = ld_global_ef_u4(&scores[base_idx]);
        k[0] = dev_float_to_ordered_u32(__uint_as_float(raw.x));
        k[1] = dev_float_to_ordered_u32(__uint_as_float(raw.y));
        k[2] = dev_float_to_ordered_u32(__uint_as_float(raw.z));
        k[3] = dev_float_to_ordered_u32(__uint_as_float(raw.w));
    } else {
        k[0] = (base_idx + 0 < vis) ? dev_float_to_ordered_u32(ld_global_ef_f32(&scores[base_idx + 0])) : 0u;
        k[1] = (base_idx + 1 < vis) ? dev_float_to_ordered_u32(ld_global_ef_f32(&scores[base_idx + 1])) : 0u;
        k[2] = (base_idx + 2 < vis) ? dev_float_to_ordered_u32(ld_global_ef_f32(&scores[base_idx + 2])) : 0u;
        k[3] = (base_idx + 3 < vis) ? dev_float_to_ordered_u32(ld_global_ef_f32(&scores[base_idx + 3])) : 0u;
    }
}

__device__ __forceinline__ void topk_scan_hist_8w(
    const uint32_t* hist,
    int warp,
    int lane,
    int pass,
    uint32_t shift,
    uint32_t bmask,
    int s_warp_sum[8],
    uint32_t& s_prefix_val,
    uint32_t& s_prefix_mask,
    int& s_remaining,
    int& s_total_above,
    int& s_done) {
    const int num_bins = (pass < 2) ? 2048 : 1024;
    const int bins_per_warp = num_bins >> 3;
    const int bins_per_thr = bins_per_warp >> 5; // 8 or 4
    const int thr_hi = (num_bins - 1) - warp * bins_per_warp - lane * bins_per_thr;

    int local_sum = 0;
    if (bins_per_thr == 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) local_sum += static_cast<int>(hist[thr_hi - j]);
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) local_sum += static_cast<int>(hist[thr_hi - j]);
    }

    int incl = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, incl, off);
        if (lane >= off) incl += up;
    }
    if (lane == 31) {
        s_warp_sum[warp] = incl;
    }
    const int rem = s_remaining;
    __syncthreads();

    int w_incl = (lane < 8) ? s_warp_sum[lane] : 0;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
        if (lane >= off) w_incl += up;
    }
    const unsigned int w_hit_mask = __ballot_sync(0xFFFFFFFFu, (lane < 8) && (w_incl >= rem));
    const int hit_w = __ffs(w_hit_mask) - 1;
    const int prev_w = (hit_w > 0) ? __shfl_sync(0xFFFFFFFFu, w_incl, hit_w - 1) : 0;

    if (warp == hit_w) {
        const int need = rem - prev_w;
        const unsigned int hit_mask = __ballot_sync(0xFFFFFFFFu, incl >= need);
        const int hit_lane = __ffs(hit_mask) - 1;
        if (lane == hit_lane) {
            int run = prev_w + (incl - local_sum);
            int hit_bin = thr_hi;
            int hit_cnt = 0;
            for (int j = 0; j < bins_per_thr; ++j) {
                const int b = thr_hi - j;
                const int c = static_cast<int>(hist[b]);
                if (run + c >= rem) {
                    hit_bin = b;
                    hit_cnt = c;
                    break;
                }
                run += c;
            }
            const int above = run;
            const int new_rem = rem - above;
            s_prefix_val |= (static_cast<uint32_t>(hit_bin) << shift);
            s_prefix_mask |= (bmask << shift);
            s_remaining = new_rem;
            s_total_above += above;
            s_done = (pass == 2) || (hit_cnt == new_rem);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void topk_emit_group_tokens(
    int32_t* out_row, int slot, int gid, int group_size) {
    if (group_size == 4 && ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u)) {
        const int base_tok = gid << 2;
        reinterpret_cast<int4*>(out_row)[slot] =
            make_int4(base_tok, base_tok + 1, base_tok + 2, base_tok + 3);
    } else {
        const int base_out = slot * group_size;
        const int base_tok = gid * group_size;
        for (int off = 0; off < group_size; ++off) {
            out_row[base_out + off] = base_tok + off;
        }
    }
}

__device__ __forceinline__ void topk_emit_chunk4_canonical(
    int base_idx,
    int vis,
    int warp,
    int lane,
    const uint32_t k[4],
    uint32_t cutoff,
    uint32_t cutoff_mask,
    int tie_needed,
    int group_size,
    int& cur_gt,
    int& cur_eq,
    int s_gt_warp[8],
    int s_eq_warp[8],
    int32_t* out_row) {
    uint32_t gt_bits = 0u;
    uint32_t eq_bits = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (base_idx + i < vis) {
            const uint32_t mk = k[i] & cutoff_mask;
            if (mk > cutoff) gt_bits |= (1u << i);
            else if (mk == cutoff) eq_bits |= (1u << i);
        }
    }

    int gt_incl = __popc(gt_bits);
    int eq_incl = __popc(eq_bits);
    const int my_gt = gt_incl;
    const int my_eq = eq_incl;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int g_up = __shfl_up_sync(0xFFFFFFFFu, gt_incl, off);
        const int e_up = __shfl_up_sync(0xFFFFFFFFu, eq_incl, off);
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

    int gw = (lane < 8) ? s_gt_warp[lane] : 0;
    int ew = (lane < 8) ? s_eq_warp[lane] : 0;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
        const int g_up = __shfl_up_sync(0xFFFFFFFFu, gw, off);
        const int e_up = __shfl_up_sync(0xFFFFFFFFu, ew, off);
        if (lane >= off) {
            gw += g_up;
            ew += e_up;
        }
    }
    const int gt_prev = (warp > 0) ? __shfl_sync(0xFFFFFFFFu, gw, warp - 1) : 0;
    const int eq_prev = (warp > 0) ? __shfl_sync(0xFFFFFFFFu, ew, warp - 1) : 0;
    const int gt_chunk = __shfl_sync(0xFFFFFFFFu, gw, 7);
    const int eq_chunk = __shfl_sync(0xFFFFFFFFu, ew, 7);

    int gt_pos = cur_gt + gt_prev + (gt_incl - my_gt);
    int eq_pos = cur_eq + eq_prev + (eq_incl - my_eq);
    if ((gt_bits | eq_bits) != 0u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (gt_bits & (1u << i)) {
                const int eq_sel = (eq_pos < tie_needed) ? eq_pos : tie_needed;
                topk_emit_group_tokens(out_row, gt_pos + eq_sel, base_idx + i, group_size);
                ++gt_pos;
            } else if (eq_bits & (1u << i)) {
                if (eq_pos < tie_needed) {
                    topk_emit_group_tokens(out_row, gt_pos + eq_pos, base_idx + i, group_size);
                }
                ++eq_pos;
            }
        }
    }
    cur_gt += gt_chunk;
    cur_eq += eq_chunk;
    __syncthreads();
}

template <bool kBatched>
__global__ __launch_bounds__(256, 3) void hy41_indexpool_topk_expand_kernel(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ dev_num_groups,
    const int32_t* __restrict__ query_to_seq,
    int num_seqs,
    const int32_t* __restrict__ query_positions,
    int32_t* __restrict__ out_indices,
    int q_offset,
    int q_count,
    int scores_stride,
    HostFastDivMod grp_dm,
    int group_size,
    int topk_tokens,
    int prior_group_budget) {
    const int q_local = static_cast<int>(blockIdx.x);
    if (q_local >= q_count) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_global = q_offset + q_local;
    const int32_t pos = __ldg(&query_positions[q_global]);
    const int own_group = (pos >= 0) ? grp_dm.div(pos) : 0;
    const int seq = (kBatched && query_to_seq != nullptr)
                        ? __ldg(&query_to_seq[q_global])
                        : ((kBatched && num_seqs == 1) ? 0 : q_global);
    const int seq_groups = (kBatched && dev_num_groups != nullptr)
                               ? __ldg(&dev_num_groups[seq])
                               : scores_stride;
    const int valid_groups = (own_group < seq_groups) ? own_group : seq_groups;
    const int prior_token_budget = topk_tokens - group_size;

    int32_t* out_row = out_indices + static_cast<size_t>(q_global) * static_cast<size_t>(topk_tokens);

    if (valid_groups <= prior_group_budget) {
        mla_pdl_wait();
        for (int i = tid; i < prior_token_budget; i += 256) {
            const int g = grp_dm.div(i);
            out_row[i] = (g < valid_groups) ? i : -1;
        }
    } else {
        __shared__ alignas(16) uint32_t s_hist[2048];
        __shared__ int s_warp_sum[8];
        __shared__ int s_gt_warp[8];
        __shared__ int s_eq_warp[8];
        __shared__ uint32_t s_prefix_val;
        __shared__ uint32_t s_prefix_mask;
        __shared__ int s_remaining;
        __shared__ int s_total_above;
        __shared__ int s_done;

        if (tid == 0) {
            s_prefix_val = 0u;
            s_prefix_mask = 0u;
            s_remaining = prior_group_budget;
            s_total_above = 0;
            s_done = 0;
        }
        topk_clear_hist2048(s_hist, tid);
        mla_pdl_wait();
        __syncthreads();

        const float* scores = scores_in + static_cast<size_t>(q_local) * static_cast<size_t>(scores_stride);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u;

        if (valid_groups <= 4096) {
            // Single-read register-resident fast path (up to 16K context): 16 keys/thread.
            uint32_t c0[4], c1[4], c2[4], c3[4];
            const int b0 = tid * 4;
            const int b1 = 1024 + tid * 4;
            const int b2 = 2048 + tid * 4;
            const int b3 = 3072 + tid * 4;

            topk_load_u4_keys(scores, valid_groups, b0, aligned16, c0);
            if (valid_groups > 1024) topk_load_u4_keys(scores, valid_groups, b1, aligned16, c1);
            if (valid_groups > 2048) topk_load_u4_keys(scores, valid_groups, b2, aligned16, c2);
            if (valid_groups > 3072) topk_load_u4_keys(scores, valid_groups, b3, aligned16, c3);

            // Pass 0 (11 bits, shift 21) with zero-score register aggregation.
            uint32_t zero_cnt = 0u;
            auto acc0 = [&](const uint32_t c[4], int b) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (b + i < valid_groups) {
                        if (c[i] == 0x80000000u) ++zero_cnt;
                        else atomicAdd(&s_hist[c[i] >> 21], 1u);
                    }
                }
            };
            acc0(c0, b0);
            if (valid_groups > 1024) acc0(c1, b1);
            if (valid_groups > 2048) acc0(c2, b2);
            if (valid_groups > 3072) acc0(c3, b3);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
            }
            if (lane == 0 && zero_cnt > 0u) atomicAdd(&s_hist[1024], zero_cnt);
            __syncthreads();

            topk_scan_hist_8w(s_hist, warp, lane, 0, 21u, 0x7FFu, s_warp_sum,
                              s_prefix_val, s_prefix_mask, s_remaining, s_total_above, s_done);

            // Passes 1 & 2: 100% in registers!
            for (int pass = 1; pass < 3 && !s_done; ++pass) {
                const uint32_t shift = (pass == 1) ? 10u : 0u;
                const uint32_t bmask = (pass == 1) ? 0x7FFu : 0x3FFu;
                topk_clear_hist2048(s_hist, tid);
                __syncthreads();
                const uint32_t pval = s_prefix_val;
                const uint32_t pmask = s_prefix_mask;
                auto accp = [&](const uint32_t c[4], int b) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (b + i < valid_groups && ((c[i] & pmask) == pval)) {
                            atomicAdd(&s_hist[(c[i] >> shift) & bmask], 1u);
                        }
                    }
                };
                accp(c0, b0);
                if (valid_groups > 1024) accp(c1, b1);
                if (valid_groups > 2048) accp(c2, b2);
                if (valid_groups > 3072) accp(c3, b3);
                __syncthreads();
                topk_scan_hist_8w(s_hist, warp, lane, pass, shift, bmask, s_warp_sum,
                                  s_prefix_val, s_prefix_mask, s_remaining, s_total_above, s_done);
            }

            const uint32_t cutoff = s_prefix_val;
            const uint32_t cutoff_mask = s_prefix_mask;
            const int tie_needed = prior_group_budget - s_total_above;
            int cur_gt = 0;
            int cur_eq = 0;
            topk_emit_chunk4_canonical(b0, valid_groups, warp, lane, c0, cutoff, cutoff_mask,
                                       tie_needed, group_size, cur_gt, cur_eq,
                                       s_gt_warp, s_eq_warp, out_row);
            if (valid_groups > 1024) {
                topk_emit_chunk4_canonical(b1, valid_groups, warp, lane, c1, cutoff, cutoff_mask,
                                           tie_needed, group_size, cur_gt, cur_eq,
                                           s_gt_warp, s_eq_warp, out_row);
            }
            if (valid_groups > 2048) {
                topk_emit_chunk4_canonical(b2, valid_groups, warp, lane, c2, cutoff, cutoff_mask,
                                           tie_needed, group_size, cur_gt, cur_eq,
                                           s_gt_warp, s_eq_warp, out_row);
            }
            if (valid_groups > 3072) {
                topk_emit_chunk4_canonical(b3, valid_groups, warp, lane, c3, cutoff, cutoff_mask,
                                           tie_needed, group_size, cur_gt, cur_eq,
                                           s_gt_warp, s_eq_warp, out_row);
            }
        } else {
            // Streaming 3-pass (11+11+10 bit) radix select for >16K up to 1M context.
            for (int pass = 0; pass < 3 && !s_done; ++pass) {
                const uint32_t shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
                const uint32_t bmask = (pass < 2) ? 0x7FFu : 0x3FFu;
                if (pass > 0) {
                    topk_clear_hist2048(s_hist, tid);
                    __syncthreads();
                }
                const uint32_t pval = s_prefix_val;
                const uint32_t pmask = s_prefix_mask;
                uint32_t zero_cnt = 0u;
                for (int base = 0; base < valid_groups; base += 1024) {
                    uint32_t k[4];
                    const int idx = base + tid * 4;
                    topk_load_u4_keys(scores, valid_groups, idx, aligned16, k);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (idx + i < valid_groups) {
                            if (pass == 0) {
                                if (k[i] == 0x80000000u) ++zero_cnt;
                                else atomicAdd(&s_hist[k[i] >> 21], 1u);
                            } else if ((k[i] & pmask) == pval) {
                                atomicAdd(&s_hist[(k[i] >> shift) & bmask], 1u);
                            }
                        }
                    }
                }
                if (pass == 0) {
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
                    }
                    if (lane == 0 && zero_cnt > 0u) atomicAdd(&s_hist[1024], zero_cnt);
                }
                __syncthreads();
                topk_scan_hist_8w(s_hist, warp, lane, pass, shift, bmask, s_warp_sum,
                                  s_prefix_val, s_prefix_mask, s_remaining, s_total_above, s_done);
            }

            const uint32_t cutoff = s_prefix_val;
            const uint32_t cutoff_mask = s_prefix_mask;
            const int tie_needed = prior_group_budget - s_total_above;
            int cur_gt = 0;
            int cur_eq = 0;
            for (int base = 0; base < valid_groups; base += 1024) {
                uint32_t k[4];
                const int idx = base + tid * 4;
                topk_load_u4_keys(scores, valid_groups, idx, aligned16, k);
                topk_emit_chunk4_canonical(idx, valid_groups, warp, lane, k, cutoff, cutoff_mask,
                                           tie_needed, group_size, cur_gt, cur_eq,
                                           s_gt_warp, s_eq_warp, out_row);
            }
        }
    }

    // Unconditionally append own-group causal tokens [group_size * own_group .. pos].
    if (tid < group_size) {
        const int32_t tok = own_group * group_size + tid;
        out_row[prior_token_budget + tid] = (pos >= 0 && tok <= pos) ? tok : -1;
    }
}

// 32-warp (1024-thread) radix histogram scan for 1-read Top-K up to 32768 groups (128K context).
__device__ __forceinline__ void topk_scan_hist_32w(
    const uint32_t* hist,
    int warp,
    int lane,
    int pass,
    uint32_t shift,
    uint32_t bmask,
    int s_warp_sum[32],
    uint32_t& s_prefix_val,
    uint32_t& s_prefix_mask,
    int& s_remaining,
    int& s_total_above,
    int& s_done) {
    const int num_bins = (pass < 2) ? 2048 : 1024;
    const int bins_per_thr = (pass < 2) ? 2 : 1;
    const int tid = (warp << 5) | lane;
    const int thr_hi = (num_bins - 1) - tid * bins_per_thr;

    int local_sum = static_cast<int>(hist[thr_hi]);
    if (bins_per_thr == 2) {
        local_sum += static_cast<int>(hist[thr_hi - 1]);
    }

    int incl = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, incl, off);
        if (lane >= off) incl += up;
    }
    if (lane == 31) {
        s_warp_sum[warp] = incl;
    }
    const int rem = s_remaining;
    __syncthreads();

    int w_incl = s_warp_sum[lane];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
        if (lane >= off) w_incl += up;
    }
    const unsigned int w_hit_mask = __ballot_sync(0xFFFFFFFFu, w_incl >= rem);
    const int hit_w = __ffs(w_hit_mask) - 1;
    const int prev_w = (hit_w > 0) ? __shfl_sync(0xFFFFFFFFu, w_incl, hit_w - 1) : 0;

    if (warp == hit_w) {
        const int need = rem - prev_w;
        const unsigned int hit_mask = __ballot_sync(0xFFFFFFFFu, incl >= need);
        const int hit_lane = __ffs(hit_mask) - 1;
        if (lane == hit_lane) {
            int run = prev_w + (incl - local_sum);
            int hit_bin = thr_hi;
            int hit_cnt = 0;
            for (int j = 0; j < bins_per_thr; ++j) {
                const int b = thr_hi - j;
                const int c = static_cast<int>(hist[b]);
                if (run + c >= rem) {
                    hit_bin = b;
                    hit_cnt = c;
                    break;
                }
                run += c;
            }
            const int above = run;
            const int new_rem = rem - above;
            s_prefix_val |= (static_cast<uint32_t>(hit_bin) << shift);
            s_prefix_mask |= (bmask << shift);
            s_remaining = new_rem;
            s_total_above += above;
            s_done = (pass == 2) || (hit_cnt == new_rem);
        }
    }
    __syncthreads();
}

// 32-warp (1024-thread, 4096 groups/chunk) canonical ascending group emission with exact tie-breaking.
__device__ __forceinline__ void topk_emit_chunk4_canonical_32w(
    int base_idx,
    int vis,
    int warp,
    int lane,
    const uint32_t k[4],
    uint32_t cutoff,
    uint32_t cutoff_mask,
    int tie_needed,
    int group_size,
    int& cur_gt,
    int& cur_eq,
    int s_gt_warp[32],
    int s_eq_warp[32],
    int32_t* out_row) {
    uint32_t gt_bits = 0u;
    uint32_t eq_bits = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (base_idx + i < vis) {
            const uint32_t mk = k[i] & cutoff_mask;
            if (mk > cutoff) gt_bits |= (1u << i);
            else if (mk == cutoff) eq_bits |= (1u << i);
        }
    }

    int gt_incl = __popc(gt_bits);
    int eq_incl = __popc(eq_bits);
    const int my_gt = gt_incl;
    const int my_eq = eq_incl;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int g_up = __shfl_up_sync(0xFFFFFFFFu, gt_incl, off);
        const int e_up = __shfl_up_sync(0xFFFFFFFFu, eq_incl, off);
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

    int gw = s_gt_warp[lane];
    int ew = s_eq_warp[lane];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int g_up = __shfl_up_sync(0xFFFFFFFFu, gw, off);
        const int e_up = __shfl_up_sync(0xFFFFFFFFu, ew, off);
        if (lane >= off) {
            gw += g_up;
            ew += e_up;
        }
    }
    const int gt_prev = (warp > 0) ? __shfl_sync(0xFFFFFFFFu, gw, warp - 1) : 0;
    const int eq_prev = (warp > 0) ? __shfl_sync(0xFFFFFFFFu, ew, warp - 1) : 0;
    const int gt_chunk = __shfl_sync(0xFFFFFFFFu, gw, 31);
    const int eq_chunk = __shfl_sync(0xFFFFFFFFu, ew, 31);

    int gt_pos = cur_gt + gt_prev + (gt_incl - my_gt);
    int eq_pos = cur_eq + eq_prev + (eq_incl - my_eq);
    if ((gt_bits | eq_bits) != 0u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (gt_bits & (1u << i)) {
                const int eq_sel = (eq_pos < tie_needed) ? eq_pos : tie_needed;
                topk_emit_group_tokens(out_row, gt_pos + eq_sel, base_idx + i, group_size);
                ++gt_pos;
            } else if (eq_bits & (1u << i)) {
                if (eq_pos < tie_needed) {
                    topk_emit_group_tokens(out_row, gt_pos + eq_pos, base_idx + i, group_size);
                }
                ++eq_pos;
            }
        }
    }
    cur_gt += gt_chunk;
    cur_eq += eq_chunk;
    __syncthreads();
}

// 1024-thread (32-warp) 3-pass radix Top-K + canonical ascending group expand.
// - kMode == 0 (4096 < valid_groups <= 16384): holds all 16 keys/thread in registers (0 dyn SMEM, 1 read).
// - kMode == 1 (16384 < valid_groups <= 40960): holds first 20480 keys in registers (20 regs/thr)
//   and upper 20480 keys in 80 KiB bank-conflict-free dynamic shared memory -> 1 DRAM read up to 160K ctx
//   while staying within SM120 shared memory (<= 100 KiB) and 64-register/thread limits (zero spills).
// - kMode == 2 (valid_groups > 40960): 32-warp streaming radix Top-K with vectorized 128-bit loads
//   (4x warp concurrency vs the 256-thread kernel, 0 dyn SMEM).
template <bool kBatched, int kMode>
__global__ __launch_bounds__(1024, 1) void hy41_indexpool_topk_expand_1024_kernel(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ dev_num_groups,
    const int32_t* __restrict__ query_to_seq,
    int num_seqs,
    const int32_t* __restrict__ query_positions,
    int32_t* __restrict__ out_indices,
    int q_offset,
    int q_count,
    int scores_stride,
    HostFastDivMod grp_dm,
    int group_size,
    int topk_tokens,
    int prior_group_budget) {
    const int q_local = static_cast<int>(blockIdx.x);
    if (q_local >= q_count) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int warp = tid >> 5;                     // 0..31
    const int lane = tid & 31;
    const int q_global = q_offset + q_local;
    const int32_t pos = __ldg(&query_positions[q_global]);
    const int own_group = (pos >= 0) ? grp_dm.div(pos) : 0;
    const int seq = (kBatched && query_to_seq != nullptr)
                        ? __ldg(&query_to_seq[q_global])
                        : ((kBatched && num_seqs == 1) ? 0 : q_global);
    const int seq_groups = (kBatched && dev_num_groups != nullptr)
                               ? __ldg(&dev_num_groups[seq])
                               : scores_stride;
    const int bounded_groups = (seq_groups < scores_stride) ? seq_groups : scores_stride;
    const int valid_groups = (own_group < bounded_groups) ? own_group : bounded_groups;
    const int prior_token_budget = topk_tokens - group_size;

    int32_t* out_row = out_indices + static_cast<size_t>(q_global) * static_cast<size_t>(topk_tokens);

    if (valid_groups <= prior_group_budget) {
        mla_pdl_wait();
        for (int i = tid; i < prior_token_budget; i += 1024) {
            const int g = grp_dm.div(i);
            out_row[i] = (g < valid_groups) ? i : -1;
        }
    } else {
        extern __shared__ uint32_t s_tail_keys[]; // 20480 uint32 (80 KiB) when kMode == 1
        __shared__ alignas(16) uint32_t s_hist[2048];
        __shared__ int s_warp_sum[32];
        __shared__ int s_gt_warp[32];
        __shared__ int s_eq_warp[32];
        __shared__ uint32_t s_prefix_val;
        __shared__ uint32_t s_prefix_mask;
        __shared__ int s_remaining;
        __shared__ int s_total_above;
        __shared__ int s_done;

        if (tid == 0) {
            s_prefix_val = 0u;
            s_prefix_mask = 0u;
            s_remaining = prior_group_budget;
            s_total_above = 0;
            s_done = 0;
        }
        if (tid < 512) {
            reinterpret_cast<uint4*>(s_hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
        }
        mla_pdl_wait();
        __syncthreads();

        const float* scores = scores_in + static_cast<size_t>(q_local) * static_cast<size_t>(scores_stride);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u;

        if constexpr (kMode == 2) {
            // 32-warp streaming 3-pass (11+11+10 bit) radix select for > 40960 groups (up to 1M ctx).
            // Uses 256-bit (8-float) loads during histogram passes when 32-byte aligned, falling back
            // cleanly to 128-bit or scalar loads for unaligned strides and tail chunks.
            const bool aligned32 = (reinterpret_cast<uintptr_t>(scores) & 31u) == 0u;
            for (int pass = 0; pass < 3 && !s_done; ++pass) {
                const uint32_t shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
                const uint32_t bmask = (pass < 2) ? 0x7FFu : 0x3FFu;
                if (pass > 0) {
                    if (tid < 512) {
                        reinterpret_cast<uint4*>(s_hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
                    }
                    __syncthreads();
                }
                const uint32_t pval = s_prefix_val;
                const uint32_t pmask = s_prefix_mask;
                uint32_t zero_cnt = 0u;
                auto hist_key = [&](uint32_t key) {
                    if (pass == 0) {
                        if (key == 0x80000000u) ++zero_cnt;
                        else atomicAdd(&s_hist[key >> 21], 1u);
                    } else if ((key & pmask) == pval) {
                        atomicAdd(&s_hist[(key >> shift) & bmask], 1u);
                    }
                };
                for (int base = 0; base < valid_groups; base += 8192) {
                    const int idx = base + tid * 8;
                    if (aligned32 && idx + 7 < valid_groups) {
                        uint4 r0, r1;
                        ld_global_ef_v8(&scores[idx], r0, r1);
                        hist_key(dev_float_to_ordered_u32(__uint_as_float(r0.x)));
                        hist_key(dev_float_to_ordered_u32(__uint_as_float(r0.y)));
                        hist_key(dev_float_to_ordered_u32(__uint_as_float(r0.z)));
                        hist_key(dev_float_to_ordered_u32(__uint_as_float(r0.w)));
                        hist_key(dev_float_to_ordered_u32(__uint_as_float(r1.x)));
                        hist_key(dev_float_to_ordered_u32(__uint_as_float(r1.y)));
                        hist_key(dev_float_to_ordered_u32(__uint_as_float(r1.z)));
                        hist_key(dev_float_to_ordered_u32(__uint_as_float(r1.w)));
                    } else {
                        uint32_t k[4];
                        topk_load_u4_keys(scores, valid_groups, idx, aligned16, k);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (idx + i < valid_groups) hist_key(k[i]);
                        }
                        if (idx + 4 < valid_groups) {
                            topk_load_u4_keys(scores, valid_groups, idx + 4, aligned16, k);
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                if (idx + 4 + i < valid_groups) hist_key(k[i]);
                            }
                        }
                    }
                }
                if (pass == 0) {
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
                    }
                    if (lane == 0 && zero_cnt > 0u) atomicAdd(&s_hist[1024], zero_cnt);
                }
                __syncthreads();
                topk_scan_hist_32w(s_hist, warp, lane, pass, shift, bmask, s_warp_sum,
                                   s_prefix_val, s_prefix_mask, s_remaining, s_total_above, s_done);
            }

            const uint32_t cutoff = s_prefix_val;
            const uint32_t cutoff_mask = s_prefix_mask;
            const int total_above = s_total_above;
            const int tie_needed = prior_group_budget - total_above;
            int cur_gt = 0;
            int cur_eq = 0;
            for (int base = 0; base < valid_groups; base += 4096) {
                if (cur_gt >= total_above && cur_eq >= tie_needed) {
                    break;
                }
                uint32_t k[4];
                const int idx = base + tid * 4;
                topk_load_u4_keys(scores, valid_groups, idx, aligned16, k);
                topk_emit_chunk4_canonical_32w(idx, valid_groups, warp, lane, k, cutoff, cutoff_mask,
                                               tie_needed, group_size, cur_gt, cur_eq,
                                               s_gt_warp, s_eq_warp, out_row);
            }
        } else {
            // Single-read register + optional dynamic-SMEM path (up to 16384 or 40960 groups).
            uint32_t c0[4], c1[4], c2[4], c3[4];
            [[maybe_unused]] uint32_t c4[4];
            const int t4 = tid * 4;

            topk_load_u4_keys(scores, valid_groups, t4, aligned16, c0);
            if (valid_groups > 4096) topk_load_u4_keys(scores, valid_groups, 4096 + t4, aligned16, c1);
            if (valid_groups > 8192) topk_load_u4_keys(scores, valid_groups, 8192 + t4, aligned16, c2);
            if (valid_groups > 12288) topk_load_u4_keys(scores, valid_groups, 12288 + t4, aligned16, c3);
            if constexpr (kMode == 1) {
                if (valid_groups > 16384) topk_load_u4_keys(scores, valid_groups, 16384 + t4, aligned16, c4);
            }

            // Pass 0 (top 11 bits, shift 21) with zero-score warp aggregation.
            uint32_t zero_cnt = 0u;
            auto acc0 = [&](const uint32_t c[4], int b) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (b + i < valid_groups) {
                        if (c[i] == 0x80000000u) ++zero_cnt;
                        else atomicAdd(&s_hist[c[i] >> 21], 1u);
                    }
                }
            };
            acc0(c0, t4);
            if (valid_groups > 4096) acc0(c1, 4096 + t4);
            if (valid_groups > 8192) acc0(c2, 8192 + t4);
            if (valid_groups > 12288) acc0(c3, 12288 + t4);
            if constexpr (kMode == 1) {
                if (valid_groups > 16384) acc0(c4, 16384 + t4);
                // Upper 20480 groups (20480..40959) are loaded once from DRAM, counted into pass 0,
                // and cached in bank-conflict-free striped dynamic shared memory for passes 1, 2, and emit.
                if (valid_groups > 20480) {
                    #pragma unroll 1
                    for (int sc = 0; sc < 5; ++sc) {
                        const int chunk_base = 20480 + sc * 4096;
                        if (valid_groups > chunk_base) {
                            uint32_t tk[4];
                            const int bt = chunk_base + t4;
                            topk_load_u4_keys(scores, valid_groups, bt, aligned16, tk);
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                s_tail_keys[(sc * 4 + i) * 1024 + tid] = tk[i];
                            }
                            acc0(tk, bt);
                        }
                    }
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
            }
            if (lane == 0 && zero_cnt > 0u) atomicAdd(&s_hist[1024], zero_cnt);
            __syncthreads();

            topk_scan_hist_32w(s_hist, warp, lane, 0, 21u, 0x7FFu, s_warp_sum,
                               s_prefix_val, s_prefix_mask, s_remaining, s_total_above, s_done);

            // Passes 1 & 2: zero global memory traffic (100% registers + on-chip SMEM).
            for (int pass = 1; pass < 3 && !s_done; ++pass) {
                const uint32_t shift = (pass == 1) ? 10u : 0u;
                const uint32_t bmask = (pass == 1) ? 0x7FFu : 0x3FFu;
                if (tid < 512) {
                    reinterpret_cast<uint4*>(s_hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
                const uint32_t pval = s_prefix_val;
                const uint32_t pmask = s_prefix_mask;
                auto accp = [&](const uint32_t c[4], int b) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (b + i < valid_groups && ((c[i] & pmask) == pval)) {
                            atomicAdd(&s_hist[(c[i] >> shift) & bmask], 1u);
                        }
                    }
                };
                accp(c0, t4);
                if (valid_groups > 4096) accp(c1, 4096 + t4);
                if (valid_groups > 8192) accp(c2, 8192 + t4);
                if (valid_groups > 12288) accp(c3, 12288 + t4);
                if constexpr (kMode == 1) {
                    if (valid_groups > 16384) accp(c4, 16384 + t4);
                    if (valid_groups > 20480) {
                        #pragma unroll 1
                        for (int sc = 0; sc < 5; ++sc) {
                            const int chunk_base = 20480 + sc * 4096;
                            if (valid_groups > chunk_base) {
                                uint32_t tk[4];
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    tk[i] = s_tail_keys[(sc * 4 + i) * 1024 + tid];
                                }
                                accp(tk, chunk_base + t4);
                            }
                        }
                    }
                }
                __syncthreads();
                topk_scan_hist_32w(s_hist, warp, lane, pass, shift, bmask, s_warp_sum,
                                   s_prefix_val, s_prefix_mask, s_remaining, s_total_above, s_done);
            }

            const uint32_t cutoff = s_prefix_val;
            const uint32_t cutoff_mask = s_prefix_mask;
            const int total_above = s_total_above;
            const int tie_needed = prior_group_budget - total_above;
            int cur_gt = 0;
            int cur_eq = 0;
            topk_emit_chunk4_canonical_32w(t4, valid_groups, warp, lane, c0, cutoff, cutoff_mask,
                                           tie_needed, group_size, cur_gt, cur_eq,
                                           s_gt_warp, s_eq_warp, out_row);
            if (valid_groups > 4096) {
                topk_emit_chunk4_canonical_32w(4096 + t4, valid_groups, warp, lane, c1, cutoff, cutoff_mask,
                                               tie_needed, group_size, cur_gt, cur_eq,
                                               s_gt_warp, s_eq_warp, out_row);
            }
            if (valid_groups > 8192) {
                topk_emit_chunk4_canonical_32w(8192 + t4, valid_groups, warp, lane, c2, cutoff, cutoff_mask,
                                               tie_needed, group_size, cur_gt, cur_eq,
                                               s_gt_warp, s_eq_warp, out_row);
            }
            if (valid_groups > 12288) {
                topk_emit_chunk4_canonical_32w(12288 + t4, valid_groups, warp, lane, c3, cutoff, cutoff_mask,
                                               tie_needed, group_size, cur_gt, cur_eq,
                                               s_gt_warp, s_eq_warp, out_row);
            }
            if constexpr (kMode == 1) {
                if (valid_groups > 16384 && !(cur_gt >= total_above && cur_eq >= tie_needed)) {
                    topk_emit_chunk4_canonical_32w(16384 + t4, valid_groups, warp, lane, c4, cutoff, cutoff_mask,
                                                   tie_needed, group_size, cur_gt, cur_eq,
                                                   s_gt_warp, s_eq_warp, out_row);
                }
                if (valid_groups > 20480) {
                    #pragma unroll 1
                    for (int sc = 0; sc < 5; ++sc) {
                        const int chunk_base = 20480 + sc * 4096;
                        if (valid_groups <= chunk_base || (cur_gt >= total_above && cur_eq >= tie_needed)) {
                            break;
                        }
                        uint32_t tk[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            tk[i] = s_tail_keys[(sc * 4 + i) * 1024 + tid];
                        }
                        topk_emit_chunk4_canonical_32w(
                            chunk_base + t4, valid_groups, warp, lane, tk, cutoff, cutoff_mask,
                            tie_needed, group_size, cur_gt, cur_eq, s_gt_warp, s_eq_warp, out_row);
                    }
                }
            }
        }
    }

    // Unconditionally append own-group causal tokens [group_size * own_group .. pos].
    if (tid < group_size) {
        const int32_t tok = own_group * group_size + tid;
        out_row[prior_token_budget + tid] = (pos >= 0 && tok <= pos) ? tok : -1;
    }
}

// -----------------------------------------------------------------------------
// 5. Vectorized Split-N GEMV (T=1..3) & SM120 TC (T>=4) absorb_q / unabsorb_v_gated
// -----------------------------------------------------------------------------
// T = 1..3 Split-N 256-bit v8 vectorized absorb_q: grid = (8, num_heads), block = 128 (4 warps).
// Saturates 256..512 CTAs across all 188 SMs and reads W_UK once for all T tokens!
template <int kTokens>
__global__ __launch_bounds__(128, 4) void hy41_mla_absorb_q_gemv_kernel(
    const BF16* __restrict__ q,
    const BF16* __restrict__ kv_b_proj,
    BF16* __restrict__ q_absorbed,
    int num_heads) {
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kQk = static_cast<int>(Hy41Config::kQkHeadDim);       // 256
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);    // 512

    const int n_base = static_cast<int>(blockIdx.x) * 64;
    const int h = static_cast<int>(blockIdx.y);
    if (h >= num_heads) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;
    const int col_v8 = lane & 3;                   // 0..3 -> 16 BF16 each = 64 cols
    const int k_in_warp = lane >> 2;               // 0..7 -> 8 rows per warp

    __shared__ float s_q[kTokens][kNope];
    #pragma unroll
    for (int t = 0; t < kTokens; ++t) {
        const BF16* q_row =
            q + (static_cast<size_t>(t) * num_heads + h) * kQk;
        if (tid < 24) {
            const uint4 qv = ld_global_ca_u4(q_row + (tid << 3));
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.w));
            const int d0 = tid << 3;
            s_q[t][d0 + 0] = f0.x; s_q[t][d0 + 1] = f0.y;
            s_q[t][d0 + 2] = f1.x; s_q[t][d0 + 3] = f1.y;
            s_q[t][d0 + 4] = f2.x; s_q[t][d0 + 5] = f2.y;
            s_q[t][d0 + 6] = f3.x; s_q[t][d0 + 7] = f3.y;
        }
    }
    __syncthreads();

    const BF16* w_uk = kv_b_proj + static_cast<size_t>(h) * kMlaKvBProjHeadStride * kLora;
    const bool w_aligned32 = ((reinterpret_cast<uintptr_t>(w_uk) & 31u) == 0u);
    float acc[kTokens][16];
    #pragma unroll
    for (int t = 0; t < kTokens; ++t) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[t][i] = 0.0f;
    }

    const int col_off = n_base + (col_v8 << 4);
    for (int d = warp * 8 + k_in_warp; d < kNope; d += 32) {
        uint4 wa, wb;
        const BF16* w_ptr = w_uk + static_cast<size_t>(d) * kLora + col_off;
        if (w_aligned32) {
            ld_global_na_en_v8(w_ptr, wa, wb);
        } else {
            wa = ld_global_na_en_u4(w_ptr);
            wb = ld_global_na_en_u4(w_ptr + 8);
        }
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.w));
        const float2 w4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
        const float2 w5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
        const float2 w6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.z));
        const float2 w7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.w));
        #pragma unroll
        for (int t = 0; t < kTokens; ++t) {
            const float qv = s_q[t][d];
            acc[t][0] = fmaf(qv, w0.x, acc[t][0]);
            acc[t][1] = fmaf(qv, w0.y, acc[t][1]);
            acc[t][2] = fmaf(qv, w1.x, acc[t][2]);
            acc[t][3] = fmaf(qv, w1.y, acc[t][3]);
            acc[t][4] = fmaf(qv, w2.x, acc[t][4]);
            acc[t][5] = fmaf(qv, w2.y, acc[t][5]);
            acc[t][6] = fmaf(qv, w3.x, acc[t][6]);
            acc[t][7] = fmaf(qv, w3.y, acc[t][7]);
            acc[t][8] = fmaf(qv, w4.x, acc[t][8]);
            acc[t][9] = fmaf(qv, w4.y, acc[t][9]);
            acc[t][10] = fmaf(qv, w5.x, acc[t][10]);
            acc[t][11] = fmaf(qv, w5.y, acc[t][11]);
            acc[t][12] = fmaf(qv, w6.x, acc[t][12]);
            acc[t][13] = fmaf(qv, w6.y, acc[t][13]);
            acc[t][14] = fmaf(qv, w7.x, acc[t][14]);
            acc[t][15] = fmaf(qv, w7.y, acc[t][15]);
        }
    }

    // Reduce 8 k_in_warp lanes within each warp, then 4 warps via SMEM.
    __shared__ float s_red[4][64];
    #pragma unroll
    for (int t = 0; t < kTokens; ++t) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc[t][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[t][i], 4);
            acc[t][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[t][i], 8);
            acc[t][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[t][i], 16);
        }
        if (k_in_warp == 0) {
            const int c0 = col_v8 << 4;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_red[warp][c0 + i] = acc[t][i];
            }
        }
        __syncthreads();
        if (tid < 8) {
            const int c0 = tid << 3;
            uint4 out4;
            out4.x = dev_pack_bf16x2(
                (s_red[0][c0 + 0] + s_red[1][c0 + 0]) + (s_red[2][c0 + 0] + s_red[3][c0 + 0]),
                (s_red[0][c0 + 1] + s_red[1][c0 + 1]) + (s_red[2][c0 + 1] + s_red[3][c0 + 1]));
            out4.y = dev_pack_bf16x2(
                (s_red[0][c0 + 2] + s_red[1][c0 + 2]) + (s_red[2][c0 + 2] + s_red[3][c0 + 2]),
                (s_red[0][c0 + 3] + s_red[1][c0 + 3]) + (s_red[2][c0 + 3] + s_red[3][c0 + 3]));
            out4.z = dev_pack_bf16x2(
                (s_red[0][c0 + 4] + s_red[1][c0 + 4]) + (s_red[2][c0 + 4] + s_red[3][c0 + 4]),
                (s_red[0][c0 + 5] + s_red[1][c0 + 5]) + (s_red[2][c0 + 5] + s_red[3][c0 + 5]));
            out4.w = dev_pack_bf16x2(
                (s_red[0][c0 + 6] + s_red[1][c0 + 6]) + (s_red[2][c0 + 6] + s_red[3][c0 + 6]),
                (s_red[0][c0 + 7] + s_red[1][c0 + 7]) + (s_red[2][c0 + 7] + s_red[3][c0 + 7]));
            BF16* dst = q_absorbed + (static_cast<size_t>(t) * num_heads + h) * kLora;
            *reinterpret_cast<uint4*>(dst + n_base + c0) = out4;
        }
        if (t + 1 < kTokens) __syncthreads();
    }
}

// T >= 4 SM120 BF16 Tensor Core absorb_q (strict FP32 accum): BM=16, BN=64, BK=32.
// 2-stage double-buffered SMEM (10 KiB) + 256-bit v8 global loads -> 4x fewer barriers
// and full global-load / MMA overlap; grid = (8, ceil(T/16), num_heads), 128 threads.
__global__ __launch_bounds__(128, 4) void hy41_mla_absorb_q_tc_kernel(
    const BF16* __restrict__ q,
    const BF16* __restrict__ kv_b_proj,
    BF16* __restrict__ q_absorbed,
    int num_queries,
    int num_heads) {
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192 = 6 * 32
    constexpr int kQk = static_cast<int>(Hy41Config::kQkHeadDim);       // 256
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);    // 512

    const int n_base = static_cast<int>(blockIdx.x) * 64;
    const int t_base = static_cast<int>(blockIdx.y) * 16;
    const int h = static_cast<int>(blockIdx.z);
    if (t_base >= num_queries || h >= num_heads) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 10 KiB double-buffered swizzled SMEM.
    __shared__ alignas(16) BF16 s_q[2][16][32];
    __shared__ alignas(16) BF16 s_w[2][32][64];

    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const BF16* w_uk = kv_b_proj + static_cast<size_t>(h) * kMlaKvBProjHeadStride * kLora;
    const bool q_aligned32 = ((reinterpret_cast<uintptr_t>(q) & 31u) == 0u);
    const bool w_aligned32 = ((reinterpret_cast<uintptr_t>(w_uk) & 31u) == 0u);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    const int w_r = tid >> 2;         // 0..31
    const int w_c = (tid & 3) << 4;   // 0, 16, 32, 48 (16 BF16 = 32B -> 1 v8 load!)
    const int q_r_ld = tid >> 1;      // 0..15 (for tid < 32)
    const int q_c_ld = (tid & 1) << 4;// 0 or 16 (16 BF16 = 32B -> 1 v8 load!)
    const int q_t_idx = t_base + q_r_ld;
    const bool q_load_valid = (tid < 32) && (q_t_idx < num_queries);
    const BF16* q_src_base =
        q_load_valid ? (q + (static_cast<size_t>(q_t_idx) * num_heads + h) * kQk + q_c_ld) : nullptr;

    const int a_r = lane & 15;
    const int a_c_off = (lane & 16) >> 1;
    const int b_r_off = lane & 15;
    const int b_c = warp * 16 + ((lane & 16) >> 1);

    auto load_tile = [&](int kb, uint4& wa, uint4& wb, uint4& qa, uint4& qb) {
        const BF16* wp = w_uk + static_cast<size_t>(kb + w_r) * kLora + n_base + w_c;
        if (w_aligned32) {
            ld_global_na_en_v8(wp, wa, wb);
        } else {
            wa = ld_global_na_en_u4(wp);
            wb = ld_global_na_en_u4(wp + 8);
        }
        if (tid < 32) {
            if (q_load_valid) {
                const BF16* qp = q_src_base + kb;
                if (q_aligned32) {
                    ld_global_ca_v8(qp, qa, qb);
                } else {
                    qa = ld_global_ca_u4(qp);
                    qb = ld_global_ca_u4(qp + 8);
                }
            } else {
                qa = zero4;
                qb = zero4;
            }
        }
    };

    auto store_tile = [&](int stg, const uint4& wa, const uint4& wb, const uint4& qa, const uint4& qb) {
        *reinterpret_cast<uint4*>(&s_w[stg][w_r][swz64(w_r, w_c)]) = wa;
        *reinterpret_cast<uint4*>(&s_w[stg][w_r][swz64(w_r, w_c + 8)]) = wb;
        if (tid < 32) {
            *reinterpret_cast<uint4*>(&s_q[stg][q_r_ld][swz32(q_r_ld, q_c_ld)]) = qa;
            *reinterpret_cast<uint4*>(&s_q[stg][q_r_ld][swz32(q_r_ld, q_c_ld + 8)]) = qb;
        }
    };

    // Prologue: load first BK=32 tile into stage 0.
    uint4 wa, wb, qa, qb;
    load_tile(0, wa, wb, qa, qb);
    store_tile(0, wa, wb, qa, qb);
    __syncthreads();

    int stg = 0;
    #pragma unroll
    for (int step = 0; step < kNope / 32; ++step) {
        const int next_kb = (step + 1) * 32;
        if (next_kb < kNope) {
            load_tile(next_kb, wa, wb, qa, qb);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16;
            uint4 af, bf;
            ldmatrix_x4_b16(af.x, af.y, af.z, af.w, &s_q[stg][a_r][swz32(a_r, k_off + a_c_off)]);
            const int br = k_off + b_r_off;
            ldmatrix_x4_trans_b16(bf.x, bf.y, bf.z, bf.w, &s_w[stg][br][swz64(br, b_c)]);
            mma_m16n8k16_bf16_f32(o0.x, o0.y, o0.z, o0.w, af.x, af.y, af.z, af.w, bf.x, bf.y);
            mma_m16n8k16_bf16_f32(o1.x, o1.y, o1.z, o1.w, af.x, af.y, af.z, af.w, bf.z, bf.w);
        }

        if (next_kb < kNope) {
            store_tile(stg ^ 1, wa, wb, qa, qb);
            __syncthreads();
            stg ^= 1;
        }
    }

    const int row0 = t_base + (lane >> 2);
    const int row1 = row0 + 8;
    const int col0 = n_base + warp * 16 + ((lane & 3) << 1);
    const int col1 = col0 + 8;
    if (row0 < num_queries) {
        BF16* dst0 = q_absorbed + (static_cast<size_t>(row0) * num_heads + h) * kLora;
        *reinterpret_cast<Word*>(dst0 + col0) = dev_pack_bf16x2(o0.x, o0.y);
        *reinterpret_cast<Word*>(dst0 + col1) = dev_pack_bf16x2(o1.x, o1.y);
    }
    if (row1 < num_queries) {
        BF16* dst1 = q_absorbed + (static_cast<size_t>(row1) * num_heads + h) * kLora;
        *reinterpret_cast<Word*>(dst1 + col0) = dev_pack_bf16x2(o0.z, o0.w);
        *reinterpret_cast<Word*>(dst1 + col1) = dev_pack_bf16x2(o1.z, o1.w);
    }
}

// T = 1..3 256-bit v8 vectorized Split-N unabsorb_v_gated: grid = (8, num_heads), block = 256.
// Caches o_latent[T, 512] ONCE per block and covers all 512 dims in ONE v8 load per lane!
template <int kTokens, typename InT = float>
__global__ __launch_bounds__(256, 3) void hy41_mla_unabsorb_v_gated_gemv_kernel(
    const InT* __restrict__ o_latent,
    const BF16* __restrict__ kv_b_proj,
    const BF16* __restrict__ gate,
    BF16* __restrict__ out,
    int num_heads) {
    static_assert(std::is_same_v<InT, float> || std::is_same_v<InT, BF16>);
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kV = static_cast<int>(Hy41Config::kVHeadDim);         // 256
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);    // 512

    const int v_block_base = static_cast<int>(blockIdx.x) * 32;
    const int h = static_cast<int>(blockIdx.y);
    if (h >= num_heads) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;

    __shared__ float s_ol[kTokens][kLora];
    #pragma unroll
    for (int t = 0; t < kTokens; ++t) {
        const InT* ol_ptr =
            o_latent + (static_cast<size_t>(t) * num_heads + h) * kLora;
        if constexpr (std::is_same_v<InT, float>) {
            if (tid < 128) {
                const float4 f = *reinterpret_cast<const float4*>(ol_ptr + (tid << 2));
                *reinterpret_cast<float4*>(&s_ol[t][tid << 2]) = f;
            }
        } else {
            if (tid < 64) {
                const uint4 bv = ld_global_ca_u4(ol_ptr + (tid << 3));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
                const int d0 = tid << 3;
                *reinterpret_cast<float4*>(&s_ol[t][d0 + 0]) = make_float4(f0.x, f0.y, f1.x, f1.y);
                *reinterpret_cast<float4*>(&s_ol[t][d0 + 4]) = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        }
    }
    __syncthreads();

    const BF16* w_uv_base =
        kv_b_proj + (static_cast<size_t>(h) * kMlaKvBProjHeadStride + kNope) * kLora;
    const bool w_aligned32 = ((reinterpret_cast<uintptr_t>(w_uv_base) & 31u) == 0u);

    // Each of 8 warps computes 4 output V dims (8 * 4 = 32 dims/block).
    const int r0 = lane << 4; // 32 lanes x 16 BF16 = 512 dims in 1 v8 load!
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int v_dim = v_block_base + step * 8 + warp;
        const BF16* w_row = w_uv_base + static_cast<size_t>(v_dim) * kLora + r0;

        uint4 wv0, wv1;
        if (w_aligned32) {
            ld_global_na_en_v8(w_row, wv0, wv1);
        } else {
            wv0 = ld_global_na_en_u4(w_row);
            wv1 = ld_global_na_en_u4(w_row + 8);
        }

        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv0.w));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.y));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.z));
        const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv1.w));

        #pragma unroll
        for (int t = 0; t < kTokens; ++t) {
            const float4 x0 = *reinterpret_cast<const float4*>(&s_ol[t][r0 + 0]);
            const float4 x1 = *reinterpret_cast<const float4*>(&s_ol[t][r0 + 4]);
            const float4 y0 = *reinterpret_cast<const float4*>(&s_ol[t][r0 + 8]);
            const float4 y1 = *reinterpret_cast<const float4*>(&s_ol[t][r0 + 12]);
            float acc = fmaf(x0.x, a0.x, fmaf(x0.y, a0.y, fmaf(x0.z, a1.x, x0.w * a1.y)));
            acc = fmaf(x1.x, a2.x, fmaf(x1.y, a2.y, fmaf(x1.z, a3.x, fmaf(x1.w, a3.y, acc))));
            acc = fmaf(y0.x, b0.x, fmaf(y0.y, b0.y, fmaf(y0.z, b1.x, fmaf(y0.w, b1.y, acc))));
            acc = fmaf(y1.x, b2.x, fmaf(y1.y, b2.y, fmaf(y1.z, b3.x, fmaf(y1.w, b3.y, acc))));
            acc = warp_reduce_sum_f32(acc);
            if (lane == 0) {
                const size_t out_idx =
                    (static_cast<size_t>(t) * num_heads + h) * kV + static_cast<size_t>(v_dim);
                if (gate != nullptr) {
                    acc *= dev_sigmoid(__bfloat162float(gate[out_idx]));
                }
                out[out_idx] = __float2bfloat16(acc);
            }
        }
    }
}

// T >= 4 SM120 BF16 Tensor Core unabsorb_v_gated (strict FP32 accum + fused gate epilogue).
// BM=16, BN=32, BK=64, 2-stage double-buffered SMEM (12 KiB) + 256-bit v8 loads on W_UV.
// Supports both FP32 (cast on the fly) and direct BF16 o_latent input (zero cast overhead).
template <typename InT = float>
__global__ __launch_bounds__(128, 4) void hy41_mla_unabsorb_v_gated_tc_kernel(
    const InT* __restrict__ o_latent,
    const BF16* __restrict__ kv_b_proj,
    const BF16* __restrict__ gate,
    BF16* __restrict__ out,
    int num_queries,
    int num_heads) {
    static_assert(std::is_same_v<InT, float> || std::is_same_v<InT, BF16>);
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kV = static_cast<int>(Hy41Config::kVHeadDim);         // 256
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);    // 512 = 8 * 64

    const int v_base = static_cast<int>(blockIdx.x) * 32;
    const int t_base = static_cast<int>(blockIdx.y) * 16;
    const int h = static_cast<int>(blockIdx.z);
    if (t_base >= num_queries || h >= num_heads) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 12 KiB double-buffered swizzled SMEM.
    __shared__ alignas(16) BF16 s_ol[2][16][64];
    __shared__ alignas(16) BF16 s_w[2][32][64];

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const BF16* w_uv =
        kv_b_proj + (static_cast<size_t>(h) * kMlaKvBProjHeadStride + kNope + v_base) * kLora;
    const bool w_aligned32 = ((reinterpret_cast<uintptr_t>(w_uv) & 31u) == 0u);
    [[maybe_unused]] const bool ol_aligned32 = ((reinterpret_cast<uintptr_t>(o_latent) & 31u) == 0u);

    const int ol_r = tid >> 3;        // 0..15
    const int ol_c = (tid & 7) << 3;  // 0, 8, ..., 56 (8 elements per thread -> 64 cols/row)
    const int ol_t_idx = t_base + ol_r;
    const bool ol_valid = (ol_t_idx < num_queries);
    const InT* ol_src_base =
        ol_valid ? (o_latent + (static_cast<size_t>(ol_t_idx) * num_heads + h) * kLora + ol_c) : nullptr;

    const int w_r = tid >> 2;         // 0..31
    const int w_c = (tid & 3) << 4;   // 0, 16, 32, 48 (16 BF16 = 32B -> 1 v8 load!)

    const int a_r = lane & 15;
    const int a_c_off = (lane & 16) >> 1;
    const int b_r = warp * 8 + (lane & 7);
    const int b_c_off = (lane & 8);

    auto load_tile = [&](int kb, uint4& wa, uint4& wb, uint4& ol_bf) {
        const BF16* wp = w_uv + static_cast<size_t>(w_r) * kLora + kb + w_c;
        if (w_aligned32) {
            ld_global_na_en_v8(wp, wa, wb);
        } else {
            wa = ld_global_na_en_u4(wp);
            wb = ld_global_na_en_u4(wp + 8);
        }
        if (ol_valid) {
            const InT* op = ol_src_base + kb;
            if constexpr (std::is_same_v<InT, float>) {
                uint4 fa_u, fb_u;
                if (ol_aligned32) {
                    ld_global_ca_v8(op, fa_u, fb_u);
                } else {
                    fa_u = ld_global_ca_u4(op);
                    fb_u = ld_global_ca_u4(op + 4);
                }
                ol_bf.x = dev_pack_bf16x2(__uint_as_float(fa_u.x), __uint_as_float(fa_u.y));
                ol_bf.y = dev_pack_bf16x2(__uint_as_float(fa_u.z), __uint_as_float(fa_u.w));
                ol_bf.z = dev_pack_bf16x2(__uint_as_float(fb_u.x), __uint_as_float(fb_u.y));
                ol_bf.w = dev_pack_bf16x2(__uint_as_float(fb_u.z), __uint_as_float(fb_u.w));
            } else {
                ol_bf = ld_global_ca_u4(op);
            }
        } else {
            ol_bf = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_tile = [&](int stg, const uint4& wa, const uint4& wb, const uint4& ol_bf) {
        *reinterpret_cast<uint4*>(&s_w[stg][w_r][swz64(w_r, w_c)]) = wa;
        *reinterpret_cast<uint4*>(&s_w[stg][w_r][swz64(w_r, w_c + 8)]) = wb;
        *reinterpret_cast<uint4*>(&s_ol[stg][ol_r][swz64(ol_r, ol_c)]) = ol_bf;
    };

    // Prologue: load first BK=64 tile into stage 0.
    uint4 wa, wb, ol_bf;
    load_tile(0, wa, wb, ol_bf);
    store_tile(0, wa, wb, ol_bf);
    __syncthreads();

    int stg = 0;
    #pragma unroll
    for (int step = 0; step < kLora / 64; ++step) {
        const int next_kb = (step + 1) * 64;
        if (next_kb < kLora) {
            load_tile(next_kb, wa, wb, ol_bf);
        }

        // 4 MMA K-steps over BK = 64 (each warp owns 8 V-dims -> 1 m16n8k16 per step).
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 16;
            uint4 af;
            ldmatrix_x4_b16(af.x, af.y, af.z, af.w, &s_ol[stg][a_r][swz64(a_r, k_off + a_c_off)]);
            Word b0, b1;
            ldmatrix_x2_b16(b0, b1, &s_w[stg][b_r][swz64(b_r, k_off + b_c_off)]);
            mma_m16n8k16_bf16_f32(
                acc.x, acc.y, acc.z, acc.w, af.x, af.y, af.z, af.w, b0, b1);
        }

        if (next_kb < kLora) {
            store_tile(stg ^ 1, wa, wb, ol_bf);
            __syncthreads();
            stg ^= 1;
        }
    }

    const int row0 = t_base + (lane >> 2);
    const int row1 = row0 + 8;
    const int col = v_base + warp * 8 + ((lane & 3) << 1);
    if (row0 < num_queries) {
        const size_t idx0 = (static_cast<size_t>(row0) * num_heads + h) * kV + col;
        float x = acc.x;
        float y = acc.y;
        if (gate != nullptr) {
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + idx0));
            x *= dev_sigmoid(gf.x);
            y *= dev_sigmoid(gf.y);
        }
        *reinterpret_cast<Word*>(out + idx0) = dev_pack_bf16x2(x, y);
    }
    if (row1 < num_queries) {
        const size_t idx1 = (static_cast<size_t>(row1) * num_heads + h) * kV + col;
        float x = acc.z;
        float y = acc.w;
        if (gate != nullptr) {
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + idx1));
            x *= dev_sigmoid(gf.x);
            y *= dev_sigmoid(gf.y);
        }
        *reinterpret_cast<Word*>(out + idx1) = dev_pack_bf16x2(x, y);
    }
}

__global__ void hy41_cast_f32_to_bf16_vec4_kernel(
    const float* __restrict__ src, BF16* __restrict__ dst, size_t n_vec4) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_vec4) {
        const float4 f = reinterpret_cast<const float4*>(src)[idx];
        reinterpret_cast<uint2*>(dst)[idx] =
            make_uint2(dev_pack_bf16x2(f.x, f.y), dev_pack_bf16x2(f.z, f.w));
    }
}

__global__ void hy41_apply_gate_inplace_vec8_kernel(
    BF16* __restrict__ out, const BF16* __restrict__ gate, size_t n_vec8) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_vec8) {
        const uint4 ov = ld_global_ca_u4(out + (idx << 3));
        const uint4 gv = ld_global_ca_u4(gate + (idx << 3));
        auto mul2 = [](Word o_w, Word g_w) -> Word {
            const float2 of = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o_w));
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g_w));
            return dev_pack_bf16x2(of.x * dev_sigmoid(gf.x), of.y * dev_sigmoid(gf.y));
        };
        uint4 res;
        res.x = mul2(ov.x, gv.x);
        res.y = mul2(ov.y, gv.y);
        res.z = mul2(ov.z, gv.z);
        res.w = mul2(ov.w, gv.w);
        reinterpret_cast<uint4*>(out)[idx] = res;
    }
}

// -----------------------------------------------------------------------------
// 6. SM120 Tensor Core Split-KV FlashMLA Absorbed Decode (Single-Seq & Batched)
// -----------------------------------------------------------------------------
// Geometry:
//   - Grid:  (head_groups = ceil(H/16), num_queries, split_k) -> L2-optimal head reuse!
//   - Block: 128 threads = 4 warps. Each warp owns 128 latent dims (512/4) + 16 RoPE dims (64/4).
//   - Tile:  16 Q heads x Bc=16 compressed KV tokens via strict-FP32 BF16 mma.sync.m16n8k16.
//   - Double-buffered score reduction SMEM -> only 1 __syncthreads() per 16 KV tokens (32x fewer
//     barriers than scalar 2-barriers/token!) and ZERO epilogue warp merge!
//   - 27 KiB SMEM -> 3 CTAs/SM; 16x-256x fewer KV reads via head sharing + L2 reuse!
template <bool kIsFp8Kv, bool kSplitK, bool kBatched>
__global__ __launch_bounds__(128, 3) void hy41_flash_mla_tc16_stage1_kernel(
    const BF16* __restrict__ q_absorbed,
    const BF16* __restrict__ q_rope_buf,
    int q_rope_stride,
    int q_rope_offset,
    int single_hist_len,
    const BF16* __restrict__ kv_bf16,
    const uint8_t* __restrict__ latent_fp8,
    const float* __restrict__ latent_scales,
    const BF16* __restrict__ k_rope_bf16,
    const int32_t* __restrict__ page_tables,
    int max_pages_per_seq,
    HostFastDivMod page_dm,
    int page_size,
    const int32_t* __restrict__ dev_seq_lens,
    const int32_t* __restrict__ query_to_seq,
    const int32_t* __restrict__ seq_page_table_rows,
    int num_seqs,
    const int32_t* __restrict__ query_positions,
    int swa_window_size,
    const int32_t* __restrict__ sparse_indices,
    int num_sparse_indices,
    int broadcast_sparse_indices,
    const BF16* __restrict__ extra_kv_bf16,
    int extra_kv_len_per_seq,
    const float* __restrict__ sinks_f32,
    const BF16* __restrict__ sinks_bf16,
    float* __restrict__ o_latent,
    float* __restrict__ partial_o_arg,
    float* __restrict__ partial_m_arg,
    float* __restrict__ partial_l_arg,
    int num_queries,
    int num_heads,
    int split_k,
    float softmax_scale) {
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);      // 512
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim);   // 64
    constexpr int kComp = static_cast<int>(Hy41Config::kKvCompressedDim); // 576

    const int hg = static_cast<int>(blockIdx.x);
    const int q_idx = static_cast<int>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.z);
    const int head_base = hg * 16;
    if (q_idx >= num_queries || head_base >= num_heads) {
        if constexpr (kSplitK) mla_pdl_trigger();
        return;
    }
    if constexpr (kSplitK) mla_pdl_wait();

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;

    float* partial_o = (partial_o_arg != nullptr) ? partial_o_arg : g_mla_split_o;
    float* partial_m = (partial_m_arg != nullptr) ? partial_m_arg : g_mla_split_m;
    float* partial_l = (partial_l_arg != nullptr) ? partial_l_arg : g_mla_split_l;

    // Resolve sequence metadata (single-seq or graph-safe batched).
    const int seq = (kBatched && query_to_seq != nullptr)
                        ? __ldg(&query_to_seq[q_idx])
                        : ((kBatched && num_seqs != 1) ? q_idx : 0);
    const int hist_len = (kBatched && dev_seq_lens != nullptr) ? __ldg(&dev_seq_lens[seq]) : single_hist_len;
    const int total_len = hist_len + extra_kv_len_per_seq;

    const int32_t* page_table = page_tables;
    if constexpr (kBatched) {
        if (page_tables != nullptr && max_pages_per_seq > 0) {
            const int pt_row =
                (seq_page_table_rows != nullptr) ? __ldg(&seq_page_table_rows[seq]) : seq;
            page_table = page_tables + static_cast<size_t>(pt_row) * max_pages_per_seq;
        }
    }
    const BF16* seq_extra_kv =
        (extra_kv_bf16 != nullptr && extra_kv_len_per_seq > 0)
            ? (extra_kv_bf16 + static_cast<size_t>(kBatched ? seq : 0) * extra_kv_len_per_seq * kComp)
            : nullptr;

    const int32_t qpos =
        (query_positions != nullptr)
            ? __ldg(&query_positions[q_idx])
            : ((kBatched && num_seqs != 1) ? (total_len - 1) : (total_len - num_queries + q_idx));

    const bool use_sparse = (sparse_indices != nullptr && num_sparse_indices > 0);
    int range_start = 0;
    int range_end = 0; // exclusive
    if (use_sparse) {
        const int extra_valid =
            (seq_extra_kv != nullptr)
                ? max(0, min(extra_kv_len_per_seq, static_cast<int>(qpos) - hist_len + 1))
                : 0;
        range_start = 0;
        range_end = num_sparse_indices + extra_valid;
    } else {
        range_end = min(total_len, static_cast<int>(qpos) + 1);
        if (range_end < 0) range_end = 0;
        range_start = (swa_window_size > 0) ? max(0, static_cast<int>(qpos) - swa_window_size + 1) : 0;
        if (range_start > range_end) range_start = range_end;
    }

    int slice_start = range_start;
    int slice_end = range_end;
    if constexpr (kSplitK) {
        const int total_items = range_end - range_start;
        const int total_tiles = (total_items + 15) >> 4;
        const int tiles_per_split = total_tiles / split_k;
        const int rem_tiles = total_tiles - tiles_per_split * split_k;
        const int t0 = split_id * tiles_per_split + min(split_id, rem_tiles);
        const int t_cnt = tiles_per_split + ((split_id < rem_tiles) ? 1 : 0);
        slice_start = range_start + (t0 << 4);
        slice_end = min(range_end, slice_start + (t_cnt << 4));
        if (slice_start >= slice_end) {
            mla_pdl_trigger();
            if (tid < 16 && head_base + tid < num_heads) {
                const int64_t ml_idx =
                    (static_cast<int64_t>(q_idx) * num_heads + (head_base + tid)) * split_k + split_id;
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
            return;
        }
        if (use_sparse) {
            const int32_t* sp_check =
                broadcast_sparse_indices
                    ? (sparse_indices + static_cast<size_t>(kBatched ? seq : 0) * num_sparse_indices)
                    : (sparse_indices + static_cast<size_t>(q_idx) * num_sparse_indices);
            int any_valid = 0;
            for (int item = slice_start + tid; item < slice_end; item += 128) {
                if (item < num_sparse_indices) {
                    const int32_t kpos = __ldg(&sp_check[item]);
                    if (kpos >= 0 && kpos < hist_len && kpos <= qpos) {
                        any_valid = 1;
                        break;
                    }
                } else {
                    const int e = item - num_sparse_indices;
                    if (e >= 0 && e < extra_kv_len_per_seq && hist_len + e <= qpos) {
                        any_valid = 1;
                        break;
                    }
                }
            }
            if (!__syncthreads_or(any_valid)) {
                mla_pdl_trigger();
                if (tid < 16 && head_base + tid < num_heads) {
                    const int64_t ml_idx =
                        (static_cast<int64_t>(q_idx) * num_heads + (head_base + tid)) * split_k + split_id;
                    partial_m[ml_idx] = -INFINITY;
                    partial_l[ml_idx] = 0.0f;
                }
                return;
            }
        }
    } else if (slice_start >= slice_end) {
        // Empty visible range in direct mode -> zero output cleanly.
        for (int h_off = warp; h_off < 16; h_off += 4) {
            const int head = head_base + h_off;
            if (head < num_heads) {
                float* out_ptr = o_latent + (static_cast<size_t>(q_idx) * num_heads + head) * kLora;
                for (int d = lane * 4; d < kLora; d += 128) {
                    *reinterpret_cast<float4*>(out_ptr + d) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        return;
    }

    // 27 KiB SMEM: warp-private s_c[4][16][128] (16 KiB) + s_r[4][16][24] (3 KiB) + s_scores[2] (8 KiB).
    __shared__ alignas(16) BF16 s_c[4][16][128];
    __shared__ alignas(16) BF16 s_r[4][16][24];
    __shared__ alignas(16) float4 s_scores[2][4][32][2];

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    // Stage Q_absorbed[16, 128] and Q_rope[16, 16] for this warp's slice into warp-private SMEM -> registers.
    {
        const int col8 = (lane & 15) * 8;
        const int r_par = lane >> 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 1) + r_par;
            const int head = head_base + r;
            const uint4 qv =
                (head < num_heads)
                    ? ld_global_ca_u4(q_absorbed +
                                      (static_cast<size_t>(q_idx) * num_heads + head) * kLora +
                                      warp * 128 + col8)
                    : zero4;
            *reinterpret_cast<uint4*>(&s_c[warp][r][swz128(r, col8)]) = qv;
        }
        const int qr_row = lane >> 1;      // 0..15
        const int qr_col = (lane & 1) * 8; // 0 or 8
        const int head_r = head_base + qr_row;
        const uint4 qrv =
            (head_r < num_heads)
                ? ld_global_ca_u4(q_rope_buf +
                                  (static_cast<size_t>(q_idx) * num_heads + head_r) *
                                      static_cast<size_t>(q_rope_stride) +
                                  q_rope_offset + warp * 16 + qr_col)
                : zero4;
        *reinterpret_cast<uint4*>(&s_r[warp][qr_row][qr_col]) = qrv;
    }
    __syncwarp();

    uint4 q_c[8];
    const int q_r_idx = lane & 15;
    const int q_c_off = (lane & 16) >> 1;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldmatrix_x4_b16(
            q_c[ks].x, q_c[ks].y, q_c[ks].z, q_c[ks].w,
            &s_c[warp][q_r_idx][swz128(q_r_idx, ks * 16 + q_c_off)]);
    }
    uint4 q_r;
    ldmatrix_x4_b16(q_r.x, q_r.y, q_r.z, q_r.w, &s_r[warp][q_r_idx][q_c_off]);
    __syncwarp();

    const int32_t* sp_row = nullptr;
    if (use_sparse) {
        sp_row = broadcast_sparse_indices
                     ? (sparse_indices + static_cast<size_t>(kBatched ? seq : 0) * num_sparse_indices)
                     : (sparse_indices + static_cast<size_t>(q_idx) * num_sparse_indices);
    }

    float4 o[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        o[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;
    const float scale_log2 = softmax_scale * kLog2E;
    const int pair = lane & 3;
    int score_buf = 0;

    // Main KV loop: 16 KV tokens per iteration, double-buffered score merge (1 barrier / 16 tokens).
    for (int base = slice_start; base < slice_end; base += 16) {
        // Resolve physical slot codes in lanes 0..15 (0 SMEM!).
        // Encoding: >= 0 => physical history slot; <= -2 => extra_kv index (-code - 2); -1 => invalid.
        int my_code = -1;
        if (lane < 16) {
            const int item = base + lane;
            if (item < slice_end) {
                if (use_sparse) {
                    if (item < num_sparse_indices) {
                        const int32_t kpos = __ldg(&sp_row[item]);
                        if (kpos >= 0 && kpos < hist_len && kpos <= qpos) {
                            my_code = dev_kv_physical_slot(page_table, page_dm, page_size, kpos);
                        }
                    } else {
                        const int e = item - num_sparse_indices;
                        if (e >= 0 && e < extra_kv_len_per_seq && hist_len + e <= qpos) {
                            my_code = -(e + 2);
                        }
                    }
                } else {
                    if (item < hist_len) {
                        my_code = dev_kv_physical_slot(page_table, page_dm, page_size, item);
                    } else {
                        const int e = item - hist_len;
                        if (e >= 0 && e < extra_kv_len_per_seq) {
                            my_code = -(e + 2);
                        }
                    }
                }
            }
        }
        const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_code != -1)) & 0xFFFFu;
        if (valid_mask == 0u) {
            continue;
        }

        // Load warp's 128 latent dims + 16 RoPE dims for all 16 rows into warp-private SMEM.
        if constexpr (!kIsFp8Kv) {
            const int col8 = (lane & 15) * 8;
            const int r_par = lane >> 4;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = (j << 1) + r_par;
                const int code = __shfl_sync(0xFFFFFFFFu, my_code, r);
                uint4 cv = zero4;
                if (code >= 0) {
                    cv = ld_global_na_en_u4(kv_bf16 + static_cast<size_t>(code) * kComp +
                                            warp * 128 + col8);
                } else if (code <= -2) {
                    const int e = -code - 2;
                    cv = ld_global_na_en_u4(seq_extra_kv + static_cast<size_t>(e) * kComp +
                                            warp * 128 + col8);
                }
                *reinterpret_cast<uint4*>(&s_c[warp][r][swz128(r, col8)]) = cv;
            }
            const int rr = lane >> 1;      // 0..15
            const int rc = (lane & 1) * 8; // 0 or 8
            const int code_r = __shfl_sync(0xFFFFFFFFu, my_code, rr);
            uint4 rv = zero4;
            if (code_r >= 0) {
                rv = ld_global_na_en_u4(kv_bf16 + static_cast<size_t>(code_r) * kComp +
                                        kLora + warp * 16 + rc);
            } else if (code_r <= -2) {
                const int e = -code_r - 2;
                rv = ld_global_na_en_u4(seq_extra_kv + static_cast<size_t>(e) * kComp +
                                        kLora + warp * 16 + rc);
            }
            *reinterpret_cast<uint4*>(&s_r[warp][rr][rc]) = rv;
        } else {
            // FP8 KV: warp w owns scale group w (128 elements = 8 uint4 per row).
            const int col16 = (lane & 7) * 16;
            const int r_grp = lane >> 3; // 0..3
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = (j << 2) + r_grp;
                const int code = __shfl_sync(0xFFFFFFFFu, my_code, r);
                uint4 b0 = zero4, b1 = zero4;
                if (code >= 0) {
                    const uint4 raw_fp8 = ld_global_na_en_u4(
                        latent_fp8 + static_cast<size_t>(code) * kLora + warp * 128 + col16);
                    const float sc =
                        __ldg(&latent_scales[static_cast<size_t>(code) * kMlaKvFp8ScaleGroups + warp]);
                    dev_dequant_fp8x16_to_bf16x16(raw_fp8, sc, b0, b1);
                } else if (code <= -2) {
                    const int e = -code - 2;
                    const BF16* ep = seq_extra_kv + static_cast<size_t>(e) * kComp + warp * 128 + col16;
                    b0 = ld_global_na_en_u4(ep);
                    b1 = ld_global_na_en_u4(ep + 8);
                }
                *reinterpret_cast<uint4*>(&s_c[warp][r][swz128(r, col16)]) = b0;
                *reinterpret_cast<uint4*>(&s_c[warp][r][swz128(r, col16 + 8)]) = b1;
            }
            const int rr = lane >> 1;      // 0..15
            const int rc = (lane & 1) * 8; // 0 or 8
            const int code_r = __shfl_sync(0xFFFFFFFFu, my_code, rr);
            uint4 rv = zero4;
            if (code_r >= 0) {
                rv = ld_global_na_en_u4(k_rope_bf16 + static_cast<size_t>(code_r) * kRope +
                                        warp * 16 + rc);
            } else if (code_r <= -2) {
                const int e = -code_r - 2;
                rv = ld_global_na_en_u4(seq_extra_kv + static_cast<size_t>(e) * kComp +
                                        kLora + warp * 16 + rc);
            }
            *reinterpret_cast<uint4*>(&s_r[warp][rr][rc]) = rv;
        }
        __syncwarp();

        // Compute warp's partial S_w[16, 16] = Q_c_w @ K_c_w^T + Q_r_w @ K_r_w^T.
        float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int kr = (lane & 7) + ((lane & 16) >> 1);
        const int kc = lane & 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint4 kf;
            ldmatrix_x4_b16(kf.x, kf.y, kf.z, kf.w, &s_c[warp][kr][swz128(kr, ks * 16 + kc)]);
            mma_m16n8k16_bf16_f32(
                s0.x, s0.y, s0.z, s0.w, q_c[ks].x, q_c[ks].y, q_c[ks].z, q_c[ks].w, kf.x, kf.y);
            mma_m16n8k16_bf16_f32(
                s1.x, s1.y, s1.z, s1.w, q_c[ks].x, q_c[ks].y, q_c[ks].z, q_c[ks].w, kf.z, kf.w);
        }
        {
            uint4 kf;
            ldmatrix_x4_b16(kf.x, kf.y, kf.z, kf.w, &s_r[warp][kr][kc]);
            mma_m16n8k16_bf16_f32(
                s0.x, s0.y, s0.z, s0.w, q_r.x, q_r.y, q_r.z, q_r.w, kf.x, kf.y);
            mma_m16n8k16_bf16_f32(
                s1.x, s1.y, s1.z, s1.w, q_r.x, q_r.y, q_r.z, q_r.w, kf.z, kf.w);
        }

        // 4-warp partial score reduction (double-buffered -> strictly 1 barrier per 16 tokens!).
        s_scores[score_buf][warp][lane][0] = s0;
        s_scores[score_buf][warp][lane][1] = s1;
        __syncthreads();

        s0 = s_scores[score_buf][0][lane][0];
        s1 = s_scores[score_buf][0][lane][1];
        #pragma unroll
        for (int sw = 1; sw < 4; ++sw) {
            const float4 wa = s_scores[score_buf][sw][lane][0];
            const float4 wb = s_scores[score_buf][sw][lane][1];
            s0.x += wa.x; s0.y += wa.y; s0.z += wa.z; s0.w += wa.w;
            s1.x += wb.x; s1.y += wb.y; s1.z += wb.z; s1.w += wb.w;
        }
        score_buf ^= 1;

        s0.x *= scale_log2; s0.y *= scale_log2; s0.z *= scale_log2; s0.w *= scale_log2;
        s1.x *= scale_log2; s1.y *= scale_log2; s1.z *= scale_log2; s1.w *= scale_log2;

        if (valid_mask != 0xFFFFu) {
            const int c0 = pair << 1;
            const int c1 = c0 + 1;
            const int c4 = c0 + 8;
            const int c5 = c4 + 1;
            if (!(valid_mask & (1u << c0))) { s0.x = -INFINITY; s0.z = -INFINITY; }
            if (!(valid_mask & (1u << c1))) { s0.y = -INFINITY; s0.w = -INFINITY; }
            if (!(valid_mask & (1u << c4))) { s1.x = -INFINITY; s1.z = -INFINITY; }
            if (!(valid_mask & (1u << c5))) { s1.y = -INFINITY; s1.w = -INFINITY; }
        }

        // Exact online FP32 softmax (guarded against -INFINITY - (-INFINITY)).
        const float n0 = row4_max(fmaxf(fmaxf(s0.x, s0.y), fmaxf(s1.x, s1.y)));
        const float n1 = row4_max(fmaxf(fmaxf(s0.z, s0.w), fmaxf(s1.z, s1.w)));
        const float m_new0 = fmaxf(m0, n0);
        const float m_new1 = fmaxf(m1, n1);
        const float alpha0 =
            (m0 == -INFINITY) ? 0.0f : ((m_new0 == m0) ? 1.0f : dev_ex2_ftz(m0 - m_new0));
        const float alpha1 =
            (m1 == -INFINITY) ? 0.0f : ((m_new1 == m1) ? 1.0f : dev_ex2_ftz(m1 - m_new1));

        const float p0 = (s0.x == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.x - m_new0);
        const float p1 = (s0.y == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.y - m_new0);
        const float p2 = (s0.z == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.z - m_new1);
        const float p3 = (s0.w == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.w - m_new1);
        const float p4 = (s1.x == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.x - m_new0);
        const float p5 = (s1.y == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.y - m_new0);
        const float p6 = (s1.z == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.z - m_new1);
        const float p7 = (s1.w == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.w - m_new1);

        l0 = fmaf(l0, alpha0, (p0 + p1) + (p4 + p5));
        l1 = fmaf(l1, alpha1, (p2 + p3) + (p6 + p7));
        m0 = m_new0;
        m1 = m_new1;

        const uint4 pf = make_uint4(
            dev_pack_bf16x2(p0, p1),
            dev_pack_bf16x2(p2, p3),
            dev_pack_bf16x2(p4, p5),
            dev_pack_bf16x2(p6, p7));

        // O_w[16, 128] = O_w * alpha + P[16, 16] @ s_c[warp][16, 128] (0 extra HBM loads!).
        const int vr = lane & 15;
        const int vc_off = (lane & 16) >> 1;
        #pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            uint4 vf;
            ldmatrix_x4_trans_b16(
                vf.x, vf.y, vf.z, vf.w, &s_c[warp][vr][swz128(vr, ds * 16 + vc_off)]);
            float4& oa = o[2 * ds];
            oa.x *= alpha0; oa.y *= alpha0; oa.z *= alpha1; oa.w *= alpha1;
            mma_m16n8k16_bf16_f32(oa.x, oa.y, oa.z, oa.w, pf.x, pf.y, pf.z, pf.w, vf.x, vf.y);
            float4& ob = o[2 * ds + 1];
            ob.x *= alpha0; ob.y *= alpha0; ob.z *= alpha1; ob.w *= alpha1;
            mma_m16n8k16_bf16_f32(ob.x, ob.y, ob.z, ob.w, pf.x, pf.y, pf.z, pf.w, vf.z, vf.w);
        }
        __syncwarp();
    }

    // Epilogue: ZERO cross-warp merge! Each warp writes its own 128 output dims directly.
    l0 = row4_sum(l0);
    l1 = row4_sum(l1);
    const int row0 = lane >> 2;

    if constexpr (kSplitK) {
        mla_pdl_trigger();
    }

    #pragma unroll
    for (int h_half = 0; h_half < 2; ++h_half) {
        const int head = head_base + row0 + h_half * 8;
        if (head >= num_heads) continue;
        const float m_val = h_half ? m1 : m0;
        const float l_val = h_half ? l1 : l0;
        if constexpr (kSplitK) {
            const int64_t ml_idx =
                (static_cast<int64_t>(q_idx) * num_heads + head) * split_k + split_id;
            if (warp == 0 && pair == 0) {
                partial_m[ml_idx] = m_val;
                partial_l[ml_idx] = l_val;
            }
            if (l_val > 0.0f) {
                float* dst = partial_o + ml_idx * kLora + warp * 128;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float x = h_half ? o[j].z : o[j].x;
                    const float y = h_half ? o[j].w : o[j].y;
                    *reinterpret_cast<float2*>(dst + j * 8 + (pair << 1)) = make_float2(x, y);
                }
            }
        } else {
            float scale_out = (l_val > 0.0f) ? dev_rcp_pos(l_val) : 0.0f;
            if (l_val > 0.0f && (sinks_f32 != nullptr || sinks_bf16 != nullptr)) {
                const float s_h = (sinks_f32 != nullptr)
                                      ? __ldg(&sinks_f32[head])
                                      : __bfloat162float(__ldg(&sinks_bf16[head]));
                const float lse = fmaf(m_val, kLn2, dev_log_pos(l_val));
                scale_out *= dev_sigmoid(lse - s_h);
            }
            float* dst = o_latent + (static_cast<size_t>(q_idx) * num_heads + head) * kLora + warp * 128;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float x = (h_half ? o[j].z : o[j].x) * scale_out;
                const float y = (h_half ? o[j].w : o[j].y) * scale_out;
                *reinterpret_cast<float2*>(dst + j * 8 + (pair << 1)) = make_float2(x, y);
            }
        }
    }
}

// Stage 2 Split-KV Combine Kernel: 128-thread float4 vectorized merge with active-split
// compaction in strict FP32 + fused learnable sink.
__global__ __launch_bounds__(128, 6) void hy41_flash_mla_splitk_combine_kernel(
    const float* __restrict__ partial_o_arg,
    const float* __restrict__ partial_m_arg,
    const float* __restrict__ partial_l_arg,
    const float* __restrict__ sinks_f32,
    const BF16* __restrict__ sinks_bf16,
    float* __restrict__ o_latent,
    int num_queries,
    int num_heads,
    int split_k) {
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank); // 512

    const int head = static_cast<int>(blockIdx.x);
    const int q_idx = static_cast<int>(blockIdx.y);
    if (head >= num_heads || q_idx >= num_queries) return;

    const float* partial_o = (partial_o_arg != nullptr) ? partial_o_arg : g_mla_split_o;
    const float* partial_m = (partial_m_arg != nullptr) ? partial_m_arg : g_mla_split_m;
    const float* partial_l = (partial_l_arg != nullptr) ? partial_l_arg : g_mla_split_l;

    const int tid = static_cast<int>(threadIdx.x); // 0..127 -> 4 floats/thread = 512 floats
    const int64_t base_ml =
        (static_cast<int64_t>(q_idx) * num_heads + head) * static_cast<int64_t>(split_k);

    __shared__ int s_act_idx[kMlaMaxSplits];
    __shared__ float s_act_w[kMlaMaxSplits];
    __shared__ int s_n_act;
    __shared__ float s_final_scale;

    mla_pdl_wait();

    if (tid < 32) {
        float m_loc = -INFINITY;
        for (int s = tid; s < split_k; s += 32) {
            if (partial_l[base_ml + s] > 0.0f) {
                m_loc = fmaxf(m_loc, partial_m[base_ml + s]);
            }
        }
        const float m_max = warp_reduce_max_f32(m_loc);

        float l_loc = 0.0f;
        int n_act = 0;
        for (int s_base = 0; s_base < split_k; s_base += 32) {
            const int s = s_base + tid;
            float w = 0.0f;
            bool active = false;
            if (s < split_k) {
                const float l_s = partial_l[base_ml + s];
                if (l_s > 0.0f && m_max != -INFINITY) {
                    w = dev_ex2_ftz(partial_m[base_ml + s] - m_max);
                    l_loc = fmaf(l_s, w, l_loc);
                    active = (w > 0.0f);
                }
            }
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, active);
            if (active) {
                const int pos = n_act + __popc(mask & ((1u << tid) - 1u));
                s_act_idx[pos] = s;
                s_act_w[pos] = w;
            }
            n_act += __popc(mask);
        }
        const float l_tot = warp_reduce_sum_f32(l_loc);
        if (tid == 0) {
            float sc = (l_tot > 0.0f) ? dev_rcp_pos(l_tot) : 0.0f;
            if (l_tot > 0.0f && (sinks_f32 != nullptr || sinks_bf16 != nullptr)) {
                const float s_h = (sinks_f32 != nullptr)
                                      ? __ldg(&sinks_f32[head])
                                      : __bfloat162float(__ldg(&sinks_bf16[head]));
                const float lse = fmaf(m_max, kLn2, dev_log_pos(l_tot));
                sc *= dev_sigmoid(lse - s_h);
            }
            s_final_scale = sc;
            s_n_act = n_act;
        }
    }
    __syncthreads();

    const float final_scale = s_final_scale;
    const int n_act = s_n_act;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (final_scale != 0.0f && n_act > 0) {
        const int d4 = tid << 2;
        for (int k = 0; k < n_act; ++k) {
            const float w = s_act_w[k];
            const float* po = partial_o + (base_ml + s_act_idx[k]) * kLora + d4;
            const float4 v = *reinterpret_cast<const float4*>(po);
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
    }
    float* out_ptr = o_latent + (static_cast<size_t>(q_idx) * num_heads + head) * kLora;
    reinterpret_cast<float4*>(out_ptr)[tid] =
        make_float4(acc.x * final_scale, acc.y * final_scale,
                    acc.z * final_scale, acc.w * final_scale);
}

// -----------------------------------------------------------------------------
// 6b. High-Throughput 32-Head Double-Buffered Async SM120 TC FlashMLA Prefill
// -----------------------------------------------------------------------------
// Shares compressed KV (latent + k_rope) across ALL 32 Q heads in 1 CTA (2x less L2 traffic
// and 2x less FP8 dequant than 16-head decode), double-buffers KV with cp.async.cg.shared.global
// (BF16) or register prefetch + post-QK dequant (FP8) overlapping KV fetch with QK HMMA,
// writes FP32 or BF16 o_latent directly with zero Split-KV combine,
// and keeps SMEM <= 44.2 KiB so 2 CTAs/SM fit on SM120!
template <bool kIsFp8Kv, bool kBatched, typename OutT = float>
__global__ __launch_bounds__(256, 1) void hy41_flash_mla_prefill_tc32_kernel(
    const BF16* __restrict__ q_absorbed,
    const BF16* __restrict__ q_rope_buf,
    int q_rope_stride,
    int q_rope_offset,
    int single_hist_len,
    const BF16* __restrict__ kv_bf16,
    const uint8_t* __restrict__ latent_fp8,
    const float* __restrict__ latent_scales,
    const BF16* __restrict__ k_rope_bf16,
    const int32_t* __restrict__ page_tables,
    int max_pages_per_seq,
    HostFastDivMod page_dm,
    int page_size,
    const int32_t* __restrict__ dev_seq_lens,
    const int32_t* __restrict__ query_to_seq,
    const int32_t* __restrict__ seq_page_table_rows,
    int num_seqs,
    const int32_t* __restrict__ query_positions,
    int swa_window_size,
    const int32_t* __restrict__ sparse_indices,
    int num_sparse_indices,
    int broadcast_sparse_indices,
    const float* __restrict__ sinks_f32,
    const BF16* __restrict__ sinks_bf16,
    OutT* __restrict__ o_latent,
    int num_queries,
    int num_heads,
    float softmax_scale) {
    static_assert(std::is_same_v<OutT, float> || std::is_same_v<OutT, BF16>);
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);      // 512
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim);   // 64
    constexpr int kComp = static_cast<int>(Hy41Config::kKvCompressedDim); // 576

    const int hg32 = static_cast<int>(blockIdx.x);
    const int q_idx = static_cast<int>(blockIdx.y);
    const int cta_head_base = hg32 * 32;
    if (q_idx >= num_queries || cta_head_base >= num_heads) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int hg_local = warp >> 2;                // 0 (heads 0..15) or 1 (heads 16..31)
    const int d_slice = warp & 3;                  // 0..3 (128 latent dims + 16 RoPE dims)
    const int head_base = cta_head_base + hg_local * 16;

    const int seq = (kBatched && query_to_seq != nullptr)
                        ? __ldg(&query_to_seq[q_idx])
                        : ((kBatched && num_seqs != 1) ? q_idx : 0);
    const int hist_len = (kBatched && dev_seq_lens != nullptr) ? __ldg(&dev_seq_lens[seq]) : single_hist_len;

    const int32_t* page_table = page_tables;
    if constexpr (kBatched) {
        if (page_tables != nullptr && max_pages_per_seq > 0) {
            const int pt_row =
                (seq_page_table_rows != nullptr) ? __ldg(&seq_page_table_rows[seq]) : seq;
            page_table = page_tables + static_cast<size_t>(pt_row) * max_pages_per_seq;
        }
    }

    const int32_t qpos =
        (query_positions != nullptr)
            ? __ldg(&query_positions[q_idx])
            : ((kBatched && num_seqs != 1) ? (hist_len - 1) : (hist_len - num_queries + q_idx));

    const bool use_sparse = (sparse_indices != nullptr && num_sparse_indices > 0);
    int range_start = 0;
    int range_end = 0;
    if (use_sparse) {
        range_start = 0;
        range_end = num_sparse_indices;
    } else {
        range_end = min(hist_len, static_cast<int>(qpos) + 1);
        if (range_end < 0) range_end = 0;
        range_start = (swa_window_size > 0) ? max(0, static_cast<int>(qpos) - swa_window_size + 1) : 0;
        if (range_start > range_end) range_start = range_end;
    }

    if (range_start >= range_end) {
        for (int h_off = d_slice; h_off < 16; h_off += 4) {
            const int head = head_base + h_off;
            if (head < num_heads) {
                OutT* out_ptr = o_latent + (static_cast<size_t>(q_idx) * num_heads + head) * kLora;
                if constexpr (std::is_same_v<OutT, float>) {
                    for (int d = lane * 4; d < kLora; d += 128) {
                        *reinterpret_cast<float4*>(out_ptr + d) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                } else {
                    for (int d = lane * 8; d < kLora; d += 256) {
                        *reinterpret_cast<uint4*>(out_ptr + d) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
        return;
    }

    // 44.13 KiB static SMEM (fits 2 CTAs/SM on SM120):
    //   s_c[2][4][16][128] = 32 KiB, s_r[2][4][16][16] = 4 KiB,
    //   s_scores[2][4][32][2] = 8 KiB, s_codes[2][16] + s_vmask[2] = 136 B.
    __shared__ alignas(16) BF16 s_c[2][4][16][128];
    __shared__ alignas(16) BF16 s_r[2][4][16][16];
    __shared__ alignas(16) float4 s_scores[2][4][32][2];
    __shared__ int32_t s_codes[2][16];
    __shared__ uint32_t s_vmask[2];

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    // Stage Q_absorbed[32, 512] and Q_rope[32, 64] across all 8 warps using s_c[hg_local][d_slice].
    {
        const int col8 = (lane & 15) * 8;
        const int r_par = lane >> 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 1) + r_par;
            const int head = head_base + r;
            const uint4 qv =
                (head < num_heads)
                    ? ld_global_ca_u4(q_absorbed +
                                      (static_cast<size_t>(q_idx) * num_heads + head) * kLora +
                                      d_slice * 128 + col8)
                    : zero4;
            *reinterpret_cast<uint4*>(&s_c[hg_local][d_slice][r][swz128(r, col8)]) = qv;
        }
        const int qr_row = lane >> 1;      // 0..15
        const int qr_col = (lane & 1) * 8; // 0 or 8
        const int head_r = head_base + qr_row;
        const uint4 qrv =
            (head_r < num_heads)
                ? ld_global_ca_u4(q_rope_buf +
                                  (static_cast<size_t>(q_idx) * num_heads + head_r) *
                                      static_cast<size_t>(q_rope_stride) +
                                  q_rope_offset + d_slice * 16 + qr_col)
                : zero4;
        *reinterpret_cast<uint4*>(&s_r[hg_local][d_slice][qr_row][swz16(qr_row, qr_col)]) = qrv;
    }
    __syncwarp();

    uint4 q_c[8];
    const int q_r_idx = lane & 15;
    const int q_c_off = (lane & 16) >> 1;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldmatrix_x4_b16(
            q_c[ks].x, q_c[ks].y, q_c[ks].z, q_c[ks].w,
            &s_c[hg_local][d_slice][q_r_idx][swz128(q_r_idx, ks * 16 + q_c_off)]);
    }
    uint4 q_r;
    ldmatrix_x4_b16(
        q_r.x, q_r.y, q_r.z, q_r.w,
        &s_r[hg_local][d_slice][q_r_idx][swz16(q_r_idx, q_c_off)]);

    const int32_t* sp_row = nullptr;
    if (use_sparse) {
        sp_row = broadcast_sparse_indices
                     ? (sparse_indices + static_cast<size_t>(kBatched ? seq : 0) * num_sparse_indices)
                     : (sparse_indices + static_cast<size_t>(q_idx) * num_sparse_indices);
    }

    auto resolve_tile_codes = [&](int tile_base, int dst_stage) {
        if (warp == 0) {
            int code = -1;
            if (lane < 16) {
                const int item = tile_base + lane;
                if (item < range_end) {
                    const int32_t kpos = use_sparse ? __ldg(&sp_row[item]) : item;
                    if (kpos >= 0 && kpos < hist_len && kpos <= qpos) {
                        code = dev_kv_physical_slot(page_table, page_dm, page_size, kpos);
                    }
                }
                s_codes[dst_stage][lane] = code;
            }
            const uint32_t vm = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (code >= 0)) & 0xFFFFu;
            if (lane == 0) {
                s_vmask[dst_stage] = vm;
            }
        }
    };

    // Resolve tile 0 and tile 1 codes while synchronizing Q staging before overwriting s_c.
    resolve_tile_codes(range_start, 0);
    if (range_start + 16 < range_end) {
        resolve_tile_codes(range_start + 16, 1);
    }
    __syncthreads();

    // 64-thread team per d_slice cooperatively loads s_c[dst_stage][d_slice] & s_r[dst_stage][d_slice].
    [[maybe_unused]] const int t_team = (hg_local << 5) | lane; // 0..63
    [[maybe_unused]] auto issue_bf16_kv_load = [&](int dst_stage) {
        const int col8 = (t_team & 15) * 8;
        const int r_base = t_team >> 4; // 0..3
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = (j << 2) + r_base;
            const int code = s_codes[dst_stage][r];
            BF16* smem_p = &s_c[dst_stage][d_slice][r][swz128(r, col8)];
            if (code >= 0) {
                cp_async_cg_16(
                    smem_p,
                    kv_bf16 + static_cast<size_t>(code) * kComp + d_slice * 128 + col8);
            } else {
                *reinterpret_cast<uint4*>(smem_p) = zero4;
            }
        }
        if (hg_local == 0) {
            const int rr = lane >> 1;      // 0..15
            const int rc = (lane & 1) * 8; // 0 or 8
            const int code_r = s_codes[dst_stage][rr];
            BF16* smem_r = &s_r[dst_stage][d_slice][rr][swz16(rr, rc)];
            if (code_r >= 0) {
                cp_async_cg_16(
                    smem_r,
                    kv_bf16 + static_cast<size_t>(code_r) * kComp + kLora + d_slice * 16 + rc);
            } else {
                *reinterpret_cast<uint4*>(smem_r) = zero4;
            }
        }
        cp_async_commit_group();
    };

    // 1 row/thread vectorized 256-bit FP8 gather: 8 rows x 4 segments (32B) per warp,
    // coalesced 128B L2 lines, bank-conflict-free SMEM stores, 1 code check + 1 scale load/thread.
    [[maybe_unused]] const int fp8_r = (hg_local << 3) | (lane & 7); // 0..15
    [[maybe_unused]] const int fp8_col32 = (lane >> 3) * 32;         // 0, 32, 64, 96
    [[maybe_unused]] const bool fp8_aligned32 = ((reinterpret_cast<uintptr_t>(latent_fp8) & 31u) == 0u);
    [[maybe_unused]] const int rope_rr = lane >> 1;      // 0..15
    [[maybe_unused]] const int rope_rc = (lane & 1) * 8; // 0 or 8

    [[maybe_unused]] auto prefetch_fp8_kv_to_regs = [&](int dst_stage,
                                                        uint4& raw0,
                                                        uint4& raw1,
                                                        float& sc,
                                                        uint4& r_raw,
                                                        int& code) {
        code = s_codes[dst_stage][fp8_r];
        if (code >= 0) {
            const uint8_t* fp8_ptr =
                latent_fp8 + static_cast<size_t>(code) * kLora + d_slice * 128 + fp8_col32;
            if (fp8_aligned32) {
                ld_global_na_en_v8(fp8_ptr, raw0, raw1);
            } else {
                raw0 = ld_global_na_en_u4(fp8_ptr);
                raw1 = ld_global_na_en_u4(fp8_ptr + 16);
            }
            sc = __ldg(&latent_scales[static_cast<size_t>(code) * kMlaKvFp8ScaleGroups + d_slice]);
        } else {
            raw0 = zero4;
            raw1 = zero4;
            sc = 0.0f;
        }
        if (hg_local == 0) {
            const int code_r = s_codes[dst_stage][rope_rr];
            r_raw = (code_r >= 0)
                        ? ld_global_na_en_u4(k_rope_bf16 + static_cast<size_t>(code_r) * kRope +
                                             d_slice * 16 + rope_rc)
                        : zero4;
        }
    };

    [[maybe_unused]] auto dequant_store_fp8_kv = [&](int dst_stage,
                                                     const uint4& raw0,
                                                     const uint4& raw1,
                                                     float sc,
                                                     const uint4& r_raw,
                                                     int code) {
        uint4 b0 = zero4, b1 = zero4, b2 = zero4, b3 = zero4;
        if (code >= 0) {
            dev_dequant_fp8x16_to_bf16x16(raw0, sc, b0, b1);
            dev_dequant_fp8x16_to_bf16x16(raw1, sc, b2, b3);
        }
        *reinterpret_cast<uint4*>(&s_c[dst_stage][d_slice][fp8_r][swz128(fp8_r, fp8_col32)]) = b0;
        *reinterpret_cast<uint4*>(&s_c[dst_stage][d_slice][fp8_r][swz128(fp8_r, fp8_col32 + 8)]) = b1;
        *reinterpret_cast<uint4*>(&s_c[dst_stage][d_slice][fp8_r][swz128(fp8_r, fp8_col32 + 16)]) = b2;
        *reinterpret_cast<uint4*>(&s_c[dst_stage][d_slice][fp8_r][swz128(fp8_r, fp8_col32 + 24)]) = b3;
        if (hg_local == 0) {
            *reinterpret_cast<uint4*>(&s_r[dst_stage][d_slice][rope_rr][swz16(rope_rr, rope_rc)]) = r_raw;
        }
    };

    // Prologue: load tile 0 into stage 0.
    if (s_vmask[0] != 0u) {
        if constexpr (!kIsFp8Kv) {
            issue_bf16_kv_load(0);
            cp_async_wait_group<0>();
        } else {
            uint4 raw0, raw1, r_raw = zero4;
            float sc;
            int code;
            prefetch_fp8_kv_to_regs(0, raw0, raw1, sc, r_raw, code);
            dequant_store_fp8_kv(0, raw0, raw1, sc, r_raw, code);
        }
    }
    __syncthreads();

    float4 o[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        o[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;
    const float scale_log2 = softmax_scale * kLog2E;
    const int pair = lane & 3;
    const int kr = (lane & 7) + ((lane & 16) >> 1);
    const int kc = lane & 8;
    const int vr = lane & 15;
    const int vc_off = (lane & 16) >> 1;

    int stage = 0;
    #pragma unroll 1
    for (int base = range_start; base < range_end; base += 16) {
        const int next = stage ^ 1;
        const uint32_t cur_vmask = s_vmask[stage];
        const bool has_next = (base + 16 < range_end);
        const uint32_t next_vmask = has_next ? s_vmask[next] : 0u;

        // 1. Prefetch next KV tile before QK HMMA (cp.async for BF16, register prefetch for FP8).
        [[maybe_unused]] uint4 fp8_raw0 = zero4;
        [[maybe_unused]] uint4 fp8_raw1 = zero4;
        [[maybe_unused]] uint4 rope_raw = zero4;
        [[maybe_unused]] float fp8_sc = 0.0f;
        [[maybe_unused]] int fp8_code = -1;
        if (next_vmask != 0u) {
            if constexpr (!kIsFp8Kv) {
                issue_bf16_kv_load(next);
            } else {
                prefetch_fp8_kv_to_regs(next, fp8_raw0, fp8_raw1, fp8_sc, rope_raw, fp8_code);
            }
        }

        // 2. Compute warp's partial S_w[16, 16] on stage.
        if (cur_vmask != 0u) {
            float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint4 kf;
                ldmatrix_x4_b16(
                    kf.x, kf.y, kf.z, kf.w, &s_c[stage][d_slice][kr][swz128(kr, ks * 16 + kc)]);
                mma_m16n8k16_bf16_f32(
                    s0.x, s0.y, s0.z, s0.w,
                    q_c[ks].x, q_c[ks].y, q_c[ks].z, q_c[ks].w, kf.x, kf.y);
                mma_m16n8k16_bf16_f32(
                    s1.x, s1.y, s1.z, s1.w,
                    q_c[ks].x, q_c[ks].y, q_c[ks].z, q_c[ks].w, kf.z, kf.w);
            }
            {
                uint4 kf;
                ldmatrix_x4_b16(
                    kf.x, kf.y, kf.z, kf.w, &s_r[stage][d_slice][kr][swz16(kr, kc)]);
                mma_m16n8k16_bf16_f32(
                    s0.x, s0.y, s0.z, s0.w, q_r.x, q_r.y, q_r.z, q_r.w, kf.x, kf.y);
                mma_m16n8k16_bf16_f32(
                    s1.x, s1.y, s1.z, s1.w, q_r.x, q_r.y, q_r.z, q_r.w, kf.z, kf.w);
            }
            s_scores[hg_local][d_slice][lane][0] = s0;
            s_scores[hg_local][d_slice][lane][1] = s1;
        }

        // 3. Complete prefetched next KV tile & synchronize both s_scores and next KV in ONE barrier!
        if (next_vmask != 0u) {
            if constexpr (!kIsFp8Kv) {
                cp_async_wait_group<0>();
            } else {
                dequant_store_fp8_kv(next, fp8_raw0, fp8_raw1, fp8_sc, rope_raw, fp8_code);
            }
        }
        __syncthreads();

        // 4. Score merge + exact online FP32 softmax + PV HMMA on stage.
        if (cur_vmask != 0u) {
            float4 s0 = s_scores[hg_local][0][lane][0];
            float4 s1 = s_scores[hg_local][0][lane][1];
            #pragma unroll
            for (int sw = 1; sw < 4; ++sw) {
                const float4 wa = s_scores[hg_local][sw][lane][0];
                const float4 wb = s_scores[hg_local][sw][lane][1];
                s0.x += wa.x; s0.y += wa.y; s0.z += wa.z; s0.w += wa.w;
                s1.x += wb.x; s1.y += wb.y; s1.z += wb.z; s1.w += wb.w;
            }

            s0.x *= scale_log2; s0.y *= scale_log2; s0.z *= scale_log2; s0.w *= scale_log2;
            s1.x *= scale_log2; s1.y *= scale_log2; s1.z *= scale_log2; s1.w *= scale_log2;

            if (cur_vmask != 0xFFFFu) {
                const int c0 = pair << 1;
                const int c1 = c0 + 1;
                const int c4 = c0 + 8;
                const int c5 = c4 + 1;
                if (!(cur_vmask & (1u << c0))) { s0.x = -INFINITY; s0.z = -INFINITY; }
                if (!(cur_vmask & (1u << c1))) { s0.y = -INFINITY; s0.w = -INFINITY; }
                if (!(cur_vmask & (1u << c4))) { s1.x = -INFINITY; s1.z = -INFINITY; }
                if (!(cur_vmask & (1u << c5))) { s1.y = -INFINITY; s1.w = -INFINITY; }
            }

            const float n0 = row4_max(fmaxf(fmaxf(s0.x, s0.y), fmaxf(s1.x, s1.y)));
            const float n1 = row4_max(fmaxf(fmaxf(s0.z, s0.w), fmaxf(s1.z, s1.w)));
            const float m_new0 = fmaxf(m0, n0);
            const float m_new1 = fmaxf(m1, n1);
            const float alpha0 =
                (m0 == -INFINITY) ? 0.0f : ((m_new0 == m0) ? 1.0f : dev_ex2_ftz(m0 - m_new0));
            const float alpha1 =
                (m1 == -INFINITY) ? 0.0f : ((m_new1 == m1) ? 1.0f : dev_ex2_ftz(m1 - m_new1));

            const float p0 = (s0.x == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.x - m_new0);
            const float p1 = (s0.y == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.y - m_new0);
            const float p2 = (s0.z == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.z - m_new1);
            const float p3 = (s0.w == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.w - m_new1);
            const float p4 = (s1.x == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.x - m_new0);
            const float p5 = (s1.y == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.y - m_new0);
            const float p6 = (s1.z == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.z - m_new1);
            const float p7 = (s1.w == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.w - m_new1);

            l0 = fmaf(l0, alpha0, (p0 + p1) + (p4 + p5));
            l1 = fmaf(l1, alpha1, (p2 + p3) + (p6 + p7));
            m0 = m_new0;
            m1 = m_new1;

            const uint4 pf = make_uint4(
                dev_pack_bf16x2(p0, p1),
                dev_pack_bf16x2(p2, p3),
                dev_pack_bf16x2(p4, p5),
                dev_pack_bf16x2(p6, p7));

            if (alpha0 != 1.0f) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    o[i].x *= alpha0;
                    o[i].y *= alpha0;
                }
            }
            if (alpha1 != 1.0f) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    o[i].z *= alpha1;
                    o[i].w *= alpha1;
                }
            }

            #pragma unroll
            for (int ds = 0; ds < 8; ++ds) {
                uint4 vf;
                ldmatrix_x4_trans_b16(
                    vf.x, vf.y, vf.z, vf.w, &s_c[stage][d_slice][vr][swz128(vr, ds * 16 + vc_off)]);
                float4& oa = o[2 * ds];
                mma_m16n8k16_bf16_f32(oa.x, oa.y, oa.z, oa.w, pf.x, pf.y, pf.z, pf.w, vf.x, vf.y);
                float4& ob = o[2 * ds + 1];
                mma_m16n8k16_bf16_f32(ob.x, ob.y, ob.z, ob.w, pf.x, pf.y, pf.z, pf.w, vf.z, vf.w);
            }
        }

        // 5. Resolve codes for base + 32 into stage (now unused) and barrier before next prefetch.
        if (base + 32 < range_end) {
            resolve_tile_codes(base + 32, stage);
        }
        if (has_next) {
            __syncthreads();
        }
        stage = next;
    }

    // Epilogue: direct write to FP32 or BF16 o_latent with fused learnable sink (zero Split-KV combine!).
    l0 = row4_sum(l0);
    l1 = row4_sum(l1);
    const int row0 = lane >> 2;
    #pragma unroll
    for (int h_half = 0; h_half < 2; ++h_half) {
        const int head = head_base + row0 + h_half * 8;
        if (head >= num_heads) continue;
        const float m_val = h_half ? m1 : m0;
        const float l_val = h_half ? l1 : l0;
        float scale_out = (l_val > 0.0f) ? dev_rcp_pos(l_val) : 0.0f;
        if (l_val > 0.0f && (sinks_f32 != nullptr || sinks_bf16 != nullptr)) {
            const float s_h = (sinks_f32 != nullptr)
                                  ? __ldg(&sinks_f32[head])
                                  : __bfloat162float(__ldg(&sinks_bf16[head]));
            const float lse = fmaf(m_val, kLn2, dev_log_pos(l_val));
            scale_out *= dev_sigmoid(lse - s_h);
        }
        OutT* dst = o_latent + (static_cast<size_t>(q_idx) * num_heads + head) * kLora + d_slice * 128;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float x = (h_half ? o[j].z : o[j].x) * scale_out;
            const float y = (h_half ? o[j].w : o[j].y) * scale_out;
            if constexpr (std::is_same_v<OutT, float>) {
                *reinterpret_cast<float2*>(dst + j * 8 + (pair << 1)) = make_float2(x, y);
            } else {
                *reinterpret_cast<Word*>(dst + j * 8 + (pair << 1)) = dev_pack_bf16x2(x, y);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 6c. 2Q Union Sparse FlashMLA Prefill (2 Warpgroups x 32 Heads, Async FP8 KV Prefetch)
// -----------------------------------------------------------------------------
// Pairs consecutive queries (q0, q1) in one 256-thread CTA (Warps 0..3 -> q0 all 32 heads,
// Warps 4..7 -> q1 all 32 heads). Merges their ascending sparse index lists in parallel via
// 256-thread Merge-Path co-rank search into a deduplicated union list, so shared KV tokens
// (~70-85% across adjacent queries) are gathered and dequantized ONCE across both queries and
// all 32 heads. For FP8 KV, raw global loads for the next tile are issued into registers before
// QK Tensor Core MMA and dequantized afterward to overlap memory latency with math.
struct alignas(16) Hy41FlashMla2qSmem {
    BF16 c[2][4][16][128];          // 32768 B: double-buffered KV latent [stage][kv_slice][16][128]
    BF16 r[2][4][16][16];           //  4096 B: double-buffered KV RoPE   [stage][kv_slice][16][16]
    BF16 q_hi[8][16][128];          // 32768 B: per-warp upper 128 dims of Q_absorbed (swizzled)
    uint32_t union_tok[4096];       // 16384 B: bits[0..27]=kpos, bit28=q0 valid, bit29=q1 valid
    float4 scores[2][2][2][32][2];  //  8192 B: [q_local][hg_local][d_slice][lane][s0/s1]
    int32_t codes[2][16];           //   128 B: resolved physical KV slot per tile token
    uint32_t vmask[2][2];           //    16 B: [stage][q_local] 16-bit valid mask
    int32_t warp_cnt[8];            //    32 B: block prefix-sum scratch
    int32_t warp_cnt2[8];           //    32 B: block prefix-sum scratch
};

__device__ __forceinline__ int block_excl_scan_256(
    int val, int warp, int lane, int32_t s_warp_cnt[8], int& total_out) {
    int incl = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, incl, off);
        if (lane >= off) incl += up;
    }
    if (lane == 31) {
        s_warp_cnt[warp] = incl;
    }
    __syncthreads();

    int w_incl = (lane < 8) ? s_warp_cnt[lane] : 0;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
        if (lane >= off) w_incl += up;
    }
    const int w_prev = (warp > 0) ? __shfl_sync(0xFFFFFFFFu, w_incl, warp - 1) : 0;
    total_out = __shfl_sync(0xFFFFFFFFu, w_incl, 7);
    __syncthreads();
    return w_prev + (incl - val);
}

template <bool kIsFp8Kv, typename OutT = float>
__global__ __launch_bounds__(256, 1) void hy41_flash_mla_prefill_tc32_2q_kernel(
    const BF16* __restrict__ q_absorbed,
    const BF16* __restrict__ q_rope_buf,
    int q_rope_stride,
    int q_rope_offset,
    int hist_len,
    const BF16* __restrict__ kv_bf16,
    const uint8_t* __restrict__ latent_fp8,
    const float* __restrict__ latent_scales,
    const BF16* __restrict__ k_rope_bf16,
    const int32_t* __restrict__ page_table,
    HostFastDivMod page_dm,
    int page_size,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ sparse_indices,
    int num_sparse_indices,
    int broadcast_sparse_indices,
    const float* __restrict__ sinks_f32,
    const BF16* __restrict__ sinks_bf16,
    OutT* __restrict__ o_latent,
    int num_queries,
    int num_heads,
    float softmax_scale) {
    static_assert(std::is_same_v<OutT, float> || std::is_same_v<OutT, BF16>);
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);      // 512
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim);   // 64
    constexpr int kComp = static_cast<int>(Hy41Config::kKvCompressedDim); // 576

    const int hg32 = static_cast<int>(blockIdx.x);
    const int q0_idx = static_cast<int>(blockIdx.y) * 2;
    const int q1_idx = q0_idx + 1;
    const int cta_head_base = hg32 * 32;
    if (q0_idx >= num_queries || cta_head_base >= num_heads) return;
    const bool has_q1 = (q1_idx < num_queries);

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int q_local = warp >> 2;                 // 0 -> q0, 1 -> q1
    const int hg_local = (warp >> 1) & 1;          // 0 -> heads 0..15, 1 -> heads 16..31
    const int d_slice = warp & 1;                  // 0 -> dims 0..255, 1 -> dims 256..511
    const int my_q_idx = q_local ? q1_idx : q0_idx;
    const bool my_q_active = (q_local == 0) || has_q1;
    const int head_base = cta_head_base + hg_local * 16;

    extern __shared__ uint8_t smem_raw[];
    auto& smem = *reinterpret_cast<Hy41FlashMla2qSmem*>(smem_raw);

    const int32_t qpos0 = (query_positions != nullptr)
                              ? __ldg(&query_positions[q0_idx])
                              : (hist_len - num_queries + q0_idx);
    const int32_t qpos1 = has_q1
                              ? ((query_positions != nullptr)
                                     ? __ldg(&query_positions[q1_idx])
                                     : (hist_len - num_queries + q1_idx))
                              : -1;

    const int32_t* sp0 = broadcast_sparse_indices
                             ? sparse_indices
                             : (sparse_indices + static_cast<size_t>(q0_idx) * num_sparse_indices);
    const int32_t* sp1 = has_q1
                             ? (broadcast_sparse_indices
                                    ? sparse_indices
                                    : (sparse_indices + static_cast<size_t>(q1_idx) * num_sparse_indices))
                             : nullptr;

    // -------------------------------------------------------------------------
    // Step 1: Parallel compaction and Merge-Path deduplication into smem.union_tok
    // -------------------------------------------------------------------------
    int u_len = 0;
    if (broadcast_sparse_indices || !has_q1) {
        constexpr int kPerThr = 8; // 256 * 8 = 2048 >= num_sparse_indices
        uint32_t packed_vals[kPerThr];
        int cnt = 0;
        const int base_i = tid * kPerThr;
        #pragma unroll
        for (int k = 0; k < kPerThr; ++k) {
            const int idx = base_i + k;
            uint32_t pv = 0u;
            if (idx < num_sparse_indices) {
                const int32_t kpos = __ldg(&sp0[idx]);
                if (kpos >= 0 && kpos < hist_len) {
                    const uint32_t m = ((kpos <= qpos0) ? 1u : 0u) |
                                       ((has_q1 && kpos <= qpos1) ? 2u : 0u);
                    if (m != 0u) {
                        pv = static_cast<uint32_t>(kpos) | (m << 28);
                        ++cnt;
                    }
                }
            }
            packed_vals[k] = pv;
        }
        const int off = block_excl_scan_256(cnt, warp, lane, smem.warp_cnt, u_len);
        int wp = off;
        #pragma unroll
        for (int k = 0; k < kPerThr; ++k) {
            if (packed_vals[k] != 0u) {
                smem.union_tok[wp++] = packed_vals[k];
            }
        }
        __syncthreads();
    } else {
        // Alias smem.c[0] (16 KiB, unused until KV loading) as temporary s_a[2048] and s_b[2048].
        int32_t* s_a = reinterpret_cast<int32_t*>(&smem.c[0][0][0][0]);
        int32_t* s_b = reinterpret_cast<int32_t*>(&smem.c[0][2][0][0]);

        constexpr int kPerThr = 8;
        int32_t a_vals[kPerThr];
        int32_t b_vals[kPerThr];
        int a_cnt = 0;
        int b_cnt = 0;
        const int base_i = tid * kPerThr;
        #pragma unroll
        for (int k = 0; k < kPerThr; ++k) {
            const int idx = base_i + k;
            int32_t va = -1;
            int32_t vb = -1;
            if (idx < num_sparse_indices) {
                const int32_t ka = __ldg(&sp0[idx]);
                if (ka >= 0 && ka < hist_len && ka <= qpos0) {
                    va = ka;
                    ++a_cnt;
                }
                const int32_t kb = __ldg(&sp1[idx]);
                if (kb >= 0 && kb < hist_len && kb <= qpos1) {
                    vb = kb;
                    ++b_cnt;
                }
            }
            a_vals[k] = va;
            b_vals[k] = vb;
        }

        // Joint 256-thread exclusive scan for both compacted lengths in 1 barrier.
        int a_incl = a_cnt;
        int b_incl = b_cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int au = __shfl_up_sync(0xFFFFFFFFu, a_incl, off);
            const int bu = __shfl_up_sync(0xFFFFFFFFu, b_incl, off);
            if (lane >= off) {
                a_incl += au;
                b_incl += bu;
            }
        }
        if (lane == 31) {
            smem.warp_cnt[warp] = a_incl;
            smem.warp_cnt2[warp] = b_incl;
        }
        __syncthreads();

        int aw = (lane < 8) ? smem.warp_cnt[lane] : 0;
        int bw = (lane < 8) ? smem.warp_cnt2[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int au = __shfl_up_sync(0xFFFFFFFFu, aw, off);
            const int bu = __shfl_up_sync(0xFFFFFFFFu, bw, off);
            if (lane >= off) {
                aw += au;
                bw += bu;
            }
        }
        const int a_off = ((warp > 0) ? __shfl_sync(0xFFFFFFFFu, aw, warp - 1) : 0) + (a_incl - a_cnt);
        const int b_off = ((warp > 0) ? __shfl_sync(0xFFFFFFFFu, bw, warp - 1) : 0) + (b_incl - b_cnt);
        const int n0 = __shfl_sync(0xFFFFFFFFu, aw, 7);
        const int n1 = __shfl_sync(0xFFFFFFFFu, bw, 7);

        int pa = a_off;
        int pb = b_off;
        #pragma unroll
        for (int k = 0; k < kPerThr; ++k) {
            if (a_vals[k] >= 0) s_a[pa++] = a_vals[k];
            if (b_vals[k] >= 0) s_b[pb++] = b_vals[k];
        }
        __syncthreads();

        const int total_ab = n0 + n1;
        if (total_ab > 0) {
            bool local_sorted = true;
            for (int idx = tid; idx + 1 < n0; idx += 256) {
                if (s_a[idx] >= s_a[idx + 1]) local_sorted = false;
            }
            for (int idx = tid; idx + 1 < n1; idx += 256) {
                if (s_b[idx] >= s_b[idx + 1]) local_sorted = false;
            }
            const int both_sorted = __syncthreads_and(local_sorted);

            if (both_sorted) {
                // Co-rank binary search puts B[y] before A[x] when A[x] == B[y]:
                // (i == 0 || j == n1 || A[i-1] < B[j]) and (j == 0 || i == n0 || B[j-1] <= A[i]).
                const int d_start = (tid * total_ab) >> 8;
                const int d_end = ((tid + 1) * total_ab) >> 8;
                int lo = (d_start > n1) ? (d_start - n1) : 0;
                int hi = (d_start < n0) ? d_start : n0;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    const int j = d_start - mid;
                    if (s_a[mid] < s_b[j - 1]) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                const int i0 = lo;
                const int j0 = d_start - lo;
                const int steps = d_end - d_start;

                int u_cnt = 0;
                {
                    int ci = i0, cj = j0;
                    for (int s = 0; s < steps; ++s) {
                        if (cj < n1 && (ci == n0 || s_b[cj] <= s_a[ci])) {
                            ++u_cnt;
                            ++cj;
                        } else {
                            if (!(cj > 0 && s_b[cj - 1] == s_a[ci])) {
                                ++u_cnt;
                            }
                            ++ci;
                        }
                    }
                }
                const int u_off = block_excl_scan_256(u_cnt, warp, lane, smem.warp_cnt, u_len);
                {
                    int ci = i0, cj = j0;
                    int wp = u_off;
                    for (int s = 0; s < steps; ++s) {
                        if (cj < n1 && (ci == n0 || s_b[cj] <= s_a[ci])) {
                            const int32_t tok = s_b[cj];
                            const uint32_t m = (ci < n0 && s_a[ci] == tok) ? 3u : 2u;
                            smem.union_tok[wp++] = static_cast<uint32_t>(tok) | (m << 28);
                            ++cj;
                        } else {
                            const int32_t tok = s_a[ci];
                            if (!(cj > 0 && s_b[cj - 1] == tok)) {
                                smem.union_tok[wp++] = static_cast<uint32_t>(tok) | (1u << 28);
                            }
                            ++ci;
                        }
                    }
                }
            } else {
                // Fallback for non-strictly-ascending inputs: concatenate both lists verbatim.
                u_len = total_ab;
                for (int idx = tid; idx < n0; idx += 256) {
                    smem.union_tok[idx] = static_cast<uint32_t>(s_a[idx]) | (1u << 28);
                }
                for (int idx = tid; idx < n1; idx += 256) {
                    smem.union_tok[n0 + idx] = static_cast<uint32_t>(s_b[idx]) | (2u << 28);
                }
            }
            __syncthreads();
        }
    }

    if (u_len == 0) {
        if (my_q_active) {
            for (int h_off = d_slice; h_off < 16; h_off += 2) {
                const int head = head_base + h_off;
                if (head < num_heads) {
                    OutT* out_ptr = o_latent + (static_cast<size_t>(my_q_idx) * num_heads + head) * kLora;
                    if constexpr (std::is_same_v<OutT, float>) {
                        for (int d = lane * 4; d < kLora; d += 128) {
                            *reinterpret_cast<float4*>(out_ptr + d) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    } else {
                        for (int d = lane * 8; d < kLora; d += 256) {
                            *reinterpret_cast<uint4*>(out_ptr + d) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            }
        }
        return;
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int q_r_idx = lane & 15;
    const int q_c_off = (lane & 16) >> 1;

    // -------------------------------------------------------------------------
    // Step 2: Stage Q into registers (lower 128 dims + 32 RoPE dims) and SMEM (upper 128 dims)
    // -------------------------------------------------------------------------
    uint4 q_c_lo[8];
    uint4 q_r[2];
    if (my_q_active) {
        BF16 (*q_tmp_c)[128] = smem.c[q_local][hg_local * 2 + d_slice];
        BF16 (*q_tmp_r)[16] = smem.r[q_local][hg_local * 2 + d_slice];
        const int col8 = (lane & 15) * 8;
        const int r_par = lane >> 4;

        // Lower 128 latent dims -> q_c_lo[0..7] in registers.
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 1) + r_par;
            const int head = head_base + r;
            const uint4 qv =
                (head < num_heads)
                    ? ld_global_ca_u4(q_absorbed +
                                      (static_cast<size_t>(my_q_idx) * num_heads + head) * kLora +
                                      d_slice * 256 + col8)
                    : zero4;
            *reinterpret_cast<uint4*>(&q_tmp_c[r][swz128(r, col8)]) = qv;
        }
        // Upper 128 latent dims -> persistent swizzled smem.q_hi[warp].
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 1) + r_par;
            const int head = head_base + r;
            const uint4 qv =
                (head < num_heads)
                    ? ld_global_ca_u4(q_absorbed +
                                      (static_cast<size_t>(my_q_idx) * num_heads + head) * kLora +
                                      d_slice * 256 + 128 + col8)
                    : zero4;
            *reinterpret_cast<uint4*>(&smem.q_hi[warp][r][swz128(r, col8)]) = qv;
        }
        // First 16 RoPE dims -> q_r[0].
        const int qr_row = lane >> 1;      // 0..15
        const int qr_col = (lane & 1) * 8; // 0 or 8
        const int head_r = head_base + qr_row;
        const uint4 qrv0 =
            (head_r < num_heads)
                ? ld_global_ca_u4(q_rope_buf +
                                  (static_cast<size_t>(my_q_idx) * num_heads + head_r) *
                                      static_cast<size_t>(q_rope_stride) +
                                  q_rope_offset + d_slice * 32 + qr_col)
                : zero4;
        *reinterpret_cast<uint4*>(&q_tmp_r[qr_row][swz16(qr_row, qr_col)]) = qrv0;
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            ldmatrix_x4_b16(
                q_c_lo[ks].x, q_c_lo[ks].y, q_c_lo[ks].z, q_c_lo[ks].w,
                &q_tmp_c[q_r_idx][swz128(q_r_idx, ks * 16 + q_c_off)]);
        }
        ldmatrix_x4_b16(
            q_r[0].x, q_r[0].y, q_r[0].z, q_r[0].w,
            &q_tmp_r[q_r_idx][swz16(q_r_idx, q_c_off)]);
        __syncwarp();

        // Second 16 RoPE dims -> q_r[1].
        const uint4 qrv1 =
            (head_r < num_heads)
                ? ld_global_ca_u4(q_rope_buf +
                                  (static_cast<size_t>(my_q_idx) * num_heads + head_r) *
                                      static_cast<size_t>(q_rope_stride) +
                                  q_rope_offset + d_slice * 32 + 16 + qr_col)
                : zero4;
        *reinterpret_cast<uint4*>(&q_tmp_r[qr_row][swz16(qr_row, qr_col)]) = qrv1;
        __syncwarp();
        ldmatrix_x4_b16(
            q_r[1].x, q_r[1].y, q_r[1].z, q_r[1].w,
            &q_tmp_r[q_r_idx][swz16(q_r_idx, q_c_off)]);
    }

    auto resolve_tile_codes = [&](int tile_base, int dst_stage) {
        if (warp == 0) {
            int code = -1;
            uint32_t m_bits = 0u;
            if (lane < 16) {
                const int item = tile_base + lane;
                if (item < u_len) {
                    const uint32_t packed = smem.union_tok[item];
                    const int32_t kpos = static_cast<int32_t>(packed & 0x0FFFFFFFu);
                    m_bits = packed >> 28;
                    code = dev_kv_physical_slot(page_table, page_dm, page_size, kpos);
                }
                smem.codes[dst_stage][lane] = code;
            }
            const uint32_t vm0 = __ballot_sync(0xFFFFFFFFu, (lane < 16) && ((m_bits & 1u) != 0u)) & 0xFFFFu;
            const uint32_t vm1 = __ballot_sync(0xFFFFFFFFu, (lane < 16) && ((m_bits & 2u) != 0u)) & 0xFFFFu;
            if (lane == 0) {
                smem.vmask[dst_stage][0] = vm0;
                smem.vmask[dst_stage][1] = vm1;
            }
        }
    };

    // Resolve tile 0 and tile 1 codes while synchronizing Q staging before overwriting smem.c/r.
    resolve_tile_codes(0, 0);
    if (16 < u_len) {
        resolve_tile_codes(16, 1);
    }
    __syncthreads();

    // Cooperative 8-warp KV loading: 4 kv_slices x 64 threads/slice.
    const int kv_slice = warp & 3;
    const int kv_team = warp >> 2;
    [[maybe_unused]] const int t_team = (kv_team << 5) | lane; // 0..63

    [[maybe_unused]] auto issue_bf16_kv_load = [&](int dst_stage) {
        const int col8 = (t_team & 15) * 8;
        const int r_base = t_team >> 4; // 0..3
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = (j << 2) + r_base;
            const int code = smem.codes[dst_stage][r];
            BF16* smem_p = &smem.c[dst_stage][kv_slice][r][swz128(r, col8)];
            if (code >= 0) {
                cp_async_cg_16(
                    smem_p,
                    kv_bf16 + static_cast<size_t>(code) * kComp + kv_slice * 128 + col8);
            } else {
                *reinterpret_cast<uint4*>(smem_p) = zero4;
            }
        }
        if (kv_team == 0) {
            const int rr = lane >> 1;
            const int rc = (lane & 1) * 8;
            const int code_r = smem.codes[dst_stage][rr];
            BF16* smem_r = &smem.r[dst_stage][kv_slice][rr][swz16(rr, rc)];
            if (code_r >= 0) {
                cp_async_cg_16(
                    smem_r,
                    kv_bf16 + static_cast<size_t>(code_r) * kComp + kLora + kv_slice * 16 + rc);
            } else {
                *reinterpret_cast<uint4*>(smem_r) = zero4;
            }
        }
        cp_async_commit_group();
    };

    // 1 row/thread vectorized 256-bit FP8 gather: 8 rows x 4 segments (32B) per warp,
    // coalesced 128B L2 lines, bank-conflict-free SMEM stores, 1 code check + 1 scale load/thread.
    [[maybe_unused]] const int fp8_r = (kv_team << 3) | (lane & 7); // 0..15
    [[maybe_unused]] const int fp8_col32 = (lane >> 3) * 32;        // 0, 32, 64, 96
    [[maybe_unused]] const bool fp8_aligned32 = ((reinterpret_cast<uintptr_t>(latent_fp8) & 31u) == 0u);
    [[maybe_unused]] const int rope_rr = lane >> 1;
    [[maybe_unused]] const int rope_rc = (lane & 1) * 8;

    [[maybe_unused]] auto prefetch_fp8_kv_to_regs = [&](int dst_stage,
                                                        uint4& raw0,
                                                        uint4& raw1,
                                                        float& sc,
                                                        uint4& r_raw,
                                                        int& code) {
        code = smem.codes[dst_stage][fp8_r];
        if (code >= 0) {
            const uint8_t* fp8_ptr =
                latent_fp8 + static_cast<size_t>(code) * kLora + kv_slice * 128 + fp8_col32;
            if (fp8_aligned32) {
                ld_global_na_en_v8(fp8_ptr, raw0, raw1);
            } else {
                raw0 = ld_global_na_en_u4(fp8_ptr);
                raw1 = ld_global_na_en_u4(fp8_ptr + 16);
            }
            sc = __ldg(&latent_scales[static_cast<size_t>(code) * kMlaKvFp8ScaleGroups + kv_slice]);
        } else {
            raw0 = zero4;
            raw1 = zero4;
            sc = 0.0f;
        }
        if (kv_team == 0) {
            const int code_r = smem.codes[dst_stage][rope_rr];
            r_raw = (code_r >= 0)
                        ? ld_global_na_en_u4(k_rope_bf16 + static_cast<size_t>(code_r) * kRope +
                                             kv_slice * 16 + rope_rc)
                        : zero4;
        }
    };

    [[maybe_unused]] auto dequant_store_fp8_kv = [&](int dst_stage,
                                                     const uint4& raw0,
                                                     const uint4& raw1,
                                                     float sc,
                                                     const uint4& r_raw,
                                                     int code) {
        uint4 b0 = zero4, b1 = zero4, b2 = zero4, b3 = zero4;
        if (code >= 0) {
            dev_dequant_fp8x16_to_bf16x16(raw0, sc, b0, b1);
            dev_dequant_fp8x16_to_bf16x16(raw1, sc, b2, b3);
        }
        *reinterpret_cast<uint4*>(&smem.c[dst_stage][kv_slice][fp8_r][swz128(fp8_r, fp8_col32)]) = b0;
        *reinterpret_cast<uint4*>(&smem.c[dst_stage][kv_slice][fp8_r][swz128(fp8_r, fp8_col32 + 8)]) = b1;
        *reinterpret_cast<uint4*>(&smem.c[dst_stage][kv_slice][fp8_r][swz128(fp8_r, fp8_col32 + 16)]) = b2;
        *reinterpret_cast<uint4*>(&smem.c[dst_stage][kv_slice][fp8_r][swz128(fp8_r, fp8_col32 + 24)]) = b3;

        if (kv_team == 0) {
            *reinterpret_cast<uint4*>(&smem.r[dst_stage][kv_slice][rope_rr][swz16(rope_rr, rope_rc)]) = r_raw;
        }
    };

    // Prologue: load tile 0 into stage 0.
    if constexpr (!kIsFp8Kv) {
        issue_bf16_kv_load(0);
        cp_async_wait_group<0>();
    } else {
        uint4 raw0, raw1, r_raw = zero4;
        float sc;
        int code;
        prefetch_fp8_kv_to_regs(0, raw0, raw1, sc, r_raw, code);
        dequant_store_fp8_kv(0, raw0, raw1, sc, r_raw, code);
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Step 3: Double-buffered union KV loop (exact FP32 online softmax + HMMA)
    // -------------------------------------------------------------------------
    float4 o[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        o[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;
    const float scale_log2 = softmax_scale * kLog2E;
    const int pair = lane & 3;
    const int kr = (lane & 7) + ((lane & 16) >> 1);
    const int kc = lane & 8;
    const int vr = lane & 15;
    const int vc_off = (lane & 16) >> 1;
    const int kv_lo = d_slice * 2;
    const int kv_hi = kv_lo + 1;

    int stage = 0;
    #pragma unroll 1
    for (int base = 0; base < u_len; base += 16) {
        const int next = stage ^ 1;
        const bool has_next = (base + 16 < u_len);
        const uint32_t cur_vmask = my_q_active ? smem.vmask[stage][q_local] : 0u;

        // 1. Issue prefetch of next KV tile before QK MMA.
        [[maybe_unused]] uint4 fp8_raw0 = zero4;
        [[maybe_unused]] uint4 fp8_raw1 = zero4;
        [[maybe_unused]] uint4 rope_raw = zero4;
        [[maybe_unused]] float fp8_sc = 0.0f;
        [[maybe_unused]] int fp8_code = -1;
        if (has_next) {
            if constexpr (!kIsFp8Kv) {
                issue_bf16_kv_load(next);
            } else {
                prefetch_fp8_kv_to_regs(next, fp8_raw0, fp8_raw1, fp8_sc, rope_raw, fp8_code);
            }
        }

        // 2. Compute warp's partial QK scores S[16, 16] over its 256 latent + 32 RoPE dims.
        if (cur_vmask != 0u) {
            float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint4 kf;
                ldmatrix_x4_b16(
                    kf.x, kf.y, kf.z, kf.w, &smem.c[stage][kv_lo][kr][swz128(kr, ks * 16 + kc)]);
                mma_m16n8k16_bf16_f32(
                    s0.x, s0.y, s0.z, s0.w,
                    q_c_lo[ks].x, q_c_lo[ks].y, q_c_lo[ks].z, q_c_lo[ks].w, kf.x, kf.y);
                mma_m16n8k16_bf16_f32(
                    s1.x, s1.y, s1.z, s1.w,
                    q_c_lo[ks].x, q_c_lo[ks].y, q_c_lo[ks].z, q_c_lo[ks].w, kf.z, kf.w);
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint4 qf, kf;
                ldmatrix_x4_b16(
                    qf.x, qf.y, qf.z, qf.w, &smem.q_hi[warp][q_r_idx][swz128(q_r_idx, ks * 16 + q_c_off)]);
                ldmatrix_x4_b16(
                    kf.x, kf.y, kf.z, kf.w, &smem.c[stage][kv_hi][kr][swz128(kr, ks * 16 + kc)]);
                mma_m16n8k16_bf16_f32(
                    s0.x, s0.y, s0.z, s0.w, qf.x, qf.y, qf.z, qf.w, kf.x, kf.y);
                mma_m16n8k16_bf16_f32(
                    s1.x, s1.y, s1.z, s1.w, qf.x, qf.y, qf.z, qf.w, kf.z, kf.w);
            }
            {
                uint4 kf;
                ldmatrix_x4_b16(kf.x, kf.y, kf.z, kf.w, &smem.r[stage][kv_lo][kr][swz16(kr, kc)]);
                mma_m16n8k16_bf16_f32(
                    s0.x, s0.y, s0.z, s0.w, q_r[0].x, q_r[0].y, q_r[0].z, q_r[0].w, kf.x, kf.y);
                mma_m16n8k16_bf16_f32(
                    s1.x, s1.y, s1.z, s1.w, q_r[0].x, q_r[0].y, q_r[0].z, q_r[0].w, kf.z, kf.w);
            }
            {
                uint4 kf;
                ldmatrix_x4_b16(kf.x, kf.y, kf.z, kf.w, &smem.r[stage][kv_hi][kr][swz16(kr, kc)]);
                mma_m16n8k16_bf16_f32(
                    s0.x, s0.y, s0.z, s0.w, q_r[1].x, q_r[1].y, q_r[1].z, q_r[1].w, kf.x, kf.y);
                mma_m16n8k16_bf16_f32(
                    s1.x, s1.y, s1.z, s1.w, q_r[1].x, q_r[1].y, q_r[1].z, q_r[1].w, kf.z, kf.w);
            }
            smem.scores[q_local][hg_local][d_slice][lane][0] = s0;
            smem.scores[q_local][hg_local][d_slice][lane][1] = s1;
        }

        // 3. Complete prefetched KV tile into next stage and synchronize both scores & next KV.
        if (has_next) {
            if constexpr (!kIsFp8Kv) {
                cp_async_wait_group<0>();
            } else {
                dequant_store_fp8_kv(next, fp8_raw0, fp8_raw1, fp8_sc, rope_raw, fp8_code);
            }
        }
        __syncthreads();

        // 4. Merge the 2 d_slices, apply per-query union mask, exact FP32 online softmax, and PV MMA.
        if (cur_vmask != 0u) {
            float4 s0 = smem.scores[q_local][hg_local][0][lane][0];
            float4 s1 = smem.scores[q_local][hg_local][0][lane][1];
            const float4 w0 = smem.scores[q_local][hg_local][1][lane][0];
            const float4 w1 = smem.scores[q_local][hg_local][1][lane][1];
            s0.x += w0.x; s0.y += w0.y; s0.z += w0.z; s0.w += w0.w;
            s1.x += w1.x; s1.y += w1.y; s1.z += w1.z; s1.w += w1.w;

            s0.x *= scale_log2; s0.y *= scale_log2; s0.z *= scale_log2; s0.w *= scale_log2;
            s1.x *= scale_log2; s1.y *= scale_log2; s1.z *= scale_log2; s1.w *= scale_log2;

            if (cur_vmask != 0xFFFFu) {
                const int c0 = pair << 1;
                const int c1 = c0 + 1;
                const int c4 = c0 + 8;
                const int c5 = c4 + 1;
                if (!(cur_vmask & (1u << c0))) { s0.x = -INFINITY; s0.z = -INFINITY; }
                if (!(cur_vmask & (1u << c1))) { s0.y = -INFINITY; s0.w = -INFINITY; }
                if (!(cur_vmask & (1u << c4))) { s1.x = -INFINITY; s1.z = -INFINITY; }
                if (!(cur_vmask & (1u << c5))) { s1.y = -INFINITY; s1.w = -INFINITY; }
            }

            const float n0 = row4_max(fmaxf(fmaxf(s0.x, s0.y), fmaxf(s1.x, s1.y)));
            const float n1 = row4_max(fmaxf(fmaxf(s0.z, s0.w), fmaxf(s1.z, s1.w)));
            const float m_new0 = fmaxf(m0, n0);
            const float m_new1 = fmaxf(m1, n1);
            const float alpha0 =
                (m0 == -INFINITY) ? 0.0f : ((m_new0 == m0) ? 1.0f : dev_ex2_ftz(m0 - m_new0));
            const float alpha1 =
                (m1 == -INFINITY) ? 0.0f : ((m_new1 == m1) ? 1.0f : dev_ex2_ftz(m1 - m_new1));

            const float p0 = (s0.x == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.x - m_new0);
            const float p1 = (s0.y == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.y - m_new0);
            const float p2 = (s0.z == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.z - m_new1);
            const float p3 = (s0.w == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.w - m_new1);
            const float p4 = (s1.x == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.x - m_new0);
            const float p5 = (s1.y == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.y - m_new0);
            const float p6 = (s1.z == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.z - m_new1);
            const float p7 = (s1.w == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.w - m_new1);

            l0 = fmaf(l0, alpha0, (p0 + p1) + (p4 + p5));
            l1 = fmaf(l1, alpha1, (p2 + p3) + (p6 + p7));
            m0 = m_new0;
            m1 = m_new1;

            const uint4 pf = make_uint4(
                dev_pack_bf16x2(p0, p1),
                dev_pack_bf16x2(p2, p3),
                dev_pack_bf16x2(p4, p5),
                dev_pack_bf16x2(p6, p7));

            if (alpha0 != 1.0f) {
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    o[i].x *= alpha0;
                    o[i].y *= alpha0;
                }
            }
            if (alpha1 != 1.0f) {
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    o[i].z *= alpha1;
                    o[i].w *= alpha1;
                }
            }

            #pragma unroll
            for (int ds = 0; ds < 8; ++ds) {
                uint4 vf;
                ldmatrix_x4_trans_b16(
                    vf.x, vf.y, vf.z, vf.w, &smem.c[stage][kv_lo][vr][swz128(vr, ds * 16 + vc_off)]);
                float4& oa = o[2 * ds];
                mma_m16n8k16_bf16_f32(oa.x, oa.y, oa.z, oa.w, pf.x, pf.y, pf.z, pf.w, vf.x, vf.y);
                float4& ob = o[2 * ds + 1];
                mma_m16n8k16_bf16_f32(ob.x, ob.y, ob.z, ob.w, pf.x, pf.y, pf.z, pf.w, vf.z, vf.w);
            }
            #pragma unroll
            for (int ds = 0; ds < 8; ++ds) {
                uint4 vf;
                ldmatrix_x4_trans_b16(
                    vf.x, vf.y, vf.z, vf.w, &smem.c[stage][kv_hi][vr][swz128(vr, ds * 16 + vc_off)]);
                float4& oa = o[16 + 2 * ds];
                mma_m16n8k16_bf16_f32(oa.x, oa.y, oa.z, oa.w, pf.x, pf.y, pf.z, pf.w, vf.x, vf.y);
                float4& ob = o[16 + 2 * ds + 1];
                mma_m16n8k16_bf16_f32(ob.x, ob.y, ob.z, ob.w, pf.x, pf.y, pf.z, pf.w, vf.z, vf.w);
            }
        }

        // 5. Resolve codes for base + 32 into stage (now unused) and barrier before next prefetch.
        if (base + 32 < u_len) {
            resolve_tile_codes(base + 32, stage);
        }
        if (has_next) {
            __syncthreads();
        }
        stage = next;
    }

    // -------------------------------------------------------------------------
    // Step 4: Epilogue with fused learnable sink directly to FP32 or BF16 o_latent
    // -------------------------------------------------------------------------
    if (!my_q_active) return;

    l0 = row4_sum(l0);
    l1 = row4_sum(l1);
    const int row0 = lane >> 2;
    #pragma unroll
    for (int h_half = 0; h_half < 2; ++h_half) {
        const int head = head_base + row0 + h_half * 8;
        if (head >= num_heads) continue;
        const float m_val = h_half ? m1 : m0;
        const float l_val = h_half ? l1 : l0;
        float scale_out = (l_val > 0.0f) ? dev_rcp_pos(l_val) : 0.0f;
        if (l_val > 0.0f && (sinks_f32 != nullptr || sinks_bf16 != nullptr)) {
            const float s_h = (sinks_f32 != nullptr)
                                  ? __ldg(&sinks_f32[head])
                                  : __bfloat162float(__ldg(&sinks_bf16[head]));
            const float lse = fmaf(m_val, kLn2, dev_log_pos(l_val));
            scale_out *= dev_sigmoid(lse - s_h);
        }
        OutT* dst = o_latent + (static_cast<size_t>(my_q_idx) * num_heads + head) * kLora + d_slice * 256;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float x = (h_half ? o[j].z : o[j].x) * scale_out;
            const float y = (h_half ? o[j].w : o[j].y) * scale_out;
            if constexpr (std::is_same_v<OutT, float>) {
                *reinterpret_cast<float2*>(dst + j * 8 + (pair << 1)) = make_float2(x, y);
            } else {
                *reinterpret_cast<Word*>(dst + j * 8 + (pair << 1)) = dev_pack_bf16x2(x, y);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 7. Vectorized Gather KV + SM120 Tensor Core FlashAttention Expanded Prefill
// -----------------------------------------------------------------------------
template <bool kIsFp8Kv>
__global__ void hy41_mla_gather_kv_kernel(
    const BF16* __restrict__ kv_bf16,
    const uint8_t* __restrict__ latent_fp8,
    const float* __restrict__ latent_scales,
    const BF16* __restrict__ k_rope_bf16,
    const int32_t* __restrict__ page_table,
    HostFastDivMod page_dm,
    int page_size,
    BF16* __restrict__ c_kv_out,
    BF16* __restrict__ k_rope_out,
    int kv_start,
    int kv_count) {
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);      // 512
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim);   // 64
    constexpr int kComp = static_cast<int>(Hy41Config::kKvCompressedDim); // 576

    const int t = static_cast<int>(blockIdx.x);
    if (t >= kv_count) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = dev_kv_physical_slot(page_table, page_dm, page_size, kv_start + t);
    BF16* c_dst = c_kv_out + static_cast<size_t>(t) * kLora;
    BF16* r_dst = k_rope_out + static_cast<size_t>(t) * kRope;

    if constexpr (!kIsFp8Kv) {
        const BF16* src = kv_bf16 + static_cast<size_t>(slot) * kComp;
        if (tid < 64) {
            reinterpret_cast<uint4*>(c_dst)[tid] = ld_global_na_en_u4(src + (tid << 3));
        }
        if (tid < 8) {
            reinterpret_cast<uint4*>(r_dst)[tid] = ld_global_na_en_u4(src + kLora + (tid << 3));
        }
    } else {
        // 32 threads x 16 FP8 bytes = 512 latent dims.
        if (tid < 32) {
            const uint8_t* fp8_row = latent_fp8 + static_cast<size_t>(slot) * kLora;
            const float* sc_row = latent_scales + static_cast<size_t>(slot) * kMlaKvFp8ScaleGroups;
            const uint4 raw = ld_global_na_en_u4(fp8_row + (tid << 4));
            const float sc = __ldg(&sc_row[tid >> 3]);
            uint4 b0, b1;
            dev_dequant_fp8x16_to_bf16x16(raw, sc, b0, b1);
            reinterpret_cast<uint4*>(c_dst)[tid * 2 + 0] = b0;
            reinterpret_cast<uint4*>(c_dst)[tid * 2 + 1] = b1;
        }
        if (tid < 8) {
            reinterpret_cast<uint4*>(r_dst)[tid] =
                ld_global_na_en_u4(k_rope_bf16 + static_cast<size_t>(slot) * kRope + (tid << 3));
        }
    }
}

// SM120 BF16 Tensor Core FlashAttention Expanded Prefill (strict FP32 accum, D=256).
// Geometry: Br=64 queries/CTA (4 warps x 16 Q rows/warp), Bc=32 KV tokens/tile.
// SMEM = 48 KiB (s_q[64][256] = 32 KiB + s_kv[32][256] = 16 KiB) -> 2 CTAs/SM, 64x K/V reuse!
__global__ __launch_bounds__(128, 2) void hy41_mla_expanded_prefill_tc_kernel(
    const BF16* __restrict__ q,
    const BF16* __restrict__ kv_expanded,
    const BF16* __restrict__ k_rope,
    const BF16* __restrict__ gate,
    const float* __restrict__ sinks_f32,
    const BF16* __restrict__ sinks_bf16,
    const int32_t* __restrict__ query_positions,
    int swa_window_size,
    BF16* __restrict__ out,
    int num_queries,
    int kv_len,
    int num_heads,
    float softmax_scale) {
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim); // 64
    constexpr int kQk = static_cast<int>(Hy41Config::kQkHeadDim);       // 256
    constexpr int kV = static_cast<int>(Hy41Config::kVHeadDim);         // 256

    const int q_tile_base = static_cast<int>(blockIdx.x) * 64;
    const int h = static_cast<int>(blockIdx.y);
    if (q_tile_base >= num_queries || h >= num_heads) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = lane >> 2;
    const int pair = lane & 3;

    // Exact 48 KiB SMEM (0xc000 bytes -> 2 CTAs/SM with zero dynamic SMEM attribute needed).
    __shared__ alignas(16) BF16 s_q[64][256];
    __shared__ alignas(16) BF16 s_kv[32][256];

    // Compute per-CTA [cta_k_start, cta_k_end) in registers via 2-element warp reduction (0 SMEM!).
    int ks_min = kv_len;
    int ke_max = 0;
    const int q_lim = min(64, num_queries - q_tile_base);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int i = pass * 32 + lane;
        if (i < q_lim) {
            const int qi = q_tile_base + i;
            const int32_t qp = (query_positions != nullptr)
                                   ? __ldg(&query_positions[qi])
                                   : (kv_len - num_queries + qi);
            const int ke = max(0, min(kv_len, static_cast<int>(qp) + 1));
            const int ks = (swa_window_size > 0) ? max(0, static_cast<int>(qp) - swa_window_size + 1) : 0;
            ks_min = min(ks_min, ks);
            ke_max = max(ke_max, ke);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ks_min = min(ks_min, __shfl_xor_sync(0xFFFFFFFFu, ks_min, off));
        ke_max = max(ke_max, __shfl_xor_sync(0xFFFFFFFFu, ke_max, off));
    }
    const int cta_k_start = (ks_min < ke_max) ? ks_min : ke_max;
    const int cta_k_end = ke_max;

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    {
        const int col8 = (tid & 31) * 8;
        const int r_off = tid >> 5; // 0..3
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int r = (j << 2) + r_off;
            const int qi = q_tile_base + r;
            const uint4 qv =
                (qi < num_queries)
                    ? ld_global_ca_u4(q + (static_cast<size_t>(qi) * num_heads + h) * kQk + col8)
                    : zero4;
            *reinterpret_cast<uint4*>(&s_q[r][swz256(r, col8)]) = qv;
        }
    }
    __syncthreads();

    // Per-lane row bounds for this lane's 2 query rows (r_lo, r_hi).
    const int qi_lo = q_tile_base + warp * 16 + row0;
    const int qi_hi = qi_lo + 8;
    const int32_t qp_lo =
        (qi_lo < num_queries)
            ? ((query_positions != nullptr) ? __ldg(&query_positions[qi_lo]) : (kv_len - num_queries + qi_lo))
            : -1;
    const int32_t qp_hi =
        (qi_hi < num_queries)
            ? ((query_positions != nullptr) ? __ldg(&query_positions[qi_hi]) : (kv_len - num_queries + qi_hi))
            : -1;
    const int ks_lo = (swa_window_size > 0) ? max(0, static_cast<int>(qp_lo) - swa_window_size + 1) : 0;
    const int ke_lo = (qi_lo < num_queries) ? max(0, min(kv_len, static_cast<int>(qp_lo) + 1)) : 0;
    const int ks_hi = (swa_window_size > 0) ? max(0, static_cast<int>(qp_hi) - swa_window_size + 1) : 0;
    const int ke_hi = (qi_hi < num_queries) ? max(0, min(kv_len, static_cast<int>(qp_hi) + 1)) : 0;

    float4 o[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        o[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;
    const float scale_log2 = softmax_scale * kLog2E;

    const int q_row_base = warp * 16;
    const int qr = q_row_base + (lane & 15);
    const int qc_off = (lane & 16) >> 1;
    const int kr = (lane & 7) + ((lane & 16) >> 1);
    const int kc_off = lane & 8;
    const int vr = lane & 15;
    const int vc_off = (lane & 16) >> 1;

    const int ld_col8 = tid & 31; // 0..31 -> 8 BF16 each = 256 cols
    const int ld_r_off = tid >> 5; // 0..3

    for (int k_base = cta_k_start; k_base < cta_k_end; k_base += 32) {
        const int tile_len = min(32, cta_k_end - k_base);

        // 1. Cooperatively load K[32, 256] (192 k_nope + 64 k_rope) into swizzled s_kv via cp.async.
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 2) + ld_r_off;
            BF16* smem_p = &s_kv[r][swz256(r, ld_col8 << 3)];
            if (r < tile_len) {
                const int kpos = k_base + r;
                const BF16* src_p =
                    (ld_col8 < 24)
                        ? (kv_expanded +
                           (static_cast<size_t>(kpos) * num_heads + h) * kMlaKvBProjHeadStride +
                           (ld_col8 << 3))
                        : (k_rope + static_cast<size_t>(kpos) * kRope + ((ld_col8 - 24) << 3));
                cp_async_cg_16(smem_p, src_p);
            } else {
                *reinterpret_cast<uint4*>(smem_p) = zero4;
            }
        }
        cp_async_commit_group();
        cp_async_wait_group<0>();
        __syncthreads();

        // 2. S[16, 32] = Q[16, 256] @ K[32, 256]^T via 16 x 4 mma_m16n8k16_bf16_f32.
        float4 s[4] = {
            make_float4(0.0f, 0.0f, 0.0f, 0.0f),
            make_float4(0.0f, 0.0f, 0.0f, 0.0f),
            make_float4(0.0f, 0.0f, 0.0f, 0.0f),
            make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        };
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int d = ks * 16;
            uint4 af;
            ldmatrix_x4_b16(af.x, af.y, af.z, af.w, &s_q[qr][swz256(qr, d + qc_off)]);
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                uint4 bf;
                const int kr_tile = nj * 16 + kr;
                ldmatrix_x4_b16(bf.x, bf.y, bf.z, bf.w, &s_kv[kr_tile][swz256(kr_tile, d + kc_off)]);
                mma_m16n8k16_bf16_f32(
                    s[2 * nj].x, s[2 * nj].y, s[2 * nj].z, s[2 * nj].w,
                    af.x, af.y, af.z, af.w, bf.x, bf.y);
                mma_m16n8k16_bf16_f32(
                    s[2 * nj + 1].x, s[2 * nj + 1].y, s[2 * nj + 1].z, s[2 * nj + 1].w,
                    af.x, af.y, af.z, af.w, bf.z, bf.w);
            }
        }
        __syncthreads();

        // 3. Issue async V[32, 256] load into s_kv (overlaps with online softmax and rescaling).
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 2) + ld_r_off;
            BF16* smem_p = &s_kv[r][swz256(r, ld_col8 << 3)];
            if (r < tile_len) {
                const int kpos = k_base + r;
                const BF16* src_p =
                    kv_expanded +
                    (static_cast<size_t>(kpos) * num_heads + h) * kMlaKvBProjHeadStride +
                    kNope + (ld_col8 << 3);
                cp_async_cg_16(smem_p, src_p);
            } else {
                *reinterpret_cast<uint4*>(smem_p) = zero4;
            }
        }
        cp_async_commit_group();

        // 4. Online FP32 softmax + mask (overlaps with async V global-to-SMEM transfer).
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = k_base + j * 8 + (pair << 1);
            const int c1 = c0 + 1;
            s[j].x = (c0 >= ks_lo && c0 < ke_lo) ? (s[j].x * scale_log2) : -INFINITY;
            s[j].y = (c1 >= ks_lo && c1 < ke_lo) ? (s[j].y * scale_log2) : -INFINITY;
            s[j].z = (c0 >= ks_hi && c0 < ke_hi) ? (s[j].z * scale_log2) : -INFINITY;
            s[j].w = (c1 >= ks_hi && c1 < ke_hi) ? (s[j].w * scale_log2) : -INFINITY;
        }

        float n0 = fmaxf(fmaxf(fmaxf(s[0].x, s[0].y), fmaxf(s[1].x, s[1].y)),
                         fmaxf(fmaxf(s[2].x, s[2].y), fmaxf(s[3].x, s[3].y)));
        float n1 = fmaxf(fmaxf(fmaxf(s[0].z, s[0].w), fmaxf(s[1].z, s[1].w)),
                         fmaxf(fmaxf(s[2].z, s[2].w), fmaxf(s[3].z, s[3].w)));
        n0 = row4_max(n0);
        n1 = row4_max(n1);

        const float m_new0 = fmaxf(m0, n0);
        const float m_new1 = fmaxf(m1, n1);
        const float alpha0 =
            (m0 == -INFINITY) ? 0.0f : ((m_new0 == m0) ? 1.0f : dev_ex2_ftz(m0 - m_new0));
        const float alpha1 =
            (m1 == -INFINITY) ? 0.0f : ((m_new1 == m1) ? 1.0f : dev_ex2_ftz(m1 - m_new1));

        uint4 pf[2];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float p0 = (s[2 * j].x == -INFINITY) ? 0.0f : dev_ex2_ftz(s[2 * j].x - m_new0);
            const float p1 = (s[2 * j].y == -INFINITY) ? 0.0f : dev_ex2_ftz(s[2 * j].y - m_new0);
            const float p2 = (s[2 * j].z == -INFINITY) ? 0.0f : dev_ex2_ftz(s[2 * j].z - m_new1);
            const float p3 = (s[2 * j].w == -INFINITY) ? 0.0f : dev_ex2_ftz(s[2 * j].w - m_new1);
            const float p4 = (s[2 * j + 1].x == -INFINITY) ? 0.0f : dev_ex2_ftz(s[2 * j + 1].x - m_new0);
            const float p5 = (s[2 * j + 1].y == -INFINITY) ? 0.0f : dev_ex2_ftz(s[2 * j + 1].y - m_new0);
            const float p6 = (s[2 * j + 1].z == -INFINITY) ? 0.0f : dev_ex2_ftz(s[2 * j + 1].z - m_new1);
            const float p7 = (s[2 * j + 1].w == -INFINITY) ? 0.0f : dev_ex2_ftz(s[2 * j + 1].w - m_new1);
            sum0 += (p0 + p1) + (p4 + p5);
            sum1 += (p2 + p3) + (p6 + p7);
            pf[j] = make_uint4(
                dev_pack_bf16x2(p0, p1),
                dev_pack_bf16x2(p2, p3),
                dev_pack_bf16x2(p4, p5),
                dev_pack_bf16x2(p6, p7));
        }
        l0 = fmaf(l0, alpha0, sum0);
        l1 = fmaf(l1, alpha1, sum1);
        m0 = m_new0;
        m1 = m_new1;

        if (alpha0 != 1.0f) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                o[i].x *= alpha0;
                o[i].y *= alpha0;
            }
        }
        if (alpha1 != 1.0f) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                o[i].z *= alpha1;
                o[i].w *= alpha1;
            }
        }
        cp_async_wait_group<0>();
        __syncthreads(); // Wait for async V transfer into s_kv.

        // 5. O[16, 256] += P[16, 32] @ V[32, 256] via 2 x 16 x 2 mma_m16n8k16_bf16_f32.
        #pragma unroll
        for (int ds = 0; ds < 16; ++ds) {
            const int d = ds * 16 + vc_off;
            uint4 vf0, vf1;
            ldmatrix_x4_trans_b16(vf0.x, vf0.y, vf0.z, vf0.w, &s_kv[vr][swz256(vr, d)]);
            ldmatrix_x4_trans_b16(vf1.x, vf1.y, vf1.z, vf1.w, &s_kv[16 + vr][swz256(16 + vr, d)]);
            float4& oa = o[2 * ds];
            float4& ob = o[2 * ds + 1];
            mma_m16n8k16_bf16_f32(oa.x, oa.y, oa.z, oa.w, pf[0].x, pf[0].y, pf[0].z, pf[0].w, vf0.x, vf0.y);
            mma_m16n8k16_bf16_f32(ob.x, ob.y, ob.z, ob.w, pf[0].x, pf[0].y, pf[0].z, pf[0].w, vf0.z, vf0.w);
            mma_m16n8k16_bf16_f32(oa.x, oa.y, oa.z, oa.w, pf[1].x, pf[1].y, pf[1].z, pf[1].w, vf1.x, vf1.y);
            mma_m16n8k16_bf16_f32(ob.x, ob.y, ob.z, ob.w, pf[1].x, pf[1].y, pf[1].z, pf[1].w, vf1.z, vf1.w);
        }
        if (k_base + 32 < cta_k_end) {
            __syncthreads();
        }
    }

    // Epilogue: finalize softmax + learnable sink + fused Gated MLA -> BF16 output.
    l0 = row4_sum(l0);
    l1 = row4_sum(l1);
    const bool has_sink = (sinks_f32 != nullptr || sinks_bf16 != nullptr);
    const float s_h = has_sink
                          ? ((sinks_f32 != nullptr) ? __ldg(&sinks_f32[h])
                                                    : __bfloat162float(__ldg(&sinks_bf16[h])))
                          : 0.0f;

    auto write_row = [&](int qi, float m_val, float l_val, bool is_hi) {
        if (qi >= num_queries) return;
        float sc = (l_val > 0.0f) ? dev_rcp_pos(l_val) : 0.0f;
        if (l_val > 0.0f && has_sink) {
            const float lse = fmaf(m_val, kLn2, dev_log_pos(l_val));
            sc *= dev_sigmoid(lse - s_h);
        }
        const size_t row_off = (static_cast<size_t>(qi) * num_heads + h) * kV;
        BF16* dst = out + row_off;
        const BF16* g_row = (gate != nullptr) ? (gate + row_off) : nullptr;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int d = j * 8 + (pair << 1);
            float x = (is_hi ? o[j].z : o[j].x) * sc;
            float y = (is_hi ? o[j].w : o[j].y) * sc;
            if (g_row != nullptr) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row + d));
                x *= dev_sigmoid(gf.x);
                y *= dev_sigmoid(gf.y);
            }
            *reinterpret_cast<Word*>(dst + d) = dev_pack_bf16x2(x, y);
        }
    };
    write_row(qi_lo, m0, l0, false);
    write_row(qi_hi, m1, l1, true);
}

// Vectorized 4-warp zero-KV-barrier Sparse Expanded Prefill kernel (for sparse_indices != nullptr).
// 1 block per (t, h), 128 threads = 4 warps: each warp strides sparse indices by 4 with uint4 loads,
// 0 __syncthreads() inside the entire 2048-token loop, and ONE 4-warp SMEM merge at the end!
__global__ __launch_bounds__(128, 4) void hy41_mla_expanded_prefill_sparse_kernel(
    const BF16* __restrict__ q,
    const BF16* __restrict__ kv_expanded,
    const BF16* __restrict__ k_rope,
    const BF16* __restrict__ gate,
    const float* __restrict__ sinks_f32,
    const BF16* __restrict__ sinks_bf16,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ sparse_indices,
    int num_sparse_indices,
    BF16* __restrict__ out,
    int num_queries,
    int kv_len,
    int num_heads,
    HostFastDivMod heads_dm,
    float softmax_scale) {
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim); // 64
    constexpr int kQk = static_cast<int>(Hy41Config::kQkHeadDim);       // 256
    constexpr int kV = static_cast<int>(Hy41Config::kVHeadDim);         // 256

    const int head_linear = static_cast<int>(blockIdx.x);
    if (head_linear >= num_queries * num_heads) return;

    int t = 0, h = 0;
    heads_dm.divmod(head_linear, t, h);
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;                     // 0..31 -> 8 dims per lane!
    const int d_off = lane << 3;

    const uint4 qv = ld_global_ca_u4(q + static_cast<size_t>(head_linear) * kQk + d_off);
    const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
    const float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.z));
    const float2 q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.w));

    const int32_t qpos =
        (query_positions != nullptr) ? __ldg(&query_positions[t]) : (kv_len - num_queries + t);
    const int32_t* sp_row =
        sparse_indices + static_cast<size_t>(t) * static_cast<size_t>(num_sparse_indices);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_w = -INFINITY;
    float l_w = 0.0f;
    const float scale_log2 = softmax_scale * kLog2E;

    for (int idx = warp; idx < num_sparse_indices; idx += 4) {
        const int32_t kpos = __ldg(&sp_row[idx]);
        if (kpos < 0 || kpos >= kv_len || kpos > qpos) continue;

        const BF16* kve =
            kv_expanded + (static_cast<size_t>(kpos) * num_heads + h) * kMlaKvBProjHeadStride;
        const uint4 ku = (lane < 24)
                             ? ld_global_na_en_u4(kve + d_off)
                             : ld_global_na_en_u4(k_rope + static_cast<size_t>(kpos) * kRope + ((lane - 24) << 3));
        const uint4 vu = ld_global_na_en_u4(kve + kNope + d_off);

        const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
        const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
        const float2 k2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.z));
        const float2 k3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.w));
        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q1.x, k1.x, q1.y * k1.y)));
        dot = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, dot))));
        const float score = warp_reduce_sum_f32(dot) * scale_log2;

        const float m_new = fmaxf(m_w, score);
        const float alpha = (m_w == -INFINITY) ? 0.0f : dev_ex2_ftz(m_w - m_new);
        const float p = dev_ex2_ftz(score - m_new);
        l_w = fmaf(l_w, alpha, p);
        m_w = m_new;

        const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
        const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
        const float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.z));
        const float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.w));
        o0 = fmaf(p, v0.x, o0 * alpha); o1 = fmaf(p, v0.y, o1 * alpha);
        o2 = fmaf(p, v1.x, o2 * alpha); o3 = fmaf(p, v1.y, o3 * alpha);
        o4 = fmaf(p, v2.x, o4 * alpha); o5 = fmaf(p, v2.y, o5 * alpha);
        o6 = fmaf(p, v3.x, o6 * alpha); o7 = fmaf(p, v3.y, o7 * alpha);
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    *reinterpret_cast<float4*>(&s_o[warp][d_off + 0]) = make_float4(o0, o1, o2, o3);
    *reinterpret_cast<float4*>(&s_o[warp][d_off + 4]) = make_float4(o4, o5, o6, o7);
    __syncthreads();

    const float m_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float w0 = (s_l[0] > 0.0f && m_max != -INFINITY) ? dev_ex2_ftz(s_m[0] - m_max) : 0.0f;
    const float w1 = (s_l[1] > 0.0f && m_max != -INFINITY) ? dev_ex2_ftz(s_m[1] - m_max) : 0.0f;
    const float w2 = (s_l[2] > 0.0f && m_max != -INFINITY) ? dev_ex2_ftz(s_m[2] - m_max) : 0.0f;
    const float w3 = (s_l[3] > 0.0f && m_max != -INFINITY) ? dev_ex2_ftz(s_m[3] - m_max) : 0.0f;
    const float l_tot = (s_l[0] * w0 + s_l[1] * w1) + (s_l[2] * w2 + s_l[3] * w3);

    float sc = (l_tot > 0.0f) ? dev_rcp_pos(l_tot) : 0.0f;
    if (l_tot > 0.0f && (sinks_f32 != nullptr || sinks_bf16 != nullptr)) {
        const float s_h = (sinks_f32 != nullptr)
                              ? __ldg(&sinks_f32[h])
                              : __bfloat162float(__ldg(&sinks_bf16[h]));
        const float lse = fmaf(m_max, kLn2, dev_log_pos(l_tot));
        sc *= dev_sigmoid(lse - s_h);
    }

    const int d0 = tid << 1;
    float y0 = ((s_o[0][d0] * w0 + s_o[1][d0] * w1) + (s_o[2][d0] * w2 + s_o[3][d0] * w3)) * sc;
    float y1 = ((s_o[0][d0 + 1] * w0 + s_o[1][d0 + 1] * w1) +
                (s_o[2][d0 + 1] * w2 + s_o[3][d0 + 1] * w3)) * sc;
    const size_t out_idx = static_cast<size_t>(head_linear) * kV + d0;
    if (gate != nullptr) {
        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + out_idx));
        y0 *= dev_sigmoid(gf.x);
        y1 *= dev_sigmoid(gf.y);
    }
    *reinterpret_cast<Word*>(out + out_idx) = dev_pack_bf16x2(y0, y1);
}

// SM120 BF16 Tensor Core Sparse Expanded Prefill (strict FP32 accum, D=256, kv_len <= 8192).
// Br=64 queries/CTA (4 warps x 16 queries/warp), Bc=16 KV tokens/tile, 2048-token super-tile
// bitmask (48 KiB static SMEM -> 2 CTAs/SM, 8 warps/SM, 64x K/V reuse).
// Splits Q across registers (dims 0..127) and swizzled SMEM (dims 128..255) to stay comfortably
// under 255 registers with zero spills, populates warp-private uint16_t bitmasks via coalesced
// int4 loads with zero atomics, skips 16-token tiles unused by a warp's 16 queries, and overlaps
// double-buffered K/V cp.async.cg transfers with QK/PV Tensor Core MMA.
__global__ __launch_bounds__(128, 2) void hy41_mla_expanded_prefill_sparse_tc_kernel(
    const BF16* __restrict__ q,
    const BF16* __restrict__ kv_expanded,
    const BF16* __restrict__ k_rope,
    const BF16* __restrict__ gate,
    const float* __restrict__ sinks_f32,
    const BF16* __restrict__ sinks_bf16,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ sparse_indices,
    int num_sparse_indices,
    BF16* __restrict__ out,
    int num_queries,
    int kv_len,
    int num_heads,
    float softmax_scale) {
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim); // 64
    constexpr int kQk = static_cast<int>(Hy41Config::kQkHeadDim);       // 256
    constexpr int kV = static_cast<int>(Hy41Config::kVHeadDim);         // 256
    constexpr int kSuperLen = 2048;

    const int q_tile_base = static_cast<int>(blockIdx.x) * 64;
    const int h = static_cast<int>(blockIdx.y);
    if (q_tile_base >= num_queries || h >= num_heads) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;

    // Exact 48 KiB static SMEM (2 CTAs/SM on SM120):
    //   s_q_hi[64][128]  (16 KiB, Q dims 128..255; temporarily stages Q dims 0..127 in prologue) +
    //   s_kv[2][16][256] (16 KiB, double-buffered K/V tiles, Bc=16) +
    //   s_qmask[4][2048] (16 KiB, warp-private 16-query bitmask per token).
    __shared__ alignas(16) BF16 s_q_hi[64][128];
    __shared__ alignas(16) BF16 s_kv[2][16][256];
    __shared__ alignas(16) uint16_t s_qmask[4][kSuperLen];

    // Prologue: stage Q dims [0..127] into registers (q_lo[8]), then keep Q dims [128..255] in s_q_hi.
    {
        const int col8 = (tid & 15) << 3; // 0..120 (128 dims)
        const int r_off = tid >> 4;       // 0..7
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 3) + r_off;
            const int qi = q_tile_base + r;
            const uint4 qv =
                (qi < num_queries)
                    ? ld_global_ca_u4(q + (static_cast<size_t>(qi) * num_heads + h) * kQk + col8)
                    : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_q_hi[r][swz128(r, col8)]) = qv;
        }
    }
    __syncthreads();

    uint4 q_lo[8];
    const int qr = warp * 16 + (lane & 15);
    const int qc_off = (lane & 16) >> 1;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldmatrix_x4_b16(
            q_lo[ks].x, q_lo[ks].y, q_lo[ks].z, q_lo[ks].w,
            &s_q_hi[qr][swz128(qr, ks * 16 + qc_off)]);
    }
    __syncthreads();

    {
        const int col8 = (tid & 15) << 3;
        const int r_off = tid >> 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 3) + r_off;
            const int qi = q_tile_base + r;
            const uint4 qv =
                (qi < num_queries)
                    ? ld_global_ca_u4(q + (static_cast<size_t>(qi) * num_heads + h) * kQk + 128 + col8)
                    : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_q_hi[r][swz128(r, col8)]) = qv;
        }
    }
    __syncthreads();

    float4 o[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        o[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int ld_col8 = tid & 31;
    const int ld_r_off = tid >> 5;
    const int kr = (lane & 7) + ((lane & 16) >> 1);
    const int kc_off = lane & 8;
    const int vr = lane & 15;
    const int vc_off = (lane & 16) >> 1;
    const int row0 = lane >> 2;
    const int pair = lane & 3;
    const uint32_t bit_lo = 1u << row0;
    const uint32_t bit_hi = bit_lo << 8;
    const float scale_log2 = softmax_scale * kLog2E;

    #pragma unroll 1
    for (int k_super = 0; k_super < kv_len; k_super += kSuperLen) {
        const int super_len = min(kSuperLen, kv_len - k_super);

        // 1. Each warp clears its own 4 KiB bitmask slice (zero cross-warp sync needed).
        {
            uint4* warp_mask_u4 = reinterpret_cast<uint4*>(&s_qmask[warp][0]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                warp_mask_u4[i * 32 + lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncwarp();

        // 2. Each warp builds its 16-query bitmask via coalesced loads (zero atomics!)
        //    and tracks 128 active 16-token tiles in 4 x uint32_t registers.
        uint32_t wt0 = 0u, wt1 = 0u, wt2 = 0u, wt3 = 0u;
        {
            const bool sp_vec4_ok = ((num_sparse_indices & 3) == 0) &&
                                    ((reinterpret_cast<uintptr_t>(sparse_indices) & 15u) == 0u);
            const int super_end_m1 = k_super + super_len - 1;
            const int warp_q_base = q_tile_base + warp * 16;
            #pragma unroll 1
            for (int ql = 0; ql < 16; ++ql) {
                const int mq_global = warp_q_base + ql;
                if (mq_global >= num_queries) break;
                const int32_t mq_pos =
                    (query_positions != nullptr) ? __ldg(&query_positions[mq_global])
                                                 : (kv_len - num_queries + mq_global);
                if (mq_pos < k_super) continue;
                const int32_t* mq_sp =
                    sparse_indices + static_cast<size_t>(mq_global) * static_cast<size_t>(num_sparse_indices);
                const uint16_t mq_bit = static_cast<uint16_t>(1u << ql);
                const int hi_lim = min(super_end_m1, static_cast<int>(mq_pos));

                auto mark_pos = [&](int32_t kpos) {
                    if (kpos >= k_super && kpos <= hi_lim) {
                        const int off = kpos - k_super;
                        s_qmask[warp][off] |= mq_bit;
                        const int t = off >> 4;
                        const uint32_t tb = 1u << (t & 31);
                        if (t < 64) {
                            if (t < 32) wt0 |= tb;
                            else wt1 |= tb;
                        } else {
                            if (t < 96) wt2 |= tb;
                            else wt3 |= tb;
                        }
                    }
                };

                if (sp_vec4_ok) {
                    for (int idx = lane * 4; idx < num_sparse_indices; idx += 128) {
                        const uint4 raw = ld_global_ca_u4(mq_sp + idx);
                        mark_pos(static_cast<int32_t>(raw.x));
                        mark_pos(static_cast<int32_t>(raw.y));
                        mark_pos(static_cast<int32_t>(raw.z));
                        mark_pos(static_cast<int32_t>(raw.w));
                    }
                } else {
                    for (int idx = lane; idx < num_sparse_indices; idx += 32) {
                        mark_pos(__ldg(&mq_sp[idx]));
                    }
                }
                __syncwarp();
            }
        }

        // Reduce warp's 128-bit active-tile mask and exchange via 64B tail of s_kv[1]
        // (dead until the first V load, which executes after the prologue K barrier).
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wt0 |= __shfl_xor_sync(0xFFFFFFFFu, wt0, off);
            wt1 |= __shfl_xor_sync(0xFFFFFFFFu, wt1, off);
            wt2 |= __shfl_xor_sync(0xFFFFFFFFu, wt2, off);
            wt3 |= __shfl_xor_sync(0xFFFFFFFFu, wt3, off);
        }
        uint4* s_wt = reinterpret_cast<uint4*>(&s_kv[1][15][224]);
        if (lane == 0) {
            s_wt[warp] = make_uint4(wt0, wt1, wt2, wt3);
        }
        __syncthreads();

        const uint4 w0 = s_wt[0];
        const uint4 w1 = s_wt[1];
        const uint4 w2 = s_wt[2];
        const uint4 w3 = s_wt[3];
        uint32_t cta_w0 = w0.x | w1.x | w2.x | w3.x;
        uint32_t cta_w1 = w0.y | w1.y | w2.y | w3.y;
        uint32_t cta_w2 = w0.z | w1.z | w2.z | w3.z;
        uint32_t cta_w3 = w0.w | w1.w | w2.w | w3.w;

        auto pop_next_tile = [&](int& out_tile) -> bool {
            if (cta_w0 != 0u) {
                const int b = __ffs(cta_w0) - 1;
                cta_w0 &= cta_w0 - 1u;
                out_tile = b;
                return true;
            }
            if (cta_w1 != 0u) {
                const int b = __ffs(cta_w1) - 1;
                cta_w1 &= cta_w1 - 1u;
                out_tile = 32 + b;
                return true;
            }
            if (cta_w2 != 0u) {
                const int b = __ffs(cta_w2) - 1;
                cta_w2 &= cta_w2 - 1u;
                out_tile = 64 + b;
                return true;
            }
            if (cta_w3 != 0u) {
                const int b = __ffs(cta_w3) - 1;
                cta_w3 &= cta_w3 - 1u;
                out_tile = 96 + b;
                return true;
            }
            return false;
        };

        auto is_warp_active = [&](int tile) -> bool {
            const uint32_t bit = 1u << (tile & 31);
            const uint32_t word = (tile < 64) ? ((tile < 32) ? wt0 : wt1)
                                              : ((tile < 96) ? wt2 : wt3);
            return (word & bit) != 0u;
        };

        // 3. Double-buffered cp.async.cg K/V loop over ONLY active 16-token tiles.
        int cur_tile = 0;
        if (pop_next_tile(cur_tile)) {
            auto issue_load_k = [&](int tile, int dst_stage) {
                const int tile_off = tile << 4;
                const int k_base = k_super + tile_off;
                const int tile_len = min(16, super_len - tile_off);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = (j << 2) + ld_r_off;
                    BF16* smem_p = &s_kv[dst_stage][r][swz256(r, ld_col8 << 3)];
                    if (r < tile_len) {
                        const int kpos = k_base + r;
                        const BF16* src_p =
                            (ld_col8 < 24)
                                ? (kv_expanded +
                                   (static_cast<size_t>(kpos) * num_heads + h) * kMlaKvBProjHeadStride +
                                   (ld_col8 << 3))
                                : (k_rope + static_cast<size_t>(kpos) * kRope + ((ld_col8 - 24) << 3));
                        cp_async_cg_16(smem_p, src_p);
                    } else {
                        *reinterpret_cast<uint4*>(smem_p) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                cp_async_commit_group();
            };

            auto issue_load_v = [&](int tile, int dst_stage) {
                const int tile_off = tile << 4;
                const int k_base = k_super + tile_off;
                const int tile_len = min(16, super_len - tile_off);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = (j << 2) + ld_r_off;
                    BF16* smem_p = &s_kv[dst_stage][r][swz256(r, ld_col8 << 3)];
                    if (r < tile_len) {
                        const int kpos = k_base + r;
                        const BF16* src_p =
                            kv_expanded +
                            (static_cast<size_t>(kpos) * num_heads + h) * kMlaKvBProjHeadStride +
                            kNope + (ld_col8 << 3);
                        cp_async_cg_16(smem_p, src_p);
                    } else {
                        *reinterpret_cast<uint4*>(smem_p) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                cp_async_commit_group();
            };

            // Prologue: load first active tile's K into stage 0.
            issue_load_k(cur_tile, 0);
            cp_async_wait_group<0>();
            __syncthreads();

            #pragma unroll 1
            while (true) {
                // Start loading V for cur_tile into stage 1 (overlaps with QK HMMA + softmax!).
                issue_load_v(cur_tile, 1);

                const bool warp_active = is_warp_active(cur_tile);
                uint4 pf;

                if (warp_active) {
                    const int tile_off = cur_tile << 4;
                    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                    // Dims [0..127] from register-resident q_lo[0..7] (zero Q SMEM reads).
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        uint4 bf;
                        ldmatrix_x4_b16(
                            bf.x, bf.y, bf.z, bf.w, &s_kv[0][kr][swz256(kr, ks * 16 + kc_off)]);
                        mma_m16n8k16_bf16_f32(
                            s0.x, s0.y, s0.z, s0.w,
                            q_lo[ks].x, q_lo[ks].y, q_lo[ks].z, q_lo[ks].w, bf.x, bf.y);
                        mma_m16n8k16_bf16_f32(
                            s1.x, s1.y, s1.z, s1.w,
                            q_lo[ks].x, q_lo[ks].y, q_lo[ks].z, q_lo[ks].w, bf.z, bf.w);
                    }
                    // Dims [128..255] from bank-conflict-free s_q_hi[64][128].
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const int d_hi = ks * 16;
                        uint4 af, bf;
                        ldmatrix_x4_b16(
                            af.x, af.y, af.z, af.w, &s_q_hi[qr][swz128(qr, d_hi + qc_off)]);
                        ldmatrix_x4_b16(
                            bf.x, bf.y, bf.z, bf.w, &s_kv[0][kr][swz256(kr, 128 + d_hi + kc_off)]);
                        mma_m16n8k16_bf16_f32(
                            s0.x, s0.y, s0.z, s0.w, af.x, af.y, af.z, af.w, bf.x, bf.y);
                        mma_m16n8k16_bf16_f32(
                            s1.x, s1.y, s1.z, s1.w, af.x, af.y, af.z, af.w, bf.z, bf.w);
                    }

                    auto apply_mask_score = [&](float4& sv, int col_base) {
                        const int c0 = tile_off + col_base + (pair << 1);
                        const uint32_t m01 =
                            (c0 < super_len) ? *reinterpret_cast<const uint32_t*>(&s_qmask[warp][c0]) : 0u;
                        const uint32_t m0_bits = m01 & 0xFFFFu;
                        const uint32_t m1_bits = (c0 + 1 < super_len) ? (m01 >> 16) : 0u;
                        sv.x = (m0_bits & bit_lo) ? (sv.x * scale_log2) : -INFINITY;
                        sv.y = (m1_bits & bit_lo) ? (sv.y * scale_log2) : -INFINITY;
                        sv.z = (m0_bits & bit_hi) ? (sv.z * scale_log2) : -INFINITY;
                        sv.w = (m1_bits & bit_hi) ? (sv.w * scale_log2) : -INFINITY;
                    };
                    apply_mask_score(s0, 0);
                    apply_mask_score(s1, 8);

                    const float n0 = row4_max(fmaxf(fmaxf(s0.x, s0.y), fmaxf(s1.x, s1.y)));
                    const float n1 = row4_max(fmaxf(fmaxf(s0.z, s0.w), fmaxf(s1.z, s1.w)));
                    const float m_new0 = fmaxf(m0, n0);
                    const float m_new1 = fmaxf(m1, n1);
                    const float alpha0 =
                        (m0 == -INFINITY) ? 0.0f : ((m_new0 == m0) ? 1.0f : dev_ex2_ftz(m0 - m_new0));
                    const float alpha1 =
                        (m1 == -INFINITY) ? 0.0f : ((m_new1 == m1) ? 1.0f : dev_ex2_ftz(m1 - m_new1));

                    const float p0 = (s0.x == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.x - m_new0);
                    const float p1 = (s0.y == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.y - m_new0);
                    const float p2 = (s0.z == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.z - m_new1);
                    const float p3 = (s0.w == -INFINITY) ? 0.0f : dev_ex2_ftz(s0.w - m_new1);
                    const float p4 = (s1.x == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.x - m_new0);
                    const float p5 = (s1.y == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.y - m_new0);
                    const float p6 = (s1.z == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.z - m_new1);
                    const float p7 = (s1.w == -INFINITY) ? 0.0f : dev_ex2_ftz(s1.w - m_new1);

                    l0 = fmaf(l0, alpha0, (p0 + p1) + (p4 + p5));
                    l1 = fmaf(l1, alpha1, (p2 + p3) + (p6 + p7));
                    m0 = m_new0;
                    m1 = m_new1;

                    pf = make_uint4(
                        dev_pack_bf16x2(p0, p1),
                        dev_pack_bf16x2(p2, p3),
                        dev_pack_bf16x2(p4, p5),
                        dev_pack_bf16x2(p6, p7));

                    #pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        o[i].x *= alpha0; o[i].y *= alpha0;
                        o[i].z *= alpha1; o[i].w *= alpha1;
                    }
                }

                // Wait for V in stage 1 and finish all reads of K in stage 0.
                cp_async_wait_group<0>();
                __syncthreads();

                int next_tile = 0;
                const bool has_next = pop_next_tile(next_tile);
                if (has_next) {
                    // Prefetch next active tile's K into stage 0 (overlaps with PV HMMA!).
                    issue_load_k(next_tile, 0);
                }

                if (warp_active) {
                    #pragma unroll
                    for (int ds = 0; ds < 16; ++ds) {
                        const int d = ds * 16 + vc_off;
                        uint4 vf;
                        ldmatrix_x4_trans_b16(vf.x, vf.y, vf.z, vf.w, &s_kv[1][vr][swz256(vr, d)]);
                        float4& oa = o[2 * ds];
                        float4& ob = o[2 * ds + 1];
                        mma_m16n8k16_bf16_f32(
                            oa.x, oa.y, oa.z, oa.w, pf.x, pf.y, pf.z, pf.w, vf.x, vf.y);
                        mma_m16n8k16_bf16_f32(
                            ob.x, ob.y, ob.z, ob.w, pf.x, pf.y, pf.z, pf.w, vf.z, vf.w);
                    }
                }

                if (!has_next) {
                    break;
                }
                cp_async_wait_group<0>();
                __syncthreads();
                cur_tile = next_tile;
            }
        }

        if (k_super + kSuperLen < kv_len) {
            __syncthreads();
        }
    }

    l0 = row4_sum(l0);
    l1 = row4_sum(l1);
    const bool has_sink = (sinks_f32 != nullptr || sinks_bf16 != nullptr);
    const float s_h = has_sink
                          ? ((sinks_f32 != nullptr) ? __ldg(&sinks_f32[h])
                                                    : __bfloat162float(__ldg(&sinks_bf16[h])))
                          : 0.0f;

    auto write_row = [&](int qi, float m_val, float l_val, bool is_hi) {
        if (qi >= num_queries) return;
        float sc = (l_val > 0.0f) ? dev_rcp_pos(l_val) : 0.0f;
        if (l_val > 0.0f && has_sink) {
            const float lse = fmaf(m_val, kLn2, dev_log_pos(l_val));
            sc *= dev_sigmoid(lse - s_h);
        }
        const size_t row_off = (static_cast<size_t>(qi) * num_heads + h) * kV;
        BF16* dst = out + row_off;
        const BF16* g_row = (gate != nullptr) ? (gate + row_off) : nullptr;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int d = j * 8 + (pair << 1);
            float x = (is_hi ? o[j].z : o[j].x) * sc;
            float y = (is_hi ? o[j].w : o[j].y) * sc;
            if (g_row != nullptr) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row + d));
                x *= dev_sigmoid(gf.x);
                y *= dev_sigmoid(gf.y);
            }
            *reinterpret_cast<Word*>(dst + d) = dev_pack_bf16x2(x, y);
        }
    };
    const int qi_lo = q_tile_base + warp * 16 + row0;
    const int qi_hi = qi_lo + 8;
    write_row(qi_lo, m0, l0, false);
    write_row(qi_hi, m1, l1, true);
}

inline void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed (cublasStatus=" +
                                 std::to_string(static_cast<int>(st)) + ")");
    }
}

// Helper to plan split_k for FlashMLA absorbed decode using the shared Split-KV heuristic,
// binding caller workspace or falling back to the bounded static device partial buffer.
int plan_mla_split_k(
    int num_queries,
    int num_heads,
    int max_visible_len,
    void* split_workspace,
    size_t split_workspace_bytes,
    int num_sms,
    float*& out_po,
    float*& out_pm,
    float*& out_pl) noexcept {
    out_po = nullptr;
    out_pm = nullptr;
    out_pl = nullptr;
    int split_k = hy41_mla_compute_split_k(num_queries, num_heads, max_visible_len, num_sms);
    split_k = std::min(split_k, kMlaMaxSplits);
    if (split_k <= 1) {
        return 1;
    }

    const size_t qh = static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads);
    if (split_workspace != nullptr && split_workspace_bytes > 0u) {
        // Fit split_k cleanly in caller workspace without dropping more than needed.
        const size_t per_split_o = Hy41Config::kKvLoraRank * sizeof(float);
        while (split_k > 1) {
            const size_t total_partials = qh * static_cast<size_t>(split_k);
            const size_t o_bytes = align_up_bytes(total_partials * per_split_o, kGemvWorkspaceAlign);
            const size_t ml_bytes = align_up_bytes(total_partials * sizeof(float), kGemvWorkspaceAlign);
            if (o_bytes + 2u * ml_bytes <= split_workspace_bytes) {
                auto* base = static_cast<uint8_t*>(split_workspace);
                out_po = reinterpret_cast<float*>(base);
                out_pm = reinterpret_cast<float*>(base + o_bytes);
                out_pl = reinterpret_cast<float*>(base + o_bytes + ml_bytes);
                return split_k;
            }
            split_k >>= 1;
        }
        return 1;
    }

    // Use static device partial buffer (zero cudaMalloc, zero leak, graph-safe).
    const int max_by_buf = static_cast<int>(static_cast<size_t>(kMlaInternalMaxPartials) / qh);
    split_k = std::min(split_k, max_by_buf);
    return (split_k > 1) ? split_k : 1;
}

} // namespace

// -----------------------------------------------------------------------------
// Host CUDA launch wrappers (all existing signatures preserved + batched APIs)
// -----------------------------------------------------------------------------
void launch_hy41_mrope(
    const BF16* in,
    BF16* out,
    const int32_t* pos_t,
    const int32_t* pos_h,
    const int32_t* pos_w,
    int num_tokens,
    int num_heads,
    int head_dim,
    int rope_offset,
    int rope_dim,
    float theta,
    cudaStream_t stream) {
    if (num_tokens == 0) return;
    if (in == nullptr || out == nullptr || pos_t == nullptr ||
        num_tokens < 0 || num_heads <= 0 || head_dim <= 0 ||
        rope_dim <= 0 || (rope_dim & 1) != 0 ||
        rope_offset < 0 || rope_offset + rope_dim > head_dim || theta <= 0.0f) {
        throw std::invalid_argument("launch_hy41_mrope: invalid arguments");
    }
    const float neg_two_log2_theta_over_d = static_cast<float>(
        -2.0 * std::log2(static_cast<double>(theta)) / static_cast<double>(rope_dim));
    const bool copy_non_rope = (out != in);
    const int total_heads = num_tokens * num_heads;
    const int threads = copy_non_rope ? 64 : 32;
    hy41_mrope_kernel<<<total_heads, threads, 0, stream>>>(
        in, out, pos_t, pos_h, pos_w,
        num_tokens, num_heads, HostFastDivMod::make(num_heads),
        head_dim, rope_offset, rope_dim,
        neg_two_log2_theta_over_d, copy_non_rope);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hy41_kv_cache_append(
    const BF16* compressed_kv,
    const Hy41KvCacheDeviceMutView& dst,
    int start_pos,
    int num_new,
    cudaStream_t stream) {
    if (num_new == 0) return;
    if (compressed_kv == nullptr || start_pos < 0 || num_new < 0) {
        throw std::invalid_argument("launch_hy41_kv_cache_append: invalid arguments");
    }
    const HostFastDivMod page_dm = HostFastDivMod::make(dst.page_size > 0 ? dst.page_size : 1);
    if (dst.dtype == Hy41KvDtype::Bf16) {
        if (dst.kv_bf16 == nullptr) {
            throw std::invalid_argument("launch_hy41_kv_cache_append: null kv_bf16");
        }
        hy41_kv_cache_append_bf16_kernel<<<num_new, 96, 0, stream>>>(
            compressed_kv, dst.kv_bf16, dst.page_table, page_dm, dst.page_size, start_pos, num_new);
    } else {
        if (dst.latent_fp8 == nullptr || dst.latent_scales == nullptr || dst.k_rope_bf16 == nullptr) {
            throw std::invalid_argument("launch_hy41_kv_cache_append: null FP8 KV buffers");
        }
        hy41_kv_cache_append_fp8_kernel<<<num_new, 256, 0, stream>>>(
            compressed_kv, dst.latent_fp8, dst.latent_scales, dst.k_rope_bf16,
            dst.page_table, page_dm, dst.page_size, start_pos, num_new);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hy41_kv_prep_and_append(
    const BF16* kv_a_raw,
    const BF16* kv_a_layernorm_weight,
    const int32_t* pos_t,
    const int32_t* pos_h,
    const int32_t* pos_w,
    BF16* out_bf16_576,
    const Hy41KvCacheDeviceMutView* dst_cache,
    int start_pos,
    int num_new,
    float rms_eps,
    float theta,
    cudaStream_t stream,
    int kv_a_row_stride) {
    if (num_new == 0) return;
    if (kv_a_raw == nullptr || kv_a_layernorm_weight == nullptr || pos_t == nullptr ||
        num_new < 0 || theta <= 0.0f || (dst_cache != nullptr && start_pos < 0) ||
        kv_a_row_stride < static_cast<int>(Hy41Config::kKvCompressedDim)) {
        throw std::invalid_argument("launch_hy41_kv_prep_and_append: invalid arguments");
    }
    const int has_cache = (dst_cache != nullptr) ? 1 : 0;
    const int is_fp8 = (dst_cache != nullptr && dst_cache->dtype == Hy41KvDtype::Fp8) ? 1 : 0;
    if (has_cache) {
        if (!is_fp8 && dst_cache->kv_bf16 == nullptr) {
            throw std::invalid_argument("launch_hy41_kv_prep_and_append: null kv_bf16");
        }
        if (is_fp8 && (dst_cache->latent_fp8 == nullptr || dst_cache->latent_scales == nullptr ||
                       dst_cache->k_rope_bf16 == nullptr)) {
            throw std::invalid_argument("launch_hy41_kv_prep_and_append: null FP8 buffers");
        }
    }
    const float neg_two_log2_theta_over_d = static_cast<float>(
        -2.0 * std::log2(static_cast<double>(theta)) /
        static_cast<double>(Hy41Config::kQkRopeHeadDim));
    const int ps = (has_cache && dst_cache->page_size > 0) ? dst_cache->page_size : 0;
    hy41_kv_prep_and_append_kernel<false><<<num_new, 256, 0, stream>>>(
        kv_a_raw, kv_a_layernorm_weight, pos_t, pos_h, pos_w, out_bf16_576,
        has_cache, is_fp8,
        has_cache ? dst_cache->kv_bf16 : nullptr,
        has_cache ? dst_cache->latent_fp8 : nullptr,
        has_cache ? dst_cache->latent_scales : nullptr,
        has_cache ? dst_cache->k_rope_bf16 : nullptr,
        has_cache ? dst_cache->page_table : nullptr,
        /*max_pages_per_seq=*/0,
        HostFastDivMod::make(ps > 0 ? ps : 1),
        ps,
        nullptr, nullptr, nullptr,
        start_pos, num_new, kv_a_row_stride, rms_eps, neg_two_log2_theta_over_d);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hy41_mla_kv_write_batched(
    const BF16* kv_a_raw,
    const BF16* kv_a_layernorm_weight,
    const int32_t* pos_t,
    const int32_t* pos_h,
    const int32_t* pos_w,
    BF16* out_bf16_576,
    const Hy41BatchedKvCacheDeviceMutView* dst_cache,
    int num_tokens,
    float rms_eps,
    float theta,
    cudaStream_t stream,
    int kv_a_row_stride) {
    if (num_tokens == 0) return;
    if (kv_a_raw == nullptr || kv_a_layernorm_weight == nullptr || pos_t == nullptr ||
        num_tokens < 0 || theta <= 0.0f ||
        kv_a_row_stride < static_cast<int>(Hy41Config::kKvCompressedDim)) {
        throw std::invalid_argument("launch_hy41_mla_kv_write_batched: invalid arguments");
    }
    const int has_cache = (dst_cache != nullptr) ? 1 : 0;
    const int is_fp8 = (dst_cache != nullptr && dst_cache->dtype == Hy41KvDtype::Fp8) ? 1 : 0;
    if (has_cache) {
        if (dst_cache->dev_write_positions == nullptr) {
            throw std::invalid_argument("launch_hy41_mla_kv_write_batched: null dev_write_positions");
        }
        if (!is_fp8 && dst_cache->kv_bf16 == nullptr) {
            throw std::invalid_argument("launch_hy41_mla_kv_write_batched: null kv_bf16");
        }
        if (is_fp8 && (dst_cache->latent_fp8 == nullptr || dst_cache->latent_scales == nullptr ||
                       dst_cache->k_rope_bf16 == nullptr)) {
            throw std::invalid_argument("launch_hy41_mla_kv_write_batched: null FP8 buffers");
        }
    }
    const float neg_two_log2_theta_over_d = static_cast<float>(
        -2.0 * std::log2(static_cast<double>(theta)) /
        static_cast<double>(Hy41Config::kQkRopeHeadDim));
    const int ps = (has_cache && dst_cache->page_size > 0) ? dst_cache->page_size : 0;
    hy41_kv_prep_and_append_kernel<true><<<num_tokens, 256, 0, stream>>>(
        kv_a_raw, kv_a_layernorm_weight, pos_t, pos_h, pos_w, out_bf16_576,
        has_cache, is_fp8,
        has_cache ? dst_cache->kv_bf16 : nullptr,
        has_cache ? dst_cache->latent_fp8 : nullptr,
        has_cache ? dst_cache->latent_scales : nullptr,
        has_cache ? dst_cache->k_rope_bf16 : nullptr,
        has_cache ? dst_cache->page_tables : nullptr,
        has_cache ? dst_cache->max_pages_per_seq : 0,
        HostFastDivMod::make(ps > 0 ? ps : 1),
        ps,
        has_cache ? dst_cache->token_to_seq : nullptr,
        has_cache ? dst_cache->seq_page_table_rows : nullptr,
        has_cache ? dst_cache->dev_write_positions : nullptr,
        /*start_pos=*/0, num_tokens, kv_a_row_stride, rms_eps, neg_two_log2_theta_over_d);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hy41_indexpool_compress_groups(
    const BF16* token_keys,
    const int32_t* group_pos_t,
    const int32_t* group_pos_h,
    const int32_t* group_pos_w,
    const float* w_value,
    const float* w_gate,
    const float* intra_group_ape,
    const float* key_norm_weight,
    BF16* out_group_keys,
    int num_groups,
    float rms_eps,
    float theta,
    cudaStream_t stream) {
    if (num_groups == 0) return;
    if (token_keys == nullptr || group_pos_t == nullptr ||
        w_value == nullptr || w_gate == nullptr || intra_group_ape == nullptr ||
        key_norm_weight == nullptr || out_group_keys == nullptr ||
        num_groups < 0 || theta <= 0.0f) {
        throw std::invalid_argument("launch_hy41_indexpool_compress_groups: invalid arguments");
    }
    const float neg_two_log2_theta_over_d = static_cast<float>(
        -2.0 * std::log2(static_cast<double>(theta)) /
        static_cast<double>(Hy41Config::kQkRopeHeadDim));
    hy41_indexpool_compress_groups_kernel<<<num_groups, 128, 0, stream>>>(
        token_keys, group_pos_t, group_pos_h, group_pos_w,
        w_value, w_gate, intra_group_ape, key_norm_weight,
        out_group_keys, num_groups, rms_eps, neg_two_log2_theta_over_d);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hy41_indexpool_head_weights(
    const BF16* hidden,
    const BF16* w_head_weight,
    float* out_weights,
    int num_queries,
    int hidden_size,
    int num_heads,
    int head_dim,
    cudaStream_t stream) {
    if (num_queries == 0) return;
    if (hidden == nullptr || w_head_weight == nullptr || out_weights == nullptr ||
        num_queries < 0 || hidden_size <= 0 || num_heads <= 0 || head_dim <= 0) {
        throw std::invalid_argument("launch_hy41_indexpool_head_weights: invalid arguments");
    }
    const float inv_scale = 1.0f / (std::sqrt(static_cast<float>(num_heads)) *
                                    std::sqrt(static_cast<float>(head_dim)));
    const bool tc_ok = (num_queries >= 64) && (num_heads == 16) && ((hidden_size & 31) == 0) &&
                       ((reinterpret_cast<uintptr_t>(hidden) & 31u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(w_head_weight) & 31u) == 0u);
    if (tc_ok) {
        const unsigned int blocks = static_cast<unsigned int>((num_queries + 7) / 8);
        hy41_indexpool_head_weights_tc_v8_kernel<<<blocks, 128, 0, stream>>>(
            hidden, w_head_weight, out_weights, num_queries, hidden_size, inv_scale);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_heads),
                        static_cast<unsigned int>(num_queries));
        const int threads = (hidden_size == 3072) ? 192 : 256;
        hy41_indexpool_head_weights_kernel<<<grid, threads, 0, stream>>>(
            hidden, w_head_weight, out_weights, num_queries, hidden_size, num_heads, inv_scale);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hy41_indexpool_select(
    const BF16* q_idx,
    const BF16* k_groups,
    const float* head_weights,
    const int32_t* query_positions,
    int32_t* out_indices,
    void* scores_workspace,
    size_t scores_workspace_bytes,
    int num_queries,
    int num_groups,
    int group_size,
    int topk_tokens,
    cudaStream_t stream,
    const Hy41IndexPoolTimingHooks* timing_hooks,
    size_t* out_rounds) {
    if (out_rounds != nullptr) *out_rounds = 0u;
    if (num_queries == 0) return;
    if (q_idx == nullptr || head_weights == nullptr ||
        query_positions == nullptr || out_indices == nullptr ||
        num_queries < 0 || num_groups < 0 || group_size <= 0 ||
        topk_tokens < group_size || (topk_tokens % group_size) != 0) {
        throw std::invalid_argument("launch_hy41_indexpool_select: invalid arguments");
    }
    const int prior_group_budget = (topk_tokens - group_size) / group_size;
    const HostFastDivMod grp_dm = HostFastDivMod::make(group_size);

    if (num_groups <= prior_group_budget) {
        if (timing_hooks != nullptr && timing_hooks->on_select_begin != nullptr) {
            timing_hooks->on_select_begin(timing_hooks->user_data, stream);
        }
        hy41_indexpool_topk_expand_kernel<false><<<num_queries, 256, 0, stream>>>(
            nullptr, nullptr, nullptr, 1, query_positions, out_indices,
            0, num_queries, num_groups, grp_dm, group_size, topk_tokens, prior_group_budget);
        Q4_CHECK_CUDA_LAUNCH();
        if (timing_hooks != nullptr && timing_hooks->on_select_end != nullptr) {
            timing_hooks->on_select_end(timing_hooks->user_data, stream);
        }
        return;
    }

    if (k_groups == nullptr) {
        throw std::invalid_argument("launch_hy41_indexpool_select: null k_groups");
    }
    const size_t row_bytes = static_cast<size_t>(num_groups) * sizeof(float);
    if (scores_workspace == nullptr || scores_workspace_bytes < row_bytes) {
        throw std::invalid_argument(
            "launch_hy41_indexpool_select: scores_workspace must hold at least num_groups floats");
    }
    const int max_q_chunk = static_cast<int>(
        std::min<size_t>(static_cast<size_t>(num_queries), scores_workspace_bytes / row_bytes));
    float* scores_buf = static_cast<float*>(scores_workspace);
    const HostFastDivMod gpp_dm = HostFastDivMod::make(1);
    size_t rounds = 0u;

    const bool use_persist_score = hy41_env_flag_enabled("Q4_HY41_INDEXPOOL_PERSIST_SCORE", true);
    const bool use_reuse_k = hy41_env_flag_enabled("Q4_HY41_INDEXPOOL_SCORE_REUSE_K", true);
    const bool use_fast_topk = hy41_env_flag_enabled("Q4_HY41_INDEXPOOL_FAST_TOPK", true);
    const int num_k_tiles = (num_groups + 31) / 32;

    for (int q_off = 0; q_off < num_queries; q_off += max_q_chunk) {
        ++rounds;
        const int q_cnt = std::min(max_q_chunk, num_queries - q_off);
        if (timing_hooks != nullptr && timing_hooks->on_score_begin != nullptr) {
            timing_hooks->on_score_begin(timing_hooks->user_data, stream);
        }
        if (q_cnt >= 4) {
            const int grid_y = (q_cnt + 7) / 8;
            if (use_persist_score) {
                const int persist_gx = std::min(
                    num_k_tiles, std::max(1, (3 * kSm120DefaultSms) / std::max(1, grid_y)));
                const dim3 score_grid(static_cast<unsigned int>(persist_gx),
                                      static_cast<unsigned int>(grid_y));
                if (use_reuse_k) {
                    launch_mla_pdl(
                        hy41_indexpool_score_tc_8q_persist_kernel<false, true>, score_grid, dim3(128), 0, stream,
                        q_idx, k_groups, static_cast<const int32_t*>(nullptr), gpp_dm, 1,
                        static_cast<const int32_t*>(nullptr),
                        head_weights, query_positions, scores_buf,
                        q_off, q_cnt, num_groups, grp_dm, prior_group_budget);
                } else {
                    launch_mla_pdl(
                        hy41_indexpool_score_tc_8q_persist_kernel<false, false>, score_grid, dim3(128), 0, stream,
                        q_idx, k_groups, static_cast<const int32_t*>(nullptr), gpp_dm, 1,
                        static_cast<const int32_t*>(nullptr),
                        head_weights, query_positions, scores_buf,
                        q_off, q_cnt, num_groups, grp_dm, prior_group_budget);
                }
            } else {
                const dim3 score_grid(static_cast<unsigned int>(num_k_tiles),
                                      static_cast<unsigned int>(grid_y));
                if (use_reuse_k) {
                    launch_mla_pdl(
                        hy41_indexpool_score_tc_8q_kernel<false, true>, score_grid, dim3(128), 0, stream,
                        q_idx, k_groups, static_cast<const int32_t*>(nullptr), gpp_dm, 1,
                        static_cast<const int32_t*>(nullptr),
                        head_weights, query_positions, scores_buf,
                        q_off, q_cnt, num_groups, grp_dm, prior_group_budget);
                } else {
                    launch_mla_pdl(
                        hy41_indexpool_score_tc_8q_kernel<false, false>, score_grid, dim3(128), 0, stream,
                        q_idx, k_groups, static_cast<const int32_t*>(nullptr), gpp_dm, 1,
                        static_cast<const int32_t*>(nullptr),
                        head_weights, query_positions, scores_buf,
                        q_off, q_cnt, num_groups, grp_dm, prior_group_budget);
                }
            }
        } else {
            const dim3 score_grid(static_cast<unsigned int>((num_groups + 63) / 64),
                                  static_cast<unsigned int>(q_cnt));
            if (use_reuse_k) {
                launch_mla_pdl(
                    hy41_indexpool_score_tc_1q_kernel<false, false, true>, score_grid, dim3(128), 0, stream,
                    q_idx, k_groups, static_cast<const int32_t*>(nullptr), 0, gpp_dm, 1,
                    static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), 1,
                    head_weights, query_positions, scores_buf,
                    q_off, q_cnt, num_groups, grp_dm, prior_group_budget);
            } else {
                launch_mla_pdl(
                    hy41_indexpool_score_tc_1q_kernel<false, false, false>, score_grid, dim3(128), 0, stream,
                    q_idx, k_groups, static_cast<const int32_t*>(nullptr), 0, gpp_dm, 1,
                    static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), 1,
                    head_weights, query_positions, scores_buf,
                    q_off, q_cnt, num_groups, grp_dm, prior_group_budget);
            }
        }
        if (timing_hooks != nullptr && timing_hooks->on_score_end != nullptr) {
            timing_hooks->on_score_end(timing_hooks->user_data, stream);
        }
        if (timing_hooks != nullptr && timing_hooks->on_select_begin != nullptr) {
            timing_hooks->on_select_begin(timing_hooks->user_data, stream);
        }
        if (use_fast_topk && num_groups > 4096 && num_groups <= 16384) {
            launch_mla_pdl(
                hy41_indexpool_topk_expand_1024_kernel<false, 0>,
                dim3(static_cast<unsigned int>(q_cnt)), dim3(1024), 0, stream,
                static_cast<const float*>(scores_buf),
                static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), 1,
                query_positions, out_indices,
                q_off, q_cnt, num_groups, grp_dm, group_size, topk_tokens, prior_group_budget);
        } else if (use_fast_topk && num_groups > 16384 && num_groups <= 40960) {
            constexpr size_t kTailSmemBytes = 20480u * sizeof(uint32_t);
            hy41_ensure_max_dynamic_smem<hy41_indexpool_topk_expand_1024_kernel<false, 1>>(
                kTailSmemBytes);
            launch_mla_pdl(
                hy41_indexpool_topk_expand_1024_kernel<false, 1>,
                dim3(static_cast<unsigned int>(q_cnt)), dim3(1024), kTailSmemBytes, stream,
                static_cast<const float*>(scores_buf),
                static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), 1,
                query_positions, out_indices,
                q_off, q_cnt, num_groups, grp_dm, group_size, topk_tokens, prior_group_budget);
        } else if (use_fast_topk && num_groups > 40960) {
            launch_mla_pdl(
                hy41_indexpool_topk_expand_1024_kernel<false, 2>,
                dim3(static_cast<unsigned int>(q_cnt)), dim3(1024), 0, stream,
                static_cast<const float*>(scores_buf),
                static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), 1,
                query_positions, out_indices,
                q_off, q_cnt, num_groups, grp_dm, group_size, topk_tokens, prior_group_budget);
        } else {
            launch_mla_pdl(
                hy41_indexpool_topk_expand_kernel<false>, dim3(static_cast<unsigned int>(q_cnt)), dim3(256), 0, stream,
                static_cast<const float*>(scores_buf),
                static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), 1,
                query_positions, out_indices,
                q_off, q_cnt, num_groups, grp_dm, group_size, topk_tokens, prior_group_budget);
        }
        if (timing_hooks != nullptr && timing_hooks->on_select_end != nullptr) {
            timing_hooks->on_select_end(timing_hooks->user_data, stream);
        }
    }
    if (out_rounds != nullptr) *out_rounds = rounds;
}

void launch_hy41_indexpool_batched(
    const BF16* q_idx,
    const Hy41PagedIndexPoolDeviceView& k_pool,
    const float* head_weights,
    const int32_t* query_positions,
    int32_t* out_indices,
    void* scores_workspace,
    size_t scores_workspace_bytes,
    int num_queries,
    int group_size,
    int topk_tokens,
    cudaStream_t stream,
    const Hy41IndexPoolTimingHooks* timing_hooks,
    size_t* out_rounds) {
    if (out_rounds != nullptr) *out_rounds = 0u;
    if (num_queries == 0) return;
    if (q_idx == nullptr || head_weights == nullptr || query_positions == nullptr ||
        out_indices == nullptr || num_queries < 0 || group_size <= 0 ||
        topk_tokens < group_size || (topk_tokens % group_size) != 0 ||
        k_pool.max_groups_bound < 0) {
        throw std::invalid_argument("launch_hy41_indexpool_batched: invalid arguments");
    }
    const int prior_group_budget = (topk_tokens - group_size) / group_size;
    const HostFastDivMod grp_dm = HostFastDivMod::make(group_size);
    const int max_groups = k_pool.max_groups_bound;

    if (max_groups <= prior_group_budget) {
        if (timing_hooks != nullptr && timing_hooks->on_select_begin != nullptr) {
            timing_hooks->on_select_begin(timing_hooks->user_data, stream);
        }
        hy41_indexpool_topk_expand_kernel<true><<<num_queries, 256, 0, stream>>>(
            nullptr, k_pool.dev_num_groups, k_pool.query_to_seq, k_pool.num_seqs,
            query_positions, out_indices,
            0, num_queries, max_groups, grp_dm, group_size, topk_tokens, prior_group_budget);
        Q4_CHECK_CUDA_LAUNCH();
        if (timing_hooks != nullptr && timing_hooks->on_select_end != nullptr) {
            timing_hooks->on_select_end(timing_hooks->user_data, stream);
        }
        return;
    }

    if (k_pool.paged_group_keys == nullptr) {
        throw std::invalid_argument("launch_hy41_indexpool_batched: null paged_group_keys");
    }
    const bool is_paged = (k_pool.page_tables != nullptr && k_pool.groups_per_page > 0);
    const int gpp = is_paged ? k_pool.groups_per_page : 1;
    const HostFastDivMod gpp_dm = HostFastDivMod::make(gpp);

    const size_t row_bytes = static_cast<size_t>(max_groups) * sizeof(float);
    if (scores_workspace == nullptr || scores_workspace_bytes < row_bytes) {
        throw std::invalid_argument(
            "launch_hy41_indexpool_batched: scores_workspace must hold at least max_groups_bound floats");
    }
    const int max_q_chunk = static_cast<int>(
        std::min<size_t>(static_cast<size_t>(num_queries), scores_workspace_bytes / row_bytes));
    float* scores_buf = static_cast<float*>(scores_workspace);
    size_t rounds = 0u;

    const bool use_persist_score = hy41_env_flag_enabled("Q4_HY41_INDEXPOOL_PERSIST_SCORE", true);
    const bool use_reuse_k = hy41_env_flag_enabled("Q4_HY41_INDEXPOOL_SCORE_REUSE_K", true);
    const bool use_fast_topk = hy41_env_flag_enabled("Q4_HY41_INDEXPOOL_FAST_TOPK", true);
    const int num_k_tiles = (max_groups + 31) / 32;

    for (int q_off = 0; q_off < num_queries; q_off += max_q_chunk) {
        ++rounds;
        const int q_cnt = std::min(max_q_chunk, num_queries - q_off);
        if (timing_hooks != nullptr && timing_hooks->on_score_begin != nullptr) {
            timing_hooks->on_score_begin(timing_hooks->user_data, stream);
        }
        if (k_pool.num_seqs == 1 && q_cnt >= 4) {
            const int grid_y = (q_cnt + 7) / 8;
            if (use_persist_score) {
                const int persist_gx = std::min(
                    num_k_tiles, std::max(1, (3 * kSm120DefaultSms) / std::max(1, grid_y)));
                const dim3 score_grid(static_cast<unsigned int>(persist_gx),
                                      static_cast<unsigned int>(grid_y));
                if (is_paged) {
                    if (use_reuse_k) {
                        launch_mla_pdl(
                            hy41_indexpool_score_tc_8q_persist_kernel<true, true>, score_grid, dim3(128), 0, stream,
                            q_idx, k_pool.paged_group_keys, k_pool.page_tables, gpp_dm, gpp,
                            k_pool.dev_num_groups, head_weights, query_positions, scores_buf,
                            q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                    } else {
                        launch_mla_pdl(
                            hy41_indexpool_score_tc_8q_persist_kernel<true, false>, score_grid, dim3(128), 0, stream,
                            q_idx, k_pool.paged_group_keys, k_pool.page_tables, gpp_dm, gpp,
                            k_pool.dev_num_groups, head_weights, query_positions, scores_buf,
                            q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                    }
                } else {
                    if (use_reuse_k) {
                        launch_mla_pdl(
                            hy41_indexpool_score_tc_8q_persist_kernel<false, true>, score_grid, dim3(128), 0, stream,
                            q_idx, k_pool.paged_group_keys, static_cast<const int32_t*>(nullptr), gpp_dm, 1,
                            k_pool.dev_num_groups, head_weights, query_positions, scores_buf,
                            q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                    } else {
                        launch_mla_pdl(
                            hy41_indexpool_score_tc_8q_persist_kernel<false, false>, score_grid, dim3(128), 0, stream,
                            q_idx, k_pool.paged_group_keys, static_cast<const int32_t*>(nullptr), gpp_dm, 1,
                            k_pool.dev_num_groups, head_weights, query_positions, scores_buf,
                            q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                    }
                }
            } else {
                const dim3 score_grid(static_cast<unsigned int>(num_k_tiles),
                                      static_cast<unsigned int>(grid_y));
                if (is_paged) {
                    if (use_reuse_k) {
                        launch_mla_pdl(
                            hy41_indexpool_score_tc_8q_kernel<true, true>, score_grid, dim3(128), 0, stream,
                            q_idx, k_pool.paged_group_keys, k_pool.page_tables, gpp_dm, gpp,
                            k_pool.dev_num_groups, head_weights, query_positions, scores_buf,
                            q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                    } else {
                        launch_mla_pdl(
                            hy41_indexpool_score_tc_8q_kernel<true, false>, score_grid, dim3(128), 0, stream,
                            q_idx, k_pool.paged_group_keys, k_pool.page_tables, gpp_dm, gpp,
                            k_pool.dev_num_groups, head_weights, query_positions, scores_buf,
                            q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                    }
                } else {
                    if (use_reuse_k) {
                        launch_mla_pdl(
                            hy41_indexpool_score_tc_8q_kernel<false, true>, score_grid, dim3(128), 0, stream,
                            q_idx, k_pool.paged_group_keys, static_cast<const int32_t*>(nullptr), gpp_dm, 1,
                            k_pool.dev_num_groups, head_weights, query_positions, scores_buf,
                            q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                    } else {
                        launch_mla_pdl(
                            hy41_indexpool_score_tc_8q_kernel<false, false>, score_grid, dim3(128), 0, stream,
                            q_idx, k_pool.paged_group_keys, static_cast<const int32_t*>(nullptr), gpp_dm, 1,
                            k_pool.dev_num_groups, head_weights, query_positions, scores_buf,
                            q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                    }
                }
            }
        } else {
            const dim3 score_grid(static_cast<unsigned int>((max_groups + 63) / 64),
                                  static_cast<unsigned int>(q_cnt));
            if (is_paged) {
                if (use_reuse_k) {
                    launch_mla_pdl(
                        hy41_indexpool_score_tc_1q_kernel<true, true, true>, score_grid, dim3(128), 0, stream,
                        q_idx, k_pool.paged_group_keys, k_pool.page_tables, k_pool.max_pages_per_seq,
                        gpp_dm, gpp, k_pool.dev_num_groups, k_pool.query_to_seq, k_pool.num_seqs,
                        head_weights, query_positions, scores_buf,
                        q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                } else {
                    launch_mla_pdl(
                        hy41_indexpool_score_tc_1q_kernel<true, true, false>, score_grid, dim3(128), 0, stream,
                        q_idx, k_pool.paged_group_keys, k_pool.page_tables, k_pool.max_pages_per_seq,
                        gpp_dm, gpp, k_pool.dev_num_groups, k_pool.query_to_seq, k_pool.num_seqs,
                        head_weights, query_positions, scores_buf,
                        q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                }
            } else {
                if (use_reuse_k) {
                    launch_mla_pdl(
                        hy41_indexpool_score_tc_1q_kernel<false, true, true>, score_grid, dim3(128), 0, stream,
                        q_idx, k_pool.paged_group_keys, static_cast<const int32_t*>(nullptr), 0,
                        gpp_dm, 1, k_pool.dev_num_groups, k_pool.query_to_seq, k_pool.num_seqs,
                        head_weights, query_positions, scores_buf,
                        q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                } else {
                    launch_mla_pdl(
                        hy41_indexpool_score_tc_1q_kernel<false, true, false>, score_grid, dim3(128), 0, stream,
                        q_idx, k_pool.paged_group_keys, static_cast<const int32_t*>(nullptr), 0,
                        gpp_dm, 1, k_pool.dev_num_groups, k_pool.query_to_seq, k_pool.num_seqs,
                        head_weights, query_positions, scores_buf,
                        q_off, q_cnt, max_groups, grp_dm, prior_group_budget);
                }
            }
        }
        if (timing_hooks != nullptr && timing_hooks->on_score_end != nullptr) {
            timing_hooks->on_score_end(timing_hooks->user_data, stream);
        }
        if (timing_hooks != nullptr && timing_hooks->on_select_begin != nullptr) {
            timing_hooks->on_select_begin(timing_hooks->user_data, stream);
        }
        if (use_fast_topk && max_groups > 4096 && max_groups <= 16384) {
            launch_mla_pdl(
                hy41_indexpool_topk_expand_1024_kernel<true, 0>,
                dim3(static_cast<unsigned int>(q_cnt)), dim3(1024), 0, stream,
                static_cast<const float*>(scores_buf),
                k_pool.dev_num_groups, k_pool.query_to_seq, k_pool.num_seqs,
                query_positions, out_indices,
                q_off, q_cnt, max_groups, grp_dm, group_size, topk_tokens, prior_group_budget);
        } else if (use_fast_topk && max_groups > 16384 && max_groups <= 40960) {
            constexpr size_t kTailSmemBytes = 20480u * sizeof(uint32_t);
            hy41_ensure_max_dynamic_smem<hy41_indexpool_topk_expand_1024_kernel<true, 1>>(
                kTailSmemBytes);
            launch_mla_pdl(
                hy41_indexpool_topk_expand_1024_kernel<true, 1>,
                dim3(static_cast<unsigned int>(q_cnt)), dim3(1024), kTailSmemBytes, stream,
                static_cast<const float*>(scores_buf),
                k_pool.dev_num_groups, k_pool.query_to_seq, k_pool.num_seqs,
                query_positions, out_indices,
                q_off, q_cnt, max_groups, grp_dm, group_size, topk_tokens, prior_group_budget);
        } else if (use_fast_topk && max_groups > 40960) {
            launch_mla_pdl(
                hy41_indexpool_topk_expand_1024_kernel<true, 2>,
                dim3(static_cast<unsigned int>(q_cnt)), dim3(1024), 0, stream,
                static_cast<const float*>(scores_buf),
                k_pool.dev_num_groups, k_pool.query_to_seq, k_pool.num_seqs,
                query_positions, out_indices,
                q_off, q_cnt, max_groups, grp_dm, group_size, topk_tokens, prior_group_budget);
        } else {
            launch_mla_pdl(
                hy41_indexpool_topk_expand_kernel<true>, dim3(static_cast<unsigned int>(q_cnt)), dim3(256), 0, stream,
                static_cast<const float*>(scores_buf),
                k_pool.dev_num_groups, k_pool.query_to_seq, k_pool.num_seqs,
                query_positions, out_indices,
                q_off, q_cnt, max_groups, grp_dm, group_size, topk_tokens, prior_group_budget);
        }
        if (timing_hooks != nullptr && timing_hooks->on_select_end != nullptr) {
            timing_hooks->on_select_end(timing_hooks->user_data, stream);
        }
    }
    if (out_rounds != nullptr) *out_rounds = rounds;
}

void launch_hy41_mla_absorb_q(
    const BF16* q,
    const BF16* kv_b_proj,
    BF16* q_absorbed,
    int num_queries,
    int num_heads,
    cudaStream_t stream) {
    if (num_queries == 0) return;
    if (q == nullptr || kv_b_proj == nullptr || q_absorbed == nullptr ||
        num_queries < 0 || num_heads <= 0) {
        throw std::invalid_argument("launch_hy41_mla_absorb_q: invalid arguments");
    }
    if (num_queries == 1) {
        const dim3 grid(8u, static_cast<unsigned int>(num_heads));
        hy41_mla_absorb_q_gemv_kernel<1><<<grid, 128, 0, stream>>>(q, kv_b_proj, q_absorbed, num_heads);
    } else if (num_queries == 2) {
        const dim3 grid(8u, static_cast<unsigned int>(num_heads));
        hy41_mla_absorb_q_gemv_kernel<2><<<grid, 128, 0, stream>>>(q, kv_b_proj, q_absorbed, num_heads);
    } else if (num_queries == 3) {
        const dim3 grid(8u, static_cast<unsigned int>(num_heads));
        hy41_mla_absorb_q_gemv_kernel<3><<<grid, 128, 0, stream>>>(q, kv_b_proj, q_absorbed, num_heads);
    } else {
        const dim3 grid(8u, static_cast<unsigned int>((num_queries + 15) / 16),
                        static_cast<unsigned int>(num_heads));
        hy41_mla_absorb_q_tc_kernel<<<grid, 128, 0, stream>>>(
            q, kv_b_proj, q_absorbed, num_queries, num_heads);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hy41_mla_absorb_q_gemm(
    cublasHandle_t blas,
    const BF16* q,
    const BF16* kv_b_proj,
    BF16* q_absorbed,
    int num_queries,
    int num_heads,
    cudaStream_t stream) {
    if (num_queries == 0) return;
    if (q == nullptr || kv_b_proj == nullptr || q_absorbed == nullptr ||
        num_queries < 0 || num_heads <= 0) {
        throw std::invalid_argument("launch_hy41_mla_absorb_q_gemm: invalid arguments");
    }
    if (blas == nullptr || num_queries <= 64) {
        launch_hy41_mla_absorb_q(q, kv_b_proj, q_absorbed, num_queries, num_heads, stream);
        return;
    }
    // Column-major: C_h[512, T] = W_UK_h[512, 192] @ Q_h[192, T], strict FP32 accum (ZERO TF32).
    check_cublas(cublasSetStream(blas, stream), "cublasSetStream(absorb_q)");
    const float alpha = 1.0f;
    const float beta = 0.0f;
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);    // 512
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kQk = static_cast<int>(Hy41Config::kQkHeadDim);       // 256
    check_cublas(
        cublasGemmStridedBatchedEx(
            blas,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            kLora,
            num_queries,
            kNope,
            &alpha,
            kv_b_proj,
            CUDA_R_16BF,
            kLora,
            static_cast<long long>(kMlaKvBProjHeadStride) * kLora,
            q,
            CUDA_R_16BF,
            num_heads * kQk,
            static_cast<long long>(kQk),
            &beta,
            q_absorbed,
            CUDA_R_16BF,
            num_heads * kLora,
            static_cast<long long>(kLora),
            num_heads,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT),
        "cublasGemmStridedBatchedEx(absorb_q)");
}

namespace {

template <typename OutT>
void launch_hy41_mla_chunked_sparse_prefill_impl(
    const BF16* q_absorbed,
    const BF16* q_rope_buf,
    int q_rope_stride,
    int q_rope_offset,
    const Hy41KvCacheDeviceView& kv_cache,
    const int32_t* query_positions,
    int swa_window_size,
    const int32_t* sparse_indices,
    int num_sparse_indices,
    bool broadcast_sparse_indices,
    const float* sinks_f32,
    const BF16* sinks_bf16,
    OutT* o_latent,
    int num_queries,
    int num_heads,
    float softmax_scale,
    cudaStream_t stream,
    const char* fn_name) {
    if (num_queries == 0) return;
    if (q_absorbed == nullptr || q_rope_buf == nullptr || o_latent == nullptr ||
        num_queries < 0 || num_heads <= 0 || q_rope_offset < 0 ||
        q_rope_offset + static_cast<int>(Hy41Config::kQkRopeHeadDim) > q_rope_stride ||
        kv_cache.num_tokens < 0) {
        throw std::invalid_argument(std::string(fn_name) + ": invalid arguments");
    }
    const bool is_fp8 = (kv_cache.dtype == Hy41KvDtype::Fp8);
    if (!is_fp8 && kv_cache.num_tokens > 0 && kv_cache.kv_bf16 == nullptr) {
        throw std::invalid_argument(std::string(fn_name) + ": null kv_bf16");
    }
    if (is_fp8 && kv_cache.num_tokens > 0 &&
        (kv_cache.latent_fp8 == nullptr || kv_cache.latent_scales == nullptr ||
         kv_cache.k_rope_bf16 == nullptr)) {
        throw std::invalid_argument(std::string(fn_name) + ": null FP8 KV buffers");
    }
    const int bcast_flag = broadcast_sparse_indices ? 1 : 0;
    const HostFastDivMod page_dm =
        HostFastDivMod::make(kv_cache.page_size > 0 ? kv_cache.page_size : 1);
    // Require enough queries to saturate all SMs when pairing two queries per CTA
    // (default 256 -> >= 128 CTAs per 32-head group; overridable via Q4_HY41_MLA_2Q_MIN_Q).
    const int min_2q_queries = std::max(2, hy41_env_int("Q4_HY41_MLA_2Q_MIN_Q", 256));
    const bool use_2q_union =
        hy41_env_flag_enabled("Q4_HY41_MLA_2Q_UNION", true) &&
        num_queries >= min_2q_queries &&
        sparse_indices != nullptr &&
        num_sparse_indices > 0 &&
        num_sparse_indices <= 2048 &&
        kv_cache.num_tokens > 0 &&
        kv_cache.num_tokens <= 0x0FFFFFFF;

    if (use_2q_union) {
        constexpr size_t kSmem2qBytes = sizeof(Hy41FlashMla2qSmem);
        const dim3 grid2q(static_cast<unsigned int>((num_heads + 31) / 32),
                          static_cast<unsigned int>((num_queries + 1) / 2));
        if (!is_fp8) {
            hy41_ensure_max_dynamic_smem<hy41_flash_mla_prefill_tc32_2q_kernel<false, OutT>>(kSmem2qBytes);
            hy41_flash_mla_prefill_tc32_2q_kernel<false, OutT><<<grid2q, 256, kSmem2qBytes, stream>>>(
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                kv_cache.num_tokens, kv_cache.kv_bf16, nullptr, nullptr, nullptr,
                kv_cache.page_table, page_dm, kv_cache.page_size,
                query_positions, sparse_indices, num_sparse_indices, bcast_flag,
                sinks_f32, sinks_bf16, o_latent, num_queries, num_heads, softmax_scale);
        } else {
            hy41_ensure_max_dynamic_smem<hy41_flash_mla_prefill_tc32_2q_kernel<true, OutT>>(kSmem2qBytes);
            hy41_flash_mla_prefill_tc32_2q_kernel<true, OutT><<<grid2q, 256, kSmem2qBytes, stream>>>(
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                kv_cache.num_tokens, nullptr,
                kv_cache.latent_fp8, kv_cache.latent_scales, kv_cache.k_rope_bf16,
                kv_cache.page_table, page_dm, kv_cache.page_size,
                query_positions, sparse_indices, num_sparse_indices, bcast_flag,
                sinks_f32, sinks_bf16, o_latent, num_queries, num_heads, softmax_scale);
        }
        Q4_CHECK_CUDA_LAUNCH();
        return;
    }

    const dim3 grid(static_cast<unsigned int>((num_heads + 31) / 32),
                    static_cast<unsigned int>(num_queries));
    if (!is_fp8) {
        hy41_flash_mla_prefill_tc32_kernel<false, false, OutT><<<grid, 256, 0, stream>>>(
            q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
            kv_cache.num_tokens, kv_cache.kv_bf16, nullptr, nullptr, nullptr,
            kv_cache.page_table, 0, page_dm, kv_cache.page_size,
            nullptr, nullptr, nullptr, 1,
            query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
            sinks_f32, sinks_bf16, o_latent, num_queries, num_heads, softmax_scale);
    } else {
        hy41_flash_mla_prefill_tc32_kernel<true, false, OutT><<<grid, 256, 0, stream>>>(
            q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
            kv_cache.num_tokens, nullptr,
            kv_cache.latent_fp8, kv_cache.latent_scales, kv_cache.k_rope_bf16,
            kv_cache.page_table, 0, page_dm, kv_cache.page_size,
            nullptr, nullptr, nullptr, 1,
            query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
            sinks_f32, sinks_bf16, o_latent, num_queries, num_heads, softmax_scale);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

} // namespace

void launch_hy41_mla_chunked_sparse_prefill(
    const BF16* q_absorbed,
    const BF16* q_rope_buf,
    int q_rope_stride,
    int q_rope_offset,
    const Hy41KvCacheDeviceView& kv_cache,
    const int32_t* query_positions,
    int swa_window_size,
    const int32_t* sparse_indices,
    int num_sparse_indices,
    bool broadcast_sparse_indices,
    const float* sinks_f32,
    const BF16* sinks_bf16,
    float* o_latent,
    int num_queries,
    int num_heads,
    float softmax_scale,
    cudaStream_t stream) {
    launch_hy41_mla_chunked_sparse_prefill_impl<float>(
        q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
        kv_cache, query_positions, swa_window_size,
        sparse_indices, num_sparse_indices, broadcast_sparse_indices,
        sinks_f32, sinks_bf16, o_latent,
        num_queries, num_heads, softmax_scale, stream,
        "launch_hy41_mla_chunked_sparse_prefill");
}

void launch_hy41_mla_chunked_sparse_prefill_bf16(
    const BF16* q_absorbed,
    const BF16* q_rope_buf,
    int q_rope_stride,
    int q_rope_offset,
    const Hy41KvCacheDeviceView& kv_cache,
    const int32_t* query_positions,
    int swa_window_size,
    const int32_t* sparse_indices,
    int num_sparse_indices,
    bool broadcast_sparse_indices,
    const float* sinks_f32,
    const BF16* sinks_bf16,
    BF16* o_latent_bf16,
    int num_queries,
    int num_heads,
    float softmax_scale,
    cudaStream_t stream) {
    launch_hy41_mla_chunked_sparse_prefill_impl<BF16>(
        q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
        kv_cache, query_positions, swa_window_size,
        sparse_indices, num_sparse_indices, broadcast_sparse_indices,
        sinks_f32, sinks_bf16, o_latent_bf16,
        num_queries, num_heads, softmax_scale, stream,
        "launch_hy41_mla_chunked_sparse_prefill_bf16");
}

void launch_hy41_mla_absorbed_decode(
    const BF16* q_absorbed,
    const BF16* q_rope_buf,
    int q_rope_stride,
    int q_rope_offset,
    const Hy41KvCacheDeviceView& kv_cache,
    const int32_t* query_positions,
    int swa_window_size,
    const int32_t* sparse_indices,
    int num_sparse_indices,
    bool broadcast_sparse_indices,
    const BF16* extra_kv_bf16,
    int extra_kv_len,
    const float* sinks_f32,
    const BF16* sinks_bf16,
    float* o_latent,
    int num_queries,
    int num_heads,
    float softmax_scale,
    cudaStream_t stream) {
    if (num_queries == 0) return;
    if (q_absorbed == nullptr || q_rope_buf == nullptr || o_latent == nullptr ||
        num_queries < 0 || num_heads <= 0 || q_rope_offset < 0 ||
        q_rope_offset + static_cast<int>(Hy41Config::kQkRopeHeadDim) > q_rope_stride ||
        kv_cache.num_tokens < 0 || extra_kv_len < 0 ||
        (extra_kv_len > 0 && extra_kv_bf16 == nullptr)) {
        throw std::invalid_argument("launch_hy41_mla_absorbed_decode: invalid arguments");
    }
    const bool is_fp8 = (kv_cache.dtype == Hy41KvDtype::Fp8);
    if (!is_fp8 && kv_cache.num_tokens > 0 && kv_cache.kv_bf16 == nullptr) {
        throw std::invalid_argument("launch_hy41_mla_absorbed_decode: null kv_bf16");
    }
    if (is_fp8 && kv_cache.num_tokens > 0 &&
        (kv_cache.latent_fp8 == nullptr || kv_cache.latent_scales == nullptr ||
         kv_cache.k_rope_bf16 == nullptr)) {
        throw std::invalid_argument("launch_hy41_mla_absorbed_decode: null FP8 KV buffers");
    }

    // High-throughput 32-head double-buffered async SM120 TC prefill path for multi-query
    // chunks (e.g. 4K/long-ctx sparse prefill chunks, M >= 16, zero Split-KV combine overhead).
    if (num_queries >= 16 && extra_kv_len == 0 && num_heads >= 32) {
        launch_hy41_mla_chunked_sparse_prefill(
            q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
            kv_cache, query_positions, swa_window_size,
            sparse_indices, num_sparse_indices, broadcast_sparse_indices,
            sinks_f32, sinks_bf16, o_latent, num_queries, num_heads, softmax_scale, stream);
        return;
    }

    const int max_visible =
        (sparse_indices != nullptr && num_sparse_indices > 0)
            ? (num_sparse_indices + extra_kv_len)
            : ((swa_window_size > 0) ? std::min(kv_cache.num_tokens + extra_kv_len, swa_window_size)
                                     : (kv_cache.num_tokens + extra_kv_len));
    float* po = nullptr;
    float* pm = nullptr;
    float* pl = nullptr;
    const int split_k = plan_mla_split_k(
        num_queries, num_heads, max_visible, nullptr, 0u, kSm120DefaultSms, po, pm, pl);

    const int head_groups = (num_heads + 15) / 16;
    const int bcast_flag = broadcast_sparse_indices ? 1 : 0;
    const HostFastDivMod page_dm =
        HostFastDivMod::make(kv_cache.page_size > 0 ? kv_cache.page_size : 1);
    const dim3 grid(static_cast<unsigned int>(head_groups),
                    static_cast<unsigned int>(num_queries),
                    static_cast<unsigned int>(split_k));

    if (split_k > 1) {
        if (!is_fp8) {
            launch_mla_pdl(
                hy41_flash_mla_tc16_stage1_kernel<false, true, false>, grid, dim3(128), 0, stream,
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                kv_cache.num_tokens, kv_cache.kv_bf16,
                static_cast<const uint8_t*>(nullptr), static_cast<const float*>(nullptr),
                static_cast<const BF16*>(nullptr),
                kv_cache.page_table, 0, page_dm, kv_cache.page_size,
                static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
                static_cast<const int32_t*>(nullptr), 1,
                query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
                extra_kv_bf16, extra_kv_len, sinks_f32, sinks_bf16,
                o_latent, po, pm, pl, num_queries, num_heads, split_k, softmax_scale);
        } else {
            launch_mla_pdl(
                hy41_flash_mla_tc16_stage1_kernel<true, true, false>, grid, dim3(128), 0, stream,
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                kv_cache.num_tokens, static_cast<const BF16*>(nullptr),
                kv_cache.latent_fp8, kv_cache.latent_scales, kv_cache.k_rope_bf16,
                kv_cache.page_table, 0, page_dm, kv_cache.page_size,
                static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
                static_cast<const int32_t*>(nullptr), 1,
                query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
                extra_kv_bf16, extra_kv_len, sinks_f32, sinks_bf16,
                o_latent, po, pm, pl, num_queries, num_heads, split_k, softmax_scale);
        }
        const dim3 combine_grid(static_cast<unsigned int>(num_heads),
                                static_cast<unsigned int>(num_queries));
        launch_mla_pdl(
            hy41_flash_mla_splitk_combine_kernel, combine_grid, dim3(128), 0, stream,
            static_cast<const float*>(po), static_cast<const float*>(pm), static_cast<const float*>(pl),
            sinks_f32, sinks_bf16, o_latent, num_queries, num_heads, split_k);
    } else {
        if (!is_fp8) {
            hy41_flash_mla_tc16_stage1_kernel<false, false, false><<<grid, 128, 0, stream>>>(
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                kv_cache.num_tokens, kv_cache.kv_bf16, nullptr, nullptr, nullptr,
                kv_cache.page_table, 0, page_dm, kv_cache.page_size,
                nullptr, nullptr, nullptr, 1,
                query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
                extra_kv_bf16, extra_kv_len, sinks_f32, sinks_bf16,
                o_latent, nullptr, nullptr, nullptr, num_queries, num_heads, 1, softmax_scale);
        } else {
            hy41_flash_mla_tc16_stage1_kernel<true, false, false><<<grid, 128, 0, stream>>>(
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                kv_cache.num_tokens, nullptr,
                kv_cache.latent_fp8, kv_cache.latent_scales, kv_cache.k_rope_bf16,
                kv_cache.page_table, 0, page_dm, kv_cache.page_size,
                nullptr, nullptr, nullptr, 1,
                query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
                extra_kv_bf16, extra_kv_len, sinks_f32, sinks_bf16,
                o_latent, nullptr, nullptr, nullptr, num_queries, num_heads, 1, softmax_scale);
        }
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_hy41_mla_absorbed_decode_batched(
    const BF16* q_absorbed,
    const BF16* q_rope_buf,
    int q_rope_stride,
    int q_rope_offset,
    const Hy41BatchedKvCacheDeviceView& kv_cache,
    const int32_t* query_positions,
    int swa_window_size,
    const int32_t* sparse_indices,
    int num_sparse_indices,
    bool broadcast_sparse_indices,
    const BF16* extra_kv_bf16,
    int extra_kv_len_per_seq,
    const float* sinks_f32,
    const BF16* sinks_bf16,
    float* o_latent,
    int num_queries,
    int num_heads,
    float softmax_scale,
    void* split_workspace,
    size_t split_workspace_bytes,
    cudaStream_t stream,
    int num_sms) {
    if (num_queries == 0) return;
    if (q_absorbed == nullptr || q_rope_buf == nullptr || o_latent == nullptr ||
        kv_cache.dev_seq_lens == nullptr || num_queries < 0 || num_heads <= 0 ||
        q_rope_offset < 0 ||
        q_rope_offset + static_cast<int>(Hy41Config::kQkRopeHeadDim) > q_rope_stride ||
        kv_cache.num_seqs <= 0 || kv_cache.max_seq_len_bound < 0 ||
        extra_kv_len_per_seq < 0 || (extra_kv_len_per_seq > 0 && extra_kv_bf16 == nullptr)) {
        throw std::invalid_argument("launch_hy41_mla_absorbed_decode_batched: invalid arguments");
    }
    const bool is_fp8 = (kv_cache.dtype == Hy41KvDtype::Fp8);
    if (!is_fp8 && kv_cache.max_seq_len_bound > 0 && kv_cache.kv_bf16 == nullptr) {
        throw std::invalid_argument("launch_hy41_mla_absorbed_decode_batched: null kv_bf16");
    }
    if (is_fp8 && kv_cache.max_seq_len_bound > 0 &&
        (kv_cache.latent_fp8 == nullptr || kv_cache.latent_scales == nullptr ||
         kv_cache.k_rope_bf16 == nullptr)) {
        throw std::invalid_argument("launch_hy41_mla_absorbed_decode_batched: null FP8 KV buffers");
    }

    const int bcast_flag = broadcast_sparse_indices ? 1 : 0;
    const HostFastDivMod page_dm =
        HostFastDivMod::make(kv_cache.page_size > 0 ? kv_cache.page_size : 1);

    // High-throughput 32-head double-buffered async SM120 TC path for large batched decode /
    // DFly2 Verify (M >= 16, zero Split-KV combine overhead, 2x less KV L2 traffic).
    if (num_queries >= 16 && extra_kv_len_per_seq == 0 && num_heads >= 32) {
        const dim3 grid32(static_cast<unsigned int>((num_heads + 31) / 32),
                          static_cast<unsigned int>(num_queries));
        if (!is_fp8) {
            hy41_flash_mla_prefill_tc32_kernel<false, true><<<grid32, 256, 0, stream>>>(
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                0, kv_cache.kv_bf16, nullptr, nullptr, nullptr,
                kv_cache.page_tables, kv_cache.max_pages_per_seq, page_dm, kv_cache.page_size,
                kv_cache.dev_seq_lens, kv_cache.query_to_seq, kv_cache.seq_page_table_rows, kv_cache.num_seqs,
                query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
                sinks_f32, sinks_bf16, o_latent, num_queries, num_heads, softmax_scale);
        } else {
            hy41_flash_mla_prefill_tc32_kernel<true, true><<<grid32, 256, 0, stream>>>(
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                0, nullptr,
                kv_cache.latent_fp8, kv_cache.latent_scales, kv_cache.k_rope_bf16,
                kv_cache.page_tables, kv_cache.max_pages_per_seq, page_dm, kv_cache.page_size,
                kv_cache.dev_seq_lens, kv_cache.query_to_seq, kv_cache.seq_page_table_rows, kv_cache.num_seqs,
                query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
                sinks_f32, sinks_bf16, o_latent, num_queries, num_heads, softmax_scale);
        }
        Q4_CHECK_CUDA_LAUNCH();
        return;
    }

    const int max_visible =
        (sparse_indices != nullptr && num_sparse_indices > 0)
            ? (num_sparse_indices + extra_kv_len_per_seq)
            : ((swa_window_size > 0)
                   ? std::min(kv_cache.max_seq_len_bound + extra_kv_len_per_seq, swa_window_size)
                   : (kv_cache.max_seq_len_bound + extra_kv_len_per_seq));
    float* po = nullptr;
    float* pm = nullptr;
    float* pl = nullptr;
    const int split_k = plan_mla_split_k(
        num_queries, num_heads, max_visible, split_workspace, split_workspace_bytes,
        num_sms, po, pm, pl);

    const int head_groups = (num_heads + 15) / 16;
    const dim3 grid(static_cast<unsigned int>(head_groups),
                    static_cast<unsigned int>(num_queries),
                    static_cast<unsigned int>(split_k));

    if (split_k > 1) {
        if (!is_fp8) {
            launch_mla_pdl(
                hy41_flash_mla_tc16_stage1_kernel<false, true, true>, grid, dim3(128), 0, stream,
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                0, kv_cache.kv_bf16,
                static_cast<const uint8_t*>(nullptr), static_cast<const float*>(nullptr),
                static_cast<const BF16*>(nullptr),
                kv_cache.page_tables, kv_cache.max_pages_per_seq, page_dm, kv_cache.page_size,
                kv_cache.dev_seq_lens, kv_cache.query_to_seq, kv_cache.seq_page_table_rows, kv_cache.num_seqs,
                query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
                extra_kv_bf16, extra_kv_len_per_seq, sinks_f32, sinks_bf16,
                o_latent, po, pm, pl, num_queries, num_heads, split_k, softmax_scale);
        } else {
            launch_mla_pdl(
                hy41_flash_mla_tc16_stage1_kernel<true, true, true>, grid, dim3(128), 0, stream,
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                0, static_cast<const BF16*>(nullptr),
                kv_cache.latent_fp8, kv_cache.latent_scales, kv_cache.k_rope_bf16,
                kv_cache.page_tables, kv_cache.max_pages_per_seq, page_dm, kv_cache.page_size,
                kv_cache.dev_seq_lens, kv_cache.query_to_seq, kv_cache.seq_page_table_rows, kv_cache.num_seqs,
                query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
                extra_kv_bf16, extra_kv_len_per_seq, sinks_f32, sinks_bf16,
                o_latent, po, pm, pl, num_queries, num_heads, split_k, softmax_scale);
        }
        const dim3 combine_grid(static_cast<unsigned int>(num_heads),
                                static_cast<unsigned int>(num_queries));
        launch_mla_pdl(
            hy41_flash_mla_splitk_combine_kernel, combine_grid, dim3(128), 0, stream,
            static_cast<const float*>(po), static_cast<const float*>(pm), static_cast<const float*>(pl),
            sinks_f32, sinks_bf16, o_latent, num_queries, num_heads, split_k);
    } else {
        if (!is_fp8) {
            hy41_flash_mla_tc16_stage1_kernel<false, false, true><<<grid, 128, 0, stream>>>(
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                0, kv_cache.kv_bf16, nullptr, nullptr, nullptr,
                kv_cache.page_tables, kv_cache.max_pages_per_seq, page_dm, kv_cache.page_size,
                kv_cache.dev_seq_lens, kv_cache.query_to_seq, kv_cache.seq_page_table_rows, kv_cache.num_seqs,
                query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
                extra_kv_bf16, extra_kv_len_per_seq, sinks_f32, sinks_bf16,
                o_latent, nullptr, nullptr, nullptr, num_queries, num_heads, 1, softmax_scale);
        } else {
            hy41_flash_mla_tc16_stage1_kernel<true, false, true><<<grid, 128, 0, stream>>>(
                q_absorbed, q_rope_buf, q_rope_stride, q_rope_offset,
                0, nullptr,
                kv_cache.latent_fp8, kv_cache.latent_scales, kv_cache.k_rope_bf16,
                kv_cache.page_tables, kv_cache.max_pages_per_seq, page_dm, kv_cache.page_size,
                kv_cache.dev_seq_lens, kv_cache.query_to_seq, kv_cache.seq_page_table_rows, kv_cache.num_seqs,
                query_positions, swa_window_size, sparse_indices, num_sparse_indices, bcast_flag,
                extra_kv_bf16, extra_kv_len_per_seq, sinks_f32, sinks_bf16,
                o_latent, nullptr, nullptr, nullptr, num_queries, num_heads, 1, softmax_scale);
        }
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_hy41_mla_unabsorb_v_gated(
    const float* o_latent,
    const BF16* kv_b_proj,
    const BF16* gate,
    BF16* out,
    int num_queries,
    int num_heads,
    cudaStream_t stream) {
    if (num_queries == 0) return;
    if (o_latent == nullptr || kv_b_proj == nullptr || out == nullptr ||
        num_queries < 0 || num_heads <= 0) {
        throw std::invalid_argument("launch_hy41_mla_unabsorb_v_gated: invalid arguments");
    }
    if (num_queries == 1) {
        const dim3 grid(8u, static_cast<unsigned int>(num_heads));
        hy41_mla_unabsorb_v_gated_gemv_kernel<1, float><<<grid, 256, 0, stream>>>(
            o_latent, kv_b_proj, gate, out, num_heads);
    } else if (num_queries == 2) {
        const dim3 grid(8u, static_cast<unsigned int>(num_heads));
        hy41_mla_unabsorb_v_gated_gemv_kernel<2, float><<<grid, 256, 0, stream>>>(
            o_latent, kv_b_proj, gate, out, num_heads);
    } else if (num_queries == 3) {
        const dim3 grid(8u, static_cast<unsigned int>(num_heads));
        hy41_mla_unabsorb_v_gated_gemv_kernel<3, float><<<grid, 256, 0, stream>>>(
            o_latent, kv_b_proj, gate, out, num_heads);
    } else {
        const dim3 grid(8u, static_cast<unsigned int>((num_queries + 15) / 16),
                        static_cast<unsigned int>(num_heads));
        hy41_mla_unabsorb_v_gated_tc_kernel<float><<<grid, 128, 0, stream>>>(
            o_latent, kv_b_proj, gate, out, num_queries, num_heads);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hy41_mla_unabsorb_v_gated_bf16_gemm(
    cublasHandle_t blas,
    const BF16* o_latent_bf16,
    const BF16* kv_b_proj,
    const BF16* gate,
    BF16* out,
    int num_queries,
    int num_heads,
    cudaStream_t stream) {
    if (num_queries == 0) return;
    if (o_latent_bf16 == nullptr || kv_b_proj == nullptr || out == nullptr ||
        num_queries < 0 || num_heads <= 0) {
        throw std::invalid_argument("launch_hy41_mla_unabsorb_v_gated_bf16_gemm: invalid arguments");
    }
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kV = static_cast<int>(Hy41Config::kVHeadDim);         // 256
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);    // 512

    if (blas == nullptr || num_queries <= 64) {
        if (num_queries == 1) {
            const dim3 grid(8u, static_cast<unsigned int>(num_heads));
            hy41_mla_unabsorb_v_gated_gemv_kernel<1, BF16><<<grid, 256, 0, stream>>>(
                o_latent_bf16, kv_b_proj, gate, out, num_heads);
        } else if (num_queries == 2) {
            const dim3 grid(8u, static_cast<unsigned int>(num_heads));
            hy41_mla_unabsorb_v_gated_gemv_kernel<2, BF16><<<grid, 256, 0, stream>>>(
                o_latent_bf16, kv_b_proj, gate, out, num_heads);
        } else if (num_queries == 3) {
            const dim3 grid(8u, static_cast<unsigned int>(num_heads));
            hy41_mla_unabsorb_v_gated_gemv_kernel<3, BF16><<<grid, 256, 0, stream>>>(
                o_latent_bf16, kv_b_proj, gate, out, num_heads);
        } else {
            const dim3 grid(8u, static_cast<unsigned int>((num_queries + 15) / 16),
                            static_cast<unsigned int>(num_heads));
            hy41_mla_unabsorb_v_gated_tc_kernel<BF16><<<grid, 128, 0, stream>>>(
                o_latent_bf16, kv_b_proj, gate, out, num_queries, num_heads);
        }
        Q4_CHECK_CUDA_LAUNCH();
        return;
    }

    // Column-major: Out_h[256, T] = W_UV_h[256, 512]^T @ O_lat_h[512, T] (strict FP32 accum, ZERO TF32).
    check_cublas(cublasSetStream(blas, stream), "cublasSetStream(unabsorb_v_bf16)");
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_cublas(
        cublasGemmStridedBatchedEx(
            blas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            kV,
            num_queries,
            kLora,
            &alpha,
            kv_b_proj + static_cast<size_t>(kNope) * kLora,
            CUDA_R_16BF,
            kLora,
            static_cast<long long>(kMlaKvBProjHeadStride) * kLora,
            o_latent_bf16,
            CUDA_R_16BF,
            num_heads * kLora,
            static_cast<long long>(kLora),
            &beta,
            out,
            CUDA_R_16BF,
            num_heads * kV,
            static_cast<long long>(kV),
            num_heads,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT),
        "cublasGemmStridedBatchedEx(unabsorb_v_bf16)");

    if (gate != nullptr) {
        const size_t n_vec8 = (static_cast<size_t>(num_queries) * num_heads * kV) >> 3;
        const unsigned int gate_blocks = static_cast<unsigned int>((n_vec8 + 255u) / 256u);
        hy41_apply_gate_inplace_vec8_kernel<<<gate_blocks, 256, 0, stream>>>(out, gate, n_vec8);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_hy41_mla_unabsorb_v_gated_gemm(
    cublasHandle_t blas,
    const float* o_latent,
    const BF16* kv_b_proj,
    const BF16* gate,
    BF16* out,
    void* bf16_workspace,
    size_t bf16_workspace_bytes,
    int num_queries,
    int num_heads,
    cudaStream_t stream) {
    if (num_queries == 0) return;
    if (o_latent == nullptr || kv_b_proj == nullptr || out == nullptr ||
        num_queries < 0 || num_heads <= 0) {
        throw std::invalid_argument("launch_hy41_mla_unabsorb_v_gated_gemm: invalid arguments");
    }
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kV = static_cast<int>(Hy41Config::kVHeadDim);         // 256
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);    // 512
    const size_t need_bytes =
        static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) * kLora * sizeof(BF16);
    if (blas == nullptr || num_queries <= 64 || bf16_workspace == nullptr ||
        bf16_workspace_bytes < need_bytes) {
        launch_hy41_mla_unabsorb_v_gated(o_latent, kv_b_proj, gate, out, num_queries, num_heads, stream);
        return;
    }

    auto* ol_bf16 = static_cast<BF16*>(bf16_workspace);
    const size_t n_vec4 = (static_cast<size_t>(num_queries) * num_heads * kLora) >> 2;
    const unsigned int cast_blocks = static_cast<unsigned int>((n_vec4 + 255u) / 256u);
    hy41_cast_f32_to_bf16_vec4_kernel<<<cast_blocks, 256, 0, stream>>>(o_latent, ol_bf16, n_vec4);
    Q4_CHECK_CUDA_LAUNCH();

    // Column-major: Out_h[256, T] = W_UV_h[256, 512]^T @ O_lat_h[512, T] (strict FP32 accum, ZERO TF32).
    check_cublas(cublasSetStream(blas, stream), "cublasSetStream(unabsorb_v)");
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_cublas(
        cublasGemmStridedBatchedEx(
            blas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            kV,
            num_queries,
            kLora,
            &alpha,
            kv_b_proj + static_cast<size_t>(kNope) * kLora,
            CUDA_R_16BF,
            kLora,
            static_cast<long long>(kMlaKvBProjHeadStride) * kLora,
            ol_bf16,
            CUDA_R_16BF,
            num_heads * kLora,
            static_cast<long long>(kLora),
            &beta,
            out,
            CUDA_R_16BF,
            num_heads * kV,
            static_cast<long long>(kV),
            num_heads,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT),
        "cublasGemmStridedBatchedEx(unabsorb_v)");

    if (gate != nullptr) {
        const size_t n_vec8 = (static_cast<size_t>(num_queries) * num_heads * kV) >> 3;
        const unsigned int gate_blocks = static_cast<unsigned int>((n_vec8 + 255u) / 256u);
        hy41_apply_gate_inplace_vec8_kernel<<<gate_blocks, 256, 0, stream>>>(out, gate, n_vec8);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_hy41_mla_gather_kv_for_expand(
    const Hy41KvCacheDeviceView& kv_cache,
    BF16* c_kv_bf16,
    BF16* k_rope_bf16,
    int kv_len,
    cudaStream_t stream) {
    if (kv_len == 0) return;
    if (c_kv_bf16 == nullptr || k_rope_bf16 == nullptr ||
        kv_len < 0 || kv_len > kv_cache.num_tokens) {
        throw std::invalid_argument("launch_hy41_mla_gather_kv_for_expand: invalid arguments");
    }
    const HostFastDivMod page_dm =
        HostFastDivMod::make(kv_cache.page_size > 0 ? kv_cache.page_size : 1);
    if (kv_cache.dtype == Hy41KvDtype::Bf16) {
        if (kv_cache.kv_bf16 == nullptr) {
            throw std::invalid_argument("launch_hy41_mla_gather_kv_for_expand: null kv_bf16");
        }
        hy41_mla_gather_kv_kernel<false><<<kv_len, 64, 0, stream>>>(
            kv_cache.kv_bf16, nullptr, nullptr, nullptr,
            kv_cache.page_table, page_dm, kv_cache.page_size, c_kv_bf16, k_rope_bf16, 0, kv_len);
    } else {
        if (kv_cache.latent_fp8 == nullptr || kv_cache.latent_scales == nullptr ||
            kv_cache.k_rope_bf16 == nullptr) {
            throw std::invalid_argument("launch_hy41_mla_gather_kv_for_expand: null FP8 KV buffers");
        }
        hy41_mla_gather_kv_kernel<true><<<kv_len, 32, 0, stream>>>(
            nullptr, kv_cache.latent_fp8, kv_cache.latent_scales, kv_cache.k_rope_bf16,
            kv_cache.page_table, page_dm, kv_cache.page_size, c_kv_bf16, k_rope_bf16, 0, kv_len);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hy41_mla_expand_kv_range(
    cublasHandle_t blas,
    const Hy41KvCacheDeviceView& kv_cache,
    const BF16* kv_b_proj,
    BF16* kv_expanded,
    BF16* k_rope_out,
    void* gather_and_gemm_workspace,
    size_t workspace_bytes,
    int kv_start,
    int kv_count,
    int num_heads,
    cudaStream_t stream,
    int num_sms) {
    if (kv_count == 0) return;
    const size_t c_bytes = align_up_bytes(
        static_cast<size_t>(kv_count) * Hy41Config::kKvLoraRank * sizeof(BF16),
        kGemvWorkspaceAlign);
    if (kv_b_proj == nullptr || kv_expanded == nullptr || k_rope_out == nullptr ||
        gather_and_gemm_workspace == nullptr || workspace_bytes < c_bytes ||
        kv_start < 0 || kv_count < 0 || kv_start + kv_count > kv_cache.num_tokens ||
        num_heads <= 0) {
        throw std::invalid_argument("launch_hy41_mla_expand_kv_range: invalid arguments");
    }
    auto* base = static_cast<uint8_t*>(gather_and_gemm_workspace);
    auto* c_kv_buf = reinterpret_cast<BF16*>(base);
    void* gemm_ws = (workspace_bytes > c_bytes) ? static_cast<void*>(base + c_bytes) : nullptr;
    const size_t gemm_ws_bytes = workspace_bytes - c_bytes;

    const HostFastDivMod page_dm =
        HostFastDivMod::make(kv_cache.page_size > 0 ? kv_cache.page_size : 1);
    if (kv_cache.dtype == Hy41KvDtype::Bf16) {
        if (kv_cache.kv_bf16 == nullptr) {
            throw std::invalid_argument("launch_hy41_mla_expand_kv_range: null kv_bf16");
        }
        hy41_mla_gather_kv_kernel<false><<<kv_count, 64, 0, stream>>>(
            kv_cache.kv_bf16, nullptr, nullptr, nullptr,
            kv_cache.page_table, page_dm, kv_cache.page_size,
            c_kv_buf, k_rope_out, kv_start, kv_count);
    } else {
        if (kv_cache.latent_fp8 == nullptr || kv_cache.latent_scales == nullptr ||
            kv_cache.k_rope_bf16 == nullptr) {
            throw std::invalid_argument("launch_hy41_mla_expand_kv_range: null FP8 KV buffers");
        }
        hy41_mla_gather_kv_kernel<true><<<kv_count, 32, 0, stream>>>(
            nullptr, kv_cache.latent_fp8, kv_cache.latent_scales, kv_cache.k_rope_bf16,
            kv_cache.page_table, page_dm, kv_cache.page_size,
            c_kv_buf, k_rope_out, kv_start, kv_count);
    }
    Q4_CHECK_CUDA_LAUNCH();

    gemm_bf16(
        blas,
        c_kv_buf,
        kv_b_proj,
        kv_expanded,
        kv_count,
        num_heads * kMlaKvBProjHeadStride,
        static_cast<int>(Hy41Config::kKvLoraRank),
        gemm_ws,
        gemm_ws_bytes,
        stream,
        num_sms);
}

void launch_hy41_mla_expand_kv(
    cublasHandle_t blas,
    const Hy41KvCacheDeviceView& kv_cache,
    const BF16* kv_b_proj,
    BF16* kv_expanded,
    BF16* k_rope_out,
    void* gather_and_gemm_workspace,
    size_t workspace_bytes,
    int kv_len,
    int num_heads,
    cudaStream_t stream,
    int num_sms) {
    launch_hy41_mla_expand_kv_range(
        blas, kv_cache, kv_b_proj, kv_expanded, k_rope_out,
        gather_and_gemm_workspace, workspace_bytes,
        0, kv_len, num_heads, stream, num_sms);
}

void launch_hy41_mla_expanded_prefill(
    const BF16* q,
    const BF16* kv_expanded,
    const BF16* k_rope,
    const BF16* gate,
    const float* sinks_f32,
    const BF16* sinks_bf16,
    const int32_t* query_positions,
    int swa_window_size,
    const int32_t* sparse_indices,
    int num_sparse_indices,
    BF16* out,
    int num_queries,
    int kv_len,
    int num_heads,
    float softmax_scale,
    cudaStream_t stream) {
    if (num_queries == 0) return;
    if (q == nullptr || kv_expanded == nullptr || k_rope == nullptr || out == nullptr ||
        num_queries < 0 || kv_len < 0 || num_heads <= 0) {
        throw std::invalid_argument("launch_hy41_mla_expanded_prefill: invalid arguments");
    }
    if (sparse_indices != nullptr && num_sparse_indices > 0) {
        if (num_queries >= 16 && kv_len > 0 && kv_len <= 8192) {
            const dim3 grid(static_cast<unsigned int>((num_queries + 63) / 64),
                            static_cast<unsigned int>(num_heads));
            hy41_mla_expanded_prefill_sparse_tc_kernel<<<grid, 128, 0, stream>>>(
                q, kv_expanded, k_rope, gate, sinks_f32, sinks_bf16,
                query_positions, sparse_indices, num_sparse_indices,
                out, num_queries, kv_len, num_heads, softmax_scale);
        } else {
            hy41_mla_expanded_prefill_sparse_kernel<<<num_queries * num_heads, 128, 0, stream>>>(
                q, kv_expanded, k_rope, gate, sinks_f32, sinks_bf16,
                query_positions, sparse_indices, num_sparse_indices,
                out, num_queries, kv_len, num_heads, HostFastDivMod::make(num_heads), softmax_scale);
        }
    } else {
        const dim3 grid(static_cast<unsigned int>((num_queries + 63) / 64),
                        static_cast<unsigned int>(num_heads));
        hy41_mla_expanded_prefill_tc_kernel<<<grid, 128, 0, stream>>>(
            q, kv_expanded, k_rope, gate, sinks_f32, sinks_bf16,
            query_positions, swa_window_size,
            out, num_queries, kv_len, num_heads, softmax_scale);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

} // namespace q4::engine::hy41

#endif // defined(__CUDACC__)
