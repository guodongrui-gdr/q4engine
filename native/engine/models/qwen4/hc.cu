#include "engine/models/qwen4/hc.hpp"
#include "cuda.hpp"
#include "engine/ops/sm120_primitives.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace cg = cooperative_groups;

namespace q4::engine {
namespace {

__device__ __forceinline__ float dev_sigmoid(float x) {
    // Branchless, overflow-free, NaN-preserving sigmoid with zero CALL.REL.NOINC:
    //   -fabsf(x) <= 0  =>  e = 2^(-|x| * log2(e)) in [0, 1]  =>  d = 1 + e in [1, 2]
    //   sigmoid(x) = (x >= 0) ? (1/d) : (e/d)
    // rcp.approx.f32 on [1, 2] has max relative error <= 2^-23 (~16,000x finer than BF16).
    constexpr float kNegLog2E = -1.4426950408889634f;
    float e;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(fabsf(x) * kNegLog2E));
    const float d = 1.0f + e;
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(d));
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float dev_sigmoid_fast(float x) {
    // Single-MUFU SM120 sigmoid: 0.5 + 0.5 * tanh(0.5 * x).
    // Across all 65,536 BF16 inputs: max_abs=3.52e-6 (~1100x finer than BF16),
    // exact on +-0/+-inf, NaN-preserving, 0 CALL, 0 BRA.
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}

// 一致性 L1+L2 缓存全局读取（避免编译器将可变激活/状态/索引缓冲区的读取提升为非一致性 ld.global.nc 只读缓存）。
struct alignas(32) u32x8 {
    uint32_t x[8];
};

__device__ __forceinline__ u32x8 ld_global_en_v8(const void* ptr) {
    // SM120 原生 256 位宽 L1+L2 正常缓存一致性读取（不走只读缓存，不使用强同步内存序）。
    // 使用 asm volatile 和 "memory" 约束，防止编译器把可变数据读取提前到 pdl_wait_primary() 之前。
    u32x8 v;
    asm volatile("ld.global.L1::evict_normal.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
          "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
        : "l"(ptr)
        : "memory");
    return v;
}

__device__ __forceinline__ void ld_global_en_v8_u4(const void* ptr, uint4& a, uint4& b) {
    // SM120 原生 256 位宽 L1+L2 正常缓存一致性读取，输出到两个 uint4 寄存器。
    // 使用 asm volatile 和 "memory" 约束，防止编译器把可变数据读取提前到 pdl_wait_primary() 之前。
    asm volatile("ld.global.L1::evict_normal.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr)
        : "memory");
}

__device__ __forceinline__ u32x8 ld_global_ef_efl2_v8(const void* ptr) {
    // SM120 原生 256 位宽 L1+L2 用后即释放一致性读取（无额外统一寄存器开销，不走只读缓存）。
    // 防止只读一次的流式输入挤占 128 MiB 二级缓存中的热点缓冲。
    u32x8 v;
    asm("ld.global.L1::evict_first.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
          "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ u32x8 ld_global_nc_v8(const void* ptr) {
    // SM120 原生 256 位宽只读缓存读取，仅用于不可变权重。
    u32x8 v;
    asm("ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
          "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ld_global_na_ef_v8(const void* ptr, uint4& a, uint4& b) {
    // Native SM120 256-bit streaming load for read-once immutable weight matrices
    // (L1::no_allocate + L2::evict_first + L2::128B sector prefetch).
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

__device__ __forceinline__ void ld_global_na_enl2_v8(const void* ptr, uint4& a, uint4& b) {
    // Native SM120 256-bit streaming load that bypasses L1 while retaining L2
    // (L1::no_allocate + L2::evict_normal + L2::128B) so multi-M-slice passes reuse weights in 128 MiB L2.
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_normal.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// Zero-shuffle 32-K step (2x mma.sync.m16n8k16) from matching 128-bit X and W halves.
__device__ __forceinline__ void mma2_v4_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0, uint4 x1, uint4 w) {
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0.x, x1.x, x0.y, x1.y, w.x, w.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0.z, x1.z, x0.w, x1.w, w.z, w.w);
}

// 无需线程间洗牌的 64-K 步（4 次 mma.sync.m16n8k16），直接使用匹配的 256 位宽 X 和 W 读取结果。
__device__ __forceinline__ void mma4_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b, uint4 x1a, uint4 x1b,
    uint4 wa, uint4 wb) {
    mma2_v4_bf16_f32(c0, c1, c2, c3, x0a, x1a, wa);
    mma2_v4_bf16_f32(c0, c1, c2, c3, x0b, x1b, wb);
}

__device__ __forceinline__ void st_global_wb_v8(void* ptr, const u32x8& v) {
    // SM120 原生 256 位宽正常写回存储（禁止使用会立即淘汰缓存的写回指令）。
    asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr),
                    "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]),
                    "r"(v.x[4]), "r"(v.x[5]), "r"(v.x[6]), "r"(v.x[7])
                 : "memory");
}

__device__ __forceinline__ uint4 ld_global_en_u4(const void* ptr) {
    // L1+L2 正常缓存一致性 128 位宽读取（不走只读缓存，不使用强同步内存序）。
    // 使用 asm volatile 和 "memory" 约束，防止编译器把可变数据读取提前到 pdl_wait_primary() 之前。
    uint4 v;
    asm volatile("ld.global.L1::evict_normal.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
        : "memory");
    return v;
}

__device__ __forceinline__ uint64_t ld_global_en_u64(const void* ptr) {
    uint64_t v;
    asm volatile("ld.global.L1::evict_normal.u64 %0, [%1];"
        : "=l"(v)
        : "l"(ptr)
        : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_global_en_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.L1::evict_normal.u32 %0, [%1];"
        : "=r"(v)
        : "l"(ptr)
        : "memory");
    return v;
}

__device__ __forceinline__ uint16_t ld_global_en_u16(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.L1::evict_normal.u16 %0, [%1];"
        : "=h"(v)
        : "l"(ptr)
        : "memory");
    return v;
}

__device__ __forceinline__ uint8_t ld_global_en_u8(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.L1::evict_normal.u8 %0, [%1];"
        : "=r"(v)
        : "l"(ptr)
        : "memory");
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ int32_t ld_global_en_s32(const void* ptr) {
    int32_t v;
    asm volatile("ld.global.L1::evict_normal.s32 %0, [%1];"
        : "=r"(v)
        : "l"(ptr)
        : "memory");
    return v;
}

__device__ __forceinline__ u32x8 make_zero_v8() {
    u32x8 v;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v.x[i] = 0u;
    }
    return v;
}

__device__ __forceinline__ float2 dev_e4m3x2_to_f32x2(uint16_t raw2) {
    // Hardware SM120 FP8 E4M3FN x2 -> FP16 x2 -> FP32 x2.
    // Every finite E4M3FN value (including subnormals down to 2^-9) is exact in both FP16 and BF16.
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw2));
    __half2_raw h;
    h.x = static_cast<unsigned short>(out & 0xFFFFu);
    h.y = static_cast<unsigned short>(out >> 16);
    return __half22float2(__half2(h));
}

__device__ __forceinline__ uint4 ld_global_ca_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_ef256_u4(const void* ptr) {
    // L1 用后即释放 + L2 256 字节流式预取的 128 位宽一致性读取（不走只读缓存）。
    uint4 v;
    asm("ld.global.L1::evict_first.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_nc_u4(const void* ptr) {
    // 不可变权重读取：保留在只读缓存中，避免阻塞调度器。
    return __ldg(reinterpret_cast<const uint4*>(ptr));
}

__device__ __forceinline__ uint16_t ld_global_ca_u16(const void* ptr) {
    uint16_t v;
    asm("ld.global.ca.u16 %0, [%1];"
        : "=h"(v)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_t ld_global_ca_u8(const void* ptr) {
    uint32_t v;
    asm("ld.global.ca.u8 %0, [%1];"
        : "=r"(v)
        : "l"(ptr));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ int32_t ld_global_ca_s32(const void* ptr) {
    int32_t v;
    asm("ld.global.ca.s32 %0, [%1];"
        : "=r"(v)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ __nv_bfloat16 ld_global_ca_bf16(const __nv_bfloat16* ptr) {
    return __ushort_as_bfloat16(ld_global_ca_u16(ptr));
}

__device__ __forceinline__ __nv_bfloat162 unpack_u32_bf162(uint32_t u) {
    __nv_bfloat162_raw raw;
    raw.x = static_cast<unsigned short>(u & 0xFFFFu);
    raw.y = static_cast<unsigned short>(u >> 16);
    return __nv_bfloat162(raw);
}

__device__ __forceinline__ uint32_t pack_bf162_u32(__nv_bfloat162 v) {
    const __nv_bfloat162_raw raw = static_cast<__nv_bfloat162_raw>(v);
    return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}

__device__ __forceinline__ float dev_fp8_e4m3fn_to_f32(uint8_t raw) {
    const uint32_t sign = (raw >> 7) & 1u;
    const uint32_t exp = (raw >> 3) & 0xFu;
    const uint32_t mant = raw & 0x7u;
    if (exp == 0xFu && mant == 0x7u) {
        return __uint_as_float((sign << 31) | 0x7FC00000u);
    }
    float val = (exp == 0u)
        ? ldexpf(static_cast<float>(mant), -9)
        : ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    return sign ? -val : val;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    return warp_reduce_sum_f32(v);
}

template <int kBlockThreads>
__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    constexpr int kWarps = kBlockThreads / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem[warp] = v;
    }
    __syncthreads();
    float out = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        out = warp_reduce_sum(out);
        if (lane == 0) {
            smem[0] = out;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* ptr, __nv_bfloat16 out[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(ptr);
    *reinterpret_cast<uint4*>(out) = v;
}

__device__ __forceinline__ void load_bf16x8_ca(const __nv_bfloat16* ptr, __nv_bfloat16 out[8]) {
    *reinterpret_cast<uint4*>(out) = ld_global_ca_u4(ptr);
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const __nv_bfloat16 in[8]) {
    *reinterpret_cast<uint4*>(ptr) = *reinterpret_cast<const uint4*>(in);
}

// Fast specialized path for group_dim == 2048, 256 threads (8 BF16 elements per thread).
template <int kGroupDim>
__global__ __launch_bounds__(256, 4) void grouped_gemma_rmsnorm_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int stride_x,
    int stride_y,
    int num_groups,
    bool weight_shared,
    float eps) {
    static_assert(kGroupDim == 2048, "specialized for Qwen4 group_dim=2048");
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];

    const int pid = blockIdx.x;
    const int row = pid / num_groups;
    const int g = pid - row * num_groups;
    const int tid = threadIdx.x;
    const int off = g * kGroupDim + tid * 8;
    const int w_off = weight_shared ? (tid * 8) : off;

    __nv_bfloat16 x_reg[8];
    load_bf16x8_ca(x + static_cast<int64_t>(row) * stride_x + off, x_reg);

    float xf[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        xf[i] = __bfloat162float(x_reg[i]);
        sum_sq = fmaf(xf[i], xf[i], sum_sq);
    }
    sum_sq = block_reduce_sum<kThreads>(sum_sq, smem);
    const float rrms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kGroupDim)) + eps);

    __nv_bfloat16 w_reg[8];
    load_bf16x8(weight + w_off, w_reg);

    __nv_bfloat16 y_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n = xf[i] * rrms;
        const float w = __bfloat162float(w_reg[i]);
        // Gemma (1 + w) affine lowered to FMA matching Triton hc.py.
        y_reg[i] = __float2bfloat16_rn(fmaf(n, w, n));
    }
    store_bf16x8(y + static_cast<int64_t>(row) * stride_y + off, y_reg);
}

__global__ void grouped_gemma_rmsnorm_generic_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int stride_x,
    int stride_y,
    int group_dim,
    int num_groups,
    bool weight_shared,
    float eps) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];

    const int pid = blockIdx.x;
    const int row = pid / num_groups;
    const int g = pid - row * num_groups;
    const int64_t x_base = static_cast<int64_t>(row) * stride_x + g * group_dim;
    const int64_t y_base = static_cast<int64_t>(row) * stride_y + g * group_dim;
    const int w_base = weight_shared ? 0 : g * group_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < group_dim; i += kThreads) {
        const float v = __bfloat162float(ld_global_ca_bf16(&x[x_base + i]));
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum<kThreads>(sum_sq, smem);
    const float rrms = rsqrtf(sum_sq / static_cast<float>(group_dim) + eps);

    for (int i = threadIdx.x; i < group_dim; i += kThreads) {
        const float n = __bfloat162float(ld_global_ca_bf16(&x[x_base + i])) * rrms;
        const float w = __bfloat162float(weight[w_base + i]);
        y[y_base + i] = __float2bfloat16_rn(fmaf(n, w, n));
    }
}

__global__ void hc_combine_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    const __nv_bfloat16* __restrict__ injection,
    __nv_bfloat16* __restrict__ out,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int hc_dim,
    int hc_count) {
    const int row = blockIdx.x;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= hc_dim) {
        return;
    }
    const bool has_shared = (shared != nullptr);
    const bool has_inj = (injection != nullptr);

    float b = __bfloat162float(ld_global_ca_bf16(&routed[static_cast<int64_t>(row) * stride_routed + col]));
    if (has_shared) {
        const float sg = dev_sigmoid(__bfloat162float(ld_global_ca_bf16(&shared_gate[row])));
        const float sv = __bfloat162float(ld_global_ca_bf16(&shared[static_cast<int64_t>(row) * stride_shared + col]));
        // FP32 deferred gated shared combine (no intermediate BF16 rounding).
        b = fmaf(sg, sv, b);
    }

    const int64_t res_row = static_cast<int64_t>(row) * stride_res;
    const int64_t out_row = static_cast<int64_t>(row) * stride_out;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    for (int s = 0; s < hc_count; ++s) {
        float delta = b;
        if (has_inj) {
            const float logit = __bfloat162float(ld_global_ca_bf16(&injection[static_cast<int64_t>(row) * stride_inj + s]));
            delta *= 2.0f * dev_sigmoid(logit * inv_hc);
        }
        const int idx = s * hc_dim + col;
        const float r = __bfloat162float(ld_global_ca_bf16(&residual[res_row + idx]));
        out[out_row + idx] = __float2bfloat16_rn(r + delta);
    }
}

// 逐词生成阶段（M <= 64）专用的每线程块处理 1 条流的融合 combine + 分组 Gemma RMSNorm。
// 共启动 4 * M 个线程块覆盖 188 个 SM（SM 利用率是 4 流版本的 4 倍），仅 1 次块内同步、无函数调用，
// 使用 L1 正常缓存一致性 128 位宽读取（不走只读缓存，不使用强同步内存序）和单指令 dev_sigmoid_fast，
// 寄存器 <= 36（SM120 上每 SM 可常驻 6 个线程块，达到 100% 占用率），无栈帧、无本地内存。
template <bool kWeightShared, bool kHasShared, bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(256, 6) void hc_combine_norm_1stream_vec_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    const __nv_bfloat16* __restrict__ injection,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out_residual,
    __nv_bfloat16* __restrict__ out_norm,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    float eps) {
    constexpr int kHcDim = 2048;
    constexpr int kWarps = 256 / 32;
    __shared__ float smem[kWarps];

    const int pid = blockIdx.x;
    const int row = pid >> 2;
    const int s = pid & 3;
    const int col = threadIdx.x * 8;
    const int off = s * kHcDim + col;

    // 作为后继核函数时，在等待前序核函数完成前先预取不可变的 norm_weight。
    const uint4 w_u4 = ld_global_nc_u4(norm_weight + (kWeightShared ? col : off));
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    // 提前触发下游核函数启动，使其不可变权重预取（如 down_weight）与本核函数的
    // combine + RMSNorm 重叠执行；下游的 pdl_wait_primary() 仍会等到本核函数写完并退出。
    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }

    // 连续发射所有一致性读取以提高访存并行度（可变缓冲区不使用只读缓存）。
    const uint4 res_u4 = ld_global_en_u4(residual + static_cast<int64_t>(row) * stride_res + off);
    const uint4 blk_u4 = ld_global_en_u4(routed + static_cast<int64_t>(row) * stride_routed + col);
    uint4 shd_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sg_raw = 0u;
    if constexpr (kHasShared) {
        shd_u4 = ld_global_en_u4(shared + static_cast<int64_t>(row) * stride_shared + col);
        sg_raw = ld_global_en_u16(shared_gate + row);
    }
    uint16_t inj_raw = 0u;
    const bool has_inj = (injection != nullptr);
    if (has_inj) {
        inj_raw = ld_global_en_u16(injection + static_cast<int64_t>(row) * stride_inj + s);
    }

    const float is = has_inj
        ? (2.0f * dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(inj_raw)) * 0.25f))
        : 1.0f;
    const float sg = kHasShared
        ? dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(sg_raw)))
        : 0.0f;

    const uint32_t rw[4] = {res_u4.x, res_u4.y, res_u4.z, res_u4.w};
    const uint32_t bw[4] = {blk_u4.x, blk_u4.y, blk_u4.z, blk_u4.w};
    const uint32_t sw[4] = {shd_u4.x, shd_u4.y, shd_u4.z, shd_u4.w};
    uint32_t cw[4];
    float2 cf_arr[4];
    float ssq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 rf = __bfloat1622float2(unpack_u32_bf162(rw[i]));
        const float2 bf = __bfloat1622float2(unpack_u32_bf162(bw[i]));
        float b0 = bf.x;
        float b1 = bf.y;
        if constexpr (kHasShared) {
            const float2 sf = __bfloat1622float2(unpack_u32_bf162(sw[i]));
            b0 = fmaf(sg, sf.x, b0);
            b1 = fmaf(sg, sf.y, b1);
        }
        // Exact BF16 rounding boundary matching unfused combine -> RMSNorm.
        const __nv_bfloat162 c2 = __floats2bfloat162_rn(fmaf(b0, is, rf.x), fmaf(b1, is, rf.y));
        cw[i] = pack_bf162_u32(c2);
        const float2 cf = __bfloat1622float2(c2);
        cf_arr[i] = cf;
        ssq = fmaf(cf.x, cf.x, ssq);
        ssq = fmaf(cf.y, cf.y, ssq);
    }
    *reinterpret_cast<uint4*>(out_residual + static_cast<int64_t>(row) * stride_out + off) =
        make_uint4(cw[0], cw[1], cw[2], cw[3]);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float wsum = warp_reduce_sum(ssq);
    if (lane == 0) {
        smem[warp] = wsum;
    }
    __syncthreads();

    const float total = (smem[0] + smem[4]) + (smem[2] + smem[6]) +
                        (smem[1] + smem[5]) + (smem[3] + smem[7]);
    const float rs = rsqrtf(total * (1.0f / static_cast<float>(kHcDim)) + eps);

    const uint32_t ww[4] = {w_u4.x, w_u4.y, w_u4.z, w_u4.w};
    uint32_t yw[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __bfloat1622float2(unpack_u32_bf162(ww[i]));
        const float n0 = cf_arr[i].x * rs;
        const float n1 = cf_arr[i].y * rs;
        yw[i] = pack_bf162_u32(__floats2bfloat162_rn(fmaf(n0, wf.x, n0), fmaf(n1, wf.y, n1)));
    }
    *reinterpret_cast<uint4*>(out_norm + static_cast<int64_t>(row) * stride_norm + off) =
        make_uint4(yw[0], yw[1], yw[2], yw[3]);
}

// SM120 原生 256 位宽（正常缓存一致性读取 / 正常写回存储）的每线程块处理 2 条流融合 combine + 分组
// Gemma RMSNorm，用于中等批量（M=65..256）以及未对齐 injection 的回退路径。
// 128 线程 x 16 BF16 = 2048（4 个线程束），共 2 * M 个线程块，寄存器 <= 64（每 SM 8 个线程块），1 次同步，无栈帧与本地内存。
template <bool kWeightShared, bool kHasShared>
__global__ __launch_bounds__(128, 8) void hc_combine_norm_2stream_v8_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    const __nv_bfloat16* __restrict__ injection,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out_residual,
    __nv_bfloat16* __restrict__ out_norm,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    float eps) {
    constexpr int kHcDim = 2048;
    constexpr int kWarps = 128 / 32;
    __shared__ float smem[2][kWarps];

    const int pid = blockIdx.x;
    const int row = pid >> 1;
    const int s0 = (pid & 1) * 2;
    const int col = threadIdx.x * 16;
    const int off = s0 * kHcDim + col;

    const u32x8 r0 = ld_global_en_v8(residual + static_cast<int64_t>(row) * stride_res + off);
    const u32x8 r1 = ld_global_en_v8(residual + static_cast<int64_t>(row) * stride_res + off + kHcDim);
    const u32x8 blk_v = ld_global_en_v8(routed + static_cast<int64_t>(row) * stride_routed + col);
    u32x8 shd_v;
    uint16_t sg_raw = 0u;
    if constexpr (kHasShared) {
        shd_v = ld_global_en_v8(shared + static_cast<int64_t>(row) * stride_shared + col);
        sg_raw = ld_global_en_u16(shared_gate + row);
    }
    float is0 = 1.0f;
    float is1 = 1.0f;
    if (injection != nullptr) {
        const int64_t inj_row = static_cast<int64_t>(row) * stride_inj + s0;
        const uint16_t i0 = ld_global_en_u16(injection + inj_row);
        const uint16_t i1 = ld_global_en_u16(injection + inj_row + 1);
        is0 = 2.0f * dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(i0)) * 0.25f);
        is1 = 2.0f * dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(i1)) * 0.25f);
    }
    const float sg = kHasShared
        ? dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(sg_raw)))
        : 0.0f;

    u32x8 comb[2];
    const u32x8 r_arr[2] = {r0, r1};
    const float is_arr[2] = {is0, is1};
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        float ssq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 rf = __bfloat1622float2(unpack_u32_bf162(r_arr[k].x[i]));
            const float2 bf = __bfloat1622float2(unpack_u32_bf162(blk_v.x[i]));
            float b0 = bf.x;
            float b1 = bf.y;
            if constexpr (kHasShared) {
                const float2 sf = __bfloat1622float2(unpack_u32_bf162(shd_v.x[i]));
                b0 = fmaf(sg, sf.x, b0);
                b1 = fmaf(sg, sf.y, b1);
            }
            const __nv_bfloat162 c2 = __floats2bfloat162_rn(
                fmaf(b0, is_arr[k], rf.x),
                fmaf(b1, is_arr[k], rf.y));
            comb[k].x[i] = pack_bf162_u32(c2);
            const float2 cf = __bfloat1622float2(c2);
            ssq = fmaf(cf.x, cf.x, ssq);
            ssq = fmaf(cf.y, cf.y, ssq);
        }
        st_global_wb_v8(out_residual + static_cast<int64_t>(row) * stride_out + off + k * kHcDim, comb[k]);
        const float wsum = warp_reduce_sum(ssq);
        if (lane == 0) {
            smem[k][warp] = wsum;
        }
    }
    __syncthreads();

    u32x8 w_shared_v;
    if constexpr (kWeightShared) {
        w_shared_v = ld_global_nc_v8(norm_weight + col);
    }

    const __nv_bfloat16* w_p = norm_weight + off;
    __nv_bfloat16* y_p = out_norm + static_cast<int64_t>(row) * stride_norm + off;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float total = (smem[k][0] + smem[k][2]) + (smem[k][1] + smem[k][3]);
        const float rs = rsqrtf(total * (1.0f / static_cast<float>(kHcDim)) + eps);
        const u32x8 w_v = kWeightShared ? w_shared_v : ld_global_nc_v8(w_p + k * kHcDim);
        u32x8 y_v;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 cf = __bfloat1622float2(unpack_u32_bf162(comb[k].x[i]));
            const float2 wf = __bfloat1622float2(unpack_u32_bf162(w_v.x[i]));
            const float n0 = cf.x * rs;
            const float n1 = cf.y * rs;
            y_v.x[i] = pack_bf162_u32(__floats2bfloat162_rn(fmaf(n0, wf.x, n0), fmaf(n1, wf.y, n1)));
        }
        st_global_wb_v8(y_p + k * kHcDim, y_v);
    }
}

// 16 字节对齐的 128 位宽每线程块 2 流融合 combine + 分组 Gemma RMSNorm（支持核函数提前启动）。
// 用于 M = 13..64，2*M 个线程块和 Cluster-4 down 的 136 个线程块可同驻 188 个 SM。
// M = 65..256 时也可作为 16 字节对齐回退路径。
// 在 pdl_wait_primary() 前预取不可变 norm_weight，并提前调用 pdl_trigger_launch() 重叠预取 down_weight。
// 寄存器 <= 55，1 次同步，无栈帧、无本地内存、无立即淘汰缓存的写回指令。
template <bool kWeightShared, bool kHasShared, bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(256, 4) void hc_combine_norm_2stream_vec_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    const __nv_bfloat16* __restrict__ injection,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out_residual,
    __nv_bfloat16* __restrict__ out_norm,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    float eps) {
    constexpr int kHcDim = 2048;
    constexpr int kWarps = 256 / 32;
    __shared__ float smem[2][kWarps];

    const int pid = blockIdx.x;
    const int row = pid >> 1;
    const int s0 = (pid & 1) * 2;
    const int col = threadIdx.x * 8;
    const int off = s0 * kHcDim + col;

    // 作为后继核函数时，在 pdl_wait_primary() 之前先预取不可变的 norm_weight。
    const uint4 w0_u4 = ld_global_nc_u4(norm_weight + (kWeightShared ? col : off));
    const uint4 w1_u4 = kWeightShared ? w0_u4 : ld_global_nc_u4(norm_weight + off + kHcDim);
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }

    const uint4 r0 = ld_global_en_u4(residual + static_cast<int64_t>(row) * stride_res + off);
    const uint4 r1 = ld_global_en_u4(residual + static_cast<int64_t>(row) * stride_res + off + kHcDim);
    const uint4 blk_u4 = ld_global_en_u4(routed + static_cast<int64_t>(row) * stride_routed + col);
    uint4 shd_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sg_raw = 0u;
    if constexpr (kHasShared) {
        shd_u4 = ld_global_en_u4(shared + static_cast<int64_t>(row) * stride_shared + col);
        sg_raw = ld_global_en_u16(shared_gate + row);
    }
    float is0 = 1.0f;
    float is1 = 1.0f;
    if (injection != nullptr) {
        const int64_t inj_row = static_cast<int64_t>(row) * stride_inj + s0;
        const uint16_t i0 = ld_global_en_u16(injection + inj_row);
        const uint16_t i1 = ld_global_en_u16(injection + inj_row + 1);
        is0 = 2.0f * dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(i0)) * 0.25f);
        is1 = 2.0f * dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(i1)) * 0.25f);
    }

    const uint32_t blk_w[4] = {blk_u4.x, blk_u4.y, blk_u4.z, blk_u4.w};
    float b_f[8];
    if constexpr (kHasShared) {
        const float sg = dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(sg_raw)));
        const uint32_t shd_w[4] = {shd_u4.x, shd_u4.y, shd_u4.z, shd_u4.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 bf = __bfloat1622float2(unpack_u32_bf162(blk_w[i]));
            const float2 sf = __bfloat1622float2(unpack_u32_bf162(shd_w[i]));
            b_f[i * 2 + 0] = fmaf(sg, sf.x, bf.x);
            b_f[i * 2 + 1] = fmaf(sg, sf.y, bf.y);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 bf = __bfloat1622float2(unpack_u32_bf162(blk_w[i]));
            b_f[i * 2 + 0] = bf.x;
            b_f[i * 2 + 1] = bf.y;
        }
    }

    uint4 comb_packed[2];
    const uint4 r_arr[2] = {r0, r1};
    const float is_arr[2] = {is0, is1};
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t rw[4] = {r_arr[k].x, r_arr[k].y, r_arr[k].z, r_arr[k].w};
        uint32_t cw[4];
        float ssq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 rf = __bfloat1622float2(unpack_u32_bf162(rw[i]));
            const __nv_bfloat162 c2 = __floats2bfloat162_rn(
                fmaf(b_f[i * 2 + 0], is_arr[k], rf.x),
                fmaf(b_f[i * 2 + 1], is_arr[k], rf.y));
            cw[i] = pack_bf162_u32(c2);
            const float2 cf = __bfloat1622float2(c2);
            ssq = fmaf(cf.x, cf.x, ssq);
            ssq = fmaf(cf.y, cf.y, ssq);
        }
        comb_packed[k] = make_uint4(cw[0], cw[1], cw[2], cw[3]);
        *reinterpret_cast<uint4*>(out_residual + static_cast<int64_t>(row) * stride_out + off + k * kHcDim) =
            comb_packed[k];
        const float wsum = warp_reduce_sum(ssq);
        if (lane == 0) {
            smem[k][warp] = wsum;
        }
    }
    __syncthreads();

    const uint4 w_arr[2] = {w0_u4, w1_u4};
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float total = (smem[k][0] + smem[k][4]) + (smem[k][2] + smem[k][6]) +
                            (smem[k][1] + smem[k][5]) + (smem[k][3] + smem[k][7]);
        const float rs = rsqrtf(total * (1.0f / static_cast<float>(kHcDim)) + eps);
        const uint4 w_u4 = w_arr[k];
        const uint32_t ww[4] = {w_u4.x, w_u4.y, w_u4.z, w_u4.w};
        const uint32_t cw[4] = {comb_packed[k].x, comb_packed[k].y, comb_packed[k].z, comb_packed[k].w};
        uint32_t yw[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 cf = __bfloat1622float2(unpack_u32_bf162(cw[i]));
            const float2 wf = __bfloat1622float2(unpack_u32_bf162(ww[i]));
            const float n0 = cf.x * rs;
            const float n1 = cf.y * rs;
            yw[i] = pack_bf162_u32(__floats2bfloat162_rn(fmaf(n0, wf.x, n0), fmaf(n1, wf.y, n1)));
        }
        *reinterpret_cast<uint4*>(out_norm + static_cast<int64_t>(row) * stride_norm + off + k * kHcDim) =
            make_uint4(yw[0], yw[1], yw[2], yw[3]);
    }
}

// SM120 原生 256 位宽（M > 2048 时用 L1+L2 用后即释放读取，否则用正常缓存一致性读取；输出用正常写回存储）
// 每线程块处理 1 行的融合 combine + 分组 Gemma RMSNorm，用于预填充（M > 256，32 字节对齐，
// hc_dim == 2048，hc_count == 4）。128 线程 x 16 BF16 = 2048（4 个线程束）。
// 可变缓冲不使用只读缓存，
// 两个输出（out_residual 和 out_norm）都使用正常写回存储，禁止立即淘汰缓存的写回指令。
// 不可变 norm_weight 使用流水化 256 位宽只读缓存读取。寄存器 <= 80，无栈帧、无本地内存，1 次同步。
template <bool kWeightShared, bool kHasShared, bool kUseL2Ef = true>
__global__ __launch_bounds__(128, 6) void hc_combine_norm_4stream_v8_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    const __nv_bfloat16* __restrict__ injection,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out_residual,
    __nv_bfloat16* __restrict__ out_norm,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    float eps) {
    constexpr int kHcDim = 2048;
    constexpr int kStreams = 4;
    constexpr int kWarps = 128 / 32;
    __shared__ float smem[kStreams][kWarps];

    const int row = blockIdx.x;
    const int col = threadIdx.x * 16;
    const int64_t res_row = static_cast<int64_t>(row) * stride_res + col;

    auto ld_in = [](const void* ptr) -> u32x8 {
        if constexpr (kUseL2Ef) return ld_global_ef_efl2_v8(ptr);
        else return ld_global_en_v8(ptr);
    };
    // 提前读取 residual[0..1]、routed、shared：M > 2048 超出 128 MiB 二级缓存时使用 L1+L2 用后即释放读取（无额外统一寄存器开销），
    // M <= 2048 可放入二级缓存时使用正常缓存一致性读取。
    const u32x8 r0_h = ld_in(residual + res_row);
    const u32x8 r1_h = ld_in(residual + res_row + kHcDim);
    const u32x8 blk_v = ld_in(routed + static_cast<int64_t>(row) * stride_routed + col);
    u32x8 shd_v;
    uint16_t sg_raw = 0u;
    if constexpr (kHasShared) {
        shd_v = ld_in(shared + static_cast<int64_t>(row) * stride_shared + col);
        sg_raw = ld_global_en_u16(shared_gate + row);
    }

    uint32_t inj_p0 = 0u;
    uint32_t inj_p1 = 0u;
    const bool has_inj = (injection != nullptr);
    if (has_inj) {
        const uint64_t inj_u64 = ld_global_en_u64(injection + static_cast<int64_t>(row) * stride_inj);
        inj_p0 = static_cast<uint32_t>(inj_u64);
        inj_p1 = static_cast<uint32_t>(inj_u64 >> 32);
    }

    float b_f[16];
    if constexpr (kHasShared) {
        const float sg = dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(sg_raw)));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 bf = __bfloat1622float2(unpack_u32_bf162(blk_v.x[i]));
            const float2 sf = __bfloat1622float2(unpack_u32_bf162(shd_v.x[i]));
            b_f[i * 2 + 0] = fmaf(sg, sf.x, bf.x);
            b_f[i * 2 + 1] = fmaf(sg, sf.y, bf.y);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 bf = __bfloat1622float2(unpack_u32_bf162(blk_v.x[i]));
            b_f[i * 2 + 0] = bf.x;
            b_f[i * 2 + 1] = bf.y;
        }
    }

    const int64_t out_res_row = static_cast<int64_t>(row) * stride_out + col;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    u32x8 comb[kStreams];
    u32x8 next_res = r0_h;
    #pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const u32x8 res_v = next_res;
        if (s == 0) {
            next_res = r1_h;
        } else if (s + 1 < kStreams) {
            next_res = ld_in(residual + res_row + (s + 1) * kHcDim);
        }
        float is = 1.0f;
        if (has_inj) {
            const uint32_t pair = (s < 2) ? inj_p0 : inj_p1;
            const uint16_t raw_i = static_cast<uint16_t>((s & 1) ? (pair >> 16) : (pair & 0xFFFFu));
            is = 2.0f * dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(raw_i)) * 0.25f);
        }
        float ssq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 rf = __bfloat1622float2(unpack_u32_bf162(res_v.x[i]));
            const __nv_bfloat162 c2 = __floats2bfloat162_rn(
                fmaf(b_f[i * 2 + 0], is, rf.x),
                fmaf(b_f[i * 2 + 1], is, rf.y));
            comb[s].x[i] = pack_bf162_u32(c2);
            const float2 cf = __bfloat1622float2(c2);
            ssq = fmaf(cf.x, cf.x, ssq);
            ssq = fmaf(cf.y, cf.y, ssq);
        }
        // 使用正常写回存储（禁止立即淘汰缓存的写回指令）：out_residual 会作为下一层的隐藏状态输入。
        st_global_wb_v8(out_residual + out_res_row + s * kHcDim, comb[s]);
        const float wsum = warp_reduce_sum(ssq);
        if (lane == 0) {
            smem[s][warp] = wsum;
        }
    }
    __syncthreads();

    const __nv_bfloat16* w_p = norm_weight + col;
    __nv_bfloat16* y_p = out_norm + static_cast<int64_t>(row) * stride_norm + col;

    u32x8 w_cur = ld_global_nc_v8(w_p);
    #pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        u32x8 w_nxt;
        if constexpr (!kWeightShared) {
            if (s + 1 < kStreams) {
                w_nxt = ld_global_nc_v8(w_p + (s + 1) * kHcDim);
            }
        }
        const float total = (smem[s][0] + smem[s][2]) + (smem[s][1] + smem[s][3]);
        const float rs = rsqrtf(total * (1.0f / static_cast<float>(kHcDim)) + eps);
        u32x8 y_v;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 cf = __bfloat1622float2(unpack_u32_bf162(comb[s].x[i]));
            const float2 wf = __bfloat1622float2(unpack_u32_bf162(w_cur.x[i]));
            const float n0 = cf.x * rs;
            const float n1 = cf.y * rs;
            y_v.x[i] = pack_bf162_u32(__floats2bfloat162_rn(fmaf(n0, wf.x, n0), fmaf(n1, wf.y, n1)));
        }
        st_global_wb_v8(y_p + s * kHcDim, y_v);
        if constexpr (!kWeightShared) {
            if (s + 1 < kStreams) {
                w_cur = w_nxt;
            }
        }
    }
}

// 16 字节对齐的 128 位宽回退实现：每线程块处理 1 行的融合 combine + 分组 Gemma RMSNorm（M > 256）。
// 使用 L1 正常缓存一致性 128 位宽读取和正常写回存储，无栈帧、无本地内存。
template <bool kWeightShared, bool kHasShared>
__global__ __launch_bounds__(256, 4) void hc_combine_norm_4stream_vec_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    const __nv_bfloat16* __restrict__ injection,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out_residual,
    __nv_bfloat16* __restrict__ out_norm,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    float eps) {
    constexpr int kHcDim = 2048;
    constexpr int kStreams = 4;
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kStreams][kWarps];

    const int row = blockIdx.x;
    const int col = threadIdx.x * 8;
    const int64_t res_row = static_cast<int64_t>(row) * stride_res + col;

    const uint4 r0_h = ld_global_ef256_u4(residual + res_row);
    const uint4 r1_h = ld_global_ef256_u4(residual + res_row + kHcDim);
    const uint4 blk_u4 = ld_global_ef256_u4(routed + static_cast<int64_t>(row) * stride_routed + col);
    uint4 shd_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sg_raw = 0u;
    if constexpr (kHasShared) {
        shd_u4 = ld_global_ef256_u4(shared + static_cast<int64_t>(row) * stride_shared + col);
        sg_raw = ld_global_en_u16(shared_gate + row);
    }

    uint32_t inj_p0 = 0u;
    uint32_t inj_p1 = 0u;
    const bool has_inj = (injection != nullptr);
    if (has_inj) {
        const uint64_t inj_u64 = ld_global_en_u64(injection + static_cast<int64_t>(row) * stride_inj);
        inj_p0 = static_cast<uint32_t>(inj_u64);
        inj_p1 = static_cast<uint32_t>(inj_u64 >> 32);
    }

    const uint32_t blk_w[4] = {blk_u4.x, blk_u4.y, blk_u4.z, blk_u4.w};
    float b_f[8];
    if constexpr (kHasShared) {
        const float sg = dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(sg_raw)));
        const uint32_t shd_w[4] = {shd_u4.x, shd_u4.y, shd_u4.z, shd_u4.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 bf = __bfloat1622float2(unpack_u32_bf162(blk_w[i]));
            const float2 sf = __bfloat1622float2(unpack_u32_bf162(shd_w[i]));
            b_f[i * 2 + 0] = fmaf(sg, sf.x, bf.x);
            b_f[i * 2 + 1] = fmaf(sg, sf.y, bf.y);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 bf = __bfloat1622float2(unpack_u32_bf162(blk_w[i]));
            b_f[i * 2 + 0] = bf.x;
            b_f[i * 2 + 1] = bf.y;
        }
    }

    const int64_t out_res_row = static_cast<int64_t>(row) * stride_out + col;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    uint4 comb_packed[kStreams];
    uint4 next_res = r0_h;
    #pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const uint4 res_u4 = next_res;
        if (s == 0) {
            next_res = r1_h;
        } else if (s + 1 < kStreams) {
            next_res = ld_global_ef256_u4(residual + res_row + (s + 1) * kHcDim);
        }
        float is = 1.0f;
        if (has_inj) {
            const uint32_t pair = (s < 2) ? inj_p0 : inj_p1;
            const uint16_t raw_i = static_cast<uint16_t>((s & 1) ? (pair >> 16) : (pair & 0xFFFFu));
            is = 2.0f * dev_sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(raw_i)) * 0.25f);
        }
        const uint32_t rw[4] = {res_u4.x, res_u4.y, res_u4.z, res_u4.w};
        uint32_t cw[4];
        float ssq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 rf = __bfloat1622float2(unpack_u32_bf162(rw[i]));
            const __nv_bfloat162 c2 = __floats2bfloat162_rn(
                fmaf(b_f[i * 2 + 0], is, rf.x),
                fmaf(b_f[i * 2 + 1], is, rf.y));
            cw[i] = pack_bf162_u32(c2);
            const float2 cf = __bfloat1622float2(c2);
            ssq = fmaf(cf.x, cf.x, ssq);
            ssq = fmaf(cf.y, cf.y, ssq);
        }
        const uint4 c_u4 = make_uint4(cw[0], cw[1], cw[2], cw[3]);
        comb_packed[s] = c_u4;
        // 128 位宽正常写回：out_residual 会作为下一层的隐藏状态输入。
        *reinterpret_cast<uint4*>(out_residual + out_res_row + s * kHcDim) = c_u4;
        const float wsum = warp_reduce_sum(ssq);
        if (lane == 0) {
            smem[s][warp] = wsum;
        }
    }
    __syncthreads();

    const __nv_bfloat16* w_p = norm_weight + col;
    __nv_bfloat16* y_p = out_norm + static_cast<int64_t>(row) * stride_norm + col;

    uint4 w_shared_u4;
    if constexpr (kWeightShared) {
        w_shared_u4 = ld_global_nc_u4(w_p);
    }

    #pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float total = (smem[s][0] + smem[s][4]) + (smem[s][2] + smem[s][6]) +
                            (smem[s][1] + smem[s][5]) + (smem[s][3] + smem[s][7]);
        const float rs = rsqrtf(total * (1.0f / static_cast<float>(kHcDim)) + eps);
        const uint4 w_u4 = kWeightShared
            ? w_shared_u4
            : ld_global_nc_u4(w_p + s * kHcDim);
        const uint32_t ww[4] = {w_u4.x, w_u4.y, w_u4.z, w_u4.w};
        uint32_t cw[4] = {comb_packed[s].x, comb_packed[s].y, comb_packed[s].z, comb_packed[s].w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 cf = __bfloat1622float2(unpack_u32_bf162(cw[i]));
            const float2 wf = __bfloat1622float2(unpack_u32_bf162(ww[i]));
            const float n0 = cf.x * rs;
            const float n1 = cf.y * rs;
            cw[i] = pack_bf162_u32(__floats2bfloat162_rn(fmaf(n0, wf.x, n0), fmaf(n1, wf.y, n1)));
        }
        *reinterpret_cast<uint4*>(y_p + s * kHcDim) = make_uint4(cw[0], cw[1], cw[2], cw[3]);
    }
}

// Specialized fused combine + grouped Gemma RMSNorm for hc_dim == 2048 (non-4 hc_count fallback).
// Preserves exact BF16 materialization between combine and RMSNorm.
__global__ __launch_bounds__(256, 4) void hc_combine_norm_vec_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    const __nv_bfloat16* __restrict__ injection,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out_residual,
    __nv_bfloat16* __restrict__ out_norm,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    int hc_count,
    float inv_hc,
    bool weight_shared,
    float eps) {
    constexpr int kHcDim = 2048;
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];

    const int pid = blockIdx.x;
    const int row = pid / hc_count;
    const int s = pid - row * hc_count;
    const int col = threadIdx.x * 8;
    const int off = s * kHcDim + col;

    // Issue coherent uncached residual load first, then block/shared loads.
    alignas(16) __nv_bfloat16 res_reg[8];
    load_bf16x8_ca(residual + static_cast<int64_t>(row) * stride_res + off, res_reg);

    alignas(16) __nv_bfloat16 blk_reg[8];
    load_bf16x8_ca(routed + static_cast<int64_t>(row) * stride_routed + col, blk_reg);

    float sg = 0.0f;
    alignas(16) __nv_bfloat16 shd_reg[8];
    const bool has_shared = (shared != nullptr);
    if (has_shared) {
        sg = dev_sigmoid(__bfloat162float(ld_global_ca_bf16(shared_gate + row)));
        load_bf16x8_ca(shared + static_cast<int64_t>(row) * stride_shared + col, shd_reg);
    }

    float inj_scale = 1.0f;
    if (injection != nullptr) {
        const float logit = __bfloat162float(
            ld_global_ca_bf16(injection + static_cast<int64_t>(row) * stride_inj + s));
        inj_scale = 2.0f * dev_sigmoid(logit * inv_hc);
    }

    alignas(16) __nv_bfloat16 comb_reg[8];
    float comb_f[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float b = __bfloat162float(blk_reg[i]);
        if (has_shared) {
            b = fmaf(sg, __bfloat162float(shd_reg[i]), b);
        }
        b *= inj_scale;
        const float r = __bfloat162float(res_reg[i]);
        // Exact BF16 rounding boundary matching unfused combine -> RMSNorm.
        const __nv_bfloat16 c = __float2bfloat16_rn(r + b);
        comb_reg[i] = c;
        const float cf = __bfloat162float(c);
        comb_f[i] = cf;
        sum_sq = fmaf(cf, cf, sum_sq);
    }
    store_bf16x8(out_residual + static_cast<int64_t>(row) * stride_out + off, comb_reg);

    sum_sq = block_reduce_sum<kThreads>(sum_sq, smem);
    const float rrms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kHcDim)) + eps);

    const int w_off = weight_shared ? col : off;
    alignas(16) __nv_bfloat16 w_reg[8];
    load_bf16x8(norm_weight + w_off, w_reg);

    alignas(16) __nv_bfloat16 y_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n = comb_f[i] * rrms;
        const float w = __bfloat162float(w_reg[i]);
        y_reg[i] = __float2bfloat16_rn(fmaf(n, w, n));
    }
    store_bf16x8(out_norm + static_cast<int64_t>(row) * stride_norm + off, y_reg);
}

__global__ void hc_combine_norm_generic_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    const __nv_bfloat16* __restrict__ injection,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out_residual,
    __nv_bfloat16* __restrict__ out_norm,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    int hc_dim,
    int hc_count,
    bool weight_shared,
    float eps) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];

    const int pid = blockIdx.x;
    const int row = pid / hc_count;
    const int s = pid - row * hc_count;
    const int64_t res_row = static_cast<int64_t>(row) * stride_res + s * hc_dim;
    const int64_t out_row = static_cast<int64_t>(row) * stride_out + s * hc_dim;
    const int64_t norm_row = static_cast<int64_t>(row) * stride_norm + s * hc_dim;
    const int64_t r_row = static_cast<int64_t>(row) * stride_routed;
    const int64_t sh_row = static_cast<int64_t>(row) * stride_shared;
    const int w_base = weight_shared ? 0 : s * hc_dim;

    const bool has_shared = (shared != nullptr);
    const float sg = has_shared ? dev_sigmoid(__bfloat162float(ld_global_ca_bf16(&shared_gate[row]))) : 0.0f;
    const float inj_scale = (injection != nullptr)
        ? 2.0f * dev_sigmoid(__bfloat162float(ld_global_ca_bf16(&injection[static_cast<int64_t>(row) * stride_inj + s])) /
                             static_cast<float>(hc_count))
        : 1.0f;

    float sum_sq = 0.0f;
    for (int col = threadIdx.x; col < hc_dim; col += kThreads) {
        float b = __bfloat162float(ld_global_ca_bf16(&routed[r_row + col]));
        if (has_shared) {
            b = fmaf(sg, __bfloat162float(ld_global_ca_bf16(&shared[sh_row + col])), b);
        }
        b *= inj_scale;
        const float r = __bfloat162float(ld_global_ca_bf16(&residual[res_row + col]));
        const __nv_bfloat16 c = __float2bfloat16_rn(r + b);
        out_residual[out_row + col] = c;
        const float cf = __bfloat162float(c);
        sum_sq = fmaf(cf, cf, sum_sq);
    }
    sum_sq = block_reduce_sum<kThreads>(sum_sq, smem);
    const float rrms = rsqrtf(sum_sq / static_cast<float>(hc_dim) + eps);

    for (int col = threadIdx.x; col < hc_dim; col += kThreads) {
        const float cf = __bfloat162float(ld_global_ca_bf16(&out_residual[out_row + col]));
        const float n = cf * rrms;
        const float w = __bfloat162float(norm_weight[w_base + col]);
        out_norm[norm_row + col] = __float2bfloat16_rn(fmaf(n, w, n));
    }
}

// 低延迟小/中批量快速路径（dim == 256，hc_count == 4，M <= 512）：
// 每个词元 1 个线程块 x 128 线程 x 2 个 BF16，单指令 dev_sigmoid_fast，寄存器 14，无栈帧、无本地内存。
__global__ __launch_bounds__(128, 12) void hc_silu_vec2_kernel(
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    int stride_x,
    int stride_y) {
    const int row = blockIdx.x;
    const int col = threadIdx.x * 2;
    const uint32_t u = ld_global_en_u32(x + static_cast<int64_t>(row) * stride_x + col);
    const float2 f = __bfloat1622float2(unpack_u32_bf162(u));
    const float v0 = f.x * 0.25f;
    const float v1 = f.y * 0.25f;
    *reinterpret_cast<uint32_t*>(y + static_cast<int64_t>(row) * stride_y + col) =
        pack_bf162_u32(__floats2bfloat162_rn(v0 * dev_sigmoid_fast(v0), v1 * dev_sigmoid_fast(v1)));
}

// dim == 256 的向量化快速路径（大批量预填充 M > 512 或 hc_count != 4）：
// 每个线程块处理 4 行（每个线程束 1 行，每线程 8 个 BF16），一致性 L1 正常缓存读取，dev_sigmoid_fast。
template <bool kHc4>
__global__ __launch_bounds__(128, 8) void hc_silu_vec256_kernel(
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    int num_tokens,
    int stride_x,
    int stride_y,
    int hc_count) {
    constexpr int kRowsPerBlock = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsPerBlock + warp;
    if (row >= num_tokens) {
        return;
    }
    const int col = lane * 8;
    const float inv_hc = kHc4 ? 0.25f : (1.0f / static_cast<float>(hc_count));
    const uint4 xv = ld_global_en_u4(x + static_cast<int64_t>(row) * stride_x + col);
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    uint32_t yw[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(unpack_u32_bf162(xw[i]));
        const float v0 = f.x * inv_hc;
        const float v1 = f.y * inv_hc;
        yw[i] = pack_bf162_u32(__floats2bfloat162_rn(v0 * dev_sigmoid_fast(v0), v1 * dev_sigmoid_fast(v1)));
    }
    *reinterpret_cast<uint4*>(y + static_cast<int64_t>(row) * stride_y + col) =
        make_uint4(yw[0], yw[1], yw[2], yw[3]);
}

__global__ void hc_silu_kernel(
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    int stride_x,
    int stride_y,
    int dim,
    int hc_count) {
    const int row = blockIdx.x;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        const float v = __bfloat162float(x[static_cast<int64_t>(row) * stride_x + col]) * inv_hc;
        y[static_cast<int64_t>(row) * stride_y + col] = __float2bfloat16_rn(v * dev_sigmoid(v));
    }
}

// Vectorized BF16x2 split-D fast path for hc_dim == 2048, hc_count == 4, M <= 256 (decode + medium batch).
// kSplitD=16（M <= 16）：每行 16 个线程块 x 64 线程 -> 16..256 个线程块分布到 188 个 SM。
// kSplitD=8（17..256）：每行 8 个线程块 x 128 线程 -> 136..2048 个线程块分布到 188 个 SM。
// Single-MUFU dev_sigmoid_fast, coherent L1::evict_normal, REG:24, BAR:0, STACK:0, LOCAL:0.
template <int kSplitD>
__global__ __launch_bounds__(1024 / kSplitD, 12) void hc_gate_mix_vec2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ y,
    int stride_x,
    int stride_gate,
    int stride_y) {
    constexpr int kHcDim = 2048;
    constexpr int kStreams = 4;
    constexpr int kThreads = 1024 / kSplitD;
    const int row = blockIdx.x;
    const int col = (blockIdx.y * kThreads + threadIdx.x) * 2;
    const __nv_bfloat16* x_base = x + static_cast<int64_t>(row) * stride_x + col;
    const __nv_bfloat16* g_base = gate + static_cast<int64_t>(row) * stride_gate + col;

    uint32_t g_u[kStreams];
    uint32_t x_u[kStreams];
    #pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        g_u[s] = ld_global_en_u32(g_base + s * kHcDim);
        x_u[s] = ld_global_en_u32(x_base + s * kHcDim);
    }

    float a0 = 0.0f;
    float a1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float2 gf = __bfloat1622float2(unpack_u32_bf162(g_u[s]));
        const float2 xf = __bfloat1622float2(unpack_u32_bf162(x_u[s]));
        a0 = fmaf(dev_sigmoid_fast(gf.x), xf.x, a0);
        a1 = fmaf(dev_sigmoid_fast(gf.y), xf.y, a1);
    }
    *reinterpret_cast<uint32_t*>(y + static_cast<int64_t>(row) * stride_y + col) =
        pack_bf162_u32(__floats2bfloat162_rn(a0 * 0.25f, a1 * 0.25f));
}

// Native SM120 256-bit fast path for prefill (M > 256).
// kUseL2Ef=false（257..2048）：工作集 <= 72 MiB 可放入 128 MiB 二级缓存，使用正常缓存 256 位宽一致性读取。
// kUseL2Ef=true（M > 2048）：工作集超出 128 MiB 二级缓存，使用 L1+L2 用后即释放的 256 位宽读取（无额外统一寄存器开销），
//   让只读一次的流式 x/gate 为输出 y 腾出二级缓存。
// 调度采用 kSplitD=4、kRowMajorGrid=true（每个线程块 1 个线程束，共 M*4 个按行连续排列的线程块）。
template <int kSplitD, bool kRowMajorGrid, bool kUseL2Ef>
__global__ __launch_bounds__(128 / kSplitD, (kSplitD == 4) ? 24 : 16) void hc_gate_mix_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ y,
    int stride_x,
    int stride_gate,
    int stride_y) {
    constexpr int kHcDim = 2048;
    constexpr int kStreams = 4;
    constexpr int kThreads = 128 / kSplitD;
    const int row = kRowMajorGrid ? (static_cast<int>(blockIdx.x) / kSplitD) : static_cast<int>(blockIdx.x);
    const int blk_d = kRowMajorGrid ? (static_cast<int>(blockIdx.x) % kSplitD) : static_cast<int>(blockIdx.y);
    const int col = (blk_d * kThreads + threadIdx.x) * 16;
    const __nv_bfloat16* x_base = x + static_cast<int64_t>(row) * stride_x + col;
    const __nv_bfloat16* g_base = gate + static_cast<int64_t>(row) * stride_gate + col;
    auto ld_in = [](const void* ptr) -> u32x8 {
        if constexpr (kUseL2Ef) return ld_global_ef_efl2_v8(ptr);
        else return ld_global_en_v8(ptr);
    };

    float acc[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
    u32x8 gs = ld_in(g_base);
    u32x8 xs = ld_in(x_base);
    #pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        u32x8 gs_nxt, xs_nxt;
        if (s + 1 < kStreams) {
            gs_nxt = ld_in(g_base + (s + 1) * kHcDim);
            xs_nxt = ld_in(x_base + (s + 1) * kHcDim);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 gf = __bfloat1622float2(unpack_u32_bf162(gs.x[i]));
            const float2 xf = __bfloat1622float2(unpack_u32_bf162(xs.x[i]));
            acc[i * 2 + 0] = fmaf(dev_sigmoid_fast(gf.x), xf.x, acc[i * 2 + 0]);
            acc[i * 2 + 1] = fmaf(dev_sigmoid_fast(gf.y), xf.y, acc[i * 2 + 1]);
        }
        if (s + 1 < kStreams) {
            gs = gs_nxt;
            xs = xs_nxt;
        }
    }

    u32x8 yv;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        yv.x[i] = pack_bf162_u32(__floats2bfloat162_rn(acc[i * 2 + 0] * 0.25f, acc[i * 2 + 1] * 0.25f));
    }
    st_global_wb_v8(y + static_cast<int64_t>(row) * stride_y + col, yv);
}

// 16B-aligned v4 fallback for hc_dim == 2048, hc_count == 4, M > 256 (prefill).
template <bool kStreamReads = false>
__global__ __launch_bounds__(256, 6) void hc_gate_mix_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ y,
    int stride_x,
    int stride_gate,
    int stride_y) {
    constexpr int kHcDim = 2048;
    constexpr int kStreams = 4;
    const int row = blockIdx.x;
    const int col = threadIdx.x * 8;
    const __nv_bfloat16* x_base = x + static_cast<int64_t>(row) * stride_x + col;
    const __nv_bfloat16* g_base = gate + static_cast<int64_t>(row) * stride_gate + col;

    // 连续发射 128 位宽一致性读取（不走只读缓存），以提高 GDDR7 访存并行度。
    uint4 g_u4[kStreams];
    uint4 x_u4[kStreams];
    #pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        g_u4[s] = kStreamReads ? ld_global_ef256_u4(g_base + s * kHcDim)
                               : ld_global_ca_u4(g_base + s * kHcDim);
        x_u4[s] = kStreamReads ? ld_global_ef256_u4(x_base + s * kHcDim)
                               : ld_global_ca_u4(x_base + s * kHcDim);
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const uint32_t gw[4] = {g_u4[s].x, g_u4[s].y, g_u4[s].z, g_u4[s].w};
        const uint32_t xw[4] = {x_u4[s].x, x_u4[s].y, x_u4[s].z, x_u4[s].w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(unpack_u32_bf162(gw[i]));
            const float2 xf = __bfloat1622float2(unpack_u32_bf162(xw[i]));
            acc[i * 2 + 0] = fmaf(dev_sigmoid_fast(gf.x), xf.x, acc[i * 2 + 0]);
            acc[i * 2 + 1] = fmaf(dev_sigmoid_fast(gf.y), xf.y, acc[i * 2 + 1]);
        }
    }

    uint32_t yw[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        yw[i] = pack_bf162_u32(__floats2bfloat162_rn(acc[i * 2 + 0] * 0.25f, acc[i * 2 + 1] * 0.25f));
    }
    *reinterpret_cast<uint4*>(y + static_cast<int64_t>(row) * stride_y + col) =
        make_uint4(yw[0], yw[1], yw[2], yw[3]);
}

__global__ void hc_gate_mix_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ y,
    int stride_x,
    int stride_gate,
    int stride_y,
    int hc_dim,
    int hc_count,
    float inv_hc) {
    const int row = blockIdx.x;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= hc_dim) {
        return;
    }
    const int64_t x_row = static_cast<int64_t>(row) * stride_x;
    const int64_t g_row = static_cast<int64_t>(row) * stride_gate;
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        const int idx = s * hc_dim + col;
        const float g = dev_sigmoid(__bfloat162float(ld_global_ca_bf16(&gate[g_row + idx])));
        const float v = __bfloat162float(ld_global_ca_bf16(&x[x_row + idx]));
        acc = fmaf(g, v, acc);
    }
    y[static_cast<int64_t>(row) * stride_y + col] = __float2bfloat16_rn(acc * inv_hc);
}

__device__ __forceinline__ uint32_t hc_silu_div4_bf162(uint32_t u) {
    const float2 f = __bfloat1622float2(unpack_u32_bf162(u));
    const float v0 = f.x * 0.25f;
    const float v1 = f.y * 0.25f;
    return pack_bf162_u32(
        __floats2bfloat162_rn(v0 * dev_sigmoid_fast(v0), v1 * dev_sigmoid_fast(v1)));
}

// Fused SM120 BF16 Tensor Core HC SiLU + Up projection [8192, 256] + 4-stream gate_mix -> [M, 2048]
// for M = 1..16, hc_count == 4, hc_dim == 2048, hc_rank == 256.
// Architecture:
//   - 256 个线程块 x 4 个线程束（128 线程）：每个线程束负责全部 4 条流上连续的 2 个输出列
//     （对应 8 行 up_weight：g = 0..7 -> s = g >> 1, c = c_base + (g & 1)）。
//   - 在协作计算 SiLU 和 __syncthreads() 之前先预取前两块 256 位宽权重（w0、w1，绕过 L1 且 L2 用后即释放），
//     将 SiLU 和共享内存搬运延迟完全隐藏在 GDDR7 读取延迟后面。
//   - 无存储体冲突的共享内存 s_x[kMTile][132]（末尾补 4 个 uint32_t）存放四舍五入为 BF16 的 silu(hc_packed / 4)，
//     与 launch_hc_silu 的 BF16 精度边界完全一致；全部 128 个线程协作覆盖 M = 1..16。
//   - 执行 4 次无洗牌 mma4_v8_bf16_f32（严格 IEEE FP32 累加），把输出四舍五入为 BF16 以匹配 gemm_bf16，
//     计算 dev_sigmoid_fast(gate) * hc_norm（一致性 ld_global_en_u32 读取），通过 2 次线程束内洗牌完成 4 流寄存器归约
//     （t = 0..3 正好对应流 s = 0..3，收尾无需共享内存和第二次同步），乘以 0.25f 后按 BF16x2 写回 out。
//   - 寄存器 64，无栈帧、无本地内存、无立即淘汰缓存的写回指令，可变缓冲区不使用只读缓存。
template <int kMTile, bool kPackedAligned32, bool kMultiSlice = false,
          bool kPdlWait = false, bool kPdlTrigger = false, bool kHasAuxCapture = false,
          int kWarps = 4, bool kEarlyTrigger = false>
__global__ __launch_bounds__(
    kWarps * 32,
    (kMTile <= 8) ? (32 / kWarps) : ((kWarps == 4) ? 6 : ((kWarps == 8) ? 3 : 1)))
void hc_silu_up_gate_mix_fused_tc_kernel(
    const __nv_bfloat16* __restrict__ hc_packed,
    const __nv_bfloat16* __restrict__ up_weight,
    const __nv_bfloat16* __restrict__ hc_norm,
    __nv_bfloat16* __restrict__ out,
    int m,
    int stride_packed,
    int stride_norm,
    int stride_out,
    __nv_bfloat16* __restrict__ aux_capture_out,
    int aux_capture_stride) {
    constexpr int kThreads = kWarps * 32;
    constexpr int kHcDim = 2048;
    constexpr int kHcRank = 256;
    __shared__ uint32_t s_x[kMTile][132]; // 末尾补 4 个 uint32_t，消除 8 路共享内存存储体冲突。

    const int m_base = kMultiSlice ? (static_cast<int>(blockIdx.y) * kMTile) : 0;
    const int m_rem = kMultiSlice ? min(kMTile, m - m_base) : m;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3 (also matches output stream index s = 0..3!)
    const int c_base = (blockIdx.x * kWarps + warp_id) * 2;

    const int s_w = g >> 1;
    const int c_w = c_base + (g & 1);
    const __nv_bfloat16* w_row =
        up_weight + static_cast<int64_t>(s_w * kHcDim + c_w) * kHcRank;

    auto ld_w = [&](const __nv_bfloat16* p, uint4& a, uint4& b) {
        if constexpr (kMultiSlice) {
            ld_global_na_enl2_v8(p, a, b);
        } else {
            ld_global_na_ef_v8(p, a, b);
        }
    };

    constexpr bool kPre3 = kPdlWait;
    // 在等待前序核函数完成前先预取只读的 up_weight，使权重 GDDR7 读取延迟
    // 与前序 hc_combine_norm_down_fused 的收尾阶段重叠：
    //   - kPre3（M=1..32 链式提前启动）：在 pdl_wait_primary() 前预取 3/4（K=0..191 = 3.15 MiB），
    //     并在 mma0 后复用已释放的 w0 寄存器发起 w3 读取（M=1..8 寄存器 64，每 SM 8 块；M=9..32 寄存器 79，每 SM 6 块；无栈帧）。
    //   - 非提前启动模式：先预取 1/2（K=0..127），w2/w3 放在 __syncthreads() 后读取。
    uint4 w0a{0u, 0u, 0u, 0u}, w0b{0u, 0u, 0u, 0u};
    uint4 w1a{0u, 0u, 0u, 0u}, w1b{0u, 0u, 0u, 0u};
    uint4 w2a{0u, 0u, 0u, 0u}, w2b{0u, 0u, 0u, 0u};
    if (!kMultiSlice || m_rem > 0) {
        ld_w(w_row + 0 * 64 + t * 16, w0a, w0b);
        ld_w(w_row + 1 * 64 + t * 16, w1a, w1b);
        if constexpr (kPre3) {
            ld_w(w_row + 2 * 64 + t * 16, w2a, w2b);
        }
    }

    // Strictly wait for primary producer grid completion before reading ANY mutable buffer
    // (hc_packed or hc_norm).
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    if constexpr (kMultiSlice) {
        if (m_rem <= 0) {
            if constexpr (kPdlTrigger) {
                pdl_trigger_launch();
            }
            return;
        }
    }

    const bool valid_m0 = (g < m_rem);
    const bool valid_m1 = (kMTile == 16) && (g + 8 < m_rem);
    uint32_t hn0 = 0u;
    uint32_t hn1 = 0u;
    if constexpr (kMTile <= 8) {
        if (valid_m0) {
            hn0 = ld_global_en_u32(
                hc_norm + static_cast<int64_t>(m_base + g) * stride_norm + t * kHcDim + c_base);
        }
    }

    // 协作一致性读取 hc_packed[m_base..m_base+m_rem-1, 0..255]，计算 BF16 silu(v / 4) 并写入共享内存。
    // 编译期模板特化可消除 kMTile>=8 时用不到的 m_rem<=2 / m_rem<=4 分支，将编译后的显卡指令数量减半以上。
    if constexpr (!kPackedAligned32) {
        const int total_u4 = m_rem * 32;
        for (int idx = threadIdx.x; idx < total_u4; idx += kThreads) {
            const int rm = idx >> 5;
            const int rk8 = idx & 31;
            const uint4 raw = ld_global_en_u4(
                hc_packed + static_cast<int64_t>(m_base + rm) * stride_packed + rk8 * 8);
            const uint4 a = make_uint4(
                hc_silu_div4_bf162(raw.x),
                hc_silu_div4_bf162(raw.y),
                hc_silu_div4_bf162(raw.z),
                hc_silu_div4_bf162(raw.w));
            *reinterpret_cast<uint4*>(&s_x[rm][rk8 * 4]) = a;
        }
    } else if constexpr (kMTile <= 4) {
        if (m_rem <= 2) {
            // 128 threads x 2 BF16/thread -> 100% thread utilization at M=1,2.
            for (int rm = 0; rm < m_rem; ++rm) {
                const uint32_t raw = ld_global_en_u32(
                    hc_packed + static_cast<int64_t>(m_base + rm) * stride_packed + threadIdx.x * 2);
                s_x[rm][threadIdx.x] = hc_silu_div4_bf162(raw);
            }
        } else {
            // 每行 32 个 uint4 块（每块 8 个 BF16），128 个线程每步处理 4 行，使用合并的 128 位宽共享内存写入。
            const int total_u4 = m_rem * 32;
            for (int idx = threadIdx.x; idx < total_u4; idx += kThreads) {
                const int rm = idx >> 5;
                const int rk8 = idx & 31;
                const uint4 raw = ld_global_en_u4(
                    hc_packed + static_cast<int64_t>(m_base + rm) * stride_packed + rk8 * 8);
                const uint4 a = make_uint4(
                    hc_silu_div4_bf162(raw.x),
                    hc_silu_div4_bf162(raw.y),
                    hc_silu_div4_bf162(raw.z),
                    hc_silu_div4_bf162(raw.w));
                *reinterpret_cast<uint4*>(&s_x[rm][rk8 * 4]) = a;
            }
        }
    } else {
        // 16 256-bit chunks/row (16 BF16/chunk); when kThreads >= kMTile*16 (e.g. 256T/512T) -> zero-loop!
        const int total_v8 = m_rem * 16;
        if constexpr (kThreads >= kMTile * 16) {
            if (static_cast<int>(threadIdx.x) < total_v8) {
                const int rm = threadIdx.x >> 4;
                const int rk16 = threadIdx.x & 15;
                const u32x8 raw = ld_global_en_v8(
                    hc_packed + static_cast<int64_t>(m_base + rm) * stride_packed + rk16 * 16);
                const uint4 a = make_uint4(
                    hc_silu_div4_bf162(raw.x[0]),
                    hc_silu_div4_bf162(raw.x[1]),
                    hc_silu_div4_bf162(raw.x[2]),
                    hc_silu_div4_bf162(raw.x[3]));
                const uint4 b = make_uint4(
                    hc_silu_div4_bf162(raw.x[4]),
                    hc_silu_div4_bf162(raw.x[5]),
                    hc_silu_div4_bf162(raw.x[6]),
                    hc_silu_div4_bf162(raw.x[7]));
                const int off = rk16 * 8;
                *reinterpret_cast<uint4*>(&s_x[rm][off]) = a;
                *reinterpret_cast<uint4*>(&s_x[rm][off + 4]) = b;
            }
        } else {
            for (int idx = threadIdx.x; idx < total_v8; idx += kThreads) {
                const int rm = idx >> 4;
                const int rk16 = idx & 15;
                const u32x8 raw = ld_global_en_v8(
                    hc_packed + static_cast<int64_t>(m_base + rm) * stride_packed + rk16 * 16);
                const uint4 a = make_uint4(
                    hc_silu_div4_bf162(raw.x[0]),
                    hc_silu_div4_bf162(raw.x[1]),
                    hc_silu_div4_bf162(raw.x[2]),
                    hc_silu_div4_bf162(raw.x[3]));
                const uint4 b = make_uint4(
                    hc_silu_div4_bf162(raw.x[4]),
                    hc_silu_div4_bf162(raw.x[5]),
                    hc_silu_div4_bf162(raw.x[6]),
                    hc_silu_div4_bf162(raw.x[7]));
                const int off = rk16 * 8;
                *reinterpret_cast<uint4*>(&s_x[rm][off]) = a;
                *reinterpret_cast<uint4*>(&s_x[rm][off + 4]) = b;
            }
        }
    }
    __syncthreads();

    // Issue remaining weight chunks (w2, w3 when !kPre3; w3 is pipelined after mma0 when kPre3).
    uint4 w3a{0u, 0u, 0u, 0u}, w3b{0u, 0u, 0u, 0u};
    if constexpr (!kPre3) {
        ld_w(w_row + 2 * 64 + t * 16, w2a, w2b);
        ld_w(w_row + 3 * 64 + t * 16, w3a, w3b);
    }
    if constexpr (kMTile == 16) {
        if (valid_m0) {
            hn0 = ld_global_en_u32(
                hc_norm + static_cast<int64_t>(m_base + g) * stride_norm + t * kHcDim + c_base);
        }
        if (valid_m1) {
            hn1 = ld_global_en_u32(
                hc_norm + static_cast<int64_t>(m_base + g + 8) * stride_norm + t * kHcDim + c_base);
        }
    }

    auto ld_sx = [&](int rm, int k_step, uint4& a, uint4& b) {
        const int off = k_step * 32 + t * 8;
        a = *reinterpret_cast<const uint4*>(&s_x[rm][off]);
        b = *reinterpret_cast<const uint4*>(&s_x[rm][off + 4]);
    };

    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;
    uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
    uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};

    if (valid_m0) ld_sx(g, 0, x0a, x0b);
    if constexpr (kMTile == 16) {
        if (valid_m1) ld_sx(g + 8, 0, x1a, x1b);
    }
    mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, w0a, w0b);
    if constexpr (kPre3) {
        // w0a/w0b are now dead: reuse their registers for w3 (K = 192..255) to keep REG <= 64.
        ld_w(w_row + 3 * 64 + t * 16, w0a, w0b);
    }
    // Start the consumer's immutable weight prefetch while the final K
    // chunk is in flight. Its activation reads still wait for all our CTAs.
    if constexpr (kPdlTrigger && kEarlyTrigger) pdl_trigger_launch();

    if (valid_m0) ld_sx(g, 1, x0a, x0b);
    if constexpr (kMTile == 16) {
        if (valid_m1) ld_sx(g + 8, 1, x1a, x1b);
    }
    mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, w1a, w1b);

    if (valid_m0) ld_sx(g, 2, x0a, x0b);
    if constexpr (kMTile == 16) {
        if (valid_m1) ld_sx(g + 8, 2, x1a, x1b);
    }
    mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, w2a, w2b);

    if (valid_m0) ld_sx(g, 3, x0a, x0b);
    if constexpr (kMTile == 16) {
        if (valid_m1) ld_sx(g + 8, 3, x1a, x1b);
    }
    if constexpr (kPre3) {
        mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, w0a, w0b);
    } else {
        mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, w3a, w3b);
    }

    // 在收尾前通知依赖提前启动的下游核函数（如 gemm_bf16_pdl GDN/QSA in_proj）。
    if constexpr (kPdlTrigger && !kEarlyTrigger) {
        pdl_trigger_launch();
    }

    // Epilogue: exact BF16 logit rounding + 4-stream gate_mix via 2 warp shuffles across t = 0..3.
    {
        const float2 gf = __bfloat1622float2(__floats2bfloat162_rn(c0, c1));
        const float2 xf = __bfloat1622float2(unpack_u32_bf162(hn0));
        float p0 = dev_sigmoid_fast(gf.x) * xf.x;
        float p1 = dev_sigmoid_fast(gf.y) * xf.y;
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 2);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 2);
        if (t == 0 && valid_m0) {
            const uint32_t out_val =
                pack_bf162_u32(__floats2bfloat162_rn(p0 * 0.25f, p1 * 0.25f));
            *reinterpret_cast<uint32_t*>(
                out + static_cast<int64_t>(m_base + g) * stride_out + c_base) = out_val;
            if constexpr (kHasAuxCapture) {
                *reinterpret_cast<uint32_t*>(
                    aux_capture_out + static_cast<int64_t>(m_base + g) * aux_capture_stride + c_base) = out_val;
            }
        }
    }
    if constexpr (kMTile == 16) {
        const float2 gf = __bfloat1622float2(__floats2bfloat162_rn(c2, c3));
        const float2 xf = __bfloat1622float2(unpack_u32_bf162(hn1));
        float p0 = dev_sigmoid_fast(gf.x) * xf.x;
        float p1 = dev_sigmoid_fast(gf.y) * xf.y;
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 2);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 2);
        if (t == 0 && valid_m1) {
            const uint32_t out_val =
                pack_bf162_u32(__floats2bfloat162_rn(p0 * 0.25f, p1 * 0.25f));
            *reinterpret_cast<uint32_t*>(
                out + static_cast<int64_t>(m_base + g + 8) * stride_out + c_base) = out_val;
            if constexpr (kHasAuxCapture) {
                *reinterpret_cast<uint32_t*>(
                    aux_capture_out + static_cast<int64_t>(m_base + g + 8) * aux_capture_stride + c_base) = out_val;
            }
        }
    }
}

// Zero-spill SM120 BF16 Tensor Core fused HC SiLU + Up + GateMix for M = 17..64.
// Grid: (256, ceil(M / 32)), Block: 128 (4 warps x 2 cols = 8 output cols per CTA).
// Each CTA owns one M-slice of up to 32 rows (m_base = blockIdx.y * 32, m_rem = min(32, m - m_base))
// and reuses each loaded up_weight chunk (w0..w3) across BOTH 16-row M-halves using strict IEEE FP32
// mma4_v8_bf16_f32 -> reads 4 MiB up_weight ONCE per 32 tokens, ZERO [M, 8192] hc_up_out DRAM!
// When kRetainL2 == true (M > 32, 2 M-slices), up_weight uses L1::no_allocate.L2::evict_normal so the
// 2nd M-slice hits 100% in SM120's 128 MiB L2 cache. Matches hc_silu_up_gate_mix_fused_tc_kernel bit-for-bit.
template <bool kPackedAligned32, bool kRetainL2, bool kPdlWait = false,
          bool kPdlTrigger = false, bool kHasAuxCapture = false>
__global__ __launch_bounds__(128, 6) void hc_silu_up_gate_mix_fused_tc_m32_kernel(
    const __nv_bfloat16* __restrict__ hc_packed,
    const __nv_bfloat16* __restrict__ up_weight,
    const __nv_bfloat16* __restrict__ hc_norm,
    __nv_bfloat16* __restrict__ out,
    int m,
    int stride_packed,
    int stride_norm,
    int stride_out,
    __nv_bfloat16* __restrict__ aux_capture_out,
    int aux_capture_stride) {
    constexpr int kHcDim = 2048;
    constexpr int kHcRank = 256;
    __shared__ uint32_t s_x[32][132]; // 16,896 B SMEM (+4 u32 pad eliminates bank conflicts).

    const int m_base = blockIdx.y * 32;
    const int m_rem = min(32, m - m_base);
    if (m_rem <= 0) {
        if constexpr (kPdlWait) {
            pdl_wait_primary();
        }
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3 (also matches output stream index s = 0..3)
    const int c_base = (blockIdx.x * 4 + warp_id) * 2;

    const int s_w = g >> 1;
    const int c_w = c_base + (g & 1);
    const __nv_bfloat16* w_row =
        up_weight + static_cast<int64_t>(s_w * kHcDim + c_w) * kHcRank;

    auto ld_w = [&](const __nv_bfloat16* p, uint4& a, uint4& b) {
        if constexpr (kRetainL2) {
            ld_global_na_enl2_v8(p, a, b);
        } else {
            ld_global_na_ef_v8(p, a, b);
        }
    };

    // 在 pdl_wait_primary() 之前预取不可变 up_weight 的前半部分（K = 0..127）
    // （严禁在 pdl_wait_primary() 之前读取可变的 hc_packed 或 hc_norm）。
    uint4 w0a, w0b, w1a, w1b;
    ld_w(w_row + 0 * 64 + t * 16, w0a, w0b);
    ld_w(w_row + 1 * 64 + t * 16, w1a, w1b);

    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    // Cooperative coherent read of hc_packed[m_base .. m_base + m_rem - 1, 0..255] -> BF16 silu(v / 4) in SMEM.
    if constexpr (!kPackedAligned32) {
        const int total_u4 = m_rem * 32;
        for (int idx = threadIdx.x; idx < total_u4; idx += 128) {
            const int rm = idx >> 5;
            const int rk8 = idx & 31;
            const uint4 raw = ld_global_en_u4(
                hc_packed + static_cast<int64_t>(m_base + rm) * stride_packed + rk8 * 8);
            const uint4 a = make_uint4(
                hc_silu_div4_bf162(raw.x),
                hc_silu_div4_bf162(raw.y),
                hc_silu_div4_bf162(raw.z),
                hc_silu_div4_bf162(raw.w));
            *reinterpret_cast<uint4*>(&s_x[rm][rk8 * 4]) = a;
        }
    } else {
        const int total_v8 = m_rem * 16;
        for (int idx = threadIdx.x; idx < total_v8; idx += 128) {
            const int rm = idx >> 4;
            const int rk16 = idx & 15;
            const u32x8 raw = ld_global_en_v8(
                hc_packed + static_cast<int64_t>(m_base + rm) * stride_packed + rk16 * 16);
            const uint4 a = make_uint4(
                hc_silu_div4_bf162(raw.x[0]),
                hc_silu_div4_bf162(raw.x[1]),
                hc_silu_div4_bf162(raw.x[2]),
                hc_silu_div4_bf162(raw.x[3]));
            const uint4 b = make_uint4(
                hc_silu_div4_bf162(raw.x[4]),
                hc_silu_div4_bf162(raw.x[5]),
                hc_silu_div4_bf162(raw.x[6]),
                hc_silu_div4_bf162(raw.x[7]));
            const int off = rk16 * 8;
            *reinterpret_cast<uint4*>(&s_x[rm][off]) = a;
            *reinterpret_cast<uint4*>(&s_x[rm][off + 4]) = b;
        }
    }
    __syncthreads();

    const bool valid_m0 = (g < m_rem);
    const bool valid_m1 = (g + 8 < m_rem);
    const bool has_hi_half = (m_rem > 16);
    const bool valid_m2 = (g + 16 < m_rem);
    const bool valid_m3 = (g + 24 < m_rem);

    auto ld_sx = [&](int rm, int k_step, uint4& a, uint4& b) {
        const int off = k_step * 32 + t * 8;
        a = *reinterpret_cast<const uint4*>(&s_x[rm][off]);
        b = *reinterpret_cast<const uint4*>(&s_x[rm][off + 4]);
    };

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    auto step_k = [&](int k_step, uint4 wa, uint4 wb) {
        {
            uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
            uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
            if (valid_m0) ld_sx(g, k_step, x0a, x0b);
            if (valid_m1) ld_sx(g + 8, k_step, x1a, x1b);
            mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa, wb);
        }
        if (has_hi_half) {
            uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
            uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
            if (valid_m2) ld_sx(g + 16, k_step, x0a, x0b);
            if (valid_m3) ld_sx(g + 24, k_step, x1a, x1b);
            mma4_v8_bf16_f32(d0, d1, d2, d3, x0a, x0b, x1a, x1b, wa, wb);
        }
    };

    // 2-deep staggered weight prefetch keeps REG <= 80 while overlapping every weight load with MMAs:
    // w0/w1 are already in flight from before pdl_wait_primary(); issue w2 as soon as w0 is consumed,
    // then issue w3 + hc_norm as soon as w1 is consumed.
    step_k(0, w0a, w0b);
    uint4 w2a, w2b;
    ld_w(w_row + 2 * 64 + t * 16, w2a, w2b);

    step_k(1, w1a, w1b);
    uint4 w3a, w3b;
    ld_w(w_row + 3 * 64 + t * 16, w3a, w3b);

    const int64_t norm_col_off = static_cast<int64_t>(t * kHcDim + c_base);
    uint32_t hn0 = 0u, hn1 = 0u, hn2 = 0u, hn3 = 0u;
    if (valid_m0) {
        hn0 = ld_global_en_u32(
            hc_norm + static_cast<int64_t>(m_base + g) * stride_norm + norm_col_off);
    }
    if (valid_m1) {
        hn1 = ld_global_en_u32(
            hc_norm + static_cast<int64_t>(m_base + g + 8) * stride_norm + norm_col_off);
    }
    if (has_hi_half) {
        if (valid_m2) {
            hn2 = ld_global_en_u32(
                hc_norm + static_cast<int64_t>(m_base + g + 16) * stride_norm + norm_col_off);
        }
        if (valid_m3) {
            hn3 = ld_global_en_u32(
                hc_norm + static_cast<int64_t>(m_base + g + 24) * stride_norm + norm_col_off);
        }
    }

    step_k(2, w2a, w2b);
    step_k(3, w3a, w3b);

    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }

    auto emit_row = [&](float r0, float r1, uint32_t hn, int rm, bool valid) {
        const float2 gf = __bfloat1622float2(__floats2bfloat162_rn(r0, r1));
        const float2 xf = __bfloat1622float2(unpack_u32_bf162(hn));
        float p0 = dev_sigmoid_fast(gf.x) * xf.x;
        float p1 = dev_sigmoid_fast(gf.y) * xf.y;
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 2);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 2);
        if (t == 0 && valid) {
            const uint32_t out_val =
                pack_bf162_u32(__floats2bfloat162_rn(p0 * 0.25f, p1 * 0.25f));
            *reinterpret_cast<uint32_t*>(
                out + static_cast<int64_t>(m_base + rm) * stride_out + c_base) = out_val;
            if constexpr (kHasAuxCapture) {
                *reinterpret_cast<uint32_t*>(
                    aux_capture_out + static_cast<int64_t>(m_base + rm) * aux_capture_stride + c_base) = out_val;
            }
        }
    };

    emit_row(c0, c1, hn0, g, valid_m0);
    emit_row(c2, c3, hn1, g + 8, valid_m1);
    if (has_hi_half) {
        emit_row(d0, d1, hn2, g + 16, valid_m2);
        emit_row(d2, d3, hn3, g + 24, valid_m3);
    }
}

// launch_hc_silu_up_gate_mix_fused 的通用回退实现（支持任意 M、形状或对齐）。
// 严格保留 BF16 舍入边界，可变缓冲区使用一致性读取（不使用只读缓存），无本地内存。
__global__ void hc_silu_up_gate_mix_generic_kernel(
    const __nv_bfloat16* __restrict__ hc_packed,
    const __nv_bfloat16* __restrict__ up_weight,
    const __nv_bfloat16* __restrict__ hc_norm,
    __nv_bfloat16* __restrict__ out,
    int stride_packed,
    int stride_norm,
    int stride_out,
    int hc_dim,
    int hc_count,
    int hc_rank,
    float inv_hc,
    __nv_bfloat16* __restrict__ aux_capture_out,
    int aux_capture_stride) {
    const int row = blockIdx.x;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= hc_dim) {
        return;
    }
    const __nv_bfloat16* p_row = hc_packed + static_cast<int64_t>(row) * stride_packed;
    const __nv_bfloat16* n_row = hc_norm + static_cast<int64_t>(row) * stride_norm;

    float mix_acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        const __nv_bfloat16* w_row =
            up_weight + static_cast<int64_t>(s * hc_dim + col) * hc_rank;
        float dot = 0.0f;
        for (int k = 0; k < hc_rank; ++k) {
            const float raw = __bfloat162float(__ushort_as_bfloat16(ld_global_en_u16(p_row + k)));
            const float v = raw * inv_hc;
            const float act = __bfloat162float(__float2bfloat16_rn(v * dev_sigmoid(v)));
            const float w = __bfloat162float(__ldg(w_row + k));
            dot = fmaf(act, w, dot);
        }
        const float gate_f = __bfloat162float(__float2bfloat16_rn(dot));
        const float x_f = __bfloat162float(
            __ushort_as_bfloat16(ld_global_en_u16(n_row + s * hc_dim + col)));
        mix_acc = fmaf(dev_sigmoid(gate_f), x_f, mix_acc);
    }
    const __nv_bfloat16 out_val = __float2bfloat16_rn(mix_acc * inv_hc);
    out[static_cast<int64_t>(row) * stride_out + col] = out_val;
    if (aux_capture_out != nullptr) {
        aux_capture_out[static_cast<int64_t>(row) * aux_capture_stride + col] = out_val;
    }
}

// 链式提前启动的 SM120 Cluster-K=4 BF16 Tensor Core HC down_inject 矩阵乘（M = 1..16）。
// 前置调用为 launch_hc_combine_norm_pdl(..., pdl_trigger=true)：
//   - 网格：dim3(ceil(out_rows/8), 4)，out_rows=272 时为 34 x 4 = 136 个线程块（256 时为 128 个），
//     留出 52..60 个 SM 供上游 combine_norm 和下游 hc_silu_up_gate_mix_fused 并行常驻
//     （下游在我们的共享内存线程束归约和 4 块分布式共享内存集群收尾期间预取 3/4 的 up_weight）。
//   - 线程块：512 线程（16 个线程束，每块 K=2048，每线程束 K=128 = 2 次 k64 步）。在 pdl_wait_primary() 之前
//     通过 256 位宽 ld_global_na_ef_v8 预取 100% 的 4.46 MiB down_weight。
//   - 相比 Cluster-8，集群规模减半（4 vs 8）、共享内存减半（M<=4 为 3.2 KiB，M<=8 为 5.4 KiB，M<=16 为 9.7 KiB）；
//     使用确定性 4 块 float4 分布式共享内存树形归约 ((v0+v2)+(v1+v3))。
//   - 严格 IEEE FP32 累加，寄存器 48（M<=8）/ 60（M<=16），无栈帧、无本地内存、无立即淘汰缓存的写回指令、无 TF32。
template <int kSliceM, bool kPdlWait = true, bool kPdlTrigger = false,
          bool kEarlyTrigger = false>
__global__ __cluster_dims__(1, 4, 1)
__launch_bounds__(512, 2) void hc_down_c4_bn8_tc_kernel(
    const __nv_bfloat16* __restrict__ out_norm,
    const __nv_bfloat16* __restrict__ down_weight,
    __nv_bfloat16* __restrict__ out_packed,
    int m_actual,
    int out_rows,
    int stride_norm,
    int stride_packed) {
    static_assert(kSliceM == 4 || kSliceM == 8 || kSliceM == 16);
    constexpr int kBN = 8;
    __shared__ float s_wred[16][kSliceM][kBN];
    __shared__ alignas(16) float s_cta[kSliceM][kBN];

    auto cluster = cg::this_cluster();
    const int rank = static_cast<int>(blockIdx.y);
    const int n_base = static_cast<int>(blockIdx.x) * kBN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_warp = rank * 2048 + warp * 128;

    // 在 pdl_wait_primary() 之前预取全部不可变 down_weight（两个 k64 步），
    // 使 GDDR7 流式读取与上游 combine_norm 重叠执行。
    uint4 wa0{0u, 0u, 0u, 0u}, wb0{0u, 0u, 0u, 0u};
    uint4 wa1{0u, 0u, 0u, 0u}, wb1{0u, 0u, 0u, 0u};
    if (n_base + g < out_rows) {
        const __nv_bfloat16* wp =
            down_weight + static_cast<int64_t>(n_base + g) * 8192 + k_warp + t * 16;
        ld_global_na_ef_v8(wp, wa0, wb0);
        ld_global_na_ef_v8(wp + 64, wa1, wb1);
    }

    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    // Allow up_weight streaming while our activation loads and MMAs run.
    // The consumer still waits for all packed outputs before reading them.
    if constexpr (kPdlTrigger && kEarlyTrigger) pdl_trigger_launch();

    const bool vm0 = (g < m_actual);
    const bool vm1 = (kSliceM == 16) && (g + 8 < m_actual);
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    if constexpr (kSliceM <= 8) {
        uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
        uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
        if (vm0) {
            const __nv_bfloat16* xp =
                out_norm + static_cast<int64_t>(g) * stride_norm + k_warp + t * 16;
            ld_global_en_v8_u4(xp, x0a, x0b);
            ld_global_en_v8_u4(xp + 64, x1a, x1b);
        }
        const uint4 zero_u4{0u, 0u, 0u, 0u};
        mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, zero_u4, zero_u4, wa0, wb0);
        mma4_v8_bf16_f32(c0, c1, c2, c3, x1a, x1b, zero_u4, zero_u4, wa1, wb1);
    } else {
        uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
        uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
        if (vm0) {
            ld_global_en_v8_u4(
                out_norm + static_cast<int64_t>(g) * stride_norm + k_warp + t * 16, x0a, x0b);
        }
        if (vm1) {
            ld_global_en_v8_u4(
                out_norm + static_cast<int64_t>(g + 8) * stride_norm + k_warp + t * 16, x1a, x1b);
        }
        mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa0, wb0);
        if (vm0) {
            ld_global_en_v8_u4(
                out_norm + static_cast<int64_t>(g) * stride_norm + k_warp + 64 + t * 16, x0a, x0b);
        }
        if (vm1) {
            ld_global_en_v8_u4(
                out_norm + static_cast<int64_t>(g + 8) * stride_norm + k_warp + 64 + t * 16, x1a, x1b);
        }
        mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa1, wb1);
    }

    // 矩阵乘完成后立即触发下游核函数（hc_silu_up_gate_mix_fused）提前启动，
    // 使其 up_weight 预取与本核函数的共享内存线程束归约及 4 块分布式共享内存收尾重叠。
    if constexpr (kPdlTrigger && !kEarlyTrigger) {
        pdl_trigger_launch();
    }

    if (vm0) {
        s_wred[warp][g][2 * t]     = c0;
        s_wred[warp][g][2 * t + 1] = c1;
    }
    if constexpr (kSliceM == 16) {
        if (vm1) {
            s_wred[warp][g + 8][2 * t]     = c2;
            s_wred[warp][g + 8][2 * t + 1] = c3;
        }
    }
    __syncthreads();

    const int active = m_actual * kBN;
    if (tid < active) {
        const int rm = tid >> 3;
        const int cn = tid & 7;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            sum += s_wred[w][rm][cn];
        }
        s_cta[rm][cn] = sum;
    }
    cluster.sync();

    const int total_v4 = active >> 2;
    const int v4_per_rank = (total_v4 + 3) >> 2;
    const int vi = rank * v4_per_rank + tid;
    if (tid < v4_per_rank && vi < total_v4) {
        const float4* lp = reinterpret_cast<const float4*>(&s_cta[0][0]);
        float4 v[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            v[r] = (r == rank) ? lp[vi] : cluster.map_shared_rank(lp, r)[vi];
        }
        auto add4 = [](float4 a, float4 b) {
            return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        };
        const float4 tot = add4(add4(v[0], v[2]), add4(v[1], v[3]));
        const int elem = vi << 2;
        const int rm = elem >> 3;
        const int cn = elem & 7;
        __nv_bfloat16* dst =
            out_packed + static_cast<int64_t>(rm) * stride_packed + n_base + cn;
        if (n_base + cn + 3 < out_rows && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                pack_bf162_u32(__floats2bfloat162_rn(tot.x, tot.y)),
                pack_bf162_u32(__floats2bfloat162_rn(tot.z, tot.w)));
        } else {
            const float vals[4] = {tot.x, tot.y, tot.z, tot.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (n_base + cn + k < out_rows) {
                    dst[k] = __float2bfloat16_rn(vals[k]);
                }
            }
        }
    }
    cluster.sync();
}

// 链式提前启动的 SM120 Cluster-K=4 BF16 Tensor Core HC down_inject 矩阵乘（M = 17..32）。
// 前置调用为 launch_hc_combine_norm_pdl(..., pdl_trigger=true)：
//   - 网格：dim3(ceil(out_rows/16), 4, ceil(M/16)) = 17 x 4 x 2 = 136 个线程块（34 个 4 块集群，
//     留出 52 个 SM 供 combine_norm_2stream_vec 和下游 up 核函数并行常驻）。
//   - 相比 Cluster-8 BN=32，集群规模减半（4 vs 8）、共享内存减半（18.4 KiB vs 35.8 KiB）；
//     在 pdl_wait_primary() 前预取 k=0..63 权重，并在每次 mma4_v8_bf16_f32 后将 k=64..127 流水读取到已释放的寄存器
//     （使用 L2::evict_normal，使第 2 个 M 切片在 128 MiB 二级缓存中 100% 命中）。
//   - 确定性 4 块 float4 分布式共享内存归约 ((v0+v2)+(v1+v3))，严格 IEEE FP32 累加，
//     寄存器 64，共享内存 18.4 KiB，无栈帧、无本地内存、无立即淘汰缓存的写回指令、无 TF32。
template <bool kPdlWait = true, bool kPdlTrigger = false>
__global__ __cluster_dims__(1, 4, 1)
__launch_bounds__(512, 2) void hc_down_c4_bn16_2s_tc_kernel(
    const __nv_bfloat16* __restrict__ out_norm,
    const __nv_bfloat16* __restrict__ down_weight,
    __nv_bfloat16* __restrict__ out_packed,
    int m_actual,
    int out_rows,
    int stride_norm,
    int stride_packed) {
    constexpr int kBN = 16;
    __shared__ float s_wred[16][16][kBN];          // 16,384 B
    __shared__ alignas(16) float s_cta[16][kBN];   // 1,024 B

    auto cluster = cg::this_cluster();
    const int rank = static_cast<int>(blockIdx.y);
    const int n_base = static_cast<int>(blockIdx.x) * kBN;
    const int m_base_blk = static_cast<int>(blockIdx.z) * 16;
    const int m_rem = min(16, m_actual - m_base_blk);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_warp = rank * 2048 + warp * 128;

    // 在 pdl_wait_primary() 之前预取不可变 down_weight 的第一个 k64 步。
    uint4 wa0{0u, 0u, 0u, 0u}, wb0{0u, 0u, 0u, 0u};
    uint4 wa1{0u, 0u, 0u, 0u}, wb1{0u, 0u, 0u, 0u};
    if (m_rem > 0) {
        if (n_base + g < out_rows) {
            ld_global_na_enl2_v8(
                down_weight + static_cast<int64_t>(n_base + g) * 8192 + k_warp + t * 16, wa0, wb0);
        }
        if (n_base + 8 + g < out_rows) {
            ld_global_na_enl2_v8(
                down_weight + static_cast<int64_t>(n_base + 8 + g) * 8192 + k_warp + t * 16, wa1, wb1);
        }
    }

    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    if (m_rem <= 0) {
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        cluster.sync();
        cluster.sync();
        return;
    }

    const bool vm0 = (g < m_rem);
    const bool vm1 = (g + 8 < m_rem);
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    {
        uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
        uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
        if (vm0) {
            ld_global_en_v8_u4(
                out_norm + static_cast<int64_t>(m_base_blk + g) * stride_norm + k_warp + t * 16,
                x0a, x0b);
        }
        if (vm1) {
            ld_global_en_v8_u4(
                out_norm + static_cast<int64_t>(m_base_blk + g + 8) * stride_norm + k_warp + t * 16,
                x1a, x1b);
        }
        mma4_v8_bf16_f32(c00, c01, c02, c03, x0a, x0b, x1a, x1b, wa0, wb0);
        if (n_base + g < out_rows) {
            ld_global_na_enl2_v8(
                down_weight + static_cast<int64_t>(n_base + g) * 8192 + k_warp + 64 + t * 16,
                wa0, wb0);
        }
        mma4_v8_bf16_f32(c10, c11, c12, c13, x0a, x0b, x1a, x1b, wa1, wb1);
        if (n_base + 8 + g < out_rows) {
            ld_global_na_enl2_v8(
                down_weight + static_cast<int64_t>(n_base + 8 + g) * 8192 + k_warp + 64 + t * 16,
                wa1, wb1);
        }
    }
    {
        uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
        uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
        if (vm0) {
            ld_global_en_v8_u4(
                out_norm + static_cast<int64_t>(m_base_blk + g) * stride_norm + k_warp + 64 + t * 16,
                x0a, x0b);
        }
        if (vm1) {
            ld_global_en_v8_u4(
                out_norm + static_cast<int64_t>(m_base_blk + g + 8) * stride_norm + k_warp + 64 + t * 16,
                x1a, x1b);
        }
        mma4_v8_bf16_f32(c00, c01, c02, c03, x0a, x0b, x1a, x1b, wa0, wb0);
        mma4_v8_bf16_f32(c10, c11, c12, c13, x0a, x0b, x1a, x1b, wa1, wb1);
    }

    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }

    if (vm0) {
        s_wred[warp][g][2 * t]         = c00;
        s_wred[warp][g][2 * t + 1]     = c01;
        s_wred[warp][g][8 + 2 * t]     = c10;
        s_wred[warp][g][8 + 2 * t + 1] = c11;
    }
    if (vm1) {
        s_wred[warp][g + 8][2 * t]         = c02;
        s_wred[warp][g + 8][2 * t + 1]     = c03;
        s_wred[warp][g + 8][8 + 2 * t]     = c12;
        s_wred[warp][g + 8][8 + 2 * t + 1] = c13;
    }
    __syncthreads();

    const int active = m_rem * kBN;
    if (tid < active) {
        const int rm = tid >> 4;
        const int cn = tid & 15;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            sum += s_wred[w][rm][cn];
        }
        s_cta[rm][cn] = sum;
    }
    cluster.sync();

    const int total_v4 = active >> 2;
    const int v4_per_rank = (total_v4 + 3) >> 2;
    const int vi = rank * v4_per_rank + tid;
    if (tid < v4_per_rank && vi < total_v4) {
        const float4* lp = reinterpret_cast<const float4*>(&s_cta[0][0]);
        float4 v[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            v[r] = (r == rank) ? lp[vi] : cluster.map_shared_rank(lp, r)[vi];
        }
        auto add4 = [](float4 a, float4 b) {
            return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        };
        const float4 tot = add4(add4(v[0], v[2]), add4(v[1], v[3]));
        const int elem = vi << 2;
        const int rm = elem >> 4;
        const int cn = elem & 15;
        __nv_bfloat16* dst =
            out_packed + static_cast<int64_t>(m_base_blk + rm) * stride_packed + n_base + cn;
        if (n_base + cn + 3 < out_rows && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                pack_bf162_u32(__floats2bfloat162_rn(tot.x, tot.y)),
                pack_bf162_u32(__floats2bfloat162_rn(tot.z, tot.w)));
        } else {
            const float vals[4] = {tot.x, tot.y, tot.z, tot.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (n_base + cn + k < out_rows) {
                    dst[k] = __float2bfloat16_rn(vals[k]);
                }
            }
        }
    }
    cluster.sync();
}

// 链式提前启动的 SM120 Cluster-K=4 BF16 Tensor Core HC down_inject 矩阵乘（M = 33..64）。
// 网格：dim3(ceil(out_rows/16), 4, ceil(M/32)) = 136 个线程块（34 个 4 块集群 <= 46，单波次排满）。
// Reuses each down_weight load across 32 rows (2x 16-row M-halves) with L2::evict_normal so
// M-slice 1 hits 100% in 128 MiB L2. REG:64, SMEM:19.5 KiB, STACK:0, LOCAL:0, TF32:0.
template <bool kRetainL2, bool kPdlWait = true, bool kPdlTrigger = false>
__global__ __cluster_dims__(1, 4, 1)
__launch_bounds__(512, 2) void hc_down_c4_16_m32_kernel(
    const __nv_bfloat16* __restrict__ out_norm,
    const __nv_bfloat16* __restrict__ down_weight,
    __nv_bfloat16* __restrict__ out_packed,
    int m_actual,
    int out_rows,
    int stride_norm,
    int stride_packed) {
    constexpr int kBN = 16;
    __shared__ float s_wred[16][16][kBN];          // 16,384 B
    __shared__ alignas(16) float s_cta[32][kBN];   // 2,048 B

    auto cluster = cg::this_cluster();
    const int rank = static_cast<int>(blockIdx.y);
    const int n_base = static_cast<int>(blockIdx.x) * kBN;
    const int m_base_blk = static_cast<int>(blockIdx.z) * 32;
    const int m_rem = min(32, m_actual - m_base_blk);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_warp = rank * 2048 + warp * 128;

    auto ld_w = [&](const __nv_bfloat16* p, uint4& a, uint4& b) {
        if constexpr (kRetainL2) {
            ld_global_na_enl2_v8(p, a, b);
        } else {
            ld_global_na_ef_v8(p, a, b);
        }
    };

    uint4 wa0{0u, 0u, 0u, 0u}, wb0{0u, 0u, 0u, 0u};
    uint4 wa1{0u, 0u, 0u, 0u}, wb1{0u, 0u, 0u, 0u};
    if (m_rem > 0) {
        if (n_base + g < out_rows) {
            ld_w(down_weight + static_cast<int64_t>(n_base + g) * 8192 + k_warp + t * 16, wa0, wb0);
        }
        if (n_base + 8 + g < out_rows) {
            ld_w(down_weight + static_cast<int64_t>(n_base + 8 + g) * 8192 + k_warp + t * 16, wa1, wb1);
        }
    }

    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    if (m_rem <= 0) {
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        cluster.sync();
        cluster.sync();
        return;
    }

    const int m_lo = min(16, m_rem);
    const int m_hi = max(0, m_rem - 16);
    const bool v0 = (g < m_lo);
    const bool v1 = (g + 8 < m_lo);
    const bool v2 = (g < m_hi);
    const bool v3 = (g + 8 < m_hi);

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
    float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;

    auto step_k64 = [&](int k_off, bool prefetch_next) {
        {
            uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
            uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
            if (v0) {
                ld_global_en_v8_u4(
                    out_norm + static_cast<int64_t>(m_base_blk + g) * stride_norm + k_warp + k_off + t * 16,
                    x0a, x0b);
            }
            if (v1) {
                ld_global_en_v8_u4(
                    out_norm + static_cast<int64_t>(m_base_blk + g + 8) * stride_norm + k_warp + k_off + t * 16,
                    x1a, x1b);
            }
            mma4_v8_bf16_f32(a00, a01, a02, a03, x0a, x0b, x1a, x1b, wa0, wb0);
            mma4_v8_bf16_f32(a10, a11, a12, a13, x0a, x0b, x1a, x1b, wa1, wb1);
        }
        if (m_hi > 0) {
            uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
            uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
            if (v2) {
                ld_global_en_v8_u4(
                    out_norm + static_cast<int64_t>(m_base_blk + 16 + g) * stride_norm + k_warp + k_off + t * 16,
                    x0a, x0b);
            }
            if (v3) {
                ld_global_en_v8_u4(
                    out_norm + static_cast<int64_t>(m_base_blk + 16 + g + 8) * stride_norm + k_warp + k_off + t * 16,
                    x1a, x1b);
            }
            mma4_v8_bf16_f32(b00, b01, b02, b03, x0a, x0b, x1a, x1b, wa0, wb0);
            if (prefetch_next && n_base + g < out_rows) {
                ld_w(down_weight + static_cast<int64_t>(n_base + g) * 8192 + k_warp + 64 + t * 16, wa0, wb0);
            }
            mma4_v8_bf16_f32(b10, b11, b12, b13, x0a, x0b, x1a, x1b, wa1, wb1);
            if (prefetch_next && n_base + 8 + g < out_rows) {
                ld_w(down_weight + static_cast<int64_t>(n_base + 8 + g) * 8192 + k_warp + 64 + t * 16, wa1, wb1);
            }
        } else if (prefetch_next) {
            if (n_base + g < out_rows) {
                ld_w(down_weight + static_cast<int64_t>(n_base + g) * 8192 + k_warp + 64 + t * 16, wa0, wb0);
            }
            if (n_base + 8 + g < out_rows) {
                ld_w(down_weight + static_cast<int64_t>(n_base + 8 + g) * 8192 + k_warp + 64 + t * 16, wa1, wb1);
            }
        }
    };
    step_k64(0, true);
    step_k64(64, false);

    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }

    if (v0) {
        s_wred[warp][g][2 * t]         = a00;
        s_wred[warp][g][2 * t + 1]     = a01;
        s_wred[warp][g][8 + 2 * t]     = a10;
        s_wred[warp][g][8 + 2 * t + 1] = a11;
    }
    if (v1) {
        s_wred[warp][g + 8][2 * t]         = a02;
        s_wred[warp][g + 8][2 * t + 1]     = a03;
        s_wred[warp][g + 8][8 + 2 * t]     = a12;
        s_wred[warp][g + 8][8 + 2 * t + 1] = a13;
    }
    __syncthreads();
    if (tid < m_lo * 16) {
        const int rm = tid >> 4;
        const int cn = tid & 15;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            sum += s_wred[w][rm][cn];
        }
        s_cta[rm][cn] = sum;
    }
    if (m_hi > 0) {
        __syncthreads();
        if (v2) {
            s_wred[warp][g][2 * t]         = b00;
            s_wred[warp][g][2 * t + 1]     = b01;
            s_wred[warp][g][8 + 2 * t]     = b10;
            s_wred[warp][g][8 + 2 * t + 1] = b11;
        }
        if (v3) {
            s_wred[warp][g + 8][2 * t]         = b02;
            s_wred[warp][g + 8][2 * t + 1]     = b03;
            s_wred[warp][g + 8][8 + 2 * t]     = b12;
            s_wred[warp][g + 8][8 + 2 * t + 1] = b13;
        }
        __syncthreads();
        if (tid < m_hi * 16) {
            const int rm = tid >> 4;
            const int cn = tid & 15;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                sum += s_wred[w][rm][cn];
            }
            s_cta[16 + rm][cn] = sum;
        }
    }
    cluster.sync();

    const int active_out = m_rem * kBN;
    const int total_v4 = active_out >> 2;
    const int v4_per_rank = (total_v4 + 3) >> 2;
    const int vi = rank * v4_per_rank + tid;
    if (tid < v4_per_rank && vi < total_v4) {
        const int elem = vi << 2;
        const int rm = elem >> 4;
        const int cn = elem & 15;
        const float4* lp = reinterpret_cast<const float4*>(&s_cta[0][0]);
        const float4 r0 = (rank == 0) ? lp[vi] : cluster.map_shared_rank(lp, 0)[vi];
        const float4 r1 = (rank == 1) ? lp[vi] : cluster.map_shared_rank(lp, 1)[vi];
        const float4 r2 = (rank == 2) ? lp[vi] : cluster.map_shared_rank(lp, 2)[vi];
        const float4 r3 = (rank == 3) ? lp[vi] : cluster.map_shared_rank(lp, 3)[vi];
        auto add4 = [](float4 a, float4 b) {
            return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        };
        const float4 tot = add4(add4(r0, r2), add4(r1, r3));
        __nv_bfloat16* dst =
            out_packed + static_cast<int64_t>(m_base_blk + rm) * stride_packed + n_base + cn;
        if (n_base + cn + 3 < out_rows && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                pack_bf162_u32(__floats2bfloat162_rn(tot.x, tot.y)),
                pack_bf162_u32(__floats2bfloat162_rn(tot.z, tot.w)));
        } else {
            const float vals[4] = {tot.x, tot.y, tot.z, tot.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (n_base + cn + k < out_rows) {
                    dst[k] = __float2bfloat16_rn(vals[k]);
                }
            }
        }
    }
    cluster.sync();
}

// Race-free generic fallback matmul (out_norm @ down_weight^T -> out_packed) used when
// launch_hc_combine_norm_down_fused falls back (M > 64, non-32B aligned, aliased, or non-standard geom).
// 严格 FP32 累加，可变输入 out_norm 使用一致性 ld_global_en_u16 读取（不使用只读缓存），无栈帧。
__global__ void hc_down_generic_kernel(
    const __nv_bfloat16* __restrict__ out_norm,
    const __nv_bfloat16* __restrict__ down_weight,
    __nv_bfloat16* __restrict__ out_packed,
    int out_rows,
    int k_dim,
    int stride_norm,
    int stride_packed) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];

    const int m = static_cast<int>(blockIdx.x);
    const int n = static_cast<int>(blockIdx.y);
    if (n >= out_rows) {
        return;
    }
    const __nv_bfloat16* x_row = out_norm + static_cast<int64_t>(m) * stride_norm;
    const __nv_bfloat16* w_row = down_weight + static_cast<int64_t>(n) * k_dim;

    float acc = 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < k_dim; k += kThreads) {
        const float xf = __bfloat162float(__ushort_as_bfloat16(ld_global_en_u16(x_row + k)));
        const float wf = __bfloat162float(__ldg(w_row + k));
        acc = fmaf(xf, wf, acc);
    }
    acc = block_reduce_sum<kThreads>(acc, smem);
    if (threadIdx.x == 0) {
        out_packed[static_cast<int64_t>(m) * stride_packed + n] = __float2bfloat16_rn(acc);
    }
}

// -----------------------------------------------------------------------------
// Layer-1 PLE GPU kernels
// -----------------------------------------------------------------------------

// SM120 原生硬件 E4M3FN -> FP16x2 -> BF16x2 反量化并缩放（out 32 字节对齐，raw_fp8 16 字节对齐）：
// 可变原始 FP8 数据使用正常缓存的 128 位宽一致性读取，只读缩放因子使用只读缓存读取，
// out 使用 256 位宽正常写回存储。寄存器 36，无栈帧、无本地内存。
__global__ __launch_bounds__(64, 12) void ple_fp8_dequant_scale_v8_kernel(
    const uint8_t* __restrict__ raw_fp8,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int64_t total_vec16) {
    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * 64 + threadIdx.x;
    if (vec_idx >= total_vec16) {
        return;
    }
    const float s = __bfloat162float(__ldg(scale));
    const uint4 raw = ld_global_en_u4(raw_fp8 + vec_idx * 16);
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    u32x8 o;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = dev_e4m3x2_to_f32x2(static_cast<uint16_t>(words[i] & 0xFFFFu));
        const float2 f1 = dev_e4m3x2_to_f32x2(static_cast<uint16_t>(words[i] >> 16));
        o.x[i * 2 + 0] = pack_bf162_u32(__floats2bfloat162_rn(f0.x * s, f0.y * s));
        o.x[i * 2 + 1] = pack_bf162_u32(__floats2bfloat162_rn(f1.x * s, f1.y * s));
    }
    st_global_wb_v8(out + vec_idx * 16, o);
}

// 16B-aligned v4 fallback for ple_fp8_dequant_scale (hardware E4M3FN conversion, STACK:0 LOCAL:0).
__global__ __launch_bounds__(64, 12) void ple_fp8_dequant_scale_vec_kernel(
    const uint8_t* __restrict__ raw_fp8,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int64_t total_vec16) {
    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * 64 + threadIdx.x;
    if (vec_idx >= total_vec16) {
        return;
    }
    const float s = __bfloat162float(__ldg(scale));
    const uint4 raw = ld_global_en_u4(raw_fp8 + vec_idx * 16);
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4* out_v = reinterpret_cast<uint4*>(out) + vec_idx * 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t o[4];
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t word = words[h * 2 + w];
            const float2 f0 = dev_e4m3x2_to_f32x2(static_cast<uint16_t>(word & 0xFFFFu));
            const float2 f1 = dev_e4m3x2_to_f32x2(static_cast<uint16_t>(word >> 16));
            o[w * 2 + 0] = pack_bf162_u32(__floats2bfloat162_rn(f0.x * s, f0.y * s));
            o[w * 2 + 1] = pack_bf162_u32(__floats2bfloat162_rn(f1.x * s, f1.y * s));
        }
        out_v[h] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

__global__ void ple_fp8_dequant_scale_kernel(
    const uint8_t* __restrict__ raw_fp8,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int64_t total_elems) {
    const float s = __bfloat162float(__ldg(scale));
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        const float v = __bfloat162float(__float2bfloat16_rn(dev_fp8_e4m3fn_to_f32(ld_global_en_u8(&raw_fp8[idx]))));
        out[idx] = __float2bfloat16_rn(v * s);
    }
}

// SM120 原生 256 位宽（正常缓存一致性读取 / 正常写回存储）PLE 门控，精度舍入与 vLLM ple.py 一致。
// 128 线程 x 16 BF16 = 2048（4 个线程束），3 次同步（由 8 次缩减而来），BF16x2 硬件乘法，
// 提前读取 value 和 norm_conv_w，按流内序排列线程块（t = pid>>2, s = pid&3，使 4 条流在二级缓存中复用 value），
// 可变缓冲不使用只读缓存，寄存器 <= 64，无栈帧、无本地内存。
template <bool kHc4, bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(128, 8) void ple_gate_v8_kernel(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ norm_key_w,
    const __nv_bfloat16* __restrict__ norm_qry_w,
    const __nv_bfloat16* __restrict__ norm_conv_w,
    __nv_bfloat16* __restrict__ gated,
    __nv_bfloat16* __restrict__ normed,
    int stride_key,
    int stride_value,
    int hc_count,
    float eps) {
    constexpr int kH = 2048;
    constexpr float kInvSqrtH = 0.02209708691207961f;  // 1 / sqrt(2048)
    __shared__ float smem[4][4];

    const int pid = blockIdx.x;
    const int t = kHc4 ? (pid >> 2) : (pid / hc_count);
    const int s = kHc4 ? (pid & 3) : (pid - t * hc_count);
    const int dim = kHc4 ? 8192 : (hc_count * kH);
    const int lanes = threadIdx.x * 16;
    const int off = s * kH + lanes;

    const u32x8 nk_v = ld_global_nc_v8(norm_key_w + off);
    const u32x8 nq_v = ld_global_nc_v8(norm_qry_w + off);
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const u32x8 k_v = ld_global_en_v8(key + static_cast<int64_t>(t) * stride_key + off);
    const u32x8 q_v = ld_global_en_v8(hidden + static_cast<int64_t>(t) * dim + off);

    float k_sq = 0.0f, q_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 kf = __bfloat1622float2(unpack_u32_bf162(k_v.x[i]));
        const float2 qf = __bfloat1622float2(unpack_u32_bf162(q_v.x[i]));
        k_sq = fmaf(kf.x, kf.x, fmaf(kf.y, kf.y, k_sq));
        q_sq = fmaf(qf.x, qf.x, fmaf(qf.y, qf.y, q_sq));
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    k_sq = warp_reduce_sum(k_sq);
    q_sq = warp_reduce_sum(q_sq);
    if (lane == 0) {
        smem[0][warp] = k_sq;
        smem[1][warp] = q_sq;
    }
    __syncthreads();

    const float kt = (smem[0][0] + smem[0][2]) + (smem[0][1] + smem[0][3]);
    const float qt = (smem[1][0] + smem[1][2]) + (smem[1][1] + smem[1][3]);
    const float k_rrms = rsqrtf(kt * (1.0f / static_cast<float>(kH)) + eps);
    const float q_rrms = rsqrtf(qt * (1.0f / static_cast<float>(kH)) + eps);

    float prod_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 kf = __bfloat1622float2(unpack_u32_bf162(k_v.x[i]));
        const float2 qf = __bfloat1622float2(unpack_u32_bf162(q_v.x[i]));
        const float2 nkf = __bfloat1622float2(unpack_u32_bf162(nk_v.x[i]));
        const float2 nqf = __bfloat1622float2(unpack_u32_bf162(nq_v.x[i]));
        const __nv_bfloat162 kn2 = __floats2bfloat162_rn(
            kf.x * k_rrms * (1.0f + nkf.x), kf.y * k_rrms * (1.0f + nkf.y));
        const __nv_bfloat162 qn2 = __floats2bfloat162_rn(
            qf.x * q_rrms * (1.0f + nqf.x), qf.y * q_rrms * (1.0f + nqf.y));
        const float2 pf = __bfloat1622float2(__hmul2(kn2, qn2));
        prod_sum += pf.x + pf.y;
    }

    // Hoist value & norm_conv_w loads before prod_sum barrier to hide latency.
    const u32x8 v_v = ld_global_en_v8(value + static_cast<int64_t>(t) * stride_value + lanes);
    const u32x8 ncw_v = ld_global_nc_v8(norm_conv_w + off);

    prod_sum = warp_reduce_sum(prod_sum);
    if (lane == 0) {
        smem[2][warp] = prod_sum;
    }
    __syncthreads();

    const float p_tot = (smem[2][0] + smem[2][2]) + (smem[2][1] + smem[2][3]);
    const float dot = __bfloat162float(__float2bfloat16_rn(p_tot));
    const float d = __bfloat162float(__float2bfloat16_rn(dot * kInvSqrtH));
    const float sign = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    float mag_f;
    asm("sqrt.approx.f32 %0, %1;" : "=f"(mag_f) : "f"(fmaxf(fabsf(d), kPleGateFloor)));
    const float mag = __bfloat162float(__float2bfloat16_rn(mag_f));
    const float g = __bfloat162float(__float2bfloat16_rn(dev_sigmoid(sign * mag)));

    u32x8 g_v;
    float g_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 vf = __bfloat1622float2(unpack_u32_bf162(v_v.x[i]));
        const __nv_bfloat162 gb2 = __floats2bfloat162_rn(g * vf.x, g * vf.y);
        g_v.x[i] = pack_bf162_u32(gb2);
        const float2 gf = __bfloat1622float2(gb2);
        g_sq = fmaf(gf.x, gf.x, fmaf(gf.y, gf.y, g_sq));
    }
    st_global_wb_v8(gated + static_cast<int64_t>(t) * dim + off, g_v);

    g_sq = warp_reduce_sum(g_sq);
    if (lane == 0) {
        smem[3][warp] = g_sq;
    }
    __syncthreads();
    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }

    const float gt = (smem[3][0] + smem[3][2]) + (smem[3][1] + smem[3][3]);
    const float g_rrms = rsqrtf(gt * (1.0f / static_cast<float>(kH)) + eps);

    u32x8 n_v;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 gf = __bfloat1622float2(unpack_u32_bf162(g_v.x[i]));
        const float2 wf = __bfloat1622float2(unpack_u32_bf162(ncw_v.x[i]));
        const float n0 = gf.x * g_rrms, n1 = gf.y * g_rrms;
        n_v.x[i] = pack_bf162_u32(__floats2bfloat162_rn(fmaf(n0, wf.x, n0), fmaf(n1, wf.y, n1)));
    }
    st_global_wb_v8(normed + static_cast<int64_t>(t) * dim + off, n_v);
}

// 16B-aligned v4 fallback for PLE gate (256 threads x 8 BF16, 3 barriers, REG <= 40, STACK:0 LOCAL:0).
template <bool kHc4, bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(256, 6) void ple_gate_vec_kernel(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ norm_key_w,
    const __nv_bfloat16* __restrict__ norm_qry_w,
    const __nv_bfloat16* __restrict__ norm_conv_w,
    __nv_bfloat16* __restrict__ gated,
    __nv_bfloat16* __restrict__ normed,
    int stride_key,
    int stride_value,
    int hc_count,
    float eps) {
    constexpr int kH = 2048;
    constexpr float kInvSqrtH = 0.02209708691207961f;
    __shared__ float smem[4][8];

    const int pid = blockIdx.x;
    const int t = kHc4 ? (pid >> 2) : (pid / hc_count);
    const int s = kHc4 ? (pid & 3) : (pid - t * hc_count);
    const int dim = kHc4 ? 8192 : (hc_count * kH);
    const int lanes = threadIdx.x * 8;
    const int off = s * kH + lanes;

    const uint4 nk_u = ld_global_nc_u4(norm_key_w + off);
    const uint4 nq_u = ld_global_nc_u4(norm_qry_w + off);
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const uint4 k_u = ld_global_en_u4(key + static_cast<int64_t>(t) * stride_key + off);
    const uint4 q_u = ld_global_en_u4(hidden + static_cast<int64_t>(t) * dim + off);

    const uint32_t kw[4] = {k_u.x, k_u.y, k_u.z, k_u.w};
    const uint32_t qw[4] = {q_u.x, q_u.y, q_u.z, q_u.w};
    const uint32_t nkw[4] = {nk_u.x, nk_u.y, nk_u.z, nk_u.w};
    const uint32_t nqw[4] = {nq_u.x, nq_u.y, nq_u.z, nq_u.w};
    float k_sq = 0.0f, q_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 kf = __bfloat1622float2(unpack_u32_bf162(kw[i]));
        const float2 qf = __bfloat1622float2(unpack_u32_bf162(qw[i]));
        k_sq = fmaf(kf.x, kf.x, fmaf(kf.y, kf.y, k_sq));
        q_sq = fmaf(qf.x, qf.x, fmaf(qf.y, qf.y, q_sq));
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    k_sq = warp_reduce_sum(k_sq);
    q_sq = warp_reduce_sum(q_sq);
    if (lane == 0) {
        smem[0][warp] = k_sq;
        smem[1][warp] = q_sq;
    }
    __syncthreads();

    const float kt = (smem[0][0] + smem[0][4]) + (smem[0][2] + smem[0][6]) +
                     (smem[0][1] + smem[0][5]) + (smem[0][3] + smem[0][7]);
    const float qt = (smem[1][0] + smem[1][4]) + (smem[1][2] + smem[1][6]) +
                     (smem[1][1] + smem[1][5]) + (smem[1][3] + smem[1][7]);
    const float k_rrms = rsqrtf(kt * (1.0f / static_cast<float>(kH)) + eps);
    const float q_rrms = rsqrtf(qt * (1.0f / static_cast<float>(kH)) + eps);

    float prod_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 kf = __bfloat1622float2(unpack_u32_bf162(kw[i]));
        const float2 qf = __bfloat1622float2(unpack_u32_bf162(qw[i]));
        const float2 nkf = __bfloat1622float2(unpack_u32_bf162(nkw[i]));
        const float2 nqf = __bfloat1622float2(unpack_u32_bf162(nqw[i]));
        const __nv_bfloat162 kn2 = __floats2bfloat162_rn(
            kf.x * k_rrms * (1.0f + nkf.x), kf.y * k_rrms * (1.0f + nkf.y));
        const __nv_bfloat162 qn2 = __floats2bfloat162_rn(
            qf.x * q_rrms * (1.0f + nqf.x), qf.y * q_rrms * (1.0f + nqf.y));
        const float2 pf = __bfloat1622float2(__hmul2(kn2, qn2));
        prod_sum += pf.x + pf.y;
    }

    const uint4 v_u = ld_global_en_u4(value + static_cast<int64_t>(t) * stride_value + lanes);
    const uint4 ncw_u = ld_global_nc_u4(norm_conv_w + off);

    prod_sum = warp_reduce_sum(prod_sum);
    if (lane == 0) {
        smem[2][warp] = prod_sum;
    }
    __syncthreads();

    const float p_tot = (smem[2][0] + smem[2][4]) + (smem[2][2] + smem[2][6]) +
                        (smem[2][1] + smem[2][5]) + (smem[2][3] + smem[2][7]);
    const float dot = __bfloat162float(__float2bfloat16_rn(p_tot));
    const float d = __bfloat162float(__float2bfloat16_rn(dot * kInvSqrtH));
    const float sign = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    float mag_f;
    asm("sqrt.approx.f32 %0, %1;" : "=f"(mag_f) : "f"(fmaxf(fabsf(d), kPleGateFloor)));
    const float mag = __bfloat162float(__float2bfloat16_rn(mag_f));
    const float g = __bfloat162float(__float2bfloat16_rn(dev_sigmoid(sign * mag)));

    const uint32_t vw[4] = {v_u.x, v_u.y, v_u.z, v_u.w};
    const uint32_t ncww[4] = {ncw_u.x, ncw_u.y, ncw_u.z, ncw_u.w};
    uint32_t gw[4];
    float g_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 vf = __bfloat1622float2(unpack_u32_bf162(vw[i]));
        const __nv_bfloat162 gb2 = __floats2bfloat162_rn(g * vf.x, g * vf.y);
        gw[i] = pack_bf162_u32(gb2);
        const float2 gf = __bfloat1622float2(gb2);
        g_sq = fmaf(gf.x, gf.x, fmaf(gf.y, gf.y, g_sq));
    }
    *reinterpret_cast<uint4*>(gated + static_cast<int64_t>(t) * dim + off) =
        make_uint4(gw[0], gw[1], gw[2], gw[3]);

    g_sq = warp_reduce_sum(g_sq);
    if (lane == 0) {
        smem[3][warp] = g_sq;
    }
    __syncthreads();
    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }

    const float gt = (smem[3][0] + smem[3][4]) + (smem[3][2] + smem[3][6]) +
                     (smem[3][1] + smem[3][5]) + (smem[3][3] + smem[3][7]);
    const float g_rrms = rsqrtf(gt * (1.0f / static_cast<float>(kH)) + eps);

    uint32_t nw[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 gf = __bfloat1622float2(unpack_u32_bf162(gw[i]));
        const float2 wf = __bfloat1622float2(unpack_u32_bf162(ncww[i]));
        const float n0 = gf.x * g_rrms, n1 = gf.y * g_rrms;
        nw[i] = pack_bf162_u32(__floats2bfloat162_rn(fmaf(n0, wf.x, n0), fmaf(n1, wf.y, n1)));
    }
    *reinterpret_cast<uint4*>(normed + static_cast<int64_t>(t) * dim + off) =
        make_uint4(nw[0], nw[1], nw[2], nw[3]);
}

__global__ void ple_gate_generic_kernel(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ norm_key_w,
    const __nv_bfloat16* __restrict__ norm_qry_w,
    const __nv_bfloat16* __restrict__ norm_conv_w,
    __nv_bfloat16* __restrict__ gated,
    __nv_bfloat16* __restrict__ normed,
    int stride_key,
    int stride_value,
    int h,
    int hc_count,
    float eps) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];

    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const int dim = hc_count * h;
    const int64_t k_row = static_cast<int64_t>(t) * stride_key + s * h;
    const int64_t q_row = static_cast<int64_t>(t) * dim + s * h;
    const int64_t v_row = static_cast<int64_t>(t) * stride_value;
    const int w_base = s * h;

    float k_sq = 0.0f, q_sq = 0.0f;
    for (int i = threadIdx.x; i < h; i += kThreads) {
        const float kv = __bfloat162float(ld_global_ca_bf16(&key[k_row + i]));
        const float qv = __bfloat162float(ld_global_ca_bf16(&hidden[q_row + i]));
        k_sq = fmaf(kv, kv, k_sq);
        q_sq = fmaf(qv, qv, q_sq);
    }
    k_sq = block_reduce_sum<kThreads>(k_sq, smem);
    q_sq = block_reduce_sum<kThreads>(q_sq, smem);
    const float k_rrms = rsqrtf(k_sq / static_cast<float>(h) + eps);
    const float q_rrms = rsqrtf(q_sq / static_cast<float>(h) + eps);

    float prod_sum = 0.0f;
    for (int i = threadIdx.x; i < h; i += kThreads) {
        const __nv_bfloat16 kn_b = __float2bfloat16_rn(
            __bfloat162float(ld_global_ca_bf16(&key[k_row + i])) * k_rrms * (1.0f + __bfloat162float(norm_key_w[w_base + i])));
        const __nv_bfloat16 qn_b = __float2bfloat16_rn(
            __bfloat162float(ld_global_ca_bf16(&hidden[q_row + i])) * q_rrms * (1.0f + __bfloat162float(norm_qry_w[w_base + i])));
        const __nv_bfloat16 prod_b =
            __float2bfloat16_rn(__bfloat162float(kn_b) * __bfloat162float(qn_b));
        prod_sum += __bfloat162float(prod_b);
    }
    prod_sum = block_reduce_sum<kThreads>(prod_sum, smem);
    const float dot = __bfloat162float(__float2bfloat16_rn(prod_sum));
    const float d = __bfloat162float(__float2bfloat16_rn(dot / sqrtf(static_cast<float>(h))));
    const float sign = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    const float mag = __bfloat162float(__float2bfloat16_rn(sqrtf(fmaxf(fabsf(d), kPleGateFloor))));
    const float g = __bfloat162float(__float2bfloat16_rn(dev_sigmoid(sign * mag)));

    float g_sq = 0.0f;
    for (int i = threadIdx.x; i < h; i += kThreads) {
        const __nv_bfloat16 gb = __float2bfloat16_rn(g * __bfloat162float(ld_global_ca_bf16(&value[v_row + i])));
        gated[q_row + i] = gb;
        const float gf = __bfloat162float(gb);
        g_sq = fmaf(gf, gf, g_sq);
    }
    g_sq = block_reduce_sum<kThreads>(g_sq, smem);
    const float g_rrms = rsqrtf(g_sq / static_cast<float>(h) + eps);

    for (int i = threadIdx.x; i < h; i += kThreads) {
        const float gf = __bfloat162float(ld_global_ca_bf16(&gated[q_row + i]));
        normed[q_row + i] =
            __float2bfloat16_rn(gf * g_rrms * (1.0f + __bfloat162float(norm_conv_w[w_base + i])));
    }
}

// Transpose helper for immutable conv_weights[channels, 4] (8 channels -> 4 x uint4, 16B-aligned).
__device__ __forceinline__ void load_ple_conv_w4_v4(
    const __nv_bfloat16* __restrict__ conv_weights, int col, uint4 w[4]) {
    const __nv_bfloat16* wp = conv_weights + static_cast<int64_t>(col) * 4;
    const uint4 r0 = ld_global_nc_u4(wp + 0);
    const uint4 r1 = ld_global_nc_u4(wp + 8);
    const uint4 r2 = ld_global_nc_u4(wp + 16);
    const uint4 r3 = ld_global_nc_u4(wp + 24);
    w[0] = make_uint4(__byte_perm(r0.x, r0.z, 0x5410u), __byte_perm(r1.x, r1.z, 0x5410u),
                      __byte_perm(r2.x, r2.z, 0x5410u), __byte_perm(r3.x, r3.z, 0x5410u));
    w[1] = make_uint4(__byte_perm(r0.x, r0.z, 0x7632u), __byte_perm(r1.x, r1.z, 0x7632u),
                      __byte_perm(r2.x, r2.z, 0x7632u), __byte_perm(r3.x, r3.z, 0x7632u));
    w[2] = make_uint4(__byte_perm(r0.y, r0.w, 0x5410u), __byte_perm(r1.y, r1.w, 0x5410u),
                      __byte_perm(r2.y, r2.w, 0x5410u), __byte_perm(r3.y, r3.w, 0x5410u));
    w[3] = make_uint4(__byte_perm(r0.y, r0.w, 0x7632u), __byte_perm(r1.y, r1.w, 0x7632u),
                      __byte_perm(r2.y, r2.w, 0x7632u), __byte_perm(r3.y, r3.w, 0x7632u));
}

// 逐词生成阶段（B <= 32 及 16 字节对齐回退）的 128 位宽（L1+L2 正常缓存一致性读取）PLE 空洞卷积：
// 每线程块 32 线程 x 8 BF16 = 256 通道（每请求 32 个线程块，均匀铺开到 188 个 SM），
// 零冗余读取 state[3]/state[6]，6 路并行状态平移，L1+L2 一致性访存（与校验快照安全兼容），
// 寄存器 <= 58，无栈帧、无本地内存。
template <bool kHasOuter, bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(32, 16) void ple_dilated_conv_decode_v4_kernel(
    const __nv_bfloat16* __restrict__ normed_x,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weights,
    __nv_bfloat16* __restrict__ gated_residual,
    const __nv_bfloat16* __restrict__ outer_residual,
    const int32_t* __restrict__ state_indices,
    const uint8_t* __restrict__ has_initial_states,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int channels,
    int null_state_id) {
    const int r = blockIdx.x;
    const int col = (blockIdx.y * 32 + threadIdx.x) * 8;
    if (col >= channels) {
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        return;
    }
    // 在等待前序核函数完成前先预取不可变的 conv_weights；严格等待前序完成后再读取任何可变数据。
    uint4 w[4];
    load_ple_conv_w4_v4(conv_weights, col, w);
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const int sid = ld_global_en_s32(&state_indices[r]);
    const int64_t out_off = static_cast<int64_t>(r) * channels + col;
    if (sid == null_state_id) {
        *reinterpret_cast<uint4*>(gated_residual + out_off) = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        return;
    }
    const bool has_init = (has_initial_states == nullptr) || (ld_global_en_u8(&has_initial_states[r]) != 0);
    __nv_bfloat16* base_st = conv_state + static_cast<int64_t>(sid) * state_slot_stride + col;

    const uint4 cur_x = ld_global_en_u4(normed_x + out_off);
    uint4 g_v = make_uint4(0u, 0u, 0u, 0u);
    uint4 o_v = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kHasOuter) {
        g_v = ld_global_en_u4(gated_residual + out_off);
        o_v = ld_global_en_u4(outer_residual + out_off);
    }

    uint4 s0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 s3 = make_uint4(0u, 0u, 0u, 0u);
    uint4 s6 = make_uint4(0u, 0u, 0u, 0u);
    if (has_init) {
        s0 = ld_global_en_u4(base_st + 0 * state_time_stride);
        s3 = ld_global_en_u4(base_st + 3 * state_time_stride);
        s6 = ld_global_en_u4(base_st + 6 * state_time_stride);
    }

    const uint32_t s0a[4] = {s0.x, s0.y, s0.z, s0.w};
    const uint32_t s3a[4] = {s3.x, s3.y, s3.z, s3.w};
    const uint32_t s6a[4] = {s6.x, s6.y, s6.z, s6.w};
    const uint32_t cxa[4] = {cur_x.x, cur_x.y, cur_x.z, cur_x.w};
    const uint32_t ga[4] = {g_v.x, g_v.y, g_v.z, g_v.w};
    const uint32_t oa[4] = {o_v.x, o_v.y, o_v.z, o_v.w};
    const uint32_t w0a[4] = {w[0].x, w[0].y, w[0].z, w[0].w};
    const uint32_t w1a[4] = {w[1].x, w[1].y, w[1].z, w[1].w};
    const uint32_t w2a[4] = {w[2].x, w[2].y, w[2].z, w[2].w};
    const uint32_t w3a[4] = {w[3].x, w[3].y, w[3].z, w[3].w};
    uint32_t out_a[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(unpack_u32_bf162(s0a[i]));
        const float2 f1 = __bfloat1622float2(unpack_u32_bf162(s3a[i]));
        const float2 f2 = __bfloat1622float2(unpack_u32_bf162(s6a[i]));
        const float2 f3 = __bfloat1622float2(unpack_u32_bf162(cxa[i]));
        const float2 w0f = __bfloat1622float2(unpack_u32_bf162(w0a[i]));
        const float2 w1f = __bfloat1622float2(unpack_u32_bf162(w1a[i]));
        const float2 w2f = __bfloat1622float2(unpack_u32_bf162(w2a[i]));
        const float2 w3f = __bfloat1622float2(unpack_u32_bf162(w3a[i]));
        const float a0 = fmaf(w3f.x, f3.x, fmaf(w2f.x, f2.x, fmaf(w1f.x, f1.x, w0f.x * f0.x)));
        const float a1 = fmaf(w3f.y, f3.y, fmaf(w2f.y, f2.y, fmaf(w1f.y, f1.y, w0f.y * f0.y)));
        const float2 cf = __bfloat1622float2(__floats2bfloat162_rn(a0, a1));
        const __nv_bfloat162 co2 = __floats2bfloat162_rn(
            cf.x * dev_sigmoid_fast(cf.x), cf.y * dev_sigmoid_fast(cf.y));
        if constexpr (kHasOuter) {
            const float2 cof = __bfloat1622float2(co2);
            const float2 gf = __bfloat1622float2(unpack_u32_bf162(ga[i]));
            const float2 of = __bfloat1622float2(unpack_u32_bf162(oa[i]));
            const float2 pf = __bfloat1622float2(__floats2bfloat162_rn(gf.x + cof.x, gf.y + cof.y));
            out_a[i] = pack_bf162_u32(__floats2bfloat162_rn(of.x + pf.x, of.y + pf.y));
        } else {
            out_a[i] = pack_bf162_u32(co2);
        }
    }
    *reinterpret_cast<uint4*>(gated_residual + out_off) =
        make_uint4(out_a[0], out_a[1], out_a[2], out_a[3]);

    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }

    // Shift state history [0..8] in place, reusing already-loaded s3 and s6 (zero redundant loads).
    if (has_init) {
        const uint4 s1 = ld_global_en_u4(base_st + 1 * state_time_stride);
        const uint4 s2 = ld_global_en_u4(base_st + 2 * state_time_stride);
        const uint4 s4 = ld_global_en_u4(base_st + 4 * state_time_stride);
        const uint4 s5 = ld_global_en_u4(base_st + 5 * state_time_stride);
        const uint4 s7 = ld_global_en_u4(base_st + 7 * state_time_stride);
        const uint4 s8 = ld_global_en_u4(base_st + 8 * state_time_stride);
        *reinterpret_cast<uint4*>(base_st + 0 * state_time_stride) = s1;
        *reinterpret_cast<uint4*>(base_st + 1 * state_time_stride) = s2;
        *reinterpret_cast<uint4*>(base_st + 2 * state_time_stride) = s3;
        *reinterpret_cast<uint4*>(base_st + 3 * state_time_stride) = s4;
        *reinterpret_cast<uint4*>(base_st + 4 * state_time_stride) = s5;
        *reinterpret_cast<uint4*>(base_st + 5 * state_time_stride) = s6;
        *reinterpret_cast<uint4*>(base_st + 6 * state_time_stride) = s7;
        *reinterpret_cast<uint4*>(base_st + 7 * state_time_stride) = s8;
        *reinterpret_cast<uint4*>(base_st + 8 * state_time_stride) = cur_x;
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            *reinterpret_cast<uint4*>(base_st + static_cast<int64_t>(i) * state_time_stride) = z;
        }
        *reinterpret_cast<uint4*>(base_st + 8 * state_time_stride) = cur_x;
    }
}

// 大批量逐词生成（B > 32）的 SM120 原生 256 位宽（正常缓存一致性读取 / 正常写回存储）PLE 空洞卷积：
// 每线程块 32 线程 x 16 BF16 = 512 通道，零冗余读取 state[3]/state[6]，6 路并行状态平移，
// L1+L2 一致性访存（与校验快照安全兼容），寄存器 <= 96，无栈帧、无本地内存。
template <bool kHasOuter, bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(32, 8) void ple_dilated_conv_decode_v8_kernel(
    const __nv_bfloat16* __restrict__ normed_x,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weights,
    __nv_bfloat16* __restrict__ gated_residual,
    const __nv_bfloat16* __restrict__ outer_residual,
    const int32_t* __restrict__ state_indices,
    const uint8_t* __restrict__ has_initial_states,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int channels,
    int null_state_id) {
    const int r = blockIdx.x;
    const int col = (blockIdx.y * 32 + threadIdx.x) * 16;
    if (col >= channels) {
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        return;
    }
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const int sid = ld_global_en_s32(&state_indices[r]);
    const int64_t out_off = static_cast<int64_t>(r) * channels + col;
    if (sid == null_state_id) {
        st_global_wb_v8(gated_residual + out_off, make_zero_v8());
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        return;
    }
    const bool has_init = (has_initial_states == nullptr) || (ld_global_en_u8(&has_initial_states[r]) != 0);
    __nv_bfloat16* base_st = conv_state + static_cast<int64_t>(sid) * state_slot_stride + col;

    const u32x8 cur_x = ld_global_en_v8(normed_x + out_off);
    u32x8 g_v = make_zero_v8();
    u32x8 o_v = make_zero_v8();
    if constexpr (kHasOuter) {
        g_v = ld_global_en_v8(gated_residual + out_off);
        o_v = ld_global_en_v8(outer_residual + out_off);
    }
    u32x8 s0 = make_zero_v8(), s3 = make_zero_v8(), s6 = make_zero_v8();
    if (has_init) {
        s0 = ld_global_en_v8(base_st + 0 * state_time_stride);
        s3 = ld_global_en_v8(base_st + 3 * state_time_stride);
        s6 = ld_global_en_v8(base_st + 6 * state_time_stride);
    }

    const __nv_bfloat16* wp = conv_weights + static_cast<int64_t>(col) * 4;
    u32x8 out_v;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const u32x8 raw = ld_global_nc_v8(wp + g * 16);
        const uint32_t ws[2][4] = {
            {__byte_perm(raw.x[0], raw.x[2], 0x5410u), __byte_perm(raw.x[0], raw.x[2], 0x7632u),
             __byte_perm(raw.x[1], raw.x[3], 0x5410u), __byte_perm(raw.x[1], raw.x[3], 0x7632u)},
            {__byte_perm(raw.x[4], raw.x[6], 0x5410u), __byte_perm(raw.x[4], raw.x[6], 0x7632u),
             __byte_perm(raw.x[5], raw.x[7], 0x5410u), __byte_perm(raw.x[5], raw.x[7], 0x7632u)}
        };
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = g * 2 + h;
            const float2 f0 = __bfloat1622float2(unpack_u32_bf162(s0.x[i]));
            const float2 f1 = __bfloat1622float2(unpack_u32_bf162(s3.x[i]));
            const float2 f2 = __bfloat1622float2(unpack_u32_bf162(s6.x[i]));
            const float2 f3 = __bfloat1622float2(unpack_u32_bf162(cur_x.x[i]));
            const float2 w0f = __bfloat1622float2(unpack_u32_bf162(ws[h][0]));
            const float2 w1f = __bfloat1622float2(unpack_u32_bf162(ws[h][1]));
            const float2 w2f = __bfloat1622float2(unpack_u32_bf162(ws[h][2]));
            const float2 w3f = __bfloat1622float2(unpack_u32_bf162(ws[h][3]));
            const float a0 = fmaf(w3f.x, f3.x, fmaf(w2f.x, f2.x, fmaf(w1f.x, f1.x, w0f.x * f0.x)));
            const float a1 = fmaf(w3f.y, f3.y, fmaf(w2f.y, f2.y, fmaf(w1f.y, f1.y, w0f.y * f0.y)));
            const float2 cf = __bfloat1622float2(__floats2bfloat162_rn(a0, a1));
            const __nv_bfloat162 co2 = __floats2bfloat162_rn(
                cf.x * dev_sigmoid_fast(cf.x), cf.y * dev_sigmoid_fast(cf.y));
            if constexpr (kHasOuter) {
                const float2 cof = __bfloat1622float2(co2);
                const float2 gf = __bfloat1622float2(unpack_u32_bf162(g_v.x[i]));
                const float2 of = __bfloat1622float2(unpack_u32_bf162(o_v.x[i]));
                const float2 pf = __bfloat1622float2(__floats2bfloat162_rn(gf.x + cof.x, gf.y + cof.y));
                out_v.x[i] = pack_bf162_u32(__floats2bfloat162_rn(of.x + pf.x, of.y + pf.y));
            } else {
                out_v.x[i] = pack_bf162_u32(co2);
            }
        }
    }
    st_global_wb_v8(gated_residual + out_off, out_v);

    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }

    if (has_init) {
        const u32x8 s1 = ld_global_en_v8(base_st + 1 * state_time_stride);
        const u32x8 s2 = ld_global_en_v8(base_st + 2 * state_time_stride);
        const u32x8 s4 = ld_global_en_v8(base_st + 4 * state_time_stride);
        const u32x8 s5 = ld_global_en_v8(base_st + 5 * state_time_stride);
        const u32x8 s7 = ld_global_en_v8(base_st + 7 * state_time_stride);
        const u32x8 s8 = ld_global_en_v8(base_st + 8 * state_time_stride);
        st_global_wb_v8(base_st + 0 * state_time_stride, s1);
        st_global_wb_v8(base_st + 1 * state_time_stride, s2);
        st_global_wb_v8(base_st + 2 * state_time_stride, s3);
        st_global_wb_v8(base_st + 3 * state_time_stride, s4);
        st_global_wb_v8(base_st + 4 * state_time_stride, s5);
        st_global_wb_v8(base_st + 5 * state_time_stride, s6);
        st_global_wb_v8(base_st + 6 * state_time_stride, s7);
        st_global_wb_v8(base_st + 7 * state_time_stride, s8);
        st_global_wb_v8(base_st + 8 * state_time_stride, cur_x);
    } else {
        const u32x8 z = make_zero_v8();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            st_global_wb_v8(base_st + static_cast<int64_t>(i) * state_time_stride, z);
        }
        st_global_wb_v8(base_st + 8 * state_time_stride, cur_x);
    }
}

__global__ void ple_dilated_conv_decode_kernel(
    const __nv_bfloat16* __restrict__ normed_x,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weights,
    __nv_bfloat16* __restrict__ gated_residual,
    const __nv_bfloat16* __restrict__ outer_residual,
    const int32_t* __restrict__ state_indices,
    const uint8_t* __restrict__ has_initial_states,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int64_t state_chan_stride,
    int channels,
    int kernel_size,
    int dilation,
    int state_len,
    int null_state_id) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const int sid = ld_global_ca_s32(&state_indices[r]);
    if (sid == null_state_id) {
        gated_residual[static_cast<int64_t>(r) * channels + c] = __float2bfloat16_rn(0.0f);
        return;
    }
    const bool has_init = (has_initial_states == nullptr) || (ld_global_ca_u8(&has_initial_states[r]) != 0);
    __nv_bfloat16* base_state = conv_state + static_cast<int64_t>(sid) * state_slot_stride +
                                static_cast<int64_t>(c) * state_chan_stride;
    const __nv_bfloat16 cur_x = ld_global_ca_bf16(&normed_x[static_cast<int64_t>(r) * channels + c]);

    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        const int h = dilation * k;
        float tap = 0.0f;
        if (h < state_len) {
            tap = has_init ? __bfloat162float(ld_global_ca_bf16(&base_state[static_cast<int64_t>(h) * state_time_stride]))
                           : 0.0f;
        } else {
            tap = __bfloat162float(cur_x);
        }
        const float w = __bfloat162float(conv_weights[static_cast<int64_t>(c) * kernel_size + k]);
        acc = fmaf(w, tap, acc);
    }

    // F.conv1d materializes BF16 before SiLU, then residual additions preserve BF16 boundaries.
    const float conv = __bfloat162float(__float2bfloat16_rn(acc));
    const __nv_bfloat16 conv_out = __float2bfloat16_rn(conv * dev_sigmoid(conv));
    const int64_t out_idx = static_cast<int64_t>(r) * channels + c;
    if (outer_residual != nullptr) {
        const __nv_bfloat16 ple_out = __float2bfloat16_rn(
            __bfloat162float(ld_global_ca_bf16(&gated_residual[out_idx])) + __bfloat162float(conv_out));
        gated_residual[out_idx] = __float2bfloat16_rn(
            __bfloat162float(ld_global_ca_bf16(&outer_residual[out_idx])) + __bfloat162float(ple_out));
    } else {
        gated_residual[out_idx] = conv_out;
    }

    // Shift state history [oldest..newest] in place after all taps have been read.
    for (int i = 0; i < state_len - 1; ++i) {
        const __nv_bfloat16 next_val = has_init
            ? ld_global_ca_bf16(&base_state[static_cast<int64_t>(i + 1) * state_time_stride])
            : __float2bfloat16_rn(0.0f);
        base_state[static_cast<int64_t>(i) * state_time_stride] = next_val;
    }
    if (state_len > 0) {
        base_state[static_cast<int64_t>(state_len - 1) * state_time_stride] = cur_x;
    }
}

// SM120 原生 256 位宽（正常缓存一致性读取 / 正常写回存储）3 线程束模 3 并行滑动窗口
// PLE 空洞卷积预填充核函数（kernel_size=4, dilation=3, state_len=9）。
// - 96 线程（3 个线程束）：线程束 p ∈ {0,1,2} 处理独立的同余类 j = j_start + p + 3*m。
// - 全部 3 个线程束通过 4 KiB 无存储体冲突的共享内存共用 512 通道的转置 conv_weights
//   （0 个权重寄存器，仅启动时 1 次同步，T 循环内无同步）。
// - 每个线程束在寄存器中维护 3 个向量的滑动窗口（v0, v1, v2），每个 T 分块仅读取 normed_x 一遍
//   而非 4 遍（T 分块为 48 时 normed_x 显存流量最高减少 3.37 倍）。
// - 仅由 0 号线程二分查找 query_start_loc 并预加载首请求元数据，支持任意多请求边界、空请求、null_state_id 和 has_initial_states。
// - L1+L2 一致性读取（可变缓冲不使用只读缓存，不使用强同步内存序），256 位宽正常写回存储，
//   寄存器 80，无栈帧、无本地内存。
template <int kTTile, bool kHasOuter>
__global__ __launch_bounds__(96, 8) void ple_dilated_conv_prefill_3w_v8_kernel(
    const __nv_bfloat16* __restrict__ normed_x,
    const __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weights,
    __nv_bfloat16* __restrict__ gated_residual,
    const __nv_bfloat16* __restrict__ outer_residual,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ query_start_loc,
    const uint8_t* __restrict__ has_initial_states,
    int num_reqs,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int channels,
    int null_state_id) {
    __shared__ uint32_t sm_w[4][8][32];
    __shared__ int s_meta[6];  // [0]=total_real, [1]=r0, [2]=q_start, [3]=q_end, [4]=sid0, [5]=has_init0

    const int t_tile = blockIdx.x;
    const int c_tile = blockIdx.y;
    const int warp = threadIdx.x >> 5;  // 0, 1, 2
    const int lane = threadIdx.x & 31;
    const int col = (c_tile * 32 + lane) * 16;
    const int t_start = t_tile * kTTile;

    if (threadIdx.x == 0) {
        const int total_real = ld_global_en_s32(&query_start_loc[num_reqs]);
        s_meta[0] = total_real;
        if (t_start < total_real) {
            int lo = 1;
            int hi = num_reqs + 1;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (mid <= num_reqs && ld_global_en_s32(&query_start_loc[mid]) <= t_start) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            const int r0 = min(lo - 1, num_reqs - 1);
            s_meta[1] = r0;
            s_meta[2] = ld_global_en_s32(&query_start_loc[r0]);
            s_meta[3] = ld_global_en_s32(&query_start_loc[r0 + 1]);
            s_meta[4] = ld_global_en_s32(&state_indices[r0]);
            s_meta[5] = (has_initial_states == nullptr || ld_global_en_u8(&has_initial_states[r0]) != 0) ? 1 : 0;
        }
    }

    if (col < channels) {
        const __nv_bfloat16* wp = conv_weights + static_cast<int64_t>(col) * 4;
        for (int g = warp; g < 4; g += 3) {
            const u32x8 raw = ld_global_nc_v8(wp + g * 16);
            sm_w[0][g * 2 + 0][lane] = __byte_perm(raw.x[0], raw.x[2], 0x5410u);
            sm_w[1][g * 2 + 0][lane] = __byte_perm(raw.x[0], raw.x[2], 0x7632u);
            sm_w[2][g * 2 + 0][lane] = __byte_perm(raw.x[1], raw.x[3], 0x5410u);
            sm_w[3][g * 2 + 0][lane] = __byte_perm(raw.x[1], raw.x[3], 0x7632u);
            sm_w[0][g * 2 + 1][lane] = __byte_perm(raw.x[4], raw.x[6], 0x5410u);
            sm_w[1][g * 2 + 1][lane] = __byte_perm(raw.x[4], raw.x[6], 0x7632u);
            sm_w[2][g * 2 + 1][lane] = __byte_perm(raw.x[5], raw.x[7], 0x5410u);
            sm_w[3][g * 2 + 1][lane] = __byte_perm(raw.x[5], raw.x[7], 0x7632u);
        }
    }
    __syncthreads();

    const int total_real = s_meta[0];
    if (t_start >= total_real || col >= channels) {
        return;
    }
    const int t_end = min(t_start + kTTile, total_real);

    int r = s_meta[1];
    int q_start = s_meta[2];
    int q_end = s_meta[3];
    int sid = s_meta[4];
    bool has_init = (s_meta[5] != 0);
    int cur_t = t_start;

    while (cur_t < t_end) {
        if (q_end <= cur_t) {
            while (q_end <= cur_t) {
                ++r;
                if (r >= num_reqs) {
                    break;
                }
                q_start = q_end;
                q_end = ld_global_en_s32(&query_start_loc[r + 1]);
            }
            if (r >= num_reqs) {
                break;
            }
            sid = ld_global_en_s32(&state_indices[r]);
            has_init = (has_initial_states == nullptr) || (ld_global_en_u8(&has_initial_states[r]) != 0);
        }
        const int seg_end = min(t_end, q_end);
        if (sid == null_state_id) {
            const u32x8 z = make_zero_v8();
            for (int t = cur_t + warp; t < seg_end; t += 3) {
                st_global_wb_v8(gated_residual + static_cast<int64_t>(t) * channels + col, z);
            }
            cur_t = seg_end;
            continue;
        }
        const __nv_bfloat16* base_st = conv_state + static_cast<int64_t>(sid) * state_slot_stride + col;
        const int j_start = cur_t - q_start;
        const int j_end = seg_end - q_start;

        int j = j_start + warp;
        if (j < j_end) {
            u32x8 v0, v1, v2;
            if (j >= kPleHistoryLen) {
                v0 = ld_global_en_v8(normed_x + static_cast<int64_t>(q_start + j - 9) * channels + col);
                v1 = ld_global_en_v8(normed_x + static_cast<int64_t>(q_start + j - 6) * channels + col);
                v2 = ld_global_en_v8(normed_x + static_cast<int64_t>(q_start + j - 3) * channels + col);
            } else {
                auto load_tap = [&](int h) -> u32x8 {
                    if (h < kPleHistoryLen) {
                        return has_init
                            ? ld_global_en_v8(base_st + static_cast<int64_t>(h) * state_time_stride)
                            : make_zero_v8();
                    }
                    return ld_global_en_v8(normed_x + static_cast<int64_t>(q_start + h - kPleHistoryLen) * channels + col);
                };
                v0 = load_tap(j);
                v1 = load_tap(j + 3);
                v2 = load_tap(j + 6);
            }

            for (; j < j_end; j += 3) {
                const int64_t out_off = static_cast<int64_t>(q_start + j) * channels + col;
                const u32x8 v3 = ld_global_en_v8(normed_x + out_off);
                u32x8 g_v = make_zero_v8();
                u32x8 o_v = make_zero_v8();
                if constexpr (kHasOuter) {
                    g_v = ld_global_en_v8(gated_residual + out_off);
                    o_v = (kTTile >= 48) ? ld_global_ef_efl2_v8(outer_residual + out_off)
                                         : ld_global_en_v8(outer_residual + out_off);
                }

                u32x8 out_v;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 f0 = __bfloat1622float2(unpack_u32_bf162(v0.x[i]));
                    const float2 f1 = __bfloat1622float2(unpack_u32_bf162(v1.x[i]));
                    const float2 f2 = __bfloat1622float2(unpack_u32_bf162(v2.x[i]));
                    const float2 f3 = __bfloat1622float2(unpack_u32_bf162(v3.x[i]));
                    const float2 w0f = __bfloat1622float2(unpack_u32_bf162(sm_w[0][i][lane]));
                    const float2 w1f = __bfloat1622float2(unpack_u32_bf162(sm_w[1][i][lane]));
                    const float2 w2f = __bfloat1622float2(unpack_u32_bf162(sm_w[2][i][lane]));
                    const float2 w3f = __bfloat1622float2(unpack_u32_bf162(sm_w[3][i][lane]));
                    const float a0 = fmaf(w3f.x, f3.x, fmaf(w2f.x, f2.x, fmaf(w1f.x, f1.x, w0f.x * f0.x)));
                    const float a1 = fmaf(w3f.y, f3.y, fmaf(w2f.y, f2.y, fmaf(w1f.y, f1.y, w0f.y * f0.y)));
                    const float2 cf = __bfloat1622float2(__floats2bfloat162_rn(a0, a1));
                    const __nv_bfloat162 co2 = __floats2bfloat162_rn(
                        cf.x * dev_sigmoid_fast(cf.x), cf.y * dev_sigmoid_fast(cf.y));
                    if constexpr (kHasOuter) {
                        const float2 cof = __bfloat1622float2(co2);
                        const float2 gf = __bfloat1622float2(unpack_u32_bf162(g_v.x[i]));
                        const float2 of = __bfloat1622float2(unpack_u32_bf162(o_v.x[i]));
                        const float2 pf = __bfloat1622float2(__floats2bfloat162_rn(gf.x + cof.x, gf.y + cof.y));
                        out_v.x[i] = pack_bf162_u32(__floats2bfloat162_rn(of.x + pf.x, of.y + pf.y));
                    } else {
                        out_v.x[i] = pack_bf162_u32(co2);
                    }
                }
                st_global_wb_v8(gated_residual + out_off, out_v);
                v0 = v1;
                v1 = v2;
                v2 = v3;
            }
        }
        cur_t = seg_end;
    }
}

// 16B-aligned v4 fallback for 3-warp modulo-3 sliding-window PLE prefill (STACK:0, LOCAL:0).
template <int kTTile, bool kHasOuter>
__global__ __launch_bounds__(96, 8) void ple_dilated_conv_prefill_3w_v4_kernel(
    const __nv_bfloat16* __restrict__ normed_x,
    const __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weights,
    __nv_bfloat16* __restrict__ gated_residual,
    const __nv_bfloat16* __restrict__ outer_residual,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ query_start_loc,
    const uint8_t* __restrict__ has_initial_states,
    int num_reqs,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int channels,
    int null_state_id) {
    __shared__ uint32_t sm_w[4][4][32];
    __shared__ int s_meta[6];

    const int t_tile = blockIdx.x;
    const int c_tile = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (c_tile * 32 + lane) * 8;
    const int t_start = t_tile * kTTile;

    if (threadIdx.x == 0) {
        const int total_real = ld_global_en_s32(&query_start_loc[num_reqs]);
        s_meta[0] = total_real;
        if (t_start < total_real) {
            int lo = 1;
            int hi = num_reqs + 1;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (mid <= num_reqs && ld_global_en_s32(&query_start_loc[mid]) <= t_start) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            const int r0 = min(lo - 1, num_reqs - 1);
            s_meta[1] = r0;
            s_meta[2] = ld_global_en_s32(&query_start_loc[r0]);
            s_meta[3] = ld_global_en_s32(&query_start_loc[r0 + 1]);
            s_meta[4] = ld_global_en_s32(&state_indices[r0]);
            s_meta[5] = (has_initial_states == nullptr || ld_global_en_u8(&has_initial_states[r0]) != 0) ? 1 : 0;
        }
    }

    if (col < channels) {
        const __nv_bfloat16* wp = conv_weights + static_cast<int64_t>(col) * 4;
        for (int g = warp; g < 4; g += 3) {
            const uint4 raw = ld_global_nc_u4(wp + g * 8);
            sm_w[0][g][lane] = __byte_perm(raw.x, raw.z, 0x5410u);
            sm_w[1][g][lane] = __byte_perm(raw.x, raw.z, 0x7632u);
            sm_w[2][g][lane] = __byte_perm(raw.y, raw.w, 0x5410u);
            sm_w[3][g][lane] = __byte_perm(raw.y, raw.w, 0x7632u);
        }
    }
    __syncthreads();

    const int total_real = s_meta[0];
    if (t_start >= total_real || col >= channels) {
        return;
    }
    const int t_end = min(t_start + kTTile, total_real);

    int r = s_meta[1];
    int q_start = s_meta[2];
    int q_end = s_meta[3];
    int sid = s_meta[4];
    bool has_init = (s_meta[5] != 0);
    int cur_t = t_start;

    while (cur_t < t_end) {
        if (q_end <= cur_t) {
            while (q_end <= cur_t) {
                ++r;
                if (r >= num_reqs) {
                    break;
                }
                q_start = q_end;
                q_end = ld_global_en_s32(&query_start_loc[r + 1]);
            }
            if (r >= num_reqs) {
                break;
            }
            sid = ld_global_en_s32(&state_indices[r]);
            has_init = (has_initial_states == nullptr) || (ld_global_en_u8(&has_initial_states[r]) != 0);
        }
        const int seg_end = min(t_end, q_end);
        if (sid == null_state_id) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (int t = cur_t + warp; t < seg_end; t += 3) {
                *reinterpret_cast<uint4*>(gated_residual + static_cast<int64_t>(t) * channels + col) = z;
            }
            cur_t = seg_end;
            continue;
        }
        const __nv_bfloat16* base_st = conv_state + static_cast<int64_t>(sid) * state_slot_stride + col;
        const int j_start = cur_t - q_start;
        const int j_end = seg_end - q_start;

        int j = j_start + warp;
        if (j < j_end) {
            uint4 v0, v1, v2;
            if (j >= kPleHistoryLen) {
                v0 = ld_global_en_u4(normed_x + static_cast<int64_t>(q_start + j - 9) * channels + col);
                v1 = ld_global_en_u4(normed_x + static_cast<int64_t>(q_start + j - 6) * channels + col);
                v2 = ld_global_en_u4(normed_x + static_cast<int64_t>(q_start + j - 3) * channels + col);
            } else {
                auto load_tap = [&](int h) -> uint4 {
                    if (h < kPleHistoryLen) {
                        return has_init
                            ? ld_global_en_u4(base_st + static_cast<int64_t>(h) * state_time_stride)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                    return ld_global_en_u4(normed_x + static_cast<int64_t>(q_start + h - kPleHistoryLen) * channels + col);
                };
                v0 = load_tap(j);
                v1 = load_tap(j + 3);
                v2 = load_tap(j + 6);
            }

            for (; j < j_end; j += 3) {
                const int64_t out_off = static_cast<int64_t>(q_start + j) * channels + col;
                const uint4 v3 = ld_global_en_u4(normed_x + out_off);
                uint4 g_v = make_uint4(0u, 0u, 0u, 0u);
                uint4 o_v = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (kHasOuter) {
                    g_v = ld_global_en_u4(gated_residual + out_off);
                    o_v = ld_global_en_u4(outer_residual + out_off);
                }
                const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
                const uint32_t a3w[4] = {v3.x, v3.y, v3.z, v3.w};
                const uint32_t gw[4] = {g_v.x, g_v.y, g_v.z, g_v.w};
                const uint32_t ow[4] = {o_v.x, o_v.y, o_v.z, o_v.w};
                uint32_t out_w[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f0 = __bfloat1622float2(unpack_u32_bf162(a0w[i]));
                    const float2 f1 = __bfloat1622float2(unpack_u32_bf162(a1w[i]));
                    const float2 f2 = __bfloat1622float2(unpack_u32_bf162(a2w[i]));
                    const float2 f3 = __bfloat1622float2(unpack_u32_bf162(a3w[i]));
                    const float2 w0f = __bfloat1622float2(unpack_u32_bf162(sm_w[0][i][lane]));
                    const float2 w1f = __bfloat1622float2(unpack_u32_bf162(sm_w[1][i][lane]));
                    const float2 w2f = __bfloat1622float2(unpack_u32_bf162(sm_w[2][i][lane]));
                    const float2 w3f = __bfloat1622float2(unpack_u32_bf162(sm_w[3][i][lane]));
                    const float a0 = fmaf(w3f.x, f3.x, fmaf(w2f.x, f2.x, fmaf(w1f.x, f1.x, w0f.x * f0.x)));
                    const float a1 = fmaf(w3f.y, f3.y, fmaf(w2f.y, f2.y, fmaf(w1f.y, f1.y, w0f.y * f0.y)));
                    const float2 cf = __bfloat1622float2(__floats2bfloat162_rn(a0, a1));
                    const __nv_bfloat162 co2 = __floats2bfloat162_rn(
                        cf.x * dev_sigmoid_fast(cf.x), cf.y * dev_sigmoid_fast(cf.y));
                    if constexpr (kHasOuter) {
                        const float2 cof = __bfloat1622float2(co2);
                        const float2 gf = __bfloat1622float2(unpack_u32_bf162(gw[i]));
                        const float2 of = __bfloat1622float2(unpack_u32_bf162(ow[i]));
                        const float2 pf = __bfloat1622float2(__floats2bfloat162_rn(gf.x + cof.x, gf.y + cof.y));
                        out_w[i] = pack_bf162_u32(__floats2bfloat162_rn(of.x + pf.x, of.y + pf.y));
                    } else {
                        out_w[i] = pack_bf162_u32(co2);
                    }
                }
                *reinterpret_cast<uint4*>(gated_residual + out_off) =
                    make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
                v0 = v1;
                v1 = v2;
                v2 = v3;
            }
        }
        cur_t = seg_end;
    }
}

__global__ void ple_dilated_conv_prefill_kernel(
    const __nv_bfloat16* __restrict__ normed_x,
    const __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weights,
    __nv_bfloat16* __restrict__ gated_residual,
    const __nv_bfloat16* __restrict__ outer_residual,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ query_start_loc,
    const uint8_t* __restrict__ has_initial_states,
    int num_reqs,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int64_t state_chan_stride,
    int channels,
    int kernel_size,
    int dilation,
    int state_len,
    int null_state_id) {
    const int t = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const int total_real = ld_global_ca_s32(&query_start_loc[num_reqs]);
    if (t >= total_real) {
        return;
    }

    // Binary search owning request in query_start_loc[0..num_reqs].
    int lo = 1;
    int hi = num_reqs + 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (mid <= num_reqs && ld_global_ca_s32(&query_start_loc[mid]) <= t) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const int r = min(lo - 1, num_reqs - 1);
    const int q_start = ld_global_ca_s32(&query_start_loc[r]);
    const int j = t - q_start;
    const int sid = ld_global_ca_s32(&state_indices[r]);
    const int64_t out_idx = static_cast<int64_t>(t) * channels + c;
    if (sid == null_state_id) {
        gated_residual[out_idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    const bool has_init = (has_initial_states == nullptr) || (ld_global_ca_u8(&has_initial_states[r]) != 0);
    const __nv_bfloat16* base_state = conv_state + static_cast<int64_t>(sid) * state_slot_stride +
                                      static_cast<int64_t>(c) * state_chan_stride;

    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        const int h = j + dilation * k;
        float tap = 0.0f;
        if (h < state_len) {
            tap = has_init ? __bfloat162float(ld_global_ca_bf16(&base_state[static_cast<int64_t>(h) * state_time_stride]))
                           : 0.0f;
        } else {
            const int in_t = q_start + h - state_len;
            tap = __bfloat162float(ld_global_ca_bf16(&normed_x[static_cast<int64_t>(in_t) * channels + c]));
        }
        const float w = __bfloat162float(conv_weights[static_cast<int64_t>(c) * kernel_size + k]);
        acc = fmaf(w, tap, acc);
    }

    const float conv = __bfloat162float(__float2bfloat16_rn(acc));
    const __nv_bfloat16 conv_out = __float2bfloat16_rn(conv * dev_sigmoid(conv));
    if (outer_residual != nullptr) {
        const __nv_bfloat16 ple_out = __float2bfloat16_rn(
            __bfloat162float(ld_global_ca_bf16(&gated_residual[out_idx])) + __bfloat162float(conv_out));
        gated_residual[out_idx] = __float2bfloat16_rn(
            __bfloat162float(ld_global_ca_bf16(&outer_residual[out_idx])) + __bfloat162float(ple_out));
    } else {
        gated_residual[out_idx] = conv_out;
    }
}

// 向量化 9 路并行 PLE 历史状态写回（128 位宽版：32 线程 x 8 BF16，每请求 32 个线程块；256 位宽版：32 线程 x 16 BF16）。
__global__ __launch_bounds__(32, 16) void ple_dilated_conv_writeback_v4_kernel(
    const __nv_bfloat16* __restrict__ normed_x,
    __nv_bfloat16* __restrict__ conv_state,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ query_start_loc,
    const uint8_t* __restrict__ has_initial_states,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int channels,
    int null_state_id) {
    const int r = blockIdx.x;
    const int col = (blockIdx.y * 32 + threadIdx.x) * 8;
    if (col >= channels) {
        return;
    }
    const int sid = ld_global_en_s32(&state_indices[r]);
    if (sid == null_state_id) {
        return;
    }
    const int q_start = ld_global_en_s32(&query_start_loc[r]);
    const int q_end = ld_global_en_s32(&query_start_loc[r + 1]);
    const int qlen = q_end - q_start;
    if (qlen <= 0) {
        return;
    }
    const bool has_init = (has_initial_states == nullptr) || (ld_global_en_u8(&has_initial_states[r]) != 0);
    __nv_bfloat16* base_st = conv_state + static_cast<int64_t>(sid) * state_slot_stride + col;

    uint4 vals[kPleHistoryLen];
    if (qlen >= kPleHistoryLen) {
        const int t0 = q_end - kPleHistoryLen;
        #pragma unroll
        for (int i = 0; i < kPleHistoryLen; ++i) {
            vals[i] = ld_global_en_u4(normed_x + static_cast<int64_t>(t0 + i) * channels + col);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kPleHistoryLen; ++i) {
            const int m = qlen + i;
            if (m < kPleHistoryLen) {
                vals[i] = has_init
                    ? ld_global_en_u4(base_st + static_cast<int64_t>(m) * state_time_stride)
                    : make_uint4(0u, 0u, 0u, 0u);
            } else {
                vals[i] = ld_global_en_u4(normed_x + static_cast<int64_t>(q_start + m - kPleHistoryLen) * channels + col);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < kPleHistoryLen; ++i) {
        *reinterpret_cast<uint4*>(base_st + static_cast<int64_t>(i) * state_time_stride) = vals[i];
    }
}

__global__ __launch_bounds__(32, 8) void ple_dilated_conv_writeback_v8_kernel(
    const __nv_bfloat16* __restrict__ normed_x,
    __nv_bfloat16* __restrict__ conv_state,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ query_start_loc,
    const uint8_t* __restrict__ has_initial_states,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int channels,
    int null_state_id) {
    const int r = blockIdx.x;
    const int col = (blockIdx.y * 32 + threadIdx.x) * 16;
    if (col >= channels) {
        return;
    }
    const int sid = ld_global_en_s32(&state_indices[r]);
    if (sid == null_state_id) {
        return;
    }
    const int q_start = ld_global_en_s32(&query_start_loc[r]);
    const int q_end = ld_global_en_s32(&query_start_loc[r + 1]);
    const int qlen = q_end - q_start;
    if (qlen <= 0) {
        return;
    }
    const bool has_init = (has_initial_states == nullptr) || (ld_global_en_u8(&has_initial_states[r]) != 0);
    __nv_bfloat16* base_st = conv_state + static_cast<int64_t>(sid) * state_slot_stride + col;

    u32x8 vals[kPleHistoryLen];
    if (qlen >= kPleHistoryLen) {
        const int t0 = q_end - kPleHistoryLen;
        #pragma unroll
        for (int i = 0; i < kPleHistoryLen; ++i) {
            vals[i] = ld_global_en_v8(normed_x + static_cast<int64_t>(t0 + i) * channels + col);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kPleHistoryLen; ++i) {
            const int m = qlen + i;
            if (m < kPleHistoryLen) {
                vals[i] = has_init
                    ? ld_global_en_v8(base_st + static_cast<int64_t>(m) * state_time_stride)
                    : make_zero_v8();
            } else {
                vals[i] = ld_global_en_v8(normed_x + static_cast<int64_t>(q_start + m - kPleHistoryLen) * channels + col);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < kPleHistoryLen; ++i) {
        st_global_wb_v8(base_st + static_cast<int64_t>(i) * state_time_stride, vals[i]);
    }
}

__global__ void ple_dilated_conv_writeback_kernel(
    const __nv_bfloat16* __restrict__ normed_x,
    __nv_bfloat16* __restrict__ conv_state,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ query_start_loc,
    const uint8_t* __restrict__ has_initial_states,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int64_t state_chan_stride,
    int channels,
    int state_len,
    int null_state_id) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const int sid = ld_global_ca_s32(&state_indices[r]);
    if (sid == null_state_id) {
        return;
    }
    const int q_start = ld_global_ca_s32(&query_start_loc[r]);
    const int q_end = ld_global_ca_s32(&query_start_loc[r + 1]);
    const int qlen = q_end - q_start;
    if (qlen <= 0) {
        return;
    }
    const bool has_init = (has_initial_states == nullptr) || (ld_global_ca_u8(&has_initial_states[r]) != 0);
    __nv_bfloat16* base_state = conv_state + static_cast<int64_t>(sid) * state_slot_stride +
                                static_cast<int64_t>(c) * state_chan_stride;

    // Fast path for Qwen4 state_len == 9: stage in registers before overwriting.
    if (state_len == kPleHistoryLen) {
        __nv_bfloat16 next_vals[kPleHistoryLen];
        #pragma unroll
        for (int i = 0; i < kPleHistoryLen; ++i) {
            const int m = qlen + i;
            if (m < kPleHistoryLen) {
                next_vals[i] = has_init
                    ? ld_global_ca_bf16(&base_state[static_cast<int64_t>(m) * state_time_stride])
                    : __float2bfloat16_rn(0.0f);
            } else {
                const int in_t = q_start + m - kPleHistoryLen;
                next_vals[i] = ld_global_ca_bf16(&normed_x[static_cast<int64_t>(in_t) * channels + c]);
            }
        }
        #pragma unroll
        for (int i = 0; i < kPleHistoryLen; ++i) {
            base_state[static_cast<int64_t>(i) * state_time_stride] = next_vals[i];
        }
        return;
    }

    // Generic path: m = qlen + i > i for qlen >= 1, so ascending overwrite is safe.
    for (int i = 0; i < state_len; ++i) {
        const int m = qlen + i;
        __nv_bfloat16 val;
        if (m < state_len) {
            val = has_init ? ld_global_ca_bf16(&base_state[static_cast<int64_t>(m) * state_time_stride])
                           : __float2bfloat16_rn(0.0f);
        } else {
            const int in_t = q_start + m - state_len;
            val = ld_global_ca_bf16(&normed_x[static_cast<int64_t>(in_t) * channels + c]);
        }
        base_state[static_cast<int64_t>(i) * state_time_stride] = val;
    }
}

inline bool is_aligned32(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 31u) == 0u;
}

inline bool is_aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool is_aligned8(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

inline bool is_aligned4(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

} // namespace

void launch_grouped_gemma_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* y,
    int num_tokens,
    int stride_x,
    int stride_y,
    int dim,
    int num_groups,
    bool weight_shared,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) {
        return;
    }
    const int group_dim = dim / num_groups;
    const int blocks = num_tokens * num_groups;
    if (group_dim == kHcHiddenSize && (stride_x % 8 == 0) && (stride_y % 8 == 0) &&
        is_aligned16(x) && is_aligned16(weight) && is_aligned16(y)) {
        grouped_gemma_rmsnorm_vec_kernel<kHcHiddenSize><<<blocks, 256, 0, stream>>>(
            x, weight, y, stride_x, stride_y, num_groups, weight_shared, eps);
    } else {
        grouped_gemma_rmsnorm_generic_kernel<<<blocks, 256, 0, stream>>>(
            x, weight, y, stride_x, stride_y, group_dim, num_groups, weight_shared, eps);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hc_combine(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* routed,
    const __nv_bfloat16* shared,
    const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection,
    __nv_bfloat16* out,
    int num_tokens,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int hc_dim,
    int hc_count,
    cudaStream_t stream) {
    if (num_tokens <= 0) {
        return;
    }
    if ((shared != nullptr) != (shared_gate != nullptr)) {
        throw std::invalid_argument("launch_hc_combine: shared and shared_gate must match");
    }
    const int threads = 256;
    const dim3 grid(num_tokens, (hc_dim + threads - 1) / threads);
    hc_combine_kernel<<<grid, threads, 0, stream>>>(
        residual, routed, shared, shared_gate, injection, out,
        stride_res, stride_routed, stride_shared, stride_inj, stride_out,
        hc_dim, hc_count);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hc_combine_norm_pdl(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* routed,
    const __nv_bfloat16* shared,
    const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out_residual,
    __nv_bfloat16* out_norm,
    int num_tokens,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    int hc_dim,
    int hc_count,
    bool weight_shared,
    float eps,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger) {
    if (num_tokens <= 0) {
        return;
    }
    if ((shared != nullptr) != (shared_gate != nullptr)) {
        throw std::invalid_argument("launch_hc_combine_norm: shared and shared_gate must match");
    }
    const int blocks = num_tokens * hc_count;
    const bool has_shared = (shared != nullptr);
    const bool aligned = (hc_dim == kHcHiddenSize) &&
                         (stride_res % 8 == 0) && (stride_routed % 8 == 0) &&
                         (!has_shared || (stride_shared % 8 == 0 && is_aligned16(shared))) &&
                         (stride_out % 8 == 0) && (stride_norm % 8 == 0) &&
                         is_aligned16(residual) && is_aligned16(routed) &&
                         is_aligned16(norm_weight) && is_aligned16(out_residual) &&
                         is_aligned16(out_norm);
    const bool aligned32 = aligned &&
                           (stride_res % 16 == 0) && (stride_routed % 16 == 0) &&
                           (!has_shared || (stride_shared % 16 == 0 && is_aligned32(shared))) &&
                           (stride_out % 16 == 0) && (stride_norm % 16 == 0) &&
                           is_aligned32(residual) && is_aligned32(routed) &&
                           is_aligned32(norm_weight) && is_aligned32(out_residual) &&
                           is_aligned32(out_norm);
    if (aligned) {
        if (hc_count == kHcCount) {
            auto launch_1s = [&]<bool kWS, bool kHS>() {
                auto invoke = [&]<bool kW, bool kT>() {
                    if constexpr (kW) {
                        launch_pdl_kernel_ex(
                            hc_combine_norm_1stream_vec_kernel<kWS, kHS, true, kT>,
                            dim3(blocks), dim3(256), stream,
                            residual, routed, shared, shared_gate, injection, norm_weight,
                            out_residual, out_norm,
                            stride_res, stride_routed, stride_shared, stride_inj,
                            stride_out, stride_norm, eps);
                    } else {
                        hc_combine_norm_1stream_vec_kernel<kWS, kHS, false, kT>
                            <<<blocks, 256, 0, stream>>>(
                                residual, routed, shared, shared_gate, injection, norm_weight,
                                out_residual, out_norm,
                                stride_res, stride_routed, stride_shared, stride_inj,
                                stride_out, stride_norm, eps);
                        Q4_CHECK_CUDA_LAUNCH();
                    }
                };
                if (pdl_wait) {
                    if (pdl_trigger) invoke.template operator()<true, true>();
                    else             invoke.template operator()<true, false>();
                } else {
                    if (pdl_trigger) invoke.template operator()<false, true>();
                    else             invoke.template operator()<false, false>();
                }
            };
            auto launch_2s_pdl = [&]<bool kWS, bool kHS>() {
                const int blocks_2s = num_tokens * 2;
                auto invoke = [&]<bool kW, bool kT>() {
                    if constexpr (kW) {
                        launch_pdl_kernel_ex(
                            hc_combine_norm_2stream_vec_kernel<kWS, kHS, true, kT>,
                            dim3(blocks_2s), dim3(256), stream,
                            residual, routed, shared, shared_gate, injection, norm_weight,
                            out_residual, out_norm,
                            stride_res, stride_routed, stride_shared, stride_inj,
                            stride_out, stride_norm, eps);
                    } else {
                        hc_combine_norm_2stream_vec_kernel<kWS, kHS, false, kT>
                            <<<blocks_2s, 256, 0, stream>>>(
                                residual, routed, shared, shared_gate, injection, norm_weight,
                                out_residual, out_norm,
                                stride_res, stride_routed, stride_shared, stride_inj,
                                stride_out, stride_norm, eps);
                        Q4_CHECK_CUDA_LAUNCH();
                    }
                };
                if (pdl_wait) {
                    if (pdl_trigger) invoke.template operator()<true, true>();
                    else             invoke.template operator()<true, false>();
                } else {
                    if (pdl_trigger) invoke.template operator()<false, true>();
                    else             invoke.template operator()<false, false>();
                }
            };
            auto launch_2s = [&]<bool kWS, bool kHS>() {
                if (aligned32) {
                    hc_combine_norm_2stream_v8_kernel<kWS, kHS><<<num_tokens * 2, 128, 0, stream>>>(
                        residual, routed, shared, shared_gate, injection, norm_weight,
                        out_residual, out_norm,
                        stride_res, stride_routed, stride_shared, stride_inj, stride_out, stride_norm,
                        eps);
                } else {
                    hc_combine_norm_2stream_vec_kernel<kWS, kHS><<<num_tokens * 2, 256, 0, stream>>>(
                        residual, routed, shared, shared_gate, injection, norm_weight,
                        out_residual, out_norm,
                        stride_res, stride_routed, stride_shared, stride_inj, stride_out, stride_norm,
                        eps);
                }
                Q4_CHECK_CUDA_LAUNCH();
            };
            auto launch_4s = [&]<bool kWS, bool kHS>() {
                if (aligned32) {
                    if (num_tokens > 2048) {
                        hc_combine_norm_4stream_v8_kernel<kWS, kHS, true><<<num_tokens, 128, 0, stream>>>(
                            residual, routed, shared, shared_gate, injection, norm_weight,
                            out_residual, out_norm,
                            stride_res, stride_routed, stride_shared, stride_inj, stride_out, stride_norm,
                            eps);
                    } else {
                        hc_combine_norm_4stream_v8_kernel<kWS, kHS, false><<<num_tokens, 128, 0, stream>>>(
                            residual, routed, shared, shared_gate, injection, norm_weight,
                            out_residual, out_norm,
                            stride_res, stride_routed, stride_shared, stride_inj, stride_out, stride_norm,
                            eps);
                    }
                } else {
                    hc_combine_norm_4stream_vec_kernel<kWS, kHS><<<num_tokens, 256, 0, stream>>>(
                        residual, routed, shared, shared_gate, injection, norm_weight,
                        out_residual, out_norm,
                        stride_res, stride_routed, stride_shared, stride_inj, stride_out, stride_norm,
                        eps);
                }
                Q4_CHECK_CUDA_LAUNCH();
            };
            auto dispatch = [&](auto fn) {
                if (weight_shared) {
                    if (has_shared) fn.template operator()<true, true>();
                    else            fn.template operator()<true, false>();
                } else {
                    if (has_shared) fn.template operator()<false, true>();
                    else            fn.template operator()<false, false>();
                }
            };
            if (num_tokens <= 12) {
                dispatch(launch_1s);
            } else if (num_tokens <= 64) {
                // 2*M 个线程块（26..128）可让 combine_norm 与 136 线程块的 Cluster-4 down 同驻 188 个 SM，
                // 避免排队等待。
                dispatch(launch_2s_pdl);
            } else if (num_tokens > 256 &&
                       (injection == nullptr || (stride_inj % 4 == 0 && is_aligned8(injection)))) {
                dispatch(launch_4s);
            } else {
                dispatch(launch_2s);
            }
        } else {
            const float inv_hc = 1.0f / static_cast<float>(hc_count);
            hc_combine_norm_vec_kernel<<<blocks, 256, 0, stream>>>(
                residual, routed, shared, shared_gate, injection, norm_weight,
                out_residual, out_norm,
                stride_res, stride_routed, stride_shared, stride_inj, stride_out, stride_norm,
                hc_count, inv_hc, weight_shared, eps);
            Q4_CHECK_CUDA_LAUNCH();
        }
    } else {
        hc_combine_norm_generic_kernel<<<blocks, 256, 0, stream>>>(
            residual, routed, shared, shared_gate, injection, norm_weight,
            out_residual, out_norm,
            stride_res, stride_routed, stride_shared, stride_inj, stride_out, stride_norm,
            hc_dim, hc_count, weight_shared, eps);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_hc_combine_norm(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* routed,
    const __nv_bfloat16* shared,
    const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out_residual,
    __nv_bfloat16* out_norm,
    int num_tokens,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    int hc_dim,
    int hc_count,
    bool weight_shared,
    float eps,
    cudaStream_t stream) {
    launch_hc_combine_norm_pdl(
        residual, routed, shared, shared_gate, injection, norm_weight,
        out_residual, out_norm,
        num_tokens, stride_res, stride_routed, stride_shared, stride_inj,
        stride_out, stride_norm, hc_dim, hc_count, weight_shared, eps, stream,
        /*pdl_wait=*/false, /*pdl_trigger=*/true);
}

void launch_hc_combine_norm_down_fused_pdl(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* routed,
    const __nv_bfloat16* shared,
    const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection,
    const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* down_weight,
    __nv_bfloat16* out_residual,
    __nv_bfloat16* out_norm,
    __nv_bfloat16* out_packed,
    int num_tokens,
    int out_rows,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    int stride_packed,
    int hc_dim,
    int hc_count,
    bool weight_shared,
    float eps,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger) {
    if (num_tokens <= 0 || out_rows <= 0) {
        return;
    }
    if ((shared != nullptr) != (shared_gate != nullptr)) {
        throw std::invalid_argument(
            "launch_hc_combine_norm_down_fused: shared and shared_gate must match");
    }
    const bool has_shared = (shared != nullptr);
    const int k_dim = hc_dim * hc_count;

    // 检查单次启动多线程块融合核函数所需的缓冲区互不重叠约束。
    auto ranges_overlap = [](const void* a, size_t a_bytes, const void* b, size_t b_bytes) -> bool {
        if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) {
            return false;
        }
        const auto a0 = reinterpret_cast<uintptr_t>(a);
        const auto a1 = a0 + a_bytes;
        const auto b0 = reinterpret_cast<uintptr_t>(b);
        const auto b1 = b0 + b_bytes;
        return (a0 < b1) && (b0 < a1);
    };
    const size_t res_bytes =
        (static_cast<size_t>(num_tokens - 1) * stride_res + k_dim) * sizeof(__nv_bfloat16);
    const size_t out_res_bytes =
        (static_cast<size_t>(num_tokens - 1) * stride_out + k_dim) * sizeof(__nv_bfloat16);
    const size_t out_norm_bytes =
        (static_cast<size_t>(num_tokens - 1) * stride_norm + k_dim) * sizeof(__nv_bfloat16);
    const size_t out_packed_bytes =
        (static_cast<size_t>(num_tokens - 1) * stride_packed + out_rows) * sizeof(__nv_bfloat16);
    const size_t inj_bytes = (injection != nullptr)
        ? (static_cast<size_t>(num_tokens - 1) * stride_inj + hc_count) * sizeof(__nv_bfloat16)
        : 0u;
    const bool non_aliased =
        !ranges_overlap(out_residual, out_res_bytes, residual, res_bytes) &&
        !ranges_overlap(out_norm, out_norm_bytes, residual, res_bytes) &&
        !ranges_overlap(out_packed, out_packed_bytes, injection, inj_bytes);

    const bool fast_geom = (num_tokens <= kHcCombineNormDownFusedMaxM) &&
                           (hc_dim == kHcHiddenSize) &&
                           (hc_count == kHcCount) &&
                           non_aliased;
    const bool fast_align = fast_geom &&
                            is_aligned32(residual) && is_aligned32(routed) &&
                            (!has_shared || is_aligned32(shared)) &&
                            is_aligned32(norm_weight) && is_aligned32(down_weight) &&
                            is_aligned32(out_residual) && is_aligned32(out_norm) &&
                            (num_tokens == 1 ||
                             ((stride_res % 16 == 0) && (stride_routed % 16 == 0) &&
                              (!has_shared || (stride_shared % 16 == 0)) &&
                              (stride_out % 16 == 0) && (stride_norm % 16 == 0)));

    if (fast_align) {
        // M = 1..64：双核函数链式提前启动快速路径（combine_norm -> Cluster-4 Tensor Core down）。
        // 前置 combine_norm 提前触发下游启动，使 down 矩阵乘能并行从 GDDR7 预取 down_weight，
        // 消除重复的 combine+RMSNorm 计算与 RMSNorm 集群同步：
        //   - M = 1..16： Cluster-K=4 BN=8（136 个线程块，寄存器 48..60，共享内存 3.2..9.7 KiB）——
        //     留出 52 个 SM 让下游 hc_silu_up_gate_mix_fused（kPre3）在 4 块分布式共享内存收尾期间预取 3/4 up_weight。
        //   - M = 17..32：Cluster-K=4 BN=16 双切片（136 个线程块，寄存器 64，共享内存 18.4 KiB）。
        //   - M = 33..64：Cluster-K=4 BN=16 M=32 Tensor Core down（136 个线程块，寄存器 64，共享内存 19.5 KiB）。
        launch_hc_combine_norm_pdl(
            residual, routed, shared, shared_gate, injection, norm_weight,
            out_residual, out_norm,
            num_tokens, stride_res, stride_routed, stride_shared, stride_inj,
            stride_out, stride_norm, hc_dim, hc_count, weight_shared, eps, stream,
            pdl_wait, /*pdl_trigger=*/true);
        if (num_tokens <= 16) {
            const dim3 grid_c4((out_rows + 7) / 8, 4);
            auto launch_c4_bn8 = [&]<int kSliceM>() {
                if (pdl_trigger) {
                    if constexpr (kSliceM == 4) {
                        if (num_tokens == 1) {
                            launch_pdl_kernel_ex(
                                hc_down_c4_bn8_tc_kernel<kSliceM, true, true, true>,
                                grid_c4, dim3(512), stream,
                                out_norm, down_weight, out_packed,
                                num_tokens, out_rows, stride_norm, stride_packed);
                            return;
                        }
                    }
                    launch_pdl_kernel_ex(
                        hc_down_c4_bn8_tc_kernel<kSliceM, true, true>,
                        grid_c4, dim3(512), stream,
                        out_norm, down_weight, out_packed,
                        num_tokens, out_rows, stride_norm, stride_packed);
                } else {
                    launch_pdl_kernel_ex(
                        hc_down_c4_bn8_tc_kernel<kSliceM, true, false>,
                        grid_c4, dim3(512), stream,
                        out_norm, down_weight, out_packed,
                        num_tokens, out_rows, stride_norm, stride_packed);
                }
            };
            if (num_tokens <= 4)      launch_c4_bn8.template operator()<4>();
            else if (num_tokens <= 8) launch_c4_bn8.template operator()<8>();
            else                      launch_c4_bn8.template operator()<16>();
        } else if (num_tokens <= 32) {
            const dim3 grid_c4_2s((out_rows + 15) / 16, 4, (num_tokens + 15) / 16);
            if (pdl_trigger) {
                launch_pdl_kernel_ex(
                    hc_down_c4_bn16_2s_tc_kernel<true, true>,
                    grid_c4_2s, dim3(512), stream,
                    out_norm, down_weight, out_packed,
                    num_tokens, out_rows, stride_norm, stride_packed);
            } else {
                launch_pdl_kernel_ex(
                    hc_down_c4_bn16_2s_tc_kernel<true, false>,
                    grid_c4_2s, dim3(512), stream,
                    out_norm, down_weight, out_packed,
                    num_tokens, out_rows, stride_norm, stride_packed);
            }
        } else {
            const dim3 grid_c4((out_rows + 15) / 16, 4, (num_tokens + 31) / 32);
            if (pdl_trigger) {
                launch_pdl_kernel_ex(
                    hc_down_c4_16_m32_kernel<true, true, true>,
                    grid_c4, dim3(512), stream,
                    out_norm, down_weight, out_packed,
                    num_tokens, out_rows, stride_norm, stride_packed);
            } else {
                launch_pdl_kernel_ex(
                    hc_down_c4_16_m32_kernel<true, true, false>,
                    grid_c4, dim3(512), stream,
                    out_norm, down_weight, out_packed,
                    num_tokens, out_rows, stride_norm, stride_packed);
            }
        }
        return;
    }

    // Race-free 2-step fallback for M > 64, non-32B aligned, aliased buffers, or non-Qwen4 geometry.
    launch_hc_combine_norm_pdl(
        residual, routed, shared, shared_gate, injection, norm_weight,
        out_residual, out_norm,
        num_tokens, stride_res, stride_routed, stride_shared, stride_inj,
        stride_out, stride_norm, hc_dim, hc_count, weight_shared, eps, stream,
        pdl_wait, /*pdl_trigger=*/false);
    const dim3 grid(num_tokens, out_rows);
    hc_down_generic_kernel<<<grid, 256, 0, stream>>>(
        out_norm, down_weight, out_packed, out_rows, k_dim, stride_norm, stride_packed);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hc_combine_norm_down_fused(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* routed,
    const __nv_bfloat16* shared,
    const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection,
    const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* down_weight,
    __nv_bfloat16* out_residual,
    __nv_bfloat16* out_norm,
    __nv_bfloat16* out_packed,
    int num_tokens,
    int out_rows,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    int stride_packed,
    int hc_dim,
    int hc_count,
    bool weight_shared,
    float eps,
    cudaStream_t stream) {
    launch_hc_combine_norm_down_fused_pdl(
        residual, routed, shared, shared_gate, injection, norm_weight, down_weight,
        out_residual, out_norm, out_packed,
        num_tokens, out_rows, stride_res, stride_routed, stride_shared, stride_inj,
        stride_out, stride_norm, stride_packed, hc_dim, hc_count, weight_shared, eps, stream,
        /*pdl_wait=*/false, /*pdl_trigger=*/true);
}

void launch_hc_silu(
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    int num_tokens,
    int stride_x,
    int stride_y,
    int dim,
    int hc_count,
    cudaStream_t stream) {
    if (num_tokens <= 0) {
        return;
    }
    if (dim == kHcLowRank && (stride_x % 8 == 0) && (stride_y % 8 == 0) &&
        is_aligned16(x) && is_aligned16(y)) {
        if (hc_count == kHcCount && num_tokens <= 512) {
            hc_silu_vec2_kernel<<<num_tokens, 128, 0, stream>>>(
                x, y, stride_x, stride_y);
        } else {
            const int blocks = (num_tokens + 3) / 4;
            if (hc_count == kHcCount) {
                hc_silu_vec256_kernel<true><<<blocks, 128, 0, stream>>>(
                    x, y, num_tokens, stride_x, stride_y, hc_count);
            } else {
                hc_silu_vec256_kernel<false><<<blocks, 128, 0, stream>>>(
                    x, y, num_tokens, stride_x, stride_y, hc_count);
            }
        }
    } else {
        const int threads = (dim <= 256) ? 256 : 512;
        hc_silu_kernel<<<num_tokens, threads, 0, stream>>>(
            x, y, stride_x, stride_y, dim, hc_count);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hc_gate_mix(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    __nv_bfloat16* y,
    int num_tokens,
    int stride_x,
    int stride_gate,
    int stride_y,
    int hc_dim,
    int hc_count,
    cudaStream_t stream) {
    if (num_tokens <= 0) {
        return;
    }
    const bool aligned = (hc_dim == kHcHiddenSize) && (hc_count == kHcCount) &&
                         (stride_x % 8 == 0) && (stride_gate % 8 == 0) && (stride_y % 8 == 0) &&
                         is_aligned16(x) && is_aligned16(gate) && is_aligned16(y);
    if (aligned) {
        if (num_tokens <= 16) {
            const dim3 grid(num_tokens, 16);
            hc_gate_mix_vec2_kernel<16><<<grid, 64, 0, stream>>>(
                x, gate, y, stride_x, stride_gate, stride_y);
        } else if (num_tokens <= 256) {
            const dim3 grid(num_tokens, 8);
            hc_gate_mix_vec2_kernel<8><<<grid, 128, 0, stream>>>(
                x, gate, y, stride_x, stride_gate, stride_y);
        } else if ((stride_x % 16 == 0) && (stride_gate % 16 == 0) && (stride_y % 16 == 0) &&
                   is_aligned32(x) && is_aligned32(gate) && is_aligned32(y)) {
            if (num_tokens <= 2048) {
                hc_gate_mix_v8_kernel<4, true, false><<<num_tokens * 4, 32, 0, stream>>>(
                    x, gate, y, stride_x, stride_gate, stride_y);
            } else {
                // 使用 L1+L2 用后即释放的 256 位宽读取，每行 4 个按行连续的单线程束线程块。
                hc_gate_mix_v8_kernel<4, true, true><<<num_tokens * 4, 32, 0, stream>>>(
                    x, gate, y, stride_x, stride_gate, stride_y);
            }
        } else {
            hc_gate_mix_vec_kernel<true><<<num_tokens, 256, 0, stream>>>(
                x, gate, y, stride_x, stride_gate, stride_y);
        }
    } else {
        const int threads = 256;
        const dim3 grid(num_tokens, (hc_dim + threads - 1) / threads);
        const float inv_hc = 1.0f / static_cast<float>(hc_count);
        hc_gate_mix_kernel<<<grid, threads, 0, stream>>>(
            x, gate, y, stride_x, stride_gate, stride_y, hc_dim, hc_count, inv_hc);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hc_silu_up_gate_mix_fused_pdl(
    const __nv_bfloat16* hc_packed,
    const __nv_bfloat16* up_weight,
    const __nv_bfloat16* hc_norm,
    __nv_bfloat16* out,
    int num_tokens,
    int stride_packed,
    int stride_norm,
    int stride_out,
    int hc_dim,
    int hc_count,
    int hc_rank,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    __nv_bfloat16* aux_capture_out,
    int aux_capture_stride) {
    if (num_tokens <= 0) {
        return;
    }
    const bool has_aux = (aux_capture_out != nullptr);
    const int eff_aux_stride =
        (has_aux && aux_capture_stride <= 0) ? stride_out : aux_capture_stride;
    const bool fast_geom = (num_tokens <= 64) &&
                           (hc_dim == kHcHiddenSize) &&
                           (hc_count == kHcCount) &&
                           (hc_rank == kHcLowRank);
    const bool fast_align = fast_geom &&
                            is_aligned32(up_weight) &&
                            (stride_packed % 8 == 0) && is_aligned16(hc_packed) &&
                            (stride_norm % 2 == 0) && is_aligned4(hc_norm) &&
                            (stride_out % 2 == 0) && is_aligned4(out) &&
                            (!has_aux || ((eff_aux_stride % 2 == 0) && is_aligned4(aux_capture_out)));
    if (fast_align) {
        const bool packed32 = (stride_packed % 16 == 0) && is_aligned32(hc_packed);
        constexpr int kBlocks = kHcHiddenSize / 8; // 256 个线程块 x 4 个线程束 x 2 列 = 2048 列
        auto run_tc = [&]<int kMT, bool kP32, bool kMS, int kWarps = 4>() {
            constexpr int kGridX = kHcHiddenSize / (kWarps * 2);
            constexpr int kThreads = kWarps * 32;
            const dim3 grid(kGridX, kMS ? ((num_tokens + kMT - 1) / kMT) : 1);
            auto invoke = [&]<bool kW, bool kT, bool kAux>() {
                if constexpr (kW) {
                    if constexpr (kT && kMT <= 8 && kP32 && !kMS && !kAux) {
                        if (num_tokens == 1) {
                            launch_pdl_kernel_ex(
                                hc_silu_up_gate_mix_fused_tc_kernel<kMT, kP32, kMS, true, kT, kAux, kWarps, true>,
                                grid, dim3(kThreads), stream,
                                hc_packed, up_weight, hc_norm, out,
                                num_tokens, stride_packed, stride_norm, stride_out,
                                aux_capture_out, eff_aux_stride);
                            return;
                        }
                    }
                    launch_pdl_kernel_ex(
                        hc_silu_up_gate_mix_fused_tc_kernel<kMT, kP32, kMS, true, kT, kAux, kWarps>,
                        grid, dim3(kThreads), stream,
                        hc_packed, up_weight, hc_norm, out,
                        num_tokens, stride_packed, stride_norm, stride_out,
                        aux_capture_out, eff_aux_stride);
                } else {
                    hc_silu_up_gate_mix_fused_tc_kernel<kMT, kP32, kMS, false, kT, kAux, kWarps>
                        <<<grid, kThreads, 0, stream>>>(
                            hc_packed, up_weight, hc_norm, out,
                            num_tokens, stride_packed, stride_norm, stride_out,
                            aux_capture_out, eff_aux_stride);
                    Q4_CHECK_CUDA_LAUNCH();
                }
            };
            auto dispatch_aux = [&]<bool kW, bool kT>() {
                if (has_aux) invoke.template operator()<kW, kT, true>();
                else         invoke.template operator()<kW, kT, false>();
            };
            if (pdl_wait) {
                if (pdl_trigger) dispatch_aux.template operator()<true, true>();
                else             dispatch_aux.template operator()<true, false>();
            } else {
                if (pdl_trigger) dispatch_aux.template operator()<false, true>();
                else             dispatch_aux.template operator()<false, false>();
            }
        };
        auto run_tc_m32 = [&]<bool kP32, bool kRetainL2>() {
            const dim3 grid(kBlocks, (num_tokens + 31) / 32);
            auto invoke = [&]<bool kW, bool kT, bool kAux>() {
                if constexpr (kW) {
                    launch_pdl_kernel_ex(
                        hc_silu_up_gate_mix_fused_tc_m32_kernel<kP32, kRetainL2, true, kT, kAux>,
                        grid, dim3(128), stream,
                        hc_packed, up_weight, hc_norm, out,
                        num_tokens, stride_packed, stride_norm, stride_out,
                        aux_capture_out, eff_aux_stride);
                } else {
                    hc_silu_up_gate_mix_fused_tc_m32_kernel<kP32, kRetainL2, false, kT, kAux>
                        <<<grid, 128, 0, stream>>>(
                            hc_packed, up_weight, hc_norm, out,
                            num_tokens, stride_packed, stride_norm, stride_out,
                            aux_capture_out, eff_aux_stride);
                    Q4_CHECK_CUDA_LAUNCH();
                }
            };
            auto dispatch_aux = [&]<bool kW, bool kT>() {
                if (has_aux) invoke.template operator()<kW, kT, true>();
                else         invoke.template operator()<kW, kT, false>();
            };
            if (pdl_wait) {
                if (pdl_trigger) dispatch_aux.template operator()<true, true>();
                else             dispatch_aux.template operator()<true, false>();
            } else {
                if (pdl_trigger) dispatch_aux.template operator()<false, true>();
                else             dispatch_aux.template operator()<false, false>();
            }
        };
        if (num_tokens <= 4) {
            if (packed32) run_tc.template operator()<4, true, false, 4>();
            else          run_tc.template operator()<4, false, false, 4>();
        } else if (num_tokens <= 8) {
            // 256 线程（8 个线程束，128 个线程块）：减少一半重复的 SiLU 运算，单轮加载 s_x，更便于与前序核函数并行常驻。
            if (packed32) run_tc.template operator()<8, true, false, 8>();
            else          run_tc.template operator()<8, false, false, 4>();
        } else if (num_tokens <= 12) {
            if (packed32) run_tc.template operator()<16, true, false, 8>();
            else          run_tc.template operator()<16, false, false, 4>();
        } else if (num_tokens <= 16) {
            // 512 threads (16 warps, 64 CTAs) share the GPU with the 136-CTA down projection.
            if (packed32) run_tc.template operator()<16, true, false, 16>();
            else          run_tc.template operator()<16, false, false, 4>();
        } else if (num_tokens <= 32) {
            // Two 16-row M slices of 512 threads (128 CTAs total, L2::evict_normal).
            if (packed32) run_tc.template operator()<16, true, true, 16>();
            else          run_tc.template operator()<16, false, true, 4>();
        } else {
            if (packed32) run_tc_m32.template operator()<true, true>();
            else          run_tc_m32.template operator()<false, true>();
        }
    } else {
        const int threads = 256;
        const dim3 grid(num_tokens, (hc_dim + threads - 1) / threads);
        const float inv_hc = 1.0f / static_cast<float>(hc_count);
        hc_silu_up_gate_mix_generic_kernel<<<grid, threads, 0, stream>>>(
            hc_packed, up_weight, hc_norm, out,
            stride_packed, stride_norm, stride_out,
            hc_dim, hc_count, hc_rank, inv_hc,
            aux_capture_out, eff_aux_stride);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_hc_silu_up_gate_mix_fused(
    const __nv_bfloat16* hc_packed,
    const __nv_bfloat16* up_weight,
    const __nv_bfloat16* hc_norm,
    __nv_bfloat16* out,
    int num_tokens,
    int stride_packed,
    int stride_norm,
    int stride_out,
    int hc_dim,
    int hc_count,
    int hc_rank,
    cudaStream_t stream) {
    launch_hc_silu_up_gate_mix_fused_pdl(
        hc_packed, up_weight, hc_norm, out,
        num_tokens, stride_packed, stride_norm, stride_out,
        hc_dim, hc_count, hc_rank, stream,
        /*pdl_wait=*/true, /*pdl_trigger=*/true);
}

void launch_ple_fp8_dequant_scale(
    const uint8_t* raw_fp8,
    const __nv_bfloat16* scale,
    __nv_bfloat16* out,
    int num_tokens,
    int width,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(num_tokens) * width;
    if (total <= 0) {
        return;
    }
    if ((total % 16 == 0) && is_aligned16(raw_fp8) && is_aligned32(out)) {
        const int64_t total_vec16 = total / 16;
        const int blocks = static_cast<int>((total_vec16 + 63) / 64);
        ple_fp8_dequant_scale_v8_kernel<<<blocks, 64, 0, stream>>>(
            raw_fp8, scale, out, total_vec16);
    } else if ((total % 16 == 0) && is_aligned16(raw_fp8) && is_aligned16(out)) {
        const int64_t total_vec16 = total / 16;
        const int blocks = static_cast<int>((total_vec16 + 63) / 64);
        ple_fp8_dequant_scale_vec_kernel<<<blocks, 64, 0, stream>>>(
            raw_fp8, scale, out, total_vec16);
    } else {
        const int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        ple_fp8_dequant_scale_kernel<<<blocks, threads, 0, stream>>>(raw_fp8, scale, out, total);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_ple_gate_pdl(
    const __nv_bfloat16* key,
    const __nv_bfloat16* value,
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* norm_key_w,
    const __nv_bfloat16* norm_qry_w,
    const __nv_bfloat16* norm_conv_w,
    __nv_bfloat16* gated,
    __nv_bfloat16* normed,
    int num_tokens,
    int stride_key,
    int stride_value,
    int h,
    int hc_count,
    float eps,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger) {
    if (num_tokens <= 0) {
        return;
    }
    const bool aligned16 = (h == kPleValueDim) && (stride_key % 8 == 0) && (stride_value % 8 == 0) &&
                           is_aligned16(key) && is_aligned16(value) && is_aligned16(hidden) &&
                           is_aligned16(norm_key_w) && is_aligned16(norm_qry_w) &&
                           is_aligned16(norm_conv_w) && is_aligned16(gated) && is_aligned16(normed);
    const bool aligned32 = aligned16 && (stride_key % 16 == 0) && (stride_value % 16 == 0) &&
                           is_aligned32(key) && is_aligned32(value) && is_aligned32(hidden) &&
                           is_aligned32(norm_key_w) && is_aligned32(norm_qry_w) &&
                           is_aligned32(norm_conv_w) && is_aligned32(gated) && is_aligned32(normed);
    auto dispatch_pdl = [&](auto fn) {
        if (pdl_wait) {
            if (pdl_trigger) fn.template operator()<true, true>();
            else             fn.template operator()<true, false>();
        } else {
            if (pdl_trigger) fn.template operator()<false, true>();
            else             fn.template operator()<false, false>();
        }
    };
    if (aligned32) {
        const int blocks = num_tokens * hc_count;
        auto run_v8 = [&]<bool kHc4>() {
            dispatch_pdl([&]<bool kW, bool kT>() {
                if constexpr (kW) {
                    launch_pdl_kernel_ex(
                        ple_gate_v8_kernel<kHc4, true, kT>,
                        dim3(blocks), dim3(128), stream,
                        key, value, hidden, norm_key_w, norm_qry_w, norm_conv_w,
                        gated, normed, stride_key, stride_value, hc_count, eps);
                } else {
                    ple_gate_v8_kernel<kHc4, false, kT><<<blocks, 128, 0, stream>>>(
                        key, value, hidden, norm_key_w, norm_qry_w, norm_conv_w,
                        gated, normed, stride_key, stride_value, hc_count, eps);
                    Q4_CHECK_CUDA_LAUNCH();
                }
            });
        };
        if (hc_count == kHcCount) run_v8.template operator()<true>();
        else                      run_v8.template operator()<false>();
    } else if (aligned16) {
        const int blocks = num_tokens * hc_count;
        auto run_v4 = [&]<bool kHc4>() {
            dispatch_pdl([&]<bool kW, bool kT>() {
                if constexpr (kW) {
                    launch_pdl_kernel_ex(
                        ple_gate_vec_kernel<kHc4, true, kT>,
                        dim3(blocks), dim3(256), stream,
                        key, value, hidden, norm_key_w, norm_qry_w, norm_conv_w,
                        gated, normed, stride_key, stride_value, hc_count, eps);
                } else {
                    ple_gate_vec_kernel<kHc4, false, kT><<<blocks, 256, 0, stream>>>(
                        key, value, hidden, norm_key_w, norm_qry_w, norm_conv_w,
                        gated, normed, stride_key, stride_value, hc_count, eps);
                    Q4_CHECK_CUDA_LAUNCH();
                }
            });
        };
        if (hc_count == kHcCount) run_v4.template operator()<true>();
        else                      run_v4.template operator()<false>();
    } else {
        const dim3 grid(num_tokens, hc_count);
        ple_gate_generic_kernel<<<grid, 256, 0, stream>>>(
            key, value, hidden, norm_key_w, norm_qry_w, norm_conv_w,
            gated, normed, stride_key, stride_value, h, hc_count, eps);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_ple_gate(
    const __nv_bfloat16* key,
    const __nv_bfloat16* value,
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* norm_key_w,
    const __nv_bfloat16* norm_qry_w,
    const __nv_bfloat16* norm_conv_w,
    __nv_bfloat16* gated,
    __nv_bfloat16* normed,
    int num_tokens,
    int stride_key,
    int stride_value,
    int h,
    int hc_count,
    float eps,
    cudaStream_t stream) {
    launch_ple_gate_pdl(
        key, value, hidden, norm_key_w, norm_qry_w, norm_conv_w,
        gated, normed, num_tokens, stride_key, stride_value, h, hc_count, eps, stream,
        /*pdl_wait=*/false, /*pdl_trigger=*/true);
}

void launch_ple_dilated_conv_decode_pdl(
    const __nv_bfloat16* normed_x,
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* conv_weights,
    __nv_bfloat16* gated_residual,
    const __nv_bfloat16* outer_residual,
    const int32_t* state_indices,
    const uint8_t* has_initial_states,
    int num_reqs,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int64_t state_chan_stride,
    int channels,
    int kernel_size,
    int dilation,
    int null_state_id,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger) {
    if (num_reqs <= 0) {
        return;
    }
    const bool qwen4_geom = (kernel_size == kPleKernelSize) && (dilation == kPleDilation) &&
                            (state_chan_stride == 1);
    const bool aligned16 = qwen4_geom && (channels % 8 == 0) &&
                           (state_slot_stride % 8 == 0) && (state_time_stride % 8 == 0) &&
                           is_aligned16(normed_x) && is_aligned16(conv_state) &&
                           is_aligned16(conv_weights) && is_aligned16(gated_residual) &&
                           (outer_residual == nullptr || is_aligned16(outer_residual));
    const bool aligned32 = aligned16 && (channels % 16 == 0) &&
                           (state_slot_stride % 16 == 0) && (state_time_stride % 16 == 0) &&
                           is_aligned32(normed_x) && is_aligned32(conv_state) &&
                           is_aligned32(conv_weights) && is_aligned32(gated_residual) &&
                           (outer_residual == nullptr || is_aligned32(outer_residual));
    auto dispatch_pdl = [&](auto fn) {
        if (pdl_wait) {
            if (pdl_trigger) fn.template operator()<true, true>();
            else             fn.template operator()<true, false>();
        } else {
            if (pdl_trigger) fn.template operator()<false, true>();
            else             fn.template operator()<false, false>();
        }
    };
    if (aligned32 && num_reqs > 32) {
        const dim3 grid(num_reqs, (channels + 511) / 512);
        auto run_v8 = [&]<bool kHasOuter>() {
            dispatch_pdl([&]<bool kW, bool kT>() {
                if constexpr (kW) {
                    launch_pdl_kernel_ex(
                        ple_dilated_conv_decode_v8_kernel<kHasOuter, true, kT>,
                        grid, dim3(32), stream,
                        normed_x, conv_state, conv_weights, gated_residual, outer_residual,
                        state_indices, has_initial_states,
                        state_slot_stride, state_time_stride, channels, null_state_id);
                } else {
                    ple_dilated_conv_decode_v8_kernel<kHasOuter, false, kT>
                        <<<grid, 32, 0, stream>>>(
                            normed_x, conv_state, conv_weights, gated_residual, outer_residual,
                            state_indices, has_initial_states,
                            state_slot_stride, state_time_stride, channels, null_state_id);
                    Q4_CHECK_CUDA_LAUNCH();
                }
            });
        };
        if (outer_residual != nullptr) run_v8.template operator()<true>();
        else                           run_v8.template operator()<false>();
    } else if (aligned16) {
        const dim3 grid(num_reqs, (channels + 255) / 256);
        auto run_v4 = [&]<bool kHasOuter>() {
            dispatch_pdl([&]<bool kW, bool kT>() {
                if constexpr (kW) {
                    launch_pdl_kernel_ex(
                        ple_dilated_conv_decode_v4_kernel<kHasOuter, true, kT>,
                        grid, dim3(32), stream,
                        normed_x, conv_state, conv_weights, gated_residual, outer_residual,
                        state_indices, has_initial_states,
                        state_slot_stride, state_time_stride, channels, null_state_id);
                } else {
                    ple_dilated_conv_decode_v4_kernel<kHasOuter, false, kT>
                        <<<grid, 32, 0, stream>>>(
                            normed_x, conv_state, conv_weights, gated_residual, outer_residual,
                            state_indices, has_initial_states,
                            state_slot_stride, state_time_stride, channels, null_state_id);
                    Q4_CHECK_CUDA_LAUNCH();
                }
            });
        };
        if (outer_residual != nullptr) run_v4.template operator()<true>();
        else                           run_v4.template operator()<false>();
    } else {
        const int state_len = (kernel_size - 1) * dilation;
        const int threads = 256;
        const dim3 grid(num_reqs, (channels + threads - 1) / threads);
        ple_dilated_conv_decode_kernel<<<grid, threads, 0, stream>>>(
            normed_x, conv_state, conv_weights, gated_residual, outer_residual,
            state_indices, has_initial_states,
            state_slot_stride, state_time_stride, state_chan_stride,
            channels, kernel_size, dilation, state_len, null_state_id);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_ple_dilated_conv_decode(
    const __nv_bfloat16* normed_x,
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* conv_weights,
    __nv_bfloat16* gated_residual,
    const __nv_bfloat16* outer_residual,
    const int32_t* state_indices,
    const uint8_t* has_initial_states,
    int num_reqs,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int64_t state_chan_stride,
    int channels,
    int kernel_size,
    int dilation,
    int null_state_id,
    cudaStream_t stream) {
    launch_ple_dilated_conv_decode_pdl(
        normed_x, conv_state, conv_weights, gated_residual, outer_residual,
        state_indices, has_initial_states,
        num_reqs, state_slot_stride, state_time_stride, state_chan_stride,
        channels, kernel_size, dilation, null_state_id, stream,
        /*pdl_wait=*/true, /*pdl_trigger=*/true);
}

void launch_ple_dilated_conv_prefill(
    const __nv_bfloat16* normed_x,
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* conv_weights,
    __nv_bfloat16* gated_residual,
    const __nv_bfloat16* outer_residual,
    const int32_t* state_indices,
    const int32_t* query_start_loc,
    const uint8_t* has_initial_states,
    int total_tokens,
    int num_reqs,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int64_t state_chan_stride,
    int channels,
    int kernel_size,
    int dilation,
    int null_state_id,
    cudaStream_t stream) {
    if (total_tokens <= 0 || num_reqs <= 0) {
        return;
    }
    const bool qwen4_geom = (kernel_size == kPleKernelSize) && (dilation == kPleDilation) &&
                            (state_chan_stride == 1);
    const bool aligned16 = qwen4_geom && (channels % 8 == 0) &&
                           (state_slot_stride % 8 == 0) && (state_time_stride % 8 == 0) &&
                           is_aligned16(normed_x) && is_aligned16(conv_state) &&
                           is_aligned16(conv_weights) && is_aligned16(gated_residual) &&
                           (outer_residual == nullptr || is_aligned16(outer_residual));
    const bool aligned32 = aligned16 && (channels % 16 == 0) &&
                           (state_slot_stride % 16 == 0) && (state_time_stride % 16 == 0) &&
                           is_aligned32(normed_x) && is_aligned32(conv_state) &&
                           is_aligned32(conv_weights) && is_aligned32(gated_residual) &&
                           (outer_residual == nullptr || is_aligned32(outer_residual));
    if (aligned32) {
        const int c_tiles = (channels + 511) / 512;
        if (outer_residual != nullptr) {
            if (total_tokens <= 96) {
                const dim3 grid_fwd((total_tokens + 2) / 3, c_tiles);
                ple_dilated_conv_prefill_3w_v8_kernel<3, true><<<grid_fwd, 96, 0, stream>>>(
                    normed_x, conv_state, conv_weights, gated_residual, outer_residual,
                    state_indices, query_start_loc, has_initial_states,
                    num_reqs, state_slot_stride, state_time_stride, channels, null_state_id);
            } else if (total_tokens <= 300) {
                const dim3 grid_fwd((total_tokens + 5) / 6, c_tiles);
                ple_dilated_conv_prefill_3w_v8_kernel<6, true><<<grid_fwd, 96, 0, stream>>>(
                    normed_x, conv_state, conv_weights, gated_residual, outer_residual,
                    state_indices, query_start_loc, has_initial_states,
                    num_reqs, state_slot_stride, state_time_stride, channels, null_state_id);
            } else if (total_tokens <= 1024) {
                const dim3 grid_fwd((total_tokens + 11) / 12, c_tiles);
                ple_dilated_conv_prefill_3w_v8_kernel<12, true><<<grid_fwd, 96, 0, stream>>>(
                    normed_x, conv_state, conv_weights, gated_residual, outer_residual,
                    state_indices, query_start_loc, has_initial_states,
                    num_reqs, state_slot_stride, state_time_stride, channels, null_state_id);
            } else {
                const dim3 grid_fwd((total_tokens + 47) / 48, c_tiles);
                ple_dilated_conv_prefill_3w_v8_kernel<48, true><<<grid_fwd, 96, 0, stream>>>(
                    normed_x, conv_state, conv_weights, gated_residual, outer_residual,
                    state_indices, query_start_loc, has_initial_states,
                    num_reqs, state_slot_stride, state_time_stride, channels, null_state_id);
            }
        } else {
            const dim3 grid_fwd((total_tokens + 11) / 12, c_tiles);
            ple_dilated_conv_prefill_3w_v8_kernel<12, false><<<grid_fwd, 96, 0, stream>>>(
                normed_x, conv_state, conv_weights, gated_residual, outer_residual,
                state_indices, query_start_loc, has_initial_states,
                num_reqs, state_slot_stride, state_time_stride, channels, null_state_id);
        }
    } else if (aligned16) {
        const int c_tiles = (channels + 255) / 256;
        const dim3 grid_fwd((total_tokens + 11) / 12, c_tiles);
        if (outer_residual != nullptr) {
            ple_dilated_conv_prefill_3w_v4_kernel<12, true><<<grid_fwd, 96, 0, stream>>>(
                normed_x, conv_state, conv_weights, gated_residual, outer_residual,
                state_indices, query_start_loc, has_initial_states,
                num_reqs, state_slot_stride, state_time_stride, channels, null_state_id);
        } else {
            ple_dilated_conv_prefill_3w_v4_kernel<12, false><<<grid_fwd, 96, 0, stream>>>(
                normed_x, conv_state, conv_weights, gated_residual, outer_residual,
                state_indices, query_start_loc, has_initial_states,
                num_reqs, state_slot_stride, state_time_stride, channels, null_state_id);
        }
    } else {
        const int state_len = (kernel_size - 1) * dilation;
        const int threads = 256;
        const dim3 grid_fwd(total_tokens, (channels + threads - 1) / threads);
        ple_dilated_conv_prefill_kernel<<<grid_fwd, threads, 0, stream>>>(
            normed_x, conv_state, conv_weights, gated_residual, outer_residual,
            state_indices, query_start_loc, has_initial_states,
            num_reqs, state_slot_stride, state_time_stride, state_chan_stride,
            channels, kernel_size, dilation, state_len, null_state_id);
    }
    Q4_CHECK_CUDA_LAUNCH();

    // Separate writeback ensures every token reads the unmodified initial state.
    if (aligned32 && num_reqs > 8) {
        const dim3 grid_wb(num_reqs, (channels + 511) / 512);
        ple_dilated_conv_writeback_v8_kernel<<<grid_wb, 32, 0, stream>>>(
            normed_x, conv_state, state_indices, query_start_loc, has_initial_states,
            state_slot_stride, state_time_stride, channels, null_state_id);
    } else if (aligned16) {
        const dim3 grid_wb(num_reqs, (channels + 255) / 256);
        ple_dilated_conv_writeback_v4_kernel<<<grid_wb, 32, 0, stream>>>(
            normed_x, conv_state, state_indices, query_start_loc, has_initial_states,
            state_slot_stride, state_time_stride, channels, null_state_id);
    } else {
        const int state_len = (kernel_size - 1) * dilation;
        const int threads = 256;
        const dim3 grid_wb(num_reqs, (channels + threads - 1) / threads);
        ple_dilated_conv_writeback_kernel<<<grid_wb, threads, 0, stream>>>(
            normed_x, conv_state, state_indices, query_start_loc, has_initial_states,
            state_slot_stride, state_time_stride, state_chan_stride,
            channels, state_len, null_state_id);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

} // namespace q4::engine
