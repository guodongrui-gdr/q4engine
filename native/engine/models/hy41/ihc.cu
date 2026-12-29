#include "engine/models/hy41/ihc.hpp"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/core/cuda_raii.hpp"
#include "engine/ops/sm120_primitives.cuh"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#endif

namespace q4::engine::hy41 {

#if defined(__CUDACC__)

namespace {

constexpr int kMaxGenericHcMult = 32;

// 静态 Split-K 中间归约缓冲（转置排布）：
// 覆盖 T <= 255 且 T * split_k <= 4096 的全部小批量与中等批量 Split-K 路径。
// T >= 256 直接走单趟 kTileM = 8 二维分块路径，避免第二阶段重复读取 hidden_streams。
// 按 [row][t * split_k + s] 排布（9 行 x 4096 float = 144 KiB 静态显存），
// 让第二阶段每个 warp 在归约单行分片时按连续 4 字节完全合并访存。
// 零运行时显存分配，无内存泄漏，完全支持 CUDA Graph 录制与回放。
constexpr int kSplitKMaxTokens = 15;
constexpr int kTiledSplitKMaxTokens = 255;
constexpr int kSplitKMaxSlots = 4096;
constexpr int kSplitKNumRows = 9;
__device__ float g_ihc_splitk_partials[kSplitKNumRows][kSplitKMaxSlots];

inline bool is_aligned_8(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

inline bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

inline bool is_aligned_32(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u;
}

// ----------------------------------------------------------------------------
// 设备端访存原语（支持 SM120 原生 256 位宽加载/写回与核函数提前启动内存序）
//
// 可变缓冲区读取统一使用 asm volatile + "memory" 屏障，确保编译器不会将读取
// 提前到 pdl_wait_primary() 之前；全局写回统一使用正常写回存储，禁止优先淘汰缓存写回。
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t ld_global_en_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.L1::evict_normal.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_global_nc_u32(const void* ptr) {
    uint32_t v;
    asm("ld.global.nc.u32 %0, [%1];"
        : "=r"(v)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float2 ld_fn_f2_evict_first(const float2* ptr) {
    float2 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm("ld.global.nc.L2::128B.v2.f32 {%0, %1}, [%2];"
        : "=f"(v.x), "=f"(v.y)
        : "l"(ptr));
#else
    asm("ld.global.nc.v2.f32 {%0, %1}, [%2];"
        : "=f"(v.x), "=f"(v.y)
        : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ float ld_global_en_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.L1::evict_normal.f32 %0, [%1];"
                 : "=f"(v)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint2 ld_global_en_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.L1::evict_normal.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_global_en_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::evict_normal.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ float4 ld_global_en_f4(const void* ptr) {
    float4 v;
    asm volatile("ld.global.L1::evict_normal.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ void ld_global_en_u4x2(const void* ptr, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("ld.global.L1::evict_normal.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                   "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(ptr)
                 : "memory");
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    a = ld_global_en_u4(p);
    b = ld_global_en_u4(p + 1);
#endif
}

__device__ __forceinline__ uint2 ld_global_nc_u2(const void* ptr) {
    uint2 v;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_nc_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_nc_f4(const void* ptr) {
    float4 v;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ld_global_nc_u4x2(const void* ptr, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm("ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    a = ld_global_nc_u4(p);
    b = ld_global_nc_u4(p + 1);
#endif
}

// 不可变 hc_fn 权重流式 256 位宽读取：
// 单 token 时用 L2::evict_first 避免污染二级缓存，多 token 时保留在二级缓存供同批复用。
template <bool kL2EvictFirst, bool kUseV8>
__device__ __forceinline__ void ld_fn_f4x2(const float4* ptr, float4& a, float4& b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    if constexpr (kUseV8) {
        if constexpr (kL2EvictFirst) {
            asm("ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.f32 "
                "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w),
                  "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w)
                : "l"(ptr));
        } else {
            asm("ld.global.L1::no_allocate.L2::evict_normal.L2::128B.v8.f32 "
                "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w),
                  "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w)
                : "l"(ptr));
        }
        return;
    }
#endif
    a = ld_global_nc_f4(ptr);
    b = ld_global_nc_f4(ptr + 1);
}

__device__ __forceinline__ void st_global_wb_u4x2(void* ptr, uint4 a, uint4 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr),
                    "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
                    "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w)
                 : "memory");
#else
    uint4* p = reinterpret_cast<uint4*>(ptr);
    p[0] = a;
    p[1] = b;
#endif
}

// ----------------------------------------------------------------------------
// 设备端基础转换、无溢出 Sigmoid 与块内归约（零函数调用、零线程栈占用、严格 FP32）
// ----------------------------------------------------------------------------
__device__ __forceinline__ float bf16_lo_f32(uint32_t pair_bits) {
    return __uint_as_float(pair_bits << 16);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t pair_bits) {
    return __uint_as_float(pair_bits & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
    const __nv_bfloat162 packed = __floats2bfloat162_rn(lo, hi);
    uint32_t bits = 0u;
    memcpy(&bits, &packed, sizeof(bits));
    return bits;
}

// 使用 -|x| * log2(e) <= 0 避免大负数溢出，配合一次牛顿迭代使倒数达到接近全精度 FP32，
// 不调用 libdevice expf/div，零额外函数调用与零线程栈占用。
__device__ __forceinline__ float dev_sigmoid_f32(float x) {
    constexpr float kNegLog2E = -1.4426950408889634074f;
    float e = 0.0f;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(fabsf(x) * kNegLog2E));
    const float denom = 1.0f + e;
    float r = 0.0f;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(denom));
    r = r * fmaf(-denom, r, 2.0f);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float sum_sq_u2_bf16(uint2 v) {
    float s = 0.0f;
    const float x0 = bf16_lo_f32(v.x);
    const float x1 = bf16_hi_f32(v.x);
    const float x2 = bf16_lo_f32(v.y);
    const float x3 = bf16_hi_f32(v.y);
    s = fmaf(x0, x0, s);
    s = fmaf(x1, x1, s);
    s = fmaf(x2, x2, s);
    s = fmaf(x3, x3, s);
    return s;
}

__device__ __forceinline__ float sum_sq_u4_bf16(uint4 v) {
    float s = 0.0f;
    const float x0 = bf16_lo_f32(v.x);
    const float x1 = bf16_hi_f32(v.x);
    const float x2 = bf16_lo_f32(v.y);
    const float x3 = bf16_hi_f32(v.y);
    const float x4 = bf16_lo_f32(v.z);
    const float x5 = bf16_hi_f32(v.z);
    const float x6 = bf16_lo_f32(v.w);
    const float x7 = bf16_hi_f32(v.w);
    s = fmaf(x0, x0, s);
    s = fmaf(x1, x1, s);
    s = fmaf(x2, x2, s);
    s = fmaf(x3, x3, s);
    s = fmaf(x4, x4, s);
    s = fmaf(x5, x5, s);
    s = fmaf(x6, x6, s);
    s = fmaf(x7, x7, s);
    return s;
}

__device__ __forceinline__ float dot8_from_f4x2(
    float acc,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float4 wa, float4 wb) {
    acc = fmaf(x0, wa.x, acc);
    acc = fmaf(x1, wa.y, acc);
    acc = fmaf(x2, wa.z, acc);
    acc = fmaf(x3, wa.w, acc);
    acc = fmaf(x4, wb.x, acc);
    acc = fmaf(x5, wb.y, acc);
    acc = fmaf(x6, wb.z, acc);
    acc = fmaf(x7, wb.w, acc);
    return acc;
}

__device__ __forceinline__ float dot8_f32(
    float acc,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    const float4* __restrict__ row_f4,
    int64_t f4_idx) {
    const float4 wa = ld_global_nc_f4(row_f4 + f4_idx);
    const float4 wb = ld_global_nc_f4(row_f4 + f4_idx + 1);
    return dot8_from_f4x2(acc, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);
}

__device__ __forceinline__ uint32_t collapse4_pair_bf16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    float p0, float p1, float p2, float p3) {
    float lo = p0 * bf16_lo_f32(a0);
    lo = fmaf(p1, bf16_lo_f32(a1), lo);
    lo = fmaf(p2, bf16_lo_f32(a2), lo);
    lo = fmaf(p3, bf16_lo_f32(a3), lo);

    float hi = p0 * bf16_hi_f32(a0);
    hi = fmaf(p1, bf16_hi_f32(a1), hi);
    hi = fmaf(p2, bf16_hi_f32(a2), hi);
    hi = fmaf(p3, bf16_hi_f32(a3), hi);

    return pack_bf16x2_rn(lo, hi);
}

__device__ __forceinline__ uint4 collapse4_u4_bf16(
    uint4 a0, uint4 a1, uint4 a2, uint4 a3,
    float p0, float p1, float p2, float p3) {
    uint4 res;
    res.x = collapse4_pair_bf16(a0.x, a1.x, a2.x, a3.x, p0, p1, p2, p3);
    res.y = collapse4_pair_bf16(a0.y, a1.y, a2.y, a3.y, p0, p1, p2, p3);
    res.z = collapse4_pair_bf16(a0.z, a1.z, a2.z, a3.z, p0, p1, p2, p3);
    res.w = collapse4_pair_bf16(a0.w, a1.w, a2.w, a3.w, p0, p1, p2, p3);
    return res;
}

__device__ __forceinline__ uint32_t add_pair_bf16(uint32_t a, uint32_t b) {
    return pack_bf16x2_rn(
        bf16_lo_f32(a) + bf16_lo_f32(b),
        bf16_hi_f32(a) + bf16_hi_f32(b));
}

__device__ __forceinline__ uint4 add_u4_bf16(uint4 a, uint4 b) {
    uint4 out;
    out.x = add_pair_bf16(a.x, b.x);
    out.y = add_pair_bf16(a.y, b.y);
    out.z = add_pair_bf16(a.z, b.z);
    out.w = add_pair_bf16(a.w, b.w);
    return out;
}

__device__ __forceinline__ uint32_t fma_pair_bf16(float w, uint32_t b_bits, uint32_t r_bits) {
    return pack_bf16x2_rn(
        fmaf(w, bf16_lo_f32(b_bits), bf16_lo_f32(r_bits)),
        fmaf(w, bf16_hi_f32(b_bits), bf16_hi_f32(r_bits)));
}

__device__ __forceinline__ uint4 fma_u4_bf16(float w, uint4 b_u4, uint4 r_u4) {
    uint4 out;
    out.x = fma_pair_bf16(w, b_u4.x, r_u4.x);
    out.y = fma_pair_bf16(w, b_u4.y, r_u4.y);
    out.z = fma_pair_bf16(w, b_u4.z, r_u4.z);
    out.w = fma_pair_bf16(w, b_u4.w, r_u4.w);
    return out;
}

__device__ __forceinline__ uint4 fma_u4_bf16_from_f32(
    float w,
    float n0, float n1, float n2, float n3,
    float n4, float n5, float n6, float n7,
    uint4 r_u4) {
    uint4 out;
    out.x = pack_bf16x2_rn(
        fmaf(w, n0, bf16_lo_f32(r_u4.x)),
        fmaf(w, n1, bf16_hi_f32(r_u4.x)));
    out.y = pack_bf16x2_rn(
        fmaf(w, n2, bf16_lo_f32(r_u4.y)),
        fmaf(w, n3, bf16_hi_f32(r_u4.y)));
    out.z = pack_bf16x2_rn(
        fmaf(w, n4, bf16_lo_f32(r_u4.z)),
        fmaf(w, n5, bf16_hi_f32(r_u4.z)));
    out.w = pack_bf16x2_rn(
        fmaf(w, n6, bf16_lo_f32(r_u4.w)),
        fmaf(w, n7, bf16_hi_f32(r_u4.w)));
    return out;
}

// 模板化 T5 风格 BF16 RMSNorm：weight * bf16(x * inv_rms)
template <bool kHasWeight>
__device__ __forceinline__ uint32_t rmsnorm_pair_bf16(
    uint32_t x_bits, uint32_t w_bits, float inv_rms) {
    const uint32_t n_bits = pack_bf16x2_rn(
        bf16_lo_f32(x_bits) * inv_rms,
        bf16_hi_f32(x_bits) * inv_rms);
    if constexpr (!kHasWeight) {
        return n_bits;
    } else {
        return pack_bf16x2_rn(
            bf16_lo_f32(w_bits) * bf16_lo_f32(n_bits),
            bf16_hi_f32(w_bits) * bf16_hi_f32(n_bits));
    }
}

template <bool kHasWeight>
__device__ __forceinline__ uint2 rmsnorm_u2_bf16(uint2 xv, uint2 wv, float inv_rms) {
    uint2 out;
    out.x = rmsnorm_pair_bf16<kHasWeight>(xv.x, wv.x, inv_rms);
    out.y = rmsnorm_pair_bf16<kHasWeight>(xv.y, wv.y, inv_rms);
    return out;
}

template <bool kHasWeight>
__device__ __forceinline__ uint4 rmsnorm_u4_bf16(uint4 xv, uint4 wv, float inv_rms) {
    uint4 out;
    out.x = rmsnorm_pair_bf16<kHasWeight>(xv.x, wv.x, inv_rms);
    out.y = rmsnorm_pair_bf16<kHasWeight>(xv.y, wv.y, inv_rms);
    out.z = rmsnorm_pair_bf16<kHasWeight>(xv.z, wv.z, inv_rms);
    out.w = rmsnorm_pair_bf16<kHasWeight>(xv.w, wv.w, inv_rms);
    return out;
}

// 单次同步的 256 线程（8 个 warp）块内求和归约
__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem8) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    val = ::q4::engine::warp_reduce_sum_f32(val);
    if (lane == 0) {
        smem8[warp] = val;
    }
    __syncthreads();
    const int j = lane & 7;
    float total = smem8[j];
    total += __shfl_xor_sync(0xFFFFFFFFu, total, 4, 8);
    total += __shfl_xor_sync(0xFFFFFFFFu, total, 2, 8);
    total += __shfl_xor_sync(0xFFFFFFFFu, total, 1, 8);
    return total;
}

// 单次同步的 192 线程（6 个 warp）块内求和归约：
// 1 次 warp 内归约 + 1 次块同步 + 共享内存广播 6 元素树形求和（零额外 shuffle）。
__device__ __forceinline__ float block_reduce_sum_192(float val, float* smem6) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    val = ::q4::engine::warp_reduce_sum_f32(val);
    if (lane == 0) {
        smem6[warp] = val;
    }
    __syncthreads();
    const float s01 = smem6[0] + smem6[1];
    const float s23 = smem6[2] + smem6[3];
    const float s45 = smem6[4] + smem6[5];
    return (s01 + s23) + s45;
}

// 单次同步的 128 线程（4 个 warp）块内求和归约
__device__ __forceinline__ float block_reduce_sum_128(float val, float* smem4) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    val = ::q4::engine::warp_reduce_sum_f32(val);
    if (lane == 0) {
        smem4[warp] = val;
    }
    __syncthreads();
    return (smem4[0] + smem4[1]) + (smem4[2] + smem4[3]);
}

// 单次同步的 64 线程（2 个 warp）块内求和归约
__device__ __forceinline__ float block_reduce_sum_64(float val, float* smem2) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    val = ::q4::engine::warp_reduce_sum_f32(val);
    if (lane == 0) {
        smem2[warp] = val;
    }
    __syncthreads();
    return smem2[0] + smem2[1];
}

// ============================================================================
// 1. iHC 前置合流核函数（含 Split-K 小批量快路径、2D 分块预填充快路径、融合 T5 RMSNorm）
// ============================================================================

// 1a-0. 单 token（T = 1, H = 3072, C = 4）行切分 Split-K 第一阶段：
// grid = (48, 4)（共 192 个线程块，铺满 188 SM），block = 32（每线程块 1 个 warp，零共享内存，零块同步）。
// blockIdx.y 将 hc_fn 的 8 行切分为 4 组（每块仅 2 行），在等待前序核函数完成前将本块
// 2 组 256 位权重提前预取到寄存器；blockIdx.y == 0 同时负责累计平方和并写入第 8 行。
template <bool kUseV8>
__global__ __launch_bounds__(32)
void ihc_pre_collapse_splitk_t1_stage1_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_fn) {
    const int s = static_cast<int>(blockIdx.x);
    const int r_base = static_cast<int>(blockIdx.y) * 2;
    const int lane = static_cast<int>(threadIdx.x);

    constexpr int64_t kD = 12288;
    constexpr int64_t kFnRowF4 = kD >> 2;  // 3072
    const int64_t v = static_cast<int64_t>(s) * 32 + lane;
    const int64_t f4_idx = v << 1;

    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_fn);
    const int64_t base_row = static_cast<int64_t>(r_base) * kFnRowF4 + f4_idx;

    // 在等待前序核函数完成前一次性预取本块全部 2 行不可变权重。
    float4 w0a, w0b, w1a, w1b;
    ld_fn_f4x2<true, kUseV8>(fn_f4 + base_row + 0 * kFnRowF4, w0a, w0b);
    ld_fn_f4x2<true, kUseV8>(fn_f4 + base_row + 1 * kFnRowF4, w1a, w1b);

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    const uint4* hs_u4 = reinterpret_cast<const uint4*>(hidden_streams);
    const uint4 hv = ld_global_en_u4(hs_u4 + v);
    const float x0 = bf16_lo_f32(hv.x);
    const float x1 = bf16_hi_f32(hv.x);
    const float x2 = bf16_lo_f32(hv.y);
    const float x3 = bf16_hi_f32(hv.y);
    const float x4 = bf16_lo_f32(hv.z);
    const float x5 = bf16_hi_f32(hv.z);
    const float x6 = bf16_lo_f32(hv.w);
    const float x7 = bf16_hi_f32(hv.w);

    float acc0 = dot8_from_f4x2(0.0f, x0, x1, x2, x3, x4, x5, x6, x7, w0a, w0b);
    float acc1 = dot8_from_f4x2(0.0f, x0, x1, x2, x3, x4, x5, x6, x7, w1a, w1b);

    acc0 = ::q4::engine::warp_reduce_sum_f32(acc0);
    acc1 = ::q4::engine::warp_reduce_sum_f32(acc1);

    float sum_sq = 0.0f;
    if (r_base == 0) {
        sum_sq = fmaf(x0, x0, sum_sq);
        sum_sq = fmaf(x1, x1, sum_sq);
        sum_sq = fmaf(x2, x2, sum_sq);
        sum_sq = fmaf(x3, x3, sum_sq);
        sum_sq = fmaf(x4, x4, sum_sq);
        sum_sq = fmaf(x5, x5, sum_sq);
        sum_sq = fmaf(x6, x6, sum_sq);
        sum_sq = fmaf(x7, x7, sum_sq);
        sum_sq = ::q4::engine::warp_reduce_sum_f32(sum_sq);
    }

    if (lane < 2) {
        g_ihc_splitk_partials[r_base + lane][s] = (lane == 0) ? acc0 : acc1;
    } else if (r_base == 0 && lane == 2) {
        g_ihc_splitk_partials[8][s] = sum_sq;
    }
}

// 1a. 小批量（T = 2..15, H = 3072, C = 4）Split-K 第一阶段：
// grid = (split_k, T), block = 32（每线程块 1 个 warp，零共享内存，零块同步）。
// split_k 取 48 / 24 / 12（整除 1536/32=48），充分铺满多流处理器并行流式读取 hc_fn。
template <bool kL2EvictFirst, bool kUseV8>
__global__ __launch_bounds__(32)
void ihc_pre_collapse_splitk_stage1_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_fn,
    int split_k) {
    const int s = static_cast<int>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);

    constexpr int64_t kD = 12288;
    constexpr int64_t kDVec8 = kD >> 3;      // 1536
    constexpr int64_t kFnRowF4 = kD >> 2;    // 3072
    const int64_t chunk_vec8 = kDVec8 / split_k;
    const int64_t v_begin = static_cast<int64_t>(s) * chunk_vec8;
    const int64_t v_end = v_begin + chunk_vec8;

    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_fn);

    // 在等待前序核函数完成前提前预取首组不可变权重，隐藏显存访问延迟。
    float4 w0a_pref, w0b_pref;
    ld_fn_f4x2<kL2EvictFirst, kUseV8>(fn_f4 + ((v_begin + lane) << 1), w0a_pref, w0b_pref);

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    const uint4* hs_u4 = reinterpret_cast<const uint4*>(hidden_streams + t * kD);

    float sum_sq = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;

    for (int64_t v = v_begin + lane; v < v_end; v += 32) {
        const uint4 hv = ld_global_en_u4(hs_u4 + v);
        const float x0 = bf16_lo_f32(hv.x);
        const float x1 = bf16_hi_f32(hv.x);
        const float x2 = bf16_lo_f32(hv.y);
        const float x3 = bf16_hi_f32(hv.y);
        const float x4 = bf16_lo_f32(hv.z);
        const float x5 = bf16_hi_f32(hv.z);
        const float x6 = bf16_lo_f32(hv.w);
        const float x7 = bf16_hi_f32(hv.w);

        sum_sq = fmaf(x0, x0, sum_sq);
        sum_sq = fmaf(x1, x1, sum_sq);
        sum_sq = fmaf(x2, x2, sum_sq);
        sum_sq = fmaf(x3, x3, sum_sq);
        sum_sq = fmaf(x4, x4, sum_sq);
        sum_sq = fmaf(x5, x5, sum_sq);
        sum_sq = fmaf(x6, x6, sum_sq);
        sum_sq = fmaf(x7, x7, sum_sq);

        const int64_t f4_idx = v << 1;
        float4 wa, wb;
        if (v == v_begin + lane) {
            wa = w0a_pref;
            wb = w0b_pref;
        } else {
            ld_fn_f4x2<kL2EvictFirst, kUseV8>(fn_f4 + f4_idx, wa, wb);
        }
        acc0 = dot8_from_f4x2(acc0, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);

        ld_fn_f4x2<kL2EvictFirst, kUseV8>(fn_f4 + 1 * kFnRowF4 + f4_idx, wa, wb);
        acc1 = dot8_from_f4x2(acc1, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);

        ld_fn_f4x2<kL2EvictFirst, kUseV8>(fn_f4 + 2 * kFnRowF4 + f4_idx, wa, wb);
        acc2 = dot8_from_f4x2(acc2, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);

        ld_fn_f4x2<kL2EvictFirst, kUseV8>(fn_f4 + 3 * kFnRowF4 + f4_idx, wa, wb);
        acc3 = dot8_from_f4x2(acc3, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);

        ld_fn_f4x2<kL2EvictFirst, kUseV8>(fn_f4 + 4 * kFnRowF4 + f4_idx, wa, wb);
        acc4 = dot8_from_f4x2(acc4, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);

        ld_fn_f4x2<kL2EvictFirst, kUseV8>(fn_f4 + 5 * kFnRowF4 + f4_idx, wa, wb);
        acc5 = dot8_from_f4x2(acc5, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);

        ld_fn_f4x2<kL2EvictFirst, kUseV8>(fn_f4 + 6 * kFnRowF4 + f4_idx, wa, wb);
        acc6 = dot8_from_f4x2(acc6, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);

        ld_fn_f4x2<kL2EvictFirst, kUseV8>(fn_f4 + 7 * kFnRowF4 + f4_idx, wa, wb);
        acc7 = dot8_from_f4x2(acc7, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);
    }

    acc0 = ::q4::engine::warp_reduce_sum_f32(acc0);
    acc1 = ::q4::engine::warp_reduce_sum_f32(acc1);
    acc2 = ::q4::engine::warp_reduce_sum_f32(acc2);
    acc3 = ::q4::engine::warp_reduce_sum_f32(acc3);
    acc4 = ::q4::engine::warp_reduce_sum_f32(acc4);
    acc5 = ::q4::engine::warp_reduce_sum_f32(acc5);
    acc6 = ::q4::engine::warp_reduce_sum_f32(acc6);
    acc7 = ::q4::engine::warp_reduce_sum_f32(acc7);
    sum_sq = ::q4::engine::warp_reduce_sum_f32(sum_sq);

    if (lane < 9) {
        const float val =
            (lane == 0) ? acc0 :
            (lane == 1) ? acc1 :
            (lane == 2) ? acc2 :
            (lane == 3) ? acc3 :
            (lane == 4) ? acc4 :
            (lane == 5) ? acc5 :
            (lane == 6) ? acc6 :
            (lane == 7) ? acc7 : sum_sq;
        const int64_t slot = t * split_k + s;
        g_ihc_splitk_partials[lane][slot] = val;
    }
}

// 1a-2. 中等批量与预填充（16 <= T <= 2048, H = 3072, C = 4）2D 分块 + Split-K 第一阶段：
// grid = (ceil(T/16), split_k), block = 256（8 个 warp，每 warp 处理 2 个 token）。
// 每步沿 K 维处理 BK = 256（总计 48 步，按 split_k 均分），使用 256 位宽读取 hc_fn 到
// 无存储体冲突的双缓冲共享内存 smem_fn_lo/hi[2][8][32]（16 KiB），兼顾 16 倍权重复用
// 与高多流处理器占用率；部分和写入转置静态缓冲供第二阶段合并归约。
template <bool kUseV8>
__global__ __launch_bounds__(256)
void ihc_pre_collapse_hc4_tiled_splitk_stage1_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_fn,
    int num_tokens,
    int split_k,
    int steps_per_split) {
    constexpr int kTileM = 16;
    constexpr int64_t kD = 12288;
    constexpr int64_t kFnRowF4 = kD >> 2;  // 3072

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * kTileM;
    const int s = static_cast<int>(blockIdx.y);
    const int step_begin = s * steps_per_split;

    const int64_t t_a = t0 + 2 * warp;
    const int64_t t_b = t_a + 1;
    const bool has_a = (t_a < num_tokens);
    const bool has_b = (t_b < num_tokens);

    __shared__ float4 smem_fn_lo[2][8][32];
    __shared__ float4 smem_fn_hi[2][8][32];

    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_fn);
    const int fn_row = warp;
    const int fn_col = lane;
    const int64_t fn_row_base = static_cast<int64_t>(fn_row) * kFnRowF4;

    // 在等待前序核函数完成前预取本分片第 0 步的 hc_fn 权重。
    float4 pref_lo, pref_hi;
    ld_fn_f4x2<false, kUseV8>(
        fn_f4 + fn_row_base + static_cast<int64_t>(step_begin) * 64 + (fn_col << 1),
        pref_lo, pref_hi);
    smem_fn_lo[0][fn_row][fn_col] = pref_lo;
    smem_fn_hi[0][fn_row][fn_col] = pref_hi;

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();
    __syncthreads();

    const uint4* hs_a = has_a ? reinterpret_cast<const uint4*>(hidden_streams + t_a * kD) : nullptr;
    const uint4* hs_b = has_b ? reinterpret_cast<const uint4*>(hidden_streams + t_b * kD) : nullptr;

    float sq_a = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float sq_b = 0.0f, b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

    for (int i = 0; i < steps_per_split; ++i) {
        const int step = step_begin + i;
        const int cur = i & 1;
        const int nxt = cur ^ 1;

        float4 next_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 next_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i + 1 < steps_per_split) {
            ld_fn_f4x2<false, kUseV8>(
                fn_f4 + fn_row_base + static_cast<int64_t>(step + 1) * 64 + (fn_col << 1),
                next_lo, next_hi);
        }

        const int u4_idx = step * 32 + lane;
        float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f, xa3 = 0.0f;
        float xa4 = 0.0f, xa5 = 0.0f, xa6 = 0.0f, xa7 = 0.0f;
        float xb0 = 0.0f, xb1 = 0.0f, xb2 = 0.0f, xb3 = 0.0f;
        float xb4 = 0.0f, xb5 = 0.0f, xb6 = 0.0f, xb7 = 0.0f;

        if (has_a) {
            const uint4 va = ld_global_en_u4(hs_a + u4_idx);
            xa0 = bf16_lo_f32(va.x); xa1 = bf16_hi_f32(va.x);
            xa2 = bf16_lo_f32(va.y); xa3 = bf16_hi_f32(va.y);
            xa4 = bf16_lo_f32(va.z); xa5 = bf16_hi_f32(va.z);
            xa6 = bf16_lo_f32(va.w); xa7 = bf16_hi_f32(va.w);
            sq_a = fmaf(xa0, xa0, sq_a); sq_a = fmaf(xa1, xa1, sq_a);
            sq_a = fmaf(xa2, xa2, sq_a); sq_a = fmaf(xa3, xa3, sq_a);
            sq_a = fmaf(xa4, xa4, sq_a); sq_a = fmaf(xa5, xa5, sq_a);
            sq_a = fmaf(xa6, xa6, sq_a); sq_a = fmaf(xa7, xa7, sq_a);
        }
        if (has_b) {
            const uint4 vb = ld_global_en_u4(hs_b + u4_idx);
            xb0 = bf16_lo_f32(vb.x); xb1 = bf16_hi_f32(vb.x);
            xb2 = bf16_lo_f32(vb.y); xb3 = bf16_hi_f32(vb.y);
            xb4 = bf16_lo_f32(vb.z); xb5 = bf16_hi_f32(vb.z);
            xb6 = bf16_lo_f32(vb.w); xb7 = bf16_hi_f32(vb.w);
            sq_b = fmaf(xb0, xb0, sq_b); sq_b = fmaf(xb1, xb1, sq_b);
            sq_b = fmaf(xb2, xb2, sq_b); sq_b = fmaf(xb3, xb3, sq_b);
            sq_b = fmaf(xb4, xb4, sq_b); sq_b = fmaf(xb5, xb5, sq_b);
            sq_b = fmaf(xb6, xb6, sq_b); sq_b = fmaf(xb7, xb7, sq_b);
        }

        auto fma8 = [&](float& acc_a, float& acc_b, int r) {
            const float4 wa = smem_fn_lo[cur][r][lane];
            const float4 wb = smem_fn_hi[cur][r][lane];
            acc_a = dot8_from_f4x2(acc_a, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7, wa, wb);
            acc_b = dot8_from_f4x2(acc_b, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, wa, wb);
        };
        fma8(a0, b0, 0);
        fma8(a1, b1, 1);
        fma8(a2, b2, 2);
        fma8(a3, b3, 3);
        fma8(a4, b4, 4);
        fma8(a5, b5, 5);
        fma8(a6, b6, 6);
        fma8(a7, b7, 7);

        if (i + 1 < steps_per_split) {
            smem_fn_lo[nxt][fn_row][fn_col] = next_lo;
            smem_fn_hi[nxt][fn_row][fn_col] = next_hi;
            __syncthreads();
        }
    }

    sq_a = ::q4::engine::warp_reduce_sum_f32(sq_a);
    a0 = ::q4::engine::warp_reduce_sum_f32(a0);
    a1 = ::q4::engine::warp_reduce_sum_f32(a1);
    a2 = ::q4::engine::warp_reduce_sum_f32(a2);
    a3 = ::q4::engine::warp_reduce_sum_f32(a3);
    a4 = ::q4::engine::warp_reduce_sum_f32(a4);
    a5 = ::q4::engine::warp_reduce_sum_f32(a5);
    a6 = ::q4::engine::warp_reduce_sum_f32(a6);
    a7 = ::q4::engine::warp_reduce_sum_f32(a7);
    if (has_a && lane < 9) {
        const float val =
            (lane == 0) ? a0 :
            (lane == 1) ? a1 :
            (lane == 2) ? a2 :
            (lane == 3) ? a3 :
            (lane == 4) ? a4 :
            (lane == 5) ? a5 :
            (lane == 6) ? a6 :
            (lane == 7) ? a7 : sq_a;
        g_ihc_splitk_partials[lane][t_a * split_k + s] = val;
    }
    sq_b = ::q4::engine::warp_reduce_sum_f32(sq_b);
    b0 = ::q4::engine::warp_reduce_sum_f32(b0);
    b1 = ::q4::engine::warp_reduce_sum_f32(b1);
    b2 = ::q4::engine::warp_reduce_sum_f32(b2);
    b3 = ::q4::engine::warp_reduce_sum_f32(b3);
    b4 = ::q4::engine::warp_reduce_sum_f32(b4);
    b5 = ::q4::engine::warp_reduce_sum_f32(b5);
    b6 = ::q4::engine::warp_reduce_sum_f32(b6);
    b7 = ::q4::engine::warp_reduce_sum_f32(b7);
    if (has_b && lane < 9) {
        const float val =
            (lane == 0) ? b0 :
            (lane == 1) ? b1 :
            (lane == 2) ? b2 :
            (lane == 3) ? b3 :
            (lane == 4) ? b4 :
            (lane == 5) ? b5 :
            (lane == 6) ? b6 :
            (lane == 7) ? b7 : sq_b;
        g_ihc_splitk_partials[lane][t_b * split_k + s] = val;
    }
}

// 1b. Split-K 第二阶段：合并归约分片 + 4 路合流 + 可选融合 T5 RMSNorm。
// grid = (T), block = 192（每线程负责 16 个 BF16 元素，单趟覆盖 H=3072）。
// 当 kWaitBeforeLoadStreams 为 false 时，第一阶段只读 hidden_streams，因此可在等待前序完成前
// 预先加载 4 路 hidden_streams；当 kWaitBeforeLoadStreams 为 true（融合后置写回路径）时，
// 第一阶段会更新 hidden_streams，必须先完成前序网格同步再读取。
template <bool kFuseRmsNorm, bool kHasNormWeight, bool kUseV8, bool kWaitBeforeLoadStreams = false>
__global__ __launch_bounds__(192)
void ihc_pre_collapse_splitk_stage2_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ post_weights_out,
    int split_k,
    float rms_eps,
    float hc_eps,
    float hc_magnitude) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // 提前预取不可变的归一化权重与超连接标量参数。
    uint4 w_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 w_hi = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kFuseRmsNorm && kHasNormWeight) {
        if constexpr (kUseV8) {
            ld_global_nc_u4x2(norm_weight + tid * 16, w_lo, w_hi);
        } else {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_weight);
            w_lo = ld_global_nc_u4(w_u4 + tid);
            w_hi = ld_global_nc_u4(w_u4 + tid + 192);
        }
    }
    float base_pref = 0.0f;
    float scale_pref = 0.0f;
    if (lane < 8) {
        base_pref = __ldg(hc_base + lane);
        scale_pref = __ldg(hc_scale + (lane < 4 ? 0 : 1));
    }

    const __nv_bfloat16* hs_row = hidden_streams + t * 12288;
    uint4 a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
    auto load_streams = [&]() {
        if constexpr (kUseV8) {
            const int off = tid * 16;
            ld_global_en_u4x2(hs_row + 0 * 3072 + off, a0_lo, a0_hi);
            ld_global_en_u4x2(hs_row + 1 * 3072 + off, a1_lo, a1_hi);
            ld_global_en_u4x2(hs_row + 2 * 3072 + off, a2_lo, a2_hi);
            ld_global_en_u4x2(hs_row + 3 * 3072 + off, a3_lo, a3_hi);
        } else {
            const uint4* s0 = reinterpret_cast<const uint4*>(hs_row);
            const uint4* s1 = s0 + 384;
            const uint4* s2 = s1 + 384;
            const uint4* s3 = s2 + 384;
            a0_lo = ld_global_en_u4(s0 + tid);
            a1_lo = ld_global_en_u4(s1 + tid);
            a2_lo = ld_global_en_u4(s2 + tid);
            a3_lo = ld_global_en_u4(s3 + tid);
            a0_hi = ld_global_en_u4(s0 + tid + 192);
            a1_hi = ld_global_en_u4(s1 + tid + 192);
            a2_hi = ld_global_en_u4(s2 + tid + 192);
            a3_hi = ld_global_en_u4(s3 + tid + 192);
        }
    };

    if constexpr (!kWaitBeforeLoadStreams) {
        load_streams();
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    if constexpr (kWaitBeforeLoadStreams) {
        load_streams();
    }

    __shared__ float smem_totals[9];
    __shared__ float smem6[6];

    // 6 个 warp 按连续 4 字节合并读取转置部分和（warp 0..5 归约 0..5，warp 0..2 再归约 6..8）。
    // 将 warp_reduce_sum_f32 保持在统一控制流中，避免分支发散的集体同步开销。
    const int64_t base_slot = t * split_k;
    {
        float acc = 0.0f;
        if constexpr (kWaitBeforeLoadStreams) {
            for (int idx = lane; idx < split_k; idx += 32) {
                acc += ld_global_en_f32(&g_ihc_splitk_partials[warp][base_slot + idx]);
            }
        } else {
            if (lane < split_k) {
                acc += ld_global_en_f32(&g_ihc_splitk_partials[warp][base_slot + lane]);
            }
            if (lane + 32 < split_k) {
                acc += ld_global_en_f32(&g_ihc_splitk_partials[warp][base_slot + lane + 32]);
            }
        }
        acc = ::q4::engine::warp_reduce_sum_f32(acc);
        if (lane == 0) {
            smem_totals[warp] = acc;
        }
    }
    {
        const int r = warp + 6;
        float acc = 0.0f;
        if (warp < 3) {
            if constexpr (kWaitBeforeLoadStreams) {
                for (int idx = lane; idx < split_k; idx += 32) {
                    acc += ld_global_en_f32(&g_ihc_splitk_partials[r][base_slot + idx]);
                }
            } else {
                if (lane < split_k) {
                    acc += ld_global_en_f32(&g_ihc_splitk_partials[r][base_slot + lane]);
                }
                if (lane + 32 < split_k) {
                    acc += ld_global_en_f32(&g_ihc_splitk_partials[r][base_slot + lane + 32]);
                }
            }
        }
        acc = ::q4::engine::warp_reduce_sum_f32(acc);
        if (warp < 3 && lane == 0) {
            smem_totals[r] = acc;
        }
    }
    __syncthreads();

    // 每个 warp 自行计算 4 个前置合流权重并通过 warp 广播分发，省去第 2 次块同步与 smem_pre 读写；
    // 仅 warp 0 写回 post_weights_out。
    float pre_val = 0.0f;
    if (lane < 8) {
        const float inv_rms = rsqrtf(fmaf(smem_totals[8], 1.0f / 12288.0f, rms_eps));
        const float m = smem_totals[lane] * inv_rms;
        const float sig = dev_sigmoid_f32(fmaf(m, scale_pref, base_pref));
        if (lane < 4) {
            pre_val = sig + hc_eps;
        } else if (warp == 0) {
            post_weights_out[t * 4 + (lane - 4)] = fmaf(hc_magnitude, sig, hc_eps);
        }
    }
    const float p0 = __shfl_sync(0xFFFFFFFFu, pre_val, 0);
    const float p1 = __shfl_sync(0xFFFFFFFFu, pre_val, 1);
    const float p2 = __shfl_sync(0xFFFFFFFFu, pre_val, 2);
    const float p3 = __shfl_sync(0xFFFFFFFFu, pre_val, 3);

    uint4 c_lo = collapse4_u4_bf16(a0_lo, a1_lo, a2_lo, a3_lo, p0, p1, p2, p3);
    uint4 c_hi = collapse4_u4_bf16(a0_hi, a1_hi, a2_hi, a3_hi, p0, p1, p2, p3);

    if constexpr (kFuseRmsNorm) {
        const float sq = sum_sq_u4_bf16(c_lo) + sum_sq_u4_bf16(c_hi);
        const float total_sq = block_reduce_sum_192(sq, smem6);
        const float inv_rms_h = rsqrtf(fmaf(total_sq, 1.0f / 3072.0f, rms_eps));
        c_lo = rmsnorm_u4_bf16<kHasNormWeight>(c_lo, w_lo, inv_rms_h);
        c_hi = rmsnorm_u4_bf16<kHasNormWeight>(c_hi, w_hi, inv_rms_h);
    }

    __nv_bfloat16* out_row = out + t * 3072;
    if constexpr (kUseV8) {
        st_global_wb_u4x2(out_row + tid * 16, c_lo, c_hi);
    } else {
        uint4* dst = reinterpret_cast<uint4*>(out_row);
        dst[tid] = c_lo;
        dst[tid + 192] = c_hi;
    }
}

// 1c. 预填充与大批量（T >= 256, H = 3072, C = 4）单趟 2D 分块核函数：
// 每线程块处理 kTileM = 8 个 token（8 个 warp，每 warp 独立处理 1 个 token），
// T = 1024 时发射 128 块，T = 1536 时发射 192 块（直接铺满 188 SM，零第二阶段发射，
// 消除整批 hidden_streams 跨阶段重复读取）。
// 第一阶段沿 K 维步进 BK = 512（仅 24 步、24 次同步），256 位宽双缓冲加载 hc_fn 到
// 无存储体冲突共享内存；第二阶段 4 组 × 64 线程（每 token 2 个 warp）并行合流并融合
// 可选 T5 RMSNorm，全部 8 个 warp 满载且 8 个 token 总计仅需 2 次块同步。
template <bool kFuseRmsNorm, bool kHasNormWeight, bool kUseV8>
__global__ __launch_bounds__(256)
void ihc_pre_collapse_hc4_tiled_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ post_weights_out,
    int num_tokens,
    float rms_eps,
    float hc_eps,
    float hc_magnitude) {
    constexpr int kTileM = 8;
    constexpr int64_t kD = 12288;
    constexpr int64_t kFnRowF4 = kD >> 2;  // 3072
    constexpr int kNumSteps = 24;          // 12288 / 512

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * kTileM;

    const int64_t t_w = t0 + warp;
    const bool has_w = (t_w < num_tokens);

    __shared__ float4 smem_fn_lo0[2][8][32];
    __shared__ float4 smem_fn_hi0[2][8][32];
    __shared__ float4 smem_fn_lo1[2][8][32];
    __shared__ float4 smem_fn_hi1[2][8][32];
    __shared__ float smem_pre[kTileM][4];
    __shared__ float smem_sq[2][8];

    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_fn);
    const int fn_row = warp;
    const int64_t fn_row_base = static_cast<int64_t>(fn_row) * kFnRowF4;

    // 在等待前序核函数完成前预取第 0 步的全部 512 维 hc_fn 权重与标量参数。
    float4 pref_lo0, pref_hi0, pref_lo1, pref_hi1;
    ld_fn_f4x2<false, kUseV8>(fn_f4 + fn_row_base + (lane << 1), pref_lo0, pref_hi0);
    ld_fn_f4x2<false, kUseV8>(fn_f4 + fn_row_base + 64 + (lane << 1), pref_lo1, pref_hi1);
    float base_pref = 0.0f;
    float scale_pref = 0.0f;
    if (lane < 8) {
        base_pref = __ldg(hc_base + lane);
        scale_pref = __ldg(hc_scale + (lane < 4 ? 0 : 1));
    }
    smem_fn_lo0[0][fn_row][lane] = pref_lo0;
    smem_fn_hi0[0][fn_row][lane] = pref_hi0;
    smem_fn_lo1[0][fn_row][lane] = pref_lo1;
    smem_fn_hi1[0][fn_row][lane] = pref_hi1;

    ::q4::engine::pdl_wait_primary();
    __syncthreads();

    const uint4* hs_u4 = has_w ? reinterpret_cast<const uint4*>(hidden_streams + t_w * kD) : nullptr;

    float sq = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int step = 0; step < kNumSteps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (step + 1 < kNumSteps);
        const int64_t next_f4_base = fn_row_base + static_cast<int64_t>(step + 1) * 128 + (lane << 1);

        // 预取下一步前半段 hc_fn，与当前步前半段点积重叠执行。
        float4 next_lo, next_hi;
        if (has_next) {
            ld_fn_f4x2<false, kUseV8>(fn_f4 + next_f4_base, next_lo, next_hi);
        }

        if (has_w) {
            const uint4 va = ld_global_en_u4(hs_u4 + step * 64 + lane);
            const float x0 = bf16_lo_f32(va.x);
            const float x1 = bf16_hi_f32(va.x);
            const float x2 = bf16_lo_f32(va.y);
            const float x3 = bf16_hi_f32(va.y);
            const float x4 = bf16_lo_f32(va.z);
            const float x5 = bf16_hi_f32(va.z);
            const float x6 = bf16_lo_f32(va.w);
            const float x7 = bf16_hi_f32(va.w);
            sq = fmaf(x0, x0, sq); sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq); sq = fmaf(x3, x3, sq);
            sq = fmaf(x4, x4, sq); sq = fmaf(x5, x5, sq);
            sq = fmaf(x6, x6, sq); sq = fmaf(x7, x7, sq);

            a0 = dot8_from_f4x2(a0, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][0][lane], smem_fn_hi0[cur][0][lane]);
            a1 = dot8_from_f4x2(a1, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][1][lane], smem_fn_hi0[cur][1][lane]);
            a2 = dot8_from_f4x2(a2, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][2][lane], smem_fn_hi0[cur][2][lane]);
            a3 = dot8_from_f4x2(a3, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][3][lane], smem_fn_hi0[cur][3][lane]);
            a4 = dot8_from_f4x2(a4, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][4][lane], smem_fn_hi0[cur][4][lane]);
            a5 = dot8_from_f4x2(a5, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][5][lane], smem_fn_hi0[cur][5][lane]);
            a6 = dot8_from_f4x2(a6, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][6][lane], smem_fn_hi0[cur][6][lane]);
            a7 = dot8_from_f4x2(a7, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][7][lane], smem_fn_hi0[cur][7][lane]);
        }

        if (has_next) {
            smem_fn_lo0[nxt][fn_row][lane] = next_lo;
            smem_fn_hi0[nxt][fn_row][lane] = next_hi;
            // 复用寄存器预取下一步后半段 hc_fn，与当前步后半段点积重叠执行。
            ld_fn_f4x2<false, kUseV8>(fn_f4 + next_f4_base + 64, next_lo, next_hi);
        }

        if (has_w) {
            const uint4 vb = ld_global_en_u4(hs_u4 + step * 64 + 32 + lane);
            const float x0 = bf16_lo_f32(vb.x);
            const float x1 = bf16_hi_f32(vb.x);
            const float x2 = bf16_lo_f32(vb.y);
            const float x3 = bf16_hi_f32(vb.y);
            const float x4 = bf16_lo_f32(vb.z);
            const float x5 = bf16_hi_f32(vb.z);
            const float x6 = bf16_lo_f32(vb.w);
            const float x7 = bf16_hi_f32(vb.w);
            sq = fmaf(x0, x0, sq); sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq); sq = fmaf(x3, x3, sq);
            sq = fmaf(x4, x4, sq); sq = fmaf(x5, x5, sq);
            sq = fmaf(x6, x6, sq); sq = fmaf(x7, x7, sq);

            a0 = dot8_from_f4x2(a0, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo1[cur][0][lane], smem_fn_hi1[cur][0][lane]);
            a1 = dot8_from_f4x2(a1, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo1[cur][1][lane], smem_fn_hi1[cur][1][lane]);
            a2 = dot8_from_f4x2(a2, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo1[cur][2][lane], smem_fn_hi1[cur][2][lane]);
            a3 = dot8_from_f4x2(a3, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo1[cur][3][lane], smem_fn_hi1[cur][3][lane]);
            a4 = dot8_from_f4x2(a4, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo1[cur][4][lane], smem_fn_hi1[cur][4][lane]);
            a5 = dot8_from_f4x2(a5, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo1[cur][5][lane], smem_fn_hi1[cur][5][lane]);
            a6 = dot8_from_f4x2(a6, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo1[cur][6][lane], smem_fn_hi1[cur][6][lane]);
            a7 = dot8_from_f4x2(a7, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo1[cur][7][lane], smem_fn_hi1[cur][7][lane]);
        }

        if (has_next) {
            smem_fn_lo1[nxt][fn_row][lane] = next_lo;
            smem_fn_hi1[nxt][fn_row][lane] = next_hi;
            __syncthreads();
        }
    }

    // 每个 warp 独立完成本 token 的归约与权重激活。
    sq = ::q4::engine::warp_reduce_sum_f32(sq);
    a0 = ::q4::engine::warp_reduce_sum_f32(a0);
    a1 = ::q4::engine::warp_reduce_sum_f32(a1);
    a2 = ::q4::engine::warp_reduce_sum_f32(a2);
    a3 = ::q4::engine::warp_reduce_sum_f32(a3);
    a4 = ::q4::engine::warp_reduce_sum_f32(a4);
    a5 = ::q4::engine::warp_reduce_sum_f32(a5);
    a6 = ::q4::engine::warp_reduce_sum_f32(a6);
    a7 = ::q4::engine::warp_reduce_sum_f32(a7);
    if (has_w && lane < 8) {
        const float inv_rms = rsqrtf(fmaf(sq, 1.0f / 12288.0f, rms_eps));
        const float dot_r =
            (lane == 0) ? a0 : (lane == 1) ? a1 : (lane == 2) ? a2 : (lane == 3) ? a3 :
            (lane == 4) ? a4 : (lane == 5) ? a5 : (lane == 6) ? a6 : a7;
        const float sig = dev_sigmoid_f32(fmaf(dot_r * inv_rms, scale_pref, base_pref));
        if (lane < 4) {
            smem_pre[warp][lane] = sig + hc_eps;
        } else {
            post_weights_out[t_w * 4 + (lane - 4)] = fmaf(hc_magnitude, sig, hc_eps);
        }
    }
    __syncthreads();

    // 第二阶段：4 组 × 64 线程（每组 2 个 warp 协同处理 1 个 token，每人 3 段 × 16 个 BF16 = 48 元素），
    // 分 2 轮并行覆盖本块全部 8 个 token，全部 256 线程 100% 满载。
    const int group = tid >> 6;   // 0..3
    const int gid = tid & 63;     // 0..63
    const int off0 = gid * 16;
    const int off1 = (64 + gid) * 16;
    const int off2 = (128 + gid) * 16;

    auto load_collapse_16 = [&](const __nv_bfloat16* hs_row, int off,
                                float p0, float p1, float p2, float p3,
                                uint4& c_lo, uint4& c_hi) {
        uint4 s0_lo, s0_hi, s1_lo, s1_hi, s2_lo, s2_hi, s3_lo, s3_hi;
        if constexpr (kUseV8) {
            ld_global_en_u4x2(hs_row + 0 * 3072 + off, s0_lo, s0_hi);
            ld_global_en_u4x2(hs_row + 1 * 3072 + off, s1_lo, s1_hi);
            ld_global_en_u4x2(hs_row + 2 * 3072 + off, s2_lo, s2_hi);
            ld_global_en_u4x2(hs_row + 3 * 3072 + off, s3_lo, s3_hi);
        } else {
            const uint4* r0 = reinterpret_cast<const uint4*>(hs_row + 0 * 3072 + off);
            const uint4* r1 = reinterpret_cast<const uint4*>(hs_row + 1 * 3072 + off);
            const uint4* r2 = reinterpret_cast<const uint4*>(hs_row + 2 * 3072 + off);
            const uint4* r3 = reinterpret_cast<const uint4*>(hs_row + 3 * 3072 + off);
            s0_lo = ld_global_en_u4(r0); s0_hi = ld_global_en_u4(r0 + 1);
            s1_lo = ld_global_en_u4(r1); s1_hi = ld_global_en_u4(r1 + 1);
            s2_lo = ld_global_en_u4(r2); s2_hi = ld_global_en_u4(r2 + 1);
            s3_lo = ld_global_en_u4(r3); s3_hi = ld_global_en_u4(r3 + 1);
        }
        c_lo = collapse4_u4_bf16(s0_lo, s1_lo, s2_lo, s3_lo, p0, p1, p2, p3);
        c_hi = collapse4_u4_bf16(s0_hi, s1_hi, s2_hi, s3_hi, p0, p1, p2, p3);
    };

    auto store_16 = [&](__nv_bfloat16* out_row, int off, uint4 c_lo, uint4 c_hi) {
        if constexpr (kUseV8) {
            st_global_wb_u4x2(out_row + off, c_lo, c_hi);
        } else {
            uint4* dst = reinterpret_cast<uint4*>(out_row + off);
            dst[0] = c_lo;
            dst[1] = c_hi;
        }
    };

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int m = pass * 4 + group;
        const int64_t t = t0 + m;
        const bool has_t = (t < num_tokens);

        if constexpr (!kFuseRmsNorm) {
            if (has_t) {
                const float p0 = smem_pre[m][0];
                const float p1 = smem_pre[m][1];
                const float p2 = smem_pre[m][2];
                const float p3 = smem_pre[m][3];
                const __nv_bfloat16* hs_row = hidden_streams + t * kD;
                __nv_bfloat16* out_row = out + t * 3072;
                uint4 c_lo, c_hi;
                load_collapse_16(hs_row, off0, p0, p1, p2, p3, c_lo, c_hi);
                store_16(out_row, off0, c_lo, c_hi);
                load_collapse_16(hs_row, off1, p0, p1, p2, p3, c_lo, c_hi);
                store_16(out_row, off1, c_lo, c_hi);
                load_collapse_16(hs_row, off2, p0, p1, p2, p3, c_lo, c_hi);
                store_16(out_row, off2, c_lo, c_hi);
            }
        } else {
            uint4 c0_lo = make_uint4(0u, 0u, 0u, 0u), c0_hi = make_uint4(0u, 0u, 0u, 0u);
            uint4 c1_lo = make_uint4(0u, 0u, 0u, 0u), c1_hi = make_uint4(0u, 0u, 0u, 0u);
            uint4 c2_lo = make_uint4(0u, 0u, 0u, 0u), c2_hi = make_uint4(0u, 0u, 0u, 0u);
            float sq_h = 0.0f;

            if (has_t) {
                const float p0 = smem_pre[m][0];
                const float p1 = smem_pre[m][1];
                const float p2 = smem_pre[m][2];
                const float p3 = smem_pre[m][3];
                const __nv_bfloat16* hs_row = hidden_streams + t * kD;
                load_collapse_16(hs_row, off0, p0, p1, p2, p3, c0_lo, c0_hi);
                sq_h += sum_sq_u4_bf16(c0_lo) + sum_sq_u4_bf16(c0_hi);
                load_collapse_16(hs_row, off1, p0, p1, p2, p3, c1_lo, c1_hi);
                sq_h += sum_sq_u4_bf16(c1_lo) + sum_sq_u4_bf16(c1_hi);
                load_collapse_16(hs_row, off2, p0, p1, p2, p3, c2_lo, c2_hi);
                sq_h += sum_sq_u4_bf16(c2_lo) + sum_sq_u4_bf16(c2_hi);
            }

            const float wsum = ::q4::engine::warp_reduce_sum_f32(sq_h);
            if (lane == 0) {
                smem_sq[pass][warp] = wsum;
            }
            __syncthreads();

            if (has_t) {
                const float total_sq = smem_sq[pass][group * 2] + smem_sq[pass][group * 2 + 1];
                const float inv_rms_h = rsqrtf(fmaf(total_sq, 1.0f / 3072.0f, rms_eps));
                __nv_bfloat16* out_row = out + t * 3072;

                auto norm_store_16 = [&](int off, uint4 c_lo, uint4 c_hi) {
                    uint4 w_lo = make_uint4(0u, 0u, 0u, 0u);
                    uint4 w_hi = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (kHasNormWeight) {
                        if constexpr (kUseV8) {
                            ld_global_nc_u4x2(norm_weight + off, w_lo, w_hi);
                        } else {
                            const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_weight + off);
                            w_lo = ld_global_nc_u4(w_u4);
                            w_hi = ld_global_nc_u4(w_u4 + 1);
                        }
                    }
                    c_lo = rmsnorm_u4_bf16<kHasNormWeight>(c_lo, w_lo, inv_rms_h);
                    c_hi = rmsnorm_u4_bf16<kHasNormWeight>(c_hi, w_hi, inv_rms_h);
                    store_16(out_row, off, c_lo, c_hi);
                };
                norm_store_16(off0, c0_lo, c0_hi);
                norm_store_16(off1, c1_lo, c1_hi);
                norm_store_16(off2, c2_lo, c2_hi);
            }
        }
    }

    ::q4::engine::pdl_trigger_launch();
}

// 1d. 任意维度（H != 3072 或非对齐）4 路前置合流回退核函数（支持可选融合 T5 RMSNorm）
template <bool kVec8, bool kFuseRmsNorm, bool kHasNormWeight>
__global__ __launch_bounds__(256)
void ihc_pre_collapse_hc4_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ post_weights_out,
    int hidden_size,
    float inv_d,
    float inv_h,
    float rms_eps,
    float hc_eps,
    float hc_magnitude) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t H = static_cast<int64_t>(hidden_size);
    const int64_t D = H * 4;
    const __nv_bfloat16* hs_row = hidden_streams + t * D;

    float sum_sq = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    if constexpr (kVec8) {
        const int64_t D_vec8 = D >> 3;
        const int64_t fn_row_f4 = D >> 2;
        const uint4* hs_u4 = reinterpret_cast<const uint4*>(hs_row);
        const float4* fn_f4 = reinterpret_cast<const float4*>(hc_fn);

        #pragma unroll 1
        for (int64_t v = tid; v < D_vec8; v += 256) {
            const uint4 hv = hs_u4[v];
            const float x0 = bf16_lo_f32(hv.x);
            const float x1 = bf16_hi_f32(hv.x);
            const float x2 = bf16_lo_f32(hv.y);
            const float x3 = bf16_hi_f32(hv.y);
            const float x4 = bf16_lo_f32(hv.z);
            const float x5 = bf16_hi_f32(hv.z);
            const float x6 = bf16_lo_f32(hv.w);
            const float x7 = bf16_hi_f32(hv.w);

            sum_sq = fmaf(x0, x0, sum_sq);
            sum_sq = fmaf(x1, x1, sum_sq);
            sum_sq = fmaf(x2, x2, sum_sq);
            sum_sq = fmaf(x3, x3, sum_sq);
            sum_sq = fmaf(x4, x4, sum_sq);
            sum_sq = fmaf(x5, x5, sum_sq);
            sum_sq = fmaf(x6, x6, sum_sq);
            sum_sq = fmaf(x7, x7, sum_sq);

            const int64_t f4_idx = v << 1;
            acc0 = dot8_f32(acc0, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 0 * fn_row_f4, f4_idx);
            acc1 = dot8_f32(acc1, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 1 * fn_row_f4, f4_idx);
            acc2 = dot8_f32(acc2, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 2 * fn_row_f4, f4_idx);
            acc3 = dot8_f32(acc3, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 3 * fn_row_f4, f4_idx);
            acc4 = dot8_f32(acc4, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 4 * fn_row_f4, f4_idx);
            acc5 = dot8_f32(acc5, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 5 * fn_row_f4, f4_idx);
            acc6 = dot8_f32(acc6, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 6 * fn_row_f4, f4_idx);
            acc7 = dot8_f32(acc7, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 7 * fn_row_f4, f4_idx);
        }
    } else {
        for (int64_t k = tid; k < D; k += 256) {
            const float x = __bfloat162float(hs_row[k]);
            sum_sq = fmaf(x, x, sum_sq);
            acc0 = fmaf(x, hc_fn[0 * D + k], acc0);
            acc1 = fmaf(x, hc_fn[1 * D + k], acc1);
            acc2 = fmaf(x, hc_fn[2 * D + k], acc2);
            acc3 = fmaf(x, hc_fn[3 * D + k], acc3);
            acc4 = fmaf(x, hc_fn[4 * D + k], acc4);
            acc5 = fmaf(x, hc_fn[5 * D + k], acc5);
            acc6 = fmaf(x, hc_fn[6 * D + k], acc6);
            acc7 = fmaf(x, hc_fn[7 * D + k], acc7);
        }
    }

    acc0 = ::q4::engine::warp_reduce_sum_f32(acc0);
    acc1 = ::q4::engine::warp_reduce_sum_f32(acc1);
    acc2 = ::q4::engine::warp_reduce_sum_f32(acc2);
    acc3 = ::q4::engine::warp_reduce_sum_f32(acc3);
    acc4 = ::q4::engine::warp_reduce_sum_f32(acc4);
    acc5 = ::q4::engine::warp_reduce_sum_f32(acc5);
    acc6 = ::q4::engine::warp_reduce_sum_f32(acc6);
    acc7 = ::q4::engine::warp_reduce_sum_f32(acc7);
    sum_sq = ::q4::engine::warp_reduce_sum_f32(sum_sq);

    __shared__ float smem_warp[9][9];
    __shared__ float smem_pre[4];

    if (lane == 0) {
        smem_warp[0][warp] = acc0;
        smem_warp[1][warp] = acc1;
        smem_warp[2][warp] = acc2;
        smem_warp[3][warp] = acc3;
        smem_warp[4][warp] = acc4;
        smem_warp[5][warp] = acc5;
        smem_warp[6][warp] = acc6;
        smem_warp[7][warp] = acc7;
        smem_warp[8][warp] = sum_sq;
    }
    __syncthreads();

    if (warp == 0 && lane < 8) {
        float dot_r = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            dot_r += smem_warp[lane][w];
        }
        float inv_rms = 0.0f;
        if (lane == 0) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                total_sq += smem_warp[8][w];
            }
            inv_rms = rsqrtf(fmaf(total_sq, inv_d, rms_eps));
        }
        inv_rms = __shfl_sync(0x000000FFu, inv_rms, 0);

        const float m = dot_r * inv_rms;
        const float scale = (lane < 4) ? hc_scale[0] : hc_scale[1];
        const float sig = dev_sigmoid_f32(fmaf(m, scale, hc_base[lane]));
        if (lane < 4) {
            smem_pre[lane] = sig + hc_eps;
        } else {
            post_weights_out[t * 4 + (lane - 4)] = fmaf(hc_magnitude, sig, hc_eps);
        }
    }
    __syncthreads();

    const float p0 = smem_pre[0];
    const float p1 = smem_pre[1];
    const float p2 = smem_pre[2];
    const float p3 = smem_pre[3];

    __nv_bfloat16* out_row = out + t * H;
    if constexpr (kVec8) {
        const int64_t H_vec8 = H >> 3;
        const uint4* s0 = reinterpret_cast<const uint4*>(hs_row);
        const uint4* s1 = s0 + H_vec8;
        const uint4* s2 = s1 + H_vec8;
        const uint4* s3 = s2 + H_vec8;
        uint4* dst = reinterpret_cast<uint4*>(out_row);

        if constexpr (!kFuseRmsNorm) {
            for (int64_t v = tid; v < H_vec8; v += 256) {
                dst[v] = collapse4_u4_bf16(s0[v], s1[v], s2[v], s3[v], p0, p1, p2, p3);
            }
        } else {
            float sq_h = 0.0f;
            for (int64_t v = tid; v < H_vec8; v += 256) {
                const uint4 cv = collapse4_u4_bf16(s0[v], s1[v], s2[v], s3[v], p0, p1, p2, p3);
                dst[v] = cv;
                sq_h += sum_sq_u4_bf16(cv);
            }
            const float total_sq_h = block_reduce_sum_256(sq_h, smem_warp[0]);
            const float inv_rms_h = rsqrtf(fmaf(total_sq_h, inv_h, rms_eps));
            const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_weight);
            for (int64_t v = tid; v < H_vec8; v += 256) {
                const uint4 wv = kHasNormWeight ? ld_global_nc_u4(w_u4 + v) : make_uint4(0u, 0u, 0u, 0u);
                dst[v] = rmsnorm_u4_bf16<kHasNormWeight>(dst[v], wv, inv_rms_h);
            }
        }
    } else {
        const __nv_bfloat16* s0 = hs_row;
        const __nv_bfloat16* s1 = s0 + H;
        const __nv_bfloat16* s2 = s1 + H;
        const __nv_bfloat16* s3 = s2 + H;
        if constexpr (!kFuseRmsNorm) {
            for (int64_t d = tid; d < H; d += 256) {
                float acc = p0 * __bfloat162float(s0[d]);
                acc = fmaf(p1, __bfloat162float(s1[d]), acc);
                acc = fmaf(p2, __bfloat162float(s2[d]), acc);
                acc = fmaf(p3, __bfloat162float(s3[d]), acc);
                out_row[d] = __float2bfloat16_rn(acc);
            }
        } else {
            float sq_h = 0.0f;
            for (int64_t d = tid; d < H; d += 256) {
                float acc = p0 * __bfloat162float(s0[d]);
                acc = fmaf(p1, __bfloat162float(s1[d]), acc);
                acc = fmaf(p2, __bfloat162float(s2[d]), acc);
                acc = fmaf(p3, __bfloat162float(s3[d]), acc);
                const __nv_bfloat16 c = __float2bfloat16_rn(acc);
                out_row[d] = c;
                const float cf = __bfloat162float(c);
                sq_h = fmaf(cf, cf, sq_h);
            }
            const float total_sq_h = block_reduce_sum_256(sq_h, smem_warp[0]);
            const float inv_rms_h = rsqrtf(fmaf(total_sq_h, inv_h, rms_eps));
            for (int64_t d = tid; d < H; d += 256) {
                const __nv_bfloat16 n = __float2bfloat16_rn(__bfloat162float(out_row[d]) * inv_rms_h);
                if constexpr (kHasNormWeight) {
                    out_row[d] = __float2bfloat16_rn(__bfloat162float(norm_weight[d]) * __bfloat162float(n));
                } else {
                    out_row[d] = n;
                }
            }
        }
    }
}

// 通用 hc_mult（1..32）前置合流回退核函数（不使用局部数组，参数存共享内存）
template <bool kFuseRmsNorm, bool kHasNormWeight>
__global__ __launch_bounds__(256)
void ihc_pre_collapse_generic_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ post_weights_out,
    int hidden_size,
    int hc_mult,
    float inv_d,
    float inv_h,
    float rms_eps,
    float hc_eps,
    float hc_magnitude) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t H = static_cast<int64_t>(hidden_size);
    const int64_t C = static_cast<int64_t>(hc_mult);
    const int64_t D = C * H;
    const __nv_bfloat16* hs_row = hidden_streams + t * D;

    __shared__ float smem8[8];
    __shared__ float smem_pre[kMaxGenericHcMult];

    float sum_sq = 0.0f;
    for (int64_t k = tid; k < D; k += 256) {
        const float x = __bfloat162float(hs_row[k]);
        sum_sq = fmaf(x, x, sum_sq);
    }
    const float total_sq = block_reduce_sum_256(sum_sq, smem8);
    const float inv_rms = rsqrtf(fmaf(total_sq, inv_d, rms_eps));
    __syncthreads();

    const int two_c = hc_mult * 2;
    for (int r = 0; r < two_c; ++r) {
        const float* fn_row = hc_fn + static_cast<int64_t>(r) * D;
        float dot = 0.0f;
        for (int64_t k = tid; k < D; k += 256) {
            dot = fmaf(__bfloat162float(hs_row[k]), fn_row[k], dot);
        }
        const float total_dot = block_reduce_sum_256(dot, smem8);
        if (tid == 0) {
            const float m = total_dot * inv_rms;
            const float scale = (r < hc_mult) ? hc_scale[0] : hc_scale[1];
            const float sig = dev_sigmoid_f32(fmaf(m, scale, hc_base[r]));
            if (r < hc_mult) {
                smem_pre[r] = sig + hc_eps;
            } else {
                post_weights_out[t * C + (r - hc_mult)] = fmaf(hc_magnitude, sig, hc_eps);
            }
        }
        __syncthreads();
    }

    __nv_bfloat16* out_row = out + t * H;
    if constexpr (!kFuseRmsNorm) {
        for (int64_t d = tid; d < H; d += 256) {
            float acc = 0.0f;
            for (int c = 0; c < hc_mult; ++c) {
                acc = fmaf(smem_pre[c], __bfloat162float(hs_row[static_cast<int64_t>(c) * H + d]), acc);
            }
            out_row[d] = __float2bfloat16_rn(acc);
        }
    } else {
        float sq_h = 0.0f;
        for (int64_t d = tid; d < H; d += 256) {
            float acc = 0.0f;
            for (int c = 0; c < hc_mult; ++c) {
                acc = fmaf(smem_pre[c], __bfloat162float(hs_row[static_cast<int64_t>(c) * H + d]), acc);
            }
            const __nv_bfloat16 c = __float2bfloat16_rn(acc);
            out_row[d] = c;
            const float cf = __bfloat162float(c);
            sq_h = fmaf(cf, cf, sq_h);
        }
        const float total_sq_h = block_reduce_sum_256(sq_h, smem8);
        const float inv_rms_h = rsqrtf(fmaf(total_sq_h, inv_h, rms_eps));
        for (int64_t d = tid; d < H; d += 256) {
            const __nv_bfloat16 n = __float2bfloat16_rn(__bfloat162float(out_row[d]) * inv_rms_h);
            if constexpr (kHasNormWeight) {
                out_row[d] = __float2bfloat16_rn(__bfloat162float(norm_weight[d]) * __bfloat162float(n));
            } else {
                out_row[d] = n;
            }
        }
    }
}

// ============================================================================
// 2. iHC 后置残差写回与融合 [可选相加 + T5 RMSNorm + 4 路残差写回] 核函数
// ============================================================================

// 2a. 融合 [可选 add_in 相加] + T5 RMSNorm + 4 路 iHC 残差写回（H = 3072, C = 4 专用快路径）：
// 192 线程（6 个 warp）每人将 16 个 BF16 分支输出常驻寄存器，单趟完成相加、归一化与
// 4 路原地残差写回，完全省去 h_out 中间写回与 2 次额外核函数发射。
template <bool kHasAdd, bool kHasWeight, bool kUseV8, bool kAlignedPw>
__global__ __launch_bounds__(192)
void ihc_post_norm_add_hc4_3072_kernel(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* __restrict__ branch_out,
    const __nv_bfloat16* __restrict__ add_in,
    const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ post_weights,
    __nv_bfloat16* out_streams,
    float rms_eps) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    // 等待前序核函数完成前，先预取不可变的归一化权重。
    uint4 w_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 w_hi = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kHasWeight) {
        if constexpr (kUseV8) {
            ld_global_nc_u4x2(norm_weight + tid * 16, w_lo, w_hi);
        } else {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_weight);
            w_lo = ld_global_nc_u4(w_u4 + tid);
            w_hi = ld_global_nc_u4(w_u4 + tid + 192);
        }
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    // 在前序同步完成后立刻发出 post_weights 读取，将其延迟隐藏在分支归约期间。
    float4 pw;
    if constexpr (kAlignedPw) {
        pw = ld_global_en_f4(post_weights + t * 4);
    } else {
        const float* pwp = post_weights + t * 4;
        pw.x = ld_global_en_f32(pwp + 0);
        pw.y = ld_global_en_f32(pwp + 1);
        pw.z = ld_global_en_f32(pwp + 2);
        pw.w = ld_global_en_f32(pwp + 3);
    }

    uint4 b_lo, b_hi;
    if constexpr (kUseV8) {
        ld_global_en_u4x2(branch_out + t * 3072 + tid * 16, b_lo, b_hi);
        if constexpr (kHasAdd) {
            uint4 a_lo, a_hi;
            ld_global_en_u4x2(add_in + t * 3072 + tid * 16, a_lo, a_hi);
            b_lo = add_u4_bf16(b_lo, a_lo);
            b_hi = add_u4_bf16(b_hi, a_hi);
        }
    } else {
        const uint4* b_u4 = reinterpret_cast<const uint4*>(branch_out + t * 3072);
        b_lo = ld_global_en_u4(b_u4 + tid);
        b_hi = ld_global_en_u4(b_u4 + tid + 192);
        if constexpr (kHasAdd) {
            const uint4* a_u4 = reinterpret_cast<const uint4*>(add_in + t * 3072);
            b_lo = add_u4_bf16(b_lo, ld_global_en_u4(a_u4 + tid));
            b_hi = add_u4_bf16(b_hi, ld_global_en_u4(a_u4 + tid + 192));
        }
    }

    const float sq = sum_sq_u4_bf16(b_lo) + sum_sq_u4_bf16(b_hi);
    __shared__ float smem6[6];
    const float total_sq = block_reduce_sum_192(sq, smem6);
    const float inv_rms = rsqrtf(fmaf(total_sq, 1.0f / 3072.0f, rms_eps));

    const uint4 n_lo = rmsnorm_u4_bf16<kHasWeight>(b_lo, w_lo, inv_rms);
    const uint4 n_hi = rmsnorm_u4_bf16<kHasWeight>(b_hi, w_hi, inv_rms);

    const float nl0 = bf16_lo_f32(n_lo.x), nl1 = bf16_hi_f32(n_lo.x);
    const float nl2 = bf16_lo_f32(n_lo.y), nl3 = bf16_hi_f32(n_lo.y);
    const float nl4 = bf16_lo_f32(n_lo.z), nl5 = bf16_hi_f32(n_lo.z);
    const float nl6 = bf16_lo_f32(n_lo.w), nl7 = bf16_hi_f32(n_lo.w);
    const float nh0 = bf16_lo_f32(n_hi.x), nh1 = bf16_hi_f32(n_hi.x);
    const float nh2 = bf16_lo_f32(n_hi.y), nh3 = bf16_hi_f32(n_hi.y);
    const float nh4 = bf16_lo_f32(n_hi.z), nh5 = bf16_hi_f32(n_hi.z);
    const float nh6 = bf16_lo_f32(n_hi.w), nh7 = bf16_hi_f32(n_hi.w);

    const __nv_bfloat16* res_tok = residual_streams + t * 12288;
    __nv_bfloat16* out_tok = out_streams + t * 12288;

    // 连续发出全部 4 路残差流读取，再复用已解包的归一化值统一写回，保持 REG <= 64 且无重复解包。
    if constexpr (kUseV8) {
        const int64_t col = static_cast<int64_t>(tid) * 16;
        uint4 r0_lo, r0_hi, r1_lo, r1_hi, r2_lo, r2_hi, r3_lo, r3_hi;
        ld_global_en_u4x2(res_tok + 0 * 3072 + col, r0_lo, r0_hi);
        ld_global_en_u4x2(res_tok + 1 * 3072 + col, r1_lo, r1_hi);
        ld_global_en_u4x2(res_tok + 2 * 3072 + col, r2_lo, r2_hi);
        ld_global_en_u4x2(res_tok + 3 * 3072 + col, r3_lo, r3_hi);

        st_global_wb_u4x2(
            out_tok + 0 * 3072 + col,
            fma_u4_bf16_from_f32(pw.x, nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7, r0_lo),
            fma_u4_bf16_from_f32(pw.x, nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7, r0_hi));
        st_global_wb_u4x2(
            out_tok + 1 * 3072 + col,
            fma_u4_bf16_from_f32(pw.y, nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7, r1_lo),
            fma_u4_bf16_from_f32(pw.y, nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7, r1_hi));
        st_global_wb_u4x2(
            out_tok + 2 * 3072 + col,
            fma_u4_bf16_from_f32(pw.z, nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7, r2_lo),
            fma_u4_bf16_from_f32(pw.z, nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7, r2_hi));
        st_global_wb_u4x2(
            out_tok + 3 * 3072 + col,
            fma_u4_bf16_from_f32(pw.w, nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7, r3_lo),
            fma_u4_bf16_from_f32(pw.w, nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7, r3_hi));
    } else {
        const uint4* r0 = reinterpret_cast<const uint4*>(res_tok);
        const uint4* r1 = r0 + 384;
        const uint4* r2 = r1 + 384;
        const uint4* r3 = r2 + 384;
        const uint4 r0_lo = ld_global_en_u4(r0 + tid);
        const uint4 r0_hi = ld_global_en_u4(r0 + tid + 192);
        const uint4 r1_lo = ld_global_en_u4(r1 + tid);
        const uint4 r1_hi = ld_global_en_u4(r1 + tid + 192);
        const uint4 r2_lo = ld_global_en_u4(r2 + tid);
        const uint4 r2_hi = ld_global_en_u4(r2 + tid + 192);
        const uint4 r3_lo = ld_global_en_u4(r3 + tid);
        const uint4 r3_hi = ld_global_en_u4(r3 + tid + 192);

        uint4* o0 = reinterpret_cast<uint4*>(out_tok);
        uint4* o1 = o0 + 384;
        uint4* o2 = o1 + 384;
        uint4* o3 = o2 + 384;
        o0[tid] = fma_u4_bf16_from_f32(pw.x, nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7, r0_lo);
        o0[tid + 192] = fma_u4_bf16_from_f32(pw.x, nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7, r0_hi);
        o1[tid] = fma_u4_bf16_from_f32(pw.y, nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7, r1_lo);
        o1[tid + 192] = fma_u4_bf16_from_f32(pw.y, nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7, r1_hi);
        o2[tid] = fma_u4_bf16_from_f32(pw.z, nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7, r2_lo);
        o2[tid + 192] = fma_u4_bf16_from_f32(pw.z, nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7, r2_hi);
        o3[tid] = fma_u4_bf16_from_f32(pw.w, nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7, r3_lo);
        o3[tid + 192] = fma_u4_bf16_from_f32(pw.w, nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7, r3_hi);
    }
}

// 2b. 融合 [可选 add_in] + T5 RMSNorm + iHC 后置写回通用回退核函数（任意 H 与 hc_mult）
template <bool kHasAdd, bool kHasWeight>
__global__ __launch_bounds__(256)
void ihc_post_norm_add_generic_kernel(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* __restrict__ branch_out,
    const __nv_bfloat16* __restrict__ add_in,
    const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ post_weights,
    __nv_bfloat16* out_streams,
    int hidden_size,
    int hc_mult,
    float inv_h,
    float rms_eps) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t H = static_cast<int64_t>(hidden_size);
    const int64_t C = static_cast<int64_t>(hc_mult);

    const __nv_bfloat16* b_row = branch_out + t * H;
    const __nv_bfloat16* a_row = kHasAdd ? (add_in + t * H) : nullptr;

    float sq = 0.0f;
    for (int64_t d = tid; d < H; d += 256) {
        float v = __bfloat162float(b_row[d]);
        if constexpr (kHasAdd) {
            v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(a_row[d])));
        }
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem8[8];
    const float total_sq = block_reduce_sum_256(sq, smem8);
    const float inv_rms = rsqrtf(fmaf(total_sq, inv_h, rms_eps));

    const float* pw = post_weights + t * C;
    const __nv_bfloat16* res_tok = residual_streams + t * (C * H);
    __nv_bfloat16* out_tok = out_streams + t * (C * H);

    for (int64_t d = tid; d < H; d += 256) {
        float v = __bfloat162float(b_row[d]);
        if constexpr (kHasAdd) {
            v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(a_row[d])));
        }
        float normed = __bfloat162float(__float2bfloat16_rn(v * inv_rms));
        if constexpr (kHasWeight) {
            normed = __bfloat162float(__float2bfloat16_rn(__bfloat162float(norm_weight[d]) * normed));
        }
        for (int c = 0; c < hc_mult; ++c) {
            const int64_t idx = static_cast<int64_t>(c) * H + d;
            const float r = __bfloat162float(res_tok[idx]);
            out_tok[idx] = __float2bfloat16_rn(fmaf(pw[c], normed, r));
        }
    }
}

// 2c. 独立 4 路 iHC 后置写回：256 位宽快路径（32 字节对齐，单次 float4 读取 4 路权重 + PDL）
template <bool kAlignedPw>
__global__ __launch_bounds__(32)
void ihc_post_add_hc4_v8_kernel(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* __restrict__ branch_out,
    const float* __restrict__ post_weights,
    __nv_bfloat16* out_streams,
    int hidden_size) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int64_t H = static_cast<int64_t>(hidden_size);
    const int64_t H_v16 = H >> 4;
    const int64_t v = static_cast<int64_t>(blockIdx.y) * 32 + static_cast<int64_t>(threadIdx.x);
    if (v >= H_v16) {
        return;
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    uint4 b_lo, b_hi;
    ld_global_en_u4x2(branch_out + t * H + (v << 4), b_lo, b_hi);

    float4 pw;
    if constexpr (kAlignedPw) {
        pw = ld_global_en_f4(post_weights + t * 4);
    } else {
        const float* pwp = post_weights + t * 4;
        pw.x = ld_global_en_f32(pwp + 0);
        pw.y = ld_global_en_f32(pwp + 1);
        pw.z = ld_global_en_f32(pwp + 2);
        pw.w = ld_global_en_f32(pwp + 3);
    }

    const __nv_bfloat16* res_tok = residual_streams + t * (H * 4);
    __nv_bfloat16* out_tok = out_streams + t * (H * 4);
    const int64_t col = v << 4;

    uint4 r0_lo, r0_hi, r1_lo, r1_hi, r2_lo, r2_hi, r3_lo, r3_hi;
    ld_global_en_u4x2(res_tok + 0 * H + col, r0_lo, r0_hi);
    ld_global_en_u4x2(res_tok + 1 * H + col, r1_lo, r1_hi);
    ld_global_en_u4x2(res_tok + 2 * H + col, r2_lo, r2_hi);
    ld_global_en_u4x2(res_tok + 3 * H + col, r3_lo, r3_hi);

    st_global_wb_u4x2(out_tok + 0 * H + col, fma_u4_bf16(pw.x, b_lo, r0_lo), fma_u4_bf16(pw.x, b_hi, r0_hi));
    st_global_wb_u4x2(out_tok + 1 * H + col, fma_u4_bf16(pw.y, b_lo, r1_lo), fma_u4_bf16(pw.y, b_hi, r1_hi));
    st_global_wb_u4x2(out_tok + 2 * H + col, fma_u4_bf16(pw.z, b_lo, r2_lo), fma_u4_bf16(pw.z, b_hi, r2_hi));
    st_global_wb_u4x2(out_tok + 3 * H + col, fma_u4_bf16(pw.w, b_lo, r3_lo), fma_u4_bf16(pw.w, b_hi, r3_hi));
}

// 2d. 独立 4 路 iHC 后置写回：128 位宽路径（16 字节对齐，单次 float4 读取权重 + PDL）
template <bool kAlignedPw>
__global__ __launch_bounds__(64)
void ihc_post_add_hc4_vec8_kernel(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* __restrict__ branch_out,
    const float* __restrict__ post_weights,
    __nv_bfloat16* out_streams,
    int hidden_size) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int64_t H_vec8 = static_cast<int64_t>(hidden_size) >> 3;
    const int64_t v = static_cast<int64_t>(blockIdx.y) * 64 + static_cast<int64_t>(threadIdx.x);
    if (v >= H_vec8) {
        return;
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    const uint4 bv = ld_global_en_u4(
        reinterpret_cast<const uint4*>(branch_out + t * static_cast<int64_t>(hidden_size)) + v);

    float4 pw;
    if constexpr (kAlignedPw) {
        pw = ld_global_en_f4(post_weights + t * 4);
    } else {
        const float* pwp = post_weights + t * 4;
        pw.x = ld_global_en_f32(pwp + 0);
        pw.y = ld_global_en_f32(pwp + 1);
        pw.z = ld_global_en_f32(pwp + 2);
        pw.w = ld_global_en_f32(pwp + 3);
    }

    const uint4* res_base = reinterpret_cast<const uint4*>(
        residual_streams + t * (static_cast<int64_t>(hidden_size) * 4));
    uint4* out_base = reinterpret_cast<uint4*>(
        out_streams + t * (static_cast<int64_t>(hidden_size) * 4));

    out_base[0 * H_vec8 + v] = fma_u4_bf16(pw.x, bv, ld_global_en_u4(res_base + 0 * H_vec8 + v));
    out_base[1 * H_vec8 + v] = fma_u4_bf16(pw.y, bv, ld_global_en_u4(res_base + 1 * H_vec8 + v));
    out_base[2 * H_vec8 + v] = fma_u4_bf16(pw.z, bv, ld_global_en_u4(res_base + 2 * H_vec8 + v));
    out_base[3 * H_vec8 + v] = fma_u4_bf16(pw.w, bv, ld_global_en_u4(res_base + 3 * H_vec8 + v));
}

__global__ __launch_bounds__(256)
void ihc_post_add_generic_kernel(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* __restrict__ branch_out,
    const float* __restrict__ post_weights,
    __nv_bfloat16* out_streams,
    int hidden_size,
    int hc_mult) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int64_t H = static_cast<int64_t>(hidden_size);
    const int64_t C = static_cast<int64_t>(hc_mult);
    const int64_t d = static_cast<int64_t>(blockIdx.y) * 256 + static_cast<int64_t>(threadIdx.x);
    if (d >= H) {
        return;
    }

    const float b = __bfloat162float(branch_out[t * H + d]);
    const float* pw = post_weights + t * C;
    const __nv_bfloat16* res_tok = residual_streams + t * (C * H);
    __nv_bfloat16* out_tok = out_streams + t * (C * H);

    for (int c = 0; c < hc_mult; ++c) {
        const int64_t idx = static_cast<int64_t>(c) * H + d;
        const float r = __bfloat162float(res_tok[idx]);
        out_tok[idx] = __float2bfloat16_rn(fmaf(pw[c], b, r));
    }
}

// ============================================================================
// 2e. 融合 [当前分支 post_norm_add] + [下一分支 pre_collapse_rmsnorm] 核函数
//
// 针对 H = 3072, C = 4 且 32 字节对齐的 Hy4.1 热路径，按批量大小分为三档：
//   - T = 1        : 192 块 Split-K 第一阶段 + 第二阶段（铺满 188 SM，无原地写回竞争）
//   - T = 2..15    : (sk, T) Split-K 第一阶段 + 第二阶段（省去后置核函数发射与重读）
//   - T = 16..128  : 单核单 token 192 线程全寄存器驻留（单次发射，4 路新流零重读）
//   - T >= 129     : 单核 4-token 分块（40 KiB 静态共享内存，4 倍权重复用，零溢出）
// 所有路径均保持严格 FP32 中间计算与拆开执行完全一致的 BF16 舍入边界，
// 并原生支持 out_streams == residual_streams 与 next_post_weights_out == post_weights。
// ============================================================================

// T = 1 融合 Split-K 第一阶段：grid = (192, 1), block = 64（2 个 warp）。
// 每块独占 64 个连续元素（128 字节），彻底避免原地更新 out_streams 时的块间读写竞争，
// 同时让 192 个线程块铺满全部流处理器并行读取 384 KiB next_hc_fn。
template <bool kHasAdd>
__global__ __launch_bounds__(64)
void ihc_post_norm_add_pre_collapse_splitk_t1_stage1_kernel(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* __restrict__ branch_out,
    const __nv_bfloat16* __restrict__ add_in,
    const __nv_bfloat16* __restrict__ post_norm_weight,
    const float* __restrict__ post_weights,
    __nv_bfloat16* out_streams,
    const float* __restrict__ next_hc_fn,
    float rms_eps) {
    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int stream_c = (s < 48) ? 0 : (s < 96) ? 1 : (s < 144) ? 2 : 3;
    const int col_chunk64 = s - stream_c * 48;
    const int col_pair = col_chunk64 * 32 + lane;
    const int out_pair = s * 32 + lane;

    constexpr int64_t kFnRowF2 = 12288 / 2; // 6144
    const float2* fn_f2 = reinterpret_cast<const float2*>(next_hc_fn);
    const int r_base = warp * 4;
    const int64_t f2_off = static_cast<int64_t>(out_pair);

    // 等待前序核函数完成前，预先拉取本块 8 行不可变 next_hc_fn 权重与本片归一化权重。
    const float2 w0 = ld_fn_f2_evict_first(fn_f2 + static_cast<int64_t>(r_base + 0) * kFnRowF2 + f2_off);
    const float2 w1 = ld_fn_f2_evict_first(fn_f2 + static_cast<int64_t>(r_base + 1) * kFnRowF2 + f2_off);
    const float2 w2 = ld_fn_f2_evict_first(fn_f2 + static_cast<int64_t>(r_base + 2) * kFnRowF2 + f2_off);
    const float2 w3 = ld_fn_f2_evict_first(fn_f2 + static_cast<int64_t>(r_base + 3) * kFnRowF2 + f2_off);
    uint32_t w_post_pair = 0u;
    if (warp == 0) {
        w_post_pair = ld_global_nc_u32(
            reinterpret_cast<const uint32_t*>(post_norm_weight) + col_pair);
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    // 两个 warp（64 线程）协同归约 6 KiB branch_out（+ 可选 add_in）的平方和。
    const uint4* b_u4 = reinterpret_cast<const uint4*>(branch_out);
    const uint4* a_u4 = kHasAdd ? reinterpret_cast<const uint4*>(add_in) : nullptr;
    float sq_b = 0.0f;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int u4_i = i * 64 + tid;
        uint4 bv = ld_global_en_u4(b_u4 + u4_i);
        if constexpr (kHasAdd) {
            bv = add_u4_bf16(bv, ld_global_en_u4(a_u4 + u4_i));
        }
        sq_b += sum_sq_u4_bf16(bv);
    }

    __shared__ float smem2[2];
    __shared__ uint32_t smem_x[32];
    const float total_sq_b = block_reduce_sum_64(sq_b, smem2);
    const float inv_rms_b = rsqrtf(fmaf(total_sq_b, 1.0f / 3072.0f, rms_eps));

    if (warp == 0) {
        uint32_t b_pair = ld_global_en_u32(
            reinterpret_cast<const uint32_t*>(branch_out) + col_pair);
        if constexpr (kHasAdd) {
            b_pair = add_pair_bf16(
                b_pair,
                ld_global_en_u32(reinterpret_cast<const uint32_t*>(add_in) + col_pair));
        }
        const uint32_t n_pair = rmsnorm_pair_bf16<true>(b_pair, w_post_pair, inv_rms_b);
        const float pw_c = ld_global_en_f32(post_weights + stream_c);
        const uint32_t r_pair = ld_global_en_u32(
            reinterpret_cast<const uint32_t*>(residual_streams) + out_pair);
        const uint32_t x_pair = fma_pair_bf16(pw_c, n_pair, r_pair);
        reinterpret_cast<uint32_t*>(out_streams)[out_pair] = x_pair;
        smem_x[lane] = x_pair;
    }
    __syncthreads();

    const uint32_t x_pair = smem_x[lane];
    const float x0 = bf16_lo_f32(x_pair);
    const float x1 = bf16_hi_f32(x_pair);
    const float a0 = ::q4::engine::warp_reduce_sum_f32(fmaf(x1, w0.y, x0 * w0.x));
    const float a1 = ::q4::engine::warp_reduce_sum_f32(fmaf(x1, w1.y, x0 * w1.x));
    const float a2 = ::q4::engine::warp_reduce_sum_f32(fmaf(x1, w2.y, x0 * w2.x));
    const float a3 = ::q4::engine::warp_reduce_sum_f32(fmaf(x1, w3.y, x0 * w3.x));
    float sq_x = 0.0f;
    if (warp == 0) {
        sq_x = ::q4::engine::warp_reduce_sum_f32(fmaf(x1, x1, x0 * x0));
    }

    if (lane < 4) {
        const float val = (lane == 0) ? a0 : (lane == 1) ? a1 : (lane == 2) ? a2 : a3;
        g_ihc_splitk_partials[r_base + lane][s] = val;
    } else if (warp == 0 && lane == 4) {
        g_ihc_splitk_partials[8][s] = sq_x;
    }
}

// T = 2..15 融合 Split-K 第一阶段：grid = (split_k, T), block = 32（每块 1 个 warp，零共享内存）。
// 每个线程块独占本 token 的连续片段 [v_begin, v_end)，在寄存器中完成残差写回后立刻累计
// next_hc_fn 8 行点积与平方和，省去单独后置写回核函数及其流重读。
template <bool kHasAdd>
__global__ __launch_bounds__(32)
void ihc_post_norm_add_pre_collapse_splitk_stage1_kernel(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* __restrict__ branch_out,
    const __nv_bfloat16* __restrict__ add_in,
    const __nv_bfloat16* __restrict__ post_norm_weight,
    const float* __restrict__ post_weights,
    __nv_bfloat16* out_streams,
    const float* __restrict__ next_hc_fn,
    int split_k,
    float rms_eps) {
    const int s = static_cast<int>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);

    constexpr int64_t kD = 12288;
    constexpr int64_t kDVec8 = kD >> 3;   // 1536
    constexpr int64_t kFnRowF4 = kD >> 2; // 3072
    const int64_t chunk_vec8 = kDVec8 / split_k;
    const int64_t v_begin = static_cast<int64_t>(s) * chunk_vec8;
    const int64_t v_end = v_begin + chunk_vec8;

    const float4* fn_f4 = reinterpret_cast<const float4*>(next_hc_fn);
    float4 w0a_pref, w0b_pref;
    ld_fn_f4x2<false, true>(fn_f4 + ((v_begin + lane) << 1), w0a_pref, w0b_pref);

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    const uint4* b_u4 = reinterpret_cast<const uint4*>(branch_out + t * 3072);
    const uint4* a_u4 = kHasAdd ? reinterpret_cast<const uint4*>(add_in + t * 3072) : nullptr;
    const uint4* wp_u4 = reinterpret_cast<const uint4*>(post_norm_weight);

    float sq_b = 0.0f;
    #pragma unroll 4
    for (int c_idx = 0; c_idx < 12; ++c_idx) {
        const int u4_i = c_idx * 32 + lane;
        uint4 bv = ld_global_en_u4(b_u4 + u4_i);
        if constexpr (kHasAdd) {
            bv = add_u4_bf16(bv, ld_global_en_u4(a_u4 + u4_i));
        }
        sq_b += sum_sq_u4_bf16(bv);
    }
    const float total_sq_b = ::q4::engine::warp_reduce_sum_f32(sq_b);
    const float inv_rms_b = rsqrtf(fmaf(total_sq_b, 1.0f / 3072.0f, rms_eps));
    const float4 pw = ld_global_en_f4(post_weights + t * 4);

    const uint4* res_u4 = reinterpret_cast<const uint4*>(residual_streams + t * kD);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_streams + t * kD);

    float sum_sq = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (int64_t v = v_begin + lane; v < v_end; v += 32) {
        const int stream_c = (v < 384) ? 0 : (v < 768) ? 1 : (v < 1152) ? 2 : 3;
        const int64_t col_u4 = v - static_cast<int64_t>(stream_c) * 384;
        const float pw_c =
            (stream_c == 0) ? pw.x : (stream_c == 1) ? pw.y : (stream_c == 2) ? pw.z : pw.w;

        uint4 bv = ld_global_en_u4(b_u4 + col_u4);
        if constexpr (kHasAdd) {
            bv = add_u4_bf16(bv, ld_global_en_u4(a_u4 + col_u4));
        }
        const uint4 wv = ld_global_nc_u4(wp_u4 + col_u4);
        const uint4 nv = rmsnorm_u4_bf16<true>(bv, wv, inv_rms_b);
        const uint4 rv = ld_global_en_u4(res_u4 + v);
        const uint4 hv = fma_u4_bf16(pw_c, nv, rv);
        out_u4[v] = hv;

        const float x0 = bf16_lo_f32(hv.x);
        const float x1 = bf16_hi_f32(hv.x);
        const float x2 = bf16_lo_f32(hv.y);
        const float x3 = bf16_hi_f32(hv.y);
        const float x4 = bf16_lo_f32(hv.z);
        const float x5 = bf16_hi_f32(hv.z);
        const float x6 = bf16_lo_f32(hv.w);
        const float x7 = bf16_hi_f32(hv.w);

        sum_sq = fmaf(x0, x0, sum_sq); sum_sq = fmaf(x1, x1, sum_sq);
        sum_sq = fmaf(x2, x2, sum_sq); sum_sq = fmaf(x3, x3, sum_sq);
        sum_sq = fmaf(x4, x4, sum_sq); sum_sq = fmaf(x5, x5, sum_sq);
        sum_sq = fmaf(x6, x6, sum_sq); sum_sq = fmaf(x7, x7, sum_sq);

        const int64_t f4_idx = v << 1;
        float4 wa, wb;
        if (v == v_begin + lane) {
            wa = w0a_pref;
            wb = w0b_pref;
        } else {
            ld_fn_f4x2<false, true>(fn_f4 + f4_idx, wa, wb);
        }
        acc0 = dot8_from_f4x2(acc0, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 1 * kFnRowF4 + f4_idx, wa, wb);
        acc1 = dot8_from_f4x2(acc1, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 2 * kFnRowF4 + f4_idx, wa, wb);
        acc2 = dot8_from_f4x2(acc2, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 3 * kFnRowF4 + f4_idx, wa, wb);
        acc3 = dot8_from_f4x2(acc3, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 4 * kFnRowF4 + f4_idx, wa, wb);
        acc4 = dot8_from_f4x2(acc4, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 5 * kFnRowF4 + f4_idx, wa, wb);
        acc5 = dot8_from_f4x2(acc5, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 6 * kFnRowF4 + f4_idx, wa, wb);
        acc6 = dot8_from_f4x2(acc6, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 7 * kFnRowF4 + f4_idx, wa, wb);
        acc7 = dot8_from_f4x2(acc7, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);
    }

    acc0 = ::q4::engine::warp_reduce_sum_f32(acc0);
    acc1 = ::q4::engine::warp_reduce_sum_f32(acc1);
    acc2 = ::q4::engine::warp_reduce_sum_f32(acc2);
    acc3 = ::q4::engine::warp_reduce_sum_f32(acc3);
    acc4 = ::q4::engine::warp_reduce_sum_f32(acc4);
    acc5 = ::q4::engine::warp_reduce_sum_f32(acc5);
    acc6 = ::q4::engine::warp_reduce_sum_f32(acc6);
    acc7 = ::q4::engine::warp_reduce_sum_f32(acc7);
    sum_sq = ::q4::engine::warp_reduce_sum_f32(sum_sq);

    if (lane < 9) {
        const float val =
            (lane == 0) ? acc0 :
            (lane == 1) ? acc1 :
            (lane == 2) ? acc2 :
            (lane == 3) ? acc3 :
            (lane == 4) ? acc4 :
            (lane == 5) ? acc5 :
            (lane == 6) ? acc6 :
            (lane == 7) ? acc7 : sum_sq;
        g_ihc_splitk_partials[lane][t * split_k + s] = val;
    }
}

// T = 16..128 单核全寄存器融合：grid = (T), block = 192（6 个 warp）。
// 每线程将更新后的全部 4 路隐藏流（64 个 BF16 = 32 个寄存器）常驻寄存器，
// 直接完成 next_hc_fn 点积、4 路合流与下一分支 T5 RMSNorm，对 x_streams 实现零重读。
template <bool kHasAdd>
__global__ __launch_bounds__(192)
void ihc_post_norm_add_pre_collapse_hc4_3072_1cta_kernel(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* __restrict__ branch_out,
    const __nv_bfloat16* __restrict__ add_in,
    const __nv_bfloat16* __restrict__ post_norm_weight,
    const float* __restrict__ post_weights,
    __nv_bfloat16* out_streams,
    const float* __restrict__ next_hc_fn,
    const float* __restrict__ next_hc_base,
    const float* __restrict__ next_hc_scale,
    const __nv_bfloat16* __restrict__ next_norm_weight,
    __nv_bfloat16* __restrict__ next_normed_out,
    float* __restrict__ next_post_weights_out,
    float rms_eps,
    float hc_eps,
    float hc_magnitude) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t col = static_cast<int64_t>(tid) * 16;

    uint4 wp_lo, wp_hi;
    ld_global_nc_u4x2(post_norm_weight + col, wp_lo, wp_hi);
    float base_pref = 0.0f;
    float scale_pref = 0.0f;
    if (lane < 8) {
        base_pref = __ldg(next_hc_base + lane);
        scale_pref = __ldg(next_hc_scale + (lane < 4 ? 0 : 1));
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    const float4 pw = ld_global_en_f4(post_weights + t * 4);

    uint4 b_lo, b_hi;
    ld_global_en_u4x2(branch_out + t * 3072 + col, b_lo, b_hi);
    if constexpr (kHasAdd) {
        uint4 a_lo, a_hi;
        ld_global_en_u4x2(add_in + t * 3072 + col, a_lo, a_hi);
        b_lo = add_u4_bf16(b_lo, a_lo);
        b_hi = add_u4_bf16(b_hi, a_hi);
    }

    __shared__ float smem_sq_b[6];
    __shared__ float smem_red[9][6];
    __shared__ float smem_sq_h[6];

    const float sq_b = sum_sq_u4_bf16(b_lo) + sum_sq_u4_bf16(b_hi);
    const float total_sq_b = block_reduce_sum_192(sq_b, smem_sq_b);
    const float inv_rms_b = rsqrtf(fmaf(total_sq_b, 1.0f / 3072.0f, rms_eps));

    const uint4 n_lo = rmsnorm_u4_bf16<true>(b_lo, wp_lo, inv_rms_b);
    const uint4 n_hi = rmsnorm_u4_bf16<true>(b_hi, wp_hi, inv_rms_b);

    const __nv_bfloat16* res_tok = residual_streams + t * 12288;
    __nv_bfloat16* out_tok = out_streams + t * 12288;

    uint4 x0_lo, x0_hi, x1_lo, x1_hi, x2_lo, x2_hi, x3_lo, x3_hi;
    ld_global_en_u4x2(res_tok + 0 * 3072 + col, x0_lo, x0_hi);
    ld_global_en_u4x2(res_tok + 1 * 3072 + col, x1_lo, x1_hi);
    ld_global_en_u4x2(res_tok + 2 * 3072 + col, x2_lo, x2_hi);
    ld_global_en_u4x2(res_tok + 3 * 3072 + col, x3_lo, x3_hi);

    x0_lo = fma_u4_bf16(pw.x, n_lo, x0_lo);
    x0_hi = fma_u4_bf16(pw.x, n_hi, x0_hi);
    x1_lo = fma_u4_bf16(pw.y, n_lo, x1_lo);
    x1_hi = fma_u4_bf16(pw.y, n_hi, x1_hi);
    x2_lo = fma_u4_bf16(pw.z, n_lo, x2_lo);
    x2_hi = fma_u4_bf16(pw.z, n_hi, x2_hi);
    x3_lo = fma_u4_bf16(pw.w, n_lo, x3_lo);
    x3_hi = fma_u4_bf16(pw.w, n_hi, x3_hi);

    st_global_wb_u4x2(out_tok + 0 * 3072 + col, x0_lo, x0_hi);
    st_global_wb_u4x2(out_tok + 1 * 3072 + col, x1_lo, x1_hi);
    st_global_wb_u4x2(out_tok + 2 * 3072 + col, x2_lo, x2_hi);
    st_global_wb_u4x2(out_tok + 3 * 3072 + col, x3_lo, x3_hi);

    // 直接使用寄存器中刚更新完成的 4 路隐藏流计算下一分支的 8 行点积与平方和。
    const float4* fn_f4 = reinterpret_cast<const float4*>(next_hc_fn);
    constexpr int64_t kFnRowF4 = 12288 >> 2; // 3072
    const int64_t f4_lo = static_cast<int64_t>(tid) * 4;
    const int64_t f4_hi = f4_lo + 2;

    float sum_sq_x = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    auto accum_u4 = [&](uint4 xv, int64_t f4_off) {
        const float v0 = bf16_lo_f32(xv.x);
        const float v1 = bf16_hi_f32(xv.x);
        const float v2 = bf16_lo_f32(xv.y);
        const float v3 = bf16_hi_f32(xv.y);
        const float v4 = bf16_lo_f32(xv.z);
        const float v5 = bf16_hi_f32(xv.z);
        const float v6 = bf16_lo_f32(xv.w);
        const float v7 = bf16_hi_f32(xv.w);
        sum_sq_x = fmaf(v0, v0, sum_sq_x); sum_sq_x = fmaf(v1, v1, sum_sq_x);
        sum_sq_x = fmaf(v2, v2, sum_sq_x); sum_sq_x = fmaf(v3, v3, sum_sq_x);
        sum_sq_x = fmaf(v4, v4, sum_sq_x); sum_sq_x = fmaf(v5, v5, sum_sq_x);
        sum_sq_x = fmaf(v6, v6, sum_sq_x); sum_sq_x = fmaf(v7, v7, sum_sq_x);

        float4 wa, wb;
        ld_fn_f4x2<false, true>(fn_f4 + 0 * kFnRowF4 + f4_off, wa, wb);
        acc0 = dot8_from_f4x2(acc0, v0, v1, v2, v3, v4, v5, v6, v7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 1 * kFnRowF4 + f4_off, wa, wb);
        acc1 = dot8_from_f4x2(acc1, v0, v1, v2, v3, v4, v5, v6, v7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 2 * kFnRowF4 + f4_off, wa, wb);
        acc2 = dot8_from_f4x2(acc2, v0, v1, v2, v3, v4, v5, v6, v7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 3 * kFnRowF4 + f4_off, wa, wb);
        acc3 = dot8_from_f4x2(acc3, v0, v1, v2, v3, v4, v5, v6, v7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 4 * kFnRowF4 + f4_off, wa, wb);
        acc4 = dot8_from_f4x2(acc4, v0, v1, v2, v3, v4, v5, v6, v7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 5 * kFnRowF4 + f4_off, wa, wb);
        acc5 = dot8_from_f4x2(acc5, v0, v1, v2, v3, v4, v5, v6, v7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 6 * kFnRowF4 + f4_off, wa, wb);
        acc6 = dot8_from_f4x2(acc6, v0, v1, v2, v3, v4, v5, v6, v7, wa, wb);
        ld_fn_f4x2<false, true>(fn_f4 + 7 * kFnRowF4 + f4_off, wa, wb);
        acc7 = dot8_from_f4x2(acc7, v0, v1, v2, v3, v4, v5, v6, v7, wa, wb);
    };

    accum_u4(x0_lo, 0 * 768 + f4_lo);
    accum_u4(x0_hi, 0 * 768 + f4_hi);
    accum_u4(x1_lo, 1 * 768 + f4_lo);
    accum_u4(x1_hi, 1 * 768 + f4_hi);
    accum_u4(x2_lo, 2 * 768 + f4_lo);
    accum_u4(x2_hi, 2 * 768 + f4_hi);
    accum_u4(x3_lo, 3 * 768 + f4_lo);
    accum_u4(x3_hi, 3 * 768 + f4_hi);

    acc0 = ::q4::engine::warp_reduce_sum_f32(acc0);
    acc1 = ::q4::engine::warp_reduce_sum_f32(acc1);
    acc2 = ::q4::engine::warp_reduce_sum_f32(acc2);
    acc3 = ::q4::engine::warp_reduce_sum_f32(acc3);
    acc4 = ::q4::engine::warp_reduce_sum_f32(acc4);
    acc5 = ::q4::engine::warp_reduce_sum_f32(acc5);
    acc6 = ::q4::engine::warp_reduce_sum_f32(acc6);
    acc7 = ::q4::engine::warp_reduce_sum_f32(acc7);
    sum_sq_x = ::q4::engine::warp_reduce_sum_f32(sum_sq_x);

    if (lane == 0) {
        smem_red[0][warp] = acc0;
        smem_red[1][warp] = acc1;
        smem_red[2][warp] = acc2;
        smem_red[3][warp] = acc3;
        smem_red[4][warp] = acc4;
        smem_red[5][warp] = acc5;
        smem_red[6][warp] = acc6;
        smem_red[7][warp] = acc7;
        smem_red[8][warp] = sum_sq_x;
    }
    __syncthreads();

    float pre_val = 0.0f;
    if (lane < 8) {
        const float total_sq_x =
            (smem_red[8][0] + smem_red[8][1]) +
            (smem_red[8][2] + smem_red[8][3]) +
            (smem_red[8][4] + smem_red[8][5]);
        const float dot_r =
            (smem_red[lane][0] + smem_red[lane][1]) +
            (smem_red[lane][2] + smem_red[lane][3]) +
            (smem_red[lane][4] + smem_red[lane][5]);
        const float inv_rms_x = rsqrtf(fmaf(total_sq_x, 1.0f / 12288.0f, rms_eps));
        const float sig = dev_sigmoid_f32(fmaf(dot_r * inv_rms_x, scale_pref, base_pref));
        if (lane < 4) {
            pre_val = sig + hc_eps;
        } else if (warp == 0) {
            next_post_weights_out[t * 4 + (lane - 4)] = fmaf(hc_magnitude, sig, hc_eps);
        }
    }
    const float p0 = __shfl_sync(0xFFFFFFFFu, pre_val, 0);
    const float p1 = __shfl_sync(0xFFFFFFFFu, pre_val, 1);
    const float p2 = __shfl_sync(0xFFFFFFFFu, pre_val, 2);
    const float p3 = __shfl_sync(0xFFFFFFFFu, pre_val, 3);

    uint4 c_lo = collapse4_u4_bf16(x0_lo, x1_lo, x2_lo, x3_lo, p0, p1, p2, p3);
    uint4 c_hi = collapse4_u4_bf16(x0_hi, x1_hi, x2_hi, x3_hi, p0, p1, p2, p3);

    const float sq_h = sum_sq_u4_bf16(c_lo) + sum_sq_u4_bf16(c_hi);
    const float total_sq_h = block_reduce_sum_192(sq_h, smem_sq_h);
    const float inv_rms_h = rsqrtf(fmaf(total_sq_h, 1.0f / 3072.0f, rms_eps));

    uint4 wn_lo, wn_hi;
    ld_global_nc_u4x2(next_norm_weight + col, wn_lo, wn_hi);
    c_lo = rmsnorm_u4_bf16<true>(c_lo, wn_lo, inv_rms_h);
    c_hi = rmsnorm_u4_bf16<true>(c_hi, wn_hi, inv_rms_h);

    st_global_wb_u4x2(next_normed_out + t * 3072 + col, c_lo, c_hi);
}

// ============================================================================
// 3. iHC 最终输出头合流核函数（含 Split-K、2D 分块、可选融合最终 T5 RMSNorm）
// ============================================================================

template <bool kL2EvictFirst, bool kUseV8>
__global__ __launch_bounds__(32)
void ihc_head_collapse_splitk_stage1_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_head_fn,
    int split_k) {
    const int s = static_cast<int>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);

    constexpr int64_t kD = 12288;
    constexpr int64_t kDVec8 = kD >> 3;      // 1536
    constexpr int64_t kFnRowF4 = kD >> 2;    // 3072
    const int64_t chunk_vec8 = kDVec8 / split_k;
    const int64_t v_begin = static_cast<int64_t>(s) * chunk_vec8;
    const int64_t v_end = v_begin + chunk_vec8;

    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_head_fn);
    const int64_t f4_pref = (v_begin + lane) << 1;
    float4 w0a_pref, w0b_pref;
    [[maybe_unused]] float4 w1a_pref, w1b_pref, w2a_pref, w2b_pref, w3a_pref, w3b_pref;
    ld_fn_f4x2<kL2EvictFirst, kUseV8>(fn_f4 + f4_pref, w0a_pref, w0b_pref);
    if constexpr (kL2EvictFirst) {
        ld_fn_f4x2<true, kUseV8>(fn_f4 + 1 * kFnRowF4 + f4_pref, w1a_pref, w1b_pref);
        ld_fn_f4x2<true, kUseV8>(fn_f4 + 2 * kFnRowF4 + f4_pref, w2a_pref, w2b_pref);
        ld_fn_f4x2<true, kUseV8>(fn_f4 + 3 * kFnRowF4 + f4_pref, w3a_pref, w3b_pref);
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    const uint4* hs_u4 = reinterpret_cast<const uint4*>(hidden_streams + t * kD);

    float sum_sq = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int64_t v = v_begin + lane; v < v_end; v += 32) {
        const uint4 hv = ld_global_en_u4(hs_u4 + v);
        const float x0 = bf16_lo_f32(hv.x);
        const float x1 = bf16_hi_f32(hv.x);
        const float x2 = bf16_lo_f32(hv.y);
        const float x3 = bf16_hi_f32(hv.y);
        const float x4 = bf16_lo_f32(hv.z);
        const float x5 = bf16_hi_f32(hv.z);
        const float x6 = bf16_lo_f32(hv.w);
        const float x7 = bf16_hi_f32(hv.w);

        sum_sq = fmaf(x0, x0, sum_sq);
        sum_sq = fmaf(x1, x1, sum_sq);
        sum_sq = fmaf(x2, x2, sum_sq);
        sum_sq = fmaf(x3, x3, sum_sq);
        sum_sq = fmaf(x4, x4, sum_sq);
        sum_sq = fmaf(x5, x5, sum_sq);
        sum_sq = fmaf(x6, x6, sum_sq);
        sum_sq = fmaf(x7, x7, sum_sq);

        const int64_t f4_idx = v << 1;
        float4 wa, wb;
        if (v == v_begin + lane) {
            wa = w0a_pref;
            wb = w0b_pref;
        } else {
            ld_fn_f4x2<kL2EvictFirst, kUseV8>(fn_f4 + f4_idx, wa, wb);
        }
        acc0 = dot8_from_f4x2(acc0, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);

        if constexpr (kL2EvictFirst) {
            if (v == v_begin + lane) {
                wa = w1a_pref;
                wb = w1b_pref;
            } else {
                ld_fn_f4x2<true, kUseV8>(fn_f4 + 1 * kFnRowF4 + f4_idx, wa, wb);
            }
        } else {
            ld_fn_f4x2<false, kUseV8>(fn_f4 + 1 * kFnRowF4 + f4_idx, wa, wb);
        }
        acc1 = dot8_from_f4x2(acc1, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);

        if constexpr (kL2EvictFirst) {
            if (v == v_begin + lane) {
                wa = w2a_pref;
                wb = w2b_pref;
            } else {
                ld_fn_f4x2<true, kUseV8>(fn_f4 + 2 * kFnRowF4 + f4_idx, wa, wb);
            }
        } else {
            ld_fn_f4x2<false, kUseV8>(fn_f4 + 2 * kFnRowF4 + f4_idx, wa, wb);
        }
        acc2 = dot8_from_f4x2(acc2, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);

        if constexpr (kL2EvictFirst) {
            if (v == v_begin + lane) {
                wa = w3a_pref;
                wb = w3b_pref;
            } else {
                ld_fn_f4x2<true, kUseV8>(fn_f4 + 3 * kFnRowF4 + f4_idx, wa, wb);
            }
        } else {
            ld_fn_f4x2<false, kUseV8>(fn_f4 + 3 * kFnRowF4 + f4_idx, wa, wb);
        }
        acc3 = dot8_from_f4x2(acc3, x0, x1, x2, x3, x4, x5, x6, x7, wa, wb);
    }

    acc0 = ::q4::engine::warp_reduce_sum_f32(acc0);
    acc1 = ::q4::engine::warp_reduce_sum_f32(acc1);
    acc2 = ::q4::engine::warp_reduce_sum_f32(acc2);
    acc3 = ::q4::engine::warp_reduce_sum_f32(acc3);
    sum_sq = ::q4::engine::warp_reduce_sum_f32(sum_sq);

    if (lane < 5) {
        const float val =
            (lane == 0) ? acc0 :
            (lane == 1) ? acc1 :
            (lane == 2) ? acc2 :
            (lane == 3) ? acc3 : sum_sq;
        const int64_t slot = t * split_k + s;
        g_ihc_splitk_partials[lane][slot] = val;
    }
}

// 3a-2. 中等批量与预填充（16 <= T <= 2048, H = 3072, C = 4）最终头合流 2D 分块 + Split-K 第一阶段：
// grid = (ceil(T/16), split_k), block = 256，使用 8 KiB 无存储体冲突双缓冲共享内存
// smem_fn_lo/hi[2][4][32]，部分和写入转置静态缓冲供第二阶段合并归约。
template <bool kUseV8>
__global__ __launch_bounds__(256)
void ihc_head_collapse_hc4_tiled_splitk_stage1_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_head_fn,
    int num_tokens,
    int split_k,
    int steps_per_split) {
    constexpr int kTileM = 16;
    constexpr int64_t kD = 12288;
    constexpr int64_t kFnRowF4 = kD >> 2;  // 3072

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * kTileM;
    const int s = static_cast<int>(blockIdx.y);
    const int step_begin = s * steps_per_split;

    const int64_t t_a = t0 + 2 * warp;
    const int64_t t_b = t_a + 1;
    const bool has_a = (t_a < num_tokens);
    const bool has_b = (t_b < num_tokens);

    __shared__ float4 smem_fn_lo[2][4][32];
    __shared__ float4 smem_fn_hi[2][4][32];

    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_head_fn);
    const bool fn_loader = (warp < 4);
    const int64_t fn_row_base = static_cast<int64_t>(warp) * kFnRowF4;

    if (fn_loader) {
        float4 pref_lo, pref_hi;
        ld_fn_f4x2<false, kUseV8>(
            fn_f4 + fn_row_base + static_cast<int64_t>(step_begin) * 64 + (lane << 1),
            pref_lo, pref_hi);
        smem_fn_lo[0][warp][lane] = pref_lo;
        smem_fn_hi[0][warp][lane] = pref_hi;
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();
    __syncthreads();

    const uint4* hs_a = has_a ? reinterpret_cast<const uint4*>(hidden_streams + t_a * kD) : nullptr;
    const uint4* hs_b = has_b ? reinterpret_cast<const uint4*>(hidden_streams + t_b * kD) : nullptr;

    float sq_a = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float sq_b = 0.0f, b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

    for (int i = 0; i < steps_per_split; ++i) {
        const int step = step_begin + i;
        const int cur = i & 1;
        const int nxt = cur ^ 1;

        float4 next_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 next_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (fn_loader && i + 1 < steps_per_split) {
            ld_fn_f4x2<false, kUseV8>(
                fn_f4 + fn_row_base + static_cast<int64_t>(step + 1) * 64 + (lane << 1),
                next_lo, next_hi);
        }

        const int u4_idx = step * 32 + lane;
        float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f, xa3 = 0.0f;
        float xa4 = 0.0f, xa5 = 0.0f, xa6 = 0.0f, xa7 = 0.0f;
        float xb0 = 0.0f, xb1 = 0.0f, xb2 = 0.0f, xb3 = 0.0f;
        float xb4 = 0.0f, xb5 = 0.0f, xb6 = 0.0f, xb7 = 0.0f;

        if (has_a) {
            const uint4 va = ld_global_en_u4(hs_a + u4_idx);
            xa0 = bf16_lo_f32(va.x); xa1 = bf16_hi_f32(va.x);
            xa2 = bf16_lo_f32(va.y); xa3 = bf16_hi_f32(va.y);
            xa4 = bf16_lo_f32(va.z); xa5 = bf16_hi_f32(va.z);
            xa6 = bf16_lo_f32(va.w); xa7 = bf16_hi_f32(va.w);
            sq_a = fmaf(xa0, xa0, sq_a); sq_a = fmaf(xa1, xa1, sq_a);
            sq_a = fmaf(xa2, xa2, sq_a); sq_a = fmaf(xa3, xa3, sq_a);
            sq_a = fmaf(xa4, xa4, sq_a); sq_a = fmaf(xa5, xa5, sq_a);
            sq_a = fmaf(xa6, xa6, sq_a); sq_a = fmaf(xa7, xa7, sq_a);
        }
        if (has_b) {
            const uint4 vb = ld_global_en_u4(hs_b + u4_idx);
            xb0 = bf16_lo_f32(vb.x); xb1 = bf16_hi_f32(vb.x);
            xb2 = bf16_lo_f32(vb.y); xb3 = bf16_hi_f32(vb.y);
            xb4 = bf16_lo_f32(vb.z); xb5 = bf16_hi_f32(vb.z);
            xb6 = bf16_lo_f32(vb.w); xb7 = bf16_hi_f32(vb.w);
            sq_b = fmaf(xb0, xb0, sq_b); sq_b = fmaf(xb1, xb1, sq_b);
            sq_b = fmaf(xb2, xb2, sq_b); sq_b = fmaf(xb3, xb3, sq_b);
            sq_b = fmaf(xb4, xb4, sq_b); sq_b = fmaf(xb5, xb5, sq_b);
            sq_b = fmaf(xb6, xb6, sq_b); sq_b = fmaf(xb7, xb7, sq_b);
        }

        auto fma8 = [&](float& acc_a, float& acc_b, int r) {
            const float4 wa = smem_fn_lo[cur][r][lane];
            const float4 wb = smem_fn_hi[cur][r][lane];
            acc_a = dot8_from_f4x2(acc_a, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7, wa, wb);
            acc_b = dot8_from_f4x2(acc_b, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, wa, wb);
        };
        fma8(a0, b0, 0);
        fma8(a1, b1, 1);
        fma8(a2, b2, 2);
        fma8(a3, b3, 3);

        if (i + 1 < steps_per_split) {
            if (fn_loader) {
                smem_fn_lo[nxt][warp][lane] = next_lo;
                smem_fn_hi[nxt][warp][lane] = next_hi;
            }
            __syncthreads();
        }
    }

    sq_a = ::q4::engine::warp_reduce_sum_f32(sq_a);
    a0 = ::q4::engine::warp_reduce_sum_f32(a0);
    a1 = ::q4::engine::warp_reduce_sum_f32(a1);
    a2 = ::q4::engine::warp_reduce_sum_f32(a2);
    a3 = ::q4::engine::warp_reduce_sum_f32(a3);
    if (has_a && lane < 5) {
        const float val =
            (lane == 0) ? a0 :
            (lane == 1) ? a1 :
            (lane == 2) ? a2 :
            (lane == 3) ? a3 : sq_a;
        g_ihc_splitk_partials[lane][t_a * split_k + s] = val;
    }
    sq_b = ::q4::engine::warp_reduce_sum_f32(sq_b);
    b0 = ::q4::engine::warp_reduce_sum_f32(b0);
    b1 = ::q4::engine::warp_reduce_sum_f32(b1);
    b2 = ::q4::engine::warp_reduce_sum_f32(b2);
    b3 = ::q4::engine::warp_reduce_sum_f32(b3);
    if (has_b && lane < 5) {
        const float val =
            (lane == 0) ? b0 :
            (lane == 1) ? b1 :
            (lane == 2) ? b2 :
            (lane == 3) ? b3 : sq_b;
        g_ihc_splitk_partials[lane][t_b * split_k + s] = val;
    }
}

template <bool kFuseRmsNorm, bool kHasNormWeight, bool kUseV8>
__global__ __launch_bounds__(192)
void ihc_head_collapse_splitk_stage2_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_head_base,
    const float* __restrict__ hc_head_scale,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    int split_k,
    float rms_eps,
    float hc_eps) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    uint4 w_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 w_hi = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kFuseRmsNorm && kHasNormWeight) {
        if constexpr (kUseV8) {
            ld_global_nc_u4x2(norm_weight + tid * 16, w_lo, w_hi);
        } else {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_weight);
            w_lo = ld_global_nc_u4(w_u4 + tid);
            w_hi = ld_global_nc_u4(w_u4 + tid + 192);
        }
    }
    float base_pref = 0.0f;
    float scale_pref = 0.0f;
    if (lane < 4) {
        base_pref = __ldg(hc_head_base + lane);
        scale_pref = __ldg(hc_head_scale);
    }

    // 预取只读的 4 路隐藏流，使其与第一阶段归约重叠执行。
    const __nv_bfloat16* hs_row = hidden_streams + t * 12288;
    uint4 a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
    if constexpr (kUseV8) {
        const int off = tid * 16;
        ld_global_en_u4x2(hs_row + 0 * 3072 + off, a0_lo, a0_hi);
        ld_global_en_u4x2(hs_row + 1 * 3072 + off, a1_lo, a1_hi);
        ld_global_en_u4x2(hs_row + 2 * 3072 + off, a2_lo, a2_hi);
        ld_global_en_u4x2(hs_row + 3 * 3072 + off, a3_lo, a3_hi);
    } else {
        const uint4* s0 = reinterpret_cast<const uint4*>(hs_row);
        const uint4* s1 = s0 + 384;
        const uint4* s2 = s1 + 384;
        const uint4* s3 = s2 + 384;
        a0_lo = ld_global_en_u4(s0 + tid);
        a1_lo = ld_global_en_u4(s1 + tid);
        a2_lo = ld_global_en_u4(s2 + tid);
        a3_lo = ld_global_en_u4(s3 + tid);
        a0_hi = ld_global_en_u4(s0 + tid + 192);
        a1_hi = ld_global_en_u4(s1 + tid + 192);
        a2_hi = ld_global_en_u4(s2 + tid + 192);
        a3_hi = ld_global_en_u4(s3 + tid + 192);
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    __shared__ float smem_totals[5];
    __shared__ float smem6[6];

    const int64_t base_slot = t * split_k;
    {
        float acc = 0.0f;
        if (warp < 5) {
            if (lane < split_k) {
                acc += ld_global_en_f32(&g_ihc_splitk_partials[warp][base_slot + lane]);
            }
            if (lane + 32 < split_k) {
                acc += ld_global_en_f32(&g_ihc_splitk_partials[warp][base_slot + lane + 32]);
            }
        }
        acc = ::q4::engine::warp_reduce_sum_f32(acc);
        if (warp < 5 && lane == 0) {
            smem_totals[warp] = acc;
        }
    }
    __syncthreads();

    float pre_val = 0.0f;
    if (lane < 4) {
        const float inv_rms = rsqrtf(fmaf(smem_totals[4], 1.0f / 12288.0f, rms_eps));
        const float m = smem_totals[lane] * inv_rms;
        pre_val = dev_sigmoid_f32(fmaf(m, scale_pref, base_pref)) + hc_eps;
    }
    const float p0 = __shfl_sync(0xFFFFFFFFu, pre_val, 0);
    const float p1 = __shfl_sync(0xFFFFFFFFu, pre_val, 1);
    const float p2 = __shfl_sync(0xFFFFFFFFu, pre_val, 2);
    const float p3 = __shfl_sync(0xFFFFFFFFu, pre_val, 3);

    uint4 c_lo = collapse4_u4_bf16(a0_lo, a1_lo, a2_lo, a3_lo, p0, p1, p2, p3);
    uint4 c_hi = collapse4_u4_bf16(a0_hi, a1_hi, a2_hi, a3_hi, p0, p1, p2, p3);

    if constexpr (kFuseRmsNorm) {
        const float sq = sum_sq_u4_bf16(c_lo) + sum_sq_u4_bf16(c_hi);
        const float total_sq = block_reduce_sum_192(sq, smem6);
        const float inv_rms_h = rsqrtf(fmaf(total_sq, 1.0f / 3072.0f, rms_eps));
        c_lo = rmsnorm_u4_bf16<kHasNormWeight>(c_lo, w_lo, inv_rms_h);
        c_hi = rmsnorm_u4_bf16<kHasNormWeight>(c_hi, w_hi, inv_rms_h);
    }

    __nv_bfloat16* out_row = out + t * 3072;
    if constexpr (kUseV8) {
        st_global_wb_u4x2(out_row + tid * 16, c_lo, c_hi);
    } else {
        uint4* dst = reinterpret_cast<uint4*>(out_row);
        dst[tid] = c_lo;
        dst[tid + 192] = c_hi;
    }
}

// 预填充与大批量（T >= 256, H = 3072, C = 4）最终头合流单趟 2D 分块核函数（kTileM = 8, BK = 512）
template <bool kFuseRmsNorm, bool kHasNormWeight, bool kUseV8>
__global__ __launch_bounds__(256)
void ihc_head_collapse_hc4_tiled_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_head_fn,
    const float* __restrict__ hc_head_base,
    const float* __restrict__ hc_head_scale,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    float rms_eps,
    float hc_eps) {
    constexpr int kTileM = 8;
    constexpr int64_t kD = 12288;
    constexpr int64_t kFnRowF4 = kD >> 2;  // 3072
    constexpr int kNumSteps = 24;          // 12288 / 512

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * kTileM;

    const int64_t t_w = t0 + warp;
    const bool has_w = (t_w < num_tokens);

    __shared__ float4 smem_fn_lo0[2][4][32];
    __shared__ float4 smem_fn_hi0[2][4][32];
    __shared__ float4 smem_fn_lo1[2][4][32];
    __shared__ float4 smem_fn_hi1[2][4][32];
    __shared__ float smem_pre[kTileM][4];
    __shared__ float smem_sq[2][8];

    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_head_fn);
    // 8 个 warp 协同加载 4 行 hc_head_fn 的前后两半（每线程每步仅 1 次 256 位宽读取）。
    const int fn_row = warp >> 1;    // 0..3
    const int fn_half = warp & 1;    // 0..1
    const int64_t fn_base = static_cast<int64_t>(fn_row) * kFnRowF4 + fn_half * 64 + (lane << 1);

    float4 pref_lo, pref_hi;
    ld_fn_f4x2<false, kUseV8>(fn_f4 + fn_base, pref_lo, pref_hi);
    float base_pref = 0.0f;
    float scale_pref = 0.0f;
    if (lane < 4) {
        base_pref = __ldg(hc_head_base + lane);
        scale_pref = __ldg(hc_head_scale);
    }
    if (fn_half == 0) {
        smem_fn_lo0[0][fn_row][lane] = pref_lo;
        smem_fn_hi0[0][fn_row][lane] = pref_hi;
    } else {
        smem_fn_lo1[0][fn_row][lane] = pref_lo;
        smem_fn_hi1[0][fn_row][lane] = pref_hi;
    }

    ::q4::engine::pdl_wait_primary();
    __syncthreads();

    const uint4* hs_u4 = has_w ? reinterpret_cast<const uint4*>(hidden_streams + t_w * kD) : nullptr;

    float sq = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int step = 0; step < kNumSteps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (step + 1 < kNumSteps);

        float4 next_lo, next_hi;
        if (has_next) {
            ld_fn_f4x2<false, kUseV8>(
                fn_f4 + fn_base + static_cast<int64_t>(step + 1) * 128, next_lo, next_hi);
        }

        if (has_w) {
            const uint4 va = ld_global_en_u4(hs_u4 + step * 64 + lane);
            const float x0 = bf16_lo_f32(va.x); const float x1 = bf16_hi_f32(va.x);
            const float x2 = bf16_lo_f32(va.y); const float x3 = bf16_hi_f32(va.y);
            const float x4 = bf16_lo_f32(va.z); const float x5 = bf16_hi_f32(va.z);
            const float x6 = bf16_lo_f32(va.w); const float x7 = bf16_hi_f32(va.w);
            sq = fmaf(x0, x0, sq); sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq); sq = fmaf(x3, x3, sq);
            sq = fmaf(x4, x4, sq); sq = fmaf(x5, x5, sq);
            sq = fmaf(x6, x6, sq); sq = fmaf(x7, x7, sq);

            a0 = dot8_from_f4x2(a0, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][0][lane], smem_fn_hi0[cur][0][lane]);
            a1 = dot8_from_f4x2(a1, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][1][lane], smem_fn_hi0[cur][1][lane]);
            a2 = dot8_from_f4x2(a2, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][2][lane], smem_fn_hi0[cur][2][lane]);
            a3 = dot8_from_f4x2(a3, x0, x1, x2, x3, x4, x5, x6, x7, smem_fn_lo0[cur][3][lane], smem_fn_hi0[cur][3][lane]);

            const uint4 vb = ld_global_en_u4(hs_u4 + step * 64 + 32 + lane);
            const float y0 = bf16_lo_f32(vb.x); const float y1 = bf16_hi_f32(vb.x);
            const float y2 = bf16_lo_f32(vb.y); const float y3 = bf16_hi_f32(vb.y);
            const float y4 = bf16_lo_f32(vb.z); const float y5 = bf16_hi_f32(vb.z);
            const float y6 = bf16_lo_f32(vb.w); const float y7 = bf16_hi_f32(vb.w);
            sq = fmaf(y0, y0, sq); sq = fmaf(y1, y1, sq);
            sq = fmaf(y2, y2, sq); sq = fmaf(y3, y3, sq);
            sq = fmaf(y4, y4, sq); sq = fmaf(y5, y5, sq);
            sq = fmaf(y6, y6, sq); sq = fmaf(y7, y7, sq);

            a0 = dot8_from_f4x2(a0, y0, y1, y2, y3, y4, y5, y6, y7, smem_fn_lo1[cur][0][lane], smem_fn_hi1[cur][0][lane]);
            a1 = dot8_from_f4x2(a1, y0, y1, y2, y3, y4, y5, y6, y7, smem_fn_lo1[cur][1][lane], smem_fn_hi1[cur][1][lane]);
            a2 = dot8_from_f4x2(a2, y0, y1, y2, y3, y4, y5, y6, y7, smem_fn_lo1[cur][2][lane], smem_fn_hi1[cur][2][lane]);
            a3 = dot8_from_f4x2(a3, y0, y1, y2, y3, y4, y5, y6, y7, smem_fn_lo1[cur][3][lane], smem_fn_hi1[cur][3][lane]);
        }

        if (has_next) {
            if (fn_half == 0) {
                smem_fn_lo0[nxt][fn_row][lane] = next_lo;
                smem_fn_hi0[nxt][fn_row][lane] = next_hi;
            } else {
                smem_fn_lo1[nxt][fn_row][lane] = next_lo;
                smem_fn_hi1[nxt][fn_row][lane] = next_hi;
            }
            __syncthreads();
        }
    }

    sq = ::q4::engine::warp_reduce_sum_f32(sq);
    a0 = ::q4::engine::warp_reduce_sum_f32(a0);
    a1 = ::q4::engine::warp_reduce_sum_f32(a1);
    a2 = ::q4::engine::warp_reduce_sum_f32(a2);
    a3 = ::q4::engine::warp_reduce_sum_f32(a3);
    if (has_w && lane < 4) {
        const float inv_rms = rsqrtf(fmaf(sq, 1.0f / 12288.0f, rms_eps));
        const float dot_c = (lane == 0) ? a0 : (lane == 1) ? a1 : (lane == 2) ? a2 : a3;
        smem_pre[warp][lane] =
            dev_sigmoid_f32(fmaf(dot_c * inv_rms, scale_pref, base_pref)) + hc_eps;
    }
    __syncthreads();

    const int group = tid >> 6;
    const int gid = tid & 63;
    const int off0 = gid * 16;
    const int off1 = (64 + gid) * 16;
    const int off2 = (128 + gid) * 16;

    auto load_collapse_16 = [&](const __nv_bfloat16* hs_row, int off,
                                float p0, float p1, float p2, float p3,
                                uint4& c_lo, uint4& c_hi) {
        uint4 s0_lo, s0_hi, s1_lo, s1_hi, s2_lo, s2_hi, s3_lo, s3_hi;
        if constexpr (kUseV8) {
            ld_global_en_u4x2(hs_row + 0 * 3072 + off, s0_lo, s0_hi);
            ld_global_en_u4x2(hs_row + 1 * 3072 + off, s1_lo, s1_hi);
            ld_global_en_u4x2(hs_row + 2 * 3072 + off, s2_lo, s2_hi);
            ld_global_en_u4x2(hs_row + 3 * 3072 + off, s3_lo, s3_hi);
        } else {
            const uint4* r0 = reinterpret_cast<const uint4*>(hs_row + 0 * 3072 + off);
            const uint4* r1 = reinterpret_cast<const uint4*>(hs_row + 1 * 3072 + off);
            const uint4* r2 = reinterpret_cast<const uint4*>(hs_row + 2 * 3072 + off);
            const uint4* r3 = reinterpret_cast<const uint4*>(hs_row + 3 * 3072 + off);
            s0_lo = ld_global_en_u4(r0); s0_hi = ld_global_en_u4(r0 + 1);
            s1_lo = ld_global_en_u4(r1); s1_hi = ld_global_en_u4(r1 + 1);
            s2_lo = ld_global_en_u4(r2); s2_hi = ld_global_en_u4(r2 + 1);
            s3_lo = ld_global_en_u4(r3); s3_hi = ld_global_en_u4(r3 + 1);
        }
        c_lo = collapse4_u4_bf16(s0_lo, s1_lo, s2_lo, s3_lo, p0, p1, p2, p3);
        c_hi = collapse4_u4_bf16(s0_hi, s1_hi, s2_hi, s3_hi, p0, p1, p2, p3);
    };

    auto store_16 = [&](__nv_bfloat16* out_row, int off, uint4 c_lo, uint4 c_hi) {
        if constexpr (kUseV8) {
            st_global_wb_u4x2(out_row + off, c_lo, c_hi);
        } else {
            uint4* dst = reinterpret_cast<uint4*>(out_row + off);
            dst[0] = c_lo;
            dst[1] = c_hi;
        }
    };

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int m = pass * 4 + group;
        const int64_t t = t0 + m;
        const bool has_t = (t < num_tokens);

        if constexpr (!kFuseRmsNorm) {
            if (has_t) {
                const float p0 = smem_pre[m][0];
                const float p1 = smem_pre[m][1];
                const float p2 = smem_pre[m][2];
                const float p3 = smem_pre[m][3];
                const __nv_bfloat16* hs_row = hidden_streams + t * kD;
                __nv_bfloat16* out_row = out + t * 3072;
                uint4 c_lo, c_hi;
                load_collapse_16(hs_row, off0, p0, p1, p2, p3, c_lo, c_hi);
                store_16(out_row, off0, c_lo, c_hi);
                load_collapse_16(hs_row, off1, p0, p1, p2, p3, c_lo, c_hi);
                store_16(out_row, off1, c_lo, c_hi);
                load_collapse_16(hs_row, off2, p0, p1, p2, p3, c_lo, c_hi);
                store_16(out_row, off2, c_lo, c_hi);
            }
        } else {
            uint4 c0_lo = make_uint4(0u, 0u, 0u, 0u), c0_hi = make_uint4(0u, 0u, 0u, 0u);
            uint4 c1_lo = make_uint4(0u, 0u, 0u, 0u), c1_hi = make_uint4(0u, 0u, 0u, 0u);
            uint4 c2_lo = make_uint4(0u, 0u, 0u, 0u), c2_hi = make_uint4(0u, 0u, 0u, 0u);
            float sq_h = 0.0f;

            if (has_t) {
                const float p0 = smem_pre[m][0];
                const float p1 = smem_pre[m][1];
                const float p2 = smem_pre[m][2];
                const float p3 = smem_pre[m][3];
                const __nv_bfloat16* hs_row = hidden_streams + t * kD;
                load_collapse_16(hs_row, off0, p0, p1, p2, p3, c0_lo, c0_hi);
                sq_h += sum_sq_u4_bf16(c0_lo) + sum_sq_u4_bf16(c0_hi);
                load_collapse_16(hs_row, off1, p0, p1, p2, p3, c1_lo, c1_hi);
                sq_h += sum_sq_u4_bf16(c1_lo) + sum_sq_u4_bf16(c1_hi);
                load_collapse_16(hs_row, off2, p0, p1, p2, p3, c2_lo, c2_hi);
                sq_h += sum_sq_u4_bf16(c2_lo) + sum_sq_u4_bf16(c2_hi);
            }

            const float wsum = ::q4::engine::warp_reduce_sum_f32(sq_h);
            if (lane == 0) {
                smem_sq[pass][warp] = wsum;
            }
            __syncthreads();

            if (has_t) {
                const float total_sq = smem_sq[pass][group * 2] + smem_sq[pass][group * 2 + 1];
                const float inv_rms_h = rsqrtf(fmaf(total_sq, 1.0f / 3072.0f, rms_eps));
                __nv_bfloat16* out_row = out + t * 3072;

                auto norm_store_16 = [&](int off, uint4 c_lo, uint4 c_hi) {
                    uint4 w_lo = make_uint4(0u, 0u, 0u, 0u);
                    uint4 w_hi = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (kHasNormWeight) {
                        if constexpr (kUseV8) {
                            ld_global_nc_u4x2(norm_weight + off, w_lo, w_hi);
                        } else {
                            const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_weight + off);
                            w_lo = ld_global_nc_u4(w_u4);
                            w_hi = ld_global_nc_u4(w_u4 + 1);
                        }
                    }
                    c_lo = rmsnorm_u4_bf16<kHasNormWeight>(c_lo, w_lo, inv_rms_h);
                    c_hi = rmsnorm_u4_bf16<kHasNormWeight>(c_hi, w_hi, inv_rms_h);
                    store_16(out_row, off, c_lo, c_hi);
                };
                norm_store_16(off0, c0_lo, c0_hi);
                norm_store_16(off1, c1_lo, c1_hi);
                norm_store_16(off2, c2_lo, c2_hi);
            }
        }
    }

    ::q4::engine::pdl_trigger_launch();
}

template <bool kFuseRmsNorm, bool kHasNormWeight>
__global__ __launch_bounds__(256)
void ihc_head_collapse_hc4_vec8_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_head_fn,
    const float* __restrict__ hc_head_base,
    const float* __restrict__ hc_head_scale,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    float inv_d,
    float inv_h,
    float rms_eps,
    float hc_eps) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t H = static_cast<int64_t>(hidden_size);
    const int64_t D = H * 4;
    const __nv_bfloat16* hs_row = hidden_streams + t * D;

    float sum_sq = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int64_t D_vec8 = D >> 3;
    const int64_t fn_row_f4 = D >> 2;
    const uint4* hs_u4 = reinterpret_cast<const uint4*>(hs_row);
    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_head_fn);

    #pragma unroll 1
    for (int64_t v = tid; v < D_vec8; v += 256) {
        const uint4 hv = hs_u4[v];
        const float x0 = bf16_lo_f32(hv.x);
        const float x1 = bf16_hi_f32(hv.x);
        const float x2 = bf16_lo_f32(hv.y);
        const float x3 = bf16_hi_f32(hv.y);
        const float x4 = bf16_lo_f32(hv.z);
        const float x5 = bf16_hi_f32(hv.z);
        const float x6 = bf16_lo_f32(hv.w);
        const float x7 = bf16_hi_f32(hv.w);

        sum_sq = fmaf(x0, x0, sum_sq);
        sum_sq = fmaf(x1, x1, sum_sq);
        sum_sq = fmaf(x2, x2, sum_sq);
        sum_sq = fmaf(x3, x3, sum_sq);
        sum_sq = fmaf(x4, x4, sum_sq);
        sum_sq = fmaf(x5, x5, sum_sq);
        sum_sq = fmaf(x6, x6, sum_sq);
        sum_sq = fmaf(x7, x7, sum_sq);

        const int64_t f4_idx = v << 1;
        acc0 = dot8_f32(acc0, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 0 * fn_row_f4, f4_idx);
        acc1 = dot8_f32(acc1, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 1 * fn_row_f4, f4_idx);
        acc2 = dot8_f32(acc2, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 2 * fn_row_f4, f4_idx);
        acc3 = dot8_f32(acc3, x0, x1, x2, x3, x4, x5, x6, x7, fn_f4 + 3 * fn_row_f4, f4_idx);
    }

    acc0 = ::q4::engine::warp_reduce_sum_f32(acc0);
    acc1 = ::q4::engine::warp_reduce_sum_f32(acc1);
    acc2 = ::q4::engine::warp_reduce_sum_f32(acc2);
    acc3 = ::q4::engine::warp_reduce_sum_f32(acc3);
    sum_sq = ::q4::engine::warp_reduce_sum_f32(sum_sq);

    __shared__ float smem_warp[5][9];
    __shared__ float smem_pre[4];

    if (lane == 0) {
        smem_warp[0][warp] = acc0;
        smem_warp[1][warp] = acc1;
        smem_warp[2][warp] = acc2;
        smem_warp[3][warp] = acc3;
        smem_warp[4][warp] = sum_sq;
    }
    __syncthreads();

    if (warp == 0 && lane < 4) {
        float dot_c = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            dot_c += smem_warp[lane][w];
        }
        float inv_rms = 0.0f;
        if (lane == 0) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                total_sq += smem_warp[4][w];
            }
            inv_rms = rsqrtf(fmaf(total_sq, inv_d, rms_eps));
        }
        inv_rms = __shfl_sync(0x0000000Fu, inv_rms, 0);

        const float m = dot_c * inv_rms;
        const float sig = dev_sigmoid_f32(fmaf(m, hc_head_scale[0], hc_head_base[lane]));
        smem_pre[lane] = sig + hc_eps;
    }
    __syncthreads();

    const float p0 = smem_pre[0];
    const float p1 = smem_pre[1];
    const float p2 = smem_pre[2];
    const float p3 = smem_pre[3];

    __nv_bfloat16* out_row = out + t * H;
    const int64_t H_vec8 = H >> 3;
    const uint4* s0 = reinterpret_cast<const uint4*>(hs_row);
    const uint4* s1 = s0 + H_vec8;
    const uint4* s2 = s1 + H_vec8;
    const uint4* s3 = s2 + H_vec8;
    uint4* dst = reinterpret_cast<uint4*>(out_row);

    if constexpr (!kFuseRmsNorm) {
        for (int64_t v = tid; v < H_vec8; v += 256) {
            dst[v] = collapse4_u4_bf16(s0[v], s1[v], s2[v], s3[v], p0, p1, p2, p3);
        }
    } else {
        float sq_h = 0.0f;
        for (int64_t v = tid; v < H_vec8; v += 256) {
            const uint4 cv = collapse4_u4_bf16(s0[v], s1[v], s2[v], s3[v], p0, p1, p2, p3);
            dst[v] = cv;
            sq_h += sum_sq_u4_bf16(cv);
        }
        const float total_sq_h = block_reduce_sum_256(sq_h, smem_warp[0]);
        const float inv_rms_h = rsqrtf(fmaf(total_sq_h, inv_h, rms_eps));
        const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_weight);
        for (int64_t v = tid; v < H_vec8; v += 256) {
            const uint4 wv = kHasNormWeight ? ld_global_nc_u4(w_u4 + v) : make_uint4(0u, 0u, 0u, 0u);
            dst[v] = rmsnorm_u4_bf16<kHasNormWeight>(dst[v], wv, inv_rms_h);
        }
    }
}

template <bool kFuseRmsNorm, bool kHasNormWeight>
__global__ __launch_bounds__(256)
void ihc_head_collapse_generic_kernel(
    const __nv_bfloat16* __restrict__ hidden_streams,
    const float* __restrict__ hc_head_fn,
    const float* __restrict__ hc_head_base,
    const float* __restrict__ hc_head_scale,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int hc_mult,
    float inv_d,
    float inv_h,
    float rms_eps,
    float hc_eps) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t H = static_cast<int64_t>(hidden_size);
    const int64_t C = static_cast<int64_t>(hc_mult);
    const int64_t D = C * H;
    const __nv_bfloat16* hs_row = hidden_streams + t * D;

    __shared__ float smem8[8];
    __shared__ float smem_pre[kMaxGenericHcMult];

    float sum_sq = 0.0f;
    for (int64_t k = tid; k < D; k += 256) {
        const float x = __bfloat162float(hs_row[k]);
        sum_sq = fmaf(x, x, sum_sq);
    }
    const float total_sq = block_reduce_sum_256(sum_sq, smem8);
    const float inv_rms = rsqrtf(fmaf(total_sq, inv_d, rms_eps));
    __syncthreads();

    for (int c = 0; c < hc_mult; ++c) {
        const float* fn_row = hc_head_fn + static_cast<int64_t>(c) * D;
        float dot = 0.0f;
        for (int64_t k = tid; k < D; k += 256) {
            dot = fmaf(__bfloat162float(hs_row[k]), fn_row[k], dot);
        }
        const float total_dot = block_reduce_sum_256(dot, smem8);
        if (tid == 0) {
            const float m = total_dot * inv_rms;
            smem_pre[c] = dev_sigmoid_f32(fmaf(m, hc_head_scale[0], hc_head_base[c])) + hc_eps;
        }
        __syncthreads();
    }

    __nv_bfloat16* out_row = out + t * H;
    if constexpr (!kFuseRmsNorm) {
        for (int64_t d = tid; d < H; d += 256) {
            float acc = 0.0f;
            for (int c = 0; c < hc_mult; ++c) {
                acc = fmaf(smem_pre[c], __bfloat162float(hs_row[static_cast<int64_t>(c) * H + d]), acc);
            }
            out_row[d] = __float2bfloat16_rn(acc);
        }
    } else {
        float sq_h = 0.0f;
        for (int64_t d = tid; d < H; d += 256) {
            float acc = 0.0f;
            for (int c = 0; c < hc_mult; ++c) {
                acc = fmaf(smem_pre[c], __bfloat162float(hs_row[static_cast<int64_t>(c) * H + d]), acc);
            }
            const __nv_bfloat16 c = __float2bfloat16_rn(acc);
            out_row[d] = c;
            const float cf = __bfloat162float(c);
            sq_h = fmaf(cf, cf, sq_h);
        }
        const float total_sq_h = block_reduce_sum_256(sq_h, smem8);
        const float inv_rms_h = rsqrtf(fmaf(total_sq_h, inv_h, rms_eps));
        for (int64_t d = tid; d < H; d += 256) {
            const __nv_bfloat16 n = __float2bfloat16_rn(__bfloat162float(out_row[d]) * inv_rms_h);
            if constexpr (kHasNormWeight) {
                out_row[d] = __float2bfloat16_rn(__bfloat162float(norm_weight[d]) * __bfloat162float(n));
            } else {
                out_row[d] = n;
            }
        }
    }
}

// ============================================================================
// 4. 通用 RMSNorm 核函数（模板化 kHasWeight、零空闲通道、零浮点除法函数调用、支持 PDL）
// ============================================================================

// 主干隐藏维度 3072 专用单次读入核函数：192 线程每人常驻 16 个 BF16（256 位或双 128 位），
// 支持自定义行步长 x_row_stride / y_row_stride。
template <bool kHasWeight, bool kUseV8>
__global__ __launch_bounds__(192)
void hy41_rmsnorm_bf16_3072_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* y,
    float eps,
    int x_row_stride,
    int y_row_stride) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kHasWeight) {
        if constexpr (kUseV8) {
            ld_global_nc_u4x2(weight + tid * 16, w0, w1);
        } else {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(weight);
            w0 = ld_global_nc_u4(w_u4 + tid);
            w1 = ld_global_nc_u4(w_u4 + tid + 192);
        }
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    const __nv_bfloat16* x_row = x + row * static_cast<int64_t>(x_row_stride);
    __nv_bfloat16* y_row = y + row * static_cast<int64_t>(y_row_stride);

    uint4 v0, v1;
    if constexpr (kUseV8) {
        ld_global_en_u4x2(x_row + tid * 16, v0, v1);
    } else {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
        v0 = ld_global_en_u4(x_u4 + tid);
        v1 = ld_global_en_u4(x_u4 + tid + 192);
    }

    const float sq = sum_sq_u4_bf16(v0) + sum_sq_u4_bf16(v1);
    __shared__ float smem6[6];
    const float total_sq = block_reduce_sum_192(sq, smem6);
    const float inv_rms = rsqrtf(fmaf(total_sq, 1.0f / 3072.0f, eps));

    const uint4 o0 = rmsnorm_u4_bf16<kHasWeight>(v0, w0, inv_rms);
    const uint4 o1 = rmsnorm_u4_bf16<kHasWeight>(v1, w1, inv_rms);

    if constexpr (kUseV8) {
        st_global_wb_u4x2(y_row + tid * 16, o0, o1);
    } else {
        uint4* y_u4 = reinterpret_cast<uint4*>(y_row);
        y_u4[tid] = o0;
        y_u4[tid + 192] = o1;
    }
}

// 小维度（dim <= 128 且 4 的倍数，如 token_key_norm 的 dim=128）：
// 每通道加载 4 个 BF16（uint2），dim=128 时 32/32 通道 100% 满载，零空闲通道、零共享内存。
template <bool kHasWeight>
__global__ __launch_bounds__(32)
void hy41_rmsnorm_bf16_small_vec4_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* y,
    int dim,
    float inv_dim,
    float eps,
    int x_row_stride,
    int y_row_stride) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int dim_vec4 = dim >> 2;

    uint2 wv = make_uint2(0u, 0u);
    if constexpr (kHasWeight) {
        if (tid < dim_vec4) {
            wv = ld_global_nc_u2(reinterpret_cast<const uint2*>(weight) + tid);
        }
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    const uint2* x_u2 = reinterpret_cast<const uint2*>(x + row * static_cast<int64_t>(x_row_stride));
    uint2* y_u2 = reinterpret_cast<uint2*>(y + row * static_cast<int64_t>(y_row_stride));

    uint2 xv = make_uint2(0u, 0u);
    float sq = 0.0f;
    if (tid < dim_vec4) {
        xv = ld_global_en_u2(x_u2 + tid);
        sq = sum_sq_u2_bf16(xv);
    }
    const float total_sq = ::q4::engine::warp_reduce_sum_f32(sq);
    const float inv_rms = rsqrtf(fmaf(total_sq, inv_dim, eps));

    if (tid < dim_vec4) {
        y_u2[tid] = rmsnorm_u2_bf16<kHasWeight>(xv, wv, inv_rms);
    }
}

// 128 < dim <= 256 且 8 的倍数：单 warp（32 线程）每人 8 个 BF16（uint4），零共享内存。
template <bool kHasWeight>
__global__ __launch_bounds__(32)
void hy41_rmsnorm_bf16_small_vec8_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* y,
    int dim,
    float inv_dim,
    float eps,
    int x_row_stride,
    int y_row_stride) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int dim_vec8 = dim >> 3;

    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kHasWeight) {
        if (tid < dim_vec8) {
            wv = ld_global_nc_u4(reinterpret_cast<const uint4*>(weight) + tid);
        }
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + row * static_cast<int64_t>(x_row_stride));
    uint4* y_u4 = reinterpret_cast<uint4*>(y + row * static_cast<int64_t>(y_row_stride));

    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    if (tid < dim_vec8) {
        xv = ld_global_en_u4(x_u4 + tid);
        sq = sum_sq_u4_bf16(xv);
    }
    const float total_sq = ::q4::engine::warp_reduce_sum_f32(sq);
    const float inv_rms = rsqrtf(fmaf(total_sq, inv_dim, eps));

    if (tid < dim_vec8) {
        y_u4[tid] = rmsnorm_u4_bf16<kHasWeight>(xv, wv, inv_rms);
    }
}

// 中等维度（256 < dim <= 512 用 64 线程，512 < dim <= 1024 用 128 线程）：
// dim=512（kv_a_layernorm）64/64 线程 100% 满载，dim=1024（q_a_layernorm）128/128 满载。
template <bool kHasWeight, int kBlockThreads>
__global__ __launch_bounds__(kBlockThreads)
void hy41_rmsnorm_bf16_mid_vec8_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* y,
    int dim,
    float inv_dim,
    float eps,
    int x_row_stride,
    int y_row_stride) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int dim_vec8 = dim >> 3;

    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kHasWeight) {
        if (tid < dim_vec8) {
            wv = ld_global_nc_u4(reinterpret_cast<const uint4*>(weight) + tid);
        }
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + row * static_cast<int64_t>(x_row_stride));
    uint4* y_u4 = reinterpret_cast<uint4*>(y + row * static_cast<int64_t>(y_row_stride));

    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    if (tid < dim_vec8) {
        xv = ld_global_en_u4(x_u4 + tid);
        sq = sum_sq_u4_bf16(xv);
    }
    float total_sq = 0.0f;
    if constexpr (kBlockThreads == 64) {
        __shared__ float smem2[2];
        total_sq = block_reduce_sum_64(sq, smem2);
    } else {
        __shared__ float smem4[4];
        total_sq = block_reduce_sum_128(sq, smem4);
    }
    const float inv_rms = rsqrtf(fmaf(total_sq, inv_dim, eps));

    if (tid < dim_vec8) {
        y_u4[tid] = rmsnorm_u4_bf16<kHasWeight>(xv, wv, inv_rms);
    }
}

// 通用向量化 BF16 RMSNorm（任意 dim % 8 == 0 且 16 字节对齐，支持行步长）
template <bool kHasWeight>
__global__ __launch_bounds__(256)
void hy41_rmsnorm_bf16_vec8_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* y,
    int dim,
    float inv_dim,
    float eps,
    int x_row_stride,
    int y_row_stride) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t dim_vec8 = static_cast<int64_t>(dim) >> 3;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + row * static_cast<int64_t>(x_row_stride));
    uint4* y_u4 = reinterpret_cast<uint4*>(y + row * static_cast<int64_t>(y_row_stride));
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight);

    float sq = 0.0f;
    for (int64_t v = tid; v < dim_vec8; v += 256) {
        sq += sum_sq_u4_bf16(x_u4[v]);
    }
    __shared__ float smem8[8];
    const float total_sq = block_reduce_sum_256(sq, smem8);
    const float inv_rms = rsqrtf(fmaf(total_sq, inv_dim, eps));

    for (int64_t v = tid; v < dim_vec8; v += 256) {
        const uint4 xv = x_u4[v];
        const uint4 wv = kHasWeight ? ld_global_nc_u4(w_u4 + v) : make_uint4(0u, 0u, 0u, 0u);
        y_u4[v] = rmsnorm_u4_bf16<kHasWeight>(xv, wv, inv_rms);
    }
}

// 通用标量 BF16 RMSNorm（支持任意维度、任意对齐、行步长与原地 y == x）
template <bool kHasWeight>
__global__ __launch_bounds__(256)
void hy41_rmsnorm_bf16_scalar_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* y,
    int dim,
    float inv_dim,
    float eps,
    int x_row_stride,
    int y_row_stride) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t D = static_cast<int64_t>(dim);
    const __nv_bfloat16* x_row = x + row * static_cast<int64_t>(x_row_stride);
    __nv_bfloat16* y_row = y + row * static_cast<int64_t>(y_row_stride);

    float sq = 0.0f;
    for (int64_t d = tid; d < D; d += 256) {
        const float v = __bfloat162float(x_row[d]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem8[8];
    const float total_sq = block_reduce_sum_256(sq, smem8);
    const float inv_rms = rsqrtf(fmaf(total_sq, inv_dim, eps));

    for (int64_t d = tid; d < D; d += 256) {
        const __nv_bfloat16 n = __float2bfloat16_rn(__bfloat162float(x_row[d]) * inv_rms);
        if constexpr (kHasWeight) {
            y_row[d] = __float2bfloat16_rn(__bfloat162float(weight[d]) * __bfloat162float(n));
        } else {
            y_row[d] = n;
        }
    }
}

// FP32 RMSNorm 128 维专用核函数（供 IndexPool 压缩键 32 位归一化复用）：
// 单 warp（32 线程）每人 1 个 float4，零共享内存、零块同步、单次读入。
template <bool kHasWeight>
__global__ __launch_bounds__(32)
void hy41_rmsnorm_f32_128_kernel(
    const float* x,
    const float* __restrict__ weight,
    float* y,
    float eps) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (kHasWeight) {
        wv = ld_global_nc_f4(reinterpret_cast<const float4*>(weight) + tid);
    }

    ::q4::engine::pdl_wait_primary();
    ::q4::engine::pdl_trigger_launch();

    const float4* x_f4 = reinterpret_cast<const float4*>(x + row * 128);
    float4* y_f4 = reinterpret_cast<float4*>(y + row * 128);

    const float4 xv = ld_global_en_f4(x_f4 + tid);
    float sq = xv.x * xv.x;
    sq = fmaf(xv.y, xv.y, sq);
    sq = fmaf(xv.z, xv.z, sq);
    sq = fmaf(xv.w, xv.w, sq);

    const float total_sq = ::q4::engine::warp_reduce_sum_f32(sq);
    const float inv_rms = rsqrtf(fmaf(total_sq, 1.0f / 128.0f, eps));

    float4 ov;
    if constexpr (kHasWeight) {
        ov.x = wv.x * (xv.x * inv_rms);
        ov.y = wv.y * (xv.y * inv_rms);
        ov.z = wv.z * (xv.z * inv_rms);
        ov.w = wv.w * (xv.w * inv_rms);
    } else {
        ov.x = xv.x * inv_rms;
        ov.y = xv.y * inv_rms;
        ov.z = xv.z * inv_rms;
        ov.w = xv.w * inv_rms;
    }
    y_f4[tid] = ov;
}

template <bool kHasWeight>
__global__ __launch_bounds__(256)
void hy41_rmsnorm_f32_vec4_kernel(
    const float* x,
    const float* __restrict__ weight,
    float* y,
    int dim,
    float inv_dim,
    float eps) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t dim_vec4 = static_cast<int64_t>(dim) >> 2;

    const float4* x_f4 = reinterpret_cast<const float4*>(x + row * static_cast<int64_t>(dim));
    float4* y_f4 = reinterpret_cast<float4*>(y + row * static_cast<int64_t>(dim));
    const float4* w_f4 = reinterpret_cast<const float4*>(weight);

    float sq = 0.0f;
    for (int64_t v = tid; v < dim_vec4; v += 256) {
        const float4 xv = x_f4[v];
        sq = fmaf(xv.x, xv.x, sq);
        sq = fmaf(xv.y, xv.y, sq);
        sq = fmaf(xv.z, xv.z, sq);
        sq = fmaf(xv.w, xv.w, sq);
    }
    __shared__ float smem8[8];
    const float total_sq = block_reduce_sum_256(sq, smem8);
    const float inv_rms = rsqrtf(fmaf(total_sq, inv_dim, eps));

    for (int64_t v = tid; v < dim_vec4; v += 256) {
        const float4 xv = x_f4[v];
        float4 ov;
        if constexpr (kHasWeight) {
            const float4 wv = ld_global_nc_f4(w_f4 + v);
            ov.x = wv.x * (xv.x * inv_rms);
            ov.y = wv.y * (xv.y * inv_rms);
            ov.z = wv.z * (xv.z * inv_rms);
            ov.w = wv.w * (xv.w * inv_rms);
        } else {
            ov.x = xv.x * inv_rms;
            ov.y = xv.y * inv_rms;
            ov.z = xv.z * inv_rms;
            ov.w = xv.w * inv_rms;
        }
        y_f4[v] = ov;
    }
}

template <bool kHasWeight>
__global__ __launch_bounds__(256)
void hy41_rmsnorm_f32_scalar_kernel(
    const float* x,
    const float* __restrict__ weight,
    float* y,
    int dim,
    float inv_dim,
    float eps) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t D = static_cast<int64_t>(dim);
    const float* x_row = x + row * D;
    float* y_row = y + row * D;

    float sq = 0.0f;
    for (int64_t d = tid; d < D; d += 256) {
        const float v = x_row[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem8[8];
    const float total_sq = block_reduce_sum_256(sq, smem8);
    const float inv_rms = rsqrtf(fmaf(total_sq, inv_dim, eps));

    for (int64_t d = tid; d < D; d += 256) {
        const float n = x_row[d] * inv_rms;
        if constexpr (kHasWeight) {
            y_row[d] = weight[d] * n;
        } else {
            y_row[d] = n;
        }
    }
}

// ============================================================================
// 5. 词表查表展开 4 路 & 图文融合嵌入展开 4 路核函数
// ============================================================================
__global__ __launch_bounds__(128)
void hy41_embedding_expand_vec8_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ out_streams,
    int vocab_size,
    int hidden_size,
    int hc_mult,
    int32_t* __restrict__ oob_count_out) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int64_t H_vec8 = static_cast<int64_t>(hidden_size) >> 3;
    const int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + static_cast<int64_t>(threadIdx.x);
    if (v >= H_vec8) {
        return;
    }

    const int32_t tok = token_ids[t];
    const bool valid = (tok >= 0 && tok < vocab_size);
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (valid) {
        const uint4* src = reinterpret_cast<const uint4*>(
            embed_table + static_cast<int64_t>(tok) * static_cast<int64_t>(hidden_size));
        val = ld_global_nc_u4(src + v);
    } else if (v == 0 && oob_count_out != nullptr) {
        atomicAdd(oob_count_out, 1);
    }

    const int64_t C = static_cast<int64_t>(hc_mult);
    uint4* dst_tok = reinterpret_cast<uint4*>(
        out_streams + t * (C * static_cast<int64_t>(hidden_size)));
    for (int c = 0; c < hc_mult; ++c) {
        dst_tok[static_cast<int64_t>(c) * H_vec8 + v] = val;
    }
}

__global__ __launch_bounds__(256)
void hy41_embedding_expand_scalar_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ out_streams,
    int vocab_size,
    int hidden_size,
    int hc_mult,
    int32_t* __restrict__ oob_count_out) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int64_t H = static_cast<int64_t>(hidden_size);
    const int64_t d = static_cast<int64_t>(blockIdx.y) * 256 + static_cast<int64_t>(threadIdx.x);
    if (d >= H) {
        return;
    }

    const int32_t tok = token_ids[t];
    const bool valid = (tok >= 0 && tok < vocab_size);
    __nv_bfloat16 val = __float2bfloat16_rn(0.0f);
    if (valid) {
        val = embed_table[static_cast<int64_t>(tok) * H + d];
    } else if (d == 0 && oob_count_out != nullptr) {
        atomicAdd(oob_count_out, 1);
    }

    const int64_t C = static_cast<int64_t>(hc_mult);
    __nv_bfloat16* dst_tok = out_streams + t * (C * H);
    for (int c = 0; c < hc_mult; ++c) {
        dst_tok[static_cast<int64_t>(c) * H + d] = val;
    }
}

__global__ __launch_bounds__(128)
void hy41_expand_from_embeds_vec8_kernel(
    const __nv_bfloat16* inputs_embeds,
    __nv_bfloat16* out_streams,
    int hidden_size,
    int hc_mult) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int64_t H_vec8 = static_cast<int64_t>(hidden_size) >> 3;
    const int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + static_cast<int64_t>(threadIdx.x);
    if (v >= H_vec8) {
        return;
    }

    const uint4* src = reinterpret_cast<const uint4*>(
        inputs_embeds + t * static_cast<int64_t>(hidden_size));
    const uint4 val = src[v];

    const int64_t C = static_cast<int64_t>(hc_mult);
    uint4* dst_tok = reinterpret_cast<uint4*>(
        out_streams + t * (C * static_cast<int64_t>(hidden_size)));
    for (int c = hc_mult - 1; c >= 0; --c) {
        dst_tok[static_cast<int64_t>(c) * H_vec8 + v] = val;
    }
}

__global__ __launch_bounds__(256)
void hy41_expand_from_embeds_scalar_kernel(
    const __nv_bfloat16* inputs_embeds,
    __nv_bfloat16* out_streams,
    int hidden_size,
    int hc_mult) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int64_t H = static_cast<int64_t>(hidden_size);
    const int64_t d = static_cast<int64_t>(blockIdx.y) * 256 + static_cast<int64_t>(threadIdx.x);
    if (d >= H) {
        return;
    }

    const __nv_bfloat16 val = inputs_embeds[t * H + d];
    const int64_t C = static_cast<int64_t>(hc_mult);
    __nv_bfloat16* dst_tok = out_streams + t * (C * H);
    for (int c = hc_mult - 1; c >= 0; --c) {
        dst_tok[static_cast<int64_t>(c) * H + d] = val;
    }
}

// ----------------------------------------------------------------------------
// 内部发射分发辅助函数
// ----------------------------------------------------------------------------
inline int choose_split_k(int num_tokens) noexcept {
    if (num_tokens <= 4) {
        return 48;
    }
    if (num_tokens <= 8) {
        return 24;
    }
    return 12;
}

inline int choose_tiled_split_k(int num_tokens) noexcept {
    if (num_tokens <= 64) {
        return 48;
    }
    if (num_tokens <= 128) {
        return 24;
    }
    if (num_tokens <= 256) {
        return 12;
    }
    if (num_tokens <= 512) {
        return 6;
    }
    if (num_tokens <= 1024) {
        return 4;
    }
    return 2;
}

template <bool kFuseRmsNorm, bool kHasNormWeight>
void dispatch_ihc_pre_collapse_impl(
    const __nv_bfloat16* hidden_streams,
    const float* hc_fn,
    const float* hc_base,
    const float* hc_scale,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out,
    float* post_weights_out,
    int num_tokens,
    int hidden_size,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_magnitude,
    cudaStream_t stream) {
    const float inv_d = 1.0f / static_cast<float>(static_cast<int64_t>(hc_mult) * hidden_size);
    const float inv_h = 1.0f / static_cast<float>(hidden_size);

    const bool aligned_16_core =
        is_aligned_16(hidden_streams) &&
        is_aligned_16(hc_fn) &&
        is_aligned_16(out) &&
        (!kFuseRmsNorm || !kHasNormWeight || is_aligned_16(norm_weight));

    if (hc_mult == 4 && hidden_size == 3072 && aligned_16_core) {
        const bool use_v8_fn = is_aligned_32(hc_fn);
        const bool use_v8_io =
            is_aligned_32(hidden_streams) &&
            is_aligned_32(out) &&
            (!kFuseRmsNorm || !kHasNormWeight || is_aligned_32(norm_weight));

        if (num_tokens <= kSplitKMaxTokens) {
            const int sk = choose_split_k(num_tokens);
            const dim3 block1(32u);
            if (num_tokens == 1) {
                const dim3 grid1(48u, 4u);
                if (use_v8_fn) {
                    ::q4::engine::launch_pdl_kernel_ex(
                        ihc_pre_collapse_splitk_t1_stage1_kernel<true>,
                        grid1, block1, stream, hidden_streams, hc_fn);
                } else {
                    ::q4::engine::launch_pdl_kernel_ex(
                        ihc_pre_collapse_splitk_t1_stage1_kernel<false>,
                        grid1, block1, stream, hidden_streams, hc_fn);
                }
            } else {
                const dim3 grid1(static_cast<unsigned int>(sk), static_cast<unsigned int>(num_tokens));
                if (use_v8_fn) {
                    ::q4::engine::launch_pdl_kernel_ex(
                        ihc_pre_collapse_splitk_stage1_kernel<false, true>,
                        grid1, block1, stream, hidden_streams, hc_fn, sk);
                } else {
                    ::q4::engine::launch_pdl_kernel_ex(
                        ihc_pre_collapse_splitk_stage1_kernel<false, false>,
                        grid1, block1, stream, hidden_streams, hc_fn, sk);
                }
            }

            const dim3 grid2(static_cast<unsigned int>(num_tokens));
            const dim3 block2(192u);
            if (use_v8_io) {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_pre_collapse_splitk_stage2_kernel<kFuseRmsNorm, kHasNormWeight, true>,
                    grid2, block2, stream,
                    hidden_streams, hc_base, hc_scale, norm_weight,
                    out, post_weights_out, sk, rms_eps, hc_eps, hc_magnitude);
            } else {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_pre_collapse_splitk_stage2_kernel<kFuseRmsNorm, kHasNormWeight, false>,
                    grid2, block2, stream,
                    hidden_streams, hc_base, hc_scale, norm_weight,
                    out, post_weights_out, sk, rms_eps, hc_eps, hc_magnitude);
            }
            return;
        }

        if (num_tokens <= kTiledSplitKMaxTokens) {
            const int sk = choose_tiled_split_k(num_tokens);
            const int steps_per_split = 48 / sk;
            const dim3 grid1(
                static_cast<unsigned int>((num_tokens + 15) / 16),
                static_cast<unsigned int>(sk));
            const dim3 block1(256u);
            if (use_v8_fn) {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_pre_collapse_hc4_tiled_splitk_stage1_kernel<true>,
                    grid1, block1, stream, hidden_streams, hc_fn, num_tokens, sk, steps_per_split);
            } else {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_pre_collapse_hc4_tiled_splitk_stage1_kernel<false>,
                    grid1, block1, stream, hidden_streams, hc_fn, num_tokens, sk, steps_per_split);
            }

            const dim3 grid2(static_cast<unsigned int>(num_tokens));
            const dim3 block2(192u);
            if (use_v8_io) {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_pre_collapse_splitk_stage2_kernel<kFuseRmsNorm, kHasNormWeight, true>,
                    grid2, block2, stream,
                    hidden_streams, hc_base, hc_scale, norm_weight,
                    out, post_weights_out, sk, rms_eps, hc_eps, hc_magnitude);
            } else {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_pre_collapse_splitk_stage2_kernel<kFuseRmsNorm, kHasNormWeight, false>,
                    grid2, block2, stream,
                    hidden_streams, hc_base, hc_scale, norm_weight,
                    out, post_weights_out, sk, rms_eps, hc_eps, hc_magnitude);
            }
            return;
        }

        // 预填充与大批量（T >= 256）：单趟 kTileM = 8 二维分块（T=1024 -> 128 块，T=1536 -> 192 块），
        // 零第二阶段发射、消除整批 hidden_streams 跨阶段重复读取。
        const dim3 grid_t(static_cast<unsigned int>((num_tokens + 7) / 8));
        const dim3 block_t(256u);
        const bool use_v8_all = use_v8_fn && use_v8_io;
        if (use_v8_all) {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_pre_collapse_hc4_tiled_kernel<kFuseRmsNorm, kHasNormWeight, true>,
                grid_t, block_t, stream,
                hidden_streams, hc_fn, hc_base, hc_scale, norm_weight,
                out, post_weights_out, num_tokens, rms_eps, hc_eps, hc_magnitude);
        } else {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_pre_collapse_hc4_tiled_kernel<kFuseRmsNorm, kHasNormWeight, false>,
                grid_t, block_t, stream,
                hidden_streams, hc_fn, hc_base, hc_scale, norm_weight,
                out, post_weights_out, num_tokens, rms_eps, hc_eps, hc_magnitude);
        }
        return;
    }

    const dim3 grid(static_cast<unsigned int>(num_tokens));
    const dim3 block(256u);
    if (hc_mult == 4) {
        const bool vec8 = ((hidden_size & 7) == 0) && aligned_16_core;
        if (vec8) {
            ihc_pre_collapse_hc4_kernel<true, kFuseRmsNorm, kHasNormWeight><<<grid, block, 0, stream>>>(
                hidden_streams, hc_fn, hc_base, hc_scale, norm_weight,
                out, post_weights_out, hidden_size, inv_d, inv_h, rms_eps, hc_eps, hc_magnitude);
            Q4_CHECK_CUDA_LAUNCH();
        } else {
            ihc_pre_collapse_hc4_kernel<false, kFuseRmsNorm, kHasNormWeight><<<grid, block, 0, stream>>>(
                hidden_streams, hc_fn, hc_base, hc_scale, norm_weight,
                out, post_weights_out, hidden_size, inv_d, inv_h, rms_eps, hc_eps, hc_magnitude);
            Q4_CHECK_CUDA_LAUNCH();
        }
    } else {
        ihc_pre_collapse_generic_kernel<kFuseRmsNorm, kHasNormWeight><<<grid, block, 0, stream>>>(
            hidden_streams, hc_fn, hc_base, hc_scale, norm_weight,
            out, post_weights_out, hidden_size, hc_mult, inv_d, inv_h, rms_eps, hc_eps, hc_magnitude);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

template <bool kFuseRmsNorm, bool kHasNormWeight>
void dispatch_ihc_head_collapse_impl(
    const __nv_bfloat16* hidden_streams,
    const float* hc_head_fn,
    const float* hc_head_base,
    const float* hc_head_scale,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    cudaStream_t stream) {
    const float inv_d = 1.0f / static_cast<float>(static_cast<int64_t>(hc_mult) * hidden_size);
    const float inv_h = 1.0f / static_cast<float>(hidden_size);

    const bool aligned_16_core =
        is_aligned_16(hidden_streams) &&
        is_aligned_16(hc_head_fn) &&
        is_aligned_16(out) &&
        (!kFuseRmsNorm || !kHasNormWeight || is_aligned_16(norm_weight));

    if (hc_mult == 4 && hidden_size == 3072 && aligned_16_core) {
        const bool use_v8_fn = is_aligned_32(hc_head_fn);
        const bool use_v8_io =
            is_aligned_32(hidden_streams) &&
            is_aligned_32(out) &&
            (!kFuseRmsNorm || !kHasNormWeight || is_aligned_32(norm_weight));

        if (num_tokens <= kSplitKMaxTokens) {
            const int sk = choose_split_k(num_tokens);
            const dim3 grid1(static_cast<unsigned int>(sk), static_cast<unsigned int>(num_tokens));
            const dim3 block1(32u);
            if (num_tokens == 1) {
                if (use_v8_fn) {
                    ::q4::engine::launch_pdl_kernel_ex(
                        ihc_head_collapse_splitk_stage1_kernel<true, true>,
                        grid1, block1, stream, hidden_streams, hc_head_fn, sk);
                } else {
                    ::q4::engine::launch_pdl_kernel_ex(
                        ihc_head_collapse_splitk_stage1_kernel<true, false>,
                        grid1, block1, stream, hidden_streams, hc_head_fn, sk);
                }
            } else {
                if (use_v8_fn) {
                    ::q4::engine::launch_pdl_kernel_ex(
                        ihc_head_collapse_splitk_stage1_kernel<false, true>,
                        grid1, block1, stream, hidden_streams, hc_head_fn, sk);
                } else {
                    ::q4::engine::launch_pdl_kernel_ex(
                        ihc_head_collapse_splitk_stage1_kernel<false, false>,
                        grid1, block1, stream, hidden_streams, hc_head_fn, sk);
                }
            }

            const dim3 grid2(static_cast<unsigned int>(num_tokens));
            const dim3 block2(192u);
            if (use_v8_io) {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_head_collapse_splitk_stage2_kernel<kFuseRmsNorm, kHasNormWeight, true>,
                    grid2, block2, stream,
                    hidden_streams, hc_head_base, hc_head_scale, norm_weight,
                    out, sk, rms_eps, hc_eps);
            } else {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_head_collapse_splitk_stage2_kernel<kFuseRmsNorm, kHasNormWeight, false>,
                    grid2, block2, stream,
                    hidden_streams, hc_head_base, hc_head_scale, norm_weight,
                    out, sk, rms_eps, hc_eps);
            }
            return;
        }

        if (num_tokens <= kTiledSplitKMaxTokens) {
            const int sk = choose_tiled_split_k(num_tokens);
            const int steps_per_split = 48 / sk;
            const dim3 grid1(
                static_cast<unsigned int>((num_tokens + 15) / 16),
                static_cast<unsigned int>(sk));
            const dim3 block1(256u);
            if (use_v8_fn) {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_head_collapse_hc4_tiled_splitk_stage1_kernel<true>,
                    grid1, block1, stream, hidden_streams, hc_head_fn, num_tokens, sk, steps_per_split);
            } else {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_head_collapse_hc4_tiled_splitk_stage1_kernel<false>,
                    grid1, block1, stream, hidden_streams, hc_head_fn, num_tokens, sk, steps_per_split);
            }

            const dim3 grid2(static_cast<unsigned int>(num_tokens));
            const dim3 block2(192u);
            if (use_v8_io) {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_head_collapse_splitk_stage2_kernel<kFuseRmsNorm, kHasNormWeight, true>,
                    grid2, block2, stream,
                    hidden_streams, hc_head_base, hc_head_scale, norm_weight,
                    out, sk, rms_eps, hc_eps);
            } else {
                ::q4::engine::launch_pdl_kernel_ex(
                    ihc_head_collapse_splitk_stage2_kernel<kFuseRmsNorm, kHasNormWeight, false>,
                    grid2, block2, stream,
                    hidden_streams, hc_head_base, hc_head_scale, norm_weight,
                    out, sk, rms_eps, hc_eps);
            }
            return;
        }

        const dim3 grid_t(static_cast<unsigned int>((num_tokens + 7) / 8));
        const dim3 block_t(256u);
        const bool use_v8_all = use_v8_fn && use_v8_io;
        if (use_v8_all) {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_head_collapse_hc4_tiled_kernel<kFuseRmsNorm, kHasNormWeight, true>,
                grid_t, block_t, stream,
                hidden_streams, hc_head_fn, hc_head_base, hc_head_scale, norm_weight,
                out, num_tokens, rms_eps, hc_eps);
        } else {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_head_collapse_hc4_tiled_kernel<kFuseRmsNorm, kHasNormWeight, false>,
                grid_t, block_t, stream,
                hidden_streams, hc_head_fn, hc_head_base, hc_head_scale, norm_weight,
                out, num_tokens, rms_eps, hc_eps);
        }
        return;
    }

    const dim3 grid(static_cast<unsigned int>(num_tokens));
    const dim3 block(256u);
    const bool vec8_hc4 = (hc_mult == 4) && ((hidden_size & 7) == 0) && aligned_16_core;
    if (vec8_hc4) {
        ihc_head_collapse_hc4_vec8_kernel<kFuseRmsNorm, kHasNormWeight><<<grid, block, 0, stream>>>(
            hidden_streams, hc_head_fn, hc_head_base, hc_head_scale, norm_weight,
            out, hidden_size, inv_d, inv_h, rms_eps, hc_eps);
        Q4_CHECK_CUDA_LAUNCH();
    } else {
        ihc_head_collapse_generic_kernel<kFuseRmsNorm, kHasNormWeight><<<grid, block, 0, stream>>>(
            hidden_streams, hc_head_fn, hc_head_base, hc_head_scale, norm_weight,
            out, hidden_size, hc_mult, inv_d, inv_h, rms_eps, hc_eps);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

template <bool kHasAdd, bool kHasWeight>
void dispatch_ihc_post_norm_add_impl(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* branch_out,
    const __nv_bfloat16* add_in,
    const __nv_bfloat16* norm_weight,
    const float* post_weights,
    __nv_bfloat16* out_streams,
    int num_tokens,
    int hidden_size,
    int hc_mult,
    float rms_eps,
    cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(num_tokens));
    const bool aligned_16_all =
        is_aligned_16(residual_streams) &&
        is_aligned_16(branch_out) &&
        is_aligned_16(out_streams) &&
        (!kHasAdd || is_aligned_16(add_in)) &&
        (!kHasWeight || is_aligned_16(norm_weight));

    if (hc_mult == 4 && hidden_size == 3072 && aligned_16_all) {
        const bool use_v8 =
            is_aligned_32(residual_streams) &&
            is_aligned_32(branch_out) &&
            is_aligned_32(out_streams) &&
            (!kHasAdd || is_aligned_32(add_in)) &&
            (!kHasWeight || is_aligned_32(norm_weight));
        const bool aligned_pw = is_aligned_16(post_weights);
        const dim3 block(192u);
        if (use_v8 && aligned_pw) {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_post_norm_add_hc4_3072_kernel<kHasAdd, kHasWeight, true, true>,
                grid, block, stream,
                residual_streams, branch_out, add_in, norm_weight, post_weights, out_streams, rms_eps);
        } else if (use_v8 && !aligned_pw) {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_post_norm_add_hc4_3072_kernel<kHasAdd, kHasWeight, true, false>,
                grid, block, stream,
                residual_streams, branch_out, add_in, norm_weight, post_weights, out_streams, rms_eps);
        } else if (!use_v8 && aligned_pw) {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_post_norm_add_hc4_3072_kernel<kHasAdd, kHasWeight, false, true>,
                grid, block, stream,
                residual_streams, branch_out, add_in, norm_weight, post_weights, out_streams, rms_eps);
        } else {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_post_norm_add_hc4_3072_kernel<kHasAdd, kHasWeight, false, false>,
                grid, block, stream,
                residual_streams, branch_out, add_in, norm_weight, post_weights, out_streams, rms_eps);
        }
        return;
    }

    const float inv_h = 1.0f / static_cast<float>(hidden_size);
    ihc_post_norm_add_generic_kernel<kHasAdd, kHasWeight><<<grid, dim3(256u), 0, stream>>>(
        residual_streams, branch_out, add_in, norm_weight, post_weights, out_streams,
        hidden_size, hc_mult, inv_h, rms_eps);
    Q4_CHECK_CUDA_LAUNCH();
}

template <bool kHasAdd>
void dispatch_ihc_post_norm_add_and_next_pre_collapse_fast_impl(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* branch_out,
    const __nv_bfloat16* add_in,
    const __nv_bfloat16* post_norm_weight,
    const float* post_weights,
    __nv_bfloat16* out_streams,
    const float* next_hc_fn,
    const float* next_hc_base,
    const float* next_hc_scale,
    const __nv_bfloat16* next_norm_weight,
    __nv_bfloat16* next_normed_out,
    float* next_post_weights_out,
    int num_tokens,
    float rms_eps,
    float hc_eps,
    float hc_magnitude,
    cudaStream_t stream) {
    if (num_tokens == 1) {
        constexpr int kSplitK = 192;
        ::q4::engine::launch_pdl_kernel_ex(
            ihc_post_norm_add_pre_collapse_splitk_t1_stage1_kernel<kHasAdd>,
            dim3(static_cast<unsigned int>(kSplitK)), dim3(64u), stream,
            residual_streams, branch_out, add_in, post_norm_weight, post_weights,
            out_streams, next_hc_fn, rms_eps);
        ::q4::engine::launch_pdl_kernel_ex(
            ihc_pre_collapse_splitk_stage2_kernel<true, true, true, true>,
            dim3(1u), dim3(192u), stream,
            out_streams, next_hc_base, next_hc_scale, next_norm_weight,
            next_normed_out, next_post_weights_out, kSplitK, rms_eps, hc_eps, hc_magnitude);
        return;
    }

    if (num_tokens <= kSplitKMaxTokens) {
        const int sk = choose_split_k(num_tokens);
        ::q4::engine::launch_pdl_kernel_ex(
            ihc_post_norm_add_pre_collapse_splitk_stage1_kernel<kHasAdd>,
            dim3(static_cast<unsigned int>(sk), static_cast<unsigned int>(num_tokens)),
            dim3(32u), stream,
            residual_streams, branch_out, add_in, post_norm_weight, post_weights,
            out_streams, next_hc_fn, sk, rms_eps);
        ::q4::engine::launch_pdl_kernel_ex(
            ihc_pre_collapse_splitk_stage2_kernel<true, true, true, true>,
            dim3(static_cast<unsigned int>(num_tokens)), dim3(192u), stream,
            out_streams, next_hc_base, next_hc_scale, next_norm_weight,
            next_normed_out, next_post_weights_out, sk, rms_eps, hc_eps, hc_magnitude);
        return;
    }

    if (num_tokens <= 128) {
        ::q4::engine::launch_pdl_kernel_ex(
            ihc_post_norm_add_pre_collapse_hc4_3072_1cta_kernel<kHasAdd>,
            dim3(static_cast<unsigned int>(num_tokens)), dim3(192u), stream,
            residual_streams, branch_out, add_in, post_norm_weight, post_weights,
            out_streams, next_hc_fn, next_hc_base, next_hc_scale, next_norm_weight,
            next_normed_out, next_post_weights_out, rms_eps, hc_eps, hc_magnitude);
        return;
    }
}

template <bool kHasWeight>
void dispatch_hy41_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* y,
    int num_tokens,
    int dim,
    float eps,
    int x_row_stride,
    int y_row_stride,
    cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(num_tokens));
    const float inv_dim = 1.0f / static_cast<float>(dim);

    const bool aligned_16 =
        is_aligned_16(x) &&
        is_aligned_16(y) &&
        (!kHasWeight || is_aligned_16(weight)) &&
        ((x_row_stride & 7) == 0) &&
        ((y_row_stride & 7) == 0);
    const bool aligned_8 =
        is_aligned_8(x) &&
        is_aligned_8(y) &&
        (!kHasWeight || is_aligned_8(weight)) &&
        ((x_row_stride & 3) == 0) &&
        ((y_row_stride & 3) == 0);

    if (dim == 3072 && aligned_16) {
        const bool use_v8 =
            is_aligned_32(x) &&
            is_aligned_32(y) &&
            (!kHasWeight || is_aligned_32(weight)) &&
            ((x_row_stride & 15) == 0) &&
            ((y_row_stride & 15) == 0);
        if (use_v8) {
            ::q4::engine::launch_pdl_kernel_ex(
                hy41_rmsnorm_bf16_3072_kernel<kHasWeight, true>,
                grid, dim3(192u), stream, x, weight, y, eps, x_row_stride, y_row_stride);
        } else {
            ::q4::engine::launch_pdl_kernel_ex(
                hy41_rmsnorm_bf16_3072_kernel<kHasWeight, false>,
                grid, dim3(192u), stream, x, weight, y, eps, x_row_stride, y_row_stride);
        }
    } else if ((dim & 3) == 0 && dim <= 128 && aligned_8) {
        ::q4::engine::launch_pdl_kernel_ex(
            hy41_rmsnorm_bf16_small_vec4_kernel<kHasWeight>,
            grid, dim3(32u), stream, x, weight, y, dim, inv_dim, eps, x_row_stride, y_row_stride);
    } else if ((dim & 7) == 0 && dim <= 256 && aligned_16) {
        ::q4::engine::launch_pdl_kernel_ex(
            hy41_rmsnorm_bf16_small_vec8_kernel<kHasWeight>,
            grid, dim3(32u), stream, x, weight, y, dim, inv_dim, eps, x_row_stride, y_row_stride);
    } else if ((dim & 7) == 0 && dim <= 512 && aligned_16) {
        ::q4::engine::launch_pdl_kernel_ex(
            hy41_rmsnorm_bf16_mid_vec8_kernel<kHasWeight, 64>,
            grid, dim3(64u), stream, x, weight, y, dim, inv_dim, eps, x_row_stride, y_row_stride);
    } else if ((dim & 7) == 0 && dim <= 1024 && aligned_16) {
        ::q4::engine::launch_pdl_kernel_ex(
            hy41_rmsnorm_bf16_mid_vec8_kernel<kHasWeight, 128>,
            grid, dim3(128u), stream, x, weight, y, dim, inv_dim, eps, x_row_stride, y_row_stride);
    } else if ((dim & 7) == 0 && aligned_16) {
        hy41_rmsnorm_bf16_vec8_kernel<kHasWeight><<<grid, dim3(256u), 0, stream>>>(
            x, weight, y, dim, inv_dim, eps, x_row_stride, y_row_stride);
        Q4_CHECK_CUDA_LAUNCH();
    } else {
        hy41_rmsnorm_bf16_scalar_kernel<kHasWeight><<<grid, dim3(256u), 0, stream>>>(
            x, weight, y, dim, inv_dim, eps, x_row_stride, y_row_stride);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

template <bool kHasWeight>
void dispatch_hy41_rmsnorm_f32(
    const float* x,
    const float* weight,
    float* y,
    int num_tokens,
    int dim,
    float eps,
    cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(num_tokens));
    const float inv_dim = 1.0f / static_cast<float>(dim);
    const bool vec4 =
        ((dim & 3) == 0) &&
        is_aligned_16(x) &&
        is_aligned_16(y) &&
        (!kHasWeight || is_aligned_16(weight));

    if (vec4 && dim == 128) {
        ::q4::engine::launch_pdl_kernel_ex(
            hy41_rmsnorm_f32_128_kernel<kHasWeight>,
            grid, dim3(32u), stream, x, weight, y, eps);
    } else if (vec4) {
        hy41_rmsnorm_f32_vec4_kernel<kHasWeight><<<grid, dim3(256u), 0, stream>>>(
            x, weight, y, dim, inv_dim, eps);
        Q4_CHECK_CUDA_LAUNCH();
    } else {
        hy41_rmsnorm_f32_scalar_kernel<kHasWeight><<<grid, dim3(256u), 0, stream>>>(
            x, weight, y, dim, inv_dim, eps);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

} // namespace

// ============================================================================
// 主机端核函数发射包装
// ============================================================================

void launch_ihc_pre_collapse(
    const __nv_bfloat16* hidden_streams,
    const float* hc_fn,
    const float* hc_base,
    const float* hc_scale,
    __nv_bfloat16* collapsed_out,
    float* post_weights_out,
    int num_tokens,
    int hidden_size,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_magnitude,
    cudaStream_t stream) {
    detail::validate_positive_dims("launch_ihc_pre_collapse", num_tokens, hidden_size, hc_mult);
    if (hc_mult > kMaxGenericHcMult) {
        throw std::invalid_argument("launch_ihc_pre_collapse: hc_mult exceeds 32");
    }
    if (num_tokens == 0) {
        return;
    }
    if (!hidden_streams || !hc_fn || !hc_base || !hc_scale ||
        !collapsed_out || !post_weights_out) {
        throw std::invalid_argument("launch_ihc_pre_collapse: null device pointer");
    }

    dispatch_ihc_pre_collapse_impl<false, false>(
        hidden_streams, hc_fn, hc_base, hc_scale, nullptr,
        collapsed_out, post_weights_out,
        num_tokens, hidden_size, hc_mult, rms_eps, hc_eps, hc_magnitude, stream);
}

void launch_ihc_pre_collapse_rmsnorm(
    const __nv_bfloat16* hidden_streams,
    const float* hc_fn,
    const float* hc_base,
    const float* hc_scale,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* normed_out,
    float* post_weights_out,
    int num_tokens,
    int hidden_size,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_magnitude,
    cudaStream_t stream) {
    detail::validate_positive_dims("launch_ihc_pre_collapse_rmsnorm", num_tokens, hidden_size, hc_mult);
    if (hc_mult > kMaxGenericHcMult) {
        throw std::invalid_argument("launch_ihc_pre_collapse_rmsnorm: hc_mult exceeds 32");
    }
    if (num_tokens == 0) {
        return;
    }
    if (!hidden_streams || !hc_fn || !hc_base || !hc_scale ||
        !normed_out || !post_weights_out) {
        throw std::invalid_argument("launch_ihc_pre_collapse_rmsnorm: null device pointer");
    }

    if (norm_weight != nullptr) {
        dispatch_ihc_pre_collapse_impl<true, true>(
            hidden_streams, hc_fn, hc_base, hc_scale, norm_weight,
            normed_out, post_weights_out,
            num_tokens, hidden_size, hc_mult, rms_eps, hc_eps, hc_magnitude, stream);
    } else {
        dispatch_ihc_pre_collapse_impl<true, false>(
            hidden_streams, hc_fn, hc_base, hc_scale, nullptr,
            normed_out, post_weights_out,
            num_tokens, hidden_size, hc_mult, rms_eps, hc_eps, hc_magnitude, stream);
    }
}

void launch_ihc_post_add(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* branch_out,
    const float* post_weights,
    __nv_bfloat16* out_streams,
    int num_tokens,
    int hidden_size,
    int hc_mult,
    cudaStream_t stream) {
    detail::validate_positive_dims("launch_ihc_post_add", num_tokens, hidden_size, hc_mult);
    if (num_tokens == 0) {
        return;
    }
    if (!residual_streams || !branch_out || !post_weights || !out_streams) {
        throw std::invalid_argument("launch_ihc_post_add: null device pointer");
    }

    const bool aligned_pw = is_aligned_16(post_weights);
    const bool vec16 =
        (hc_mult == 4) &&
        ((hidden_size & 15) == 0) &&
        is_aligned_32(residual_streams) &&
        is_aligned_32(branch_out) &&
        is_aligned_32(out_streams);
    if (vec16) {
        const unsigned int h_v16 = static_cast<unsigned int>(hidden_size >> 4);
        const dim3 grid(static_cast<unsigned int>(num_tokens), (h_v16 + 31u) / 32u);
        const dim3 block(32u);
        if (aligned_pw) {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_post_add_hc4_v8_kernel<true>, grid, block, stream,
                residual_streams, branch_out, post_weights, out_streams, hidden_size);
        } else {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_post_add_hc4_v8_kernel<false>, grid, block, stream,
                residual_streams, branch_out, post_weights, out_streams, hidden_size);
        }
        return;
    }

    const bool vec8 =
        (hc_mult == 4) &&
        ((hidden_size & 7) == 0) &&
        is_aligned_16(residual_streams) &&
        is_aligned_16(branch_out) &&
        is_aligned_16(out_streams);
    if (vec8) {
        const unsigned int h_vec8 = static_cast<unsigned int>(hidden_size >> 3);
        const dim3 grid(static_cast<unsigned int>(num_tokens), (h_vec8 + 63u) / 64u);
        const dim3 block(64u);
        if (aligned_pw) {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_post_add_hc4_vec8_kernel<true>, grid, block, stream,
                residual_streams, branch_out, post_weights, out_streams, hidden_size);
        } else {
            ::q4::engine::launch_pdl_kernel_ex(
                ihc_post_add_hc4_vec8_kernel<false>, grid, block, stream,
                residual_streams, branch_out, post_weights, out_streams, hidden_size);
        }
    } else {
        const unsigned int h_u = static_cast<unsigned int>(hidden_size);
        const dim3 grid(static_cast<unsigned int>(num_tokens), (h_u + 255u) / 256u);
        const dim3 block(256u);
        ihc_post_add_generic_kernel<<<grid, block, 0, stream>>>(
            residual_streams, branch_out, post_weights, out_streams, hidden_size, hc_mult);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_ihc_post_norm_add(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* branch_out,
    const __nv_bfloat16* add_in,
    const __nv_bfloat16* norm_weight,
    const float* post_weights,
    __nv_bfloat16* out_streams,
    int num_tokens,
    int hidden_size,
    int hc_mult,
    float rms_eps,
    cudaStream_t stream) {
    detail::validate_positive_dims("launch_ihc_post_norm_add", num_tokens, hidden_size, hc_mult);
    if (num_tokens == 0) {
        return;
    }
    if (!residual_streams || !branch_out || !post_weights || !out_streams) {
        throw std::invalid_argument("launch_ihc_post_norm_add: null device pointer");
    }

    if (add_in != nullptr && norm_weight != nullptr) {
        dispatch_ihc_post_norm_add_impl<true, true>(
            residual_streams, branch_out, add_in, norm_weight, post_weights, out_streams,
            num_tokens, hidden_size, hc_mult, rms_eps, stream);
    } else if (add_in != nullptr) {
        dispatch_ihc_post_norm_add_impl<true, false>(
            residual_streams, branch_out, add_in, nullptr, post_weights, out_streams,
            num_tokens, hidden_size, hc_mult, rms_eps, stream);
    } else if (norm_weight != nullptr) {
        dispatch_ihc_post_norm_add_impl<false, true>(
            residual_streams, branch_out, nullptr, norm_weight, post_weights, out_streams,
            num_tokens, hidden_size, hc_mult, rms_eps, stream);
    } else {
        dispatch_ihc_post_norm_add_impl<false, false>(
            residual_streams, branch_out, nullptr, nullptr, post_weights, out_streams,
            num_tokens, hidden_size, hc_mult, rms_eps, stream);
    }
}

void launch_ihc_post_norm_add_and_next_pre_collapse_rmsnorm(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* branch_out,
    const __nv_bfloat16* add_in,
    const __nv_bfloat16* post_norm_weight,
    const float* post_weights,
    __nv_bfloat16* out_streams,
    const float* next_hc_fn,
    const float* next_hc_base,
    const float* next_hc_scale,
    const __nv_bfloat16* next_norm_weight,
    __nv_bfloat16* next_normed_out,
    float* next_post_weights_out,
    int num_tokens,
    int hidden_size,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_magnitude,
    cudaStream_t stream) {
    detail::validate_positive_dims(
        "launch_ihc_post_norm_add_and_next_pre_collapse_rmsnorm",
        num_tokens, hidden_size, hc_mult);
    if (hc_mult > kMaxGenericHcMult) {
        throw std::invalid_argument(
            "launch_ihc_post_norm_add_and_next_pre_collapse_rmsnorm: hc_mult exceeds 32");
    }
    if (num_tokens == 0) {
        return;
    }
    if (!residual_streams || !branch_out || !post_weights || !out_streams ||
        !next_hc_fn || !next_hc_base || !next_hc_scale ||
        !next_normed_out || !next_post_weights_out) {
        throw std::invalid_argument(
            "launch_ihc_post_norm_add_and_next_pre_collapse_rmsnorm: null device pointer");
    }

    const bool has_add = (add_in != nullptr);
    // Keep fused fast paths for T <= 128 (split-K decode/verify and register-resident 1-CTA
    // small prefill); for larger T > 128 the two-step tiled path avoids global stream re-reads
    // and achieves higher throughput on SM120.
    const bool fast_hc4_3072 =
        (num_tokens <= 128) && (hc_mult == 4) && (hidden_size == 3072) &&
        (post_norm_weight != nullptr) && (next_norm_weight != nullptr) &&
        is_aligned_32(residual_streams) &&
        is_aligned_32(branch_out) &&
        (!has_add || is_aligned_32(add_in)) &&
        is_aligned_32(post_norm_weight) &&
        is_aligned_16(post_weights) &&
        is_aligned_32(out_streams) &&
        is_aligned_32(next_hc_fn) &&
        is_aligned_32(next_norm_weight) &&
        is_aligned_32(next_normed_out);

    if (fast_hc4_3072) {
        if (has_add) {
            dispatch_ihc_post_norm_add_and_next_pre_collapse_fast_impl<true>(
                residual_streams, branch_out, add_in, post_norm_weight, post_weights,
                out_streams, next_hc_fn, next_hc_base, next_hc_scale, next_norm_weight,
                next_normed_out, next_post_weights_out, num_tokens,
                rms_eps, hc_eps, hc_magnitude, stream);
        } else {
            dispatch_ihc_post_norm_add_and_next_pre_collapse_fast_impl<false>(
                residual_streams, branch_out, nullptr, post_norm_weight, post_weights,
                out_streams, next_hc_fn, next_hc_base, next_hc_scale, next_norm_weight,
                next_normed_out, next_post_weights_out, num_tokens,
                rms_eps, hc_eps, hc_magnitude, stream);
        }
        return;
    }

    // Generic fallback for non-3072 shapes, null norm weights, or non-32B alignment.
    launch_ihc_post_norm_add(
        residual_streams, branch_out, add_in, post_norm_weight, post_weights, out_streams,
        num_tokens, hidden_size, hc_mult, rms_eps, stream);
    launch_ihc_pre_collapse_rmsnorm(
        out_streams, next_hc_fn, next_hc_base, next_hc_scale, next_norm_weight,
        next_normed_out, next_post_weights_out, num_tokens,
        hidden_size, hc_mult, rms_eps, hc_eps, hc_magnitude, stream);
}

void launch_ihc_head_collapse(
    const __nv_bfloat16* hidden_streams,
    const float* hc_head_fn,
    const float* hc_head_base,
    const float* hc_head_scale,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    cudaStream_t stream) {
    detail::validate_positive_dims("launch_ihc_head_collapse", num_tokens, hidden_size, hc_mult);
    if (hc_mult > kMaxGenericHcMult) {
        throw std::invalid_argument("launch_ihc_head_collapse: hc_mult exceeds 32");
    }
    if (num_tokens == 0) {
        return;
    }
    if (!hidden_streams || !hc_head_fn || !hc_head_base || !hc_head_scale || !out) {
        throw std::invalid_argument("launch_ihc_head_collapse: null device pointer");
    }

    dispatch_ihc_head_collapse_impl<false, false>(
        hidden_streams, hc_head_fn, hc_head_base, hc_head_scale, nullptr,
        out, num_tokens, hidden_size, hc_mult, rms_eps, hc_eps, stream);
}

void launch_ihc_head_collapse_rmsnorm(
    const __nv_bfloat16* hidden_streams,
    const float* hc_head_fn,
    const float* hc_head_base,
    const float* hc_head_scale,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* normed_out,
    int num_tokens,
    int hidden_size,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    cudaStream_t stream) {
    detail::validate_positive_dims("launch_ihc_head_collapse_rmsnorm", num_tokens, hidden_size, hc_mult);
    if (hc_mult > kMaxGenericHcMult) {
        throw std::invalid_argument("launch_ihc_head_collapse_rmsnorm: hc_mult exceeds 32");
    }
    if (num_tokens == 0) {
        return;
    }
    if (!hidden_streams || !hc_head_fn || !hc_head_base || !hc_head_scale || !normed_out) {
        throw std::invalid_argument("launch_ihc_head_collapse_rmsnorm: null device pointer");
    }

    if (norm_weight != nullptr) {
        dispatch_ihc_head_collapse_impl<true, true>(
            hidden_streams, hc_head_fn, hc_head_base, hc_head_scale, norm_weight,
            normed_out, num_tokens, hidden_size, hc_mult, rms_eps, hc_eps, stream);
    } else {
        dispatch_ihc_head_collapse_impl<true, false>(
            hidden_streams, hc_head_fn, hc_head_base, hc_head_scale, nullptr,
            normed_out, num_tokens, hidden_size, hc_mult, rms_eps, hc_eps, stream);
    }
}

void launch_hy41_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* y,
    int num_tokens,
    int dim,
    float eps,
    cudaStream_t stream,
    int x_row_stride,
    int y_row_stride) {
    if (num_tokens < 0 || dim <= 0) {
        throw std::invalid_argument("launch_hy41_rmsnorm: invalid dimensions");
    }
    if ((x_row_stride != 0 && x_row_stride < dim) ||
        (y_row_stride != 0 && y_row_stride < dim)) {
        throw std::invalid_argument("launch_hy41_rmsnorm: row_stride must be 0 or >= dim");
    }
    if (num_tokens == 0) {
        return;
    }
    if (!x || !y) {
        throw std::invalid_argument("launch_hy41_rmsnorm: null device pointer");
    }

    const int x_stride = (x_row_stride == 0) ? dim : x_row_stride;
    const int y_stride = (y_row_stride == 0) ? dim : y_row_stride;

    if (weight != nullptr) {
        dispatch_hy41_rmsnorm_bf16<true>(x, weight, y, num_tokens, dim, eps, x_stride, y_stride, stream);
    } else {
        dispatch_hy41_rmsnorm_bf16<false>(x, nullptr, y, num_tokens, dim, eps, x_stride, y_stride, stream);
    }
}

void launch_hy41_rmsnorm_f32(
    const float* x,
    const float* weight,
    float* y,
    int num_tokens,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (num_tokens < 0 || dim <= 0) {
        throw std::invalid_argument("launch_hy41_rmsnorm_f32: invalid dimensions");
    }
    if (num_tokens == 0) {
        return;
    }
    if (!x || !y) {
        throw std::invalid_argument("launch_hy41_rmsnorm_f32: null device pointer");
    }

    if (weight != nullptr) {
        dispatch_hy41_rmsnorm_f32<true>(x, weight, y, num_tokens, dim, eps, stream);
    } else {
        dispatch_hy41_rmsnorm_f32<false>(x, nullptr, y, num_tokens, dim, eps, stream);
    }
}

void launch_hy41_embedding_expand4(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_table,
    __nv_bfloat16* out_streams,
    int num_tokens,
    int vocab_size,
    int hidden_size,
    int hc_mult,
    cudaStream_t stream,
    int32_t* oob_count_out) {
    detail::validate_positive_dims("launch_hy41_embedding_expand4", num_tokens, hidden_size, hc_mult);
    if (vocab_size <= 0) {
        throw std::invalid_argument("launch_hy41_embedding_expand4: vocab_size must be positive");
    }
    if (num_tokens == 0) {
        return;
    }
    if (!token_ids || !embed_table || !out_streams) {
        throw std::invalid_argument("launch_hy41_embedding_expand4: null device pointer");
    }

    const bool vec8 =
        ((hidden_size & 7) == 0) &&
        is_aligned_16(embed_table) &&
        is_aligned_16(out_streams);
    if (vec8) {
        const unsigned int h_vec8 = static_cast<unsigned int>(hidden_size >> 3);
        const dim3 grid(static_cast<unsigned int>(num_tokens), (h_vec8 + 127u) / 128u);
        hy41_embedding_expand_vec8_kernel<<<grid, dim3(128u), 0, stream>>>(
            token_ids, embed_table, out_streams, vocab_size, hidden_size, hc_mult, oob_count_out);
        Q4_CHECK_CUDA_LAUNCH();
    } else {
        const unsigned int h_u = static_cast<unsigned int>(hidden_size);
        const dim3 grid(static_cast<unsigned int>(num_tokens), (h_u + 255u) / 256u);
        hy41_embedding_expand_scalar_kernel<<<grid, dim3(256u), 0, stream>>>(
            token_ids, embed_table, out_streams, vocab_size, hidden_size, hc_mult, oob_count_out);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_hy41_expand4_from_embeds(
    const __nv_bfloat16* inputs_embeds,
    __nv_bfloat16* out_streams,
    int num_tokens,
    int hidden_size,
    int hc_mult,
    cudaStream_t stream) {
    detail::validate_positive_dims("launch_hy41_expand4_from_embeds", num_tokens, hidden_size, hc_mult);
    if (num_tokens == 0) {
        return;
    }
    if (!inputs_embeds || !out_streams) {
        throw std::invalid_argument("launch_hy41_expand4_from_embeds: null device pointer");
    }

    const bool vec8 =
        ((hidden_size & 7) == 0) &&
        is_aligned_16(inputs_embeds) &&
        is_aligned_16(out_streams);
    if (vec8) {
        const unsigned int h_vec8 = static_cast<unsigned int>(hidden_size >> 3);
        const dim3 grid(static_cast<unsigned int>(num_tokens), (h_vec8 + 127u) / 128u);
        hy41_expand_from_embeds_vec8_kernel<<<grid, dim3(128u), 0, stream>>>(
            inputs_embeds, out_streams, hidden_size, hc_mult);
        Q4_CHECK_CUDA_LAUNCH();
    } else {
        const unsigned int h_u = static_cast<unsigned int>(hidden_size);
        const dim3 grid(static_cast<unsigned int>(num_tokens), (h_u + 255u) / 256u);
        hy41_expand_from_embeds_scalar_kernel<<<grid, dim3(256u), 0, stream>>>(
            inputs_embeds, out_streams, hidden_size, hc_mult);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

#endif // defined(__CUDACC__)

} // namespace q4::engine::hy41
